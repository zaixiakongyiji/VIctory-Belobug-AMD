//! 呈现帧率计数、5 秒遥测日志异步通道（`victory-meter`）与窗口标题更新（`victory-caption`）。
//!
//! 全部统计格式化、CSV 刷盘与日志发射均在 `THREAD_PRIORITY_BELOW_NORMAL` 后台线程执行，
//! 呈现线程仅做无锁原子读取与有界 `SyncSender::try_send`，绝不因统计任务或日志 I/O 阻塞。

use std::io::{BufWriter, Write};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{InternalGetWindowText, SetWindowTextW};
use windows::core::PCWSTR;

/// `victory-meter` 有界任务队列容量：满载时直接丢弃过期遥测快照，绝不阻塞呈现线程。
const METER_QUEUE_CAP: usize = 16;

/// 将 1s / 5s 周期遥测任务投递到低优先级后台线程（`victory-meter`），使呈现线程保持零阻塞
/// （`VICTORY_METER_THREAD=0` 回退至呈现线程内联执行）。
pub(super) fn meter_lines(lines: impl FnOnce() + Send + 'static) {
    // Read here: whether the meter's lines of every 5 s leave the presenting thread.
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_METER_THREAD").as_deref() != Ok("0"));
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::pick("VICTORY_METER_THREAD").unwrap_or(on);
    if !on {
        lines();
        return;
    }
    type Lines = Box<dyn FnOnce() + Send>;
    static TO: OnceLock<Option<SyncSender<Lines>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = mpsc::sync_channel::<Lines>(METER_QUEUE_CAP);
        std::thread::Builder::new()
            .name("victory-meter".into())
            .spawn(move || {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                // SAFETY: 仅调整当前遥测后台线程自身优先级，防止抢占呈现/提交关键路径。
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                for lines in from {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(lines));
                }
            })
            .ok()
            .map(|_| to)
    });
    if let Some(to) = to {
        let lines: Lines = Box::new(lines);
        match to.try_send(lines) {
            Ok(()) | Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {}
        }
    } else {
        lines();
    }
}

/// Per-frame present-to-present stability summary (avg / p50 / p95 / p99 / 1% low / max / spikes).
#[derive(Debug, Clone, Copy, PartialEq)]
struct FramePacingStats {
    count: usize,
    avg_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    low1_ms: f64,
    max_ms: f64,
    spikes_50: usize,
    spikes_100: usize,
}

impl FramePacingStats {
    fn compute(samples: &[f32]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = samples.iter().map(|&v| f64::from(v)).collect();
        sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        let avg_ms = sum / n as f64;
        let pct = |p: f64| -> f64 {
            let idx = ((p * n as f64).ceil() as usize).saturating_sub(1).min(n - 1);
            sorted[idx]
        };
        let p50_ms = pct(0.50);
        let p95_ms = pct(0.95);
        let p99_ms = pct(0.99);
        let max_ms = sorted[n - 1];
        let slow_n = ((n as f64 * 0.01).ceil() as usize).max(1).min(n);
        let low1_ms = sorted[n - slow_n..].iter().sum::<f64>() / slow_n as f64;
        let spikes_50 = sorted.iter().filter(|&&v| v > 50.0).count();
        let spikes_100 = sorted.iter().filter(|&&v| v > 100.0).count();
        Some(Self {
            count: n,
            avg_ms,
            p50_ms,
            p95_ms,
            p99_ms,
            low1_ms,
            max_ms,
            spikes_50,
            spikes_100,
        })
    }
}

struct FramePacing {
    started: std::time::Instant,
    since: std::time::Instant,
    last: Option<std::time::Instant>,
    last_drawn: u64,
    samples: Vec<f32>,
    /// 仅由 `victory-meter` 写入与冲刷的 CSV 句柄，呈现线程绝不执行磁盘写/flush。
    csv: Option<Arc<Mutex<BufWriter<std::fs::File>>>>,
    csv_rows: Vec<(f64, f64, u64)>,
}

impl FramePacing {
    fn new() -> Self {
        let now = std::time::Instant::now();
        let csv = std::env::var_os("VICTORY_FRAME_TIMES_FILE")
            .filter(|v| !v.is_empty())
            .and_then(|path| {
                let mut file = std::fs::File::create(path).ok()?;
                let _ = writeln!(file, "elapsed_s,dt_ms,draws");
                Some(Arc::new(Mutex::new(BufWriter::with_capacity(64 * 1024, file))))
            });
        let csv_cap = if csv.is_some() { 512 } else { 0 };
        Self {
            started: now,
            since: now,
            last: None,
            last_drawn: crate::draw::drawn(),
            samples: Vec::with_capacity(512),
            csv,
            csv_rows: Vec::with_capacity(csv_cap),
        }
    }

    fn record(&mut self) {
        let now = std::time::Instant::now();
        let drawn = crate::draw::drawn();
        let draws = drawn.saturating_sub(self.last_drawn);
        self.last_drawn = drawn;
        if let Some(prev) = self.last.replace(now) {
            let dt_ms = (now - prev).as_secs_f64() * 1000.0;
            crate::phase2_prof::on_present_frame(dt_ms, draws);
            self.samples.push(dt_ms as f32);
            if self.csv.is_some() {
                let elapsed_s = (now - self.started).as_secs_f64();
                self.csv_rows.push((elapsed_s, dt_ms, draws));
            }
        }
        if self.since.elapsed() >= std::time::Duration::from_secs(5) && !self.samples.is_empty() {
            self.since = now;
            let batch = std::mem::replace(&mut self.samples, Vec::with_capacity(512));
            let csv = self.csv.clone();
            let csv_rows = if csv.is_some() {
                std::mem::replace(&mut self.csv_rows, Vec::with_capacity(512))
            } else {
                Vec::new()
            };
            meter_lines(move || {
                if let Some(csv) = csv
                    && !csv_rows.is_empty()
                    && let Ok(mut w) = csv.lock()
                {
                    for (elapsed_s, dt_ms, draws) in csv_rows {
                        let _ = writeln!(w, "{elapsed_s:.3},{dt_ms:.3},{draws}");
                    }
                    let _ = w.flush();
                }
                if let Some(s) = FramePacingStats::compute(&batch) {
                    let avg_fps = if s.avg_ms > 0.0 { 1000.0 / s.avg_ms } else { 0.0 };
                    let low1_fps = if s.low1_ms > 0.0 { 1000.0 / s.low1_ms } else { 0.0 };
                    tracing::info!(
                        "present pacing: n={} avg={:.2} ms ({:.1} fps) p50={:.2} ms p95={:.2} ms p99={:.2} ms 1%low={:.2} ms ({:.1} fps) max={:.2} ms spikes50={} spikes100={}",
                        s.count,
                        s.avg_ms,
                        avg_fps,
                        s.p50_ms,
                        s.p95_ms,
                        s.p99_ms,
                        s.low1_ms,
                        low1_fps,
                        s.max_ms,
                        s.spikes_50,
                        s.spikes_100,
                    );
                }
            });
        }
    }
}

/// Direct FG 真实屏幕翻页间隔统计（同时计入 `gen` 与 `real` 两次成功 DXGI `Present`），
/// 与原有 `FramePacing`（纯 Native 帧间隔）严格分离输出。
struct DisplayPacing {
    since: std::time::Instant,
    last: Option<std::time::Instant>,
    samples: Vec<f32>,
    gen_flips: u32,
}

impl DisplayPacing {
    fn new() -> Self {
        Self {
            since: std::time::Instant::now(),
            last: None,
            samples: Vec::with_capacity(1024),
            gen_flips: 0,
        }
    }

    fn record_at(&mut self, now: std::time::Instant, generated: bool) -> Option<(u32, Vec<f32>)> {
        if generated {
            self.gen_flips += 1;
        }
        if let Some(prev) = self.last.replace(now) {
            let dt_ms = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            self.samples.push(dt_ms as f32);
        }
        if now.saturating_duration_since(self.since) >= std::time::Duration::from_secs(5) {
            self.since = now;
            let gen_flips = std::mem::take(&mut self.gen_flips);
            let batch = std::mem::replace(&mut self.samples, Vec::with_capacity(1024));
            if gen_flips > 0 && !batch.is_empty() {
                return Some((gen_flips, batch));
            }
        }
        None
    }

    fn record(&mut self, generated: bool) {
        if let Some((gen_flips, batch)) = self.record_at(std::time::Instant::now(), generated) {
            meter_lines(move || {
                if let Some(s) = FramePacingStats::compute(&batch) {
                    let avg_fps = if s.avg_ms > 0.0 { 1000.0 / s.avg_ms } else { 0.0 };
                    let low1_fps = if s.low1_ms > 0.0 { 1000.0 / s.low1_ms } else { 0.0 };
                    tracing::info!(
                        "fg display pacing: n={} gen={} avg={:.2} ms ({:.1} fps) p50={:.2} ms p95={:.2} ms p99={:.2} ms 1%low={:.2} ms ({:.1} fps) max={:.2} ms spikes50={} spikes100={}",
                        s.count,
                        gen_flips,
                        s.avg_ms,
                        avg_fps,
                        s.p50_ms,
                        s.p95_ms,
                        s.p99_ms,
                        s.low1_ms,
                        low1_fps,
                        s.max_ms,
                        s.spikes_50,
                        s.spikes_100,
                    );
                }
            });
        }
    }
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
pub(super) struct Meter {
    last_present: windows::core::HRESULT,
    since: std::time::Instant,
    frames: u32,
    occluded_frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    pacing: FramePacing,
    fg_display_pacing: DisplayPacing,
}

impl Meter {
    pub(super) fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            last_present: windows::Win32::Foundation::S_OK,
            since: now,
            frames: 0,
            occluded_frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
            pacing: FramePacing::new(),
            fg_display_pacing: DisplayPacing::new(),
        }
    }

    /// 记录 Direct FG 路径上的一次实际屏幕翻页（`gen` 或 `real`）。
    pub(super) fn record_fg_flip(&mut self, generated: bool) {
        self.fg_display_pacing.record(generated);
    }

    /// Records a frame whose swap chain returned `DXGI_STATUS_OCCLUDED` so
    /// per-frame pacing and periodic telemetry stay alive even when the display
    /// is asleep or occluded (without changing `record_present` semantics).
    pub(super) fn record_occluded(&mut self, hwnd: HWND) {
        self.pacing.record();
        self.occluded_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        if self.since.elapsed() >= std::time::Duration::from_secs(1) {
            let count = std::mem::take(&mut self.occluded_frames);
            self.emit_window(hwnd, count, false);
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    pub(super) fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Record a frame once the swap chain has accepted it.
    pub(super) fn record_present(&mut self, hwnd: HWND, status: windows::core::HRESULT) -> bool {
        use windows::Win32::Foundation::S_OK;
        if status != S_OK && status != self.last_present {
            tracing::warn!(?status, "swap chain did not present the frame");
        }
        self.last_present = status;
        if status != S_OK {
            return false;
        }
        self.pacing.record();
        self.frame(hwnd);
        true
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let count = std::mem::take(&mut self.frames);
        self.occluded_frames = 0;
        self.emit_window(hwnd, count, true);
    }

    fn emit_window(&mut self, hwnd: HWND, count: u32, update_caption: bool) {
        let elapsed = self.since.elapsed();
        let drawn = crate::draw::drawn();
        let frames = f64::from(count.max(1));
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        if draws >= 200.0 && !super::WORLD_ENTERED.load(Ordering::Relaxed) {
            super::WORLD_ENTERED.store(true, Ordering::Relaxed);
        }
        (self.since, self.drawn) = (std::time::Instant::now(), drawn);
        let five = self.logged.elapsed() >= std::time::Duration::from_secs(5);
        if five {
            self.logged = std::time::Instant::now();
        }
        #[cfg(feature = "diagnostics")]
        let copy_stats_frames = if five { std::mem::take(&mut self.copy_stats_frames) as f64 } else { 0.0 };
        meter_lines(move || {
            let [cpu, gpu] = [0, 1].map(|i| {
                super::SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
            });
            let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                super::PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
            });
            let [back_ms, back_mb] = [0, 1].map(|i| {
                super::COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
            });
            let wc_sample = crate::wc::take(frames);
            let dropped = crate::draw::take_dropped() as f64 / frames;
            let indirect = crate::list::take_indirect() as f64 / frames;
            let mesh_largest = super::MESH_GROUPS[0].swap(0, Ordering::Relaxed);
            let mesh_groups = super::MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
            let refused = super::BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            let biggest = super::BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
            tracing::info!(
                "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
            );
            crate::shadow::exact_line(frames);
            crate::descriptor::sync_line(frames);
            super::late_line(frames);
            crate::queue::behind_line(frames);
            super::card_clock_line(frames, ms);
            crate::framegen::direct_line(frames * ms / 1000.0);
            super::upq::line(frames);
            super::rec::line(frames);
            #[cfg(feature = "diagnostics")]
            super::spans::line(frames);
            crate::shadow::back_line(frames);
            #[cfg(feature = "diagnostics")]
            super::split_line(frames);
            {
                let [passes, pieces, compares] = [0, 1, 2].map(|i| super::CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if passes + compares > 0.0 {
                    tracing::info!(
                        "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                         ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                        if super::rehash_runs() { "on" } else { "off" }
                    );
                }
            }
            {
                let [own, asking, still, all] =
                    [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
                if all >= 1.0 {
                    tracing::info!(
                        "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                         is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                         hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                    );
                }
                let [through, left, filled, short] =
                    [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if through + left + filled > 0.0 {
                    tracing::info!(
                        "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                         {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                         {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                         with less than was mapped (looked at again)"
                    );
                }
            }
            {
                let [copies, joined] = [0, 1].map(|i| super::COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if copies > 0.0 {
                    tracing::info!(
                        "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                         (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                        if super::join_copies() { "on" } else { "off" }
                    );
                }
            }
            let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
            let picked_ms =
                crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
            let [twin_to_depth, twin_to_colour] =
                [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            let card = crate::shadow::card_stats();
            #[cfg(feature = "diagnostics")]
            let slow = crate::watch::slow_asks();
            let drops = crate::pipeline::take_drops();
            if !five {
                return;
            }
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            tracing::info!(
                "texture slots shown the neutral texture while their view is not made, since the start: {} unmade (memory another texture's, or gone), {} whose null view the host would have written",
                crate::descriptor::host::UNMADE_NEUTRAL.load(Ordering::Relaxed),
                crate::descriptor::host::NULL_NEUTRAL.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest] =
                    [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            tracing::info!(
                "slots of textures made while lists sent before them ran, shown once those had run (VICTORY_SHOW_NEW_LATER={}), since the start: {}",
                u8::from(crate::descriptor::host::show_new_later()),
                crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
            );
            {
                let th = [0, 1, 2, 3, 4, 5, 6].map(|i| crate::descriptor::host::TEX_HEALTH[i].load(Ordering::Relaxed));
                tracing::info!(
                    "TEX_HEALTH (totals): flip_ok={} flip_none_req={} flip_unmap_req={} flip_stale={} neutral={} null_no_room={} null_unmapped={} null_stale={} refused_no_room={} ahead_req={} recheck_chg={} views={}/{} deferred={}",
                    th[5],
                    th[0],
                    th[1],
                    th[6],
                    crate::descriptor::host::neutral_hits(),
                    th[2],
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    th[4],
                    th[3],
                    crate::draw::HEAP_TEXTURES_RECHECKED[1].load(Ordering::Relaxed),
                    crate::descriptor::views_len(),
                    crate::descriptor::VIEWS_GEN_CAP,
                    crate::draw::heap_textures_deferred()
                );
            }
            tracing::info!(
                "textures blurry instead of black (VICTORY_PRESSURE_LEVELS={}), since start: {} made without their largest levels, {} given them back, {} asks while still no room, {} queued now",
                crate::resource::pressure_levels(),
                crate::resource::REDUCED_COUNTS[0].load(Ordering::Relaxed),
                crate::resource::REDUCED_COUNTS[1].load(Ordering::Relaxed),
                crate::resource::REDUCED_COUNTS[2].load(Ordering::Relaxed),
                crate::resource::reduced_queued_len()
            );
            tracing::info!("textures shown, since the start (crate::texlate): {}", crate::texlate::line());
            if let Some(line) = crate::texstore::line() {
                tracing::info!("{line}");
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                let [l_tot, l_free, s_tot, s_free] = crate::pool::texture_pool_split_mb();
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}; pool split large {l_free}/{l_tot} MB free, small {s_free}/{s_tot} MB free",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the \
                     title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to \
                     plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped); \
                     {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({}) \
                     (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            tracing::info!("{}", super::send::report());
            {
                let made = super::MADE.each_ref().map(|m| m.load(Ordering::Relaxed));
                tracing::info!(
                    "host buffers by who makes them, since the start: {} upload buffers made ({} MB), of them alive now \
                     {} MB of list scratch, {} MB of the lists' other uploads, {} MB of what submissions send up \
                     (the rest is not counted alive); {} shared buffers made ({} MB) and {} card buffers made ({} MB), \
                     neither counted alive",
                    made[0],
                    made[1] >> 20,
                    super::ALIVE[2].load(Ordering::Relaxed) >> 20,
                    super::ALIVE[7].load(Ordering::Relaxed) >> 20,
                    super::send::alive_bytes() >> 20,
                    made[2],
                    made[3] >> 20,
                    made[4],
                    made[5] >> 20,
                );
            }
            crate::wc::log(wc_sample);
            crate::census::log();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms; \
                 texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with \
                 unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x, \
                 unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                super::traffic::line(copy_stats_frames);
                crate::copystat::log(copy_stats_frames);
            }
            for (why, n) in drops.iter().take(40) {
                tracing::info!(
                    "dropped {:.1}/frame without a host pipeline: {why}",
                    *n as f64 / frames
                );
            }
        });
        if !update_caption {
            return;
        }
        if self.caption.is_none() {
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = if crate::framegen::active() {
            format!(" | VIctory {fps:.0} native / {:.0} FG {ms:.1} ms/frame {draws:.0} draws/frame", fps * 2.0)
        } else {
            format!(" | VIctory {fps:.0} native {ms:.1} ms/frame {draws:.0} draws/frame")
        };
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // 用 `Arc<(Mutex, Condvar)>` + `BELOW_NORMAL` 取代 100ms 轮询，先构造 `Arc` 克隆移入后台线程杜绝启动竞态，
        // 且呈现线程仅 `try_lock` 绝不阻塞。
        type CaptionGate = std::sync::Arc<(Mutex<Option<(usize, Vec<u16>)>>, Condvar)>;
        static CAPTION_GATE: OnceLock<CaptionGate> = OnceLock::new();
        let gate = CAPTION_GATE.get_or_init(|| {
            let gate: CaptionGate = std::sync::Arc::new((Mutex::new(None), Condvar::new()));
            let worker_gate = std::sync::Arc::clone(&gate);
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(move || {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: 仅设置标题更新后台线程自身优先级。
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                    let (lock, cv) = &*worker_gate;
                    loop {
                        let (hwnd, text) = {
                            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(next) = slot.take() {
                                    break next;
                                }
                                slot = cv.wait(slot).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        // SAFETY: a window handle and a NUL-terminated text.
                        unsafe {
                            let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                        }
                    }
                });
            gate
        });
        if let Ok(mut slot) = gate.0.try_lock() {
            *slot = Some((hwnd.0 as usize, text));
            drop(slot);
            gate.1.notify_one();
        }
    }
}

#[cfg(test)]
mod present_status_tests {
    use super::{DisplayPacing, FramePacingStats, HWND, Meter};
    use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL, S_OK};

    #[test]
    fn the_meter_counts_successful_presents_across_a_failure() {
        let mut meter = Meter::new();
        let hwnd = HWND::default();
        assert!(meter.record_present(hwnd, S_OK));
        assert!(!meter.record_present(hwnd, DXGI_STATUS_OCCLUDED));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(meter.record_present(hwnd, S_OK));
        assert_eq!(meter.frames, 2);
        assert_eq!(meter.last_present, S_OK);
    }

    #[test]
    fn frame_pacing_stats_computes_percentiles_low1_and_spikes() {
        assert!(FramePacingStats::compute(&[]).is_none());
        let mut samples = vec![30.0f32; 95];
        samples.extend([55.0, 60.0, 70.0, 110.0, 150.0]);
        let s = FramePacingStats::compute(&samples).unwrap();
        assert_eq!(s.count, 100);
        assert!((s.p50_ms - 30.0).abs() < 1e-6);
        assert!((s.p95_ms - 30.0).abs() < 1e-6);
        assert!((s.p99_ms - 110.0).abs() < 1e-6);
        assert!((s.low1_ms - 150.0).abs() < 1e-6);
        assert!((s.max_ms - 150.0).abs() < 1e-6);
        assert_eq!(s.spikes_50, 5);
        assert_eq!(s.spikes_100, 2);
    }

    #[test]
    fn display_pacing_tracks_gen_and_real_flips_and_skips_plain_only_windows() {
        let mut dp = DisplayPacing::new();
        let t0 = dp.since;
        // Plain-only 5 s window (no generated flips) resets without emitting.
        for i in 1..=100 {
            let at = t0 + std::time::Duration::from_millis(i * 50);
            assert!(dp.record_at(at, false).is_none());
        }
        // Alternating gen/real flips every 25 ms over 5 s emits displayed pacing (40 FPS).
        let base = t0 + std::time::Duration::from_millis(5000);
        let mut emitted = None;
        for i in 1..=200 {
            let at = base + std::time::Duration::from_millis(i * 25);
            if let Some(batch) = dp.record_at(at, i % 2 == 1) {
                emitted = Some(batch);
            }
        }
        let (gen_flips, samples) = emitted.expect("active Direct FG window must emit display pacing");
        assert_eq!(gen_flips, 100);
        let s = FramePacingStats::compute(&samples).unwrap();
        assert!((s.avg_ms - 25.0).abs() < 0.2);
        assert!((s.low1_ms - 25.0).abs() < 0.2);
    }
}
