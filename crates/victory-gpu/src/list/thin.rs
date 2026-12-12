//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// 每次移交翻译线程的命令流字数（16 KiB，降低高频块切分与锁唤醒）。
const CHUNK: usize = 2048;
/// 单线程本地命令流缓冲池容量上限，减少录制/翻译线程对全局 `WORDS` 互斥锁的争抢。
const LOCAL_WORDS_LIMIT: usize = 8;
/// 从全局 `WORDS` 批量拉取到本地池的块数。
const LOCAL_WORDS_REFILL: usize = 4;

thread_local! {
    /// 线程局部命令流块缓存，避免录制与翻译循环高频争抢全局 `WORDS` 锁。
    static LOCAL_WORDS: RefCell<Vec<Vec<u64>>> = const { RefCell::new(Vec::new()) };
    /// 翻译工作线程复用的出队批次暂存，避免每次 `Recording::run` 分配临时 `Vec`。
    static WORKER_BATCH: RefCell<Vec<Vec<u64>>> = const { RefCell::new(Vec::new()) };
}

fn take_words() -> Vec<u64> {
    if let Some(buf) = LOCAL_WORDS.with(|pool| pool.borrow_mut().pop()) {
        return buf;
    }
    let mut fetched: Vec<Vec<u64>> = Vec::with_capacity(LOCAL_WORDS_REFILL);
    {
        let mut global = held(&WORDS);
        for _ in 0..LOCAL_WORDS_REFILL {
            let Some(buf) = global.pop() else { break };
            fetched.push(buf);
        }
    }
    if let Some(first) = fetched.pop() {
        if !fetched.is_empty() {
            LOCAL_WORDS.with(|pool| {
                let mut local = pool.borrow_mut();
                for buf in fetched {
                    if local.len() < LOCAL_WORDS_LIMIT {
                        local.push(buf);
                    }
                }
            });
        }
        return first;
    }
    Vec::with_capacity(CHUNK + 256)
}

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
        let words = std::mem::take(&mut self.words);
        if words.capacity() > 0 {
            give_back(std::iter::once(words));
        }
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        if self.words.capacity() == 0 {
            self.words = take_words();
        }
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.reserve(1 + args.len());
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    #[inline]
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let mut blob_words = 0usize;
        for blob in blobs {
            blob_words += blob.len().div_ceil(8);
        }
        let payload = args.len() + blob_words;
        self.words.reserve(1 + payload);
        self.words.push(op | (payload as u64) << 16);
        self.words.extend_from_slice(args);
        for blob in blobs {
            if blob.is_empty() {
                continue;
            }
            let words = blob.len().div_ceil(8);
            let from = self.words.len();
            // SAFETY: 已预留足够容量；仅清零非 8 字节对齐尾部字，避免整块先清零再覆盖。
            unsafe {
                let dst = self.words.as_mut_ptr().add(from);
                if blob.len() & 7 != 0 {
                    dst.add(words - 1).write(0);
                }
                std::ptr::copy_nonoverlapping(blob.as_ptr(), dst.cast::<u8>(), blob.len());
                self.words.set_len(from + words);
            }
        }
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// 直接写入 `TARGETS` 命令与视图记录，省去栈上 `[0u64; RECORD * 9]` 全清零与二次拷贝。
    fn put_targets(&mut self, count: usize, handles: *const u64, one_range: i32, depth: u64) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let record_words = (count + 1) * RECORD;
        let payload = 3 + record_words;
        self.words.reserve(1 + payload);
        let header_at = self.words.len();
        self.words.push(TARGETS | (payload as u64) << 16);
        self.words.push(count as u64);
        self.words.push(0); // present 占位，循环中回填
        self.words.push(u64::from(depth != 0));
        let mut present = 0u64;
        for i in 0..count {
            // SAFETY: the title passes `count` handles, or the first of a range
            // of views of 128 bytes.
            let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
            present |= u64::from(handle != 0) << i;
            self.push_record(handle);
        }
        self.push_record(depth);
        self.words[header_at + 2] = present;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    #[inline]
    fn push_record(&mut self, handle: u64) {
        let from = self.words.len();
        self.words.reserve(RECORD);
        // SAFETY: 已预留 `RECORD` 字容量；若 `handle == 0` 写入零记录，否则直接复制 `RtvRecord` 字节。
        unsafe {
            let dst = self.words.as_mut_ptr().add(from);
            if handle == 0 {
                std::ptr::write_bytes(dst, 0, RECORD);
            } else {
                let bytes = size_of::<RtvRecord>();
                if bytes & 7 != 0 {
                    dst.add(RECORD - 1).write(0);
                }
                std::ptr::copy_nonoverlapping(handle as *const u8, dst.cast::<u8>(), bytes);
            }
            self.words.set_len(from + RECORD);
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = take_words();
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            push_ready(recording.clone());
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
/// 全局单调录制序号与 `READY` 队列中最小活跃 `id` 原子镜像（用于队首优先派发与合作让出）。
static NEXT_RECORDING_ID: AtomicU64 = AtomicU64::new(1);
static READY_MIN_ID: AtomicU64 = AtomicU64::new(u64::MAX);
static WORK: Condvar = Condvar::new();
/// 非队首列表连续执行多少块后检测是否存在更早队首列表待处理并合作让出重排。
const YIELD_CHUNKS: usize = 4;

fn push_ready_into(ready: &mut VecDeque<Arc<Recording>>, min_id: &AtomicU64, recording: Arc<Recording>) {
    let id = recording.id;
    ready.push_back(recording);
    min_id.fetch_min(id, Release);
}

fn push_ready(recording: Arc<Recording>) {
    {
        let mut ready = held(&READY);
        push_ready_into(&mut ready, &READY_MIN_ID, recording);
    }
    WORK.notify_one();
}

/// 从待翻译队列中取出 `id` 最小的队首录制并同步更新 `min_id` 镜像，避免远期列表饿死队首提交关键路径。
fn pop_lowest_ready(
    ready: &mut VecDeque<Arc<Recording>>,
    min_id: &AtomicU64,
) -> Option<Arc<Recording>> {
    if ready.is_empty() {
        min_id.store(u64::MAX, Release);
        return None;
    }
    let (best_idx, _) = ready.iter().enumerate().min_by_key(|(_, r)| r.id)?;
    let picked = ready.swap_remove_back(best_idx)?;
    let next_min = ready.iter().map(|r| r.id).min().unwrap_or(u64::MAX);
    min_id.store(next_min, Release);
    Some(picked)
}

/// `<= 16` 逻辑核默认 4 条薄列表录制线程（压低热锁与驱动跨核争用），`> 16` 逻辑核维持 8 条；
/// 显式设置 `VICTORY_THIN_THREADS` 时完整保留用户覆盖空间。
#[inline]
fn default_thin_threads(logical_cpus: usize) -> usize {
    if logical_cpus <= 16 { 4 } else { 8 }
}
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
const BACKS_MOST: usize = 512;

/// Active worker count translating thin recordings; unbounded during normal
/// operation, throttled during low commit or Shared GPU spikes so 4+ command
/// allocators never expand simultaneously into `E_OUTOFMEMORY`.
static ACTIVE_WORKERS: Mutex<usize> = Mutex::new(0);
static WORKER_DONE: Condvar = Condvar::new();

struct WorkPermit(bool);

impl WorkPermit {
    fn acquire() -> Self {
        let cap = crate::host::recording_concurrency_cap();
        if cap == usize::MAX {
            return WorkPermit(false);
        }
        let mut active = ACTIVE_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut spins = 0u32;
        while *active >= cap && spins < 2 {
            spins += 1;
            let (guard, _) = WORKER_DONE
                .wait_timeout(active, std::time::Duration::from_millis(15))
                .unwrap_or_else(|e| e.into_inner());
            active = guard;
            if *active < crate::host::recording_concurrency_cap() {
                break;
            }
        }
        *active += 1;
        WorkPermit(true)
    }
}

impl Drop for WorkPermit {
    fn drop(&mut self) {
        if self.0 {
            let mut active = ACTIVE_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
            *active = active.saturating_sub(1);
            WORKER_DONE.notify_one();
        }
    }
}

pub(crate) fn trim_backs(keep: usize) {
    let gone: Vec<usize> = {
        let mut backs = held(&BACKS);
        let n = backs.len().saturating_sub(keep);
        backs.drain(..n).collect()
    };
    for ptr in gone {
        // SAFETY: pointers in `BACKS` are owned boxed `List`s.
        unsafe { drop(Box::from_raw(ptr as *mut List)) };
    }
}
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    id: u64,
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            id: NEXT_RECORDING_ID.fetch_add(1, Relaxed),
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(self: &Arc<Self>) {
        /// 退出 `Recording::run` 时一次性合并刷出 `STATS[0..3]`，减少多轮块循环的跨核原子写争用（`#511`）。
        struct StatsFlush {
            calls: u64,
            micros: u64,
            closed: u64,
        }
        impl Drop for StatsFlush {
            fn drop(&mut self) {
                // 无论正常退出、协作让出还是 panic unwind，均立即释放 TLS 中缓存的 `ID3D12GraphicsCommandList7` 强引用。
                crate::indirect::batch::clear_list7_cache();
                if self.calls != 0 {
                    STATS[0].fetch_add(self.calls, Relaxed);
                }
                if self.micros != 0 {
                    STATS[1].fetch_add(self.micros, Relaxed);
                }
                if self.closed != 0 {
                    STATS[2].fetch_add(self.closed, Relaxed);
                }
            }
        }

        let mut back: This = std::ptr::null();
        let mut batch = WORKER_BATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        let mut stats = StatsFlush { calls: 0, micros: 0, closed: 0 };
        let mut chunks_this_turn = 0usize;
        loop {
            batch.clear();
            let mut yield_now = false;
            let need_back = {
                let mut inner = held(&self.inner);
                if inner.chunks.is_empty() {
                    inner.scheduled = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    WORKER_BATCH.with(|cell| *cell.borrow_mut() = batch);
                    return;
                }
                let higher_waiting = !self.abandoned.load(Acquire)
                    && !inner.waiting_for_back
                    && READY_MIN_ID.load(Acquire) < self.id;
                if higher_waiting {
                    if chunks_this_turn >= YIELD_CHUNKS {
                        // 保持 `inner.scheduled = true` 并重回 `READY`，确保不会漏调或并发双跑。
                        yield_now = true;
                        false
                    } else {
                        let take = (YIELD_CHUNKS - chunks_this_turn).min(inner.chunks.len());
                        batch.extend(inner.chunks.drain(..take));
                        if back.is_null() {
                            back = inner.back as This;
                        }
                        back.is_null()
                    }
                } else {
                    batch.extend(inner.chunks.drain(..));
                    if back.is_null() {
                        back = inner.back as This;
                    }
                    back.is_null()
                }
            };
            if yield_now {
                WORKER_BATCH.with(|cell| *cell.borrow_mut() = batch);
                push_ready(self.clone());
                return;
            }
            let _permit = WorkPermit::acquire();
            if need_back {
                if crate::host::emergency_pressure()
                    && let Some(host) = crate::host::host()
                {
                    host.maybe_emergency_reclaim("thin recording back_list pressure");
                }
                // 在 `inner` 锁外获取底层复用列表，消除与 `BACKS` / D3D12 列表创建的嵌套锁竞争。
                back = back_list(self.kind);
                held(&self.inner).back = back as usize;
            }
            let began = std::time::Instant::now();
            let (mut total_calls, mut closed) = (0u64, false);
            {
                let _count_batch = super::begin_count_batch();
                for chunk in &batch {
                    let (calls, done) = translate(back, chunk, || self.abandoned.load(Acquire));
                    total_calls += calls;
                    if done {
                        closed = true;
                    }
                }
            }
            chunks_this_turn += batch.len();
            stats.calls += total_calls;
            stats.micros += began.elapsed().as_micros() as u64;
            if closed {
                let (kept, done_now) = {
                    let mut inner = held(&self.inner);
                    inner.closed = true;
                    let kept = std::mem::take(&mut inner.kept);
                    let done_now = inner.chunks.is_empty();
                    if done_now {
                        inner.scheduled = false;
                    }
                    self.done.store(true, Release);
                    self.moved.notify_all();
                    (kept, done_now)
                };
                give_back(kept.into_iter().chain(batch.drain(..)));
                stats.closed += 1;
                crate::queue::line_moved();
                if done_now {
                    WORKER_BATCH.with(|cell| *cell.borrow_mut() = batch);
                    return;
                }
            } else {
                let should_yield = {
                    let mut inner = held(&self.inner);
                    inner.kept.append(&mut batch);
                    !inner.chunks.is_empty()
                        && chunks_this_turn >= YIELD_CHUNKS
                        && !self.abandoned.load(Acquire)
                        && !inner.waiting_for_back
                        && READY_MIN_ID.load(Acquire) < self.id
                };
                if should_yield {
                    WORKER_BATCH.with(|cell| *cell.borrow_mut() = batch);
                    push_ready(self.clone());
                    return;
                }
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)));
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            let limit = if crate::host::emergency_pressure() { 2 } else { BACKS_MOST };
            let mut backs = held(&BACKS);
            if backs.len() < limit {
                backs.push(inner.back);
            } else {
                drop(backs);
                // SAFETY: owned boxed `List`.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
        }
    }
}

fn give_back(streams: impl IntoIterator<Item = Vec<u64>>) {
    let max_cap = 16 * CHUNK;
    let mut spill: Vec<Vec<u64>> = Vec::new();
    let _ = LOCAL_WORDS.try_with(|pool| {
        let mut local = pool.borrow_mut();
        for mut s in streams {
            if s.capacity() == 0 || s.capacity() > max_cap {
                continue;
            }
            s.clear();
            if local.len() < LOCAL_WORDS_LIMIT {
                local.push(s);
            } else {
                spill.push(s);
            }
        }
    });
    if !spill.is_empty() {
        let mut words = held(&WORDS);
        for s in spill {
            if words.len() >= 1024 {
                break;
            }
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(8);
    let threads = std::env::var("VICTORY_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| default_thin_threads(cpus))
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match pop_lowest_ready(&mut ready, &READY_MIN_ID) {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect()
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    let mut inner = held(&recording.inner);
    if inner.scheduled {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

#[inline(always)]
fn arg(w: &[u64], idx: usize) -> u64 {
    w.get(idx).copied().unwrap_or(0)
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later. Generates contiguous `const` opcodes so
/// [`translate`] inlines them as a dense jump table.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        #[allow(clippy::upper_case_acronyms, non_upper_case_globals)]
        mod plain_op {
            use super::Plain;
            $(pub(super) const $op: u64 = Plain::$op as u64;)*
        }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(plain_op::$op, &[$(Word::word($a)),*]);
        })*
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    front(this).put_targets(count, handles, one_range, depth);
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// 从命令流字切片构造连续元素只读切片（空时返回空切片）。
#[inline]
fn items_at<T>(w: &[u64], from: usize, count: usize) -> &[T] {
    let ptr = at::<T>(w, from, count);
    if ptr.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: 写入流时已按 `count * size_of::<T>()` 拷贝有效字节。
    unsafe { std::slice::from_raw_parts(ptr, count) }
}

/// 合并连续相邻的 `Plain::RESOLVE_QUERIES`（`kind == 0 || 1` 遮挡查询）命令，
/// 严格止步于 `calls & 63 == 63`（不跨越 `left()` 抢占检查边界）且仅在目标缓冲范围内合并（`#809`）。
#[inline]
fn coalesce_resolve_queries(
    stream: &[u64],
    i: &mut usize,
    calls: &mut u64,
    kind: u32,
    buffer: This,
    (offset, mut count, size): (u64, u32, u64),
) -> u32 {
    if kind > 1 || count == 0 {
        return count;
    }
    while (*calls & 63) != 63 && *i < stream.len() {
        let header = stream[*i];
        let (next_op, next_len) = (header & 0xffff, (header >> 16) as usize);
        if next_op != plain_op::RESOLVE_QUERIES || next_len < 6 || *i + 1 + next_len > stream.len() {
            break;
        }
        let nw = &stream[*i + 1..*i + 1 + next_len];
        let next_kind = u32::unword(arg(nw, 1));
        let next_count = u32::unword(arg(nw, 3));
        let next_buffer = This::unword(arg(nw, 4));
        let next_offset = u64::unword(arg(nw, 5));
        let Some(expected_offset) = u64::from(count).checked_mul(8).and_then(|b| offset.checked_add(b)) else {
            break;
        };
        if next_kind != kind || next_buffer != buffer || next_offset != expected_offset {
            break;
        }
        let Some(merged_count) = count.checked_add(next_count) else {
            break;
        };
        let Some(merged_end) = u64::from(merged_count)
            .checked_mul(8)
            .and_then(|b| offset.checked_add(b))
        else {
            break;
        };
        if merged_end > size {
            break;
        }
        count = merged_count;
        *i += 1 + next_len;
        *calls += 1;
    }
    count
}

/// 冷路径获取块级 `List::state` 守卫，避免热循环中 20 余个分支反复内联加锁与计时代码膨胀 I-cache。
#[cold]
#[inline(never)]
fn acquire_locked<'a>(list: This) -> Option<super::LockedState<'a>> {
    super::LockedState::acquire(list)
}

/// 释放块级 `List::state` 守卫（必要时使目标缓存失效），防重入死锁。
#[inline]
fn release_locked(locked: &mut Option<super::LockedState<'_>>, invalidate_targets: bool) {
    if let Some(mut guard) = locked.take()
        && invalidate_targets
    {
        guard.invalidate_targets();
    }
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0u64, false);
    let mut skip = left();
    // 块级持有 `List::state` 互斥锁：连续状态/绘制指令零重复加解锁，切入需重入 `List::state` 的命令前释放。
    let mut locked: Option<super::LockedState<'_>> = None;
    macro_rules! with_locked {
        (|$host:ident, $state:ident| $body:block) => {{
            if locked.is_none() {
                locked = acquire_locked(list);
            }
            if let Some(guard) = locked.as_mut() {
                let ($host, $state) = guard.parts();
                $body
            }
        }};
    }
    while i < stream.len() {
        let header = stream[i];
        let (op, len) = (header & 0xffff, (header >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls & 63 == 0 {
            skip = left();
            if skip {
                release_locked(&mut locked, false);
            }
        }
        if skip && op != UPLOAD && op != CLOSE && op != RESET {
            continue;
        }
        if op < Plain::END as u64 {
            match op {
                plain_op::TOPOLOGY => {
                    let v = u32::unword(arg(w, 0));
                    with_locked!(|h, s| { s.set_topology(h, v); });
                }
                plain_op::STENCIL_REF => {
                    let v = u32::unword(arg(w, 0));
                    with_locked!(|h, s| { s.set_stencil_ref(h, v); });
                }
                plain_op::DEPTH_BOUNDS => {
                    let (min, max) = (f32::unword(arg(w, 0)), f32::unword(arg(w, 1)));
                    with_locked!(|h, s| { s.set_depth_bounds(h, min, max); });
                }
                plain_op::COMPUTE_TABLE => {
                    let (slot, handle) = (u32::unword(arg(w, 0)), u64::unword(arg(w, 1)));
                    with_locked!(|_h, s| { s.set_table(true, slot, handle); });
                }
                plain_op::GRAPHICS_TABLE => {
                    let (slot, handle) = (u32::unword(arg(w, 0)), u64::unword(arg(w, 1)));
                    with_locked!(|_h, s| { s.set_table(false, slot, handle); });
                }
                plain_op::COMPUTE_CONSTANT => {
                    let (slot, value, offset) = (u32::unword(arg(w, 0)), u32::unword(arg(w, 1)), u32::unword(arg(w, 2)));
                    with_locked!(|_h, s| { s.set_constants(true, slot, &[value], offset); });
                }
                plain_op::GRAPHICS_CONSTANT => {
                    let (slot, value, offset) = (u32::unword(arg(w, 0)), u32::unword(arg(w, 1)), u32::unword(arg(w, 2)));
                    with_locked!(|_h, s| { s.set_constants(false, slot, &[value], offset); });
                }
                plain_op::COMPUTE_VIEW => {
                    let (slot, address) = (u32::unword(arg(w, 0)), u64::unword(arg(w, 1)));
                    with_locked!(|_h, s| { s.set_view(true, slot, address); });
                }
                plain_op::GRAPHICS_VIEW => {
                    let (slot, address) = (u32::unword(arg(w, 0)), u64::unword(arg(w, 1)));
                    with_locked!(|_h, s| { s.set_view(false, slot, address); });
                }
                plain_op::SET_PIPELINE => {
                    let pipeline = This::unword(arg(w, 0));
                    crate::pipeline::bound(pipeline);
                    with_locked!(|_h, s| { s.set_pipeline(pipeline); });
                }
                plain_op::DRAW => {
                    super::count_draw();
                    let (vertices, instances, first, first_instance) = (
                        u32::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                    );
                    with_locked!(|h, s| { s.draw(h, vertices, instances, first, first_instance); });
                }
                plain_op::DRAW_INDEXED => {
                    super::count_draw();
                    let (indices, instances, first, base, first_instance) = (
                        u32::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                        i32::unword(arg(w, 3)),
                        u32::unword(arg(w, 4)),
                    );
                    with_locked!(|h, s| { s.draw_indexed(h, indices, instances, first, base, first_instance); });
                }
                plain_op::DISPATCH => {
                    super::count_dispatch();
                    let (x, y, z) = (u32::unword(arg(w, 0)), u32::unword(arg(w, 1)), u32::unword(arg(w, 2)));
                    with_locked!(|h, s| { s.dispatch(h, x, y, z, 0); });
                }
                plain_op::DISPATCH_X => {
                    super::count_dispatch();
                    let (x, y, z, flags) = (
                        u32::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                    );
                    with_locked!(|h, s| { s.dispatch(h, x, y, z, flags); });
                }
                plain_op::DISPATCH_MESH => {
                    super::count_draw();
                    let (x, y, z) = (u32::unword(arg(w, 0)), u32::unword(arg(w, 1)), u32::unword(arg(w, 2)));
                    if y * z != 1 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
                    }
                    with_locked!(|h, s| { s.dispatch_mesh(h, x); });
                }
                plain_op::DISPATCH_MESH_X => {
                    super::count_draw();
                    let (x, indirect) = (u32::unword(arg(w, 0)), u64::unword(arg(w, 2)));
                    if indirect != 0 {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
                    } else {
                        with_locked!(|h, s| { s.dispatch_mesh(h, x); });
                    }
                }
                plain_op::EXECUTE_INDIRECT => {
                    if locked.is_none() {
                        locked = acquire_locked(list);
                    }
                    let parts = locked.as_mut().map(super::LockedState::parts);
                    super::execute_indirect_locked(
                        parts,
                        This::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        This::unword(arg(w, 2)),
                        u64::unword(arg(w, 3)),
                        This::unword(arg(w, 4)),
                        u64::unword(arg(w, 5)),
                    );
                }
                plain_op::RESOLVE_QUERIES => {
                    // `resolve_queries_resolved` 仅向 `deferred.writes` 登记查询回写，不触碰 `List::state`，保持锁跨过避免锁抖动。
                    let heap = This::unword(arg(w, 0));
                    let kind = u32::unword(arg(w, 1));
                    let first = u32::unword(arg(w, 2));
                    let count = u32::unword(arg(w, 3));
                    let buffer = This::unword(arg(w, 4));
                    let offset = u64::unword(arg(w, 5));
                    if let Some((data, size)) = crate::resource::buffer_bytes(buffer) {
                        let merged = coalesce_resolve_queries(
                            stream, &mut i, &mut calls, kind, buffer, (offset, count, size),
                        );
                        super::resolve_queries_resolved(list, data, size, kind, merged, offset);
                    } else {
                        let _ = (heap, first);
                    }
                }
                plain_op::COPY_BUFFER => {
                    release_locked(&mut locked, false);
                    super::copy_buffer_region(
                        list,
                        This::unword(arg(w, 0)),
                        u64::unword(arg(w, 1)),
                        This::unword(arg(w, 2)),
                        u64::unword(arg(w, 3)),
                        u64::unword(arg(w, 4)),
                    );
                }
                plain_op::COPY_RESOURCE => {
                    release_locked(&mut locked, true);
                    super::copy_resource(list, This::unword(arg(w, 0)), This::unword(arg(w, 1)));
                }
                plain_op::COPY_RESOURCE_X => {
                    release_locked(&mut locked, true);
                    super::copy_resource_x(
                        list,
                        This::unword(arg(w, 0)),
                        This::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                    );
                }
                plain_op::COPY_MEMORY => {
                    release_locked(&mut locked, false);
                    super::copy_memory(
                        list,
                        u64::unword(arg(w, 0)),
                        u64::unword(arg(w, 1)),
                        u64::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                    );
                }
                plain_op::RESOLVE => {
                    release_locked(&mut locked, true);
                    super::resolve(
                        list,
                        This::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        This::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                        u32::unword(arg(w, 4)),
                    );
                }
                plain_op::WRITE32 => {
                    release_locked(&mut locked, false);
                    super::write32(
                        list,
                        u64::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                    );
                }
                plain_op::WRITE64 => {
                    release_locked(&mut locked, false);
                    super::write64(
                        list,
                        u64::unword(arg(w, 0)),
                        u64::unword(arg(w, 1)),
                        u32::unword(arg(w, 2)),
                        u32::unword(arg(w, 3)),
                    );
                }
                plain_op::WAIT_VALUE => {
                    release_locked(&mut locked, false);
                    super::wait_value(
                        list,
                        u64::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u64::unword(arg(w, 2)),
                    );
                }
                plain_op::WAIT_VALUE64 => {
                    release_locked(&mut locked, false);
                    super::wait_value64(
                        list,
                        u64::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u64::unword(arg(w, 2)),
                    );
                }
                plain_op::SYNC => {
                    release_locked(&mut locked, true);
                    super::sync(
                        list,
                        u32::unword(arg(w, 0)),
                        u32::unword(arg(w, 1)),
                        u64::unword(arg(w, 2)),
                        u64::unword(arg(w, 3)),
                    );
                }
                _ => {}
            }
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            UPLOAD => {
                // `uploads` 与 `List::state` 锁域独立且不重入，无需释放块级状态守卫。
                // SAFETY: made by `allocate_upload`, named once.
                let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
                // SAFETY: a list of ours.
                let uploads = unsafe { &(*list.cast::<List>()).uploads };
                held(uploads).push(block);
            }
            RESET => {
                if let Some(mut guard) = locked.take() {
                    guard.discard_pending();
                }
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                release_locked(&mut locked, false);
                super::close(list);
                closed = true;
            }
            BARRIER => {
                release_locked(&mut locked, true);
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                release_locked(&mut locked, true);
                super::barrier_groups(list, n as u32, std::ptr::null());
            }
            VIEWPORTS => {
                let items = items_at::<D3D12_VIEWPORT>(w, 1, n);
                with_locked!(|h, s| { s.set_viewports(h, items); });
            }
            SCISSORS => {
                let items = items_at::<RECT>(w, 1, n);
                with_locked!(|h, s| { s.set_scissors(h, items); });
            }
            BLEND_FACTOR => {
                // SAFETY: `at` 仅在 `n > 0` 时返回指向 `[f32; 4]` 的有效指针。
                let factor = unsafe { at::<[f32; 4]>(w, 1, n).as_ref() };
                with_locked!(|h, s| { s.set_blend_factor(h, factor); });
            }
            HEAPS => {
                let items = items_at::<This>(w, 1, n);
                with_locked!(|_h, s| { s.set_heaps(items); });
            }
            COMPUTE_CONSTANTS => {
                let (slot, count, offset) = (w[0] as u32, w[1] as usize, (w[0] >> 32) as u32);
                let values = items_at::<u32>(w, 2, count);
                with_locked!(|_h, s| { s.set_constants(true, slot, values, offset); });
            }
            GRAPHICS_CONSTANTS => {
                let (slot, count, offset) = (w[0] as u32, w[1] as usize, (w[0] >> 32) as u32);
                let values = items_at::<u32>(w, 2, count);
                with_locked!(|_h, s| { s.set_constants(false, slot, values, offset); });
            }
            INDEX_BUFFER => {
                // SAFETY: `at` 仅在 `n > 0` 时返回指向 `IndexView` 的有效指针。
                let view = unsafe { at::<IndexView>(w, 1, n).as_ref() };
                with_locked!(|_h, s| { s.set_index_buffer(view); });
            }
            VERTEX_BUFFERS => {
                let (start, count) = (w[0] as u32, (w[0] >> 32) as u32);
                if w[1] != 0 {
                    let views = items_at::<VertexView>(w, 2, count as usize);
                    with_locked!(|_h, s| { s.set_vertex_buffers(start, views); });
                } else {
                    with_locked!(|_h, s| { s.clear_vertex_buffers(start, count); });
                }
            }
            TARGETS => {
                let n = n.min(8);
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                with_locked!(|h, s| { s.set_targets(h, &handles[..n], depth); });
            }
            CLEAR_RTV => {
                // `clear_rtv` 不锁 `List::state`，直接就地作废目标态缓存并保持块级锁免重复加解锁与计时。
                if let Some(guard) = locked.as_mut() {
                    guard.invalidate_targets();
                }
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                // `clear_dsv` 不锁 `List::state`，直接就地作废目标态缓存并保持块级锁免重复加解锁与计时。
                if let Some(guard) = locked.as_mut() {
                    guard.invalidate_targets();
                }
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                release_locked(&mut locked, true);
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    release_locked(&mut locked, false);
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn put_with_zeroes_partial_tail_on_reused_stream_buffer() {
        // 预先将回收缓冲填满非零脏数据再归还，验证 `put_with` 复用后尾部非 8 字节对齐字节严格清零。
        let dirty = vec![u64::MAX; 64];
        let ptr = dirty.as_ptr() as usize;
        let cap = dirty.capacity();
        give_back(std::iter::once(dirty));
        let reused = take_words();
        assert_eq!(reused.as_ptr() as usize, ptr);
        assert_eq!(reused.capacity(), cap);
        assert!(reused.is_empty());

        let mut f = Front {
            recording: Some(Arc::new(Recording::new(0))),
            words: reused,
            closed: false,
            submitted: false,
        };
        let odd_bytes = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        f.put_with(BLEND_FACTOR, &[1], &[&odd_bytes]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (BLEND_FACTOR, 2));
        assert_eq!(s[1], 1);
        assert_eq!(s[2], u64::from_le_bytes([0x11, 0x22, 0x33, 0x44, 0x55, 0, 0, 0]));
    }

    #[test]
    fn put_targets_matches_stream_layout_for_sparse_and_ranged_handles() {
        let slot0 = [0xA0u64; RECORD];
        let slot2 = [0xC2u64; RECORD];
        let depth_slot = [0xD9u64; RECORD];
        let handles = [slot0.as_ptr() as u64, 0u64, slot2.as_ptr() as u64];

        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put_targets(3, handles.as_ptr(), 0, depth_slot.as_ptr() as u64);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (TARGETS, (3 + 4 * RECORD) as u64));
        assert_eq!(s[1], 3);
        assert_eq!(s[2], 0b101); // 槽 0 与槽 2 非空，槽 1 为 0
        assert_eq!(s[3], 1); // depth 非空
        let w = &s[1..];
        assert_eq!(&w[3..3 + RECORD], &slot0);
        assert_eq!(&w[3 + RECORD..3 + 2 * RECORD], &[0u64; RECORD]);
        assert_eq!(&w[3 + 2 * RECORD..3 + 3 * RECORD], &slot2);
        assert_eq!(&w[3 + 3 * RECORD..3 + 4 * RECORD], &depth_slot);

        // `one_range != 0` 模式：按 128 B 步进读取连续描述符槽位。
        #[repr(align(16))]
        struct Slot([u64; 16]);
        let range = [Slot([0x11u64; 16]), Slot([0x22u64; 16])];
        let base_handle = range[0].0.as_ptr() as u64;
        f.put_targets(2, &base_handle, 1, 0);
        let s2 = std::mem::take(&mut f.words);
        assert_eq!((s2[0] & 0xffff, s2[0] >> 16), (TARGETS, (3 + 3 * RECORD) as u64));
        assert_eq!(s2[1], 2);
        assert_eq!(s2[2], 0b11);
        assert_eq!(s2[3], 0);
        let w2 = &s2[1..];
        assert_eq!(w2[3], 0x11u64);
        assert_eq!(w2[3 + RECORD], 0x22u64);
        assert_eq!(&w2[3 + 2 * RECORD..3 + 3 * RECORD], &[0u64; RECORD]);
    }

    #[test]
    fn coalesce_resolve_queries_merges_adjacent_and_respects_64_call_and_bounds() {
        let buf = 0x1234usize as This;
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        // 3 条连续遮挡查询 (offset 0, 8, 16) + 1 条越界 (offset 24, size=24)
        for off in [0u64, 8, 16, 24] {
            f.put(plain_op::RESOLVE_QUERIES, &[0, 0, 0, 1, Word::word(buf), off]);
        }
        let s = std::mem::take(&mut f.words);
        // 跳过第一条记录（header + 6 args = 7 words）
        let mut idx = 7;
        let mut calls = 1u64;
        let merged = coalesce_resolve_queries(&s, &mut idx, &mut calls, 0, buf, (0, 1, 24));
        assert_eq!(merged, 3, "must merge offsets 0, 8, 16 and stop before out-of-bounds offset 24");
        assert_eq!(idx, 21);
        assert_eq!(calls, 3);

        // 逼近 `calls & 63 == 63` 边界：calls = 62 时最多只合并 1 条即停，不跨越 64 检查点。
        let mut idx2 = 7;
        let mut calls2 = 62u64;
        let merged2 = coalesce_resolve_queries(&s, &mut idx2, &mut calls2, 0, buf, (0, 1, 64));
        assert_eq!(merged2, 2);
        assert_eq!(calls2, 63);
        assert_eq!(idx2, 14);
    }

    #[test]
    fn thin_default_threads_and_lowest_id_priority_queue() {
        assert_eq!(default_thin_threads(8), 4);
        assert_eq!(default_thin_threads(12), 4);
        assert_eq!(default_thin_threads(16), 4);
        assert_eq!(default_thin_threads(24), 8);
        assert_eq!(default_thin_threads(32), 8);

        let mut q = VecDeque::new();
        let min_id = AtomicU64::new(u64::MAX);
        let r1 = Arc::new(Recording::new(0));
        let r2 = Arc::new(Recording::new(0));
        let r3 = Arc::new(Recording::new(0));
        assert!(r1.id < r2.id && r2.id < r3.id);

        // 乱序入队后，队首最小 `id` 必须最先出队且 `min_id` 镜像精确同步。
        push_ready_into(&mut q, &min_id, r3.clone());
        assert_eq!(min_id.load(Acquire), r3.id);
        push_ready_into(&mut q, &min_id, r1.clone());
        assert_eq!(min_id.load(Acquire), r1.id);
        push_ready_into(&mut q, &min_id, r2.clone());
        assert_eq!(min_id.load(Acquire), r1.id);

        assert_eq!(pop_lowest_ready(&mut q, &min_id).map(|r| r.id), Some(r1.id));
        assert_eq!(min_id.load(Acquire), r2.id);
        assert_eq!(pop_lowest_ready(&mut q, &min_id).map(|r| r.id), Some(r2.id));
        assert_eq!(min_id.load(Acquire), r3.id);
        assert_eq!(pop_lowest_ready(&mut q, &min_id).map(|r| r.id), Some(r3.id));
        assert_eq!(min_id.load(Acquire), u64::MAX);
        assert!(pop_lowest_ready(&mut q, &min_id).is_none());
    }
}
