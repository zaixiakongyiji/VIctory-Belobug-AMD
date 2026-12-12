//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;
/// 线程局部 `Notes` 缓冲保留容量上限，避免偶发大帧长期占用内存。
const TLS_NOTES_CAP_LIMIT: usize = 4096;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back()
    })
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
/// 8C/16T 及以下逻辑核默认收敛为 3（2 名工作线程 + 调用线程），防止与主录制/薄列表争抢逻辑核。
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked
            .unwrap_or_else(|| {
                let cpus = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
                if cpus <= 16 { 3 } else { (cpus / 4).clamp(3, 4) }
            })
            .clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; `VICTORY_LAND_SKIP=1`, off by default: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    pub(crate) const COUNT: usize = 26;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
    );
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
}

/// Threads kept for landing, and the work they are at.
struct Pool {
    state: Mutex<State>,
    more: Condvar,
    idle: Condvar,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
    next: AtomicUsize,
    stop: AtomicBool,
}

struct State {
    /// What to do with each number below `count`.
    work: Option<Work>,
    count: usize,
    generation: u64,
    /// Helpers inside a batch.
    running: usize,
    panicked: bool,
}

#[derive(Clone, Copy)]
enum Work {
    Plain(*const (dyn Fn(usize) + Sync)),
    WithNotes(*const (dyn Fn(usize, &mut Notes) + Sync)),
}

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::run_batch` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

thread_local! {
    /// 线程局部 `Notes` 复用缓冲，消除每作业重复分配 3 个 `Vec`。
    static TLS_NOTES: RefCell<Notes> = const { RefCell::new(Notes::new()) };
}

/// 线程局部 `Notes` 的 RAII 借用守卫：正常完成时统一刷新并归还容量，
/// 发生 panic 时先冲刷已完成统计并强制清空原始指针防悬挂，再归还空容器。
struct TlsNotesGuard {
    notes: Notes,
}

impl TlsNotesGuard {
    fn take() -> Self {
        let notes = TLS_NOTES.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self { notes }
    }

    fn flush_and_finish(mut self) {
        self.notes.flush();
        // `Drop` 归还已清空的缓冲区容量到 TLS。
    }
}

impl Drop for TlsNotesGuard {
    fn drop(&mut self) {
        self.notes.flush_stats();
        self.notes.clear_all();
        self.notes.trim_capacity(TLS_NOTES_CAP_LIMIT);
        let returned = std::mem::take(&mut self.notes);
        let _ = TLS_NOTES.try_with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.pages.capacity() < returned.pages.capacity()
                || slot.spans.capacity() < returned.spans.capacity()
                || slot.landed.capacity() < returned.landed.capacity()
            {
                *slot = returned;
            }
        });
    }
}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn new(name: &'static str, threads: usize) -> &'static Pool {
        Pool::with_priority(name, threads, true)
    }

    fn with_priority(name: &'static str, threads: usize, raised: bool) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { work: None, count: 0, generation: 0, running: 0, panicked: false }),
            more: Condvar::new(),
            idle: Condvar::new(),
            turn: Mutex::new(()),
            threads,
            next: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if name == "victory-land" {
                    crate::cores::keep_helper_on_fast_cores(name);
                } else {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                pool.help(raised)
            });
        }
        pool
    }

    fn help(&self, raised: bool) {
        // Only pools that the submit/relay critical path waits for run at
        // elevated priority; background list-descriptor workers stay at normal
        // priority so they never preempt `victory-submit` on 6-core CPUs.
        let mut priority = raised.then(crate::cores::Priority::new);
        let mut last_gen = 0u64;
        let mut state = self.state();
        loop {
            let (work, count, epoch) = loop {
                if let Some(work) = state.work
                    && state.generation != last_gen
                {
                    let (count, epoch) = (state.count, state.generation);
                    state.running += 1;
                    break (work, count, epoch);
                }
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
            };
            last_gen = epoch;
            drop(state);

            if let Some(p) = &mut priority {
                p.keep();
            }
            let panicked = self.run_worker(work, count, true).is_err();
            if panicked {
                self.stop.store(true, Ordering::Release);
            }

            state = self.state();
            state.running -= 1;
            state.panicked |= panicked;
            if state.running == 0 {
                self.idle.notify_all();
            }
        }
    }

    fn run_worker(&self, work: Work, count: usize, span: bool) -> std::thread::Result<()> {
        match work {
            Work::Plain(f) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                if self.stop.load(Ordering::Acquire) {
                    break;
                }
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let working = span.then(|| crate::timeline::span("a landing's job"));
                // SAFETY: 调用方 `run_batch` 在所有工作线程退出前不会返回。
                unsafe { (*f)(i) };
                if let Some(w) = working {
                    w.end();
                }
            })),
            Work::WithNotes(f) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut guard = TlsNotesGuard::take();
                loop {
                    if self.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let i = self.next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    let working = span.then(|| crate::timeline::span("a landing's job"));
                    // SAFETY: 调用方 `run_batch` 在所有工作线程退出前不会返回，
                    // 且 `flush_and_finish` 在本批次结束前完成，所有 `Shadow` 指针均有效。
                    unsafe { (*f)(i, &mut guard.notes) };
                    if let Some(w) = working {
                        w.end();
                    }
                }
                guard.flush_and_finish();
            })),
        }
    }

    fn run_batch(&self, count: usize, work: Work) {
        let _spread = crate::timeline::span("landing: spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.next.store(0, Ordering::Relaxed);
        self.stop.store(false, Ordering::Release);
        {
            let mut state = self.state();
            state.generation = state.generation.wrapping_add(1);
            (state.work, state.count, state.panicked) = (Some(work), count, false);
        }
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = self.run_worker(work, count, false);
        if ran.is_err() {
            self.stop.store(true, Ordering::Release);
        }
        let mut state = self.state();
        // (After a panic or batch end: nothing more is begun.)
        state.work = None;
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before no helper is inside `f` and none can enter.
        let work = Work::Plain(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        self.run_batch(count, work);
    }

    /// 并行分发 `0..count`，每个工作线程复用本地 `Notes` 并在批次结束时统一刷入一次，
    /// 将 `watch::landed_beside` 锁竞争、统计聚合与 `Vec` 临时分配按线程数收敛。
    fn each_with_notes(&self, count: usize, f: &(dyn Fn(usize, &mut Notes) + Sync)) {
        if count == 0 {
            return;
        }
        if count < 2 || self.threads < 2 {
            let mut guard = TlsNotesGuard::take();
            for i in 0..count {
                f(i, &mut guard.notes);
            }
            guard.flush_and_finish();
            return;
        }
        // SAFETY: 同 `each`，`run_batch` 返回前所有工作线程均已退出且完成 `Notes::flush`。
        let work = Work::WithNotes(unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize, &mut Notes) + Sync + '_),
                *const (dyn Fn(usize, &mut Notes) + Sync + 'static),
            >(f)
        });
        self.run_batch(count, work);
    }
}

fn land_pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new("victory-land", threads()))
}

/// [`Pool::each`] on the threads kept for landing（亦供 `texback::flush` 多回读纹理并行瓦片化复用）。
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    land_pool().each(count, f);
}

/// [`Pool::each_with_notes`] on the threads kept for landing.
pub(crate) fn each_with_notes(count: usize, f: &(dyn Fn(usize, &mut Notes) + Sync)) {
    land_pool().each_with_notes(count, f);
}

/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, scales with CPU cores: 4 on 6C/12T up to 6 on
/// 18+ threads, preventing elevated-priority oversubscription of `victory-submit`).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
        let default = if cpus <= 16 { 3 } else { (cpus / 3).clamp(3, 6) };
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        Pool::with_priority("victory-under", threads.clamp(1, 16), true)
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`；8C/16T 及以下收敛为 records=3 / views=2，
/// 防止后台辅助池超额抢占关键提交与主渲染线程)。
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let cpus = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
            let default = if records {
                if cpus <= 16 { 3 } else { (cpus / 3).clamp(3, 6) }
            } else if cpus <= 16 {
                2
            } else {
                (cpus / 4).clamp(2, 3)
            };
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
            Pool::with_priority(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16), records)
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    for group in order.chunk_by_mut(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        group.sort_unstable_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for &i in group.iter() {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// about [`JOB`] bytes that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= JOB && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| {
            *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1)
        })
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]),
/// together with per-job batched piece statistics so landing threads do not
/// contend on global atomic counters once per piece.
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
    pieces: u64,
    beside: u64,
    direct: u64,
    new_pieces: u64,
    stat_pages: u64,
    new_pages: u64,
    new_blocks: u64,
    dwords: u64,
    missing: u64,
    put_pieces: u64,
    put_bytes: u64,
}

// SAFETY: the pointers are used by the job that has the notes, in `flush`.
unsafe impl Send for Notes {}

impl Notes {
    const fn new() -> Self {
        Self {
            pages: Vec::new(),
            spans: Vec::new(),
            landed: Vec::new(),
            pieces: 0,
            beside: 0,
            direct: 0,
            new_pieces: 0,
            stat_pages: 0,
            new_pages: 0,
            new_blocks: 0,
            dwords: 0,
            missing: 0,
            put_pieces: 0,
            put_bytes: 0,
        }
    }

    fn clear_all(&mut self) {
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
    }

    fn trim_capacity(&mut self, cap: usize) {
        if self.pages.capacity() > cap {
            self.pages.shrink_to(cap);
        }
        if self.spans.capacity() > cap {
            self.spans.shrink_to(cap);
        }
        if self.landed.capacity() > cap {
            self.landed.shrink_to(cap);
        }
    }

    fn flush_stats(&mut self) {
        if self.pieces == 0 {
            return;
        }
        count(stat::PIECES, std::mem::take(&mut self.pieces));
        if self.beside != 0 {
            count(stat::BESIDE, std::mem::take(&mut self.beside));
        }
        if self.direct != 0 {
            count(stat::DIRECT, std::mem::take(&mut self.direct));
        }
        if self.new_pieces != 0 {
            count(stat::NEW_PIECES, std::mem::take(&mut self.new_pieces));
        }
        if self.stat_pages != 0 {
            count(stat::PAGES, std::mem::take(&mut self.stat_pages));
        }
        if self.new_pages != 0 {
            count(stat::NEW_PAGES, std::mem::take(&mut self.new_pages));
        }
        if self.new_blocks != 0 {
            count(stat::NEW_BLOCKS, std::mem::take(&mut self.new_blocks));
        }
        if self.dwords != 0 {
            count(stat::DWORDS, std::mem::take(&mut self.dwords));
        }
        if self.missing != 0 {
            count(stat::MISSING, std::mem::take(&mut self.missing));
        }
        if self.put_pieces != 0 {
            crate::shadow::PUT[0].fetch_add(std::mem::take(&mut self.put_pieces), Ordering::Relaxed);
        }
        if self.put_bytes != 0 {
            crate::shadow::PUT[2].fetch_add(std::mem::take(&mut self.put_bytes), Ordering::Relaxed);
        }
    }
}

impl Drop for Notes {
    fn drop(&mut self) {
        self.flush_stats();
    }
}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Notes {
    /// At the end of a job: what it wrote beside the guards is noted.
    pub(crate) fn flush(&mut self) {
        self.flush_stats();
        if self.pages.is_empty() {
            self.clear_all();
            return;
        }
        let noting = std::time::Instant::now();
        let (now, blocks) = crate::watch::landed_beside(&self.pages, &self.spans);
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        if taken() {
            if self.landed.len() > 8 {
                self.landed.sort_unstable_by_key(|l| l.0);
                for (block, before) in blocks {
                    let start = self.landed.partition_point(|l| l.0 < block);
                    let mut through = self.landed[start..].iter().take_while(|l| l.0 == block).map(|l| l.1);
                    let Some(copy) = through.next() else {
                        continue;
                    };
                    if !copy.is_null() && through.all(|other| other == copy) {
                        // SAFETY: the job holds its copies until this is done.
                        let copy = unsafe { &*copy };
                        TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                    }
                }
            } else {
                for (block, before) in blocks {
                    let mut through = self.landed.iter().filter(|l| l.0 == block).map(|l| l.1);
                    let Some(copy) = through.next() else {
                        continue;
                    };
                    if !copy.is_null() && through.all(|other| other == copy) {
                        // SAFETY: the job holds its copies until this is done.
                        let copy = unsafe { &*copy };
                        TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                    }
                }
            }
        }
        self.clear_all();
        spent(stat::NOTES, noting);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's.
    unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), copy) }
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    let Some(end) = parts.last().map(|p| p.1) else {
        return 0;
    };
    // From here until the piece is put the runtime changes no mapping: our
    // view's address stays where the title sees `title`. Not waited for: if
    // a change is under way, what the record of the views says now does
    // ([`anytime`]), or the title's own address.
    let reading = beside.then(crate::watch::title_memory_reading_now).flatten();
    let beside = if reading.is_some() || beside && anytime() { crate::inplace::beside(title, end) } else { None };
    notes.pieces += 1;
    if beside.is_some() {
        notes.beside += 1;
    } else {
        notes.direct += 1;
    }
    // The pages that differ, before any is written: none, and the guard
    // stays; else it is opened once for the piece.
    let mut differing = [true; BLOCK / PAGE + 1];
    let base = title / PAGE;
    if beside.is_none() {
        drop(reading);
        differing.fill(false);
        for_pages(title, parts, |from, n| {
            // SAFETY: the caller's.
            if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                differing[(title + from) / PAGE - base] = true;
            }
        });
        let Some(first) = differing.iter().position(|&d| d) else {
            for_pages(title, parts, |_, _| notes.stat_pages += 1);
            return 0;
        };
        let last = differing.iter().rposition(|&d| d).unwrap_or(first);
        let (from, to) = (((base + first) * PAGE).max(title), ((base + last + 1) * PAGE).min(title + end));
        let opening = std::time::Instant::now();
        crate::watch::landing(from, to - from);
        spent(stat::NOTES, opening);
    }
    let into = beside.unwrap_or(title);
    let since = if beside.is_none() { crate::watch::changes() } else { 0 };
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0, 0u64, 0, 0, 0);
    let mut span: Option<(usize, usize)> = None;
    for_pages(title, parts, |from, n| {
        pages += 1;
        if !differing[(title + from) / PAGE - base] {
            return;
        }
        // `beside` 路径未做前序整页过滤：用 128 B AVX2 `safecopy::differ` 快速跳过无变化页，
        // 避免无谓进入 `victory_safe_merge` 逐 32 B 循环；对有变化页首块即早退。
        // SAFETY: 同调用方契约，`[from, from + n)` 位于 `now`/`held` 有效区间内。
        if beside.is_some() && !unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
            return;
        }
        // SAFETY: the caller's; title memory, by an address that shows it
        // (`beside`) or the title's own.
        let merge = |take| unsafe { crate::safecopy::merge(into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take) };
        let mut done = merge(take && beside.is_some());
        if !done.there && beside.is_none() {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if beside.is_some() {
                let page = (title + from) / PAGE;
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            }
        }
    });
    if let Some((from, to)) = span {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
    }
    notes.new_pieces += u64::from(new_pages > 0);
    notes.stat_pages += pages;
    notes.new_pages += new_pages;
    notes.new_blocks += blocks;
    notes.dwords += dwords;
    notes.missing += missing;
    notes.put_pieces += u64::from(dwords > 0);
    notes.put_bytes += dwords * 4;
    dwords * 4
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod batch_notes_tests {
    use super::{Notes, Pool, piece_at};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn pool_each_with_notes_runs_lock_free_and_propagates_panics() {
        let pool = Pool::new("victory-test-land", 3);
        let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        pool.each_with_notes(hits.len(), &|i, notes| {
            hits[i].fetch_add(1, Ordering::Relaxed);
            // 验证 TLS `Notes` 可写且不触发真实 watch 刷新。
            notes.pages.reserve(16);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.each_with_notes(16, &|i, notes| {
                notes.landed.push((i, std::ptr::null()));
                if i == 5 {
                    panic!("expected test panic");
                }
            });
        }));
        assert!(panicked.is_err());

        // panic 后工作池仍保持健康可用，且 TLS `Notes` 已被 RAII 清空无悬挂指针残留。
        let sum = AtomicUsize::new(0);
        pool.each_with_notes(10, &|i, notes| {
            assert!(notes.landed.is_empty());
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn piece_direct_and_unchanged_skip_preserve_exact_byte_semantics() {
        assert!(crate::safecopy::on());
        let len = 8192usize;
        let mut title = vec![0xAAu8; len];
        let mut held = vec![0xAAu8; len];
        let mut now = held.clone();
        title[600..640].fill(0x11);
        title[4096..4128].fill(0x22);
        for i in 300..312 {
            now[i] = 0x70 + (i - 300) as u8;
        }
        for i in (4096 + 3900)..(4096 + 3916) {
            now[i] = 0xC0 + (i - (4096 + 3900)) as u8;
        }
        let mut expected_title = title.clone();
        for i in 0..len {
            if now[i] != held[i] {
                expected_title[i] = now[i];
            }
        }
        let mut notes = Notes::default();
        // SAFETY: 本地分配的 8 KiB 缓冲区。
        let put = unsafe {
            piece_at(
                title.as_mut_ptr() as usize,
                now.as_ptr(),
                held.as_mut_ptr(),
                &[(0, 1024), (2048, len)],
                true,
                &mut notes,
                false,
                std::ptr::null(),
            )
        };
        assert!(put > 0);
        assert_eq!(title, expected_title);
        assert_eq!(held[..1024], now[..1024]);
        assert_eq!(held[2048..], now[2048..]);
        let put_again = unsafe {
            piece_at(
                title.as_mut_ptr() as usize,
                now.as_ptr(),
                held.as_mut_ptr(),
                &[(0, 1024), (2048, len)],
                true,
                &mut notes,
                false,
                std::ptr::null(),
            )
        };
        assert_eq!(put_again, 0);
    }
}
