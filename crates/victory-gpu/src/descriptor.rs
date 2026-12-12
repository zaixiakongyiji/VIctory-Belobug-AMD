//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// 是否为放置于标题内存中的描述符堆（支持标题 CPU 字节级直写，不经描述符 API 拦截）。
    #[inline]
    pub(crate) fn is_placed(&self) -> bool {
        self.memory.is_none()
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            host.bump_slot_block(index);
            host.mirror(index, handle, false);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.bump_slot_block(index);
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// 无锁镜像：`SYNC_ROUNDS` 是否存在未完成的正式提交轮（`asked != done`）。
/// 每次持 `SYNC_ROUNDS.0` 互斥锁修改 `(asked, done)` 时同步更新，供后台清扫/排空以单次原子读实现微秒级抢占让出。
#[cfg(windows)]
static SYNC_ROUND_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 无锁镜像：已完成的最新正式同步轮号（`SYNC_ROUNDS.0.1`），供 `SyncedHeaps::drop` 零锁快返与短自旋检查。
#[cfg(windows)]
static SYNC_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `SyncedHeaps::drop` 阻塞条件变量前的有界短自旋上限（微秒），避免即将完成的同步轮无谓陷入内核睡眠。
#[cfg(windows)]
const SYNC_DROP_SPIN_US: u128 = 100;

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            // 强制保底 `ABOVE_NORMAL`，避免 `VICTORY_HELPER_PRIORITY=0` 时被普通后台线程饿死拖慢 `victory-submit`。
            {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                };
                // SAFETY: 仅提升当前 `victory-heap-sync` 线程优先级。
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            }
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    r.1 += 1;
                    SYNC_DONE.store(r.1, std::sync::atomic::Ordering::Release);
                    SYNC_ROUND_PENDING.store(is_round_pending(r.0, r.1), std::sync::atomic::Ordering::Release);
                    drop(r);
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            let mut last_kept_sweep: Option<std::time::Instant> = None;
            let mut copied_before_drainer = CopiedBeforeDrainer::default();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let _idle_p2 = crate::phase2_prof::span(crate::phase2_prof::t::HS_IDLE_WAIT);
                    // `port_journal` 开启时由提交入口直接按需预约轮次，不再每 4 ms 空唤醒抢占正式提交轮次。
                    let Some(every) = (!crate::port_journal::on())
                        .then(sync_early)
                        .flatten()
                        .filter(|_| last.elapsed().as_millis() < 500)
                    else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                crate::phase2_prof::inc(if asked {
                    crate::phase2_prof::c::HS_SUB_ROUNDS
                } else {
                    crate::phase2_prof::c::HS_EARLY_ROUNDS
                });
                let early = !asked;
                let _ = std::panic::catch_unwind(move || sync_heaps_inner(early, false));
                // 先释放 `Over` 立即唤醒 `victory-submit`，再在后台空闲窗口分批排空 `copied_before` 与轻量 `kept` 增量回收。
                drop(_over);
                if !early {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        drain_copied_before(&mut copied_before_drainer);
                    }))
                    .is_err()
                    {
                        copied_before_drainer.clear();
                    }
                    if should_run_kept_sweep(last_kept_sweep, std::time::Instant::now(), has_pending_sync_round()) {
                        let _ = std::panic::catch_unwind(sweep_heaps_kept);
                        last_kept_sweep = Some(std::time::Instant::now());
                    }
                }
                crate::phase2_prof::flush_tls();
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    SYNC_ROUND_PENDING.store(is_round_pending(rounds.0, rounds.1), std::sync::atomic::Ordering::Release);
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    SYNC_ROUND_PENDING.store(is_round_pending(rounds.0, rounds.1), std::sync::atomic::Ordering::Release);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        SYNC_ROUND_PENDING.store(is_round_pending(rounds.0, rounds.1), std::sync::atomic::Ordering::Release);
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let Some(mine) = self.0 else {
            return;
        };
        // 已完成快路径：单次原子读零锁直返。
        if SYNC_DONE.load(Acquire) >= mine {
            return;
        }
        let began = std::time::Instant::now();
        // 有界 100 µs 短自旋，捕获即将落地的同步轮免去 Condvar 内核切换开销。
        let mut spins = 0u32;
        loop {
            if SYNC_DONE.load(Acquire) >= mine {
                SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                return;
            }
            spins += 1;
            if spins & 63 == 0 && began.elapsed().as_micros() >= SYNC_DROP_SPIN_US {
                break;
            }
            std::hint::spin_loop();
        }
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
/// 异步后台 `copied_before` 分批排空单批槽数上限（降至 64 槽，批次间及 `each_view` 前核对 `SYNC_ROUNDS` 以便新提交轮即时抢占）。
#[cfg(windows)]
const COPIED_BEFORE_BATCH: usize = 64;

/// 单批 `copied_before` 排空回调结果：完成、因新提交轮即时让出，或目标堆已注销丢弃。
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CopiedBatchStep {
    Done,
    Yield,
    DeadHeap,
}

/// `victory-heap-sync` 后台暂存的 `copied_before` 批次条目（仅存地址范围与槽号，不跨批持堆锁或裸指针）。
#[cfg(windows)]
struct PendingCopiedBefore {
    start: u64,
    end: u64,
    step: u64,
    at: usize,
    slots: Vec<u32>,
    offset: usize,
}

#[cfg(windows)]
#[derive(Default)]
struct CopiedBeforeDrainer {
    queue: std::collections::VecDeque<PendingCopiedBefore>,
}

#[cfg(windows)]
impl CopiedBeforeDrainer {
    fn enqueue(&mut self, start: u64, end: u64, step: u64, at: usize, slots: Vec<u32>) {
        if !slots.is_empty() {
            self.queue.push_back(PendingCopiedBefore {
                start,
                end,
                step,
                at,
                slots,
                offset: 0,
            });
        }
    }

    fn clear(&mut self) {
        self.queue.clear();
    }

    #[cfg(test)]
    fn pending_slots(&self) -> usize {
        self.queue.iter().map(|p| p.slots.len().saturating_sub(p.offset)).sum()
    }

    /// 按 `batch_size` 分批排空队列；每批开始前检查 `should_yield()`，为真时立即挂起让出保留剩余槽；
    /// 对每批调用 `mirror_batch(start, end, step, at, chunk)`：返回 `Done` 表示已镜像、
    /// `Yield` 表示启动并发前检测到新提交轮立即让出（保留当前批次不推进 `offset`）、
    /// `DeadHeap` 表示目标堆已注销，直接安全丢弃该条剩余全部槽位。
    /// 返回 `(已镜像槽数, 已注销丢弃槽数, 是否因新提交轮让出)`。
    fn drain_until_yield(
        &mut self,
        batch_size: usize,
        mut should_yield: impl FnMut() -> bool,
        mut mirror_batch: impl FnMut(u64, u64, u64, usize, &[u32]) -> CopiedBatchStep,
    ) -> (u64, u64, bool) {
        let batch = batch_size.max(1);
        let mut mirrored = 0u64;
        let mut dropped_dead = 0u64;
        while let Some(front) = self.queue.front_mut() {
            if should_yield() {
                return (mirrored, dropped_dead, true);
            }
            let end = (front.offset + batch).min(front.slots.len());
            match mirror_batch(
                front.start,
                front.end,
                front.step,
                front.at,
                &front.slots[front.offset..end],
            ) {
                CopiedBatchStep::DeadHeap => {
                    dropped_dead += (front.slots.len() - front.offset) as u64;
                    self.queue.pop_front();
                    continue;
                }
                CopiedBatchStep::Yield => {
                    return (mirrored, dropped_dead, true);
                }
                CopiedBatchStep::Done => {
                    mirrored += (end - front.offset) as u64;
                    front.offset = end;
                    if front.offset >= front.slots.len() {
                        self.queue.pop_front();
                    }
                }
            }
        }
        (mirrored, dropped_dead, false)
    }
}

#[cfg(windows)]
#[inline]
fn is_round_pending(asked: u64, done: u64) -> bool {
    asked != done
}

/// 无锁查询是否存在待处理的正式 `heap_sync` 提交轮，供后台排空与 `kept` 清扫循环内即时让出。
#[cfg(windows)]
#[inline]
pub(super) fn has_pending_sync_round() -> bool {
    SYNC_ROUND_PENDING.load(std::sync::atomic::Ordering::Acquire)
}

/// `victory-heap-sync` 后台调用 `sweep_heaps_kept` 的最小时间间隔（50 ms），避免每帧高频进入清扫。
#[cfg(windows)]
const KEPT_SWEEP_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// 判断当前后台空闲窗口是否满足最小节流间隔且无新提交轮等待，从而允许执行 `sweep_heaps_kept`。
#[cfg(windows)]
#[inline]
fn should_run_kept_sweep(
    last_sweep: Option<std::time::Instant>,
    now: std::time::Instant,
    pending_round: bool,
) -> bool {
    if pending_round {
        return false;
    }
    last_sweep.is_none_or(|prev| now.saturating_duration_since(prev) >= KEPT_SWEEP_MIN_INTERVAL)
}

/// 在 `victory-heap-sync` 释放 `Over` 唤醒 `victory-submit` 后，分批排空等待满 `COPIED_GRACE` 帧的
/// `copied_before` 延迟槽：
/// 1) 入口、每 `COPIED_BEFORE_BATCH`（64 槽）批次前及 `each_view` 启动前均核对 `SYNC_ROUNDS`，有新正式提交轮即刻让出；
/// 2) 每批镜像前重新持 `SHADER_HEAPS.read()` 校验 `(start, end, at)` 三元组仍在存活注册表内，堆注销或缩容时安全丢弃剩余槽；
/// 3) 将耗时同步计入 `HS_TOTAL` / `HS_MIRROR` / `SYNCED` / `SYNC_SPLIT[4]`，消除原先未计时盲区。
#[cfg(windows)]
fn drain_copied_before(drainer: &mut CopiedBeforeDrainer) {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        drainer.clear();
        return;
    }
    if has_pending_sync_round() {
        return;
    }
    let frame = crate::frame::current();
    let mut skipped_total = 0u64;
    {
        let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
        for &(start, end, at) in heaps.iter() {
            if has_pending_sync_round() {
                break;
            }
            // SAFETY: 持有 `SHADER_HEAPS` 读锁期间已注册堆存活（`Heap::drop` 须获取写锁）。
            let heap = unsafe { &*(at as *const Heap) };
            let (Some(Some(host)), Some(_), Some(step)) =
                (heap.host.get(), &heap.written, increment(heap.desc.kind))
            else {
                continue;
            };
            let (before, skipped_tabled) = host.copied_before(frame);
            skipped_total += skipped_tabled;
            if !before.is_empty() {
                drainer.enqueue(start, end, u64::from(step), at, before);
            }
        }
    }
    if skipped_total > 0 {
        SYNCED[4].fetch_add(skipped_total, Relaxed);
    }
    if has_pending_sync_round() {
        return;
    }
    let mut total_ns = 0u64;
    let (mirrored, _, _) = drainer.drain_until_yield(
        COPIED_BEFORE_BATCH,
        has_pending_sync_round,
        |start, end, step, at, chunk| {
            let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
            // 每批前校验 `(start, end, at)` 三元组仍存活注册，防堆注销或同址缩容 ABA。
            if !heaps.iter().any(|&(s, e, a)| s == start && e == end && a == at) {
                return CopiedBatchStep::DeadHeap;
            }
            // SAFETY: `SHADER_HEAPS` 读锁保护该堆存活。
            let heap = unsafe { &*(at as *const Heap) };
            let Some(Some(host)) = heap.host.get() else {
                return CopiedBatchStep::DeadHeap;
            };
            // 启动 4 线程 `each_view` 前再核查一次挂起提交轮，立即让出避免占住 `victory-heap-sync`。
            if has_pending_sync_round() {
                return CopiedBatchStep::Yield;
            }
            let (_, records_a_job) = sync_jobs();
            let make_grain = records_a_job.min(SYNC_MAKE_GRAIN).max(1);
            let began = std::time::Instant::now();
            let _p2_hs = crate::phase2_prof::span(crate::phase2_prof::t::HS_TOTAL);
            let _p2_mir = crate::phase2_prof::span(crate::phase2_prof::t::HS_MIRROR);
            let phase = crate::timeline::span("the heaps' records: those that waited");
            crate::land::each_view(true, chunk.len().div_ceil(make_grain), &|n| {
                let sub = chunk.chunks(make_grain).nth(n).unwrap_or_default();
                host.mirror_chunk(sub, start, step);
            });
            phase.end();
            total_ns += began.elapsed().as_nanos() as u64;
            CopiedBatchStep::Done
        },
    );
    if mirrored > 0 {
        crate::phase2_prof::inc_by(crate::phase2_prof::c::HS_SLOTS_MIRRORED, mirrored);
        SYNCED[2].fetch_add(mirrored, Relaxed);
        SYNCED_KINDS[4].fetch_add(mirrored, Relaxed);
    }
    if total_ns > 0 {
        SYNCED[3].fetch_add(total_ns / 1000, Relaxed);
        SYNC_SPLIT[4].fetch_add(total_ns, Relaxed);
    }
}

#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_inner(false, true);
    sweep_heaps_kept();
}

/// 每帧至多触发一次着色器可见视图堆的增量 `HostHeap::kept` 保活引用清扫：
/// - 回收跨周期未复用的空闲动态槽（`index >= count`）保活资源；
/// - 回收标题槽（`index < count`）中已证失活/清零/未映射流式纹理的宿主资源，绝不触碰常驻映射视图。
#[cfg(windows)]
fn sweep_heaps_kept() {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    static LAST_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    if has_pending_sync_round() {
        return;
    }
    let frame = crate::frame::current();
    if LAST_FRAME.load(Relaxed) == frame || LAST_FRAME.swap(frame, AcqRel) == frame {
        return;
    }
    let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
    for &(start, _, at) in heaps.iter() {
        if has_pending_sync_round() {
            break;
        }
        // SAFETY: registered heaps are live while `SHADER_HEAPS` read lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if heap.samplers() {
            continue;
        }
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        host.sweep_kept_once_per_frame(frame, start, u64::from(step));
    }
}

/// 区分正式提交轮次（`early == false`）与预扫描轮次（`early == true`）：
/// - 预扫描轮次跳过 `copied_before` 与 16 页 fallback 全扫，仅快速抽干 `port_descriptors` 待取标记；
/// - 异步模式（`inline_copied_before == false`）将 `copied_before` 移至 `drop(_over)` 后的
///   [`drain_copied_before`] 分批排空，避免每新帧首轮爆发阻塞 `victory-submit`；同步模式保持原位内联。
#[cfg(windows)]
fn sync_heaps_inner(early: bool, inline_copied_before: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let _p2_hs = crate::phase2_prof::span(crate::phase2_prof::t::HS_TOTAL);
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        let (pages_a_job, records_a_job) = sync_jobs();
        // 动态微批领块上限（32 槽），兼顾负载均衡与线程池派发开销。
        let make_grain = records_a_job.min(SYNC_MAKE_GRAIN).max(1);
        if !early && inline_copied_before {
            // 同步模式（`!sync_aside()`）：保持原位内联排空，并计入 `HS_MIRROR` / `spent[2]`。
            let (before, skipped_tabled) = host.copied_before(frame);
            tabled += skipped_tabled;
            if !before.is_empty() {
                let began_before = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: those that waited");
                let _p2_mir = crate::phase2_prof::span(crate::phase2_prof::t::HS_MIRROR);
                crate::land::each_view(true, before.len().div_ceil(make_grain), &|n| {
                    let chunk = before.chunks(make_grain).nth(n).unwrap_or_default();
                    host.mirror_chunk(chunk, start, step);
                });
                phase.end();
                spent[2] += since(began_before);
                mirrored += before.len() as u64;
                kinds[4] += before.len() as u64;
            }
        }
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let mut null_clear: Vec<u32> = Vec::new();
        let mut taken_in_check: Vec<(u32, u32)> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            let runs = {
                let _p2_dt = crate::phase2_prof::span(crate::phase2_prof::t::HS_DESC_TAKE);
                crate::port_descriptors::take(start).unwrap_or_default()
            };
            phase.end();
            if early {
                if runs.is_empty() {
                    continue;
                }
                (parts, taken_in_check) = crate::port_descriptors::plan_parts(
                    start,
                    end,
                    step,
                    mirrored_count,
                    &runs,
                    &[],
                    crate::watch::PAGE,
                );
            } else {
                if crate::port_descriptors::ask_due(frame) {
                    let _p2_fa = crate::phase2_prof::span(crate::phase2_prof::t::HS_FALLBACK_ASK);
                    let began = std::time::Instant::now();
                    let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                    let taken = written.take(start as usize, end as usize);
                    phase.end();
                    spent[0] += since(began);
                    crate::port_descriptors::asked(&taken);
                }
                let pages = crate::port_descriptors::to_check(frame);
                (parts, taken_in_check) = crate::port_descriptors::plan_parts(
                    start,
                    end,
                    step,
                    mirrored_count,
                    &runs,
                    &pages,
                    crate::watch::PAGE,
                );
            }
        } else {
            let _p2_fa = crate::phase2_prof::span(crate::phase2_prof::t::HS_FALLBACK_ASK);
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        // The marks' runs are short: more of them a job.
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to, check) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let checking = check.then(std::time::Instant::now);
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let at = std::time::Instant::now();
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.ns[1] += since(at);
                    // (A run of marked slots is no page; nor does it ask the guards.)
                    if !port || check {
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                    }
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    let at = std::time::Instant::now();
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.ns[0] += since(at);
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    let at = std::time::Instant::now();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    out.ns[1] += since(at);
                    records
                };
                let at = std::time::Instant::now();
                let mut last_ver_blk = u32::MAX;
                for &index in &changed {
                    let blk = index >> 6;
                    if blk != last_ver_blk {
                        host.bump_slot_block_idx(blk);
                        last_ver_blk = blk;
                    }
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if check && !crate::port_descriptors::was_taken_in_check(&taken_in_check, index) {
                        // Renderer port #2's fallback: what no mark told of.
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && word(0) == VIEW_TAG, host.copied_tabled(index, frame));
                    }
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    let w0 = word(0);
                    let w1 = word(1);
                    let w2 = word(2);
                    // 常规表项若已 forget/失活（LIVE != gen），等价于无视图空槽。
                    let dead_entry = w0 == VIEW_TAG
                        && w2 >> KIND_SHIFT == 0
                        && (w2 == 0
                            || (u64::from(w1) < VIEWS_GEN_CAP && live_generation(w1) != w2));
                    if w0 != VIEW_TAG || dead_entry {
                        if host.is_clean_null(index) {
                            out.nothing += 1;
                            continue;
                        }
                        if !samplers {
                            out.null_clear.push(index);
                            out.kinds[0] += 1;
                            continue;
                        }
                    }
                    // 已由 Create*View 或绘制路径完成宿主镜像且视图仍存活，跳过重复 mirror 克隆。
                    if w0 == VIEW_TAG
                        && host.is_quick_made(index, [w0, w1, w2])
                        && is_view_live(w1, w2)
                    {
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if w0 != VIEW_TAG {
                        0
                    } else if w2 >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
                out.ns[2] += since(at);
                if let Some(began) = checking {
                    crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += (part.make.len() + part.null_clear.len()) as u64;
            wait.append(&mut part.wait);
            null_clear.append(&mut part.null_clear);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        crate::phase2_prof::record_time(crate::phase2_prof::t::HS_SCAN, began.elapsed().as_micros() as u64);
        let began = std::time::Instant::now();
        if !null_clear.is_empty() || !make.is_empty() {
            let phase = crate::timeline::span("the heaps' records: made");
            let _p2_mir = crate::phase2_prof::span(crate::phase2_prof::t::HS_MIRROR);
            let (null_jobs, total_jobs) = fused_mirror_jobs(null_clear.len(), make.len(), make_grain);
            crate::land::each_view(true, total_jobs, &|n| {
                match fused_mirror_job_at(n, null_clear.len(), make.len(), null_jobs, make_grain) {
                    Some(MirrorJob::NullClear(from, to)) => {
                        host.clear_null_chunk(&null_clear[from..to], start, step);
                    }
                    Some(MirrorJob::Make(from, to)) => {
                        host.mirror_chunk(&make[from..to], start, step);
                    }
                    None => {}
                }
            });
            phase.end();
        }
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HS_PAGES_SCANNED, pages);
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HS_SLOTS_MIRRORED, mirrored);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VICTORY_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    null_clear: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// `sync_heaps` 镜像阶段动态微批领块上限（32 槽），避免过细切分放大线程池派发开销。
#[cfg(windows)]
const SYNC_MAKE_GRAIN: usize = 32;

/// `sync_heaps_inner` 单次并行派发中单个作业的目标切片（前段 `null_clear`，后段 `make`）。
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MirrorJob {
    NullClear(usize, usize),
    Make(usize, usize),
}

/// 将 `null_clear` 与 `make` 融合为单次 `each_view` 派发的 `(null_jobs, total_jobs)` 作业数。
#[cfg(windows)]
#[inline]
fn fused_mirror_jobs(null_len: usize, make_len: usize, grain: usize) -> (usize, usize) {
    let g = grain.max(1);
    let null_jobs = null_len.div_ceil(g);
    let make_jobs = make_len.div_ceil(g);
    (null_jobs, null_jobs + make_jobs)
}

/// 根据融合派发作业号 `job` 映射到 `null_clear` 或 `make` 的切片区间 `[from..to)`。
#[cfg(windows)]
#[inline]
fn fused_mirror_job_at(
    job: usize,
    null_len: usize,
    make_len: usize,
    null_jobs: usize,
    grain: usize,
) -> Option<MirrorJob> {
    let g = grain.max(1);
    if job < null_jobs {
        let from = job * g;
        (from < null_len).then_some(MirrorJob::NullClear(from, (from + g).min(null_len)))
    } else {
        let from = (job - null_jobs) * g;
        (from < make_len).then_some(MirrorJob::Make(from, (from + g).min(make_len)))
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VICTORY_SYNC_FINE={}, VICTORY_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VICTORY_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Gives back a whole list's dynamic slot allocations under a single
/// `SHADER_HEAPS` read lock and one `HostHeap::next` lock per heap.
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(items: &[(usize, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // Fast path: nearly every list touches a single view heap.
    let first_heap = items[0].0;
    if items.iter().all(|&(h, _, _)| h == first_heap) {
        if heaps.iter().any(|&(_, _, h)| h == first_heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(first_heap as *const Heap) }.host.get()
        {
            let mut ranges = [(0u32, 0u32); 64];
            let mut idx = 0;
            while idx < items.len() {
                let take = (items.len() - idx).min(ranges.len());
                for (dst, &(_, first, n)) in ranges[..take].iter_mut().zip(&items[idx..idx + take]) {
                    *dst = (first, n);
                }
                host.release_batch(&ranges[..take]);
                idx += take;
            }
        }
        return;
    }
    let mut grouped: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
    for &(heap, first, n) in items {
        if let Some((_, list)) = grouped.iter_mut().find(|(h, _)| *h == heap) {
            list.push((first, n));
        } else {
            grouped.push((heap, vec![(first, n)]));
        }
    }
    for (heap, ranges) in grouped {
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.release_batch(&ranges);
        }
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// Runs `f` with a lookup closure under a single `SHADER_HEAPS` read lock,
/// avoiding thousands of per-slot `RwLock` acquisitions during `card_steps`.
#[cfg(windows)]
pub(crate) fn constant_slots_batch(
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    base_gpu: u64,
    mut visit: impl FnMut(&mut dyn FnMut(usize, u32, u64, u32)),
) {
    let heaps = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_HEAPS_R, &SHADER_HEAPS);
    let mut last_heap: (usize, Option<&host::HostHeap>) = (0, None);
    let mut set_slot = |heap: usize, index: u32, offset: u64, size: u32| {
        let host = if heap == last_heap.0 {
            last_heap.1
        } else {
            let found = if heaps.iter().any(|&(_, _, h)| h == heap) {
                // SAFETY: registered heaps are live while `SHADER_HEAPS` is locked.
                unsafe { &*(heap as *const Heap) }.host.get().and_then(|h| h.as_ref())
            } else {
                None
            };
            last_heap = (heap, found);
            found
        };
        if let Some(host) = host {
            host.constant_at_known(index, buffer, base_gpu + offset, offset, size);
        }
    };
    visit(&mut set_slot);
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let host_key = self
            .host
            .get()
            .and_then(|h| h.as_ref())
            .map(|h| std::ptr::from_ref(h) as usize);
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        // `memory::release_heap` locks `MEMORY`, never `SHADER_HEAPS`; drop
        // the heaps lock first to preserve lock ordering.
        drop(heaps);
        if let Some(key) = host_key {
            crate::memory::release_heap(key);
        }
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Defer buffers to their refresh pass and placed SRVs to texture streaming.
    /// A directly indexed texture UAV needs its descriptor on the first write.
    #[cfg(windows)]
    fn defer_until_use(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(false, ..) => true,
            View::Placed(true, resource, _) => resource[0] == 1,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
type FastViewMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: FastViewMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Entries of views without a resource, oldest first ([`ownerless_cap`]).
    ownerless: std::collections::VecDeque<(u32, u32)>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: FastViewMap<Shape, u32>,
    /// `list` 中当前 `View::Constant` / `View::Placed` 条目数的增量计数，供 `views_kept()` O(1) 无锁发布。
    constants: u64,
    placed: u64,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> = std::sync::LazyLock::new(|| {
    std::sync::RwLock::new(Views {
        list: Vec::new(),
        index: FastViewMap::default(),
        by_resource: std::collections::BTreeMap::new(),
        free: Vec::new(),
        ownerless: std::collections::VecDeque::new(),
        shapes: Vec::new(),
        shape_index: FastViewMap::default(),
        constants: 0,
        placed: 0,
    })
});

/// `views_kept()` 零锁原子镜像：`[free_len, est_bytes, constants, placed, shapes_len]`。
static VIEWS_KEEP_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// 无主视图（`ownerless`）二次机会位图：分块惰性分配，仅存在无主视图时启用，热命中零锁置位。
static HAS_OWNERLESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const OWNERLESS_MARK_WORDS: usize = GEN_CHUNK_SIZE / 64;
static OWNERLESS_MARK: [std::sync::atomic::AtomicPtr<
    [std::sync::atomic::AtomicU64; OWNERLESS_MARK_WORDS],
>; GEN_CHUNKS] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; GEN_CHUNKS];

#[inline]
fn ownerless_mark_chunk(chunk_idx: usize, alloc: bool) -> *const [std::sync::atomic::AtomicU64; OWNERLESS_MARK_WORDS] {
    use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};
    let Some(slot) = OWNERLESS_MARK.get(chunk_idx) else {
        return std::ptr::null();
    };
    let ptr = slot.load(Acquire);
    if !ptr.is_null() || !alloc {
        return ptr;
    }
    let boxed: Box<[AtomicU64; OWNERLESS_MARK_WORDS]> =
        Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
    let raw = Box::into_raw(boxed);
    match slot.compare_exchange(std::ptr::null_mut(), raw, Release, Acquire) {
        Ok(_) => raw,
        Err(existing) => {
            // SAFETY: 刚分配尚未发布，竞争失败立即释放。
            unsafe { drop(Box::from_raw(raw)) };
            existing
        }
    }
}

/// 标记无主视图槽位 `i` 近期被命中复用（热读路径读优先，免脏缓存行）。
#[inline]
fn mark_ownerless_used(i: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if !HAS_OWNERLESS.load(Relaxed) {
        return;
    }
    let idx = i as usize;
    let ptr = ownerless_mark_chunk(idx >> GEN_CHUNK_SHIFT, false);
    if ptr.is_null() {
        return;
    }
    let local = idx & (GEN_CHUNK_SIZE - 1);
    let bit = 1u64 << (local & 63);
    // SAFETY: `ptr` 指向永不释放的已发布分块。
    let word = unsafe { &(*ptr)[local >> 6] };
    if word.load(Relaxed) & bit == 0 {
        word.fetch_or(bit, Relaxed);
    }
}

/// 在持有 `VIEWS` 写锁期间读取并清除无主视图槽位 `i` 的二次机会标记。
#[inline]
fn take_ownerless_used(i: u32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let idx = i as usize;
    let ptr = ownerless_mark_chunk(idx >> GEN_CHUNK_SHIFT, false);
    if ptr.is_null() {
        return false;
    }
    let local = idx & (GEN_CHUNK_SIZE - 1);
    let bit = 1u64 << (local & 63);
    // SAFETY: `ptr` 指向永不释放的已发布分块。
    let word = unsafe { &(*ptr)[local >> 6] };
    word.load(Relaxed) & bit != 0 && (word.fetch_and(!bit, Relaxed) & bit != 0)
}

/// 为新入队的无主视图槽位确保分块存在并清零其二次机会标记。
#[inline]
fn init_ownerless_mark(i: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let idx = i as usize;
    let ptr = ownerless_mark_chunk(idx >> GEN_CHUNK_SHIFT, true);
    if ptr.is_null() {
        return;
    }
    let local = idx & (GEN_CHUNK_SIZE - 1);
    let bit = 1u64 << (local & 63);
    // SAFETY: `ptr` 指向永不释放的已发布分块。
    unsafe { (*ptr)[local >> 6].fetch_and(!bit, Relaxed) };
    if !HAS_OWNERLESS.load(Relaxed) {
        HAS_OWNERLESS.store(true, Release);
    }
}
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's 4-byte-aligned address stored in its record:
/// 42 stored bits shifted by `PLACED_ADDR_SHIFT = 2` cover 44 bits (16 TiB,
/// well above observed Windows x64 addresses like `0x175_838f_a160`) while
/// leaving 20 bits (1,048,576 distinct shapes) so `Views::shapes` never
/// overflows into `Views::list`.
const PLACED_ADDR_SHIFT: u32 = 2;
const PLACED_ADDRESS_BITS: u32 = 42;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape` (`address` must be aligned to `1 << PLACED_ADDR_SHIFT`).
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | (address >> PLACED_ADDR_SHIFT))
}

impl Views {
    /// 在持有 `VIEWS` 写锁期间 O(1) 发布 `VIEWS_KEEP_STATS`，供 `views_kept()` 零锁读取。
    #[inline]
    fn publish_keep_stats(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let each = size_of::<(View, u32)>() as u64;
        let shape = size_of::<Shape>() as u64;
        let bytes = self.list.capacity() as u64 * each
            + self.index.len() as u64 * each * 3 / 2
            + self.shapes.capacity() as u64 * shape
            + self.shape_index.len() as u64 * shape * 3 / 2;
        VIEWS_KEEP_STATS[0].store(self.free.len() as u64, Relaxed);
        VIEWS_KEEP_STATS[1].store(bytes, Relaxed);
        VIEWS_KEEP_STATS[2].store(self.constants, Relaxed);
        VIEWS_KEEP_STATS[3].store(self.placed, Relaxed);
        VIEWS_KEEP_STATS[4].store(self.shapes.len() as u64, Relaxed);
    }

    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        self.publish_keep_stats();
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    #[allow(dead_code)]
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = (payload & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_with_cap(view, ownerless_cap())
    }

    fn entry_with_cap(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = ownerless && !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if fresh {
            init_ownerless_mark(words[0]);
            self.ownerless.push_back((words[0], words[1]));
            // 二次机会淘汰：近期复用过的活跃无主视图移至队尾获二次机会，防止开世界回跑触发重传抖动。
            let mut second_chances = 0usize;
            let max_chances = cap.min(64);
            while cap != 0 && self.ownerless.len() > cap {
                let Some((i, generation)) = self.ownerless.pop_front() else { break };
                let still_live = self
                    .list
                    .get(i as usize)
                    .is_some_and(|(_, cur)| *cur == generation);
                if !still_live {
                    continue;
                }
                if second_chances < max_chances && take_ownerless_used(i) {
                    second_chances += 1;
                    self.ownerless.push_back((i, generation));
                    continue;
                }
                self.free_ownerless(i, generation);
            }
        } else if ownerless {
            mark_ownerless_used(words[0]);
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`.
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        // 立即以 `Release` 清零存活世代，阻断所有线程通过 TLS 命中已回收槽位。
        clear_live(i);
        let _ = take_ownerless_used(i);
        self.list[i as usize].1 = next_generation(generation);
        self.free.push(i);
        self.publish_keep_stats();
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let is_const = matches!(view, View::Constant(..));
                let is_placed = matches!(view, View::Placed(..));
                let (i, generation) = match self.free.pop() {
                    Some(i) => {
                        let slot = &mut self.list[i as usize];
                        match slot.0 {
                            View::Constant(..) => self.constants = self.constants.saturating_sub(1),
                            View::Placed(..) => self.placed = self.placed.saturating_sub(1),
                            _ => {}
                        }
                        slot.0 = view.clone();
                        // `forget`/`free_ownerless` 已推进世代至 `1..=GENERATIONS`；兜底保证存活世代绝不为 `0`。
                        if slot.1 == 0 || slot.1 > GENERATIONS {
                            slot.1 = 1;
                        }
                        (i, slot.1)
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        let len = self.list.len();
                        VIEWS_LEN.store(len as u64, std::sync::atomic::Ordering::Relaxed);
                        (len as u32 - 1, 1)
                    }
                };
                if is_const {
                    self.constants += 1;
                } else if is_placed {
                    self.placed += 1;
                }
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                // 先完成 `self.list[i]` 写入，再在写锁内以 `Release` 发布存活世代。
                publish_live(i, generation);
                self.publish_keep_stats();
                return [i, generation];
            }
        };
        [i, self.list[i as usize].1]
    }
}

static VIEWS_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Current `Views::list` length (lock-free, for `TEX_HEALTH` telemetry).
pub(crate) fn views_len() -> u64 {
    VIEWS_LEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// 常规视图表项（`kind == 0`）的分块惰性分配无锁存活世代表：
/// - 仅在持有 `VIEWS` 写锁时惰性分配分块并更新对应槽位（新登记或复用写入 `1..=GENERATIONS`，
///   `forget`/`free_ownerless` 立即清 `0`），块指针与槽位世代均以 `Ordering::Release` 发布且分块永不释放；
/// - 读路径以 `Ordering::Acquire` 零锁核验存活世代，匹配时优先命中当前线程 `TLS_VIEWS` 缓存；
/// - 覆盖 `VIEWS_GEN_CAP = 16_777_216` 个表项槽位，超出上限时安全回退 `views_read()`。
const GEN_CHUNK_SHIFT: usize = 12;
const GEN_CHUNK_SIZE: usize = 1 << GEN_CHUNK_SHIFT;
const GEN_CHUNKS: usize = 4096; // up to 16,777,216 table slots (lazily allocated)
pub(crate) const VIEWS_GEN_CAP: u64 = (GEN_CHUNKS * GEN_CHUNK_SIZE) as u64;

static ENTRY_GENS: [std::sync::atomic::AtomicPtr<
    [std::sync::atomic::AtomicU32; GEN_CHUNK_SIZE],
>; GEN_CHUNKS] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; GEN_CHUNKS];

/// 推进常规视图表项世代：始终保持在 `1..=GENERATIONS`，回绕时跳过 `0` 落回 `1`。
#[inline]
fn next_generation(generation: u32) -> u32 {
    (generation.wrapping_add(1) & GENERATIONS).max(1)
}

/// 在持有 `VIEWS` 写锁时发布槽位 `i` 的存活世代 `generation`（`1..=GENERATIONS`）。
#[inline]
fn publish_live(i: u32, generation: u32) {
    use std::sync::atomic::{
        AtomicU32,
        Ordering::{Acquire, Release},
    };
    debug_assert!(generation != 0 && generation <= GENERATIONS);
    let idx = i as usize;
    if (idx as u64) >= VIEWS_GEN_CAP {
        return;
    }
    let chunk_idx = idx >> GEN_CHUNK_SHIFT;
    let slot_idx = idx & (GEN_CHUNK_SIZE - 1);
    let mut ptr = ENTRY_GENS[chunk_idx].load(Acquire);
    if ptr.is_null() {
        // 在堆上直接构造零初始化分块，避免在调用栈上构造 16 KiB 临时数组。
        let Ok(chunk): Result<Box<[AtomicU32; GEN_CHUNK_SIZE]>, _> = (0..GEN_CHUNK_SIZE)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
        else {
            unreachable!()
        };
        ptr = Box::into_raw(chunk);
        ENTRY_GENS[chunk_idx].store(ptr, Release);
    }
    // SAFETY: 调用方持有 `VIEWS` 写锁，无并发写者竞争分块分配；
    // `ptr` 指向永不释放且已全 0 初始化的 `[AtomicU32; GEN_CHUNK_SIZE]`，`slot_idx < GEN_CHUNK_SIZE`。
    unsafe { (*ptr)[slot_idx].store(generation, Release) };
}

/// 在持有 `VIEWS` 写锁时立即将已释放槽位 `i` 的存活世代清 `0`，阻断所有线程命中旧 TLS 缓存。
#[inline]
fn clear_live(i: u32) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let idx = i as usize;
    if (idx as u64) >= VIEWS_GEN_CAP {
        return;
    }
    let ptr = ENTRY_GENS[idx >> GEN_CHUNK_SHIFT].load(Acquire);
    if !ptr.is_null() {
        // SAFETY: `ENTRY_GENS` 中非空分块指针由 `publish_live` 发布且永不释放，`slot_idx < GEN_CHUNK_SIZE`。
        unsafe { (*ptr)[idx & (GEN_CHUNK_SIZE - 1)].store(0, Release) };
    }
}

/// 无锁读取槽位 `i` 当前存活世代；未分配、越界或已释放返回 `0`。
#[inline]
fn live_generation(i: u32) -> u32 {
    use std::sync::atomic::Ordering::Acquire;
    let idx = i as usize;
    if (idx as u64) >= VIEWS_GEN_CAP {
        return 0;
    }
    let ptr = ENTRY_GENS[idx >> GEN_CHUNK_SHIFT].load(Acquire);
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: `ENTRY_GENS[chunk].load(Acquire)` 与 `publish_live` 的 `Release` 配对，
    // 保证分块全 0 初始化可见且永不释放，`slot_idx < GEN_CHUNK_SIZE`。
    unsafe { (*ptr)[idx & (GEN_CHUNK_SIZE - 1)].load(Acquire) }
}

const TLS_SHAPE_SLOTS: usize = 16384;
const TLS_ENTRY_SLOTS: usize = 16384;
const TLS_VIEW_WORDS_BUCKETS: usize = 4096;

#[derive(Clone, Default)]
struct TlsViewEntry {
    i: u32,
    generation: u32,
    view: Option<View>,
}

struct TlsViewsCache {
    /// Append-only `Views::shapes` cache (`shape_id -> Shape`). Never invalidated.
    shapes: Box<[Option<(u32, Shape)>; TLS_SHAPE_SLOTS]>,
    /// Reverse `Shape -> shape_id` map for `words_for(View::Placed(..))`.
    /// Append-only and never invalidated, eliminating conflict thrashing on `VIEWS_R`.
    shape_ids: FastViewMap<Shape, u32>,
    /// Per-slot generation-validated table entry cache (`(i, generation) -> View`).
    entries: Box<[TlsViewEntry; TLS_ENTRY_SLOTS]>,
    /// 2-way set-associative reverse `View -> (i, generation)` cache for `words_for()`,
    /// validated lock-free via `entry_gen_load(i) == generation`.
    view_words: Box<[[Option<(View, u32, u32)>; 2]; TLS_VIEW_WORDS_BUCKETS]>,
}

impl TlsViewsCache {
    fn new() -> Self {
        Self {
            shapes: vec![None; TLS_SHAPE_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            shape_ids: FastViewMap::default(),
            entries: vec![TlsViewEntry::default(); TLS_ENTRY_SLOTS].into_boxed_slice().try_into().ok().unwrap(),
            view_words: vec![[None, None]; TLS_VIEW_WORDS_BUCKETS].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

/// Fast lock-free decode for inline constant buffer view records, avoiding
/// `LIST_VIEWS` HashMap probes and `view_at()` dispatch when `PORT_CBV=0`.
#[inline]
pub(crate) fn inline_constant(words: [u32; 3]) -> Option<(u64, u32)> {
    if words[0] == VIEW_TAG
        && (words[2] >> KIND_SHIFT) == CONSTANT
        && let View::Constant(address, size) = constant_of(words[1], words[2])
    {
        return Some((address, size));
    }
    None
}

/// Lock-free check whether record words `(i, generation)` still name a live view.
#[inline]
pub(crate) fn is_record_live(i: u32, generation: u32) -> bool {
    is_view_live(i, generation)
}

/// Reads the packed `(generation << 32 | i)` record key at `handle`, or `0` if not a view record.
#[inline]
pub(crate) fn record_key(handle: u64) -> u64 {
    if handle == 0 {
        return 0;
    }
    // SAFETY: `handle` is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG {
        u64::from(generation) << 32 | u64::from(i)
    } else {
        0
    }
}

#[inline]
fn hash_view(view: &View) -> usize {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    let mix = |h: &mut u64, v: u64| {
        *h = (h.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    };
    match view {
        View::Constant(a, s) => {
            mix(&mut h, 1);
            mix(&mut h, *a);
            mix(&mut h, u64::from(*s));
        }
        View::Shader(r, d) => {
            mix(&mut h, 2);
            mix(&mut h, *r as u64);
            if let Some(w) = d {
                for &x in w {
                    mix(&mut h, u64::from(x));
                }
            }
        }
        View::Unordered(r, c, d) => {
            mix(&mut h, 3);
            mix(&mut h, *r as u64);
            mix(&mut h, *c as u64);
            if let Some(w) = d {
                for &x in w {
                    mix(&mut h, u64::from(x));
                }
            }
        }
        View::Sampler(w) => {
            mix(&mut h, 4);
            for &x in w {
                mix(&mut h, u64::from(x));
            }
        }
        View::ConsoleSampler(w) => {
            mix(&mut h, 5);
            for &x in w {
                mix(&mut h, u64::from(x));
            }
        }
        View::Placed(u, r, d) => {
            mix(&mut h, 6 + u64::from(*u));
            for &x in r {
                mix(&mut h, u64::from(x));
            }
            for &x in d {
                mix(&mut h, u64::from(x));
            }
        }
    }
    (h ^ (h >> 32)) as usize
}

thread_local! {
    static TLS_VIEWS: std::cell::RefCell<TlsViewsCache> = std::cell::RefCell::new(TlsViewsCache::new());
}

#[cfg(test)]
thread_local! {
    static SEEN_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SEEN_MISSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn build_placed_view(shape: &Shape, address: u64) -> View {
    let (unordered, resource, rest) = *shape;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, Relaxed) {
                    tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        "inline constant view overflowed record bits; spilling to Views::list"
                    );
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                let align_mask = (1u64 << PLACED_ADDR_SHIFT) - 1;
                if address & align_mask == 0 && address >> (PLACED_ADDRESS_BITS + PLACED_ADDR_SHIFT) == 0 {
                    let cached = TLS_VIEWS
                        .try_with(|c| c.borrow().shape_ids.get(&shape).copied())
                        .ok()
                        .flatten();
                    let shape_id = match cached {
                        Some(id) => Some(id),
                        None => {
                            let known = views_read().shape_index.get(&shape).copied();
                            let resolved = known.or_else(|| views_write().shape(shape));
                            if let Some(id) = resolved {
                                let _ = TLS_VIEWS.try_with(|c| {
                                    let mut c = c.borrow_mut();
                                    c.shape_ids.insert(shape, id);
                                    c.shapes[(id as usize) & (TLS_SHAPE_SLOTS - 1)] = Some((id, shape));
                                });
                            }
                            resolved
                        }
                    };
                    if let Some(shape) = shape_id {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                    static WARNED_SHAPES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED_SHAPES.swap(true, Relaxed) {
                        tracing::warn!(
                            max_shapes = SHAPES,
                            "inline placed view shape table full; spilling to Views::list"
                        );
                    }
                } else {
                    static WARNED_ADDR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED_ADDR.swap(true, Relaxed) {
                        tracing::warn!(
                            address = format_args!("{address:#x}"),
                            bits = PLACED_ADDRESS_BITS + PLACED_ADDR_SHIFT,
                            "inline placed view address exceeded inline range/alignment; spilling to Views::list"
                        );
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation: check lock-free 2-way TLS first.
    let vh = hash_view(&view) & (TLS_VIEW_WORDS_BUCKETS - 1);
    let cached_words = TLS_VIEWS
        .try_with(|c| {
            let c = c.borrow();
            for way in &c.view_words[vh] {
                if let Some((v, i, g)) = way.as_ref()
                    && *v == view
                    && *g != 0
                    && live_generation(*i) == *g
                {
                    return Some([*i, *g]);
                }
            }
            None
        })
        .ok()
        .flatten();
    if let Some(words) = cached_words {
        mark_ownerless_used(words[0]);
        return words;
    }
    let words = if let Some(words) = views_read().entry_of(&view) {
        mark_ownerless_used(words[0]);
        words
    } else {
        views_write().entry(view.clone())
    };
    let [i, g] = words;
    if g != 0 && live_generation(i) == g {
        let _ = TLS_VIEWS.try_with(|c| {
            let mut c = c.borrow_mut();
            let bucket = &mut c.view_words[vh];
            bucket[1] = bucket[0].take();
            bucket[0] = Some((view.clone(), i, g));
            let slot_idx = (i as usize ^ (g as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
            c.entries[slot_idx] = TlsViewEntry { i, generation: g, view: Some(view) };
        });
    }
    words
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_VIEWS_R, &VIEWS)
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_VIEWS_W, &VIEWS)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        VIEWS_LEN.load(Relaxed),
        VIEWS_KEEP_STATS[0].load(Relaxed),
        VIEWS_KEEP_STATS[1].load(Relaxed),
        VIEWS_KEEP_STATS[2].load(Relaxed),
        VIEWS_KEEP_STATS[3].load(Relaxed),
        VIEWS_KEEP_STATS[4].load(Relaxed),
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    // A small texture written through unordered access alone may be taken
    // from the heap by index only, by the programs that write it and those
    // that read it: no list would ever name it, and the slot would wait for
    // ever (`crate::resource::made_with_its_view`).
    static UNORDERED_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = !many && crate::resource::made_with_its_view(resource as This);
    if now {
        let n = UNORDERED_NOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                "host copies made for small unordered-access textures when their views were written into the view heap, since the start (VICTORY_UNORDERED_NOW_KB)"
            );
        }
    }
    if many || now {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !HAS_MADE_LATE.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // 立即以 `Release` 清零 `ENTRY_GENS[i]`，阻断所有线程通过 TLS 返回已释放资源的旧视图。
        clear_live(i);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = next_generation(generation);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
    views.publish_keep_stats();
}

/// Lock-free liveness check for a descriptor record `(i, generation)`.
/// Inline views (`CONSTANT` / `PLACED`) never die on `forget`; table entries
/// remain live iff `generation != 0 && ENTRY_GENS[i] == generation`.
#[inline]
pub(crate) fn is_view_live(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => generation != 0 && u64::from(i) < VIEWS_GEN_CAP && live_generation(i) == generation,
        CONSTANT | PLACED => true,
        _ => false,
    }
}

/// 无锁优先查询常规视图表项（`kind == 0`）。
///
/// 内存序与因果链依据：
/// 1. 任何有效记录 `(i, generation)` 仅能由 `Views::entry_made` 在持有 `VIEWS` 写锁期间先更新
///    `views.list[i]`、再经 `publish_live(i, generation)`（分块指针与槽位均以 `Release` 写入）
///    发布后返回，之后才写入客体描述符堆或经同步原语传递给其他线程；
/// 2. 任意读者获取 `(i, generation)` 后对 `ENTRY_GENS` 执行 `Acquire` 读取，必然可见已发布分块及
///    不早于本次发布的世代——若读到空块、`0`（已 `forget`/`free_ownerless`）或不同世代（槽位已复用），
///    说明记录已失效或不存在，直接零锁返回 `None`，绝不信任本线程 TLS 中的旧副本；
/// 3. 若 `live_generation(i) == generation` 且本线程 `TLS_VIEWS` 命中 `(i, generation)`，直接零锁返回；
/// 4. 若 TLS 未命中，回退获取 `views_read()` 并二次校验 `*current == generation && live_generation(i) == generation`，
///    防御并发 `forget`/槽位复用竞态窗口，确认匹配后再回填 TLS 并返回。
fn view_entry_at(i: u32, generation: u32) -> Option<View> {
    if generation == 0 {
        return None;
    }
    if u64::from(i) >= VIEWS_GEN_CAP {
        let views = views_read();
        let (view, current) = views.list.get(i as usize)?;
        return (*current == generation).then(|| view.clone());
    }
    if live_generation(i) != generation {
        // 槽位未分配、已释放（0）或已被新一代复用：零锁直接判定失效。
        crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_STALE_FAST);
        return None;
    }
    let slot_idx = (i as usize ^ (generation as usize).wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
    let hit = TLS_VIEWS
        .try_with(|c| {
            let c = c.borrow();
            let entry = &c.entries[slot_idx];
            if entry.i == i && entry.generation == generation {
                entry.view.clone()
            } else {
                None
            }
        })
        .ok()
        .flatten();
    if hit.is_some() {
        crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_TLS_HIT);
        #[cfg(test)]
        let _ = SEEN_HITS.try_with(|c| c.set(c.get() + 1));
        return hit;
    }
    crate::phase2_prof::inc(crate::phase2_prof::c::VIEWS_TLS_MISS);
    #[cfg(test)]
    let _ = SEEN_MISSES.try_with(|c| c.set(c.get() + 1));
    let view = {
        let views = views_read();
        let (view, current) = views.list.get(i as usize)?;
        (*current == generation && live_generation(i) == generation).then(|| view.clone())?
    };
    let _ = TLS_VIEWS.try_with(|c| {
        let mut c = c.borrow_mut();
        c.entries[slot_idx] = TlsViewEntry {
            i,
            generation,
            view: Some(view.clone()),
        };
    });
    Some(view)
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => view_entry_at(i, generation),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let p = payload(i, generation);
            let address = (p & ((1 << PLACED_ADDRESS_BITS) - 1)) << PLACED_ADDR_SHIFT;
            let shape_id = (p >> PLACED_ADDRESS_BITS) as u32;
            let slot_idx = (shape_id as usize) & (TLS_SHAPE_SLOTS - 1);
            let cached = TLS_VIEWS
                .try_with(|c| {
                    let c = c.borrow();
                    c.shapes[slot_idx]
                        .as_ref()
                        .and_then(|(id, s)| (*id == shape_id).then(|| build_placed_view(s, address)))
                })
                .ok()
                .flatten();
            if cached.is_some() {
                return cached;
            }
            let shape = {
                let views = views_read();
                *views.shapes.get(shape_id as usize)?
            };
            let _ = TLS_VIEWS.try_with(|c| {
                c.borrow_mut().shapes[slot_idx] = Some((shape_id, shape));
            });
            Some(build_placed_view(&shape, address))
        }
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
#[allow(dead_code)]
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view for pre-read record words `words`, if they are a valid view record.
pub(crate) fn view_from_words(words: [u32; 3]) -> Option<View> {
    (words[0] == VIEW_TAG).then(|| view_at(words[1], words[2])).flatten()
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view_words(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    view_words(words)
}

/// A description of `N` words, if the title passes one.
/// Entries of views with no resource (constant buffers, placed memory) kept at most: such a view
/// is never released, so the table only grew (to millions of entries over a long session, the
/// frame rate halving). The oldest is long out of use. `VICTORY_OWNERLESS_VIEWS=<n>` (0: all).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_OWNERLESS_VIEWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 20))
}

fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    } else if handle != 0 {
        // Null CBV descriptor clears any previous record in this slot (#2449).
        // SAFETY: the handle is a descriptor slot in a live title heap.
        unsafe { (handle as *mut [u32; 3]).write_unaligned([0; 3]) };
        mirror(handle);
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Zeroes unused D3D12_RESOURCE_DESC alignment padding (`resource[1]`, `resource[13]`),
/// D3D12XBOX SRV/UAV trailing format/memory & LOD-hint words (`desc[12..16]`),
/// D3D12_SHADER_RESOURCE_VIEW_DESC 4-byte union alignment padding (`desc[3]`), and
/// uninitialized union tail words per `ViewDimension` (verified against Scarlett
/// `d3d12_xs.h`). None of these words are read on host, and stack garbage in them
/// otherwise explodes `Views::shapes` past 1,048,576 and leaks millions of entries
/// into `Views::list`.
#[inline]
fn canonical_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    if !unordered {
        // D3D12_SHADER_RESOURCE_VIEW_DESC: Format(0), ViewDimension(1), Mapping(2),
        // 4-byte padding(3), union starting at desc[4..10].
        desc[3] = 0;
        let tail = match desc[1] {
            1 | 3 | 10 => 9,     // Buffer, Tex1DArray, TexCubeArray
            2 | 8 | 9 => 7,      // Tex1D, Tex3D, TexCube
            4 => 8,              // Tex2D
            5 => 10,             // Tex2DArray (all 6 dwords used)
            6 => 4,              // Tex2DMS (UnusedField only)
            7 | 11 => 6,         // Tex2DMSArray, RaytracingAS
            _ => 10,
        };
        desc[tail..10].fill(0);
    } else {
        // D3D12_UNORDERED_ACCESS_VIEW_DESC: Format(0), ViewDimension(1),
        // union starting at desc[2..10].
        let tail = match desc[1] {
            1 => 9,      // Buffer
            2 => 3,      // Tex1D
            3 | 8 => 5,  // Tex1DArray, Tex3D
            4 => 4,      // Tex2D
            5 => 6,      // Tex2DArray
            _ => 10,
        };
        desc[tail..10].fill(0);
    }
    desc[12] = 0;
    desc[13] = 0;
    desc[14] = 0;
    desc[15] = 0;
    (resource, desc)
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = canonical_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_released_view_heap_drops_its_memory_binding() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1000,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let heap_ref = heap(h);
        let Some(host_heap) = heap_ref.host() else {
            let _ = slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            return;
        };
        let key = std::ptr::from_ref(host_heap) as usize;
        let list = host.new_list().unwrap();
        let _ = crate::memory::ready(&list, host_heap, &[], &[], &[], crate::memory::Use::Reads, None);
        assert!(crate::memory::has_heap(key));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
        assert!(!crate::memory::has_heap(key), "released with its heap");
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let (canon_res, mut canon_srv) = canonical_placed(false, resource, desc);
        let (_, mut canon_uav) = canonical_placed(true, resource, desc);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == canon_res,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == canon_res).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_srv[10], canon_srv[11]) = (placed as u32, (placed >> 32) as u32);
            (canon_uav[10], canon_uav[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, canon_res, canon_uav)));
        assert_eq!(shapes(), 2);
        // Placed memory past 16 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x1000);
        (canon_srv[10], canon_srv[11]) = (0, 0x1000);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, canon_res, canon_srv)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement { address, size: 64 * 32 };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Remove the placed heap from the registry before its memory can
        // be reused by another heap.
        release(h);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        release(h);

        #[cfg(windows)]
        {
            // Reuse the address without relying on the allocator to give it
            // to another test. The descriptor write must reach the new heap.
            assert_eq!(create(desc, placement, &mut h), S_OK);
            create_srv(std::ptr::null(), std::ptr::null(), std::ptr::null(), address);
            let reused = heap(h);
            let queued = reused.pending.lock().unwrap().as_slice() == [0];
            release(h);
            assert!(queued, "the descriptor write reached the heap at the reused address");
        }
    }

    #[test]
    fn tls_view_cache_invalidates_on_forget() {
        let res_a = 0xDEAD_BEEF_1000usize;
        let res_b = 0xDEAD_BEEF_2000usize;
        let res_c = 0xDEAD_BEEF_3000usize;
        let va = View::Shader(res_a, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
        let vc = View::Shader(res_c, Some([3, 3, 3, 3, 3, 3, 3, 3, 3, 3]));
        let [ia, ga] = words_for(va.clone());
        let [ic, gc] = words_for(vc.clone());
        // First lookup populates TLS cache; second hits TLS cache.
        assert_eq!(view_at(ia, ga), Some(va.clone()));
        assert_eq!(view_at(ia, ga), Some(va.clone()));
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        // Forgetting res_a invalidates ONLY slot ia (via ENTRY_GENS[ia]), leaving ic valid.
        forget(res_a);
        assert_eq!(view_at(ia, ga), None);
        assert_eq!(view_at(ic, gc), Some(vc.clone()));

        // Reusing freed slot with new generation returns the new view.
        let vb = View::Shader(res_b, Some([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]));
        let [ib, gb] = words_for(vb.clone());
        assert_eq!(view_at(ib, gb), Some(vb.clone()));
        assert_eq!(view_at(ib, gb), Some(vb));
        assert_eq!(view_at(ia, ga), None);
        forget(res_b);
        forget(res_c);
        assert_eq!(view_at(ib, gb), None);
        assert_eq!(view_at(ic, gc), None);
    }

    #[test]
    fn placed_views_above_one_tib_stay_inline() {
        let addr: u64 = 0x175_838f_a160; // > 1 TiB (40 bits), within 64 TiB (46 bits)
        let resource = [3u32, 0, 0, 0, 512, 0, 512, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        desc[0] = 98;
        desc[1] = 4;
        desc[10] = addr as u32;
        desc[11] = (addr >> 32) as u32;
        let view = View::Placed(false, resource, desc);
        let spilled = || {
            VIEWS
                .read()
                .unwrap()
                .list
                .iter()
                .filter(|(v, _)| matches!(v, View::Placed(_, r, _) if *r == resource))
                .count()
        };
        let before = spilled();
        let [i, g] = words_for(view.clone());
        assert_eq!(g >> KIND_SHIFT, PLACED, "placed view above 1 TiB must stay inline");
        assert_eq!(spilled(), before, "inline placed view must not spill into Views::list");
        assert_eq!(view_at(i, g), Some(view));
    }

    #[test]
    fn placed_views_with_varying_lod_hints_share_one_shape() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        let mut resource = [3u32, 0, 0, 0, 1024, 0, 1024, 0x9_0001, 98, 1, 0, 0x105, 0x7777_0001, 0];
        let mut desc = [0u32; 16];
        desc[0] = 98;
        desc[1] = 4;
        desc[2] = 0x1688;
        desc[3] = 0;
        desc[4] = 0;
        desc[5] = 9;
        let (canon_res, _) = canonical_placed(false, resource, desc);
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == canon_res).count();
        let spilled = || {
            VIEWS
                .read()
                .unwrap()
                .list
                .iter()
                .filter(|(v, _)| matches!(v, View::Placed(_, r, _) if *r == canon_res))
                .count()
        };
        let before_entries = spilled();
        for n in 0..1_000u32 {
            // Varying padding (resource[1], resource[13], SRV desc[3], Tex2D union tail desc[8..10])
            // + ImageFormat + MemoryType + float TextureWarnLevelOfDetail + TexturePerfModulation
            resource[1] = n.wrapping_mul(0x9e37_79b9);
            resource[13] = n ^ 0xa5a5_5a5a;
            let addr = 0xd_5000_0000u64 + u64::from(n) * 0x1_0000;
            desc[3] = n.wrapping_mul(0x1337_cafe);
            desc[8] = n ^ 0xdead_0000;
            desc[9] = n.rotate_left(13);
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            desc[12] = n & 0xff;
            desc[13] = (n >> 8) & 0xff;
            desc[14] = (n as f32 * 0.013).to_bits();
            desc[15] = n;
            create_placed_srv(null, &resource, &desc, at);
        }
        assert_eq!(shapes(), 1, "varying LOD hints, SRV padding, and union tail must collapse to 1 shape");
        assert_eq!(spilled(), before_entries, "no entries leaked to Views::list");
    }

    /// 隔离本组 `ENTRY_GENS`/`TLS_VIEWS` 单测对全局 `VIEWS.free` 与 `views_write()` 的并发干扰，保证零偶发抖动。
    static LIVE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn seen_counts() -> (u64, u64) {
        (SEEN_HITS.with(|c| c.get()), SEEN_MISSES.with(|c| c.get()))
    }

    #[test]
    fn live_and_seen_cache_hit_lockfree_same_and_cross_thread() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let res = 0x7780_0001usize;
        let desc = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let expected = View::Shader(res, Some(desc));
        let [i, generation] = words_for(expected.clone());
        assert_eq!(generation >> KIND_SHIFT, 0);
        assert!((1..=GENERATIONS).contains(&generation));
        assert_eq!(live_generation(i), generation);
        assert!(is_view_live(i, generation));
        assert!(is_record_live(i, generation));

        // 同线程由 `words_for` 已预热 `TLS_VIEWS`，即使当前线程独占持有 `VIEWS` 写锁亦零锁命中并返回准确视图。
        let (h0, m0) = seen_counts();
        {
            let _write_guard = views_write();
            for _ in 0..8 {
                assert_eq!(view_at(i, generation), Some(expected.clone()));
            }
        }
        let (h1, m1) = seen_counts();
        assert_eq!((h1 - h0, m1 - m0), (8, 0));

        // 多线程各自拥有独立 `TLS_VIEWS`：首次查询各回填一次，随后重复查询全部无锁命中。
        std::thread::scope(|s| {
            for _ in 0..3 {
                let exp = expected.clone();
                s.spawn(move || {
                    let (th0, tm0) = seen_counts();
                    assert_eq!(view_at(i, generation), Some(exp.clone()));
                    let (th1, tm1) = seen_counts();
                    assert_eq!((th1 - th0, tm1 - tm0), (0, 1));
                    for _ in 0..16 {
                        assert_eq!(view_at(i, generation), Some(exp.clone()));
                    }
                    let (th2, tm2) = seen_counts();
                    assert_eq!((th2 - th1, tm2 - tm1), (16, 0));
                });
            }
        });

        forget(res);
        assert_ne!(live_generation(i), generation);
        assert!(!is_view_live(i, generation));
        assert!(!is_record_live(i, generation));
        assert_eq!(view_at(i, generation), None);
    }

    #[test]
    fn seen_cache_retains_dozens_of_interleaved_views_without_thrashing() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 构造 64 个不同直接映射桶的常规视图（混合 SRV、UAV 与 Sampler），模拟单帧交替查询。
        let mut used_buckets = vec![false; TLS_ENTRY_SLOTS];
        let mut kept: Vec<([u32; 2], View, Option<usize>)> = Vec::with_capacity(64);
        let mut extra_resources = Vec::new();
        let mut seq = 0usize;
        while kept.len() < 64 {
            let k = seq;
            seq += 1;
            let (view, res) = if kept.len() < 40 {
                let r = 0x7781_0000usize + k;
                (View::Shader(r, Some([k as u32; 10])), Some(r))
            } else if kept.len() < 56 {
                let r = 0x7782_0000usize + k;
                (View::Unordered(r, 0, Some([k as u32; 10])), Some(r))
            } else {
                let mut s = [0u32; 13];
                s[0] = 0x7783_0000 + k as u32;
                (View::Sampler(s), None)
            };
            let words = words_for(view.clone());
            assert_eq!(words[1] >> KIND_SHIFT, 0);
            let bucket = (words[0] as usize ^ (words[1] as usize).wrapping_mul(0x9E37_79B9))
                & (TLS_ENTRY_SLOTS - 1);
            if used_buckets[bucket] {
                if let Some(r) = res {
                    extra_resources.push(r);
                }
                continue;
            }
            used_buckets[bucket] = true;
            kept.push((words, view, res));
        }

        // 首轮预热：全部写入当前线程 `TLS_VIEWS`。
        for (words, expected, _) in &kept {
            assert_eq!(view_at(words[0], words[1]), Some(expected.clone()));
        }

        // 连续两轮交替重查全部 64 个视图（并在第二轮中独占持有 `VIEWS` 写锁）：须 100% 无锁命中。
        let (h0, m0) = seen_counts();
        for (words, expected, _) in &kept {
            assert_eq!(view_at(words[0], words[1]), Some(expected.clone()));
        }
        {
            let _write_guard = views_write();
            for (words, expected, _) in kept.iter().rev() {
                assert_eq!(view_at(words[0], words[1]), Some(expected.clone()));
            }
        }
        let (h1, m1) = seen_counts();
        assert_eq!(h1 - h0, 128, "64 个交替视图两轮复查应全部命中 TLS_VIEWS");
        assert_eq!(m1 - m0, 0, "交替复查不应发生任何 TLS 未命中回退");

        for (_, _, res) in kept {
            if let Some(r) = res {
                forget(r);
            }
        }
        for r in extra_resources {
            forget(r);
        }
    }

    #[test]
    fn forget_clears_live_and_blocks_stale_seen_on_all_threads() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let res = 0x7784_0001usize;
        let counter = 0x7784_0002usize;
        let srv = View::Shader(res, Some([0x11; 10]));
        let uav = View::Unordered(res, counter, Some([0x22; 10]));
        let [i_srv, g_srv] = words_for(srv.clone());
        let [i_uav, g_uav] = words_for(uav.clone());

        // 本线程与其他线程先各自查询并把两个视图缓存进各自的 `TLS_VIEWS`。
        assert_eq!(view_at(i_srv, g_srv), Some(srv.clone()));
        assert_eq!(view_at(i_uav, g_uav), Some(uav.clone()));

        let warmed = std::sync::Barrier::new(3);
        let after_forget = std::sync::Barrier::new(3);
        std::thread::scope(|s| {
            for _ in 0..2 {
                let srv = srv.clone();
                let uav = uav.clone();
                let warmed = &warmed;
                let after_forget = &after_forget;
                s.spawn(move || {
                    assert_eq!(view_at(i_srv, g_srv), Some(srv.clone()));
                    assert_eq!(view_at(i_uav, g_uav), Some(uav.clone()));
                    assert_eq!(view_at(i_srv, g_srv), Some(srv));
                    assert_eq!(view_at(i_uav, g_uav), Some(uav));
                    warmed.wait();
                    after_forget.wait();
                    // `forget` 之后同一线程再次查询旧 `(i, gen)` 必立即返回 `None`。
                    assert_eq!(view_at(i_srv, g_srv), None);
                    assert_eq!(view_at(i_uav, g_uav), None);
                });
            }
            warmed.wait();
            forget(res);
            // 持有 `VIEWS` 写锁期间检查：处于 `free` 时 `ENTRY_GENS` 必为 `0`，
            // 且无论是否被复用，旧 `(i, gen)` 均须立即无锁返回 `None`。
            {
                let views = views_write();
                if views.free.contains(&i_srv) {
                    assert_eq!(live_generation(i_srv), 0);
                }
                if views.free.contains(&i_uav) {
                    assert_eq!(live_generation(i_uav), 0);
                }
                assert_eq!(view_at(i_srv, g_srv), None);
                assert_eq!(view_at(i_uav, g_uav), None);
            }
            after_forget.wait();
        });

        forget(counter);
    }

    #[test]
    fn freed_slot_reuse_wraparound_and_bounds_guard() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 世代边界、零世代与越界保护。
        assert_eq!(next_generation(0), 1);
        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(GENERATIONS - 1), GENERATIONS);
        assert_eq!(next_generation(GENERATIONS), 1);
        assert_eq!(view_at(0, 0), None);
        assert!(!is_view_live(0, 0));
        assert!(!is_record_live(0, 0));
        assert_eq!(view_at(VIEWS_GEN_CAP as u32, 1), None);
        assert_eq!(view_at(u32::MAX, 1), None);
        assert!(!is_record_live(VIEWS_GEN_CAP as u32, 1));

        // 验证 `free` 槽位复用同 `i`、递增 `generation`，旧 `(i, old_gen)` 保持失效，
        // 且 `free` 期间即使传入预期下一代世代也因 `LIVE == 0` 返回 `None`。
        let mut verified_reuse = false;
        for attempt in 0usize..32 {
            let r1 = 0x7785_0000usize + attempt * 2;
            let r2 = r1 + 1;
            let v1 = View::Shader(r1, Some([0xA0 + attempt as u32; 10]));
            let v2 = View::Shader(r2, Some([0xB0 + attempt as u32; 10]));
            let [i1, g1] = words_for(v1.clone());
            assert_eq!(view_at(i1, g1), Some(v1.clone()));
            assert_eq!(view_at(i1, g1), Some(v1));

            forget(r1);
            assert_eq!(view_at(i1, g1), None);
            let still_free = {
                let views = views_read();
                if views.free.contains(&i1) {
                    assert_eq!(live_generation(i1), 0);
                    assert!(!is_view_live(i1, next_generation(g1)));
                    assert!(!is_record_live(i1, next_generation(g1)));
                    assert_eq!(view_at(i1, next_generation(g1)), None);
                    true
                } else {
                    false
                }
            };
            if !still_free {
                continue;
            }

            let [i2, g2] = words_for(v2.clone());
            if i2 != i1 {
                forget(r2);
                continue;
            }
            assert_eq!(g2, next_generation(g1));
            assert_ne!(g2, g1);
            assert_eq!(live_generation(i1), g2);
            // 旧世代仍不可用，新世代正确返回并由新线程冷查回填后命中 TLS。
            assert_eq!(view_at(i1, g1), None);
            assert_eq!(view_at(i2, g2), Some(v2.clone()));
            std::thread::scope(|s| {
                let exp = v2.clone();
                s.spawn(move || {
                    let (h0, m0) = seen_counts();
                    assert_eq!(view_at(i2, g2), Some(exp.clone()));
                    let (h1, m1) = seen_counts();
                    assert_eq!((h1 - h0, m1 - m0), (0, 1));
                    assert_eq!(view_at(i2, g2), Some(exp));
                    let (h2, m2) = seen_counts();
                    assert_eq!((h2 - h1, m2 - m1), (1, 0));
                });
            });

            forget(r2);
            verified_reuse = true;
            break;
        }
        assert!(verified_reuse, "应在有限尝试内复现 free 槽位同索引复用");

        // 验证 `GENERATIONS` 回绕路径：`forget` 须跳过 `0` 落到 `1` 且 `LIVE` 清 `0`。
        let mut verified_wrap = false;
        for attempt in 0usize..16 {
            let r_wrap = 0x7786_0001usize + attempt * 2;
            let r_next = r_wrap + 1;
            let v_wrap = View::Shader(r_wrap, Some([0xC0 + attempt as u32; 10]));
            let v_next = View::Shader(r_next, Some([0xD0 + attempt as u32; 10]));
            let i_wrap = {
                let mut views = views_write();
                let [i, _] = views.entry(v_wrap.clone());
                views.list[i as usize].1 = GENERATIONS;
                publish_live(i, GENERATIONS);
                i
            };
            assert_eq!(view_at(i_wrap, GENERATIONS), Some(v_wrap));
            forget(r_wrap);
            assert_eq!(view_at(i_wrap, GENERATIONS), None);
            assert_eq!(view_at(i_wrap, 0), None);
            let wrapped_reused = {
                let mut views = views_write();
                if views.free.last() != Some(&i_wrap) {
                    false
                } else {
                    assert_eq!(live_generation(i_wrap), 0);
                    assert_eq!(views.list[i_wrap as usize].1, 1);
                    assert_eq!(view_at(i_wrap, 1), None);
                    let [i_new, g_new] = views.entry(v_next.clone());
                    assert_eq!((i_new, g_new), (i_wrap, 1));
                    assert_eq!(live_generation(i_wrap), 1);
                    true
                }
            };
            if wrapped_reused {
                assert_eq!(view_at(i_wrap, 1), Some(v_next));
                forget(r_next);
                verified_wrap = true;
                break;
            }
        }
        assert!(verified_wrap, "应在有限尝试内复现 GENERATIONS 回绕到 1");
    }

    #[test]
    fn free_ownerless_clears_live_and_invalidates_tls_cache() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 构造溢出内联地址位宽的常驻无主视图以落入 `Views::list`。
        let view = View::Constant(1u64 << CONSTANT_ADDRESS_BITS, 256);
        let [i, g] = {
            let mut views = views_write();
            views.entry(view.clone())
        };
        assert_eq!(g >> KIND_SHIFT, 0);
        assert_eq!(live_generation(i), g);
        assert_eq!(view_at(i, g), Some(view.clone()));
        assert_eq!(view_at(i, g), Some(view));

        {
            let mut views = views_write();
            views.free_ownerless(i, g);
            assert_eq!(live_generation(i), 0);
            assert_eq!(view_at(i, g), None);
            assert_eq!(view_at(i, next_generation(g)), None);
        }
    }

    #[test]
    fn concurrent_create_forget_reuse_and_reads_stay_race_free() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::collections::VecDeque;
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
        };

        const WRITERS: usize = 2;
        const READERS: usize = 4;
        const ITERS: usize = 160;
        const WINDOW: usize = 12;

        // 活跃集合供读线程高频并发读取；已释放集合仅在 `forget` 返回后写入，读线程须 100% 读到 `None`。
        let active: Mutex<Vec<([u32; 2], View)>> = Mutex::new(Vec::new());
        let forgotten: Mutex<Vec<[u32; 2]>> = Mutex::new(Vec::new());
        let done = AtomicBool::new(false);

        std::thread::scope(|s| {
            for r in 0..READERS {
                let active = &active;
                let forgotten = &forgotten;
                let done = &done;
                s.spawn(move || {
                    let mut checks = 0usize;
                    loop {
                        let live_snap = active.lock().unwrap().clone();
                        for (words, expected) in &live_snap {
                            if let Some(actual) = view_at(words[0], words[1]) {
                                assert_eq!(
                                    &actual, expected,
                                    "reader {r}: 并发读写期间读到与世代不匹配的视图"
                                );
                            }
                            checks += 1;
                        }
                        let dead_snap = forgotten.lock().unwrap().clone();
                        for words in &dead_snap {
                            assert_eq!(
                                view_at(words[0], words[1]),
                                None,
                                "reader {r}: forget 完成后严禁通过 ENTRY_GENS/TLS 读到旧视图"
                            );
                            checks += 1;
                        }
                        if done.load(Ordering::Acquire) {
                            let final_dead = forgotten.lock().unwrap().clone();
                            for words in &final_dead {
                                assert_eq!(view_at(words[0], words[1]), None);
                            }
                            break;
                        }
                        std::thread::yield_now();
                    }
                    assert!(checks > 0);
                });
            }

            let mut writer_handles = Vec::new();
            for w in 0..WRITERS {
                let active = &active;
                let forgotten = &forgotten;
                writer_handles.push(s.spawn(move || {
                    let mut window: VecDeque<(usize, [u32; 2])> = VecDeque::with_capacity(WINDOW + 1);
                    for iter in 0..ITERS {
                        let res = 0x7790_0000usize + w * 0x10_0000 + iter + 1;
                        let mut desc = [0u32; 10];
                        desc[0] = (res & 0xFFFF_FFFF) as u32;
                        desc[1] = w as u32;
                        desc[2] = iter as u32;
                        let view = View::Shader(res, Some(desc));
                        let words = words_for(view.clone());
                        assert_eq!(words[1] >> KIND_SHIFT, 0);
                        // 写线程自身热读两次以同步压测本线程 `TLS_VIEWS`。
                        assert_eq!(view_at(words[0], words[1]), Some(view.clone()));
                        assert_eq!(view_at(words[0], words[1]), Some(view.clone()));

                        active.lock().unwrap().push((words, view));
                        window.push_back((res, words));

                        if window.len() > WINDOW
                            && let Some((old_res, old_words)) = window.pop_front()
                        {
                            forget(old_res);
                            assert_eq!(view_at(old_words[0], old_words[1]), None);
                            {
                                let mut a = active.lock().unwrap();
                                a.retain(|(w_item, _)| *w_item != old_words);
                            }
                            forgotten.lock().unwrap().push(old_words);
                        }
                    }
                    while let Some((old_res, old_words)) = window.pop_front() {
                        forget(old_res);
                        assert_eq!(view_at(old_words[0], old_words[1]), None);
                        {
                            let mut a = active.lock().unwrap();
                            a.retain(|(w_item, _)| *w_item != old_words);
                        }
                        forgotten.lock().unwrap().push(old_words);
                    }
                }));
            }
            for h in writer_handles {
                h.join().unwrap();
            }
            done.store(true, Ordering::Release);
        });
    }

    /// 验证 `TlsViewsCache` 扩容至 `16384` 后可堆上无栈溢初始化，
    /// 并容纳 `> 8192` 个不同 `shape_id` 与表项而不发生 `4096/8192` 直映碰撞抖动。
    #[test]
    fn tls_views_cache_16384_capacity_holds_over_8192_distinct_shapes_and_entries() {
        let mut cache = TlsViewsCache::new();
        assert_eq!(cache.shapes.len(), 16384);
        assert_eq!(cache.entries.len(), 16384);
        assert_eq!(cache.shapes.len(), TLS_SHAPE_SLOTS);
        assert_eq!(cache.entries.len(), TLS_ENTRY_SLOTS);

        // 连续写入 12,000 个不同 `shape_id`（覆盖 5 小时 11k+ 视图规模），验证全部无碰撞保留。
        for id in 0..12_000u32 {
            let mut r = [0u32; 14];
            r[0] = id;
            let shape: Shape = (false, r, [0u32; 14]);
            cache.shapes[(id as usize) & (TLS_SHAPE_SLOTS - 1)] = Some((id, shape));
        }
        for id in 0..12_000u32 {
            let slot = cache.shapes[(id as usize) & (TLS_SHAPE_SLOTS - 1)];
            assert_eq!(slot.map(|(got, _)| got), Some(id), "shape {id} 不应在 16384 容量内被覆盖");
        }

        // `i = 100` 与 `i = 100 + 8192` 在旧 `8192` 直映表必撞桶，扩容至 `16384` 后分属不同桶。
        let g = 1usize;
        let b1 = (100usize ^ g.wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
        let b2 = ((100usize + 8192) ^ g.wrapping_mul(0x9E37_79B9)) & (TLS_ENTRY_SLOTS - 1);
        assert_ne!(b1, b2);
    }

    #[cfg(windows)]
    #[test]
    fn copied_before_drainer_batches_preempts_and_skips_unregistered_heaps() {
        assert!(!is_round_pending(5, 5));
        assert!(is_round_pending(6, 5));

        // 1. 分批排空（64 槽/批）+ 新提交轮抢占让出 + `CopiedBatchStep::Yield` 并发前让出 + 空闲窗口续跑直至清零。
        assert_eq!(COPIED_BEFORE_BATCH, 64);
        assert_eq!(SYNC_MAKE_GRAIN, 32);
        let mut drainer = CopiedBeforeDrainer::default();
        drainer.enqueue(0x1000_0000, 0x1001_0000, 32, 0x1111, (0..200u32).collect());
        assert_eq!(drainer.pending_slots(), 200);

        let mut seen: Vec<u32> = Vec::new();
        let mut batches: Vec<usize> = Vec::new();
        let done_batches = std::cell::Cell::new(0usize);
        let (m1, d1, y1) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || done_batches.get() >= 1,
            |start, end, step, at, chunk| {
                assert_eq!((start, end, step, at), (0x1000_0000, 0x1001_0000, 32, 0x1111));
                done_batches.set(done_batches.get() + 1);
                batches.push(chunk.len());
                seen.extend_from_slice(chunk);
                CopiedBatchStep::Done
            },
        );
        assert!(y1, "首批完成后检测到新提交轮应立刻让出");
        assert_eq!((m1, d1), (64, 0));
        assert_eq!(batches, vec![64]);
        assert_eq!(drainer.pending_slots(), 136);

        // 模拟 `each_view` 启动前返回 `CopiedBatchStep::Yield`：不得推进 offset，保留整批待下次续跑。
        let (my, dy, yy) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || false,
            |_, _, _, _, _| CopiedBatchStep::Yield,
        );
        assert!(yy);
        assert_eq!((my, dy), (0, 0));
        assert_eq!(drainer.pending_slots(), 136);

        let (m2, d2, y2) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || false,
            |start, end, step, at, chunk| {
                assert_eq!((start, end, step, at), (0x1000_0000, 0x1001_0000, 32, 0x1111));
                batches.push(chunk.len());
                seen.extend_from_slice(chunk);
                CopiedBatchStep::Done
            },
        );
        assert!(!y2);
        assert_eq!((m2, d2), (136, 0));
        assert_eq!(batches, vec![64, 64, 64, 8]);
        assert_eq!(drainer.pending_slots(), 0);
        assert_eq!(seen, (0..200u32).collect::<Vec<_>>());

        // 2. 批次间目标堆注销：首批存活镜像、次批校验失败后立即安全丢弃该堆剩余槽，并继续处理后续存活堆。
        drainer.enqueue(0x2000_0000, 0x2001_0000, 32, 0x2222, (0..200u32).collect());
        drainer.enqueue(0x3000_0000, 0x3001_0000, 32, 0x3333, (0..100u32).collect());
        let mut dead_calls = 0usize;
        let mut live_slots = 0usize;
        let (m3, d3, y3) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || false,
            |_, _, _, at, chunk| {
                if at == 0x2222 {
                    dead_calls += 1;
                    if dead_calls == 1 {
                        CopiedBatchStep::Done
                    } else {
                        CopiedBatchStep::DeadHeap
                    }
                } else {
                    assert_eq!(at, 0x3333);
                    live_slots += chunk.len();
                    CopiedBatchStep::Done
                }
            },
        );
        assert!(!y3);
        assert_eq!((m3, d3), (64 + 100, 136));
        assert_eq!(live_slots, 100);
        assert_eq!(drainer.pending_slots(), 0);

        // 3. 真实 `SHADER_HEAPS` 校验路径：未注册伪地址条目被安全丢弃且绝不解引用。
        drainer.enqueue(0x7fff_0000, 0x7fff_1000, 32, 0xdead_beef, vec![1, 2, 3]);
        drain_copied_before(&mut drainer);
        assert_eq!(drainer.pending_slots(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn fused_mirror_dispatch_and_kept_sweep_throttle_boundaries() {
        assert_eq!(SYNC_MAKE_GRAIN, 32);

        // 1. 双空边界：总作业数为 0。
        assert_eq!(fused_mirror_jobs(0, 0, SYNC_MAKE_GRAIN), (0, 0));
        assert_eq!(fused_mirror_job_at(0, 0, 0, 0, SYNC_MAKE_GRAIN), None);

        // 2. 仅 `null_clear` / 仅 `make` 单侧边界。
        let (nj, tj) = fused_mirror_jobs(33, 0, SYNC_MAKE_GRAIN);
        assert_eq!((nj, tj), (2, 2));
        assert_eq!(fused_mirror_job_at(0, 33, 0, nj, SYNC_MAKE_GRAIN), Some(MirrorJob::NullClear(0, 32)));
        assert_eq!(fused_mirror_job_at(1, 33, 0, nj, SYNC_MAKE_GRAIN), Some(MirrorJob::NullClear(32, 33)));
        assert_eq!(fused_mirror_job_at(2, 33, 0, nj, SYNC_MAKE_GRAIN), None);

        let (nj, tj) = fused_mirror_jobs(0, 65, SYNC_MAKE_GRAIN);
        assert_eq!((nj, tj), (0, 3));
        assert_eq!(fused_mirror_job_at(0, 0, 65, nj, SYNC_MAKE_GRAIN), Some(MirrorJob::Make(0, 32)));
        assert_eq!(fused_mirror_job_at(1, 0, 65, nj, SYNC_MAKE_GRAIN), Some(MirrorJob::Make(32, 64)));
        assert_eq!(fused_mirror_job_at(2, 0, 65, nj, SYNC_MAKE_GRAIN), Some(MirrorJob::Make(64, 65)));
        assert_eq!(fused_mirror_job_at(3, 0, 65, nj, SYNC_MAKE_GRAIN), None);

        // 3. 混合融合派发：单次 `0..total_jobs` 精确无重无漏覆盖 `null_clear` 与 `make`。
        for &(null_len, make_len, grain) in &[
            (1usize, 1usize, 32usize),
            (32, 32, 32),
            (33, 65, 32),
            (100, 17, 32),
            (2, 3, 0),
        ] {
            let (null_jobs, total_jobs) = fused_mirror_jobs(null_len, make_len, grain);
            let mut covered_null = 0usize;
            let mut covered_make = 0usize;
            for job in 0..total_jobs {
                match fused_mirror_job_at(job, null_len, make_len, null_jobs, grain) {
                    Some(MirrorJob::NullClear(from, to)) => {
                        assert_eq!(from, covered_null);
                        assert!(to > from && to <= null_len);
                        covered_null = to;
                    }
                    Some(MirrorJob::Make(from, to)) => {
                        assert_eq!(from, covered_make);
                        assert!(to > from && to <= make_len);
                        covered_make = to;
                    }
                    None => panic!("job {job} out of total {total_jobs} must map to a slice"),
                }
            }
            assert_eq!(covered_null, null_len);
            assert_eq!(covered_make, make_len);
            assert_eq!(fused_mirror_job_at(total_jobs, null_len, make_len, null_jobs, grain), None);
        }

        // 4. `sweep_heaps_kept` 50 ms 最小间隔节流与 `has_pending_sync_round` 即时抑制。
        assert_eq!(KEPT_SWEEP_MIN_INTERVAL, std::time::Duration::from_millis(50));
        let t0 = std::time::Instant::now();
        assert!(should_run_kept_sweep(None, t0, false));
        assert!(!should_run_kept_sweep(None, t0, true));
        assert!(!should_run_kept_sweep(
            Some(t0),
            t0 + std::time::Duration::from_millis(49),
            false,
        ));
        assert!(should_run_kept_sweep(
            Some(t0),
            t0 + std::time::Duration::from_millis(50),
            false,
        ));
        assert!(!should_run_kept_sweep(
            Some(t0),
            t0 + std::time::Duration::from_millis(200),
            true,
        ));

        // 5. 多堆排空在堆间切换遇到新提交轮时立即让出并保留次堆全部待处理槽。
        let mut drainer = CopiedBeforeDrainer::default();
        drainer.enqueue(0x4000_0000, 0x4001_0000, 32, 0x4444, (0..32u32).collect());
        drainer.enqueue(0x5000_0000, 0x5001_0000, 32, 0x5555, (0..40u32).collect());
        let done_heaps = std::cell::Cell::new(0usize);
        let (m1, d1, y1) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || done_heaps.get() >= 1,
            |_, _, _, at, chunk| {
                assert_eq!(at, 0x4444);
                assert_eq!(chunk.len(), 32);
                done_heaps.set(done_heaps.get() + 1);
                CopiedBatchStep::Done
            },
        );
        assert!(y1);
        assert_eq!((m1, d1), (32, 0));
        assert_eq!(drainer.pending_slots(), 40);
        let (m2, d2, y2) = drainer.drain_until_yield(
            COPIED_BEFORE_BATCH,
            || false,
            |_, _, _, at, chunk| {
                assert_eq!(at, 0x5555);
                assert_eq!(chunk.len(), 40);
                CopiedBatchStep::Done
            },
        );
        assert!(!y2);
        assert_eq!((m2, d2), (40, 0));
        assert_eq!(drainer.pending_slots(), 0);
    }

    #[test]
    fn views_kept_atomic_stats_and_ownerless_second_chance() {
        let _serial = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut views = Views {
            list: Vec::new(),
            index: FastViewMap::default(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
            shapes: Vec::new(),
            shape_index: FastViewMap::default(),
            constants: 0,
            placed: 0,
        };
        let cap = 8usize;
        let mut items = Vec::new();
        for k in 0..cap {
            let v = View::Constant(0x1000 + (k as u64) * 256, 256);
            let words = views.entry_with_cap(v.clone(), cap);
            items.push((v, words));
        }
        assert_eq!(views.constants, cap as u64);
        assert_eq!(views.ownerless.len(), cap);
        // 标记队首 0 号无主条目为近期热用，淘汰新条目时应给它二次机会并改为淘汰 1 号。
        mark_ownerless_used(items[0].1[0]);
        let extra_v = View::Constant(0x9000, 256);
        let _extra = views.entry_with_cap(extra_v.clone(), cap);
        assert!(views.index.contains_key(&items[0].0), "热用无主槽应获二次机会保留");
        assert!(
            !views.index.contains_key(&items[1].0),
            "未标记热用的冷槽应优先淘汰"
        );
        assert!(views.index.contains_key(&extra_v));
        // 新条先占槽 8 再把槽 1 推入 `free`，`list` 中仍有 9 个 Constant 槽（1 个空闲待复用），与原全表扫描口径一致。
        let count_consts = |v: &Views| v.list.iter().filter(|(x, _)| matches!(x, View::Constant(..))).count() as u64;
        assert_eq!(views.free.len(), 1);
        assert_eq!(views.constants, count_consts(&views));
        assert_eq!(views.constants, (cap + 1) as u64);
        assert_eq!(VIEWS_KEEP_STATS[0].load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(VIEWS_KEEP_STATS[2].load(std::sync::atomic::Ordering::Relaxed), (cap + 1) as u64);
        #[cfg(feature = "diagnostics")]
        assert_eq!(views_kept()[4], (cap + 1) as u64);
        // 复用被释放的槽 1 写入 `View::Placed`：`constants` 精确减回 `cap`，`placed` 增至 `1`，`free` 归零。
        let _ = views.entry_with_cap(View::Placed(false, [0; 14], [0; 16]), cap + 2);
        assert_eq!(views.free.len(), 0);
        assert_eq!(views.constants, cap as u64);
        assert_eq!(views.constants, count_consts(&views));
        assert_eq!(views.placed, 1);
        assert_eq!(VIEWS_KEEP_STATS[2].load(std::sync::atomic::Ordering::Relaxed), cap as u64);
        assert_eq!(VIEWS_KEEP_STATS[3].load(std::sync::atomic::Ordering::Relaxed), 1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(views_kept()[5], 1);
        // 恢复全局 `VIEWS` 对应的存活世代与原子统计镜像，避免影响同进程其他测试。
        let g = views_write();
        for idx in 0..views.list.len() {
            if let Some((v, generation)) = g.list.get(idx)
                && g.index.get(v) == Some(&(idx as u32))
            {
                publish_live(idx as u32, *generation);
            } else {
                clear_live(idx as u32);
            }
        }
        g.publish_keep_stats();
    }

    #[test]
    fn heap_is_placed_distinguishes_placed_and_owned_heaps() {
        let mut backing = vec![0u8; 64 * 32];
        let address = backing.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: 0,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        // 标准非放置堆（由宿主自管内存）
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut h), S_OK);
        assert!(!heap(h).is_placed(), "宿主分配的常规描述符堆不应判为 placed");
        release(h);

        // 尺寸不匹配的非放置退化路径
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert!(!heap(h).is_placed(), "placement 尺寸不匹配时不应判为 placed");
        release(h);

        // 放置于标题内存中的描述符堆
        assert_eq!(create(desc, Placement { address, size: 64 * 32 }, &mut h), S_OK);
        assert!(heap(h).is_placed(), "放置式描述符堆必须识别为 placed 以禁止跳过槽内容哈希");
        release(h);
    }
}
