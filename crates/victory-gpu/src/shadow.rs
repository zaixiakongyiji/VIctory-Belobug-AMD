//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// `Shadow::ranged` 缓存槽位数：槽 0 固定保留最宽非整页区间，槽 `1..16` 循环替换。
const RANGED_SLOTS: usize = 16;

/// 记录含非整页边界的最近刷新区间，供 `Shadow::nothing_new` 与 `Shadow::copy_stale` 复用；
/// 整页对齐区间已完整写入 `CopiedState::pages`，不占此缓存。
struct RangedCache {
    slots: [(usize, usize, u64); RANGED_SLOTS],
    used: usize,
    next: usize,
}

impl Default for RangedCache {
    fn default() -> Self {
        Self {
            slots: [(0, 0, 0); RANGED_SLOTS],
            used: 0,
            next: 1,
        }
    }
}

impl RangedCache {
    #[inline]
    fn get(&self, from: usize, to: usize) -> u64 {
        if self.used == 0 {
            return 0;
        }
        let mut best = 0u64;
        for &(r_from, r_to, at) in &self.slots[..self.used] {
            if r_from <= from && to <= r_to && at > best {
                best = at;
            }
        }
        best
    }

    fn record(&mut self, from: usize, to: usize, now: u64) {
        if from >= to || now == 0 {
            return;
        }
        for slot in &mut self.slots[..self.used] {
            if slot.0 == from && slot.1 == to {
                slot.2 = slot.2.max(now);
                return;
            }
        }
        if self.used == 0 {
            self.slots[0] = (from, to, now);
            self.used = 1;
            return;
        }
        let len = to - from;
        let widest = self.slots[0].1.saturating_sub(self.slots[0].0);
        if len >= widest {
            let displaced = self.slots[0];
            self.slots[0] = (from, to, now);
            // 旧最宽区间未被新区间包含时降级保留至循环槽，避免零星宽刷新挤丢另一处非整页热点。
            if !(from <= displaced.0 && displaced.1 <= to) {
                let idx = self.next;
                self.slots[idx] = displaced;
                self.used = self.used.max(idx + 1);
                self.next = if idx + 1 >= RANGED_SLOTS { 1 } else { idx + 1 };
            }
            return;
        }
        let idx = self.next;
        self.slots[idx] = (from, to, now);
        self.used = self.used.max(idx + 1);
        self.next = if idx + 1 >= RANGED_SLOTS { 1 } else { idx + 1 };
    }
}

/// 单个 64 KiB 页内最多跟踪 16 个 4 KiB 子页的最近完整取样世代（稀疏分配，全整页缓冲零占用）。
const MAX_SUB_PAGE_ENTRIES: usize = 1024;

#[derive(Clone, Copy, Default)]
struct SubPageEntry {
    /// 已完整取样过的 4 KiB 子页位图（bit k 对应第 k 个 4 KiB 子页在缓冲内的全部字节）。
    covered_mask: u16,
    /// 各 4 KiB 子页最近一次完整取样的 asking 世代（0 表示从未完整取样）。
    sub_at: [u64; 16],
}

/// 将每页拷贝序号、16 槽非整页 `RangedCache` 与稀疏 4 KiB 子页世代表合并至同一互斥锁，
/// 使 `Shadow::nothing_new` / `plan_refresh_if_changed` / `plan_stale_runs` 均在单锁内完成。
struct CopiedState {
    pages: Vec<u64>,
    ranged: RangedCache,
    /// 稀疏 4 KiB 子页世代表（按 `page - base` 索引，仅当发生非整 64 KiB 刷新时懒分配）。
    sub_pages: Option<crate::host::ByCopy<SubPageEntry>>,
}

impl CopiedState {
    fn new(pages: usize) -> Self {
        Self {
            pages: vec![0; pages],
            ranged: RangedCache::default(),
            sub_pages: None,
        }
    }

    /// 计算 64 KiB 页 `page` 与缓冲 `[start, end)` 相交的有效 4 KiB 子页掩码。
    #[inline]
    fn valid_sub_mask(page: usize, start: usize, end: usize) -> u16 {
        let page_start = page * PAGE;
        let lo = start.max(page_start);
        let hi = end.min(page_start.saturating_add(PAGE));
        if lo >= hi {
            return 0;
        }
        let k_first = (lo - page_start) / KERNEL_PAGE;
        let k_last = (hi - page_start).div_ceil(KERNEL_PAGE);
        let count = k_last - k_first;
        if count >= 16 {
            u16::MAX
        } else {
            (((1u32 << count) - 1) << k_first) as u16
        }
    }

    /// 计算 `[from, to)` 覆盖的全部 4 KiB 子页中已知的最早取样世代（任一子页未完整取样则返 0），
    /// 供 `nothing_new` 与融合规划在超过 16 槽 `RangedCache` 后仍能精准短路干净子页区间。
    fn sub_range_taken(&self, base: usize, from: usize, to: usize) -> u64 {
        let Some(subs) = self.sub_pages.as_ref() else {
            return 0;
        };
        if subs.is_empty() || from >= to {
            return 0;
        }
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        let mut min_taken = u64::MAX;
        for page in first..=last {
            let Some(idx) = page.checked_sub(base) else {
                return 0;
            };
            let Some(&page_at) = self.pages.get(idx) else {
                return 0;
            };
            let Some(entry) = subs.get(&idx) else {
                if page_at == 0 {
                    return 0;
                }
                min_taken = min_taken.min(page_at);
                continue;
            };
            let p_lo = (page * PAGE).max(from);
            let p_hi = ((page + 1) * PAGE).min(to);
            let k_first = (p_lo - page * PAGE) / KERNEL_PAGE;
            let k_last = (p_hi - page * PAGE).div_ceil(KERNEL_PAGE);
            for k in k_first..k_last {
                let sub_at = if (entry.covered_mask >> k) & 1 != 0 {
                    entry.sub_at[k].max(page_at)
                } else {
                    page_at
                };
                if sub_at == 0 {
                    return 0;
                }
                min_taken = min_taken.min(sub_at);
            }
        }
        if min_taken == u64::MAX { 0 } else { min_taken }
    }

    /// 记录 64 KiB 页内已完整覆盖的 4 KiB 子页世代；若该页全部有效子页均已覆盖则自动晋升至整页 `pages`。
    fn record_sub_pages(
        &mut self,
        idx: usize,
        page: usize,
        start: usize,
        end: usize,
        mask: u16,
        now: u64,
    ) {
        if mask == 0 || now == 0 {
            return;
        }
        let subs = self.sub_pages.get_or_insert_with(Default::default);
        if !subs.contains_key(&idx) && subs.len() >= MAX_SUB_PAGE_ENTRIES {
            return;
        }
        let page_at = self.pages[idx];
        let entry = subs.entry(idx).or_default();
        let mut bits = mask;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            entry.covered_mask |= 1 << k;
            entry.sub_at[k] = entry.sub_at[k].max(now);
        }
        let valid = Self::valid_sub_mask(page, start, end);
        if valid != 0 && (entry.covered_mask & valid) == valid {
            let mut min_at = u64::MAX;
            let mut max_at = 0u64;
            let mut v = valid;
            while v != 0 {
                let k = v.trailing_zeros() as usize;
                v &= v - 1;
                let t = entry.sub_at[k].max(page_at);
                min_at = min_at.min(t);
                max_at = max_at.max(t);
            }
            if min_at != u64::MAX && min_at > page_at {
                self.pages[idx] = min_at;
            }
            if max_at <= self.pages[idx] {
                subs.remove(&idx);
            }
        }
    }

    /// 整页世代更新至 `now` 后清理已被整页覆盖的稀疏子页条目。
    #[inline]
    fn clear_sub_page(&mut self, idx: usize) {
        if let Some(subs) = self.sub_pages.as_mut() {
            subs.remove(&idx);
        }
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on (and up to 16 non-page-aligned
    /// recent refresh ranges): the write-watch asking after which it was last
    /// copied (0: never).
    copied: Mutex<CopiedState>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free mirror of `pending.len()` so `Shadow::update`, `nothing_new`,
    /// `writes_pending`, and `writes_pending_in` skip `pending.lock()` on the
    /// 95%+ of buffers with no in-flight GPU writes.
    pending_count: std::sync::atomic::AtomicUsize,
    /// With `VICTORY_WC_NO_BACK=1`: ranges shaders wrote and that were not
    /// copied back ([`crate::wc::no_back`]): title memory there is older
    /// than the copy for good, so a refresh that cannot tell what the CPU
    /// wrote (not watched) leaves them out.
    card_owned: Mutex<crate::wc::Ranges>,
    /// 无锁快径标记 `card_owned` 是否非空（单调 `false -> true`，避免空集加锁）。
    card_owned_any: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// Per-64 KiB page bitmap of pages ever declared GPU-written by a shader.
    /// Enables lock-free range-aware `VICTORY_PORT_CBV_SHADOW=2` so read-only
    /// CBV sub-ranges inside a large heap (e.g. the 174 MB heap) are not
    /// blocked by skinning UAV writes in disjoint pages.
    gpu_written_pages: Box<[AtomicU64]>,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// Self weak handle for O(dirty) enrollment into [`DIRTY_CARDED`].
    self_weak: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// 若 `buffer` 来自 `Host::take_shared_buffer` 分桶池则记录其精确分桶大小（0 表示不归还池）。
    shared_alloc_size: u64,
    /// 该副本是否已从活跃映射表（`BUFFERS`/`LOOSE`/`EXACT`）移除失效，
    /// 供跨帧描述符缓存（`ListViews`）与 TLS `FOUND_SPANS` 零锁精准判活。
    invalidated: std::sync::atomic::AtomicBool,
    /// 若 `let_go_idle` 巡检发现该 `LOOSE` 窗口仅因外部仍持有 Arc/COM 引用（如 `HostHeap::kept`）
    /// 而不可驱逐，记录短跳过冷却截止时间（`now_ms + SHADOW_PIN_COOLDOWN_MS`）；
    /// 内存吃紧 / 显存高压 / 紧急压力（`urgent`）下始终绕过冷却，解钉后自动恢复驱逐并归还 `shared_pool`。
    pin_skip_until_ms: AtomicU64,
    /// 该 `Shadow` 是否已由 `let_go_idle` 经宿主 `RETIRED` 队列完成 `bury_lag` GPU 退役。
    /// 为 `true` 时在 `Shadow::drop` 中经 `return_shared_buffer_ready` 直接归还 `ready` 桶，避免二次 `bury_lag`。
    retired_for_gpu: std::sync::atomic::AtomicBool,
    /// 析构尾部回池守卫：声明于 `buffer` 之后，保证 `Shadow::buffer` 先行 `Release` 后再校验 `references == 1`
    /// 并按所有权移交归还 `SPARE_UAV` / `shared_pool`，彻底消除临时引用计数=2 竞态。
    return_on_drop: Option<PendingBufferReturn>,
}

/// 在 `Shadow::buffer` 释放后再执行的池化缓冲归还守卫。
enum PendingBufferReturn {
    Uav {
        buffer: Option<ID3D12Resource>,
        alloc: u64,
        gpu_retired: bool,
    },
    Shared {
        buffer: Option<ID3D12Resource>,
        data: usize,
        alloc: u64,
        gpu_retired: bool,
    },
}

impl Drop for PendingBufferReturn {
    fn drop(&mut self) {
        match self {
            Self::Uav { buffer, alloc, gpu_retired } => {
                if let Some(buf) = buffer.take()
                    && *alloc > 0
                {
                    if crate::host::references(&buf) == 1 {
                        if *gpu_retired {
                            crate::host::Host::return_uav_buffer_ready(buf, *alloc);
                        } else {
                            crate::host::Host::return_uav_buffer(buf, *alloc);
                        }
                    } else {
                        crate::host::Host::defer_return_uav_buffer(buf, *alloc);
                    }
                }
            }
            Self::Shared { buffer, data, alloc, gpu_retired } => {
                if let Some(buf) = buffer.take()
                    && *alloc > 0
                    && *data != 0
                {
                    let ptr = *data as *mut u8;
                    if crate::host::references(&buf) == 1 {
                        if *gpu_retired {
                            crate::host::return_shared_buffer_ready(buf, ptr, *alloc);
                        } else {
                            crate::host::return_shared_buffer(buf, ptr, *alloc);
                        }
                    } else {
                        crate::host::defer_return_shared_buffer(buf, ptr, *alloc);
                    }
                }
            }
        }
    }
}

/// CPU-side backing for a copy whose shader-visible buffer lives in local VRAM.
enum CardCpu {
    /// Traditional D3D12 `NON_LOCAL` (`L0`) shared buffer (used when
    /// `VICTORY_SEND_OWN=0` or `VICTORY_UPCHECK` is active).
    Gpu(ID3D12Resource),
    /// Plain host heap buffer (outside WDDM `NON_LOCAL` Shared GPU memory!)
    /// sized to exact `len.next_multiple_of(64)` instead of 64 KiB padding.
    /// Held here to keep the backing allocation alive for `Shadow::data`.
    Cpu(#[allow(dead_code)] Box<[u8]>),
    /// Zero-staging direct VRAM mode for read-only loose windows: no duplicate
    /// CPU copy and no `NON_LOCAL` GPU buffer (`send::take` reads title memory
    /// safely via `copy_mapped`).
    Direct,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side (D3D12 shared buffer, plain host heap, or direct).
    cpu: CardCpu,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// 实际计入 `CARD_BYTES[0]` 或 `WINDOW_CARD_BYTES` 的精确物理字节数，析构时严格成对扣减防漂移下溢。
    counted_bytes: u64,
    /// 若属 `by_address` 卡侧分配，记录计入 `BY_ADDRESS_CARD_BYTES` 与 `BY_ADDRESS_USED` 的精确物理字节数。
    by_address_bytes: u64,
    /// 若 `cpu` 为经 `take_shared_buffer` 池化分配的 `CardCpu::Gpu`，记录精确分桶字节数（否则为 0）。
    cpu_shared_alloc: u64,
    /// 若 `Shadow::buffer`（卡侧缓冲）来自 `SPARE_UAV` 池则记录其精确分桶大小（0 表示不归还 UAV 池）。
    uav_alloc: u64,
    /// 若 `Shadow::buffer` 回退至 `take_shared_buffer` 池化分配，记录 `(mapped_data, alloc_size)` 供析构回池。
    card_shared_alloc: (usize, u64),
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits_for`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose live WDDM budget fluctuates
///   around ~12.7–15.5 GiB under DWM/compositor): `(4, (budget_mb / 8).clamp(1024, 2048))` MiB,
///   shrinking dynamically when WDDM trims local budget mid-session.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, (budget_mb / 8).clamp(1024, 2048))
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

#[derive(Clone, Copy)]
struct CardLimitEnv {
    min_mb: Option<u64>,
    max_mb: Option<u64>,
    min_kb: Option<u64>,
}

fn card_limit_env() -> CardLimitEnv {
    static ENV: std::sync::OnceLock<CardLimitEnv> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| CardLimitEnv {
        min_mb: crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MIN_MB"),
        max_mb: crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MB"),
        min_kb: crate::residency::env_override_u64("VICTORY_CARD_BUFFERS_MIN_KB").filter(|&kib| kib > 0),
    })
}

/// 判断动态 `card_limits_for` 是否需要打印 `info!` 日志：
/// 首次必打；后续仅当 `min_bytes` 切档、`max_bytes` 变化 >= 128 MiB 或距上次打印 >= 30 s 时才打印，
/// 避免 WDDM 预算微幅抖动时刷屏。
fn should_log_card_limits(
    prev: Option<(u64, u64, u64)>,
    min_bytes: u64,
    max_bytes: u64,
    now_ms: u64,
) -> bool {
    const DELTA_BYTES: u64 = 128 << 20;
    const INTERVAL_MS: u64 = 30_000;
    let Some((prev_min, prev_max, prev_ms)) = prev else {
        return true;
    };
    if min_bytes == prev_min && max_bytes == prev_max {
        return false;
    }
    min_bytes != prev_min
        || max_bytes.abs_diff(prev_max) >= DELTA_BYTES
        || now_ms.saturating_sub(prev_ms) >= INTERVAL_MS
}

/// 按实时 DXGI 本地预算动态解析 `(min_bytes, max_bytes)`，消除启动时 `OnceLock` 固化上限
/// 导致运行期 WDDM 缩水至 ~12.7 GB 后缓冲副本仍按启动预算扩张挤爆纹理池的问题。
fn card_limits_for(vram_budget: Option<u64>) -> (u64, u64) {
    let env = card_limit_env();
    let (mut min_bytes, max_bytes) = resolve_card_limits(vram_budget, env.min_mb, env.max_mb);
    if let Some(kib) = env.min_kb {
        min_bytes = kib << 10;
    }
    if card_all() {
        min_bytes = 0;
    }
    static LOGGED_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
    static LOGGED_MAX: AtomicU64 = AtomicU64::new(u64::MAX);
    static LOGGED_AT_MS: AtomicU64 = AtomicU64::new(0);
    let prev_min = LOGGED_MIN.load(Ordering::Relaxed);
    let prev = (prev_min != u64::MAX).then(|| {
        (prev_min, LOGGED_MAX.load(Ordering::Relaxed), LOGGED_AT_MS.load(Ordering::Relaxed))
    });
    let now = crate::host::now_ms();
    if should_log_card_limits(prev, min_bytes, max_bytes, now) {
        LOGGED_MIN.store(min_bytes, Ordering::Relaxed);
        LOGGED_MAX.store(max_bytes, Ordering::Relaxed);
        LOGGED_AT_MS.store(now, Ordering::Relaxed);
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
    }
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted), both in bytes.
fn card_limits() -> (u64, u64) {
    let vram_budget = host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
    card_limits_for(vram_budget)
}

/// Whether `VICTORY_SEND_OWN` is active (default on): submissions copy dirty
/// ranges into a transient upload buffer via `shadow.card_data()`, so a card
/// copy's CPU side does not need to occupy WDDM `NON_LOCAL` Shared GPU memory.
fn send_own_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Whether card buffers may keep their CPU-side reference in plain host heap
/// memory (`CardCpu::Cpu`) instead of a D3D12 `NON_LOCAL` shared buffer.
fn card_cpu_heap_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        send_own_enabled()
            && !crate::host::upcheck::on()
            && std::env::var_os("VICTORY_CARD_CPU_HEAP").is_none_or(|v| v != "0")
    })
}

/// Whether read-only loose windows placed in local VRAM may skip allocating a
/// CPU-side shadow altogether (`CardCpu::Direct`), saving 100% of their
/// `NON_LOCAL` Shared GPU footprint, 100% of duplicate CPU commit, and half
/// the CPU copy work.
fn window_direct_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        card_cpu_heap_ok()
            && !send_changed()
            && !windows_own()
            && std::env::var_os("VICTORY_CARD_WINDOWS_DIRECT").is_none_or(|v| v != "0")
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
/// Budget counter for `by_address` local-VRAM arenas (paired with `Shadow::drop`).
static BY_ADDRESS_USED: AtomicU64 = AtomicU64::new(0);

/// 计算卡侧设备 UAV 缓冲的实际物理显存字节数：
/// 命中 `SPARE_UAV` 池分桶时按分桶大小（`uav_alloc`）记账，否则按 64 KiB 物理页对齐字节记账。
#[inline]
fn card_uav_physical_bytes(requested: u64, uav_alloc: u64) -> u64 {
    if uav_alloc > 0 {
        uav_alloc.max(requested)
    } else {
        requested.max(1).next_multiple_of(PIECE as u64)
    }
}

/// 预估 `take_card_uav_buffer(requested)` 将实际占用的物理显存字节数（供红线预判与计数器预占）。
#[inline]
fn card_uav_expected_bytes(requested: u64) -> u64 {
    crate::host::Host::card_uav_pool_bucket_size(requested)
        .unwrap_or_else(|| requested.max(1).next_multiple_of(PIECE as u64))
}

/// 计算回退到共享缓冲时的实际物理字节数。
#[inline]
fn card_shared_physical_bytes(requested: u64, shared_alloc: u64) -> u64 {
    if shared_alloc > 0 {
        shared_alloc.max(requested)
    } else {
        requested.max(1).next_multiple_of(PIECE as u64)
    }
}

/// 若实际物理分配字节与预占值存在差异，同步修正原子计数器确保加减绝对守恒。
#[inline]
fn adjust_counter(counter: &AtomicU64, reserved: u64, actual: u64) {
    if actual > reserved {
        counter.fetch_add(actual - reserved, Ordering::Relaxed);
    } else if reserved > actual {
        counter.fetch_sub(reserved - actual, Ordering::Relaxed);
    }
}

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes (diagnostics only).
/// 注意：绝不可从 `card_room_kept_for` 中扣减 `CARD_REFUSED`，否则瞬时峰值拒绝会自砍保护伞引发正反馈螺旋。
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// 按实时预算收敛 buffer 预留上限：`budget / 16`（收敛于 `[512 MiB, 1 GiB]`）与 `card_max_bytes` 取较小值。
fn card_room_kept_cap(vram_budget: Option<u64>, card_max_bytes: u64) -> u64 {
    const MIN_SEEN: u64 = 512 << 20;
    const MAX_SEEN: u64 = 1 << 30;
    let seen = vram_budget
        .filter(|&b| b > 0)
        .map_or(MAX_SEEN, |b| (b / 16).clamp(MIN_SEEN, MAX_SEEN));
    card_max_bytes.min(seen)
}

/// 计算为尚未分配的卡上缓冲保留的剩余安全显存额度（仅扣除当前实际占用的 `card_held`）。
fn card_room_kept_remaining(cap: u64, card_held: u64) -> u64 {
    cap.saturating_sub(card_held)
}

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies; dynamically scaled from live budget.
pub(crate) fn card_room_kept_for(vram_budget: Option<u64>) -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    let cap = card_room_kept_cap(vram_budget, card_limits_for(vram_budget).1);
    card_room_kept_remaining(cap, CARD_BYTES[0].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// 活跃已登记显存副本数镜像（`register_carded` 增、`Shadow::drop` 减，供 5s `card_stats()` O(1) 零锁读取）。
static CARDED_LIVE: AtomicU64 = AtomicU64::new(0);
/// Subset of [`CARDED`] that actually received dirty ranges since the last
/// [`card_dirty`] drain, avoiding an O(4,900+) `Weak::upgrade` scan on every
/// submission.
static DIRTY_CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Registers a newly-created carded [`Shadow`] in [`CARDED`] and initializes
/// its `self_weak` handle for O(dirty) tracking.
fn register_carded(shadow: &Arc<Shadow>) {
    let weak = Arc::downgrade(shadow);
    if shadow.self_weak.set(weak.clone()).is_ok() {
        CARDED_LIVE.fetch_add(1, Ordering::Relaxed);
    }
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    // Lazily prune dead weak entries when the vec grows large.
    if carded.len() >= 1024 && carded.len().is_multiple_of(512) {
        carded.retain(|w| w.strong_count() > 0);
    }
    carded.push(weak);
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
/// MiB of host copies in the PC's memory the card shares: title buffers'
/// copies, windows, and card copies' CPU sides in such memory (heartbeat).
pub(crate) fn shared_census() -> [u64; 3] {
    let shared = |s: &Shadow| s.place.is_none() && s.card.is_none() && !s.mapped;
    let side = |s: &Shadow| matches!(s.card.as_ref().map(|c| &c.cpu), Some(CardCpu::Gpu(_)));
    let mut n = [0u64; 3];
    for_each_buffer_map_read(|map| {
        for s in map.values().filter_map(|e| e.shadow.as_ref()) {
            n[0] += if shared(s) { s.len } else { 0 };
            n[2] += if side(s) { s.len } else { 0 };
        }
    });
    for_each_loose_shard_read(|map| {
        for s in map.values() {
            n[1] += if shared(s) { s.len } else { 0 };
            n[2] += if side(s) { s.len } else { 0 };
        }
    });
    n.map(|b| b >> 20)
}

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes（100% 零锁原子读取）。
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED_LIVE.load(Ordering::Relaxed);
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// `VICTORY_CARD_CENSUS=1`: the copies in the card's memory now, buffers
/// and windows apart: how many, their bytes, the bytes of title memory they
/// cover (overlaps once), and the bytes of those not asked for in 10 and
/// 60 s. One line, for the memory work.
pub(crate) fn card_census() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_CENSUS").is_some_and(|v| v == "1")) {
        return;
    }
    let Ok(carded) = CARDED.try_lock() else {
        return;
    };
    let live: Vec<Arc<Shadow>> = carded.iter().filter_map(std::sync::Weak::upgrade).collect();
    drop(carded);
    let mut out = String::new();
    for window in [false, true] {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let (mut n, mut bytes, mut idle10, mut idle60) = (0u64, 0u64, 0u64, 0u64);
        for s in live.iter().filter(|s| s.window == window) {
            n += 1;
            bytes += s.len;
            ranges.push((s.start, s.start + s.len));
            let used = s.used.load(Ordering::Relaxed);
            if crate::host::long_ago(used, 10_000, 300) {
                idle10 += s.len;
            }
            if crate::host::long_ago(used, 60_000, 1800) {
                idle60 += s.len;
            }
        }
        ranges.sort_unstable();
        let (mut union, mut reach) = (0u64, 0u64);
        for (a, b) in ranges {
            let a = a.max(reach);
            if b > a {
                union += b - a;
                reach = b;
            }
        }
        out += &format!(
            "{}: {n} copies {} MB covering {} MB of title memory, {} MB not asked for in 10 s, {} MB in 60 s; ",
            if window { "windows" } else { "buffers" },
            bytes >> 20,
            union >> 20,
            idle10 >> 20,
            idle60 >> 20
        );
    }
    let stale = [0, 1].map(|i| crate::resource::STALE_GONE[i].load(Ordering::Relaxed));
    let tex = crate::resource::idle_census();
    tracing::info!("card copies census: {out}placed textures let go since the start because their memory went: {} ({} MB); texture blocks {} MB holding {} MB; filled textures {} MB, {} MB not used in 10 s, {} MB in 60 s", stale[0], stale[1] >> 20, crate::pool::texture_fill()[0] >> 20, crate::pool::texture_fill()[1] >> 20, tex[0] >> 20, tex[1] >> 20, tex[2] >> 20);
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// 卡侧缓冲分配结果：携带可选的 `SPARE_UAV` 或 `shared_pool` 归还元信息与精确物理记账字节数。
struct CardBacking {
    buffer: ID3D12Resource,
    uav_alloc: u64,
    card_shared_alloc: (usize, u64),
    counted_bytes: u64,
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<CardBacking> {
    if let Some((buffer, uav_alloc, counted_bytes)) = card_room_for(size) {
        return Some(CardBacking {
            buffer,
            uav_alloc,
            card_shared_alloc: (0, 0),
            counted_bytes,
        });
    }
    if !card_all() || size >= 1 << 30 {
        return None;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, data, shared_alloc) = host.take_shared_buffer(size)?;
    let counted_bytes = card_shared_physical_bytes(size, shared_alloc);
    CARD_BYTES[0].fetch_add(counted_bytes, Ordering::Relaxed);
    Some(CardBacking {
        buffer,
        uav_alloc: 0,
        card_shared_alloc: (data as usize, shared_alloc),
        counted_bytes,
    })
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory (`<= 256 KiB` 经 `SPARE_UAV` 复用池分配，`> 256 KiB` 直通 64 KiB 对齐 `uav_buffer`).
fn card_room_for(size: u64) -> Option<(ID3D12Resource, u64, u64)> {
    if !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let memory = host.video_memory();
    let (least, most) = card_limits_for(memory.map(|[budget, ..]| budget));
    if size < least || size >= 1 << 30 {
        return None;
    }
    // 准入上限与显存档位动态红线（16 GB RAM / 8–12 GB 档维持 88%，16/24 GB + 充裕内存放宽至 93%）对齐。
    let hundredths = if card_room_kept_on() {
        crate::residency::active_raw_vram_buffer_redline_pct()
    } else {
        80
    };
    let reserved = card_uav_expected_bytes(size);
    if let Some([budget, used, ..]) = memory
        && used + reserved > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(reserved, Ordering::Relaxed) + reserved > most {
        CARD_BYTES[0].fetch_sub(reserved, Ordering::Relaxed);
        return None;
    }
    let Some((buffer, uav_alloc)) = host.take_card_uav_buffer(size) else {
        CARD_BYTES[0].fetch_sub(reserved, Ordering::Relaxed);
        return None;
    };
    let actual = card_uav_physical_bytes(size, uav_alloc);
    adjust_counter(&CARD_BYTES[0], reserved, actual);
    Some((buffer, uav_alloc, actual))
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_WINDOWS_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().card_windows_mb)
            << 20
    })
}

fn window_card_percent() -> u64 {
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_WINDOWS_PERCENT")
            .map_or_else(|| crate::residency::vram_policy().card_windows_percent, |p| p.clamp(50, 97))
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<CardBacking> {
    if let Some((buffer, uav_alloc, counted_bytes)) = window_room_for(size) {
        return Some(CardBacking {
            buffer,
            uav_alloc,
            card_shared_alloc: (0, 0),
            counted_bytes,
        });
    }
    if !windows_own() || !cards() {
        return None;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, data, shared_alloc) = host.take_shared_buffer(size)?;
    let counted_bytes = card_shared_physical_bytes(size, shared_alloc);
    WINDOW_CARD_BYTES.fetch_add(counted_bytes, Ordering::Relaxed);
    Some(CardBacking {
        buffer,
        uav_alloc: 0,
        card_shared_alloc: (data as usize, shared_alloc),
        counted_bytes,
    })
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_WINDOWS_BAR_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().windows_bar_mb)
            << 20
    })
}

/// How full the card may be (percent of its budget) for a window to go into
/// its CPU-mapped memory ([`window_mapped_for`]).
fn windows_bar_percent() -> u64 {
    static P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_WINDOWS_BAR_PERCENT")
            .map_or_else(|| crate::residency::vram_policy().windows_bar_percent, |p| p.clamp(50, 97))
    })
}

#[cfg(test)]
fn bar_line(setting: Option<&str>) -> u64 {
    setting.and_then(|v| v.trim().parse::<u64>().ok()).map_or(80, |p| p.clamp(50, 97))
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    // `VICTORY_WINDOWS_BAR_PERCENT` (50 to 97; unset: 80): how full the card
    // may be for a window to go there. Windows are read every frame; the
    // texture cache that keeps the card near its line is not.
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * window_card_line(windows_bar_percent())
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory (`<= 256 KiB` 经 `SPARE_UAV` 池分配，`> 256 KiB` 直通 64 KiB 对齐 `uav_buffer`).
fn window_room_for(size: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let reserved = card_uav_expected_bytes(size);
    if let Some([budget, used, ..]) = host.video_memory()
        && used + reserved > budget / 100 * window_card_line(window_card_percent())
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(reserved, Ordering::Relaxed) + reserved > most {
        WINDOW_CARD_BYTES.fetch_sub(reserved, Ordering::Relaxed);
        return None;
    }
    let Some((buffer, uav_alloc)) = host.take_card_uav_buffer(size) else {
        WINDOW_CARD_BYTES.fetch_sub(reserved, Ordering::Relaxed);
        return None;
    };
    let actual = card_uav_physical_bytes(size, uav_alloc);
    adjust_counter(&WINDOW_CARD_BYTES, reserved, actual);
    Some((buffer, uav_alloc, actual))
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let pending = {
        let mut q = DIRTY_CARDED.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *q)
    };
    let mut out = Vec::with_capacity(pending.len());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in pending {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                c.touched.store(false, Ordering::Release);
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() && !ranges.is_empty() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = Vec::new();
    for_each_buffer_map_read(|map| {
        all.extend(map.values().filter_map(|e| e.shadow.clone()));
    });
    for_each_loose_shard_read(|map| {
        all.extend(map.values().cloned());
    });
    all.retain(|s| s.place.is_none() && !s.data.is_null() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).pages.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check confirmed AVX2 support.
        return unsafe { merge_piece_avx2(now, held, title) };
    }
    merge_piece_scalar(now, held, title)
}

fn merge_piece_scalar(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_piece_avx2(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    use std::arch::x86_64::*;

    let n = now.len().min(held.len()).min(title.len());
    let mut i = 0usize;
    let mut any_diff = false;
    let np = now.as_ptr();
    let hp = held.as_mut_ptr();
    let tp = title.as_mut_ptr();

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps all unaligned 32-byte loads/stores in bounds.
        unsafe {
            let v_n = _mm256_loadu_si256(np.add(i).cast::<__m256i>());
            let v_h = _mm256_loadu_si256(hp.add(i).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi8(v_n, v_h);
            if _mm256_movemask_epi8(eq) == -1 {
                i += 32;
                continue;
            }
            let v_t = _mm256_loadu_si256(tp.add(i).cast::<__m256i>());
            let merged = _mm256_blendv_epi8(v_n, v_t, eq);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(merged, v_t)) != -1 {
                _mm256_storeu_si256(tp.add(i).cast::<__m256i>(), merged);
                any_diff = true;
            }
            _mm256_storeu_si256(hp.add(i).cast::<__m256i>(), v_n);
        }
        i += 32;
    }
    if i < n {
        any_diff |= merge_piece_scalar(&now[i..n], &mut held[i..n], &mut title[i..n]);
    }
    any_diff
}

#[cfg(test)]
mod merge_piece_tests {
    use super::{merge_piece, merge_piece_scalar};

    #[test]
    fn avx2_merge_piece_matches_scalar_across_lengths_and_patterns() {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 32) as u8
        };
        for len in [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 256, 4096] {
            for pattern in 0..6 {
                let held0: Vec<u8> = (0..len).map(|_| next_u8()).collect();
                let mut now = held0.clone();
                let mut title0 = held0.clone();
                for k in 0..len {
                    let r = next_u8();
                    if pattern == 1 || (pattern >= 3 && r < 24) {
                        now[k] = now[k].wrapping_add(3);
                    }
                    if pattern == 2 || (pattern >= 4 && (r & 0xF0) == 0x30) {
                        title0[k] = title0[k].wrapping_add(9);
                    }
                    if pattern == 5 && (r & 0x07) == 0 {
                        let v = held0[k].wrapping_add(5);
                        now[k] = v;
                        title0[k] = v;
                    }
                }
                let (mut h1, mut t1) = (held0.clone(), title0.clone());
                let (mut h2, mut t2) = (held0.clone(), title0.clone());
                assert_eq!(merge_piece_scalar(&now, &mut h1, &mut t1), merge_piece(&now, &mut h2, &mut t2));
                assert_eq!((&h1, &t1), (&h2, &t2));
            }
        }
    }
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Original subtraction, retained for small batches and degenerate spans.
fn snapshot_parts_pairwise(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let mut parts = vec![range];
    for &span in pending {
        let (a, e) = inside(span);
        let mut rest = Vec::with_capacity(parts.len() + 1);
        for (from, to) in parts {
            if e <= from || a >= to {
                rest.push((from, to));
                continue;
            }
            if from < a {
                rest.push((from, a));
            }
            if e < to {
                rest.push((e, to));
            }
        }
        parts = rest;
        if parts.is_empty() {
            break;
        }
    }
    parts
}

/// Compute the uncovered snapshot intervals without repeatedly rebuilding
/// the remaining ranges. Keep the exact old boundaries for empty spans,
/// which can split an interval despite containing no bytes.
fn snapshot_parts(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let (from, to) = range;
    if pending.len() < 32 || from >= to {
        return snapshot_parts_pairwise(range, pending, inside);
    }
    let mut skip = Vec::new();
    for &span in pending {
        let (a, b) = inside(span);
        if b <= from || a >= to {
            continue;
        }
        if a >= b {
            return snapshot_parts_pairwise(range, pending, inside);
        }
        if a <= from && b >= to {
            return Vec::new();
        }
        skip.push((a, b));
    }
    outside(from, to, skip)
}

#[cfg(test)]
mod snapshot_sweep_tests {
    use super::{snapshot_parts, snapshot_parts_pairwise};

    #[test]
    fn snapshot_sweep_matches_pairwise() {
        let mut seed = 123456789u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for count in [0, 1, 31, 32, 33, 128, 1024, 2800] {
            for _ in 0..32 {
                let pending: Vec<_> = (0..count).map(|_| {
                    let a = next() % 32768;
                    (a, a + 1 + next() % 256)
                }).collect();
                let inside = |(a, b): (usize, usize)| (a.clamp(32, 32700), b.clamp(32, 32700));
                let a = next() % 16000;
                let b = a + 1 + next() % 16000;
                let range = inside((a, b));
                assert_eq!(snapshot_parts(range, &pending, inside),
                    snapshot_parts_pairwise(range, &pending, inside));
            }
        }
        let identity = |r| r;
        let mut pending: Vec<_> = (0..2800).map(|i| (i * 8 + 2, i * 8 + 4)).collect();
        for range in [(0, 22400), (8, 16), (9, 9), (50000, 60000)] {
            assert_eq!(snapshot_parts(range, &pending, identity),
                snapshot_parts_pairwise(range, &pending, identity));
        }
        pending.push((5, 5));
        assert_eq!(snapshot_parts((0, 22400), &pending, identity),
            snapshot_parts_pairwise((0, 22400), &pending, identity));
        pending.push((0, 22400));
        assert!(snapshot_parts((0, 22400), &pending, identity).is_empty());
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
/// 快照复用池条目数与预留字节数原子镜像（在 `POOL` 锁内维护，供 `shadow::memory()` 零锁读取）。
static POOL_LEN: AtomicU64 = AtomicU64::new(0);
static POOL_BYTES: AtomicU64 = AtomicU64::new(0);

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = crate::phase2_prof::lock_mutex(crate::phase2_prof::lock::L_SHADOW_POOL, &POOL);
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => {
            let taken = pool.swap_remove(i);
            POOL_LEN.store(pool.len() as u64, Ordering::Relaxed);
            let _ = POOL_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(taken.capacity() as u64))
            });
            taken
        }
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    let kept = if crate::residency::limited_host_ram() { 128 << 20 } else { 512 << 20 };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept_count, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept_count > 0 && total > kept {
            break;
        }
        kept_count += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept_count);
    let kept_bytes: u64 = pool.iter().map(|buf| buf.capacity() as u64).sum();
    POOL_LEN.store(pool.len() as u64, Ordering::Relaxed);
    POOL_BYTES.store(kept_bytes, Ordering::Relaxed);
    drop(pool);
    drop(gone);
}

pub(crate) fn trim_snapshots() {
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        POOL_LEN.store(0, Ordering::Relaxed);
        POOL_BYTES.store(0, Ordering::Relaxed);
        std::mem::take(&mut *pool)
    };
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`]: `VICTORY_WIDE_THREADS=<n>` (1-15)；
/// 8C/16T 及以下逻辑核默认收敛为 3（含调用线程共 4 并发），消除与主渲染/薄列表争核；更高核数沿用 3/4 上限 6。
fn wide_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_WIDE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (1..=15).contains(n))
            .unwrap_or_else(|| {
                let cpus = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
                if cpus <= 16 { 3 } else { (cpus * 3 / 4).clamp(4, 6) }
            })
    })
}

#[derive(Clone, Copy)]
struct EachWork(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure is `Sync` and `EachPool::each` waits for every worker
// before returning.
unsafe impl Send for EachWork {}
unsafe impl Sync for EachWork {}

struct EachState {
    work: Option<EachWork>,
    running: usize,
    panicked: bool,
}

/// Zero-allocation work-stealing pool shared by [`wide_each`] and [`wide`].
struct EachPool {
    state: Mutex<EachState>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    turn: Mutex<()>,
    next: std::sync::atomic::AtomicUsize,
    count: std::sync::atomic::AtomicUsize,
    /// Nonzero while a batch may still have work, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    threads: usize,
}

thread_local! {
    /// Whether this thread is already executing a `wide` job. Nested `wide` /
    /// `wide_each` calls (such as `Shadow::copy_stale -> take_all` while holding
    /// `Shadow::copied`) run inline instead of re-entering `EachPool` and
    /// deadlocking on `turn` or outer locks.
    static IN_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct WideDepthGuard(bool);

impl WideDepthGuard {
    #[inline]
    fn enter() -> Self {
        Self(IN_WIDE.with(|flag| flag.replace(true)))
    }
}

impl Drop for WideDepthGuard {
    #[inline]
    fn drop(&mut self) {
        IN_WIDE.with(|flag| flag.set(self.0));
    }
}

#[inline]
fn in_wide() -> bool {
    IN_WIDE.with(std::cell::Cell::get)
}

fn each_pool() -> &'static EachPool {
    static POOL: std::sync::OnceLock<EachPool> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let threads = wide_threads();
    let pool = POOL.get_or_init(|| EachPool {
        state: Mutex::new(EachState {
            work: None,
            running: 0,
            panicked: false,
        }),
        more: std::sync::Condvar::new(),
        idle: std::sync::Condvar::new(),
        turn: Mutex::new(()),
        next: std::sync::atomic::AtomicUsize::new(0),
        count: std::sync::atomic::AtomicUsize::new(0),
        there: std::sync::atomic::AtomicUsize::new(0),
        threads,
    });
    STARTED.call_once(|| {
        for i in 0..threads {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                IN_WIDE.set(true);
                let pool = POOL.get().expect("made above");
                let mut priority = crate::cores::Priority::new();
                loop {
                    priority.keep();
                    spin(|| pool.there.load(Ordering::Acquire) > 0);
                    let (work, first, batch_count) = {
                        let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(work) = state.work {
                                let batch_count = pool.count.load(Ordering::Acquire);
                                let i = pool.next.fetch_add(1, Ordering::AcqRel);
                                if i < batch_count {
                                    state.running += 1;
                                    break (work, i, batch_count);
                                }
                            }
                            state = pool.more.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    let _depth = WideDepthGuard::enter();
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        // SAFETY: `state.work` stays valid until `state.running == 0` after `each` waits.
                        unsafe {
                            (*work.0)(first);
                            loop {
                                let i = pool.next.fetch_add(1, Ordering::AcqRel);
                                if i >= batch_count {
                                    break;
                                }
                                (*work.0)(i);
                            }
                        }
                    }));
                    let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.running -= 1;
                    state.panicked |= ran.is_err();
                    if state.running == 0 {
                        pool.idle.notify_all();
                    }
                }
            });
        }
    });
    pool
}

impl EachPool {
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads == 0 || in_wide() {
            (0..count).for_each(f);
            return;
        }
        let _depth = WideDepthGuard::enter();
        let _wide = crate::timeline::span("work spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `f` outlives all workers because `each` waits for `state.running == 0` before returning.
        let work = EachWork(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.next.store(0, Ordering::Release);
            self.count.store(count, Ordering::Release);
            state.work = Some(work);
            state.panicked = false;
            self.there.store(count, Ordering::Release);
        }
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::AcqRel);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        self.next.store(count, Ordering::Release);
        self.there.store(0, Ordering::Release);
        spin(|| self.state.try_lock().is_ok_and(|s| s.running == 0));
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.work = None;
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of shadow::wide_each panicked");
    }
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 || in_wide() {
        for job in jobs {
            job();
        }
        return;
    }
    let slots: Vec<Mutex<Option<Job>>> = jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
    each_pool().each(slots.len(), &|i| {
        if let Some(job) = slots[i].lock().unwrap_or_else(|e| e.into_inner()).take() {
            job();
        }
    });
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync) {
    each_pool().each(n, &work);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(64);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let ones = _mm256_set1_epi32(-1);
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: inside both slices (`i + 128 <= n`).
        unsafe {
            let tp = title.as_ptr().add(i);
            let hp = held.as_ptr().add(i);
            let eq0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.cast()), _mm256_loadu_si256(hp.cast()));
            let eq1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(32).cast()), _mm256_loadu_si256(hp.add(32).cast()));
            let eq2 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(64).cast()), _mm256_loadu_si256(hp.add(64).cast()));
            let eq3 = _mm256_cmpeq_epi32(_mm256_loadu_si256(tp.add(96).cast()), _mm256_loadu_si256(hp.add(96).cast()));
            let all_eq = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
            if _mm256_testc_si256(all_eq, ones) == 0 {
                let m0 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u8;
                let m1 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u8;
                let m2 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq2)) as u8;
                let m3 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq3)) as u8;
                let mut differ = u32::from(m0)
                    | (u32::from(m1) << 8)
                    | (u32::from(m2) << 16)
                    | (u32::from(m3) << 24);
                while differ != 0 {
                    let first = differ.trailing_zeros();
                    let count = (differ >> first).trailing_ones();
                    push(i + 4 * first as usize, 4 * count as usize);
                    if first + count >= 32 {
                        break;
                    }
                    differ &= u32::MAX << (first + count);
                }
            }
        }
        i += 128;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(64);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let ones = _mm256_set1_epi32(-1);
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: inside both slices (`i + 128 <= n`).
        unsafe {
            let tp = title.as_ptr().add(i);
            let hp = held.as_mut_ptr().add(i);
            let now0 = _mm256_loadu_si256(tp.cast());
            let now1 = _mm256_loadu_si256(tp.add(32).cast());
            let now2 = _mm256_loadu_si256(tp.add(64).cast());
            let now3 = _mm256_loadu_si256(tp.add(96).cast());

            let eq0 = _mm256_cmpeq_epi32(now0, _mm256_loadu_si256(hp.cast()));
            let eq1 = _mm256_cmpeq_epi32(now1, _mm256_loadu_si256(hp.add(32).cast()));
            let eq2 = _mm256_cmpeq_epi32(now2, _mm256_loadu_si256(hp.add(64).cast()));
            let eq3 = _mm256_cmpeq_epi32(now3, _mm256_loadu_si256(hp.add(96).cast()));

            let all_eq = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
            if _mm256_testc_si256(all_eq, ones) == 0 {
                let m0 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u8;
                let m1 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u8;
                let m2 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq2)) as u8;
                let m3 = !_mm256_movemask_ps(_mm256_castsi256_ps(eq3)) as u8;
                if m0 != 0 { _mm256_storeu_si256(hp.cast(), now0); }
                if m1 != 0 { _mm256_storeu_si256(hp.add(32).cast(), now1); }
                if m2 != 0 { _mm256_storeu_si256(hp.add(64).cast(), now2); }
                if m3 != 0 { _mm256_storeu_si256(hp.add(96).cast(), now3); }

                let mut differ = u32::from(m0)
                    | (u32::from(m1) << 8)
                    | (u32::from(m2) << 16)
                    | (u32::from(m3) << 24);
                while differ != 0 {
                    let first = differ.trailing_zeros();
                    let count = (differ >> first).trailing_ones();
                    push(i + 4 * first as usize, 4 * count as usize);
                    if first + count >= 32 {
                        break;
                    }
                    differ &= u32::MAX << (first + count);
                }
            }
        }
        i += 128;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".globl victory_shadow_take_words",
    ".globl victory_shadow_take_words_pair_at",
    ".globl victory_shadow_take_words_pair_after",
    ".globl victory_shadow_take_words_one_at",
    ".globl victory_shadow_take_words_one_after",
    ".globl victory_shadow_take_words_failed",
    // Win64 ABI leaf (volatile registers only: rax, rcx, rdx, r8..r11, ymm0..ymm4; no stack writes):
    //   rcx = title (*const u8, may fault on read)
    //   rdx = held  (*mut u8, exclusively owned valid writable buffer, len >= blocks * 32)
    //   r8  = blocks (usize, count of 32-byte blocks; caller guarantees r8 <= (usize::MAX >> 1))
    //   r9  = masks (*mut u8, caller-zeroed buffer, len >= blocks; receives 8-bit dword diff mask per block)
    // Returns:
    //   rax = (done_blocks << 1) | any_changed
    // On read fault at block k: blocks 0..k are already updated in `held` and `masks[0..k]`;
    // blocks k..blocks have not touched `held` or `masks`.
    "victory_shadow_take_words:",
    "xor r10d, r10d",
    "xor r11d, r11d",
    "2:",
    "mov rax, r8",
    "sub rax, r10",
    "cmp rax, 2",
    "jb 4f",
    "victory_shadow_take_words_pair_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "vmovdqu ymm1, ymmword ptr [rcx + 32]",
    "victory_shadow_take_words_pair_after:",
    "vpcmpeqd ymm2, ymm0, ymmword ptr [rdx]",
    "vpcmpeqd ymm3, ymm1, ymmword ptr [rdx + 32]",
    "vpand ymm4, ymm2, ymm3",
    "vmovmskps eax, ymm4",
    "cmp eax, 255",
    "je 3f",
    "vmovmskps eax, ymm2",
    "xor eax, 255",
    "jz 5f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "mov byte ptr [r9 + r10], al",
    "mov r11d, 1",
    "5:",
    "vmovmskps eax, ymm3",
    "xor eax, 255",
    "jz 3f",
    "vmovdqu ymmword ptr [rdx + 32], ymm1",
    "mov byte ptr [r9 + r10 + 1], al",
    "mov r11d, 1",
    "3:",
    "add rcx, 64",
    "add rdx, 64",
    "add r10, 2",
    "jmp 2b",
    "4:",
    "cmp r10, r8",
    "jae 6f",
    "victory_shadow_take_words_one_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_shadow_take_words_one_after:",
    "vpcmpeqd ymm2, ymm0, ymmword ptr [rdx]",
    "vmovmskps eax, ymm2",
    "xor eax, 255",
    "jz 7f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "mov byte ptr [r9 + r10], al",
    "mov r11d, 1",
    "7:",
    "inc r10",
    "6:",
    "victory_shadow_take_words_failed:",
    "vzeroupper",
    "lea rax, [r10 + r10]",
    "or rax, r11",
    "ret",
);

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".globl victory_shadow_copy_avx2",
    ".globl victory_shadow_copy_avx2_quad_at",
    ".globl victory_shadow_copy_avx2_quad_after",
    ".globl victory_shadow_copy_avx2_one_at",
    ".globl victory_shadow_copy_avx2_one_after",
    ".globl victory_shadow_copy_avx2_failed",
    // Win64 ABI leaf (volatile registers only: rax, rcx, rdx, r8..r10, ymm0..ymm3; no stack writes):
    //   rcx = title  (*const u8, may fault on read)
    //   rdx = dst    (*mut u8, exclusively owned valid writable buffer, len >= blocks * 32)
    //   r8  = blocks (usize, count of 32-byte blocks)
    // Returns:
    //   rax = done_blocks (blocks 0..rax are completely copied into `dst`;
    //                      on source read fault at block k, blocks k..blocks have not touched `dst`)
    "victory_shadow_copy_avx2:",
    "xor r10d, r10d",
    "mov r9, r8",
    "and r9, -4",
    "cmp r10, r9",
    "jae 4f",
    "2:",
    "victory_shadow_copy_avx2_quad_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "vmovdqu ymm1, ymmword ptr [rcx + 32]",
    "vmovdqu ymm2, ymmword ptr [rcx + 64]",
    "vmovdqu ymm3, ymmword ptr [rcx + 96]",
    "victory_shadow_copy_avx2_quad_after:",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "vmovdqu ymmword ptr [rdx + 32], ymm1",
    "vmovdqu ymmword ptr [rdx + 64], ymm2",
    "vmovdqu ymmword ptr [rdx + 96], ymm3",
    "add rcx, 128",
    "add rdx, 128",
    "add r10, 4",
    "cmp r10, r9",
    "jb 2b",
    "4:",
    "cmp r10, r8",
    "jae 6f",
    "victory_shadow_copy_avx2_one_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_shadow_copy_avx2_one_after:",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "jmp 4b",
    "6:",
    "victory_shadow_copy_avx2_failed:",
    "vzeroupper",
    "mov rax, r10",
    "ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "system" {
    fn victory_shadow_take_words(title: *const u8, held: *mut u8, blocks: usize, masks: *mut u8) -> usize;
    fn victory_shadow_take_words_pair_at();
    fn victory_shadow_take_words_pair_after();
    fn victory_shadow_take_words_one_at();
    fn victory_shadow_take_words_one_after();
    fn victory_shadow_take_words_failed();
    fn victory_shadow_copy_avx2(title: *const u8, dst: *mut u8, blocks: usize) -> usize;
    fn victory_shadow_copy_avx2_quad_at();
    fn victory_shadow_copy_avx2_quad_after();
    fn victory_shadow_copy_avx2_one_at();
    fn victory_shadow_copy_avx2_one_after();
    fn victory_shadow_copy_avx2_failed();
}

/// 供 `crate::watch` 向量化异常处理器判定故障指令是否来自本模块直读融合比对核或直拷 AVX2 核。
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        let in_take = (victory_shadow_take_words_pair_at as *const () as usize
            ..victory_shadow_take_words_pair_after as *const () as usize)
            .contains(&at)
            || (victory_shadow_take_words_one_at as *const () as usize
                ..victory_shadow_take_words_one_after as *const () as usize)
                .contains(&at);
        if in_take {
            return Some(victory_shadow_take_words_failed as *const () as usize);
        }
        let in_copy = (victory_shadow_copy_avx2_quad_at as *const () as usize
            ..victory_shadow_copy_avx2_quad_after as *const () as usize)
            .contains(&at)
            || (victory_shadow_copy_avx2_one_at as *const () as usize
                ..victory_shadow_copy_avx2_one_after as *const () as usize)
                .contains(&at);
        if in_copy {
            return Some(victory_shadow_copy_avx2_failed as *const () as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn push_dirty_run(runs: &mut Vec<(usize, usize)>, from: usize, len: usize) {
    match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(64);
            }
            runs.push((from, len));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn decode_word_mask(runs: &mut Vec<(usize, usize)>, base: usize, mut differ: u32) {
    while differ != 0 {
        let first = differ.trailing_zeros();
        let count = (differ >> first).trailing_ones();
        push_dirty_run(runs, base + 4 * first as usize, 4 * count as usize);
        if first + count >= 32 {
            break;
        }
        differ &= u32::MAX << (first + count);
    }
}

#[cfg(target_arch = "x86_64")]
fn copy_mapped_word_runs_put_into(
    src_addr: usize,
    held: &mut [u8],
    base_off: usize,
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
) {
    let n = held.len();
    if title.len() < n {
        title.resize(n, 0);
    }
    let buf = &mut title[..n];
    // (Pages that are not there read as zeros.)
    crate::host::copy_mapped(buf.as_mut_ptr(), src_addr as *const u8, n, false);
    for (a, len) in word_runs_put(src_addr, buf, held) {
        push_dirty_run(runs, base_off + a, len);
    }
}

/// 在常驻可读客体页上直接融合读取、AVX2 dword 比对并按需回填 `held`（免 64 KiB `TITLE` 中转拷贝）；
/// 按 4 KiB 内核页边界切分，任意缺页/不可读/保护页通过 VEH 零开销截获并无缝回退至 `copy_mapped` + `word_runs_put`。
///
/// # Safety
/// 调用方须保证已检测 AVX2 且已调用 `crate::safecopy::on()`（确保 VEH 已安装），且 `at` 与 `held.len()` 均为 4 字节对齐。
#[cfg(target_arch = "x86_64")]
unsafe fn direct_word_runs_put(at: usize, held: &mut [u8], title: &mut Vec<u8>) -> Vec<(usize, usize)> {
    debug_assert!(at.is_multiple_of(4) && held.len().is_multiple_of(4));
    let n = held.len();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut off = 0usize;
    while off < n {
        let sub_at = at + off;
        let sub_len = (KERNEL_PAGE - sub_at % KERNEL_PAGE).min(n - off);
        let blocks = sub_len / 32;
        let mut done = 0usize;
        if blocks > 0 {
            let mut masks = [0u8; KERNEL_PAGE / 32];
            // SAFETY: `held[off..]` 至少有 `blocks * 32` 字节且独占可写，`masks` 容量为 `KERNEL_PAGE / 32 >= blocks`；
            // 客体源页读故障由 `watch::on_write` 通过 `failing_exit` 跳转至 `victory_shadow_take_words_failed`。
            let res = unsafe {
                victory_shadow_take_words(
                    sub_at as *const u8,
                    held[off..].as_mut_ptr(),
                    blocks,
                    masks.as_mut_ptr(),
                )
            };
            done = res >> 1;
            let any_changed = (res & 1) != 0;
            if any_changed {
                let mut b = 0usize;
                while b + 4 <= done {
                    let differ = u32::from_le_bytes([masks[b], masks[b + 1], masks[b + 2], masks[b + 3]]);
                    if differ != 0 {
                        decode_word_mask(&mut runs, off + b * 32, differ);
                    }
                    b += 4;
                }
                while b < done {
                    let differ = u32::from(masks[b]);
                    if differ != 0 {
                        decode_word_mask(&mut runs, off + b * 32, differ);
                    }
                    b += 1;
                }
            }
        }
        let covered = done * 32;
        if covered < sub_len {
            if done == blocks {
                let rem = sub_len - covered;
                let mut tail_buf = [0u8; 32];
                // SAFETY: `tail_buf` 容纳 `rem < 32` 字节，读故障由 `safecopy` VEH 兜底。
                if unsafe { crate::safecopy::copy(tail_buf.as_mut_ptr(), (sub_at + covered) as *const u8, rem) } {
                    let mut k = 0usize;
                    while k + 4 <= rem {
                        let dst_off = off + covered + k;
                        if tail_buf[k..k + 4] != held[dst_off..dst_off + 4] {
                            held[dst_off..dst_off + 4].copy_from_slice(&tail_buf[k..k + 4]);
                            push_dirty_run(&mut runs, dst_off, 4);
                        }
                        k += 4;
                    }
                } else {
                    copy_mapped_word_runs_put_into(
                        sub_at + covered,
                        &mut held[off + covered..off + sub_len],
                        off + covered,
                        title,
                        &mut runs,
                    );
                }
            } else {
                copy_mapped_word_runs_put_into(
                    sub_at + covered,
                    &mut held[off + covered..off + sub_len],
                    off + covered,
                    title,
                    &mut runs,
                );
            }
        }
        off += sub_len;
    }
    runs
}

/// 是否允许启用本模块 VEH 保护的 AVX2 直读/直拷快径（依赖 `safecopy::on()` 安装 VEH、默认拷贝模式与 AVX2）。
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn can_direct_avx2() -> bool {
    if !crate::safecopy::on() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() != 0 {
        return false;
    }
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(all(target_arch = "x86_64", test))]
thread_local! {
    /// 供单测统计本线程 `handle_direct_copy_read_fault` 经 `VirtualQuery` 整洞直跳的区域数与字节数。
    static TEST_DIRECT_HOLE_SKIPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_DIRECT_HOLE_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 供单测统计本线程 `handle_direct_copy_read_fault` 回退至 `copy_mapped` 的次数（纯空洞场景应为 0）。
    static TEST_DIRECT_CMAP_FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(target_arch = "x86_64", test))]
pub(crate) fn reset_test_direct_counters() {
    TEST_DIRECT_HOLE_SKIPS.with(|c| c.set(0));
    TEST_DIRECT_HOLE_BYTES.with(|c| c.set(0));
    TEST_DIRECT_CMAP_FALLBACKS.with(|c| c.set(0));
}

#[cfg(all(target_arch = "x86_64", test))]
pub(crate) fn test_direct_counters() -> (u64, u64, u64) {
    (
        TEST_DIRECT_HOLE_SKIPS.with(std::cell::Cell::get),
        TEST_DIRECT_HOLE_BYTES.with(std::cell::Cell::get),
        TEST_DIRECT_CMAP_FALLBACKS.with(std::cell::Cell::get),
    )
}

/// 在 `direct_copy_into_slice` 触发源读故障时，通过单次 `VirtualQuery` 跳过整段连续未提交/无读权限空洞：
/// - 若 `fault_addr` 处于未提交区（`State != MEM_COMMIT`）或无读权限页（`Protect & PAGE_NOACCESS != 0`）且非 `PAGE_GUARD`，
///   直接整段 `write_bytes(0, hole_len)` 填零并向后吞并相邻连续空洞（0 次 `copy_mapped`、0 次额外 VEH 异常）；
/// - 若 128 B 展开加载或 32 B 对齐前缀从已提交页尾跨入相邻空洞（`tail < max_probe_len`），
///   先拷贝该可读尾字节再立即跳过紧随空洞，杜绝二次 VEH 异常；
/// - 若命中 `PAGE_GUARD`、并发重映射竞态或查询失败，安全回退 1 个 4 KiB 页交由 `copy_mapped` 兜底，
///   完整保留 `PAGE_GUARD` 重武装语义并保证严格正向推进（返回字节数必满足 `1 <= n <= rem`）。
///
/// # Safety
/// 调用方须保证已检测 `can_direct_avx2()`（VEH 已安装），`dst_at` 指向至少 `rem` 字节独占可写宿主内存且 `rem > 0`、`max_probe_len >= 1`。
#[cfg(target_arch = "x86_64")]
unsafe fn handle_direct_copy_read_fault(
    dst_at: *mut u8,
    fault_addr: usize,
    rem: usize,
    max_probe_len: usize,
) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };

    let skip_contiguous_holes = |base_dst: *mut u8, base_addr: usize, limit: usize| -> usize {
        let mut skipped = 0usize;
        while skipped < limit {
            let addr = base_addr.saturating_add(skipped);
            // SAFETY: `VirtualQuery` 仅写入栈上结构体。
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let queried = unsafe { VirtualQuery(addr as *const _, &mut mbi, size_of_val(&mbi)) };
            if queried != size_of_val(&mbi) {
                break;
            }
            let is_guard = (mbi.Protect & PAGE_GUARD) != 0;
            let is_unreadable_hole =
                !is_guard && (mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_NOACCESS) != 0);
            if !is_unreadable_hole {
                break;
            }
            let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            let hole_len = region_end.saturating_sub(addr).min(limit - skipped);
            if hole_len == 0 {
                break;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, hole_len as u64);
            #[cfg(test)]
            {
                TEST_DIRECT_HOLE_SKIPS.with(|c| c.set(c.get() + 1));
                TEST_DIRECT_HOLE_BYTES.with(|c| c.set(c.get() + hole_len as u64));
            }
            // SAFETY: `skipped + hole_len <= limit`，`base_dst` 在 `[0, limit)` 内独占可写。
            unsafe { base_dst.add(skipped).write_bytes(0, hole_len) };
            skipped += hole_len;
        }
        skipped
    };

    // 1. 直接落入未提交空洞或 `PAGE_NOACCESS`（非 `PAGE_GUARD`）：整洞填零并吞并相邻空洞。
    let skipped = skip_contiguous_holes(dst_at, fault_addr, rem);
    if skipped > 0 {
        return skipped;
    }

    // 2. 跨页探读越界（`fault_addr` 仍在可读已提交尾端，剩余 `< max_probe_len`）：先拷尾字节再直接跳过紧随空洞。
    // SAFETY: `VirtualQuery` 仅写入栈上结构体。
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let queried = unsafe { VirtualQuery(fault_addr as *const _, &mut mbi, size_of_val(&mbi)) };
    if queried == size_of_val(&mbi)
        && mbi.State == MEM_COMMIT
        && (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
    {
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        let tail = region_end.saturating_sub(fault_addr);
        if tail > 0
            && tail < max_probe_len
            && tail < rem
            // SAFETY: `tail < rem`，`dst_at` 独占可写，读故障由 `safecopy` VEH 兜底。
            && unsafe { crate::safecopy::copy(dst_at, fault_addr as *const u8, tail) }
        {
            // SAFETY: `tail < rem`。
            let hole = skip_contiguous_holes(unsafe { dst_at.add(tail) }, fault_addr + tail, rem - tail);
            return tail + hole;
        }
    }

    // 3. `PAGE_GUARD`、竞态重映射或异常查询：安全回退 1 个 4 KiB 页交由 `copy_mapped` 处理。
    let max_probe_end = fault_addr.saturating_add(max_probe_len.saturating_sub(1));
    let fallback_end = ((max_probe_end / KERNEL_PAGE).saturating_add(1)).saturating_mul(KERNEL_PAGE);
    let fallback_len = fallback_end.saturating_sub(fault_addr).min(rem).max(1);
    #[cfg(test)]
    TEST_DIRECT_CMAP_FALLBACKS.with(|c| c.set(c.get() + 1));
    crate::host::copy_mapped(dst_at, fault_addr as *const u8, fallback_len, false);
    fallback_len
}

/// 在常驻可读客体页上以 VEH 保护的 128 B 展开 AVX2 核直接拷贝至 `dst`（替代 `copy_mapped` / `rep movsb`）；
/// `dst` 可为 WB `shared_buffer` / `CardCpu::Cpu` 或 WC `window_mapped`（`rem >= 128` 时对齐目标地址至 32 B 以满行合并写入）；
/// 源页发生未提交空洞或 `PAGE_NOACCESS` 读故障时经 `VirtualQuery` 一次性整洞填零跳过（避免 4 KiB 逐页异常放大），
/// 仅 `PAGE_GUARD` 或竞态重映射回退至 `copy_mapped`。
///
/// # Safety
/// 调用方须保证已检测 `can_direct_avx2()`（确保 VEH 已安装且 AVX2 可用），
/// 且 `dst` 指向至少 `len` 字节、与客体区间 `[src, src + len)` 互不重叠的独占可写宿主内存。
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn direct_copy_into_slice(dst: *mut u8, src: usize, len: usize) {
    let mut off = 0usize;
    while off < len {
        let rem = len - off;
        if rem < 32 {
            // SAFETY: `dst.add(off)` 拥有 `rem` 字节独占可写区间；源读故障由 `safecopy` VEH 截获。
            if unsafe { crate::safecopy::copy(dst.add(off), (src + off) as *const u8, rem) } {
                break;
            }
            // SAFETY: `off + rem == len`，`dst.add(off)` 拥有 `rem > 0` 字节独占可写区间。
            off += unsafe { handle_direct_copy_read_fault(dst.add(off), src + off, rem, rem) };
            continue;
        }
        if rem >= 128 {
            let dst_misalign = (dst as usize).wrapping_add(off) & 31;
            if dst_misalign != 0 {
                let head = 32 - dst_misalign;
                // SAFETY: `head < 32 < rem`，`dst.add(off)` 独占可写；源读故障由 `safecopy` VEH 截获。
                if unsafe { crate::safecopy::copy(dst.add(off), (src + off) as *const u8, head) } {
                    off += head;
                } else {
                    // SAFETY: `dst.add(off)` 拥有 `rem > 0` 字节独占可写区间，`head >= 1`。
                    off += unsafe { handle_direct_copy_read_fault(dst.add(off), src + off, rem, head) };
                    continue;
                }
            }
        }
        let rem = len - off;
        let blocks = rem / 32;
        // SAFETY: `dst.add(off)` 至少有 `blocks * 32` 字节独占可写；源读故障由 `watch::on_write`
        // 通过 `failing_exit` 跳转至 `victory_shadow_copy_avx2_failed` 并返回精确已完成块数。
        let done_blocks = unsafe {
            victory_shadow_copy_avx2((src + off) as *const u8, dst.add(off), blocks)
        };
        off += done_blocks * 32;
        if done_blocks < blocks {
            // SAFETY: `done_blocks < blocks` 保证 `len - off >= 32 > 0`。
            off += unsafe { handle_direct_copy_read_fault(dst.add(off), src + off, len - off, 128) };
        }
    }
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs, word_runs_put};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_stats() -> (u64, u64, u64) {
    (
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        KEPT_BYTES.load(Ordering::Relaxed),
    )
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.self_weak.get().is_some() {
            let _ = CARDED_LIVE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(1))
            });
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if crate::census::on() {
            let owned = self.card_owned.get_mut().unwrap_or_else(|e| e.into_inner());
            for (from, to) in owned.iter() {
                crate::census::forget(from, to);
            }
        }
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        // 若该 `Shadow` 已随 `let_go_idle -> host::retire` 完成 `bury_lag`，独占时直接走 `return_*_ready`。
        let gpu_retired = self.retired_for_gpu.load(Ordering::Acquire);
        if let Some(mut card) = self.card.take() {
            if card.counted_bytes > 0 {
                if window {
                    WINDOW_CARD_BYTES.fetch_sub(card.counted_bytes, Ordering::Relaxed);
                } else {
                    CARD_BYTES[0].fetch_sub(card.counted_bytes, Ordering::Relaxed);
                }
            }
            if card.by_address_bytes > 0 {
                BY_ADDRESS_CARD_BYTES.fetch_sub(card.by_address_bytes, Ordering::Relaxed);
                BY_ADDRESS_USED.fetch_sub(card.by_address_bytes, Ordering::Relaxed);
            }
            if let Some(before) = card.before.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
                let hash_bytes = card_hash_bytes(card.size);
                CARD_BYTES[1].fetch_sub(hash_bytes, Ordering::Relaxed);
                // 兼容 `card_before` 经 `shared_pool::take_uav`（含 256 B Placed 预算槽）分配的哈希缓冲：
                // 校验实际缓冲宽度等于池分桶大小后按所有权移交归还（零 `.clone()`，确保 `references == 1` 精准回收 Placed 槽）。
                // SAFETY: `before` 为有效的 `ID3D12Resource`。
                if let Some(alloc) = crate::host::Host::uav_pool_bucket_size(hash_bytes)
                    && unsafe { before.GetDesc().Width } == alloc
                {
                    if crate::host::references(&before) == 1 {
                        if gpu_retired {
                            crate::host::Host::return_uav_buffer_ready(before, alloc);
                        } else {
                            crate::host::Host::return_uav_buffer(before, alloc);
                        }
                    } else {
                        crate::host::Host::defer_return_uav_buffer(before, alloc);
                    }
                }
            }
            // 按所有权移出 `CardCpu::Gpu`（零 `.clone()`），确保 `references == 1` 严格准确。
            if card.cpu_shared_alloc > 0
                && !self.data.is_null()
                && let CardCpu::Gpu(cpu_buf) = card.cpu
            {
                if crate::host::references(&cpu_buf) == 1 {
                    if gpu_retired {
                        crate::host::return_shared_buffer_ready(cpu_buf, self.data, card.cpu_shared_alloc);
                    } else {
                        crate::host::return_shared_buffer(cpu_buf, self.data, card.cpu_shared_alloc);
                    }
                } else {
                    crate::host::defer_return_shared_buffer(cpu_buf, self.data, card.cpu_shared_alloc);
                }
            }
            // 卡侧设备 UAV 或回退共享缓冲通过 `return_on_drop` 延后至 `self.buffer` 释放后再判 `references == 1` 并归还，
            // 彻底消除 `.clone()` 导致临时 COM 引用计数=2 引发的回池失败/丢弃竞态。
            if card.uav_alloc > 0 {
                self.return_on_drop = Some(PendingBufferReturn::Uav {
                    buffer: Some(self.buffer.clone()),
                    alloc: card.uav_alloc,
                    gpu_retired,
                });
            } else if card.card_shared_alloc.1 > 0 && card.card_shared_alloc.0 != 0 {
                self.return_on_drop = Some(PendingBufferReturn::Shared {
                    buffer: Some(self.buffer.clone()),
                    data: card.card_shared_alloc.0,
                    alloc: card.card_shared_alloc.1,
                    gpu_retired,
                });
            }
        } else if self.shared_alloc_size > 0 && !self.mapped && !self.data.is_null() {
            // 非 card/非 BAR/非 in-place 池化共享缓冲同样经 `return_on_drop` 于 `self.buffer` 释放后再归还。
            self.return_on_drop = Some(PendingBufferReturn::Shared {
                buffer: Some(self.buffer.clone()),
                data: self.data as usize,
                alloc: self.shared_alloc_size,
                gpu_retired,
            });
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
#[cfg(test)]
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let mut asked: u64 = 0;
    for_each_loose_shard_read(|loose| {
        asked += loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum::<u64>();
    });
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    for_each_loose_shard_try_read(|loose| {
        for s in loose.values() {
            if let Ok(copied) = s.copied.try_lock() {
                let pages = copied.pages.iter().filter(|&&at| at != 0).count() as u64;
                out[0] += (pages * PAGE as u64).min(s.len);
            }
            if crate::host::references(&s.buffer) > 1 {
                out[1] += 1;
                out[2] += s.len;
            }
            if Arc::strong_count(s) > 1 {
                out[3] += 1;
                out[4] += s.len;
            }
            if s.unsized_asks.load(Ordering::Relaxed) > 0 {
                out[5] += 1;
                out[6] += s.len;
            }
        }
    });
    out[7] = window();
    out
}

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged.
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        let mb = crate::residency::env_override_u64("VICTORY_WINDOW_BUDGET_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().window_budget_mb);
        (mb > 0).then(|| mb.saturating_mul(1 << 20))
    })
}

/// Oldest eligible copies to remove until their unique bytes fit `keep`.
/// Entries are `(last-used moment, bytes, unique copy identity)`, already
/// sorted oldest first; one copy standing under several keys counts once.
fn window_victims(entries: &[(u64, u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = 0u64;
    let mut seen = std::collections::HashSet::new();
    for &(_, bytes, id) in entries {
        if seen.insert(id) {
            left = left.saturating_add(bytes);
        }
    }
    let mut out = Vec::new();
    for (i, &(_, bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.remove(&id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// The PC's memory was short at the last sweep ([`let_go_idle`]: RAM band
/// Watch or High, or the shared GPU memory 70 % used).
static RAM_TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether windows of title memory come before new textures in the card's
/// memory now: the PC's memory is short ([`RAM_TIGHT`]) and
/// `VICTORY_RAM_TIGHT_WINDOWS` is not `0`. Then a window may go to the card
/// up to one point under the textures' line (not 89-90 %), textures are
/// made up to three points under their line (`crate::resource::room`), and
/// windows on the card are not let go to come back in the PC's memory. In
/// the user's drive of 2026-11-29 the card stood at 95-97 % of its budget,
/// every new window went into the PC's memory (1.4 -> 6.4 GB) and the PC
/// paged: frames of 100-400 ms.
/// Only on PCs with 20 GiB of RAM or less (`VICTORY_RAM_TIGHT_WINDOWS=1`:
/// any PC, `0`: none): on bigger ones the working set alone counted as tight
/// for the whole run (issue #15) and windows crowded textures off the card.
pub(crate) fn ram_tight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_RAM_TIGHT_WINDOWS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => crate::residency::host_ram_bytes().is_some_and(|b| b <= 20 << 30),
    }) && RAM_TIGHT.load(Ordering::Relaxed)
}

/// The line (percent of the card's budget) under which a window may go into
/// the card's memory: `base`, or while [`ram_tight`] on a PC with 20 GiB of
/// RAM or less one point under the textures' line. On bigger PCs the working
/// set alone counts as "tight" for the whole run (issue #15), and the raised
/// line let windows crowd new textures off the card.
fn window_card_line(base: u64) -> u64 {
    if ram_tight() {
        base.max(crate::residency::vram_policy().texture_room_percent.saturating_sub(1).min(96))
    } else {
        base
    }
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

/// How long a window nothing asked for is kept, in milliseconds, in place
/// of what free memory decides (`VICTORY_WINDOW_IDLE_MS`; unset, that; no
/// less than 2 s, `crate::texture::idle_ms`). With 12 GiB or more free that
/// is five minutes.
fn window_idle_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// How long a window in the card's memory nothing asked for is kept while
/// the card has room, in milliseconds (`VICTORY_CARD_WINDOW_IDLE_MS`; ten
/// minutes before). Each such byte is video memory and as much of the PC's
/// commit (the driver charges both): the beach save held ~1 GB of windows
/// not asked for in a minute.
fn card_window_idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOW_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(600_000)
            .max(2_000)
    })
}

/// 外部钉住 `LOOSE` 窗口（`Arc::strong_count > 1 || com_refs > 1`）的短跳过冷却窗口（ms）。
const SHADOW_PIN_COOLDOWN_MS: u64 = 8_000;

/// 判断 `LOOSE` 窗口是否已过外部钉住跳过冷却期（返回 `true` 表示本拍允许参与巡检）。
/// 16 GB RAM 吃紧、显存高压或系统紧急压力（`urgent == true`）下始终绕过冷却，绝不延迟保命回收。
#[inline]
fn shadow_pin_cooled_down(now_ms: u64, skip_until_ms: u64, urgent: bool) -> bool {
    urgent || skip_until_ms == 0 || now_ms >= skip_until_ms
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let budget = window_budget();
    // `VICTORY_WINDOW_IDLE_MS` replaces what free memory decides; the RAM
    // bands below can still shorten it.
    let mut idle_ms =
        crate::texture::idle_ms(window_idle_ms(), crate::host::ram_idle_ms(crate::host::available_physical_ram()));
    let mut keep = u64::MAX;
    let mut tight = false;
    if let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample() {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        tight = *band != crate::host::RamBand::Calm;
        match (*band, budget) {
            (crate::host::RamBand::Watch, Some(bytes)) => {
                idle_ms = idle_ms.min(10_000);
                keep = bytes;
            }
            (crate::host::RamBand::High, Some(bytes)) => {
                idle_ms = idle_ms.min(2_000);
                keep = bytes / 2;
            }
            _ => {}
        }
    }
    let vmem = host().and_then(|h| h.video_memory());
    if let Some([_, _, shared_budget, shared_used]) = vmem
        && shared_budget > 0
        && u128::from(shared_used) * 100 >= u128::from(shared_budget) * 70
    {
        idle_ms = idle_ms.min(2_000);
        keep = keep.min(budget.unwrap_or(256 << 20) / 2);
        tight = true;
    }
    RAM_TIGHT.store(tight, Ordering::Relaxed);
    // While the PC's memory is short a window let go from the card comes
    // back in the PC's memory ([`ram_tight`]): only a card past its budget
    // lets them go then.
    let card_over = vmem.is_some_and(|[v_budget, v_used, ..]| v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * 99);
    let keep_card_windows = ram_tight() && !card_over;
    // Separate VRAM-resident windows (direct card windows / BAR windows) from
    // NON_LOCAL Shared-RAM windows: the RAM window budget only governs
    // Shared-RAM windows, while VRAM windows stay resident until local VRAM
    // crosses (keep_pct + 5)% and are then evicted incrementally (max 8 per
    // 1-second sweep) so there are zero burst-eviction frame spikes.
    let vram_critical = vmem.is_some_and(|[v_budget, v_used, ..]| {
        let line = crate::residency::vram_policy().texture_room_percent.min(96);
        v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * u128::from(line)
    });
    let vram_emergency = vram_critical
        || crate::resource::raw_vram_pressure(vmem).is_some_and(|(_, _, high)| high)
        || vmem.is_some_and(|[v_budget, v_used, ..]| {
            let line = (crate::residency::vram_policy().texture_keep_percent + 4).min(96);
            v_budget > 0 && u128::from(v_used) * 100 >= u128::from(v_budget) * u128::from(line)
        });
    let vram_idle_ms = if vram_critical {
        2_000
    } else if vram_emergency {
        5_000
    } else {
        card_window_idle_ms()
    };
    let max_vram_evict: usize = if vram_critical { 32 } else { 8 };
    let now_ms = crate::host::now_ms();
    // 16 GB RAM 吃紧（`tight` / `RamBand != Calm` / shared >= 70%）、显存高压或全局紧急压力下，
    // 彻底绕过外部钉住冷却，确保第一时间回收任何已解钉窗口并归还 `shared_pool`。
    let urgent = tight || vram_emergency || crate::host::emergency_pressure();
    let gone: Vec<Arc<Shadow>> = {
        // 两阶段逐片巡检：阶段一仅持分片读锁，先过外部钉住短冷却与 `long_ago(used)` 再查 COM 引用计数，
        // 彻底避免稳态无驱逐时持全局写锁阻塞录制线程或对外部钉住窗口反复调 `AddRef`/`Release`。
        let mut eligible_shared: Vec<(u64, usize, (u64, u64), usize, u64)> = Vec::new();
        let mut eligible_vram: Vec<(u64, usize, (u64, u64))> = Vec::new();
        for (shard_idx, shard) in LOOSE_SHARDS.iter().enumerate() {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            if map.is_empty() {
                continue;
            }
            for (&key, s) in map.iter() {
                if !shadow_pin_cooled_down(now_ms, s.pin_skip_until_ms.load(Ordering::Relaxed), urgent) {
                    continue;
                }
                let used = s.used.load(Ordering::Relaxed);
                let vram_only = s.card_direct() || s.mapped;
                let idle_ready = if vram_only {
                    !keep_card_windows && crate::host::long_ago(used, vram_idle_ms, IDLE_FRAMES)
                } else {
                    crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                };
                if !idle_ready {
                    continue;
                }
                if Arc::strong_count(s) != 1 || crate::host::references(&s.buffer) != 1 {
                    if !urgent {
                        s.pin_skip_until_ms
                            .store(now_ms.saturating_add(SHADOW_PIN_COOLDOWN_MS), Ordering::Relaxed);
                    }
                    continue;
                }
                if vram_only {
                    eligible_vram.push((used, shard_idx, key));
                } else {
                    eligible_shared.push((used, shard_idx, key, Arc::as_ptr(s) as usize, s.len));
                }
            }
        }
        if eligible_vram.is_empty() && eligible_shared.is_empty() {
            return;
        }
        // 在锁外挑选待淘汰项并按分片分组（稳态无淘汰时零写锁）。
        let mut by_shard: Vec<(usize, (u64, u64), bool)> = Vec::new();
        if !eligible_vram.is_empty() {
            eligible_vram.sort_unstable_by_key(|&(used, _, _)| used);
            for (_, shard_idx, key) in eligible_vram.into_iter().take(max_vram_evict) {
                by_shard.push((shard_idx, key, true));
            }
        }
        eligible_shared.sort_unstable_by_key(|&(used, _, _, _, _)| used);
        let victims = if keep == u64::MAX {
            (0..eligible_shared.len()).collect()
        } else {
            let entries: Vec<(u64, u64, usize)> = eligible_shared
                .iter()
                .map(|&(used, _, _, id, len)| (used, len, id))
                .collect();
            window_victims(&entries, keep)
        };
        for i in victims {
            by_shard.push((eligible_shared[i].1, eligible_shared[i].2, false));
        }
        if by_shard.is_empty() {
            return;
        }
        by_shard.sort_unstable_by_key(|&(shard_idx, _, _)| shard_idx);
        let mut removed: Vec<Arc<Shadow>> = Vec::with_capacity(by_shard.len());
        let mut i = 0;
        while i < by_shard.len() {
            let shard_idx = by_shard[i].0;
            let mut end_i = i + 1;
            while end_i < by_shard.len() && by_shard[end_i].0 == shard_idx {
                end_i += 1;
            }
            let mut map = crate::phase2_prof::write_rw(
                crate::phase2_prof::lock::L_LOOSE_W,
                &LOOSE_SHARDS[shard_idx],
            );
            removed.extend(evict_loose_shard_locked(
                shard_idx,
                &mut map,
                &by_shard[i..end_i],
                now_ms,
                urgent,
                |used, vram_only| {
                    let limit = if vram_only { vram_idle_ms } else { idle_ms };
                    crate::host::long_ago(used, limit, IDLE_FRAMES)
                },
                |s| Arc::strong_count(s) == 1 && crate::host::references(&s.buffer) == 1,
            ));
            i = end_i;
        }
        removed
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        // 标记已进入宿主 `RETIRED` 队列走完 `bury_lag`，待最终析构独占时直入 `shared_pool::ready` 免二次 fence 等待。
        shadow.retired_for_gpu.store(true, Ordering::Release);
        crate::host::retire(shadow);
    }
}

/// 在持有单个 `LOOSE_SHARDS[shard_idx]` 写锁时推进分片代数并驱逐空闲窗口：
/// 先以 `SeqCst` 递增 `LOOSE_EPOCH`，再二次核验无外部引用后移除并置位 `invalidate()`，
/// 与 `FOUND_SPANS` 宽松窗口命中的 Dekker `fence(SeqCst)` 协议严格配对。
fn evict_loose_shard_locked(
    shard_idx: usize,
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    victims: &[(usize, (u64, u64), bool)],
    now_ms: u64,
    urgent: bool,
    is_idle: impl Fn(u64, bool) -> bool,
    is_unpinned: impl Fn(&Arc<Shadow>) -> bool,
) -> Vec<Arc<Shadow>> {
    let mut removed = Vec::new();
    LOOSE_EPOCH[shard_idx].0.fetch_add(1, Ordering::SeqCst);
    for &(_, key, vram_only) in victims {
        let mut still_idle = false;
        if let Some(s) = map.get(&key) {
            let used = s.used.load(Ordering::Relaxed);
            if is_idle(used, vram_only) {
                if is_unpinned(s) {
                    still_idle = true;
                } else if !urgent {
                    s.pin_skip_until_ms
                        .store(now_ms.saturating_add(SHADOW_PIN_COOLDOWN_MS), Ordering::Relaxed);
                }
            }
        }
        if still_idle && let Some(s) = map.remove(&key) {
            s.pin_skip_until_ms.store(0, Ordering::Relaxed);
            s.invalidate();
            removed.push(s);
        }
    }
    removed
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve（非阻塞 `try_read` + 原子镜像，零阻塞 5s 遥测）。
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    static LAST_LOOSE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let (windows, window_bytes) = {
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let mut bytes: u64 = 0;
        let complete = for_each_loose_shard_try_read(|loose| {
            bytes += loose
                .values()
                .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
                .map(|s| s.len)
                .sum::<u64>();
        });
        if complete {
            let count = seen.len() as u64;
            LAST_LOOSE[0].store(count, Ordering::Relaxed);
            LAST_LOOSE[1].store(bytes, Ordering::Relaxed);
            (count, bytes)
        } else {
            (LAST_LOOSE[0].load(Ordering::Relaxed), LAST_LOOSE[1].load(Ordering::Relaxed))
        }
    };
    let kept = POOL_LEN.load(Ordering::Relaxed);
    let kept_bytes = POOL_BYTES.load(Ordering::Relaxed);
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

/// 大脏段并行切片阈值（512 KiB）：达到或超过该长度的连续脏段拆分为互斥 `256 KiB` 切片，
/// 供 `Batch::refresh_spans_grouped` 在外层单次扁平 `wide_each` 中跨核并行执行。
pub(crate) const WIDE_CHUNK_THRESHOLD: usize = 512 << 10;
/// 大脏段并行切片步长（256 KiB，64 KiB 整页对齐，确保相邻切片零页重叠）。
pub(crate) const WIDE_CHUNK_BYTES: usize = 256 << 10;

/// 单条缓冲刷新执行切片（严格位于 `[self.start, self.start + self.len)` 且不跨越 `pending` 写区）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RefreshChunk {
    pub(crate) from: usize,
    pub(crate) to: usize,
    kind: RefreshChunkKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefreshChunkKind {
    /// 已过写监视/护栏筛选的脏区段（走 `Shadow::take_into`）。
    Take { known: bool, whole: bool },
    /// 非写监视副本的整段复制（走 `Shadow::copy_into`）。
    WholeCopy,
}

impl RefreshChunk {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.to - self.from
    }

    /// 将超大脏切片按 64 KiB 页边界拆分为长度不超过 `max_bytes` 的严格升序互斥子切片，
    /// 严格维持原 `[self.from, self.to)` 边界（绝不跨越 `pending` 写区），供 `refresh_front` 做细粒度 LPT 负载均衡。
    pub(crate) fn split_page_aligned(self, max_bytes: usize, out: &mut Vec<RefreshChunk>) {
        if self.len() <= max_bytes || max_bytes < PAGE {
            out.push(self);
            return;
        }
        let step = (max_bytes / PAGE) * PAGE;
        let mut at = self.from;
        while at < self.to {
            let next = ((at / PAGE) * PAGE + step).min(self.to);
            out.push(RefreshChunk {
                from: at,
                to: next,
                kind: self.kind,
            });
            at = next;
        }
    }
}

/// 单个 `Shadow` 经轻量元数据规划后得到的全部互斥执行切片与统计。
pub(crate) struct PlannedRefresh {
    pub(crate) chunks: Vec<RefreshChunk>,
    /// 每条输入 `(from, to)` 对应的 `(from, to, copied_bytes)`，供调用方按原口径上报统计。
    pub(crate) per_span: Vec<(usize, usize, usize)>,
    /// 仅当 `VICTORY_REFRESH_CHECK=1` 时记录需在批末复核的 `(g_from, g_to)`。
    pub(crate) check_ranges: Vec<(usize, usize)>,
    /// 单遍融合规划中被 `nothing_new` 快筛直接跳过的干净区间数量。
    pub(crate) skipped_spans: usize,
}

/// 是否开启 `VICTORY_REFRESH_CHECK=1` 刷新后抽样校验。
fn refresh_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
}

/// 将单段连续脏区间 `(from, to, known)` 拆分为互不重叠的执行切片：
/// - 长度 `< 512 KiB` 保持单切片；
/// - 长度 `>= 512 KiB` 按 `PAGE`（64 KiB）对齐的 `256 KiB` 步长拆分，内部切点严格 64 KiB 对齐。
pub(crate) fn split_dirty_run(
    from: usize,
    to: usize,
    known: bool,
    out: &mut Vec<(usize, usize, bool)>,
) {
    if from >= to {
        return;
    }
    if to - from < WIDE_CHUNK_THRESHOLD {
        out.push((from, to, known));
        return;
    }
    let mut at = from;
    while at < to {
        let next = ((at / PAGE) * PAGE + WIDE_CHUNK_BYTES).min(to);
        out.push((at, next, known));
        at = next;
    }
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether the memory behind the copy is write-watched, by the kernel
    /// or the guards, as of its last refresh (not before the first).
    pub(crate) fn watched_known(&self) -> bool {
        matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// 标记该副本已从活跃映射表拆除失效，通知跨帧缓存放弃复用。
    #[inline]
    pub(crate) fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }

    /// 查询该副本是否已从活跃映射表拆除失效（零锁 Acquire 原子读）。
    #[inline]
    pub(crate) fn is_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(CopiedState::new(pages as usize)),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_count: std::sync::atomic::AtomicUsize::new(0),
            card_owned: Mutex::default(),
            card_owned_any: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            gpu_written_pages: (0..(pages as usize).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            place: None,
            self_weak: std::sync::OnceLock::new(),
            shared_alloc_size: 0,
            invalidated: std::sync::atomic::AtomicBool::new(false),
            pin_skip_until_ms: AtomicU64::new(0),
            retired_for_gpu: std::sync::atomic::AtomicBool::new(false),
            return_on_drop: None,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    /// Marks all 64 KiB pages overlapping `[address, address + len)` as having
    /// been declared GPU-written by a shader.
    #[inline]
    pub(crate) fn mark_gpu_written_range(&self, address: u64, len: u64) {
        if len == 0 || self.gpu_written_pages.is_empty() {
            return;
        }
        let (from, to) = self.inside(address as usize, len as usize);
        if from >= to {
            return;
        }
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        for p in first..=last {
            if let Some(slot) = self.gpu_written_pages.get(p >> 6) {
                let bit = 1u64 << (p & 63);
                if slot.load(Ordering::Relaxed) & bit == 0 {
                    slot.fetch_or(bit, Ordering::Release);
                }
            }
        }
    }

    /// Whether any 64 KiB page overlapping `[address, address + len)` has ever
    /// been declared GPU-written by a shader.
    #[inline]
    pub(crate) fn is_gpu_written_in(&self, address: u64, len: u64) -> bool {
        if len == 0 || self.gpu_written_pages.is_empty() {
            return false;
        }
        let (from, to) = self.inside(address as usize, len as usize);
        if from >= to {
            return false;
        }
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        for p in first..=last {
            if let Some(slot) = self.gpu_written_pages.get(p >> 6)
                && (slot.load(Ordering::Acquire) & (1u64 << (p & 63))) != 0
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        self.mark_gpu_written_range(address, len);
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        self.mark_gpu_written_range(address as u64, len as u64);
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.pending_count.store(pending.len(), Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let parts = snapshot_parts(self.inside(address, len), &pending, |(a, e)| self.inside(a, e - a));
        pending.push(range);
        self.pending_count.store(pending.len(), Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
        if from >= to {
            return 0;
        }
        // `find_all` already proved no pieces differ: skip the snapshot lock
        // and title-memory reads. Many declared ranges are clean each frame.
        if matches!(found.as_ref(), Some(f) if f.is_empty()) {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let start = self.start as usize;
        if let Some(before) = &*snapshot {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.pending_count.store(pending.len(), Ordering::Release);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        if self.pending_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied.pages, a, e, &written)
            };
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.pages.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// Shaders write `[address, address + len)` and it is not copied back
    /// (`VICTORY_WC_NO_BACK`, [`crate::wc::skip_back`]): the copy holds the
    /// newest bytes there from now on (see [`Shadow::update`]).
    pub(crate) fn card_owns(&self, address: usize, len: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return;
        }
        self.card_owned.lock().unwrap_or_else(|e| e.into_inner()).add(from, to);
        self.card_owned_any.store(true, Ordering::Release);
        crate::census::note(from, to);
        // Title memory there holds older bytes than the card: a refresh of a
        // part the CPU wrote sends up only the dwords it changed, not the
        // part whole over what shaders wrote beside them ([`send_changed`]:
        // the CPU's side holds what title memory held, as nothing comes back).
        if self.card.is_some() {
            if crate::wc::keep_stores() {
                self.keep_stores();
            }
        } else {
            crate::wc::uncarded((to - from) as u64);
        }
    }

    /// 是否 `[address, address + len)`（截断至本副本范围）已全部由 `VICTORY_WC_NO_BACK` 标记为卡上持有。
    pub(crate) fn card_owned_covers(&self, address: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if !self.card_owned_any.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return true;
        }
        self.card_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .covers(from, to)
    }

    /// 是否 `[address, address + len)`（截断至本副本范围）与 `VICTORY_WC_NO_BACK` 标记的卡上持有区间重叠。
    pub(crate) fn card_owned_overlaps(&self, address: usize, len: usize) -> bool {
        if len == 0 || !self.card_owned_any.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return false;
        }
        self.card_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overlapping(from, to)
            .next()
            .is_some()
    }

    /// 跳过正在被着色器写入的 `pending` 区间及非写监视下的 `card_owned` 区间，
    /// 对 `[from, to)` 中每个可安全刷新的连续空隙调用 `f(gap_from, gap_to)`。
    fn for_each_free_gap(&self, from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
        let mut busy: Vec<(usize, usize)> = if self.pending_count.load(Ordering::Acquire) == 0 {
            Vec::new()
        } else {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        };
        // Ranges the card keeps (`VICTORY_WC_NO_BACK`): left out where the
        // write watch cannot say which pages the CPU wrote, so a whole copy
        // would put the title's old bytes over what shaders wrote.
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            && self.card_owned_any.load(Ordering::Acquire)
        {
            let owned = self.card_owned.lock().unwrap_or_else(|e| e.into_inner());
            if !owned.is_empty() {
                let before = busy.len();
                busy.extend(owned.overlapping(from, to));
                let left: usize = busy[before..].iter().map(|&(a, e)| e.min(to) - a.max(from)).sum();
                if left != 0 {
                    crate::wc::unwatched(left as u64);
                }
            }
        }
        if busy.is_empty() {
            f(from, to);
            return;
        }
        // Around ranges shaders are writing: the gaps, each as below
        // (in the world most submissions have such ranges; copying the
        // gaps whole cost ~1 s per frame).
        busy.sort_unstable();
        let mut at = from;
        for (a, e) in busy {
            if a > at {
                f(at, a);
            }
            at = at.max(e);
        }
        if at < to {
            f(at, to);
        }
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _census = crate::census::tag();
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut bytes = 0;
        self.for_each_free_gap(from, to, |at, end| {
            bytes += self.update_free(at, end);
        });
        bytes
    }

    /// 将 `[from, to)` 避开 `pending` 与非写监视 `card_owned` 后的可刷新空隙写入 `out_gaps`（复用调用方缓冲）。
    fn collect_free_gaps(
        &self,
        from: usize,
        to: usize,
        watched_state: u8,
        busy: &mut Vec<(usize, usize)>,
        out_gaps: &mut Vec<(usize, usize)>,
    ) {
        out_gaps.clear();
        busy.clear();
        if self.pending_count.load(Ordering::Acquire) != 0 {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            for &(a, e) in pending.iter() {
                if a < to && e > from {
                    busy.push((a, e));
                }
            }
        }
        if !matches!(watched_state, 1 | GUARDED) && self.card_owned_any.load(Ordering::Acquire) {
            let owned = self.card_owned.lock().unwrap_or_else(|e| e.into_inner());
            if !owned.is_empty() {
                let before = busy.len();
                busy.extend(owned.overlapping(from, to));
                let left: usize = busy[before..]
                    .iter()
                    .map(|&(a, e)| e.min(to) - a.max(from))
                    .sum();
                if left != 0 {
                    crate::wc::unwatched(left as u64);
                }
            }
        }
        if busy.is_empty() {
            out_gaps.push((from, to));
            return;
        }
        if busy.len() > 1 {
            busy.sort_unstable();
        }
        let mut at = from;
        for &(a, e) in busy.iter() {
            if a > at {
                out_gaps.push((at, a));
            }
            at = at.max(e);
            if at >= to {
                break;
            }
        }
        if at < to {
            out_gaps.push((at, to));
        }
    }

    /// 为外层单次扁平 `wide_each` 批量规划本副本的脏执行切片：
    /// 仅在规划阶段完成 `pending`/`card_owned` 拆隙、`watch::writes` 查询与 `copied` 页表更新，
    /// 并将 `>= 512 KiB` 大脏段拆分为 `64 KiB` 对齐的互斥 `256 KiB` 切片，严格不跨越 `pending` 写区。
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plan_refresh_spans(&self, spans: &[(usize, usize)]) -> PlannedRefresh {
        self.plan_refresh_inner(spans, false)
    }

    /// 单遍融合快筛 + 切片规划：在单次 `self.copied.lock()` 内完成 `nothing_new` 判定、
    /// `watch::asked` 零系统调用查表与 `plan_stale_runs_locked` 规划，消除两遍加锁与双轮 `wide_each`。
    pub(crate) fn plan_refresh_if_changed(&self, spans: &[(usize, usize)]) -> PlannedRefresh {
        self.plan_refresh_inner(spans, true)
    }

    fn plan_refresh_inner(&self, spans: &[(usize, usize)], allow_skip_clean: bool) -> PlannedRefresh {
        let mut out = PlannedRefresh {
            chunks: Vec::new(),
            per_span: Vec::with_capacity(spans.len()),
            check_ranges: Vec::new(),
            skipped_spans: 0,
        };
        if self.place.is_some() {
            if allow_skip_clean {
                out.skipped_spans = spans.len();
            } else {
                for &(from, to) in spans {
                    out.per_span.push((from, to, 0));
                }
            }
            return out;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let do_check = refresh_check_on();
        let mut watched_state = self.watched.load(Ordering::Relaxed);
        let mut busy: Vec<(usize, usize)> = Vec::new();
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        let mut split_buf: Vec<(usize, usize, bool)> = Vec::new();
        let mut any_unknown_take = false;
        // 严守锁顺序：在获取 `self.copied` 之前一次性快照 `self.pending`，避免与 `copied` 形成锁嵌套。
        let pending_snap: Vec<(usize, usize)> = if self.pending_count.load(Ordering::Acquire) != 0 {
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            Vec::new()
        };

        // 对已知写监视/守卫副本，仅持单次 `copied.lock()` 完成快筛与 `watch::asked` 就地规划；
        // 仅当个别空隙未命中 `asked` 需要内核/守卫 `watch::writes` 时才临时放锁。
        let mut copied_guard = if matches!(watched_state, 1 | GUARDED) {
            Some(self.copied.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };

        for &(address, span_end) in spans {
            let (from, to) = (address.max(start), span_end.min(end));
            if from >= to {
                if allow_skip_clean {
                    out.skipped_spans += 1;
                } else {
                    out.per_span.push((address, span_end, 0));
                }
                continue;
            }
            if !matches!(watched_state, 1 | GUARDED) && self.card_owned_any.load(Ordering::Acquire) {
                copied_guard.take();
                self.collect_free_gaps(from, to, watched_state, &mut busy, &mut gaps);
            } else {
                gaps.clear();
                if pending_snap.is_empty() {
                    gaps.push((from, to));
                } else {
                    busy.clear();
                    for &(a, e) in &pending_snap {
                        if a < to && e > from {
                            busy.push((a, e));
                        }
                    }
                    if busy.is_empty() {
                        gaps.push((from, to));
                    } else {
                        if busy.len() > 1 {
                            busy.sort_unstable();
                        }
                        let mut at = from;
                        for &(a, e) in &busy {
                            if a > at {
                                gaps.push((at, a));
                            }
                            at = at.max(e);
                            if at >= to {
                                break;
                            }
                        }
                        if at < to {
                            gaps.push((at, to));
                        }
                    }
                }
            }
            if gaps.is_empty() {
                if allow_skip_clean {
                    out.skipped_spans += 1;
                } else {
                    out.per_span.push((address, span_end, 0));
                }
                continue;
            }
            if allow_skip_clean && matches!(watched_state, 1 | GUARDED) {
                let copied = copied_guard
                    .get_or_insert_with(|| self.copied.lock().unwrap_or_else(|e| e.into_inner()));
                let all_clean = gaps.iter().all(|&(g_from, g_to)| {
                    let ranged = copied
                        .ranged
                        .get(g_from, g_to)
                        .max(copied.sub_range_taken(base, g_from, g_to));
                    crate::watch::nothing_new(g_from, g_to, base, &copied.pages, ranged)
                });
                if all_clean {
                    out.skipped_spans += 1;
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let checked: usize = gaps.iter().map(|&(a, b)| b - a).sum();
                        add(C::Checked, checked as u64);
                        add(C::Unchanged, checked as u64);
                    }
                    continue;
                }
            }

            let mut span_copied = 0usize;
            for &(g_from, g_to) in &gaps {
                if watched_state != NOT_WATCHED {
                    // 优先在当前 `copied` 锁内命中 `watch::asked`（零系统调用、免二次加锁）。
                    let fast_asked = if matches!(watched_state, 1 | GUARDED) {
                        crate::watch::asked(g_from, g_to)
                    } else {
                        None
                    };
                    let writes_res = if let Some(hit) = fast_asked {
                        Some(hit)
                    } else {
                        // 放锁后执行可能涉及内核/守卫的 `watch::writes`，绝不持 `copied` 锁做系统调用。
                        copied_guard.take();
                        let res = crate::watch::writes(g_from, g_to, true);
                        if res.is_some() {
                            let guarded = crate::watch::guarded(g_from, g_to) || watched_state == GUARDED;
                            watched_state = if guarded { GUARDED } else { 1 };
                            self.watched.store(watched_state, Ordering::Relaxed);
                        }
                        res
                    };
                    if let Some((now, written)) = writes_res {
                        let copied = copied_guard.get_or_insert_with(|| {
                            self.copied.lock().unwrap_or_else(|e| e.into_inner())
                        });
                        let runs = self.plan_stale_runs_locked(copied, g_from, g_to, now, &written);
                        let copied_bytes: usize = runs.iter().map(|r| r.1 - r.0).sum();
                        #[cfg(feature = "diagnostics")]
                        {
                            use crate::copystat::{C, add};
                            add(C::Checked, (g_to - g_from) as u64);
                            add(C::Unchanged, (g_to - g_from).saturating_sub(copied_bytes) as u64);
                        }
                        if do_check {
                            out.check_ranges.push((g_from, g_to));
                        }
                        for (r_from, r_to, known) in runs {
                            if !known {
                                any_unknown_take = true;
                            }
                            split_buf.clear();
                            split_dirty_run(r_from, r_to, known, &mut split_buf);
                            for &(c_from, c_to, c_known) in &split_buf {
                                out.chunks.push(RefreshChunk {
                                    from: c_from,
                                    to: c_to,
                                    kind: RefreshChunkKind::Take {
                                        known: c_known,
                                        whole: false,
                                    },
                                });
                            }
                        }
                        span_copied += copied_bytes;
                        continue;
                    }
                    watched_state = NOT_WATCHED;
                    self.watched.store(NOT_WATCHED, Ordering::Relaxed);
                }
                let len = g_to - g_from;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WholeBytes, len as u64);
                split_buf.clear();
                split_dirty_run(g_from, g_to, false, &mut split_buf);
                for &(c_from, c_to, _) in &split_buf {
                    out.chunks.push(RefreshChunk {
                        from: c_from,
                        to: c_to,
                        kind: RefreshChunkKind::WholeCopy,
                    });
                }
                span_copied += len;
            }
            out.per_span.push((address, span_end, span_copied));
        }

        // 先释放 `self.copied` 锁再按需检查 `card.before`，保持严格锁序且避免干净缓冲加锁。
        drop(copied_guard);
        if any_unknown_take {
            let whole = self.card.as_ref().is_some_and(|card| {
                !self.data.is_null()
                    && (self.changes_only.load(Ordering::Relaxed) || send_changed())
                    && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            });
            if whole {
                for chunk in &mut out.chunks {
                    if let RefreshChunkKind::Take { known: false, whole: w } = &mut chunk.kind {
                        *w = true;
                    }
                }
            }
        }
        out
    }

    /// 无锁并行执行单条由 [`Shadow::plan_refresh_spans`] 产出的互斥缓冲切片，
    /// 将需要同步到显存侧的脏区间返回供批末统一合并。
    pub(crate) fn execute_refresh_chunk(&self, chunk: &RefreshChunk) -> Vec<(usize, usize)> {
        let _census = crate::census::tag();
        let mut dirty = Vec::new();
        match chunk.kind {
            RefreshChunkKind::Take { known, whole } => {
                self.take_into(chunk.from, chunk.to, known, Some(whole), &mut dirty);
            }
            RefreshChunkKind::WholeCopy => {
                #[cfg(feature = "diagnostics")]
                let started = std::time::Instant::now();
                self.copy_into(chunk.from, chunk.to, &mut dirty);
                #[cfg(feature = "diagnostics")]
                crate::copystat::whole(
                    chunk.from,
                    chunk.to - chunk.from,
                    started.elapsed().as_micros() as u64,
                );
            }
        }
        dirty
    }

    /// 批末一次性合并同一 `Shadow` 所有并行切片产出的显存脏区间。
    pub(crate) fn finish_card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        self.card_changed_runs(runs);
    }

    /// 批末执行 `VICTORY_REFRESH_CHECK=1` 诊断复核。
    pub(crate) fn finish_refresh_check(&self, from: usize, to: usize) {
        self.refresh_check(from, to);
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // 着色器正在写入的 `pending` 区间在 `Shadow::update` 中会被跳过：
        // 无在途写（`pending_count == 0`）直接零锁跳过 `pending.lock()`；
        // 有在途写时优先用栈上 8 槽数组收集重叠项（零堆分配），求补集空隙并释放 `pending` 锁后再取 `copied` 锁。
        const MAX_PENDING_GAPS: usize = 4;
        const INLINE_BUSY: usize = 8;
        let mut gaps = [(0usize, 0usize); MAX_PENDING_GAPS];
        let gap_count = if self.pending_count.load(Ordering::Acquire) == 0 {
            gaps[0] = (from, to);
            1
        } else {
            let mut inline_busy = [(0usize, 0usize); INLINE_BUSY];
            let mut inline_len = 0usize;
            let mut spill: Vec<(usize, usize)> = Vec::new();
            {
                let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                for &(a, e) in pending.iter() {
                    if a < to && e > from {
                        if !spill.is_empty() {
                            spill.push((a, e));
                        } else if inline_len < INLINE_BUSY {
                            inline_busy[inline_len] = (a, e);
                            inline_len += 1;
                        } else {
                            spill.reserve(INLINE_BUSY + 4);
                            spill.extend_from_slice(&inline_busy);
                            spill.push((a, e));
                        }
                    }
                }
            }
            let busy: &mut [(usize, usize)] = if !spill.is_empty() {
                &mut spill
            } else {
                &mut inline_busy[..inline_len]
            };
            if busy.is_empty() {
                gaps[0] = (from, to);
                1
            } else {
                if busy.len() > 1 {
                    busy.sort_unstable();
                }
                let mut at = from;
                let mut n = 0usize;
                for &(a, e) in busy.iter() {
                    if a > at {
                        if n == MAX_PENDING_GAPS {
                            return false;
                        }
                        gaps[n] = (at, a);
                        n += 1;
                    }
                    at = at.max(e);
                    if at >= to {
                        break;
                    }
                }
                if at < to {
                    if n == MAX_PENDING_GAPS {
                        return false;
                    }
                    gaps[n] = (at, to);
                    n += 1;
                }
                n
            }
        };
        if gap_count == 0 {
            return true;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let base = start / PAGE;
        let same = (0..gap_count).all(|i| {
            let (g_from, g_to) = gaps[i];
            let ranged = copied
                .ranged
                .get(g_from, g_to)
                .max(copied.sub_range_taken(base, g_from, g_to));
            crate::watch::nothing_new(g_from, g_to, base, &copied.pages, ranged)
        });
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            let checked: usize = gaps[..gap_count].iter().map(|&(a, b)| b - a).sum();
            add(C::Checked, checked as u64);
            add(C::Unchanged, checked as u64);
        }
        same
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        if !refresh_check_on() || self.data.is_null() {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// 在 `self.copied` 锁内规划 `[from, to)` 中需要拷贝的脏区段 `(from, to, known)`，
    /// 结合 4 KiB `parts_written` 与 16-bit 子页取样世代细化扫描区间，避免同 64 KiB 页内邻近 4 KiB 改写拖累整页。
    fn plan_stale_runs(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> Vec<(usize, usize, bool)> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        self.plan_stale_runs_locked(&mut copied, from, to, now, written)
    }

    fn plan_stale_runs_locked(
        &self,
        copied: &mut CopiedState,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
    ) -> Vec<(usize, usize, bool)> {
        if from >= to {
            return Vec::new();
        }
        enum RunAction {
            Direct { lo: usize, hi: usize, known: bool },
            WholeAgain { page: usize, lo: usize, hi: usize, q_idx: usize },
            SubCheck { lo: usize, hi: usize, k: u8, q_idx: usize },
        }

        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let light = crate::watch::light();
        let ranged = if light { copied.ranged.get(from, to) } else { 0 };
        let mut writes = written.iter().peekable();
        let mut actions: Vec<RunAction> = Vec::new();
        let mut parts_queries: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;

        for page in from / PAGE..=last {
            while writes.peek().is_some_and(|&&(p, _)| p < page) {
                writes.next();
            }
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let idx = page - base;
            let page_lo = (page * PAGE).max(from);
            let page_hi = ((page + 1) * PAGE).min(to);
            let whole_page = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
            let sub_entry_copy = copied
                .sub_pages
                .as_ref()
                .and_then(|m| m.get(&idx).copied());

            // 整 64 KiB 页且无稀疏子页条目时走零分支快速路径。
            if whole_page && sub_entry_copy.is_none() {
                let at = &mut copied.pages[idx];
                let taken = (*at).max(ranged);
                if taken == 0 {
                    *at = now;
                    actions.push(RunAction::Direct {
                        lo: page_lo,
                        hi: page_hi,
                        known: false,
                    });
                } else if write > taken {
                    *at = now;
                    let q_idx = parts_queries.len();
                    parts_queries.push((page, taken));
                    actions.push(RunAction::WholeAgain {
                        page,
                        lo: page_lo,
                        hi: page_hi,
                        q_idx,
                    });
                }
                continue;
            }

            // 非整 64 KiB 页或已含 4 KiB 子页世代状态：按 4 KiB 子页粒度精确切分。
            let page_taken = copied.pages[idx].max(ranged);
            let k_first = (page_lo - page * PAGE) / KERNEL_PAGE;
            let k_last = (page_hi - page * PAGE).div_ceil(KERNEL_PAGE);
            let mut touched_whole_subs = 0u16;
            for k in k_first..k_last {
                let sub_lo = (page * PAGE + k * KERNEL_PAGE).max(start);
                let sub_hi = (page * PAGE + (k + 1) * KERNEL_PAGE).min(end);
                let req_lo = sub_lo.max(from);
                let req_hi = sub_hi.min(to);
                if req_lo >= req_hi {
                    continue;
                }
                let is_whole_sub = req_lo == sub_lo && req_hi == sub_hi;
                let sub_taken = page_taken.max(
                    sub_entry_copy
                        .filter(|e| (e.covered_mask >> k) & 1 != 0)
                        .map_or(0, |e| e.sub_at[k]),
                );
                if sub_taken == 0 {
                    actions.push(RunAction::Direct {
                        lo: req_lo,
                        hi: req_hi,
                        known: false,
                    });
                    if is_whole_sub {
                        touched_whole_subs |= 1u16 << k;
                    }
                } else if write > sub_taken {
                    let q_idx = if parts_queries.last() == Some(&(page, sub_taken)) {
                        parts_queries.len() - 1
                    } else {
                        let q = parts_queries.len();
                        parts_queries.push((page, sub_taken));
                        q
                    };
                    actions.push(RunAction::SubCheck {
                        lo: req_lo,
                        hi: req_hi,
                        k: k as u8,
                        q_idx,
                    });
                    if is_whole_sub {
                        touched_whole_subs |= 1u16 << k;
                    }
                }
            }
            if whole_page {
                copied.pages[idx] = now;
                copied.clear_sub_page(idx);
            } else if light && touched_whole_subs != 0 {
                copied.record_sub_pages(idx, page, start, end, touched_whole_subs, now);
            }
        }

        let parts = if parts_queries.is_empty() {
            Vec::new()
        } else {
            crate::watch::parts_written(&parts_queries)
        };

        let mut runs: Vec<(usize, usize, bool)> = Vec::with_capacity(actions.len());
        let push_run = |runs: &mut Vec<(usize, usize, bool)>, a: usize, b: usize, known: bool| {
            if a >= b {
                return;
            }
            match runs.last_mut() {
                Some((_, end, k)) if *end == a && *k == known => *end = b,
                _ => runs.push((a, b, known)),
            }
        };

        for action in actions {
            match action {
                RunAction::Direct { lo, hi, known } => push_run(&mut runs, lo, hi, known),
                RunAction::WholeAgain { page, lo, hi, q_idx } => {
                    let mask = parts[q_idx];
                    if mask == u16::MAX {
                        push_run(&mut runs, lo, hi, true);
                    } else {
                        let mut bits = mask;
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let a = (page * PAGE + k * KERNEL_PAGE).max(lo);
                            let b = (page * PAGE + (k + 1) * KERNEL_PAGE).min(hi);
                            push_run(&mut runs, a, b, true);
                        }
                    }
                }
                RunAction::SubCheck { lo, hi, k, q_idx } => {
                    if (parts[q_idx] >> k) & 1 != 0 {
                        push_run(&mut runs, lo, hi, true);
                    }
                }
            }
        }

        if light && (!from.is_multiple_of(PAGE) || !to.is_multiple_of(PAGE)) {
            // 仅对存在非整页边界的区间记入 `ranged`；整页区间已完整记录到 `copied.pages`，不挤占槽位。
            copied.ranged.record(from, to, now);
        }
        runs
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let runs = self.plan_stale_runs(from, to, now, written);
        self.take_all(runs)
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 256 << 10;
        const PART: usize = 64 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take_landed_into`] 的单测便捷封装（立即合并 `card_changed_runs`）。
    #[cfg(test)]
    fn take_landed(&self, from: usize, to: usize) -> usize {
        let mut dirty = Vec::new();
        let bytes = self.take_landed_into(from, to, &mut dirty);
        if !dirty.is_empty() {
            self.card_changed_runs(dirty.into_iter());
        }
        bytes
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed_into(
        &self,
        from: usize,
        to: usize,
        out_card_runs: &mut Vec<(usize, usize)>,
    ) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy_into(from, to, out_card_runs);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        out_card_runs.push((at - start, next - start));
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        let mut dirty = Vec::new();
        let bytes = self.take_into(from, to, known, None, &mut dirty);
        if !dirty.is_empty() {
            self.card_changed_runs(dirty.into_iter());
        }
        bytes
    }

    /// [`Shadow::take`] 的无锁内核：将卡侧脏区间追加至 `out_card_runs`，不在工作线程内锁 `card.dirty`。
    fn take_into(
        &self,
        from: usize,
        to: usize,
        known: bool,
        precomputed_whole: Option<bool>,
        out_card_runs: &mut Vec<(usize, usize)>,
    ) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| !self.data.is_null() && (self.changes_only.load(Ordering::Relaxed) || send_changed())) else {
            if known && self.card.is_some() && !self.data.is_null() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed_into(from, to, out_card_runs);
            }
            return self.copy_into(from, to, out_card_runs);
        };
        let whole = precomputed_whole.unwrap_or_else(|| {
            !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none()
        });
        let start = self.start as usize;
        let upcheck = crate::host::upcheck::on();
        #[cfg(target_arch = "x86_64")]
        let can_direct_copy = !upcheck && can_direct_avx2();
        #[cfg(target_arch = "x86_64")]
        let can_direct = !whole && can_direct_copy;
        let mut stats_total = 0u64;
        let mut stats_same = 0u64;
        let mut stats_changed = 0u64;
        let mut stats_runs = 0u64;
        TITLE.with_borrow_mut(|title| {
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = upcheck.then(|| held.to_vec());
                stats_total += n as u64;
                if whole {
                    // 整页首拷直写 `held`（未映射页由 VEH 回退 `copy_mapped` 填零），省去 64 KiB `TITLE` 中转拷贝与 `rep movsb`。
                    #[cfg(target_arch = "x86_64")]
                    if can_direct_copy {
                        // SAFETY: 已验证 `can_direct_avx2()`（VEH 就绪且 AVX2 可用），`held` 独占可写且与客体地址不重叠。
                        unsafe { direct_copy_into_slice(held.as_mut_ptr(), at, n) };
                    } else {
                        crate::host::copy_mapped(held.as_mut_ptr(), at as *const u8, n, false);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    crate::host::copy_mapped(held.as_mut_ptr(), at as *const u8, n, false);
                    self.changed(at - start, at - start + n);
                    out_card_runs.push((at - start, at - start + n));
                    stats_changed += n as u64;
                    stats_runs += 1;
                } else {
                    #[cfg(target_arch = "x86_64")]
                    let runs = if can_direct && at.is_multiple_of(4) && n.is_multiple_of(4) {
                        // SAFETY: 已在循环外检查 `safecopy::on()`（VEH 已就绪）与 AVX2，且 `at`/`n` 均为 4 字节对齐。
                        unsafe { direct_word_runs_put(at, held, title) }
                    } else {
                        if title.len() < n {
                            title.resize(n, 0);
                        }
                        let buf = &mut title[..n];
                        // (Pages that are not there read as zeros.)
                        crate::host::copy_mapped(buf.as_mut_ptr(), at as *const u8, n, false);
                        word_runs_put(at, buf, held)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let runs = {
                        if title.len() < n {
                            title.resize(n, 0);
                        }
                        let buf = &mut title[..n];
                        // (Pages that are not there read as zeros.)
                        crate::host::copy_mapped(buf.as_mut_ptr(), at as *const u8, n, false);
                        word_runs_put(at, buf, held)
                    };
                    if runs.is_empty() {
                        stats_same += n as u64;
                    } else {
                        for &(a, len) in &runs {
                            self.changed(at - start + a, at - start + a + len);
                            out_card_runs.push((at - start + a, at - start + a + len));
                            stats_changed += len as u64;
                        }
                        stats_runs += runs.len() as u64;
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                at += n;
            }
        });
        SEND[0].fetch_add(stats_total, Ordering::Relaxed);
        if stats_same > 0 {
            SEND[1].fetch_add(stats_same, Ordering::Relaxed);
        }
        if stats_changed > 0 {
            SEND[2].fetch_add(stats_changed, Ordering::Relaxed);
        }
        if stats_runs > 0 {
            SEND[3].fetch_add(stats_runs, Ordering::Relaxed);
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let mut dirty = Vec::new();
        let bytes = self.copy_into(from, to, &mut dirty);
        if !dirty.is_empty() {
            self.card_changed_runs(dirty.into_iter());
        }
        bytes
    }

    /// [`Shadow::copy`] 的无锁内核：将卡侧脏区间追加至 `out_card_runs`，不在工作线程内锁 `card.dirty`。
    fn copy_into(&self, from: usize, to: usize, out_card_runs: &mut Vec<(usize, usize)>) -> usize {
        let _census = crate::census::tag();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        if self.card_direct() {
            // Direct VRAM window: no CPU staging copy; `send::take` reads
            // dirty ranges safely from title memory via `copy_mapped`.
            out_card_runs.push((from - start, to - start));
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            #[cfg(target_arch = "x86_64")]
            if can_direct_avx2() {
                // SAFETY: `at` 位于 `self.data` 独占可写映射 `[from - start, to - start)` 内且与客体内存互不重叠，
                // `can_direct_avx2()` 已确保 `safecopy::on()`（VEH 已安装）与 AVX2 可用。
                unsafe { direct_copy_into_slice(at, from, to - from) };
            } else {
                crate::host::copy_mapped(at, from as *const u8, to - from, false);
            }
            #[cfg(not(target_arch = "x86_64"))]
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        if self.card.is_some() {
            out_card_runs.push((from - start, to - start));
        }
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether shaders store in it by address what is not declared
    /// ([`Shadow::keep_stores`]).
    pub(crate) fn stores_kept(&self) -> bool {
        self.changes_only.load(Ordering::Relaxed)
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // Under `card.dirty` lock (same lock `card_dirty` takes before clearing
        // `touched`): enqueue into `DIRTY_CARDED` exactly once on false -> true.
        let enroll = !card.touched.swap(true, Ordering::AcqRel);
        drop(dirty);
        if enroll && let Some(weak) = self.self_weak.get() {
            DIRTY_CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(weak.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            if !self.data.is_null() {
                // SAFETY: inside the mapping of the CPU's side, in a range no
                // refresh writes; the lock keeps the landing out.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
            }
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Whether this card copy uses zero-staging direct VRAM mode (no CPU-side
    /// duplicate buffer; `send::take` reads title memory safely via `copy_mapped`).
    pub(crate) fn card_direct(&self) -> bool {
        self.card.is_some() && self.data.is_null()
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        if self.data.is_null() {
            let mut out = vec![0u8; to - at];
            crate::host::copy_mapped(out.as_mut_ptr(), (self.start as usize + at) as *const u8, to - at, false);
            return out;
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory, or `&self.buffer`
    /// when `VICTORY_SEND_OWN` uses host-heap/direct backing), the card side's
    /// bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let staging = match &card.cpu {
            CardCpu::Gpu(res) => res,
            CardCpu::Cpu(_) | CardCpu::Direct => &self.buffer,
        };
        Some((staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || self.data.is_null() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if self.data.is_null() || at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                cpu: CardCpu::Gpu(none()),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
                counted_bytes: 0,
                by_address_bytes: 0,
                cpu_shared_alloc: 0,
                uav_alloc: 0,
                card_shared_alloc: (0, 0),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        joined(std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap()))
    }

    /// 供跨模块单测登记一条挂起着色器写区间（同步更新 `pending_count`）。
    pub(crate) fn note_pending_for_test(&self, from: usize, to: usize) {
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        p.push((from, to));
        self.pending_count.store(p.len(), Ordering::Release);
    }

    /// 供单测构造带 `place` 标记的无后端副本（永不释放伪 COM 句柄），用于验证 `in_place_let_go` 路径。
    fn unbacked_in_place(start: u64, len: u64) -> Arc<Shadow> {
        use windows::Win32::Graphics::Direct3D12::ID3D12Heap;
        // SAFETY: 仅单测占位接口指针，结尾 `forget` 确保析构永不调用 COM `Release`。
        let none_res = unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        // SAFETY: 同上。
        let none_heap = unsafe { std::mem::transmute::<usize, ID3D12Heap>(8) };
        let mut shadow = Shadow::new(none_res, std::ptr::null_mut(), 0, start, len);
        shadow.place = Some((none_heap, 0));
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        if self.data.is_null() {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.pages.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            let next = (*at).max(now);
            *at = next;
            if copied
                .sub_pages
                .as_ref()
                .and_then(|m| m.get(&page))
                .is_some_and(|e| e.sub_at.iter().all(|&t| t <= next))
            {
                copied.clear_sub_page(page);
            }
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, CardCpu, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data, alloc_size) = crate::host::host()?.take_shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            cpu: CardCpu::Gpu(buffer),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: len as u64,
            counted_bytes: 0,
            by_address_bytes: 0,
            cpu_shared_alloc: alloc_size,
            uav_alloc: 0,
            card_shared_alloc: (0, 0),
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.pending_count.store(1, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct BufferEntry<T> {
    end: u64,
    shadow: Option<T>,
}

type Entry = BufferEntry<Arc<Shadow>>;

/// `in_place_let_go` 的单调代计数：防止 `lookup` 在锁外打开的 in-place 映射
/// 与并发内存释放竞态后被写回 `BUFFERS`。
static IN_PLACE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// 正在锁外创建缓冲副本（可能打开 in-place 映射）的并发线程数：
/// 使 `in_place_let_go` 在未命中已提交条目时仅当存在并发创建才推进 `IN_PLACE_EPOCH`，
/// 既消除空调用无条件 3× 递增，又 100% 保持锁外 in-place 提交的线性化护栏。
static IN_PLACE_MAKING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct InPlaceMakingGuard;

impl InPlaceMakingGuard {
    #[inline]
    fn enter() -> Self {
        IN_PLACE_MAKING.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for InPlaceMakingGuard {
    #[inline]
    fn drop(&mut self) {
        IN_PLACE_MAKING.fetch_sub(1, Ordering::Release);
    }
}

/// `BUFFERS` / `LOOSE` 64 分片数量与 4 MiB 块移位（与 `WINDOW` 对齐）。
const BUFFER_SHARDS: usize = 64;
const BUFFER_CHUNK_SHIFT: u32 = 22;

/// 缓存行对齐原子计数器，消除多核读/写分片代数与覆盖计数时的伪共享。
#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

impl AlignedAtomicU64 {
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

#[repr(align(64))]
struct AlignedAtomicU32(std::sync::atomic::AtomicU32);

impl AlignedAtomicU32 {
    const fn new(v: u32) -> Self {
        Self(std::sync::atomic::AtomicU32::new(v))
    }
}

#[inline]
fn chunk_shard(chunk: u64) -> usize {
    (chunk ^ (chunk >> 6)) as usize & (BUFFER_SHARDS - 1)
}

#[inline]
fn is_single_chunk(start: u64, end: u64) -> bool {
    let last = end.saturating_sub(1).max(start);
    (start >> BUFFER_CHUNK_SHIFT) == (last >> BUFFER_CHUNK_SHIFT)
}

/// 返回 `[start, end)` 覆盖的所有 4 MiB 块映射到的分片位图（跨 >=64 块时全置 1）。
#[inline]
fn touched_shard_mask(start: u64, end: u64) -> u64 {
    let last = end.saturating_sub(1).max(start);
    let c0 = start >> BUFFER_CHUNK_SHIFT;
    let c1 = last >> BUFFER_CHUNK_SHIFT;
    if c1.saturating_sub(c0) >= (BUFFER_SHARDS as u64 - 1) {
        return u64::MAX;
    }
    let mut mask = 0u64;
    let mut c = c0;
    while c <= c1 {
        mask |= 1u64 << chunk_shard(c);
        c += 1;
    }
    mask
}

#[inline]
fn bump_shard_epochs(mask: u64) {
    let mut m = mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        SHARD_EPOCH[s].0.fetch_add(1, Ordering::SeqCst);
    }
}

#[inline]
fn adjust_span_overlap(mask: u64, add: bool) {
    let mut m = mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        if add {
            SPAN_OVERLAP[s].0.fetch_add(1, Ordering::Release);
        } else {
            SPAN_OVERLAP[s].0.fetch_sub(1, Ordering::Release);
        }
    }
}

type BufferMap = BTreeMap<(u64, usize), Entry>;

/// 单 4 MiB 块内的标题缓冲按块哈希分片（95%+ 短命/常规缓冲仅触单分片锁）。
static BUFFERS_SHARDS: [std::sync::RwLock<BufferMap>; BUFFER_SHARDS] =
    [const { std::sync::RwLock::new(BTreeMap::new()) }; BUFFER_SHARDS];

/// 跨 4 MiB 块边界或 >4 MiB 的大缓冲单独存放，与 `BUFFERS_SHARDS` 互斥存储（零重复条目）。
static BUFFERS_SPAN: std::sync::RwLock<BufferMap> = std::sync::RwLock::new(BTreeMap::new());

/// 各分片当前被 `BUFFERS_SPAN` 条目覆盖的计数（0 时读路径直接跳过 `BUFFERS_SPAN` 锁）。
static SPAN_OVERLAP: [AlignedAtomicU32; BUFFER_SHARDS] =
    [const { AlignedAtomicU32::new(0) }; BUFFER_SHARDS];

/// 各分片缓冲结构变更代计数（`register`/`unregister`/`in_place_let_go` 递增，供 TLS `FOUND_SPANS` 校验）。
static SHARD_EPOCH: [AlignedAtomicU64; BUFFER_SHARDS] =
    [const { AlignedAtomicU64::new(1) }; BUFFER_SHARDS];

/// 跨 4 MiB 块大缓冲表 `BUFFERS_SPAN` 变更代计数（`register`/`unregister`/`in_place_let_go` 递增）。
static BUFFERS_SPAN_EPOCH: AlignedAtomicU64 = AlignedAtomicU64::new(1);

#[cfg(test)]
thread_local! {
    /// 仅单测使用：记录当前线程获取 `BUFFERS_SHARDS`/`BUFFERS_SPAN` 读锁的次数。
    static TEST_BUFFERS_R_ACQ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn buffer_shard_read(shard: usize) -> std::sync::RwLockReadGuard<'static, BufferMap> {
    #[cfg(test)]
    TEST_BUFFERS_R_ACQ.with(|c| c.set(c.get().wrapping_add(1)));
    crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_BUFFERS_R, &BUFFERS_SHARDS[shard])
}

fn buffer_shard_write(shard: usize) -> std::sync::RwLockWriteGuard<'static, BufferMap> {
    crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_BUFFERS_W, &BUFFERS_SHARDS[shard])
}

fn buffers_span_read() -> std::sync::RwLockReadGuard<'static, BufferMap> {
    #[cfg(test)]
    TEST_BUFFERS_R_ACQ.with(|c| c.set(c.get().wrapping_add(1)));
    crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_BUFFERS_R, &BUFFERS_SPAN)
}

fn buffers_span_write() -> std::sync::RwLockWriteGuard<'static, BufferMap> {
    crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_BUFFERS_W, &BUFFERS_SPAN)
}

/// 逐片只读遍历全部标题缓冲（先 64 分片再跨块表，永不嵌套两锁，零重复条目）。
fn for_each_buffer_map_read(mut f: impl FnMut(&BufferMap)) {
    for shard in &BUFFERS_SHARDS {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        f(&map);
    }
    let span = BUFFERS_SPAN.read().unwrap_or_else(|e| e.into_inner());
    f(&span);
}

/// 32 槽 MRU 线程局部缓冲/窗口区间缓存容量（每槽 48 B，总计 1.5 KiB 常驻 L1d）。
const FOUND_SPAN_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum FoundKind {
    Empty = 0,
    /// 跨 4 MiB 块或 >4 MiB 的 `BUFFERS_SPAN` 缓冲（仅服务 `!single_chunk`，绝不遮挡单块内层缓冲）。
    SpanMultiOnly = 1,
    /// 单 4 MiB 块内已注册缓冲（已按邻居边界裁剪至安全子区间，同时服务 `find`/`peek`）。
    SingleChunkBuffer = 2,
    /// 单 4 MiB 块内无已注册缓冲覆盖的 `LOOSE` 窗口（仅服务 `find`/`find_any`，绝不服务 `peek`）。
    SingleChunkLoose = 3,
}

#[derive(Clone)]
struct FoundSpan {
    /// 已排除相邻与内层缓冲的安全覆盖区间 `[safe_lo, safe_hi)`；
    /// `exact_loose == true` 时存放精确查询区间 `[address, end)`。
    safe_lo: u64,
    safe_hi: u64,
    /// `SingleChunkBuffer`/`SingleChunkLoose` 对应的 `SHARD_EPOCH[shard]`；`SpanMultiOnly` 为 0。
    buf_epoch: u64,
    /// `SpanMultiOnly` 或 `SPAN_OVERLAP > 0` 单块缓冲存放 `BUFFERS_SPAN_EPOCH`（0 表示不依赖跨块表）；
    /// `SingleChunkLoose` 复用该字段存放 `LOOSE_EPOCH[shard]`。
    aux_epoch: u64,
    shadow: std::sync::Weak<Shadow>,
    kind: FoundKind,
    shard: u8,
    /// `SingleChunkLoose` 在 `fine()` 或跨边界回退下退化为精确 `(address, end, any)` 匹配。
    exact_loose: bool,
    /// `exact_loose == true` 时的 `any` 标志。
    loose_any: bool,
}

impl FoundSpan {
    const fn empty() -> Self {
        Self {
            safe_lo: 0,
            safe_hi: 0,
            buf_epoch: 0,
            aux_epoch: 0,
            shadow: std::sync::Weak::new(),
            kind: FoundKind::Empty,
            shard: 0,
            exact_loose: false,
            loose_any: false,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.kind = FoundKind::Empty;
        self.shadow = std::sync::Weak::new();
    }

    #[inline]
    fn span_multi(safe_lo: u64, safe_hi: u64, span_epoch: u64, shadow: &Arc<Shadow>) -> Self {
        Self {
            safe_lo,
            safe_hi,
            buf_epoch: 0,
            aux_epoch: span_epoch,
            shadow: Arc::downgrade(shadow),
            kind: FoundKind::SpanMultiOnly,
            shard: 0,
            exact_loose: false,
            loose_any: false,
        }
    }

    #[inline]
    fn single_buffer(
        safe_lo: u64,
        safe_hi: u64,
        shard: usize,
        buf_epoch: u64,
        span_epoch: u64,
        shadow: &Arc<Shadow>,
    ) -> Self {
        Self {
            safe_lo,
            safe_hi,
            buf_epoch,
            aux_epoch: span_epoch,
            shadow: Arc::downgrade(shadow),
            kind: FoundKind::SingleChunkBuffer,
            shard: shard as u8,
            exact_loose: false,
            loose_any: false,
        }
    }

    #[inline]
    fn single_loose_span(
        safe_lo: u64,
        safe_hi: u64,
        shard: usize,
        buf_epoch: u64,
        loose_epoch: u64,
        shadow: &Arc<Shadow>,
    ) -> Self {
        Self {
            safe_lo,
            safe_hi,
            buf_epoch,
            aux_epoch: loose_epoch,
            shadow: Arc::downgrade(shadow),
            kind: FoundKind::SingleChunkLoose,
            shard: shard as u8,
            exact_loose: false,
            loose_any: false,
        }
    }

    #[inline]
    fn single_loose_exact(
        address: u64,
        end: u64,
        any: bool,
        shard: usize,
        buf_epoch: u64,
        loose_epoch: u64,
        shadow: &Arc<Shadow>,
    ) -> Self {
        Self {
            safe_lo: address,
            safe_hi: end,
            buf_epoch,
            aux_epoch: loose_epoch,
            shadow: Arc::downgrade(shadow),
            kind: FoundKind::SingleChunkLoose,
            shard: shard as u8,
            exact_loose: true,
            loose_any: any,
        }
    }
}

struct FoundSpanCache {
    entries: [FoundSpan; FOUND_SPAN_SLOTS],
}

impl FoundSpanCache {
    const fn new() -> Self {
        Self {
            entries: [const { FoundSpan::empty() }; FOUND_SPAN_SLOTS],
        }
    }
}

thread_local! {
    /// 32 槽 MRU 线程局部区间缓存：同时覆盖单块/跨块 `BUFFERS` 与单块 `LOOSE` 命中，
    /// 经由分片 `SHARD_EPOCH` / `BUFFERS_SPAN_EPOCH` / `LOOSE_EPOCH` 与 `Weak::upgrade` 保证失效安全；
    /// 仅对 `LOOSE` 命中保留 Dekker `fence(SeqCst)`，常规 `BUFFERS` 命中免 `MFENCE`。
    static FOUND_SPANS: std::cell::RefCell<FoundSpanCache> =
        const { std::cell::RefCell::new(FoundSpanCache::new()) };
}

#[cfg(test)]
fn clear_found_spans() {
    FOUND_SPANS.with(|cell| {
        let mut cache = cell.borrow_mut();
        for e in &mut cache.entries {
            e.clear();
        }
    });
}

/// Whether [`FOUND_SPANS`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

/// 在本线程 32 槽 MRU 区间缓存中查询覆盖 `[address, end)` 的缓冲或窗口副本；
/// `buffers_only == true` 时仅匹配已注册缓冲（供 `peek` 使用，绝不返回 `LOOSE`）。
fn found_span(
    address: u64,
    len: u64,
    end: u64,
    any: bool,
    single_chunk: bool,
    buffers_only: bool,
) -> Option<Arc<Shadow>> {
    let shard = if single_chunk {
        chunk_shard(address >> BUFFER_CHUNK_SHIFT)
    } else {
        0
    };
    let buf_epoch = if single_chunk {
        SHARD_EPOCH[shard].0.load(Ordering::Acquire)
    } else {
        0
    };
    let mut cached_span_epoch = (!single_chunk)
        .then(|| BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire));
    let mut cached_loose_epoch: Option<u64> = None;

    let (shadow, is_loose, loose_ep) = FOUND_SPANS.with(|cell| {
        let mut cache = cell.borrow_mut();
        for i in 0..FOUND_SPAN_SLOTS {
            let e = &mut cache.entries[i];
            match e.kind {
                FoundKind::Empty => continue,
                FoundKind::SpanMultiOnly => {
                    if single_chunk {
                        continue;
                    }
                    let span_ep = *cached_span_epoch
                        .get_or_insert_with(|| BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire));
                    if e.aux_epoch != span_ep {
                        e.clear();
                        continue;
                    }
                    if address < e.safe_lo || end > e.safe_hi {
                        continue;
                    }
                    if let Some(shadow) = e.shadow.upgrade()
                        && !shadow.is_invalidated()
                    {
                        if i > 0 {
                            cache.entries[..=i].rotate_right(1);
                        }
                        return Some((shadow, false, 0));
                    }
                    e.clear();
                }
                FoundKind::SingleChunkBuffer => {
                    if !single_chunk || usize::from(e.shard) != shard {
                        continue;
                    }
                    if e.buf_epoch != buf_epoch {
                        e.clear();
                        continue;
                    }
                    if e.aux_epoch != 0 {
                        let span_ep = *cached_span_epoch
                            .get_or_insert_with(|| BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire));
                        if e.aux_epoch != span_ep {
                            e.clear();
                            continue;
                        }
                    }
                    if address < e.safe_lo || end > e.safe_hi {
                        continue;
                    }
                    if let Some(shadow) = e.shadow.upgrade()
                        && !shadow.is_invalidated()
                    {
                        if i > 0 {
                            cache.entries[..=i].rotate_right(1);
                        }
                        return Some((shadow, false, 0));
                    }
                    e.clear();
                }
                FoundKind::SingleChunkLoose => {
                    if buffers_only || !single_chunk || usize::from(e.shard) != shard {
                        continue;
                    }
                    if e.buf_epoch != buf_epoch {
                        e.clear();
                        continue;
                    }
                    let loose_ep = *cached_loose_epoch
                        .get_or_insert_with(|| LOOSE_EPOCH[shard].0.load(Ordering::Acquire));
                    if e.aux_epoch != loose_ep {
                        e.clear();
                        continue;
                    }
                    let range_ok = if e.exact_loose {
                        e.safe_lo == address && e.safe_hi == end && e.loose_any == any
                    } else {
                        address >= e.safe_lo && end <= e.safe_hi
                    };
                    if !range_ok {
                        continue;
                    }
                    if let Some(shadow) = e.shadow.upgrade()
                        && !shadow.is_invalidated()
                    {
                        if i > 0 {
                            cache.entries[..=i].rotate_right(1);
                        }
                        return Some((shadow, true, loose_ep));
                    }
                    e.clear();
                }
            }
        }
        None
    })?;

    if is_loose {
        // 仅 `LOOSE` 窗口保留 Dekker `SeqCst` 屏障复核，与 `let_go_idle` 的 `strong_count == 1`
        // 驱逐协议配对；常规 `BUFFERS` 命中不再支付无意义的 `MFENCE`。
        std::sync::atomic::fence(Ordering::SeqCst);
        if SHARD_EPOCH[shard].0.load(Ordering::Acquire) != buf_epoch
            || LOOSE_EPOCH[shard].0.load(Ordering::Acquire) != loose_ep
        {
            return None;
        }
        note_loose(&shadow, address, end, len <= 1);
    }
    Some(shadow)
}

/// 将单块/跨块 `BUFFERS` 或 `LOOSE` 安全区间写入本线程 32 槽 MRU 缓存并推至槽 0。
fn remember_span(item: FoundSpan) {
    FOUND_SPANS.with(|cell| {
        let mut cache = cell.borrow_mut();
        let mut first_empty = None;
        let mut target = None;
        for (i, e) in cache.entries.iter().enumerate() {
            if e.kind == FoundKind::Empty {
                if first_empty.is_none() {
                    first_empty = Some(i);
                }
                continue;
            }
            if e.kind == item.kind
                && e.shard == item.shard
                && e.safe_lo == item.safe_lo
                && e.safe_hi == item.safe_hi
                && e.exact_loose == item.exact_loose
                && (!e.exact_loose || e.loose_any == item.loose_any)
            {
                target = Some(i);
                break;
            }
        }
        let slot = target.or(first_empty).unwrap_or(FOUND_SPAN_SLOTS - 1);
        cache.entries[slot] = item;
        if slot > 0 {
            cache.entries[..=slot].rotate_right(1);
        }
    });
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let end = start.saturating_add(len);
    let entry = Entry { end, shadow: None };
    let replaced = if is_single_chunk(start, end) {
        let shard = chunk_shard(start >> BUFFER_CHUNK_SHIFT);
        let mut map = buffer_shard_write(shard);
        let old = map.insert((start, resource), entry);
        if let Some(sh) = old.as_ref().and_then(|o| o.shadow.as_ref()) {
            sh.invalidate();
        }
        SHARD_EPOCH[shard].0.fetch_add(1, Ordering::SeqCst);
        old
    } else {
        let new_mask = touched_shard_mask(start, end);
        let mut map = buffers_span_write();
        let old = map.insert((start, resource), entry);
        if let Some(sh) = old.as_ref().and_then(|o| o.shadow.as_ref()) {
            sh.invalidate();
        }
        if let Some(old_m) = old.as_ref().map(|o| touched_shard_mask(start, o.end)) {
            adjust_span_overlap(old_m, false);
            adjust_span_overlap(new_mask, true);
            BUFFERS_SPAN_EPOCH.0.fetch_add(1, Ordering::SeqCst);
            bump_shard_epochs(old_m | new_mask);
        } else {
            adjust_span_overlap(new_mask, true);
            BUFFERS_SPAN_EPOCH.0.fetch_add(1, Ordering::SeqCst);
            bump_shard_epochs(new_mask);
        }
        old
    };
    drop(replaced);
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let shard = chunk_shard(start >> BUFFER_CHUNK_SHIFT);
    let removed = {
        let mut map = buffer_shard_write(shard);
        let old = map.remove(&(start, resource));
        if let Some(o) = &old {
            if let Some(sh) = &o.shadow {
                sh.invalidate();
            }
            SHARD_EPOCH[shard].0.fetch_add(1, Ordering::SeqCst);
        }
        old
    };
    if removed.is_some() {
        drop(removed);
        return;
    }
    let removed_span = {
        let mut map = buffers_span_write();
        let old = map.remove(&(start, resource));
        if let Some(o) = &old {
            if let Some(sh) = &o.shadow {
                sh.invalidate();
            }
            let mask = touched_shard_mask(start, o.end);
            adjust_span_overlap(mask, false);
            BUFFERS_SPAN_EPOCH.0.fetch_add(1, Ordering::SeqCst);
            bump_shard_epochs(mask);
        }
        old
    };
    drop(removed_span);
}

/// 单表范围查找结果：携带已排除邻近缓冲遮挡的安全子区间 `[safe_lo, safe_hi)` 或空隙 `[empty_lo, empty_hi)`。
enum MapLookup<T> {
    Hit {
        key: (u64, usize),
        end: u64,
        shadow: Option<T>,
        safe_lo: u64,
        safe_hi: u64,
    },
    Miss {
        empty_lo: u64,
        empty_hi: u64,
    },
}

/// 单块查询合并 `BUFFERS_SHARDS` 与 `BUFFERS_SPAN` 后的最终命中与安全子区间。
enum CombinedSingleChunk<T> {
    Hit {
        in_span: bool,
        key: (u64, usize),
        entry_end: u64,
        shadow: Option<T>,
        safe_lo: u64,
        safe_hi: u64,
    },
    Miss {
        empty_lo: u64,
        empty_hi: u64,
    },
}

/// 在单表内查找覆盖 `[address, end)` 的最内层（键 `(start, resource)` 最大）条目，
/// 并同步计算无其他更内层/相邻条目遮挡的安全子区间 `[safe_lo, safe_hi)`。
#[inline]
fn find_best_in_map_with_bounds<T: Clone>(
    map: &BTreeMap<(u64, usize), BufferEntry<T>>,
    address: u64,
    end: u64,
    min_start: u64,
) -> MapLookup<T> {
    let next_start = map
        .range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
        .next()
        .map_or(u64::MAX, |(nk, _)| nk.0);
    let mut max_skipped_end = min_start;
    let mut visited = 0usize;
    for (&k, e) in map.range(..=(address, usize::MAX)).rev() {
        if k.0 < min_start {
            break;
        }
        visited += 1;
        if e.end >= end {
            return MapLookup::Hit {
                key: k,
                end: e.end,
                shadow: e.shadow.clone(),
                safe_lo: k.0.max(max_skipped_end),
                safe_hi: e.end.min(next_start),
            };
        }
        if e.end > max_skipped_end {
            max_skipped_end = e.end;
        }
        if visited == 64 {
            // 触及 64 条扫描上限，保守返回不可缓存空区间，避免漏判更外层缓冲。
            return MapLookup::Miss { empty_lo: u64::MAX, empty_hi: 0 };
        }
    }
    MapLookup::Miss { empty_lo: max_skipped_end, empty_hi: next_start }
}

/// 合并单块分片与跨块表的查找结果，并将安全子区间裁剪到 `[chunk_start, chunk_end)` 内。
#[inline]
fn combine_single_chunk<T>(
    small: MapLookup<T>,
    span: MapLookup<T>,
    chunk_start: u64,
    chunk_end: u64,
) -> CombinedSingleChunk<T> {
    match (small, span) {
        (
            MapLookup::Hit { key: ka, end: ea, shadow: sa, safe_lo: la, safe_hi: ha },
            MapLookup::Hit { key: kb, end: eb, shadow: sb, safe_lo: lb, safe_hi: hb },
        ) => {
            let safe_lo = la.max(lb).max(chunk_start);
            let safe_hi = ha.min(hb).min(chunk_end);
            if ka >= kb {
                CombinedSingleChunk::Hit {
                    in_span: false,
                    key: ka,
                    entry_end: ea,
                    shadow: sa,
                    safe_lo,
                    safe_hi,
                }
            } else {
                CombinedSingleChunk::Hit {
                    in_span: true,
                    key: kb,
                    entry_end: eb,
                    shadow: sb,
                    safe_lo,
                    safe_hi,
                }
            }
        }
        (
            MapLookup::Hit { key, end: entry_end, shadow, safe_lo, safe_hi },
            MapLookup::Miss { empty_lo, empty_hi },
        ) => CombinedSingleChunk::Hit {
            in_span: false,
            key,
            entry_end,
            shadow,
            safe_lo: safe_lo.max(empty_lo).max(chunk_start),
            safe_hi: safe_hi.min(empty_hi).min(chunk_end),
        },
        (
            MapLookup::Miss { empty_lo, empty_hi },
            MapLookup::Hit { key, end: entry_end, shadow, safe_lo, safe_hi },
        ) => CombinedSingleChunk::Hit {
            in_span: true,
            key,
            entry_end,
            shadow,
            safe_lo: safe_lo.max(empty_lo).max(chunk_start),
            safe_hi: safe_hi.min(empty_hi).min(chunk_end),
        },
        (
            MapLookup::Miss { empty_lo: la, empty_hi: ha },
            MapLookup::Miss { empty_lo: lb, empty_hi: hb },
        ) => CombinedSingleChunk::Miss {
            empty_lo: la.max(lb).max(chunk_start),
            empty_hi: ha.min(hb).min(chunk_end),
        },
    }
}

/// 在单表内查找覆盖 `[address, end)` 的最内层（键 `(start, resource)` 最大）条目。
#[inline]
fn find_best_in_map(
    map: &BufferMap,
    address: u64,
    end: u64,
) -> Option<((u64, usize), u64, Option<Arc<Shadow>>)> {
    match find_best_in_map_with_bounds(map, address, end, 0) {
        MapLookup::Hit { key, end, shadow, .. } => Some((key, end, shadow)),
        MapLookup::Miss { .. } => None,
    }
}

/// 在不嵌套锁的前提下查询覆盖 `[address, end)` 的最内层已注册缓冲。
fn query_buffer_entry(address: u64, end: u64) -> Option<((u64, usize), u64, Option<Arc<Shadow>>)> {
    if !is_single_chunk(address, end) {
        let map = buffers_span_read();
        return find_best_in_map(&map, address, end);
    }
    let shard = chunk_shard(address >> BUFFER_CHUNK_SHIFT);
    let cand_small = {
        let map = buffer_shard_read(shard);
        find_best_in_map(&map, address, end)
    };
    let cand_span = if SPAN_OVERLAP[shard].0.load(Ordering::Acquire) > 0 {
        let map = buffers_span_read();
        find_best_in_map(&map, address, end)
    } else {
        None
    };
    match (cand_small, cand_span) {
        (Some(a), Some(b)) => Some(if a.0 >= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(1)?;
    query_buffer_entry(address, end).map(|(k, e_end, _)| (k.0, e_end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    let mut bumped_in_place = false;
    // 逐片清理 `LOOSE_SHARDS`（单锁粒度，永不嵌套）。
    for (shard_idx, shard) in LOOSE_SHARDS.iter().enumerate() {
        let mut map = crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_LOOSE_W, shard);
        if map.is_empty() {
            continue;
        }
        let keys: Vec<(u64, u64)> = map
            .range(..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0.saturating_add(key.1) > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            for key in keys {
                if let Some(shadow) = map.remove(&key) {
                    shadow.invalidate();
                    gone.push(shadow);
                }
            }
            LOOSE_EPOCH[shard_idx].0.fetch_add(1, Ordering::SeqCst);
        }
    }
    // 仅清理与 `[at, end)` 重叠的 `BUFFERS_SHARDS` 分片。
    let mut mask = touched_shard_mask(at, end);
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut map = buffer_shard_write(s);
        let mut cleared = false;
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at
                && entry.shadow.as_ref().is_some_and(|sh| sh.place.is_some())
                && let Some(shadow) = entry.shadow.take()
            {
                shadow.invalidate();
                gone.push(shadow);
                cleared = true;
            }
        }
        if cleared {
            SHARD_EPOCH[s].0.fetch_add(1, Ordering::SeqCst);
        }
        if cleared || IN_PLACE_MAKING.load(Ordering::SeqCst) > 0 {
            IN_PLACE_EPOCH.fetch_add(1, Ordering::SeqCst);
            bumped_in_place = true;
        }
    }
    // 清理跨块表 `BUFFERS_SPAN`。
    {
        let mut map = buffers_span_write();
        let mut cleared_mask = 0u64;
        for (key, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at
                && entry.shadow.as_ref().is_some_and(|sh| sh.place.is_some())
                && let Some(shadow) = entry.shadow.take()
            {
                shadow.invalidate();
                gone.push(shadow);
                cleared_mask |= touched_shard_mask(key.0, entry.end);
            }
        }
        if cleared_mask != 0 {
            BUFFERS_SPAN_EPOCH.0.fetch_add(1, Ordering::SeqCst);
            bump_shard_epochs(cleared_mask);
        }
        if cleared_mask != 0 || IN_PLACE_MAKING.load(Ordering::SeqCst) > 0 {
            IN_PLACE_EPOCH.fetch_add(1, Ordering::SeqCst);
            bumped_in_place = true;
        }
    }
    if !gone.is_empty() && !bumped_in_place {
        IN_PLACE_EPOCH.fetch_add(1, Ordering::SeqCst);
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = Vec::new();
    for_each_buffer_map_read(|map| {
        spans.extend(map.iter().map(|(key, entry)| (key.0, entry.end - key.0, false)));
    });
    for_each_loose_shard_read(|loose| {
        spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    });
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let single_chunk = is_single_chunk(address, end);
    let quick = quick_find();
    if quick
        && let Some(shadow) = found_span(address, len, end, false, single_chunk, true)
    {
        return Some(shadow);
    }
    if !single_chunk {
        let span_epoch = BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst);
        let hit = {
            let map = buffers_span_read();
            find_best_in_map_with_bounds(&map, address, end, 0)
        };
        if let MapLookup::Hit { shadow: Some(shadow), safe_lo, safe_hi, .. } = hit {
            if quick
                && safe_lo <= address
                && end <= safe_hi
                && BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst) == span_epoch
            {
                remember_span(FoundSpan::span_multi(safe_lo, safe_hi, span_epoch, &shadow));
            }
            return Some(shadow);
        }
        return None;
    }
    let shard = chunk_shard(address >> BUFFER_CHUNK_SHIFT);
    let chunk_start = address & !((1u64 << BUFFER_CHUNK_SHIFT) - 1);
    let chunk_end = chunk_start.saturating_add(1u64 << BUFFER_CHUNK_SHIFT);
    let buf_epoch = SHARD_EPOCH[shard].0.load(Ordering::SeqCst);
    let span_epoch = BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst);
    let cand_small = {
        let map = buffer_shard_read(shard);
        find_best_in_map_with_bounds(&map, address, end, chunk_start)
    };
    let has_span = SPAN_OVERLAP[shard].0.load(Ordering::Acquire) > 0;
    let cand_span = if has_span {
        let map = buffers_span_read();
        find_best_in_map_with_bounds(&map, address, end, 0)
    } else {
        MapLookup::Miss { empty_lo: 0, empty_hi: u64::MAX }
    };
    if let CombinedSingleChunk::Hit { shadow: Some(shadow), safe_lo, safe_hi, .. } =
        combine_single_chunk(cand_small, cand_span, chunk_start, chunk_end)
    {
        if quick
            && safe_lo <= address
            && end <= safe_hi
            && SHARD_EPOCH[shard].0.load(Ordering::SeqCst) == buf_epoch
            && (!has_span || BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst) == span_epoch)
        {
            let aux_span_epoch = if has_span { span_epoch } else { 0 };
            remember_span(FoundSpan::single_buffer(
                safe_lo,
                safe_hi,
                shard,
                buf_epoch,
                aux_span_epoch,
                &shadow,
            ));
        }
        return Some(shadow);
    }
    None
}

enum LookupStep<T> {
    /// 已命中或通过双检插入成功提交最终项。
    Ready(T),
    /// 映射中不存在覆盖 `[address, end)` 的已注册缓冲，回退至 `loose`。
    NotInBuffers,
    /// 锁外分配失败且无并发已建成项可复用。
    MakeFailed,
}

/// 在 `table` 中查找覆盖 `[address, end)` 的缓冲项，并在命中/提交时通过 `on_hit`
/// 回传无邻居遮挡的安全子区间 `[safe_lo, safe_hi)`；若尚未创建副本，则释放读锁后
/// 在锁外执行 `make(start, len)` 分配，再加写锁做 double-check 提交：
/// - 已被其他线程抢先写入时沿用已有项，并在释放写锁后再释放本地临时分配；
/// - 期间条目被移除、`end` 变化，或 `is_placed` 为真且 `in_place_epoch` 已推进时，
///   放弃临时分配并在释放写锁后重试（最多 3 轮）。
#[allow(clippy::too_many_arguments)]
fn lookup_or_make_buffer_bounded<'a, T, R, W, M, P, C, F>(
    table: &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    address: u64,
    end: u64,
    read_lock: R,
    write_lock: W,
    in_place_epoch: &AtomicU64,
    mut make: M,
    mut is_placed: P,
    mut on_commit: C,
    mut on_hit: F,
) -> LookupStep<T>
where
    T: Clone,
    R: Fn(
        &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    ) -> std::sync::RwLockReadGuard<'a, BTreeMap<(u64, usize), BufferEntry<T>>>,
    W: Fn(
        &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    ) -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), BufferEntry<T>>>,
    M: FnMut(u64, u64) -> Option<T>,
    P: FnMut(&T) -> bool,
    C: FnMut(&T),
    F: FnMut(&T, u64, u64),
{
    for _ in 0..3 {
        let (key, entry_end, safe_lo, safe_hi) = {
            let map = read_lock(table);
            match find_best_in_map_with_bounds(&map, address, end, 0) {
                // 绝大多数调用直接命中读锁快径。
                MapLookup::Hit { shadow: Some(shadow), safe_lo, safe_hi, .. } => {
                    on_hit(&shadow, safe_lo, safe_hi);
                    return LookupStep::Ready(shadow);
                }
                MapLookup::Hit { key, end: entry_end, shadow: None, safe_lo, safe_hi } => {
                    (key, entry_end, safe_lo, safe_hi)
                }
                MapLookup::Miss { .. } => return LookupStep::NotInBuffers,
            }
        };
        // 读锁已释放：在锁外分配 host/card/in-place 缓冲，避免持 `BUFFERS.write()` 阻塞所有线程。
        let _making = std::ptr::eq(in_place_epoch, &IN_PLACE_EPOCH).then(InPlaceMakingGuard::enter);
        let epoch_before = in_place_epoch.load(Ordering::SeqCst);
        let buf_len = entry_end - key.0;
        let Some(made) = make(key.0, buf_len) else {
            // 若因临近上限分配失败，补读一次以复用可能已被并发线程建成的副本。
            let map = read_lock(table);
            if let Some(entry) = map.get(&key)
                && entry.end == entry_end
                && let Some(theirs) = &entry.shadow
            {
                on_hit(theirs, safe_lo, safe_hi);
                return LookupStep::Ready(theirs.clone());
            }
            return LookupStep::MakeFailed;
        };
        let placed = is_placed(&made);
        let mut made = Some(made);
        let outcome = {
            let mut map = write_lock(table);
            match map.get_mut(&key) {
                Some(entry) if entry.end == entry_end => {
                    if let Some(theirs) = &entry.shadow {
                        // 其他线程已抢先提交：保留已有项（维持 `card_owned`/`PICKED_WRITES` 状态一致）。
                        on_hit(theirs, safe_lo, safe_hi);
                        Some(theirs.clone())
                    } else if placed && in_place_epoch.load(Ordering::Acquire) != epoch_before {
                        // 期间发生过 `in_place_let_go`：放弃本次 in-place 映射并在锁外释放后重试。
                        None
                    } else {
                        let chosen = made.take().expect("newly created buffer shadow");
                        on_commit(&chosen);
                        entry.shadow = Some(chosen.clone());
                        on_hit(&chosen, safe_lo, safe_hi);
                        Some(chosen)
                    }
                }
                // 条目已被 `unregister` 或以不同长度重建：放弃本次临时分配并在锁外释放后重试。
                _ => None,
            }
        };
        // 写锁已释放：先解除并发创建标记，再在锁外释放未胜出或作废的临时副本。
        drop(_making);
        drop(made);
        if let Some(shadow) = outcome {
            return LookupStep::Ready(shadow);
        }
    }
    LookupStep::NotInBuffers
}

/// 兼容既有单测的无界签名的透传包装。
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn lookup_or_make_buffer<'a, T, R, W, M, P, C, F>(
    table: &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    address: u64,
    end: u64,
    read_lock: R,
    write_lock: W,
    in_place_epoch: &AtomicU64,
    make: M,
    is_placed: P,
    on_commit: C,
    mut on_hit: F,
) -> LookupStep<T>
where
    T: Clone,
    R: Fn(
        &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    ) -> std::sync::RwLockReadGuard<'a, BTreeMap<(u64, usize), BufferEntry<T>>>,
    W: Fn(
        &'a std::sync::RwLock<BTreeMap<(u64, usize), BufferEntry<T>>>,
    ) -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), BufferEntry<T>>>,
    M: FnMut(u64, u64) -> Option<T>,
    P: FnMut(&T) -> bool,
    C: FnMut(&T),
    F: FnMut(&T),
{
    lookup_or_make_buffer_bounded(
        table,
        address,
        end,
        read_lock,
        write_lock,
        in_place_epoch,
        make,
        is_placed,
        on_commit,
        |shadow, _, _| on_hit(shadow),
    )
}

/// 在不持有 `BUFFERS` 锁的前提下，为标题缓冲 `[start, start + len)` 分配 host/card/in-place 副本。
/// 注意：不在此处调用 `register_carded`，改由双检胜出提交前统一登记，避免并发落败的临时副本污染 `CARDED`。
fn make_buffer_shadow(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not.
    if let Some(placed) = crate::port::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    if !big && let Some(placed) = crate::inplace::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    // Try placing big title buffers directly into local VRAM first when
    // `VICTORY_SEND_OWN` allows plain host-heap CPU backing: avoids
    // allocating a duplicate WDDM `NON_LOCAL` shared buffer and eliminates
    // 64 KiB padding on thousands of small card buffers.
    let (buffer, data, card, shared_alloc) = if card_cpu_heap_ok()
        && let Some(on_card) = card_for(size)
    {
        crate::host::name(&on_card.buffer, || format!("title buffer {start:#x}+{len:#x} on the card"));
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            "a buffer's host copy is in the card's memory"
        );
        let alloc_len = (len as usize).max(64).next_multiple_of(64);
        let mut cpu = vec![0u8; alloc_len].into_boxed_slice();
        let data = cpu.as_mut_ptr();
        let card = Card {
            cpu: CardCpu::Cpu(cpu),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size,
            counted_bytes: on_card.counted_bytes,
            by_address_bytes: 0,
            cpu_shared_alloc: 0,
            uav_alloc: on_card.uav_alloc,
            card_shared_alloc: on_card.card_shared_alloc,
        };
        (on_card.buffer, data, Some(card), 0)
    } else {
        let (buffer, data, alloc_size) = host()?.take_shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card.buffer, || format!("title buffer {start:#x}+{len:#x} on the card"));
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    cpu: CardCpu::Gpu(buffer),
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    size,
                    counted_bytes: on_card.counted_bytes,
                    by_address_bytes: 0,
                    cpu_shared_alloc: alloc_size,
                    uav_alloc: on_card.uav_alloc,
                    card_shared_alloc: on_card.card_shared_alloc,
                };
                (on_card.buffer, data, Some(card), 0)
            }
            None => (buffer, data, None, alloc_size),
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    shadow.shared_alloc_size = shared_alloc;
    Some(Arc::new(shadow))
}

/// 在分片 `BUFFERS_SHARDS` 与跨块 `BUFFERS_SPAN` 中执行最内层缓冲查找与锁外创建提交。
/// 返回 `Ok(LookupStep)` 或 `Err((buf_epoch, empty_lo, empty_hi))`（单块查询无匹配时附带分片代数与缓冲空隙供 `LOOSE` 缓存）。
fn lookup_in_buffers(
    address: u64,
    end: u64,
    quick: bool,
    single_chunk: bool,
) -> Result<LookupStep<Arc<Shadow>>, (u64, u64, u64)> {
    if !single_chunk {
        let span_ep0 = BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst);
        let mut hit_bounds: Option<(u64, u64)> = None;
        let step = lookup_or_make_buffer_bounded(
            &BUFFERS_SPAN,
            address,
            end,
            |_| buffers_span_read(),
            |_| buffers_span_write(),
            &IN_PLACE_EPOCH,
            make_buffer_shadow,
            |shadow| shadow.place.is_some(),
            |shadow| {
                if shadow.card.is_some() {
                    register_carded(shadow);
                }
            },
            |_, safe_lo, safe_hi| {
                hit_bounds = Some((safe_lo, safe_hi));
            },
        );
        if quick
            && let LookupStep::Ready(ref shadow) = step
            && let Some((safe_lo, safe_hi)) = hit_bounds
            && safe_lo <= address
            && end <= safe_hi
            && BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst) == span_ep0
        {
            remember_span(FoundSpan::span_multi(safe_lo, safe_hi, span_ep0, shadow));
        }
        return Ok(step);
    }
    let shard = chunk_shard(address >> BUFFER_CHUNK_SHIFT);
    let chunk_start = address & !((1u64 << BUFFER_CHUNK_SHIFT) - 1);
    let chunk_end = chunk_start.saturating_add(1u64 << BUFFER_CHUNK_SHIFT);
    for _ in 0..3 {
        let buf_epoch = SHARD_EPOCH[shard].0.load(Ordering::SeqCst);
        let span_epoch = BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst);
        let cand_small = {
            let map = buffer_shard_read(shard);
            find_best_in_map_with_bounds(&map, address, end, chunk_start)
        };
        let has_span = SPAN_OVERLAP[shard].0.load(Ordering::Acquire) > 0;
        let cand_span = if has_span {
            let map = buffers_span_read();
            find_best_in_map_with_bounds(&map, address, end, 0)
        } else {
            MapLookup::Miss { empty_lo: 0, empty_hi: u64::MAX }
        };
        let (in_span, key, entry_end, existing, safe_lo, safe_hi) =
            match combine_single_chunk(cand_small, cand_span, chunk_start, chunk_end) {
                CombinedSingleChunk::Hit {
                    in_span,
                    key,
                    entry_end,
                    shadow: existing,
                    safe_lo,
                    safe_hi,
                } => (in_span, key, entry_end, existing, safe_lo, safe_hi),
                CombinedSingleChunk::Miss { empty_lo, empty_hi } => {
                    if SHARD_EPOCH[shard].0.load(Ordering::SeqCst) != buf_epoch {
                        continue;
                    }
                    let bounds = if !has_span
                        || BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst) == span_epoch
                    {
                        (empty_lo, empty_hi)
                    } else {
                        (u64::MAX, 0)
                    };
                    return Err((buf_epoch, bounds.0, bounds.1));
                }
            };
        let aux_span_epoch = if has_span { span_epoch } else { 0 };
        let cache_if_fresh = |shadow: &Arc<Shadow>| {
            if quick
                && safe_lo <= address
                && end <= safe_hi
                && SHARD_EPOCH[shard].0.load(Ordering::SeqCst) == buf_epoch
                && (!has_span || BUFFERS_SPAN_EPOCH.0.load(Ordering::SeqCst) == span_epoch)
            {
                remember_span(FoundSpan::single_buffer(
                    safe_lo,
                    safe_hi,
                    shard,
                    buf_epoch,
                    aux_span_epoch,
                    shadow,
                ));
            }
        };
        if let Some(shadow) = existing {
            cache_if_fresh(&shadow);
            return Ok(LookupStep::Ready(shadow));
        }
        // 在无锁状态下创建副本，避免持写锁阻塞其他线程。
        let _making = InPlaceMakingGuard::enter();
        let ip_before = IN_PLACE_EPOCH.load(Ordering::SeqCst);
        let buf_len = entry_end - key.0;
        let Some(made) = make_buffer_shadow(key.0, buf_len) else {
            let map = if in_span { buffers_span_read() } else { buffer_shard_read(shard) };
            if let Some(entry) = map.get(&key)
                && entry.end == entry_end
                && let Some(theirs) = &entry.shadow
            {
                let res = theirs.clone();
                drop(map);
                cache_if_fresh(&res);
                return Ok(LookupStep::Ready(res));
            }
            return Ok(LookupStep::MakeFailed);
        };
        let placed = made.place.is_some();
        let mut made = Some(made);
        let outcome = {
            let mut map = if in_span { buffers_span_write() } else { buffer_shard_write(shard) };
            match map.get_mut(&key) {
                Some(entry) if entry.end == entry_end => {
                    if let Some(theirs) = &entry.shadow {
                        Some(theirs.clone())
                    } else if placed && IN_PLACE_EPOCH.load(Ordering::Acquire) != ip_before {
                        None
                    } else {
                        let chosen = made.take().expect("newly created buffer shadow");
                        if chosen.card.is_some() {
                            register_carded(&chosen);
                        }
                        entry.shadow = Some(chosen.clone());
                        Some(chosen)
                    }
                }
                _ => None,
            }
        };
        // 未胜出或失效的临时副本在写锁外析构。
        drop(_making);
        drop(made);
        if let Some(shadow) = outcome {
            cache_if_fresh(&shadow);
            return Ok(LookupStep::Ready(shadow));
        }
    }
    Err((SHARD_EPOCH[shard].0.load(Ordering::SeqCst), u64::MAX, 0))
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let single_chunk = is_single_chunk(address, end);
    let quick = quick_find();
    if quick
        && let Some(shadow) = found_span(address, len, end, any, single_chunk, false)
    {
        return Some(shadow);
    }
    match lookup_in_buffers(address, end, quick, single_chunk) {
        Ok(LookupStep::Ready(shadow)) => Some(shadow),
        Ok(LookupStep::MakeFailed) => None,
        Ok(LookupStep::NotInBuffers) => loose(address, end, len <= 1, any, false, 0, u64::MAX, 0),
        Err((buf_epoch, empty_lo, empty_hi)) => {
            loose(address, end, len <= 1, any, quick && single_chunk, buf_epoch, empty_lo, empty_hi)
        }
    }
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let mut keys: Vec<(u64, u64)> = Vec::new();
    for_each_loose_shard_read(|loose| {
        keys.extend(loose.keys().copied());
    });
    keys.sort_unstable();
    cover(keys.into_iter())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    query_buffer_entry(address, end).map(|(k, e_end, _)| (k.0, e_end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let lo = address.saturating_sub(most);
    let hi = address.saturating_add(len);
    let mut mask = touched_shard_mask(lo, hi);
    let mut check_span = false;
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if SPAN_OVERLAP[s].0.load(Ordering::Acquire) > 0 {
            check_span = true;
        }
        let map = buffer_shard_read(s);
        if map
            .range((lo, 0)..(hi, 0))
            .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
        {
            return true;
        }
    }
    if check_span {
        let map = buffers_span_read();
        if map
            .range((lo, 0)..(hi, 0))
            .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
        {
            return true;
        }
    }
    false
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let reserved = card_uav_expected_bytes(len);
    let room = host
        .video_memory()
        .is_none_or(|[budget, used, ..]| used + reserved < budget / 100 * 97);
    let try_on_card = || -> Option<(ID3D12Resource, u64, u64)> {
        if !room {
            return None;
        }
        if BY_ADDRESS_USED.fetch_add(reserved, Ordering::Relaxed) + reserved > most {
            BY_ADDRESS_USED.fetch_sub(reserved, Ordering::Relaxed);
            return None;
        }
        let Some((buffer, uav_alloc)) = host.take_card_uav_buffer(len) else {
            BY_ADDRESS_USED.fetch_sub(reserved, Ordering::Relaxed);
            return None;
        };
        let actual = card_uav_physical_bytes(len, uav_alloc);
        adjust_counter(&BY_ADDRESS_USED, reserved, actual);
        Some((buffer, uav_alloc, actual))
    };
    let (buffer, data, cpu, cpu_shared_alloc, uav_alloc, card_shared_alloc, counted_bytes, by_address_bytes) =
        if card_cpu_heap_ok() {
            let (buffer, uav_alloc, card_shared_alloc, counted_bytes, by_address_bytes) = match try_on_card() {
                Some((buffer, uav_alloc, actual)) => {
                    BY_ADDRESS_CARD_BYTES.fetch_add(actual, Ordering::Relaxed);
                    (buffer, uav_alloc, (0, 0), actual, actual)
                }
                None => {
                    let (b, d, alloc) = host.take_shared_buffer(len)?;
                    let counted = card_shared_physical_bytes(len, alloc);
                    (b, 0, (d as usize, alloc), counted, 0)
                }
            };
            let alloc_len = (len as usize).max(64).next_multiple_of(64);
            let mut heap = vec![0u8; alloc_len].into_boxed_slice();
            let data = heap.as_mut_ptr();
            (buffer, data, CardCpu::Cpu(heap), 0, uav_alloc, card_shared_alloc, counted_bytes, by_address_bytes)
        } else {
            let (staging, data, staging_alloc) = host.take_shared_buffer(len)?;
            let (buffer, uav_alloc, card_shared_alloc, counted_bytes, by_address_bytes) = match try_on_card() {
                Some((buffer, uav_alloc, actual)) => {
                    BY_ADDRESS_CARD_BYTES.fetch_add(actual, Ordering::Relaxed);
                    (buffer, uav_alloc, (0, 0), actual, actual)
                }
                None => {
                    let (b, d, alloc) = host.take_shared_buffer(len)?;
                    let counted = card_shared_physical_bytes(len, alloc);
                    (b, 0, (d as usize, alloc), counted, 0)
                }
            };
            crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
            (
                buffer,
                data,
                CardCpu::Gpu(staging),
                staging_alloc,
                uav_alloc,
                card_shared_alloc,
                counted_bytes,
                by_address_bytes,
            )
        };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(counted_bytes, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        cpu,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        size: len,
        counted_bytes,
        by_address_bytes,
        cpu_shared_alloc,
        uav_alloc,
        card_shared_alloc,
    });
    let shadow = Arc::new(shadow);
    register_carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, sharded by 4 MiB cell (`start >> 22`).
/// 无论 `!fine()` 还是 `fine()`，`loose()` 仅在 `address` 所属 4 MiB 单元内检索/插入窗口，
/// 故单次查询与写入严格命中单一分片。
static LOOSE_SHARDS: [std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>>; BUFFER_SHARDS] =
    [const { std::sync::RwLock::new(BTreeMap::new()) }; BUFFER_SHARDS];

/// 各 `LOOSE` 分片的驱逐/变更代计数（`let_go_idle`、`in_place_let_go`、`fine()` 插入时递增）。
static LOOSE_EPOCH: [AlignedAtomicU64; BUFFER_SHARDS] =
    [const { AlignedAtomicU64::new(1) }; BUFFER_SHARDS];

/// 逐片只读遍历全部 `LOOSE` 窗口（单锁粒度，零重复条目）。
fn for_each_loose_shard_read(mut f: impl FnMut(&BTreeMap<(u64, u64), Arc<Shadow>>)) {
    for shard in &LOOSE_SHARDS {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        f(&map);
    }
}

/// 非阻塞逐片尝试只读遍历全部 `LOOSE` 窗口，返回是否全部分片均无争用完成（供 5s 统计线程零阻塞读取）。
#[cfg(feature = "diagnostics")]
fn for_each_loose_shard_try_read(mut f: impl FnMut(&BTreeMap<(u64, u64), Arc<Shadow>>)) -> bool {
    let mut complete = true;
    for shard in &LOOSE_SHARDS {
        match shard.try_read() {
            Ok(map) => f(&map),
            Err(std::sync::TryLockError::Poisoned(e)) => f(&e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => complete = false,
        }
    }
    complete
}

/// 读取指定标题地址所在分片的缓冲/窗口失效代计数 `(exact_epoch, shard_epoch, loose_epoch)`，
/// 供跨帧描述符缓存（`ListViews` / `FreshTable` / `DirectSrvCache`）零锁校验缓冲视图是否仍有效。
/// 完整覆盖全部 5 条 `Shadow::invalidate()` 路径（`exact`/`register`/`unregister`/`in_place_let_go`/`let_go_idle`），
/// 同时保持移出全局 `IN_PLACE_EPOCH`，避免无关区域 `in_place_let_go` 引发全表伪失效。
#[inline]
pub(crate) fn buffer_epochs(address: u64) -> (u64, u64, u64) {
    let shard = chunk_shard(address >> BUFFER_CHUNK_SHIFT);
    (
        EXACT_EPOCH.0.load(Ordering::Acquire),
        SHARD_EPOCH[shard].0.load(Ordering::Acquire),
        LOOSE_EPOCH[shard].0.load(Ordering::Acquire),
    )
}

/// 记录窗口的活跃使用时间戳与访问边界（读优先原子更新，避免无变化时脏化共享缓存行）。
#[inline]
fn note_loose(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    let now = crate::host::moment();
    if shadow.used.load(Ordering::Relaxed) != now {
        shadow.used.store(now, Ordering::Relaxed);
    }
    if shadow.asked[0].load(Ordering::Relaxed) > address {
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    }
    if shadow.asked[1].load(Ordering::Relaxed) < end {
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    }
    if unsized_ask {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn loose(
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    cache_ok: bool,
    buf_epoch: u64,
    empty_lo: u64,
    empty_hi: u64,
) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    let shard_idx = chunk_shard(cell >> BUFFER_CHUNK_SHIFT);
    let shard = &LOOSE_SHARDS[shard_idx];
    let note = |shadow: &Shadow| note_loose(shadow, address, end, unsized_ask);
    let cache_loose = |le: u64, shadow: &Arc<Shadow>| {
        if !cache_ok || SHARD_EPOCH[shard_idx].0.load(Ordering::SeqCst) != buf_epoch {
            return;
        }
        let sh_hi = shadow.start.saturating_add(shadow.len);
        let safe_lo = empty_lo.max(shadow.start);
        let safe_hi = empty_hi.min(sh_hi);
        if !fine() && safe_lo <= address && end <= safe_hi {
            remember_span(FoundSpan::single_loose_span(
                safe_lo,
                safe_hi,
                shard_idx,
                buf_epoch,
                le,
                shadow,
            ));
        } else {
            remember_span(FoundSpan::single_loose_exact(
                address,
                end,
                any,
                shard_idx,
                buf_epoch,
                le,
                shadow,
            ));
        }
    };
    // The window is there already (nearly always): readers share the shard lock.
    {
        let le0 = LOOSE_EPOCH[shard_idx].0.load(Ordering::SeqCst);
        let map = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_LOOSE_R, shard);
        let key = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end)
        } else if any && fine() && !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).or(Some(named))
        } else {
            Some(named)
        };
        if let Some(shadow) = key.and_then(|key| map.get(&key)).cloned() {
            note(&shadow);
            drop(map);
            if LOOSE_EPOCH[shard_idx].0.load(Ordering::SeqCst) == le0 {
                cache_loose(le0, &shadow);
            }
            return Some(shadow);
        }
    }
    let map = crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_LOOSE_W, shard);
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)).cloned() {
        note(&shadow);
        let le = LOOSE_EPOCH[shard_idx].0.load(Ordering::SeqCst);
        drop(map);
        cache_loose(le, &shadow);
        return Some(shadow);
    }
    // The window is made without the lock (driver calls: every reader
    // queued behind them, 15.6% of the list threads in CPU profiling)
    // and put in after, unless another thread put the same one in meanwhile.
    drop(map);
    let finish = |shadow: Arc<Shadow>| -> Option<Arc<Shadow>> {
        let mut map = crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_LOOSE_W, shard);
        let chosen = if let Some(theirs) = map.get(&(start, len)) {
            note(theirs);
            theirs.clone()
        } else {
            note(&shadow);
            map.insert((start, len), shadow.clone());
            // 细粒度网格或 tail 模式下新增窗口可能成为更优覆盖候选，推进分片代数刷新 TLS 缓存。
            if fine() || tails() {
                LOOSE_EPOCH[shard_idx].0.fetch_add(1, Ordering::SeqCst);
            }
            shadow
        };
        let le = LOOSE_EPOCH[shard_idx].0.load(Ordering::SeqCst);
        drop(map);
        cache_loose(le, &chosen);
        Some(chosen)
    };
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        return finish(shadow);
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        let shadow = Arc::new(shadow);
        return finish(shadow);
    }
    // Zero-staging direct VRAM window: place loose title windows directly in
    // fast local VRAM without allocating a duplicate WDDM `NON_LOCAL` shared
    // buffer or duplicate CPU shadow. Moves gigabytes out of Shared GPU into
    // idle GDDR6 at net-zero extra commit. Keep low 32-bit dynamic rings
    // (`start < 4 GiB`, typically written every frame) out of direct staging.
    if window_direct_ok()
        && start >= (1u64 << 32)
        && let Some((on_card, uav_alloc, counted_bytes)) = window_room_for(len)
    {
        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} direct on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { on_card.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(on_card, std::ptr::null_mut(), gpu, start, len);
        shadow.window = true;
        shadow.card = Some(Card {
            cpu: CardCpu::Direct,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            size: len,
            counted_bytes,
            by_address_bytes: 0,
            cpu_shared_alloc: 0,
            uav_alloc,
            card_shared_alloc: (0, 0),
        });
        let shadow = Arc::new(shadow);
        register_carded(&shadow);
        return finish(shadow);
    }
    let (buffer, data, alloc_size) = host()?.take_shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card, shared_alloc) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card.buffer, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                cpu: CardCpu::Gpu(buffer),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len,
                counted_bytes: on_card.counted_bytes,
                by_address_bytes: 0,
                cpu_shared_alloc: alloc_size,
                uav_alloc: on_card.uav_alloc,
                card_shared_alloc: on_card.card_shared_alloc,
            };
            (on_card.buffer, Some(card), 0)
        }
        None => (buffer, None, alloc_size),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    shadow.shared_alloc_size = shared_alloc;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        register_carded(&shadow);
    }
    finish(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: RwLock<BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>> = RwLock::new(BTreeMap::new());

/// `EXACT` 视图副本淘汰代计数：每当清扫摘除至少一条旧视图并置位 `invalidate()` 时推进，
/// 经由 `buffer_epochs().0` 闭合跨帧描述符缓存的无锁失效检测。
static EXACT_EPOCH: AlignedAtomicU64 = AlignedAtomicU64::new(1);

/// The askings of [`exact`] so far (its clock for "not asked for lately").
static EXACT_TICK: AtomicU64 = AtomicU64::new(0);

/// The size of [`EXACT`]'s map at which its next sweep comes.
static EXACT_SWEEP_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Since the last frame line: askings for such copies, and copies made.
/// `EXACT` 活跃条目数原子镜像（在写锁内同步，供 `exact_line()` 零锁读取）。
static EXACT_LEN: AtomicU64 = AtomicU64::new(0);
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// 计算 `EXACT` 表的下一次线性清扫阈值：每次增量不超过 128 条（避免 2× 翻倍囤积上千条环形视图，
/// 令失效视图平滑回流至 `shared_pool` 小桶而不突发溢出）。
#[inline]
fn next_exact_sweep_at(remaining: usize, min_many: usize) -> usize {
    remaining.saturating_add(128).max(min_many)
}

/// 在持有 `EXACT` 写锁时清扫过期且无外部引用的视图副本：先摘出表并置位 `invalidate()`，
/// 再以 `SeqCst` 推进 `EXACT_EPOCH`（与 `buffer_epochs` 的 `Acquire` 读取建立 happens-before），
/// 返回的待析构副本留待锁外释放。
#[allow(clippy::type_complexity)]
fn sweep_exact_locked(
    map: &mut BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>,
    now: u64,
    lately: u64,
    min_many: usize,
    mut is_unpinned: impl FnMut(&Arc<Shadow>) -> bool,
) -> Vec<Arc<Shadow>> {
    let stale_keys: Vec<(u64, u64)> = map
        .iter()
        .filter(|(_, (shadow, used))| {
            is_unpinned(shadow) && used.load(Ordering::Relaxed).saturating_add(lately) <= now
        })
        .map(|(&k, _)| k)
        .collect();
    let mut evicted = Vec::with_capacity(stale_keys.len());
    for k in stale_keys {
        if let Some((shadow, _)) = map.remove(&k) {
            shadow.invalidate();
            evicted.push(shadow);
        }
    }
    if !evicted.is_empty() {
        EXACT_EPOCH.0.fetch_add(1, Ordering::SeqCst);
    }
    EXACT_SWEEP_AT.store(next_exact_sweep_at(map.len(), min_many), Ordering::Relaxed);
    evicted
}

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = EXACT_TICK.fetch_add(1, Ordering::Relaxed) + 1;
    // Found (nearly always): under the shared lock, so that list threads
    // asking at once do not queue (6.7% of their time in CPU profiling).
    {
        let map = crate::phase2_prof::read_rw(crate::phase2_prof::lock::L_EXACT_R, &EXACT);
        if let Some((shadow, used)) = map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let mut map = crate::phase2_prof::write_rw(crate::phase2_prof::lock::L_EXACT_W, &EXACT);
    if let Some((shadow, used)) = map.get(&(address, len)) {
        used.store(now, Ordering::Relaxed);
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    // The sweep looks at every copy kept (two COM calls each) under the
    // lock every list thread takes here: done on every miss, with ~2,700
    // kept, it was a fifth of the list threads' time in CPU profiling.
    // Now only once the map has doubled since the last sweep.
    // 淘汰条目先摘出表再在释放写锁后丢弃，避免在 `EXACT.write()` 内做上百次 COM Release / 池归还。
    let evicted = if map.len() >= EXACT_SWEEP_AT.load(Ordering::Relaxed).max(MANY) {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        let out = sweep_exact_locked(&mut map, now, LATELY, MANY, |shadow| {
            Arc::strong_count(shadow) == 1 && crate::host::references(&shadow.buffer) == 1
        });
        EXACT_LEN.store(map.len() as u64, Ordering::Relaxed);
        out
    } else {
        Vec::new()
    };
    // The host buffer is made without the lock (a driver call), and the
    // map asked again after: a thread that made the same copy meanwhile wins.
    drop(map);
    drop(evicted);
    let (buffer, data, alloc_size) = host()?.take_shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, address, len);
    shadow.shared_alloc_size = alloc_size;
    let shadow = Arc::new(shadow);
    let mut loser: Option<Arc<Shadow>> = None;
    let chosen = {
        let mut map = EXACT.write().unwrap_or_else(|e| e.into_inner());
        if let Some((theirs, used)) = map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            theirs.used.store(crate::host::moment(), Ordering::Relaxed);
            loser = Some(shadow);
            theirs.clone()
        } else {
            map.insert((address, len), (shadow.clone(), AtomicU64::new(now)));
            EXACT_LEN.store(map.len() as u64, Ordering::Relaxed);
            EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
            OWN_MADE.fetch_add(1, Ordering::Relaxed);
            shadow
        }
    };
    // 并发落败的临时副本在写锁外丢弃并回收入池。
    drop(loser);
    Some(chosen)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT_LEN.load(Ordering::Relaxed);
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, bar_line, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of, window_victims,
    };

    #[test]
    fn windows_go_to_the_card_below_eighty_percent_unless_set() {
        assert_eq!(bar_line(None), 80);
        assert_eq!(bar_line(Some("92")), 92);
        assert_eq!(bar_line(Some("99")), 97);
        assert_eq!(bar_line(Some("20")), 50);
        assert_eq!(bar_line(Some("x")), 80);
    }

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let entries = [(1u64, 10 * M, 1usize), (2, 20 * M, 2), (3, 30 * M, 3)];
        assert_eq!(window_victims(&entries, 50 * M), vec![0]);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victims(&entries, 20 * M), vec![0, 1, 2]);
    }

    #[test]
    fn window_budget_counts_one_copy_under_several_keys_once() {
        const M: u64 = 1 << 20;
        // The first two entries are one copy; 50 MiB is live, not 80.
        // Without dedupe both would be picked to reach a 40 MiB cap.
        let entries = [(1u64, 30 * M, 7usize), (2, 30 * M, 7), (3, 20 * M, 8)];
        assert_eq!(window_victims(&entries, 40 * M), vec![0]);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        use super::{
            CARD_BYTES, CARD_REFUSED, card_room_kept_cap, card_room_kept_for, card_room_kept_remaining,
            should_log_card_limits,
        };
        use std::sync::atomic::Ordering;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB): 按实时 WDDM 预算 `budget_mb / 8`（钳位 1024..=2048 MiB）动态缩容。
        assert_eq!(default_card_limits_mb(Some(12_700 * MIB)), (4, 1587));
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 1664));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 1792));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 1920));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));

        // 日志节流判定：首次打印、同值不打、微幅抖动不打、>=128 MiB 变动或满 30 s 打印。
        assert!(should_log_card_limits(None, 4 * MIB, 1920 * MIB, 1_000));
        assert!(!should_log_card_limits(Some((4 * MIB, 1920 * MIB, 1_000)), 4 * MIB, 1920 * MIB, 50_000));
        assert!(!should_log_card_limits(Some((4 * MIB, 1920 * MIB, 1_000)), 4 * MIB, 1900 * MIB, 10_000));
        assert!(should_log_card_limits(Some((4 * MIB, 1920 * MIB, 1_000)), 4 * MIB, 1792 * MIB, 10_000));
        assert!(should_log_card_limits(Some((4 * MIB, 1920 * MIB, 1_000)), 4 * MIB, 1900 * MIB, 31_000));
        assert!(should_log_card_limits(Some((4 * MIB, 1920 * MIB, 1_000)), 16 * MIB, 1920 * MIB, 2_000));

        // `CARD_REFUSED` 绝不扣减 `card_room_kept_for` 安全预留额度（消除正反馈螺旋）。
        let budget = 12_700 * MIB;
        let cap = card_room_kept_cap(Some(budget), resolve_card_limits(Some(budget), None, None).1);
        assert_eq!(cap, budget / 16);
        assert_eq!(card_room_kept_remaining(cap, 0), cap);
        assert_eq!(card_room_kept_remaining(cap, 512 * MIB), cap - 512 * MIB);
        assert_eq!(card_room_kept_remaining(cap, cap + 64 * MIB), 0);
        let prev_refused = CARD_REFUSED[1].load(Ordering::Relaxed);
        let held_before = CARD_BYTES[0].load(Ordering::Relaxed);
        let kept_before = card_room_kept_for(Some(budget));
        assert_eq!(kept_before, cap.saturating_sub(held_before));
        CARD_REFUSED[1].fetch_add(1024 * MIB, Ordering::Relaxed);
        let kept_after = card_room_kept_for(Some(budget));
        CARD_REFUSED[1].store(prev_refused, Ordering::Relaxed);
        assert_eq!(kept_after, kept_before);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    /// Nested `wide_each` and `wide_run` called while holding a non-recursive
    /// `Mutex` (as in `Shadow::copy_stale -> take_all` under `Shadow::copied`)
    /// must execute inline via `IN_WIDE` instead of re-entering `EachPool` and
    /// self-deadlocking.
    #[test]
    fn nested_wide_each_under_non_recursive_mutex_never_self_deadlocks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        let shared_lock = Arc::new(Mutex::new(0usize));
        let completed = Arc::new(AtomicUsize::new(0));

        for _round in 0..64 {
            let lock = shared_lock.clone();
            let done = completed.clone();
            super::wide_each(8, move |_outer| {
                let mut guard = lock.lock().expect("outer non-recursive lock");
                *guard += 1;
                let inner_sum = Arc::new(AtomicUsize::new(0));
                let sum_ref = inner_sum.clone();
                super::wide_each(16, move |inner| {
                    sum_ref.fetch_add(inner + 1, Ordering::Relaxed);
                });
                assert_eq!(inner_sum.load(Ordering::Relaxed), (1..=16).sum::<usize>());
                let wide_sum = Arc::new(AtomicUsize::new(0));
                let jobs: Vec<Box<dyn FnOnce() + Send>> = (1..=4usize)
                    .map(|v| {
                        let s = wide_sum.clone();
                        Box::new(move || {
                            s.fetch_add(v, Ordering::Relaxed);
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                super::wide_run(jobs);
                assert_eq!(wide_sum.load(Ordering::Relaxed), 10);
                done.fetch_add(1, Ordering::Relaxed);
            });
        }

        assert_eq!(completed.load(Ordering::Relaxed), 64 * 8);
        assert_eq!(*shared_lock.lock().unwrap(), 64 * 8);
    }
}

#[cfg(test)]
mod lookup_tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, RwLock};

    use super::{BufferEntry, LookupStep, lookup_or_make_buffer};

    /// 模拟 `Shadow` 生命周期与配额统计的测试替身，并在 `Drop` 时校验锁外释放语义。
    struct MockShadow {
        id: u64,
        len: u64,
        quota: Arc<AtomicU64>,
        dropped_unlocked: Arc<AtomicBool>,
        check_unlocked_on_drop: bool,
        table: Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>>,
    }

    impl MockShadow {
        fn new(
            id: u64,
            len: u64,
            quota: &Arc<AtomicU64>,
            dropped_unlocked: &Arc<AtomicBool>,
            check_unlocked_on_drop: bool,
            table: &Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>>,
        ) -> Arc<Self> {
            quota.fetch_add(len, Ordering::SeqCst);
            Arc::new(Self {
                id,
                len,
                quota: quota.clone(),
                dropped_unlocked: dropped_unlocked.clone(),
                check_unlocked_on_drop,
                table: table.clone(),
            })
        }
    }

    impl Drop for MockShadow {
        fn drop(&mut self) {
            if self.check_unlocked_on_drop {
                let unlocked = self.table.try_write().is_ok();
                self.dropped_unlocked.store(unlocked, Ordering::SeqCst);
            }
            self.quota.fetch_sub(self.len, Ordering::SeqCst);
        }
    }

    /// 并发查找同一未分配缓冲时：
    /// 1) 锁外分配期间不阻塞并发读锁及其他线程；
    /// 2) 双检插入保留先胜出项（不覆写既有项），`on_commit` 仅触发一次；
    /// 3) 落败线程的临时分配在写锁释放后丢弃，配额精确回退无泄漏。
    #[test]
    fn lookup_releases_lock_during_make_and_double_checks_winner() {
        let table: Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let quota = Arc::new(AtomicU64::new(0));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let epoch = Arc::new(AtomicU64::new(0));

        let key_a = (0x1000_0000u64, 1usize);
        let key_b = (0x2000_0000u64, 2usize);
        let len_a = 0x4_0000u64;
        let existing_b = MockShadow::new(99, 0x1_0000, &quota, &dropped_unlocked, false, &table);
        {
            let mut map = table.write().unwrap();
            map.insert(key_a, BufferEntry { end: key_a.0 + len_a, shadow: None });
            map.insert(
                key_b,
                BufferEntry {
                    end: key_b.0 + 0x1_0000,
                    shadow: Some(existing_b.clone()),
                },
            );
        }

        // 屏障 1：确保两个分配线程与一个并发读线程同时停在 `make` 阶段，验证不持写锁。
        let in_make = Arc::new(Barrier::new(3));
        // 屏障 2：让线程 1 先完成写锁提交，再放行线程 2 进入双检并落败释放。
        let winner_done = Arc::new(Barrier::new(2));
        let commits = Arc::new(AtomicUsize::new(0));

        let (res1, res2, read_b_ok) = std::thread::scope(|s| {
            let t1 = {
                let table = table.clone();
                let quota = quota.clone();
                let dropped_unlocked = dropped_unlocked.clone();
                let epoch = epoch.clone();
                let in_make = in_make.clone();
                let winner_done = winner_done.clone();
                let commits = commits.clone();
                s.spawn(move || {
                    let step = lookup_or_make_buffer(
                        &table,
                        key_a.0 + 0x100,
                        key_a.0 + 0x200,
                        |t| t.read().unwrap(),
                        |t| t.write().unwrap(),
                        &epoch,
                        |start, len| {
                            assert_eq!((start, len), (key_a.0, len_a));
                            in_make.wait();
                            Some(MockShadow::new(1, len, &quota, &dropped_unlocked, false, &table))
                        },
                        |_| false,
                        |_| {
                            commits.fetch_add(1, Ordering::SeqCst);
                        },
                        |_| {},
                    );
                    winner_done.wait();
                    step
                })
            };

            let t2 = {
                let table = table.clone();
                let quota = quota.clone();
                let dropped_unlocked = dropped_unlocked.clone();
                let epoch = epoch.clone();
                let in_make = in_make.clone();
                let winner_done = winner_done.clone();
                let commits = commits.clone();
                s.spawn(move || {
                    lookup_or_make_buffer(
                        &table,
                        key_a.0 + 0x400,
                        key_a.0 + 0x800,
                        |t| t.read().unwrap(),
                        |t| t.write().unwrap(),
                        &epoch,
                        |start, len| {
                            assert_eq!((start, len), (key_a.0, len_a));
                            in_make.wait();
                            let temp = MockShadow::new(2, len, &quota, &dropped_unlocked, true, &table);
                            // 等待线程 1 提交完毕并释放写锁后再进入双检，确保落败路径可确定触发。
                            winner_done.wait();
                            Some(temp)
                        },
                        |_| false,
                        |_| {
                            commits.fetch_add(1, Ordering::SeqCst);
                        },
                        |_| {},
                    )
                })
            };

            let reader = {
                let table = table.clone();
                let epoch = epoch.clone();
                let in_make = in_make.clone();
                s.spawn(move || {
                    // 两个分配线程均已进入 `make` 阶段，读线程应无阻塞命中 key_b。
                    let step = lookup_or_make_buffer(
                        &table,
                        key_b.0,
                        key_b.0 + 0x100,
                        |t| t.read().unwrap(),
                        |t| t.write().unwrap(),
                        &epoch,
                        |_, _| unreachable!("already populated"),
                        |_| false,
                        |_| unreachable!("already populated"),
                        |_| {},
                    );
                    in_make.wait();
                    matches!(step, LookupStep::Ready(ref s) if s.id == 99)
                })
            };

            (t1.join().unwrap(), t2.join().unwrap(), reader.join().unwrap())
        });

        assert!(read_b_ok);
        let LookupStep::Ready(s1) = res1 else {
            panic!("thread 1 expected Ready");
        };
        let LookupStep::Ready(s2) = res2 else {
            panic!("thread 2 expected Ready");
        };
        assert!(Arc::ptr_eq(&s1, &s2));
        assert_eq!(s1.id, 1);
        assert_eq!(commits.load(Ordering::SeqCst), 1);
        assert!(dropped_unlocked.load(Ordering::SeqCst), "落败临时副本必须在释放写锁后丢弃");
        // 仅剩 existing_b 与胜出副本 s1 计入配额。
        assert_eq!(quota.load(Ordering::SeqCst), 0x1_0000 + len_a);
        drop((s1, s2, existing_b));
        table.write().unwrap().clear();
        assert_eq!(quota.load(Ordering::SeqCst), 0);
    }

    /// 锁外分配期间若条目被 `unregister` 或以新长度重建（ABA），不得写回旧副本且配额完整归还。
    #[test]
    fn lookup_discards_temp_when_unregistered_or_resized_during_make() {
        let table: Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let quota = Arc::new(AtomicU64::new(0));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let epoch = AtomicU64::new(0);

        // 场景 A：分配期间条目被 unregister。
        let key_a = (0x3000_0000u64, 10usize);
        table
            .write()
            .unwrap()
            .insert(key_a, BufferEntry { end: key_a.0 + 0x1_0000, shadow: None });
        let commits = AtomicUsize::new(0);
        let step_a = lookup_or_make_buffer(
            &table,
            key_a.0,
            key_a.0 + 0x100,
            |t| t.read().unwrap(),
            |t| t.write().unwrap(),
            &epoch,
            |_, len| {
                // 锁已释放，可直接移除该条目模拟并发 unregister。
                table.write().unwrap().remove(&key_a);
                Some(MockShadow::new(10, len, &quota, &dropped_unlocked, true, &table))
            },
            |_| false,
            |_| {
                commits.fetch_add(1, Ordering::SeqCst);
            },
            |_| {},
        );
        assert!(matches!(step_a, LookupStep::NotInBuffers));
        assert_eq!(commits.load(Ordering::SeqCst), 0);
        assert_eq!(quota.load(Ordering::SeqCst), 0);
        assert!(dropped_unlocked.load(Ordering::SeqCst));

        // 场景 B：分配期间同 key 被不同长度重建（ABA）。
        let key_b = (0x4000_0000u64, 20usize);
        table
            .write()
            .unwrap()
            .insert(key_b, BufferEntry { end: key_b.0 + 0x1_0000, shadow: None });
        let round = AtomicUsize::new(0);
        dropped_unlocked.store(false, Ordering::SeqCst);
        let step_b = lookup_or_make_buffer(
            &table,
            key_b.0,
            key_b.0 + 0x100,
            |t| t.read().unwrap(),
            |t| t.write().unwrap(),
            &epoch,
            |_, len| {
                let r = round.fetch_add(1, Ordering::SeqCst);
                if r == 0 {
                    assert_eq!(len, 0x1_0000);
                    table
                        .write()
                        .unwrap()
                        .insert(key_b, BufferEntry { end: key_b.0 + 0x2_0000, shadow: None });
                    Some(MockShadow::new(21, len, &quota, &dropped_unlocked, true, &table))
                } else {
                    assert_eq!(len, 0x2_0000);
                    Some(MockShadow::new(22, len, &quota, &dropped_unlocked, false, &table))
                }
            },
            |_| false,
            |_| {
                commits.fetch_add(1, Ordering::SeqCst);
            },
            |_| {},
        );
        let LookupStep::Ready(got) = step_b else {
            panic!("ABA resize expected Ready on retry");
        };
        assert_eq!(got.id, 22);
        assert_eq!(got.len, 0x2_0000);
        assert_eq!(commits.load(Ordering::SeqCst), 1);
        assert_eq!(quota.load(Ordering::SeqCst), 0x2_0000);
        assert!(dropped_unlocked.load(Ordering::SeqCst));
        drop(got);
        table.write().unwrap().clear();
        assert_eq!(quota.load(Ordering::SeqCst), 0);
    }

    /// `in_place` 映射在锁外创建期间若发生 `in_place_let_go`（epoch 推进），必须放弃并重试。
    #[test]
    fn lookup_retries_placed_shadow_when_in_place_epoch_advances() {
        let table: Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let quota = Arc::new(AtomicU64::new(0));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let epoch = AtomicU64::new(5);
        let key = (0x5000_0000u64, 30usize);
        table
            .write()
            .unwrap()
            .insert(key, BufferEntry { end: key.0 + 0x1_0000, shadow: None });

        let round = AtomicUsize::new(0);
        let commits = AtomicUsize::new(0);
        let step = lookup_or_make_buffer(
            &table,
            key.0,
            key.0 + 0x100,
            |t| t.read().unwrap(),
            |t| t.write().unwrap(),
            &epoch,
            |_, len| {
                let r = round.fetch_add(1, Ordering::SeqCst);
                if r == 0 {
                    // 模拟并发 `in_place_let_go` 推进代计数。
                    epoch.fetch_add(1, Ordering::SeqCst);
                    Some(MockShadow::new(1, len, &quota, &dropped_unlocked, true, &table))
                } else {
                    Some(MockShadow::new(2, len, &quota, &dropped_unlocked, false, &table))
                }
            },
            |_| true,
            |_| {
                commits.fetch_add(1, Ordering::SeqCst);
            },
            |_| {},
        );
        let LookupStep::Ready(got) = step else {
            panic!("expected Ready after epoch retry");
        };
        assert_eq!(got.id, 2);
        assert_eq!(commits.load(Ordering::SeqCst), 1);
        assert_eq!(quota.load(Ordering::SeqCst), 0x1_0000);
        assert!(dropped_unlocked.load(Ordering::SeqCst));
        drop(got);
        table.write().unwrap().clear();
        assert_eq!(quota.load(Ordering::SeqCst), 0);
    }

    /// 锁外分配返回 `None` 时：若并发线程已抢先建成则复用，否则返回 `MakeFailed`。
    #[test]
    fn lookup_recovers_concurrent_winner_when_make_returns_none() {
        let table: Arc<RwLock<BTreeMap<(u64, usize), BufferEntry<Arc<MockShadow>>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let quota = Arc::new(AtomicU64::new(0));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let epoch = AtomicU64::new(0);

        let key_a = (0x6000_0000u64, 40usize);
        table
            .write()
            .unwrap()
            .insert(key_a, BufferEntry { end: key_a.0 + 0x1_0000, shadow: None });
        let winner = MockShadow::new(40, 0x1_0000, &quota, &dropped_unlocked, false, &table);
        let hits = AtomicUsize::new(0);
        let step_a = lookup_or_make_buffer(
            &table,
            key_a.0,
            key_a.0 + 0x100,
            |t| t.read().unwrap(),
            |t| t.write().unwrap(),
            &epoch,
            |_, _| {
                table.write().unwrap().get_mut(&key_a).unwrap().shadow = Some(winner.clone());
                None
            },
            |_| false,
            |_| unreachable!("make failed must not commit"),
            |_| {
                hits.fetch_add(1, Ordering::SeqCst);
            },
        );
        let LookupStep::Ready(got) = step_a else {
            panic!("expected Ready from concurrent winner");
        };
        assert!(Arc::ptr_eq(&got, &winner));
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let key_b = (0x7000_0000u64, 41usize);
        table
            .write()
            .unwrap()
            .insert(key_b, BufferEntry { end: key_b.0 + 0x1_0000, shadow: None });
        let step_b = lookup_or_make_buffer(
            &table,
            key_b.0,
            key_b.0 + 0x100,
            |t| t.read().unwrap(),
            |t| t.write().unwrap(),
            &epoch,
            |_, _| None,
            |_| false,
            |_| unreachable!("make failed must not commit"),
            |_| unreachable!("no winner to hit"),
        );
        assert!(matches!(step_b, LookupStep::MakeFailed));

        drop((got, winner));
        table.write().unwrap().clear();
        assert_eq!(quota.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod sharded_buffer_tests {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::{
        BUFFER_CHUNK_SHIFT, SHARD_EPOCH, SPAN_OVERLAP, chunk_shard, in_buffer, register,
        small_buffer_in, spans, touched_shard_mask, unregister,
    };

    /// 串行化依赖全局缓冲表与代计数精确断言的单测，避免并行跑测相互推进全局纪元产生偶发误报。
    static GLOBAL_EPOCH_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// 验证 64 分片 `BUFFERS_SHARDS` + `BUFFERS_SPAN` 的单块/跨块区间覆盖、
    /// 最内层缓冲优先语义、零重复遍历与分片代数精准失效。
    #[test]
    fn sharded_buffers_single_and_cross_chunk_containment_and_invalidation() {
        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7E00_0000_0000u64; // 4 MiB 对齐的高地址，与其余测试隔离
        let chunk = 1u64 << BUFFER_CHUNK_SHIFT; // 4 MiB
        let large_start = base;
        let large_len = 5 * chunk; // 20 MiB，跨 5 块 -> 进入 `BUFFERS_SPAN`
        let nested_start = base + 2 * chunk + 0x1_0000;
        let nested_len = 0x4_0000; // 256 KiB，单块 -> 进入 `BUFFERS_SHARDS`
        let straddle_start = base + 8 * chunk - 0x2000;
        let straddle_len = 0x8000; // 32 KiB 跨块小缓冲 -> 进入 `BUFFERS_SPAN`
        let unrelated_chunk = (base >> BUFFER_CHUNK_SHIFT) + 20;
        let unrelated_shard = chunk_shard(unrelated_chunk);
        let nested_shard = chunk_shard(nested_start >> BUFFER_CHUNK_SHIFT);

        let ep_unrelated_before = SHARD_EPOCH[unrelated_shard].0.load(Ordering::SeqCst);
        let overlap_nested_before = SPAN_OVERLAP[nested_shard].0.load(Ordering::SeqCst);

        // 注册跨块大缓冲与嵌套单块小缓冲。
        register(0x9001, large_start, large_len);
        assert_eq!(SPAN_OVERLAP[nested_shard].0.load(Ordering::SeqCst), overlap_nested_before + 1);
        let ep_nested_after_large = SHARD_EPOCH[nested_shard].0.load(Ordering::SeqCst);

        register(0x9002, nested_start, nested_len);
        assert!(SHARD_EPOCH[nested_shard].0.load(Ordering::SeqCst) > ep_nested_after_large);
        assert_eq!(
            SHARD_EPOCH[unrelated_shard].0.load(Ordering::SeqCst),
            ep_unrelated_before,
            "非重叠分片的代数不应因其他分片注册而失效"
        );

        register(0x9003, straddle_start, straddle_len);

        // 1. 嵌套区域命中内层单块缓冲（更大 start）。
        assert_eq!(in_buffer(nested_start + 0x100, 0x1000), Some((nested_start, nested_len)));
        // 2. 超出内层缓冲但在大缓冲内的单块查询命中大缓冲。
        assert_eq!(in_buffer(base + chunk + 0x100, 0x2000), Some((large_start, large_len)));
        // 3. 跨块查询直接命中跨块大缓冲，不被单块分片遮挡。
        assert_eq!(in_buffer(base + chunk - 0x1000, 0x4000), Some((large_start, large_len)));
        // 4. `small_buffer_in` 正确识别单块与跨块小缓冲。
        assert!(small_buffer_in(nested_start + 0x2000, 0x1000, 0x10_0000));
        assert!(small_buffer_in(straddle_start + 0x1000, 0x4000, 0x10_0000));
        assert!(!small_buffer_in(base + chunk + 0x1000, 0x1000, 0x10_0000));

        // 5. 全表遍历（`spans`）对已注册的三块缓冲零重复计数。
        let listed = spans();
        assert_eq!(
            listed.iter().filter(|&&(s, l, loose)| !loose && s == large_start && l == large_len).count(),
            1
        );
        assert_eq!(
            listed.iter().filter(|&&(s, l, loose)| !loose && s == nested_start && l == nested_len).count(),
            1
        );
        assert_eq!(
            listed.iter().filter(|&&(s, l, loose)| !loose && s == straddle_start && l == straddle_len).count(),
            1
        );

        // 6. 注销内层单块缓冲后，同区域立即回退命中外层大缓冲且代数递增。
        let ep_before_unreg = SHARD_EPOCH[nested_shard].0.load(Ordering::SeqCst);
        unregister(0x9002, nested_start);
        assert!(SHARD_EPOCH[nested_shard].0.load(Ordering::SeqCst) > ep_before_unreg);
        assert_eq!(in_buffer(nested_start + 0x100, 0x1000), Some((large_start, large_len)));

        // 7. 注销跨块大缓冲与跨块小缓冲后，`SPAN_OVERLAP` 归零且区域不再命中。
        unregister(0x9001, large_start);
        unregister(0x9003, straddle_start);
        assert_eq!(SPAN_OVERLAP[nested_shard].0.load(Ordering::SeqCst), overlap_nested_before);
        assert_eq!(in_buffer(nested_start + 0x100, 0x1000), None);
        assert_eq!(in_buffer(straddle_start + 0x100, 0x1000), None);
    }

    /// 验证 `touched_shard_mask` 在单块、跨邻块及 >=64 块大区间上的边界行为。
    #[test]
    fn touched_shard_mask_covers_exact_chunks_and_saturates_large_spans() {
        let chunk = 1u64 << BUFFER_CHUNK_SHIFT;
        let single = touched_shard_mask(4 * chunk, 4 * chunk + 0x1000);
        assert_eq!(single.count_ones(), 1);
        let pair = touched_shard_mask(4 * chunk - 0x100, 4 * chunk + 0x100);
        assert_eq!(pair.count_ones(), 2);
        let huge = touched_shard_mask(0, 70 * chunk);
        assert_eq!(huge, u64::MAX);
    }

    /// 验证 16 槽 `RangedCache` 保留最宽槽、整页刷新不挤占槽位，以及 `Shadow::nothing_new`
    /// 对 `pending` 重叠区间做补集空隙快筛的正确性。
    #[test]
    fn ranged_cache_16_slots_whole_page_skip_and_pending_gap_nothing_new() {
        use super::{Ordering, PAGE, RangedCache, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        // 1. 纯 `RangedCache`：空快径、16 个非整页子区间全部保留、同区间原地更新不重复占槽。
        let mut cache = RangedCache::default();
        assert_eq!(cache.used, 0);
        assert_eq!(cache.get(100, 200), 0);
        cache.record(100, 100 + 20_000, 10); // 最宽 -> 槽 0
        assert_eq!(cache.used, 1);
        for i in 0..15 {
            let a = 100_000 + i * 4096 + 64;
            cache.record(a, a + 512, 20 + i as u64);
        }
        assert_eq!(cache.used, 16);
        assert_eq!(cache.get(100, 100 + 20_000), 10);
        for i in 0..15 {
            let a = 100_000 + i * 4096 + 64;
            assert_eq!(cache.get(a, a + 512), 20 + i as u64, "slot {i} evicted unexpectedly");
        }
        // 原地更新已有区间，不挤出其他槽。
        cache.record(100_000 + 64, 100_000 + 64 + 512, 99);
        assert_eq!(cache.get(100_000 + 64, 100_000 + 64 + 512), 99);
        assert_eq!(cache.get(100_000 + 14 * 4096 + 64, 100_000 + 14 * 4096 + 64 + 512), 34);

        // 2. 端到端 `Shadow::copy_stale` + `nothing_new`：整页刷新不挤占 `ranged`，且 `pending` 空隙精准快筛。
        const TOTAL_PAGES: usize = 20;
        // SAFETY: 测试独立分配并释放。
        let region = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                TOTAL_PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));
        // Windows 写监视页首次缺页读会置位脏标志，先写入使物理页全部提交到位（同 `refresh_tests`）。
        // SAFETY: 测试独立分配的已提交内存。
        unsafe { std::ptr::write_bytes(region as *mut u8, 1, TOTAL_PAGES * PAGE) };
        let mut backing = vec![0u8; TOTAL_PAGES * PAGE];
        let shadow = Shadow::unbacked(region as u64, backing.as_mut_ptr(), (TOTAL_PAGES * PAGE) as u64, false);

        // 16 个非整页子区间全部刷新，随后再对整页区间做 20 次刷新，均不得挤丢任何子页槽位。
        let mut subs = Vec::new();
        for i in 0..16 {
            let a = region + i * PAGE + 256;
            subs.push((a, 1024usize));
            assert_eq!(shadow.update(a, 1024), 1024);
        }
        for p in 16..TOTAL_PAGES {
            assert_eq!(shadow.update(region + p * PAGE, PAGE), PAGE);
        }
        crate::watch::ask_once(&[(region, region + TOTAL_PAGES * PAGE)]);
        for &(a, l) in &subs {
            assert!(shadow.nothing_new(a, l), "整页刷新不得挤占非整页 ranged 槽位");
        }
        // `pending` 全覆盖 `[region + 16*PAGE, region + 18*PAGE)`：即使不锁 copied 也应直接判干净。
        {
            let mut p = shadow.pending.lock().unwrap();
            p.push((region + 16 * PAGE, region + 18 * PAGE));
            shadow.pending_count.store(p.len(), Ordering::Release);
        }
        assert!(shadow.nothing_new(region + 16 * PAGE, 2 * PAGE));
        // `pending` 仅覆盖中间 `[region + 17*PAGE, region + 18*PAGE)`，两侧空隙均已干净 -> `nothing_new == true`。
        {
            let mut p = shadow.pending.lock().unwrap();
            p.clear();
            p.push((region + 17 * PAGE, region + 18 * PAGE));
            shadow.pending_count.store(p.len(), Ordering::Release);
        }
        assert!(shadow.nothing_new(region + 16 * PAGE, 3 * PAGE));
        // 写脏右侧空隙 `region + 18*PAGE` 后，空隙检测到脏页 -> `nothing_new == false`。
        // SAFETY: 已提交测试内存。
        unsafe { ((region + 18 * PAGE + 16) as *mut u8).write_volatile(0x5A) };
        crate::watch::ask_once(&[(region, region + TOTAL_PAGES * PAGE)]);
        assert!(!shadow.nothing_new(region + 16 * PAGE, 3 * PAGE));
        // 超过 8 段重叠 pending 时溢出至堆 Vec 仍能正确合并并判干净（全覆盖）。
        {
            let mut p = shadow.pending.lock().unwrap();
            p.clear();
            for k in 0..10 {
                let s = region + 16 * PAGE + k * 4096;
                p.push((s, s + 4096));
            }
            shadow.pending_count.store(p.len(), Ordering::Release);
        }
        assert!(shadow.nothing_new(region + 16 * PAGE, 10 * 4096));
        // `pending` 非空但无重叠时走栈快径且保持 `nothing_new == true`。
        assert!(shadow.nothing_new(region + 19 * PAGE, PAGE));
        // 清空 `pending` 并复位 `pending_count == 0` 后，零锁快径放行。
        {
            let mut p = shadow.pending.lock().unwrap();
            p.clear();
            shadow.pending_count.store(0, Ordering::Release);
        }
        assert!(shadow.nothing_new(region + 16 * PAGE, PAGE));
        // 超过 4 个空隙（5 段空隙）保守回退返回 `false`。
        {
            let mut p = shadow.pending.lock().unwrap();
            p.clear();
            for k in 0..4 {
                let s = region + 16 * PAGE + (k * 2 + 1) * 4096;
                p.push((s, s + 1024));
            }
            shadow.pending_count.store(p.len(), Ordering::Release);
        }
        assert!(!shadow.nothing_new(region + 16 * PAGE, PAGE));

        crate::watch::ask_once_end();
        crate::watch::title_memory_freed(region, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn exact_sweep_threshold_paces_linearly_by_128() {
        assert_eq!(super::next_exact_sweep_at(0, 256), 256);
        assert_eq!(super::next_exact_sweep_at(100, 256), 256);
        assert_eq!(super::next_exact_sweep_at(128, 256), 256);
        assert_eq!(super::next_exact_sweep_at(200, 256), 328);
        assert_eq!(super::next_exact_sweep_at(600, 256), 728);
        assert_eq!(super::next_exact_sweep_at(1000, 256), 1128);
    }

    #[test]
    fn split_dirty_run_chunks_large_runs_on_page_boundaries_without_overlap() {
        use super::{PAGE, WIDE_CHUNK_BYTES, WIDE_CHUNK_THRESHOLD, split_dirty_run};

        // `< 512 KiB` 保持单切片不拆。
        let mut small = Vec::new();
        split_dirty_run(0x10_1000, 0x10_1000 + WIDE_CHUNK_THRESHOLD - 1, true, &mut small);
        assert_eq!(small, vec![(0x10_1000, 0x10_1000 + WIDE_CHUNK_THRESHOLD - 1, true)]);

        // `>= 512 KiB`（含非整页起止边界）按 64 KiB 对齐的 256 KiB 切分，覆盖无缝、零重叠。
        for (from, to, known) in [
            (0x20_0000usize, 0x20_0000 + WIDE_CHUNK_THRESHOLD, true),
            (0x30_1000usize, 0x30_1000 + 3 * WIDE_CHUNK_BYTES + 0x5000, false),
            (0x40_F000usize, 0x40_F000 + WIDE_CHUNK_THRESHOLD + 0x3000, true),
        ] {
            let mut chunks = Vec::new();
            split_dirty_run(from, to, known, &mut chunks);
            assert!(chunks.len() >= 2, "expected split for {from:#x}..{to:#x}");
            assert_eq!(chunks.first().unwrap().0, from);
            assert_eq!(chunks.last().unwrap().1, to);
            for (idx, &(a, b, k)) in chunks.iter().enumerate() {
                assert!(a < b, "non-empty chunk");
                assert_eq!(k, known);
                assert!(b - a <= WIDE_CHUNK_BYTES);
                if idx > 0 {
                    assert_eq!(a, chunks[idx - 1].1, "contiguous without overlap/gap");
                    assert_eq!(a % PAGE, 0, "interior split boundary must be 64 KiB page-aligned");
                }
            }
        }
    }

    #[test]
    fn plan_refresh_spans_respects_pending_writes_and_executes_chunks_in_parallel() {
        use super::{PAGE, Shadow, WIDE_CHUNK_BYTES, wide_each};
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const LEN: usize = 2 << 20; // 2 MiB
        // SAFETY: 测试用写监视客体内存。
        let region = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(region, 0);
        // 写入可验证字节模式。
        for page in 0..(LEN / PAGE) {
            let val = (page as u8).wrapping_mul(37).wrapping_add(11);
            // SAFETY: 已提交测试内存。
            unsafe {
                std::ptr::write_bytes((region + page * PAGE) as *mut u8, val, PAGE);
            }
        }
        let mut backing = vec![0xAAu8; LEN];
        let shadow = Shadow::unbacked(region as u64, backing.as_mut_ptr(), LEN as u64, true);

        // 在中间放一个 `pending` 着色器写区 `[1 MiB, 1 MiB + 128 KiB)`：前后各剩 `>= 512 KiB` 空隙。
        let pend_from = region + (1 << 20);
        let pend_to = pend_from + (128 << 10);
        {
            let mut p = shadow.pending.lock().unwrap();
            p.push((pend_from, pend_to));
            shadow.pending_count.store(1, Ordering::Release);
        }

        let planned = shadow.plan_refresh_spans(&[(region, region + LEN)]);
        // 前段 1 MiB -> 4 切片；后段 896 KiB -> 4 切片；总计 8 个 256 KiB 级切片，且全部严格避开 `pending`。
        assert!(planned.chunks.len() >= 6, "expected multi-chunk split, got {}", planned.chunks.len());
        for c in &planned.chunks {
            assert!(c.to <= pend_from || c.from >= pend_to, "chunk {c:?} crossed pending");
            assert!(c.len() <= WIDE_CHUNK_BYTES);
        }
        assert_eq!(planned.per_span, vec![(region, region + LEN, LEN - (pend_to - pend_from))]);

        // 在扁平 `wide_each` 中并行执行所有切片并在批末一次性合并 `card_dirty`。
        let slots: Vec<std::sync::Mutex<Vec<(usize, usize)>>> =
            (0..planned.chunks.len()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        wide_each(planned.chunks.len(), |i| {
            let dirty = shadow.execute_refresh_chunk(&planned.chunks[i]);
            *slots[i].lock().unwrap() = dirty;
        });
        let merged = slots.iter().flat_map(|m| m.lock().unwrap().clone());
        shadow.finish_card_changed_runs(merged);

        // 验证 `pending` 之外全部字节与客体一致，`pending` 之内维持原 0xAA 哨兵未动。
        for page in 0..(LEN / PAGE) {
            let off = page * PAGE;
            let addr = region + off;
            let expect = if addr >= pend_from && addr < pend_to {
                0xAAu8
            } else {
                (page as u8).wrapping_mul(37).wrapping_add(11)
            };
            assert!(
                backing[off..off + PAGE].iter().all(|&b| b == expect),
                "page {page} mismatch (expected {expect:#x})"
            );
        }
        let dirty = shadow.take_dirty();
        assert_eq!(
            dirty,
            vec![(0, pend_from - region), (pend_to - region, LEN)],
            "card dirty runs should coalesce across chunk boundaries around pending"
        );

        crate::watch::title_memory_freed(region, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn in_place_let_go_empty_call_does_not_bump_epochs_and_buffer_epochs_ignores_in_place() {
        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{IN_PLACE_EPOCH, buffer_epochs, in_place_let_go};

        let addr_a = 0x7D10_0000_0000u64;
        let addr_b = 0x7D10_0400_0000u64;
        assert_ne!(
            chunk_shard(addr_a >> BUFFER_CHUNK_SHIFT),
            chunk_shard(addr_b >> BUFFER_CHUNK_SHIFT)
        );

        let ip_before = IN_PLACE_EPOCH.load(Ordering::SeqCst);
        let ep_a_before = buffer_epochs(addr_a);
        let ep_b_before = buffer_epochs(addr_b);

        // 空区间 `in_place_let_go` 不得推进 `IN_PLACE_EPOCH` 与任何分片代数。
        assert_eq!(in_place_let_go(addr_a, 0x1_0000), 0);
        assert_eq!(IN_PLACE_EPOCH.load(Ordering::SeqCst), ip_before);
        assert_eq!(buffer_epochs(addr_a), ep_a_before);
        assert_eq!(buffer_epochs(addr_b), ep_b_before);

        // 即使其他区域真实触发 `IN_PLACE_EPOCH` 推进，`buffer_epochs` 也不得因此伪失效。
        IN_PLACE_EPOCH.fetch_add(1, Ordering::SeqCst);
        assert_eq!(buffer_epochs(addr_a), ep_a_before);
        assert_eq!(buffer_epochs(addr_b), ep_b_before);
    }

    #[test]
    fn shadow_invalidated_targets_only_removed_buffer_and_not_unrelated() {
        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{BUFFERS_SHARDS, Shadow, buffer_epochs};

        let addr_a = 0x7D20_0000_0000u64;
        let addr_b = 0x7D20_0400_0000u64;
        let shard_a = chunk_shard(addr_a >> BUFFER_CHUNK_SHIFT);
        let shard_b = chunk_shard(addr_b >> BUFFER_CHUNK_SHIFT);
        assert_ne!(shard_a, shard_b);

        let res_a = 0xA001usize;
        let res_b = 0xA002usize;
        let sh_a = Shadow::unbacked(addr_a, std::ptr::null_mut(), 0x1_0000, false);
        let sh_b = Shadow::unbacked(addr_b, std::ptr::null_mut(), 0x1_0000, false);
        assert!(!sh_a.is_invalidated());
        assert!(!sh_b.is_invalidated());

        register(res_a, addr_a, 0x1_0000);
        register(res_b, addr_b, 0x1_0000);
        {
            let mut map_a = BUFFERS_SHARDS[shard_a].write().unwrap();
            map_a.get_mut(&(addr_a, res_a)).unwrap().shadow = Some(sh_a.clone());
        }
        {
            let mut map_b = BUFFERS_SHARDS[shard_b].write().unwrap();
            map_b.get_mut(&(addr_b, res_b)).unwrap().shadow = Some(sh_b.clone());
        }

        let ep_a = buffer_epochs(addr_a);
        let ep_b = buffer_epochs(addr_b);

        // 注销 A 仅令 A 失效并推进 A 分片代数；无关缓冲 B 的失效标志与分片代数保持原样。
        unregister(res_a, addr_a);
        assert!(sh_a.is_invalidated());
        assert_ne!(buffer_epochs(addr_a), ep_a);
        assert!(!sh_b.is_invalidated());
        assert_eq!(buffer_epochs(addr_b), ep_b);

        // 清理 B 后 B 精准置位失效。
        unregister(res_b, addr_b);
        assert!(sh_b.is_invalidated());
        assert_ne!(buffer_epochs(addr_b), ep_b);
    }

    #[test]
    fn take_into_direct_matches_word_runs_put_across_patterns_and_alignments() {
        use super::{KERNEL_PAGE, PAGE, Shadow, word_runs_put};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const LEN: usize = 2 * PAGE;
        // SAFETY: 独立测试分配并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));

        let init: Vec<u8> = (0..LEN).map(|i| ((i * 29 + 11) & 0xff) as u8).collect();
        // SAFETY: 已提交内存。
        unsafe { std::ptr::copy_nonoverlapping(init.as_ptr(), region as *mut u8, LEN) };

        let mut held = init.clone();
        let shadow = Shadow::unbacked(region as u64, held.as_mut_ptr(), LEN as u64, true);
        shadow.keep_stores();

        // 1. 全未改写区间：零脏区间、零字节变动。
        let mut dirty = Vec::new();
        assert_eq!(shadow.take_into(region, region + LEN, true, Some(false), &mut dirty), LEN);
        assert!(dirty.is_empty());
        assert_eq!(held, init);

        // 2. 构造跨 32 B / 64 B / 128 B / 4 KiB 边界及 64 KiB 跨页的多段写脏样式。
        let mut expected_title = init.clone();
        let mutate = |expected: &mut [u8], off: usize, val: u8| {
            expected[off] = val;
            // SAFETY: `off < LEN` 在已提交区间内。
            unsafe { ((region + off) as *mut u8).write_volatile(val) };
        };
        mutate(&mut expected_title, 0, 0xAA);
        mutate(&mut expected_title, 31, 0xAB);
        mutate(&mut expected_title, 32, 0xAC);
        mutate(&mut expected_title, 63, 0xAD);
        mutate(&mut expected_title, KERNEL_PAGE - 4, 0xB1);
        mutate(&mut expected_title, KERNEL_PAGE, 0xB2);
        mutate(&mut expected_title, KERNEL_PAGE + 4, 0xB3);
        mutate(&mut expected_title, KERNEL_PAGE + 68, 0xB4);
        mutate(&mut expected_title, PAGE - 8, 0xC1);
        mutate(&mut expected_title, PAGE + 12, 0xC2);
        mutate(&mut expected_title, PAGE + KERNEL_PAGE + 100, 0xC3);

        // 先按 `word_runs_put` 逐页计算参考脏区间与目标字节。
        let mut ref_held = init.clone();
        let mut ref_dirty = Vec::new();
        for p in 0..2 {
            let base = p * PAGE;
            for (a, len) in word_runs_put(
                region + base,
                &expected_title[base..base + PAGE],
                &mut ref_held[base..base + PAGE],
            ) {
                ref_dirty.push((base + a, base + a + len));
            }
        }

        dirty.clear();
        assert_eq!(shadow.take_into(region, region + LEN, true, Some(false), &mut dirty), LEN);
        assert_eq!(dirty, ref_dirty);
        assert_eq!(held, ref_held);

        // 3. 4 字节对齐但非 32 字节整倍（含首尾非 4 KiB 对齐与 <32 B 尾块）。
        let sub_from = region + 12;
        let sub_to = region + KERNEL_PAGE + 52;
        mutate(&mut expected_title, 12, 0xD1);
        mutate(&mut expected_title, KERNEL_PAGE + 48, 0xD2);
        let mut sub_ref_held = held[12..KERNEL_PAGE + 52].to_vec();
        let sub_ref_dirty: Vec<(usize, usize)> = word_runs_put(
            sub_from,
            &expected_title[12..KERNEL_PAGE + 52],
            &mut sub_ref_held,
        )
        .into_iter()
        .map(|(a, len)| (12 + a, 12 + a + len))
        .collect();
        dirty.clear();
        assert_eq!(shadow.take_into(sub_from, sub_to, true, Some(false), &mut dirty), sub_to - sub_from);
        assert_eq!(dirty, sub_ref_dirty);
        assert_eq!(&held[12..KERNEL_PAGE + 52], &sub_ref_held[..]);

        // 4. 非 4 字节对齐边界与 `whole == true` 直拷。
        mutate(&mut expected_title, 2005, 0xE1);
        dirty.clear();
        assert_eq!(shadow.take_into(region + 2001, region + 2019, true, Some(false), &mut dirty), 18);
        assert_eq!(held[2005], 0xE1);
        assert!(!dirty.is_empty());

        mutate(&mut expected_title, PAGE + 2048, 0xF1);
        dirty.clear();
        assert_eq!(
            shadow.take_into(region + PAGE, region + PAGE + KERNEL_PAGE, false, Some(true), &mut dirty),
            KERNEL_PAGE
        );
        assert_eq!(dirty, vec![(PAGE, PAGE + KERNEL_PAGE)]);
        assert_eq!(held[PAGE + 2048], 0xF1);

        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn take_into_direct_falls_back_safely_on_unmapped_noaccess_and_guard_pages() {
        use super::{KERNEL_PAGE, PAGE, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };

        // 预留 64 KiB，按 4 KiB 构造：页 0 可读写、页 1 未提交空洞、页 2 NOACCESS、页 3 PAGE_GUARD、页 4 可读写。
        // SAFETY: 独立测试分配并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));
        let commit = |page_idx: usize, protect: u32| {
            // SAFETY: 在本测试保留区内按 4 KiB 页提交。
            let p = unsafe {
                VirtualAlloc((region + page_idx * KERNEL_PAGE) as *const _, KERNEL_PAGE, MEM_COMMIT, protect)
            };
            assert!(!p.is_null());
        };
        commit(0, PAGE_READWRITE);
        commit(2, PAGE_NOACCESS);
        commit(3, PAGE_READWRITE);
        commit(4, PAGE_READWRITE);

        // SAFETY: 页 0 与页 4 为已提交可读写的独立测试页。
        unsafe {
            std::ptr::write_bytes(region as *mut u8, 0x11, KERNEL_PAGE);
            ((region + 64) as *mut u32).write_volatile(0xDEAD_BEEF);
            std::ptr::write_bytes((region + 4 * KERNEL_PAGE) as *mut u8, 0x44, KERNEL_PAGE);
            ((region + 4 * KERNEL_PAGE + 128) as *mut u32).write_volatile(0xCAFE_BABE);
        }
        let mut old = 0u32;
        // SAFETY: 将已提交页 3 设为 `PAGE_GUARD`。
        assert_ne!(
            unsafe {
                VirtualProtect(
                    (region + 3 * KERNEL_PAGE) as *const _,
                    KERNEL_PAGE,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                )
            },
            0
        );

        const SPAN: usize = 5 * KERNEL_PAGE;
        let mut held = vec![0x5Au8; SPAN];
        let shadow = Shadow::unbacked(region as u64, held.as_mut_ptr(), SPAN as u64, true);
        shadow.keep_stores();

        let mut dirty = Vec::new();
        assert_eq!(shadow.take_into(region, region + SPAN, true, Some(false), &mut dirty), SPAN);

        // 页 0 与页 4 精确同步，页 1（未提交）/ 页 2（NOACCESS）/ 页 3（PAGE_GUARD）安全回退为零且完整上报脏区间。
        assert_eq!(&held[0..64], &[0x11u8; 64]);
        assert_eq!(u32::from_le_bytes(held[64..68].try_into().unwrap()), 0xDEAD_BEEF);
        assert!(held[KERNEL_PAGE..4 * KERNEL_PAGE].iter().all(|&b| b == 0));
        assert_eq!(&held[4 * KERNEL_PAGE..4 * KERNEL_PAGE + 128], &[0x44u8; 128]);
        assert_eq!(
            u32::from_le_bytes(held[4 * KERNEL_PAGE + 128..4 * KERNEL_PAGE + 132].try_into().unwrap()),
            0xCAFE_BABE
        );
        assert_eq!(dirty, vec![(0, SPAN)]);

        // 页 3 的 `PAGE_GUARD` 标志必须已被 VEH 重新武装。
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: 有效输出结构体指针。
        assert_ne!(
            unsafe { VirtualQuery((region + 3 * KERNEL_PAGE) as *const _, &mut info, size_of_val(&info)) },
            0
        );
        assert_ne!(info.Protect & PAGE_GUARD, 0, "PAGE_GUARD 触发回退后必须保持重新武装");

        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn copy_into_avx2_matches_copy_mapped_across_lengths_and_alignments() {
        use super::{KERNEL_PAGE, PAGE, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const LEN: usize = 2 * PAGE;
        // SAFETY: 独立测试分配并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));

        let src_bytes: Vec<u8> = (0..LEN)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5) ^ 0x5A) & 0xff) as u8)
            .collect();
        // SAFETY: 已提交内存。
        unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), region as *mut u8, LEN) };

        // 构造含额外头部偏移的目标缓冲，分别测试 32 B 对齐与非对齐目标指针（覆盖 WB 与 WC 对齐剥离分支）。
        for dst_bias in [0usize, 1, 7, 16, 31] {
            for carded in [false, true] {
                let mut dst_buf = vec![0xA5u8; LEN + 64];
                let mut ref_buf = vec![0xA5u8; LEN + 64];
                // SAFETY: `dst_bias + LEN <= dst_buf.len()`。
                let shadow = Shadow::unbacked(
                    region as u64,
                    unsafe { dst_buf.as_mut_ptr().add(dst_bias) },
                    LEN as u64,
                    carded,
                );

                // 覆盖 0、<32、32..128、128 边界、跨 4 KiB、跨 64 KiB 及整段 128 KiB 的多种偏移/长度组合。
                let cases: &[(usize, usize)] = &[
                    (0, 0),
                    (0, 1),
                    (3, 15),
                    (5, 31),
                    (0, 32),
                    (1, 33),
                    (13, 63),
                    (0, 64),
                    (19, 95),
                    (0, 127),
                    (0, 128),
                    (7, 129),
                    (31, 255),
                    (17, 256),
                    (KERNEL_PAGE - 19, 45),
                    (KERNEL_PAGE - 64, 192),
                    (11, KERNEL_PAGE - 1),
                    (0, KERNEL_PAGE),
                    (23, KERNEL_PAGE + 27),
                    (PAGE - 131, 290),
                    (0, PAGE),
                    (0, LEN),
                ];

                for &(off, len) in cases {
                    dst_buf.fill(0xA5);
                    ref_buf.fill(0xA5);
                    let mut dirty = Vec::new();
                    let copied = shadow.copy_into(region + off, region + off + len, &mut dirty);
                    assert_eq!(copied, len);
                    if carded && len > 0 {
                        assert_eq!(dirty, vec![(off, off + len)]);
                    } else {
                        assert!(dirty.is_empty());
                    }
                    // SAFETY: `dst_bias + off + len <= ref_buf.len()`。
                    crate::host::copy_mapped(
                        unsafe { ref_buf.as_mut_ptr().add(dst_bias + off) },
                        (region + off) as *const u8,
                        len,
                        false,
                    );
                    assert_eq!(
                        dst_buf, ref_buf,
                        "copy_into 字节不匹配: dst_bias={dst_bias} carded={carded} off={off} len={len}"
                    );
                }
            }
        }

        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn copy_into_avx2_falls_back_safely_on_unmapped_noaccess_and_guard_pages() {
        use super::{KERNEL_PAGE, PAGE, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };

        // 预留 64 KiB，按 4 KiB 构造：页 0 可读写、页 1 未提交空洞、页 2 NOACCESS、页 3 PAGE_GUARD、页 4/5 可读写。
        // SAFETY: 独立测试分配并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));
        let commit = |page_idx: usize, protect: u32| {
            // SAFETY: 在本测试保留区内按 4 KiB 页提交。
            let p = unsafe {
                VirtualAlloc((region + page_idx * KERNEL_PAGE) as *const _, KERNEL_PAGE, MEM_COMMIT, protect)
            };
            assert!(!p.is_null());
        };
        commit(0, PAGE_READWRITE);
        commit(2, PAGE_NOACCESS);
        commit(3, PAGE_READWRITE);
        commit(4, PAGE_READWRITE);
        commit(5, PAGE_READWRITE);

        // SAFETY: 页 0、4、5 为已提交可读写的独立测试页。
        unsafe {
            for i in 0..KERNEL_PAGE {
                ((region + i) as *mut u8).write_volatile(((i * 7 + 3) & 0xff) as u8);
                ((region + 4 * KERNEL_PAGE + i) as *mut u8).write_volatile(((i * 11 + 5) & 0xff) as u8);
                ((region + 5 * KERNEL_PAGE + i) as *mut u8).write_volatile(((i * 13 + 9) & 0xff) as u8);
            }
        }
        let mut old = 0u32;
        // SAFETY: 将已提交页 3 设为 `PAGE_GUARD`。
        assert_ne!(
            unsafe {
                VirtualProtect(
                    (region + 3 * KERNEL_PAGE) as *const _,
                    KERNEL_PAGE,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                )
            },
            0
        );

        const SPAN: usize = 6 * KERNEL_PAGE;

        // 1. 整段对齐拷贝：页 0/4/5 完整还原，页 1（未提交）/ 页 2（NOACCESS）/ 页 3（PAGE_GUARD）安全回退为零。
        let mut dst = vec![0x5Au8; SPAN];
        let shadow = Shadow::unbacked(region as u64, dst.as_mut_ptr(), SPAN as u64, true);
        let mut dirty = Vec::new();
        assert_eq!(shadow.copy_into(region, region + SPAN, &mut dirty), SPAN);
        assert_eq!(dirty, vec![(0, SPAN)]);
        for (i, &b) in dst[..KERNEL_PAGE].iter().enumerate() {
            assert_eq!(b, ((i * 7 + 3) & 0xff) as u8);
            assert_eq!(dst[4 * KERNEL_PAGE + i], ((i * 11 + 5) & 0xff) as u8);
            assert_eq!(dst[5 * KERNEL_PAGE + i], ((i * 13 + 9) & 0xff) as u8);
        }
        assert!(dst[KERNEL_PAGE..4 * KERNEL_PAGE].iter().all(|&b| b == 0));

        // 2. 跨 4 KiB 故障边界的非对齐拷贝（覆盖 128 B quad 加载与 32 B 对齐剥离跨入未提交/NOACCESS/PAGE_GUARD 场景）。
        let mut dst_unaligned = vec![0x7Cu8; SPAN + 32];
        // SAFETY: `7 + SPAN <= dst_unaligned.len()`。
        let shadow_u = Shadow::unbacked(
            region as u64,
            unsafe { dst_unaligned.as_mut_ptr().add(7) },
            SPAN as u64,
            false,
        );
        let from_u = region + KERNEL_PAGE - 64;
        let to_u = region + 5 * KERNEL_PAGE + 93;
        dirty.clear();
        assert_eq!(shadow_u.copy_into(from_u, to_u, &mut dirty), to_u - from_u);
        assert!(dirty.is_empty());
        let slice_u = &dst_unaligned[7 + (KERNEL_PAGE - 64)..7 + (5 * KERNEL_PAGE + 93)];
        for (i, &b) in slice_u[..64].iter().enumerate() {
            assert_eq!(b, (((KERNEL_PAGE - 64 + i) * 7 + 3) & 0xff) as u8);
        }
        assert!(slice_u[64..64 + 3 * KERNEL_PAGE].iter().all(|&b| b == 0));
        for (i, &b) in slice_u[64 + 3 * KERNEL_PAGE..64 + 4 * KERNEL_PAGE].iter().enumerate() {
            assert_eq!(b, ((i * 11 + 5) & 0xff) as u8);
        }
        for (i, &b) in slice_u[64 + 4 * KERNEL_PAGE..64 + 4 * KERNEL_PAGE + 93].iter().enumerate() {
            assert_eq!(b, ((i * 13 + 9) & 0xff) as u8);
        }

        // 3. 页 3 的 `PAGE_GUARD` 标志在两次拷贝触发回退后必须仍处于重新武装状态。
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: 有效输出结构体指针。
        assert_ne!(
            unsafe { VirtualQuery((region + 3 * KERNEL_PAGE) as *const _, &mut info, size_of_val(&info)) },
            0
        );
        assert_ne!(info.Protect & PAGE_GUARD, 0, "PAGE_GUARD 触发 copy_into 回退后必须保持重新武装");

        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn copy_into_avx2_skips_large_sparse_and_noaccess_holes_without_page_amplification() {
        use super::{
            KERNEL_PAGE, PAGE, Shadow, TEST_DIRECT_CMAP_FALLBACKS, TEST_DIRECT_HOLE_BYTES,
            TEST_DIRECT_HOLE_SKIPS,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };

        // 预留 1 MiB（16 * PAGE），构造包含 256 KiB 未提交空洞、256 KiB NOACCESS、4 KiB PAGE_GUARD、
        // 以及紧邻的 128 KiB 未提交 + 128 KiB NOACCESS 双连空洞的稀疏布局：
        //   [0..1P)   已提交 RW (64 KiB)
        //   [1P..5P)  未提交 MEM_RESERVE (256 KiB = 64 个 4 KiB 页)
        //   [5P..6P)  已提交 RW (64 KiB)
        //   [6P..10P) 已提交 PAGE_NOACCESS (256 KiB = 64 个 4 KiB 页)
        //   [10P..10P+4K) 已提交 PAGE_READWRITE | PAGE_GUARD (4 KiB)
        //   [10P+4K..11P) 已提交 RW (60 KiB)
        //   [11P..13P) 未提交 MEM_RESERVE (128 KiB)
        //   [13P..15P) 已提交 PAGE_NOACCESS (128 KiB)
        //   [15P..16P) 已提交 RW (64 KiB)
        const TOTAL: usize = 16 * PAGE;
        // SAFETY: 独立测试分配并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));

        let commit = |byte_off: usize, byte_len: usize, protect: u32| {
            // SAFETY: 在本测试 1 MiB 保留区内提交指定子段。
            let p = unsafe {
                VirtualAlloc((region + byte_off) as *const _, byte_len, MEM_COMMIT, protect)
            };
            assert!(!p.is_null());
        };
        commit(0, PAGE, PAGE_READWRITE);
        commit(5 * PAGE, PAGE, PAGE_READWRITE);
        commit(6 * PAGE, 4 * PAGE, PAGE_NOACCESS);
        commit(10 * PAGE, PAGE, PAGE_READWRITE);
        commit(13 * PAGE, 2 * PAGE, PAGE_NOACCESS);
        commit(15 * PAGE, PAGE, PAGE_READWRITE);

        let fill_committed = |byte_off: usize, byte_len: usize, seed: usize| {
            for i in 0..byte_len {
                // SAFETY: 已提交可读写的测试页区间。
                unsafe {
                    ((region + byte_off + i) as *mut u8)
                        .write_volatile(((i.wrapping_mul(seed) ^ (i >> 3) ^ seed) & 0xff) as u8);
                }
            }
        };
        fill_committed(0, PAGE, 17);
        fill_committed(5 * PAGE, PAGE, 31);
        fill_committed(10 * PAGE + KERNEL_PAGE, PAGE - KERNEL_PAGE, 53);
        fill_committed(15 * PAGE, PAGE, 71);

        let mut old = 0u32;
        // SAFETY: 将 `10 * PAGE` 首 4 KiB 设为 `PAGE_GUARD`。
        assert_ne!(
            unsafe {
                VirtualProtect(
                    (region + 10 * PAGE) as *const _,
                    KERNEL_PAGE,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                )
            },
            0
        );

        let mut ref_buf = vec![0xA5u8; TOTAL];
        crate::host::copy_mapped(ref_buf.as_mut_ptr(), region as *const u8, TOTAL, false);

        // 1. 整段 1 MiB 对齐直拷：逐字节等价 `copy_mapped`，768 KiB 空洞经 4 次区域跳过清零，
        // 仅 1 个 `PAGE_GUARD` 页回退 `copy_mapped`（彻底杜绝 192 次 4 KiB 回退放大）。
        TEST_DIRECT_HOLE_SKIPS.with(|c| c.set(0));
        TEST_DIRECT_HOLE_BYTES.with(|c| c.set(0));
        TEST_DIRECT_CMAP_FALLBACKS.with(|c| c.set(0));
        let mut dst = vec![0x5Au8; TOTAL];
        let shadow = Shadow::unbacked(region as u64, dst.as_mut_ptr(), TOTAL as u64, true);
        let mut dirty = Vec::new();
        assert_eq!(shadow.copy_into(region, region + TOTAL, &mut dirty), TOTAL);
        assert_eq!(dirty, vec![(0, TOTAL)]);
        assert_eq!(dst, ref_buf);
        if super::can_direct_avx2() {
            assert_eq!(
                TEST_DIRECT_HOLE_BYTES.with(std::cell::Cell::get),
                (12 * PAGE) as u64,
                "全部 768 KiB 未提交与 NOACCESS 空洞须一次性整洞填零跳过"
            );
            assert_eq!(
                TEST_DIRECT_HOLE_SKIPS.with(std::cell::Cell::get),
                4,
                "4 段独立空洞区域（256K+256K+128K+128K）仅应触发 4 次区域跳过，绝不按 4 KiB 放大"
            );
            assert_eq!(
                TEST_DIRECT_CMAP_FALLBACKS.with(std::cell::Cell::get),
                1,
                "仅 4 KiB PAGE_GUARD 应回退 copy_mapped，空洞/NOACCESS 必须 0 回退"
            );
        }

        // 2. 非对齐跨边界拷入（目标偏置 13 B + 源起于 256 KiB 未提交空洞前 64 B）：
        // 验证 32 B 对齐剥离与 128 B 跨页尾字节拷完后立即整洞跳过 256 KiB，0 次 `copy_mapped` 回退。
        let sub_off = PAGE - 64;
        let sub_end = 5 * PAGE + 93;
        let sub_len = sub_end - sub_off;
        let mut dst_u = vec![0x7Cu8; TOTAL + 32];
        // SAFETY: `13 + TOTAL <= dst_u.len()`。
        let shadow_u = Shadow::unbacked(
            region as u64,
            unsafe { dst_u.as_mut_ptr().add(13) },
            TOTAL as u64,
            false,
        );
        TEST_DIRECT_HOLE_SKIPS.with(|c| c.set(0));
        TEST_DIRECT_HOLE_BYTES.with(|c| c.set(0));
        TEST_DIRECT_CMAP_FALLBACKS.with(|c| c.set(0));
        dirty.clear();
        assert_eq!(shadow_u.copy_into(region + sub_off, region + sub_end, &mut dirty), sub_len);
        assert!(dirty.is_empty());
        assert_eq!(&dst_u[13 + sub_off..13 + sub_end], &ref_buf[sub_off..sub_end]);
        if super::can_direct_avx2() {
            assert_eq!(TEST_DIRECT_HOLE_BYTES.with(std::cell::Cell::get), (4 * PAGE) as u64);
            assert_eq!(TEST_DIRECT_HOLE_SKIPS.with(std::cell::Cell::get), 1);
            assert_eq!(TEST_DIRECT_CMAP_FALLBACKS.with(std::cell::Cell::get), 0);
        }

        // 3. `PAGE_GUARD` 页在两次拷贝后必须仍处于重新武装状态。
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: 有效输出结构体指针。
        assert_ne!(
            unsafe { VirtualQuery((region + 10 * PAGE) as *const _, &mut info, size_of_val(&info)) },
            0
        );
        assert_ne!(info.Protect & PAGE_GUARD, 0, "整洞跳过不得破坏或剥离 PAGE_GUARD 重武装状态");

        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn shadow_pin_cooldown_skips_until_expiry_and_bypasses_when_urgent() {
        let mut backing = [0u8; 64];
        let shadow = super::Shadow::unbacked(0x1000, backing.as_mut_ptr(), 64, false);
        assert_eq!(shadow.pin_skip_until_ms.load(Ordering::Relaxed), 0);

        let now = 50_000u64;
        // 未标记（0）直接允许巡检。
        assert!(super::shadow_pin_cooled_down(now, 0, false));
        // 外部钉住冷却期内：常态跳过，内存/显存吃紧（urgent）立即绕过。
        let skip_until = now.saturating_add(super::SHADOW_PIN_COOLDOWN_MS);
        shadow.pin_skip_until_ms.store(skip_until, Ordering::Relaxed);
        assert!(!super::shadow_pin_cooled_down(now, shadow.pin_skip_until_ms.load(Ordering::Relaxed), false));
        assert!(!super::shadow_pin_cooled_down(
            skip_until - 1,
            shadow.pin_skip_until_ms.load(Ordering::Relaxed),
            false
        ));
        assert!(super::shadow_pin_cooled_down(now, shadow.pin_skip_until_ms.load(Ordering::Relaxed), true));
        assert!(super::shadow_pin_cooled_down(
            skip_until - 1,
            shadow.pin_skip_until_ms.load(Ordering::Relaxed),
            true
        ));
        // 冷却期届满后恢复常规巡检，确保外部解钉后能被淘汰并归还 `shared_pool`。
        assert!(super::shadow_pin_cooled_down(
            skip_until,
            shadow.pin_skip_until_ms.load(Ordering::Relaxed),
            false
        ));
        assert!(super::shadow_pin_cooled_down(
            skip_until + 1,
            shadow.pin_skip_until_ms.load(Ordering::Relaxed),
            false
        ));
    }

    #[test]
    fn shadow_retired_for_gpu_defaults_false_and_sets_for_ready_return() {
        let mut backing = [0u8; 64];
        let shadow = super::Shadow::unbacked(0x2000, backing.as_mut_ptr(), 64, false);
        assert!(
            !shadow.retired_for_gpu.load(Ordering::Acquire),
            "新建 Shadow 默认不得跳过 shared_pool fence 退役保护"
        );
        shadow.retired_for_gpu.store(true, Ordering::Release);
        assert!(
            shadow.retired_for_gpu.load(Ordering::Acquire),
            "经 let_go_idle 标记后应直达 return_shared_buffer_ready 避免二次 bury_lag"
        );
    }

    /// 验证 >4 MiB 跨块大缓冲在 `FOUND_SPANS` 预热后：整段跨块查询、滚动跨块子偏移、
    /// 滚动单块子偏移及 `shadow::peek` 全部无锁命中（`BUFFERS_R` 读锁增量 == 0）。
    #[test]
    fn found_spans_multi_chunk_and_peek_zero_buffers_r_after_warm() {
        use std::sync::Arc;
        use super::{
            BUFFERS_SPAN, Shadow, TEST_BUFFERS_R_ACQ, clear_found_spans, find, peek,
        };

        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_found_spans();

        let chunk = 1u64 << BUFFER_CHUNK_SHIFT; // 4 MiB
        let base = 0x7E40_0000_0000u64;
        let total_len = 8 * chunk; // 32 MiB 跨块大缓冲
        let res_id = 0xB101usize;
        let sh = Shadow::unbacked(base, std::ptr::null_mut(), total_len, false);

        register(res_id, base, total_len);
        {
            let mut span = BUFFERS_SPAN.write().unwrap();
            span.get_mut(&(base, res_id)).unwrap().shadow = Some(sh.clone());
        }

        // 1. 首次整段跨块查询预热 `SpanMultiOnly` 槽位。
        let got = find(base, total_len).expect("whole multi-chunk find");
        assert!(Arc::ptr_eq(&got, &sh));

        // 预热后整段查询、多组滚动跨块子偏移查询及 `peek` 均须 0 次 `BUFFERS_R` 读锁。
        let acq_before = TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get);
        for &(addr, len) in &[
            (base, total_len),
            (base + 0x10_0000, 5 * chunk),
            (base + chunk - 0x4000, 0x8000), // 跨第 0/1 块边界
            (base + 2 * chunk + 0x2000, 3 * chunk + 0x1_0000),
            (base + 4 * chunk, 4 * chunk),
        ] {
            let f = find(addr, len).expect("warm multi-chunk find");
            assert!(Arc::ptr_eq(&f, &sh));
            let p = peek(addr, len).expect("warm multi-chunk peek");
            assert!(Arc::ptr_eq(&p, &sh));
        }
        assert_eq!(
            TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get) - acq_before,
            0,
            "跨块大缓冲整段及滚动子偏移在预热后必须全部命中 FOUND_SPANS 且零 BUFFERS_R 读锁"
        );

        // 2. 单块子偏移预热 `SingleChunkBuffer` 后，同一 4 MiB 块内任意滚动 CBV/SRV 偏移与 `peek` 均零锁命中。
        let c2 = base + 2 * chunk;
        let first_single = find(c2 + 0x1000, 0x400).expect("warm single-chunk find");
        assert!(Arc::ptr_eq(&first_single, &sh));
        let acq_single_before = TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get);
        for off in [0u64, 0x200, 0x1_4000, 0x15_0000, 0x3F_F000] {
            let f = find(c2 + off, 0x1000).expect("warm rolling single-chunk find");
            assert!(Arc::ptr_eq(&f, &sh));
            let p = peek(c2 + off, 0x800).expect("warm rolling single-chunk peek");
            assert!(Arc::ptr_eq(&p, &sh));
        }
        assert_eq!(
            TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get) - acq_single_before,
            0,
            "单块内滚动子偏移与 peek 必须复用同一安全区间且零 BUFFERS_R 读锁"
        );

        unregister(res_id, base);
        assert!(sh.is_invalidated());
        // 注销后立即失效，不再返回已失效缓存副本。
        assert!(peek(base, total_len).is_none());
        assert!(peek(c2 + 0x1000, 0x400).is_none());
    }

    /// 验证 64 MiB 外层大堆内嵌套内层缓冲时：内层前/中/后及跨边界查询始终命中精确最内层缓冲
    /// （绝不被外层 `[safe_lo, safe_hi)` 遮挡），且动态注册新内层缓冲后经分片纪元立即失效。
    #[test]
    fn found_spans_nested_inner_buffer_inside_64mb_heap_and_epoch_invalidation() {
        use std::sync::Arc;
        use super::{
            BUFFERS_SHARDS, BUFFERS_SPAN, Shadow, TEST_BUFFERS_R_ACQ, clear_found_spans, find,
            peek,
        };

        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_found_spans();

        let chunk = 1u64 << BUFFER_CHUNK_SHIFT; // 4 MiB
        let heap_base = 0x7E80_0000_0000u64;
        let heap_len = 16 * chunk; // 64 MiB 外层大堆
        let heap_res = 0xB201usize;
        let sh_heap = Shadow::unbacked(heap_base, std::ptr::null_mut(), heap_len, false);

        // 在第 2 个 4 MiB 块内嵌套一个 256 KiB 单块内层缓冲。
        let c2 = heap_base + 2 * chunk;
        let inner_start = c2 + 0x10_0000; // +1 MiB
        let inner_len = 0x4_0000; // 256 KiB
        let inner_end = inner_start + inner_len;
        let inner_res = 0xB202usize;
        let inner_shard = chunk_shard(c2 >> BUFFER_CHUNK_SHIFT);
        let sh_inner = Shadow::unbacked(inner_start, std::ptr::null_mut(), inner_len, false);

        // 同时在更后位置嵌套一个 8 MiB 跨块内层缓冲，验证 `SpanMultiOnly` 同样不被外层大堆遮挡。
        let mid_span_start = heap_base + 8 * chunk;
        let mid_span_len = 2 * chunk; // 8 MiB
        let mid_span_res = 0xB203usize;
        let sh_mid_span =
            Shadow::unbacked(mid_span_start, std::ptr::null_mut(), mid_span_len, false);

        register(heap_res, heap_base, heap_len);
        register(inner_res, inner_start, inner_len);
        register(mid_span_res, mid_span_start, mid_span_len);
        {
            let mut span = BUFFERS_SPAN.write().unwrap();
            span.get_mut(&(heap_base, heap_res)).unwrap().shadow = Some(sh_heap.clone());
            span.get_mut(&(mid_span_start, mid_span_res)).unwrap().shadow =
                Some(sh_mid_span.clone());
        }
        {
            let mut small = BUFFERS_SHARDS[inner_shard].write().unwrap();
            small.get_mut(&(inner_start, inner_res)).unwrap().shadow = Some(sh_inner.clone());
        }

        // 1. 先预热外层单块前段 `[c2, inner_start)`，再查内层与后段：三段各得精确最内层缓冲。
        assert!(Arc::ptr_eq(&find(c2 + 0x1000, 0x1000).unwrap(), &sh_heap));
        assert!(Arc::ptr_eq(&find(inner_start + 0x1000, 0x1000).unwrap(), &sh_inner));
        assert!(Arc::ptr_eq(&find(inner_end + 0x1000, 0x1000).unwrap(), &sh_heap));

        // 2. 跨内层边界的查询（起于内层内、止于内层外）必须落回外层大堆，且不破坏内层槽。
        assert!(Arc::ptr_eq(&find(inner_end - 0x2000, 0x8000).unwrap(), &sh_heap));
        assert!(Arc::ptr_eq(&find(inner_start - 0x2000, 0x8000).unwrap(), &sh_heap));

        // 3. 三段均已预热，后续同段内滚动偏移全部零 `BUFFERS_R` 命中且不互遮。
        let acq_before = TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get);
        assert!(Arc::ptr_eq(&find(c2 + 0x8_0000, 0x2000).unwrap(), &sh_heap));
        assert!(Arc::ptr_eq(&find(inner_start + 0x2_0000, 0x2000).unwrap(), &sh_inner));
        assert!(Arc::ptr_eq(&find(inner_end + 0x10_0000, 0x2000).unwrap(), &sh_heap));
        assert!(Arc::ptr_eq(&peek(inner_start + 0x3_0000, 0x1000).unwrap(), &sh_inner));
        assert_eq!(TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get) - acq_before, 0);

        // 4. 跨块内层缓冲前/中/后均返回精确最内层缓冲（`SpanMultiOnly` 不被外层 64 MiB 遮挡）。
        assert!(Arc::ptr_eq(&find(heap_base + chunk, 2 * chunk).unwrap(), &sh_heap));
        assert!(Arc::ptr_eq(&find(mid_span_start, 2 * chunk).unwrap(), &sh_mid_span));
        assert!(Arc::ptr_eq(&find(heap_base + 11 * chunk, 2 * chunk).unwrap(), &sh_heap));
        // 确认单块查询落在跨块内层缓冲内时同样命中 `sh_mid_span`。
        assert!(Arc::ptr_eq(&find(mid_span_start + 0x4000, 0x1000).unwrap(), &sh_mid_span));

        // 5. 在已缓存的后段 `[inner_end, c2 + 4 MiB)` 内动态注册新内层缓冲：
        //    `SHARD_EPOCH[inner_shard]` 推进必须令旧外层区间立即失效，立刻返回新内层缓冲。
        let late_start = inner_end + 0x10_0000;
        let late_len = 0x2_0000;
        let late_res = 0xB204usize;
        let sh_late = Shadow::unbacked(late_start, std::ptr::null_mut(), late_len, false);
        register(late_res, late_start, late_len);
        {
            let mut small = BUFFERS_SHARDS[inner_shard].write().unwrap();
            small.get_mut(&(late_start, late_res)).unwrap().shadow = Some(sh_late.clone());
        }
        assert!(
            Arc::ptr_eq(&find(late_start + 0x1000, 0x1000).unwrap(), &sh_late),
            "动态注册新内层缓冲后，先前缓存的外层区间必须立即失效"
        );
        assert!(Arc::ptr_eq(&peek(late_start + 0x2000, 0x1000).unwrap(), &sh_late));

        // 清理全部注册条目。
        unregister(late_res, late_start);
        unregister(inner_res, inner_start);
        unregister(mid_span_res, mid_span_start);
        unregister(heap_res, heap_base);
    }

    /// 验证 `buffer_epochs(address)` 在全部 5 条 `Shadow::invalidate()` 路径
    /// （`exact`、`register`、`unregister`、`in_place_let_go` 非空、`let_go_idle`）均推进可观测纪元。
    #[test]
    fn buffer_epochs_closes_all_five_invalidation_paths() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU64;
        use super::{
            BUFFERS_SHARDS, BUFFERS_SPAN, BUFFERS_SPAN_EPOCH, EXACT, LOOSE_SHARDS, Shadow,
            buffer_epochs, evict_loose_shard_locked, in_place_let_go, sweep_exact_locked,
        };

        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let chunk = 1u64 << BUFFER_CHUNK_SHIFT;
        let base = 0x7EC0_0000_0000u64;

        // 路径 1 & 2：`register` 覆写与 `unregister`（覆盖单块 `BUFFERS_SHARDS` 与跨块 `BUFFERS_SPAN`）。
        let s_addr = base;
        let s_res = 0xB301usize;
        let s_shard = chunk_shard(s_addr >> BUFFER_CHUNK_SHIFT);
        let sh_s1 = Shadow::unbacked(s_addr, std::ptr::null_mut(), 0x1_0000, false);
        register(s_res, s_addr, 0x1_0000);
        BUFFERS_SHARDS[s_shard].write().unwrap().get_mut(&(s_addr, s_res)).unwrap().shadow =
            Some(sh_s1.clone());
        let ep_before_reg = buffer_epochs(s_addr);
        register(s_res, s_addr, 0x2_0000);
        assert!(sh_s1.is_invalidated());
        assert_ne!(buffer_epochs(s_addr).1, ep_before_reg.1, "register 覆写须推进分片纪元");

        let sh_s2 = Shadow::unbacked(s_addr, std::ptr::null_mut(), 0x2_0000, false);
        BUFFERS_SHARDS[s_shard].write().unwrap().get_mut(&(s_addr, s_res)).unwrap().shadow =
            Some(sh_s2.clone());
        let ep_before_unreg = buffer_epochs(s_addr);
        unregister(s_res, s_addr);
        assert!(sh_s2.is_invalidated());
        assert_ne!(buffer_epochs(s_addr).1, ep_before_unreg.1, "unregister 须推进分片纪元");

        // 跨块大缓冲的 `register`/`unregister` 须同时推进 `BUFFERS_SPAN_EPOCH` 及覆盖首尾分片纪元。
        let span_addr = base + 2 * chunk;
        let span_len = 3 * chunk;
        let span_tail = span_addr + 2 * chunk + 0x1000;
        let span_res = 0xB302usize;
        let sh_span = Shadow::unbacked(span_addr, std::ptr::null_mut(), span_len, false);
        let span_ep0 = BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire);
        register(span_res, span_addr, span_len);
        assert!(BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire) > span_ep0);
        BUFFERS_SPAN.write().unwrap().get_mut(&(span_addr, span_res)).unwrap().shadow =
            Some(sh_span.clone());
        let ep_span_head = buffer_epochs(span_addr);
        let ep_span_tail = buffer_epochs(span_tail);
        let span_ep1 = BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire);
        unregister(span_res, span_addr);
        assert!(sh_span.is_invalidated());
        assert!(BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire) > span_ep1);
        assert_ne!(buffer_epochs(span_addr).1, ep_span_head.1);
        assert_ne!(buffer_epochs(span_tail).1, ep_span_tail.1);

        // 路径 3：`in_place_let_go` 非空拆迁（同时验证单块缓冲、跨块缓冲与 `LOOSE` 窗口）。
        let ip_small_addr = base + 6 * chunk;
        let ip_small_res = 0xB303usize;
        let ip_small_shard = chunk_shard(ip_small_addr >> BUFFER_CHUNK_SHIFT);
        let sh_ip_small = Shadow::unbacked_in_place(ip_small_addr, 0x1_0000);
        register(ip_small_res, ip_small_addr, 0x1_0000);
        BUFFERS_SHARDS[ip_small_shard]
            .write()
            .unwrap()
            .get_mut(&(ip_small_addr, ip_small_res))
            .unwrap()
            .shadow = Some(sh_ip_small.clone());
        let ep_ip_small = buffer_epochs(ip_small_addr);
        assert_eq!(in_place_let_go(ip_small_addr, 0x1_0000), 1);
        assert!(sh_ip_small.is_invalidated());
        assert_ne!(buffer_epochs(ip_small_addr).1, ep_ip_small.1, "in_place_let_go 单块须推进分片纪元");
        unregister(ip_small_res, ip_small_addr);

        let ip_span_addr = base + 8 * chunk;
        let ip_span_len = 2 * chunk;
        let ip_span_tail = ip_span_addr + chunk + 0x1000;
        let ip_span_res = 0xB304usize;
        let sh_ip_span = Shadow::unbacked_in_place(ip_span_addr, ip_span_len);
        register(ip_span_res, ip_span_addr, ip_span_len);
        BUFFERS_SPAN
            .write()
            .unwrap()
            .get_mut(&(ip_span_addr, ip_span_res))
            .unwrap()
            .shadow = Some(sh_ip_span.clone());
        let ep_ip_span_head = buffer_epochs(ip_span_addr);
        let ep_ip_span_tail = buffer_epochs(ip_span_tail);
        let span_ep_ip = BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire);
        assert_eq!(in_place_let_go(ip_span_addr, 0x1_0000), 1);
        assert!(sh_ip_span.is_invalidated());
        assert!(BUFFERS_SPAN_EPOCH.0.load(Ordering::Acquire) > span_ep_ip);
        assert_ne!(buffer_epochs(ip_span_addr).1, ep_ip_span_head.1);
        assert_ne!(buffer_epochs(ip_span_tail).1, ep_ip_span_tail.1);
        unregister(ip_span_res, ip_span_addr);

        let ip_loose_addr = base + 12 * chunk;
        let ip_loose_shard = chunk_shard(ip_loose_addr >> BUFFER_CHUNK_SHIFT);
        let sh_ip_loose = Shadow::unbacked_in_place(ip_loose_addr, chunk);
        LOOSE_SHARDS[ip_loose_shard]
            .write()
            .unwrap()
            .insert((ip_loose_addr, chunk), sh_ip_loose.clone());
        let ep_ip_loose = buffer_epochs(ip_loose_addr);
        assert_eq!(in_place_let_go(ip_loose_addr, 0x1_0000), 1);
        assert!(sh_ip_loose.is_invalidated());
        assert_ne!(buffer_epochs(ip_loose_addr).2, ep_ip_loose.2, "in_place_let_go 宽松窗口须推进 loose 纪元");

        // 路径 4：`let_go_idle` 宽松窗口淘汰。
        let idle_addr = base + 14 * chunk;
        let idle_shard = chunk_shard(idle_addr >> BUFFER_CHUNK_SHIFT);
        let sh_idle = Shadow::unbacked(idle_addr, std::ptr::null_mut(), chunk, false);
        let idle_key = (idle_addr, chunk);
        {
            let mut map = LOOSE_SHARDS[idle_shard].write().unwrap();
            map.insert(idle_key, sh_idle.clone());
            let ep_idle_before = buffer_epochs(idle_addr);
            let removed = evict_loose_shard_locked(
                idle_shard,
                &mut map,
                &[(idle_shard, idle_key, false)],
                0,
                true,
                |_, _| true,
                |s| Arc::ptr_eq(s, &sh_idle),
            );
            assert_eq!(removed.len(), 1);
            assert!(sh_idle.is_invalidated());
            assert_ne!(buffer_epochs(idle_addr).2, ep_idle_before.2, "let_go_idle 须推进 loose 纪元");
        }

        // 路径 5：`exact` 视图淘汰清扫（推进 `EXACT_EPOCH` -> `buffer_epochs().0`）。
        let exact_addr = base + 16 * chunk + 0x100;
        let exact_len = 0x400u64;
        let sh_exact = Shadow::unbacked(exact_addr, std::ptr::null_mut(), exact_len, false);
        {
            let mut map = EXACT.write().unwrap();
            map.insert((exact_addr, exact_len), (sh_exact.clone(), AtomicU64::new(1)));
            let ep_exact_before = buffer_epochs(exact_addr);
            let evicted =
                sweep_exact_locked(&mut map, 1024, 512, 256, |s| Arc::ptr_eq(s, &sh_exact));
            assert_eq!(evicted.len(), 1);
            assert!(sh_exact.is_invalidated());
            let ep_exact_after = buffer_epochs(exact_addr);
            assert_ne!(ep_exact_after.0, ep_exact_before.0, "exact 淘汰须推进 EXACT_EPOCH (.0)");
            assert_eq!(ep_exact_after.1, ep_exact_before.1);
            assert_eq!(ep_exact_after.2, ep_exact_before.2);
        }
    }

    /// 验证单块 `LOOSE` 窗口在 `FOUND_SPANS` 预热后可覆盖同块空隙的滚动偏移且零 `BUFFERS_R` 读锁，
    /// 同时绝不泄漏给 `shadow::peek`，并在注册新缓冲或窗口驱逐后立即失效。
    #[test]
    fn found_spans_loose_span_zero_lock_and_peek_isolation() {
        use std::sync::Arc;
        use super::{
            BUFFERS_SHARDS, LOOSE_SHARDS, Shadow, TEST_BUFFERS_R_ACQ, clear_found_spans,
            evict_loose_shard_locked, find, peek,
        };

        let _guard = GLOBAL_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_found_spans();

        let chunk = 1u64 << BUFFER_CHUNK_SHIFT;
        let cell = 0x7F00_0000_0000u64;
        let shard = chunk_shard(cell >> BUFFER_CHUNK_SHIFT);
        let sh_loose = Shadow::unbacked(cell, std::ptr::null_mut(), chunk, false);

        // 在该块后半放置一个已注册单块缓冲，验证 `SingleChunkLoose` 安全区间自动裁剪到该缓冲之前。
        let buf_start = cell + 0x20_0000;
        let buf_len = 0x4_0000;
        let buf_res = 0xB401usize;
        let sh_buf = Shadow::unbacked(buf_start, std::ptr::null_mut(), buf_len, false);
        register(buf_res, buf_start, buf_len);
        BUFFERS_SHARDS[shard]
            .write()
            .unwrap()
            .get_mut(&(buf_start, buf_res))
            .unwrap()
            .shadow = Some(sh_buf.clone());
        LOOSE_SHARDS[shard].write().unwrap().insert((cell, chunk), sh_loose.clone());

        // 1. 首次在空隙 `[cell, buf_start)` 内查询，预热 `SingleChunkLoose`。
        let first = find(cell + 0x1000, 0x400).expect("warm loose find");
        assert!(Arc::ptr_eq(&first, &sh_loose));

        // 2. 默认 4 MiB 窗口模式下，同空隙内滚动偏移命中 `FOUND_SPANS` 且零 `BUFFERS_R` 读锁。
        let acq_before = TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get);
        for off in [0x2000u64, 0x8_0000, 0x1F_0000] {
            let got = find(cell + off, 0x1000).expect("warm rolling loose find");
            assert!(Arc::ptr_eq(&got, &sh_loose));
        }
        assert_eq!(
            TEST_BUFFERS_R_ACQ.with(std::cell::Cell::get) - acq_before,
            0,
            "LOOSE 空隙内滚动偏移在预热后必须命中 FOUND_SPANS 且零 BUFFERS_R 读锁"
        );

        // 3. `peek` 必须跳过 `SingleChunkLoose`，对无注册缓冲的地址严格返回 `None`。
        assert!(peek(cell + 0x2000, 0x1000).is_none(), "peek 绝不得返回 LOOSE 窗口");
        // 落在右侧已注册缓冲内时不被左侧 `SingleChunkLoose` 遮挡，精确返回 `sh_buf`。
        assert!(Arc::ptr_eq(&find(buf_start + 0x1000, 0x1000).unwrap(), &sh_buf));

        // 4. 在原空隙内动态注册新缓冲 -> `SHARD_EPOCH` 推进令 `SingleChunkLoose` 立即失效。
        let new_start = cell + 0x4_0000;
        let new_len = 0x2_0000;
        let new_res = 0xB402usize;
        let sh_new = Shadow::unbacked(new_start, std::ptr::null_mut(), new_len, false);
        register(new_res, new_start, new_len);
        BUFFERS_SHARDS[shard]
            .write()
            .unwrap()
            .get_mut(&(new_start, new_res))
            .unwrap()
            .shadow = Some(sh_new.clone());
        assert!(Arc::ptr_eq(&find(new_start + 0x1000, 0x1000).unwrap(), &sh_new));

        // 5. 驱逐宽松窗口并清理测试条目，确认 `LOOSE_EPOCH` 递增与对象失效。
        {
            let mut map = LOOSE_SHARDS[shard].write().unwrap();
            let removed = evict_loose_shard_locked(
                shard,
                &mut map,
                &[(shard, (cell, chunk), false)],
                0,
                true,
                |_, _| true,
                |s| Arc::ptr_eq(s, &sh_loose),
            );
            assert_eq!(removed.len(), 1);
        }
        assert!(sh_loose.is_invalidated());
        unregister(new_res, new_start);
        unregister(buf_res, buf_start);
    }

    /// 验证 `plan_stale_runs` 4 KiB 子页世代跳过与单遍融合 `plan_refresh_if_changed`：
    /// 同一 64 KiB 页内邻近 4 KiB 改写不得拖累干净子页重复扫描，且全页补齐后自动晋升并清理稀疏条目。
    #[test]
    fn plan_stale_runs_4k_subpage_skips_clean_neighbors_and_fused_plan_skips_clean() {
        use super::{KERNEL_PAGE, PAGE, Shadow};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const LEN: usize = 2 * PAGE;
        // SAFETY: 测试用写监视客体内存。
        let region = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(region != 0 && region.is_multiple_of(PAGE));
        // SAFETY: 已提交测试内存，预填充不同字节。
        unsafe { std::ptr::write_bytes(region as *mut u8, 0x11, LEN) };
        let mut backing = vec![0u8; LEN];
        let shadow = Shadow::unbacked(region as u64, backing.as_mut_ptr(), LEN as u64, true);

        // 1. 先仅刷新第 0 页的 4 KiB 子页 0 与子页 2（模拟超过 16 个非整页子区间后被挤出 RangedCache）。
        let sub0 = region;
        let sub1 = region + KERNEL_PAGE;
        let sub2 = region + 2 * KERNEL_PAGE;
        assert_eq!(shadow.update(sub0, KERNEL_PAGE), KERNEL_PAGE);
        assert_eq!(shadow.update(sub2, KERNEL_PAGE), KERNEL_PAGE);
        // 写入 20 个不同第二页微小非整页区间，将 sub0/sub2 挤出 16 槽 RangedCache。
        for i in 0..20usize {
            let a = region + PAGE + i * 256 + 16;
            assert_eq!(shadow.update(a, 64), 64);
        }
        // 只改写邻近子页 sub1（同属第 0 个 64 KiB 页）！
        // SAFETY: 已提交测试内存。
        unsafe { (sub1 as *mut u8).write_volatile(0x99) };
        crate::watch::ask_once(&[(region, region + LEN)]);

        // 单遍融合规划：sub0 与 sub2 经 4 KiB 子页世代 + parts_written 应直接被快筛跳过！
        let p_clean = shadow.plan_refresh_if_changed(&[(sub0, sub0 + KERNEL_PAGE), (sub2, sub2 + KERNEL_PAGE)]);
        assert_eq!(p_clean.skipped_spans, 2);
        assert!(p_clean.chunks.is_empty());
        assert!(p_clean.per_span.is_empty());

        // 改写 sub0 后再融合规划：仅 sub0 产出 4 KiB 脏切片，sub2 仍跳过。
        // SAFETY: 已提交测试内存。
        unsafe { (sub0 as *mut u8).write_volatile(0x77) };
        crate::watch::ask_once(&[(region, region + LEN)]);
        let p_mixed = shadow.plan_refresh_if_changed(&[(sub0, sub0 + KERNEL_PAGE), (sub2, sub2 + KERNEL_PAGE)]);
        assert_eq!(p_mixed.skipped_spans, 1);
        assert_eq!(p_mixed.per_span, vec![(sub0, sub0 + KERNEL_PAGE, KERNEL_PAGE)]);
        assert_eq!(p_mixed.chunks.len(), 1);
        assert_eq!((p_mixed.chunks[0].from, p_mixed.chunks[0].to), (sub0, sub0 + KERNEL_PAGE));
        let _ = shadow.execute_refresh_chunk(&p_mixed.chunks[0]);
        assert_eq!(backing[0], 0x77);

        // 整页刷新第 0 页剩余未取样区域：应跳过已干净的 sub0 与 sub2，并自动晋升清空稀疏条目。
        let p_whole = shadow.plan_refresh_if_changed(&[(region, region + PAGE)]);
        assert_eq!(p_whole.skipped_spans, 0);
        let planned_bytes: usize = p_whole.chunks.iter().map(|c| c.len()).sum();
        assert_eq!(
            planned_bytes,
            PAGE - 2 * KERNEL_PAGE,
            "整页补刷应精确跳过已干净的 sub0 与 sub2（省去 8 KiB 无效扫描）"
        );
        for c in &p_whole.chunks {
            let _ = shadow.execute_refresh_chunk(c);
        }
        assert_eq!(backing[KERNEL_PAGE], 0x99);
        assert!(
            shadow
                .copied
                .lock()
                .unwrap()
                .sub_pages
                .as_ref()
                .is_none_or(|m| !m.contains_key(&0)),
            "整页刷新后第 0 页稀疏子页条目应自动回收"
        );

        crate::watch::ask_once_end();
        crate::watch::title_memory_freed(region, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn card_physical_byte_accounting_and_drop_tail_refcount_exclusivity() {
        use super::{
            AtomicU64, PIECE, Shadow, adjust_counter, card_shared_physical_bytes,
            card_uav_expected_bytes, card_uav_physical_bytes,
        };
        use std::sync::Arc;
        use std::sync::atomic::Ordering;

        // 1. <= 256 KiB 走 SPARE_UAV 分桶（64K/128K/256K）；> 256 KiB 直通 64 KiB 精确对齐，杜绝 2 的幂膨胀。
        assert_eq!(card_uav_expected_bytes(1), 64 << 10);
        assert_eq!(card_uav_expected_bytes(64 << 10), 64 << 10);
        assert_eq!(card_uav_expected_bytes(100 << 10), 128 << 10);
        assert_eq!(card_uav_expected_bytes(256 << 10), 256 << 10);
        assert_eq!(card_uav_expected_bytes((256 << 10) + 1), 320 << 10);
        assert_eq!(card_uav_expected_bytes((4 << 20) + (100 << 10)), (4 << 20) + (128 << 10));
        assert_eq!(card_uav_expected_bytes((8 << 20) + (100 << 10)), (8 << 20) + (128 << 10));

        assert_eq!(card_uav_physical_bytes(100 << 10, 128 << 10), 128 << 10);
        assert_eq!(card_uav_physical_bytes((4 << 20) + 1, 0), (4 << 20) + PIECE as u64);
        assert_eq!(card_shared_physical_bytes(100 << 10, 128 << 10), 128 << 10);
        assert_eq!(card_shared_physical_bytes(100 << 10, 0), 128 << 10);

        // 2. 原子计数器预占修正严格守恒、不漂移不下溢。
        let counter = AtomicU64::new(0);
        counter.fetch_add(128 << 10, Ordering::Relaxed);
        adjust_counter(&counter, 128 << 10, 192 << 10);
        assert_eq!(counter.load(Ordering::Relaxed), 192 << 10);
        adjust_counter(&counter, 192 << 10, 64 << 10);
        assert_eq!(counter.load(Ordering::Relaxed), 64 << 10);
        counter.fetch_sub(64 << 10, Ordering::Relaxed);
        assert_eq!(counter.load(Ordering::Relaxed), 0);

        // 3. 验证尾部字段析构顺序：先 Drop 的字段（模拟 `Shadow::buffer`）释放后，尾部回池守卫所见引用计数严格等于 1。
        struct TailGuard(Option<Arc<u32>>, Arc<AtomicU64>);
        impl Drop for TailGuard {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    self.1.store(Arc::strong_count(&h) as u64, Ordering::Relaxed);
                }
            }
        }
        struct Holder {
            buffer: Arc<u32>,
            tail: Option<TailGuard>,
        }
        impl Drop for Holder {
            fn drop(&mut self) {
                self.tail.as_mut().unwrap().0 = Some(self.buffer.clone());
            }
        }
        let observed = Arc::new(AtomicU64::new(0));
        {
            let _h = Holder {
                buffer: Arc::new(7),
                tail: Some(TailGuard(None, observed.clone())),
            };
        }
        assert_eq!(observed.load(Ordering::Relaxed), 1);

        // 4. 若宿主 GPU 可用，实测 `Shadow` 析构走 `return_on_drop` 将卡侧 <= 256 KiB UAV 缓冲以 `references == 1` 完整回池。
        if let Some(h) = crate::host::host()
            && let Some((buf, alloc)) = h.take_card_uav_buffer(100 << 10)
        {
            assert_eq!(alloc, 128 << 10);
            assert_eq!(crate::host::references(&buf), 1);
            let mut s = Shadow::new(buf, std::ptr::null_mut(), 0, 0x1000_0000, 100 << 10);
            s.retired_for_gpu.store(true, Ordering::Release);
            s.card = Some(super::Card {
                cpu: super::CardCpu::Direct,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: 100 << 10,
                counted_bytes: 0,
                by_address_bytes: 0,
                cpu_shared_alloc: 0,
                uav_alloc: alloc,
                card_shared_alloc: (0, 0),
            });
            drop(s);
            if let Some((buf2, alloc2)) = h.take_card_uav_buffer(100 << 10) {
                assert_eq!(alloc2, 128 << 10);
                assert_eq!(crate::host::references(&buf2), 1);
                drop(buf2);
            }
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = Vec::new();
    for_each_buffer_map_read(|map| {
        all.extend(map.values().filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len))));
    });
    for_each_loose_shard_read(|loose| {
        all.extend(loose.values().map(|s| (s.gpu, s.start, s.len)));
    });
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
