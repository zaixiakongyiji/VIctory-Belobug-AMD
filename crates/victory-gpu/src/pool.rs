//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a large texture / staging block; pieces of more than half of one
/// are not pooled (with blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// 独立小纹理池单块大小：16 MiB（64 KiB 对齐×256，WDDM 归还粒度细 4×，彻底避免小常驻贴图钉死 64 MiB 大块）。
pub(crate) const BLOCK_SMALL: u64 = 16 << 20;
/// 路由至 `TEXTURES_SMALL` 小纹理池的字节上限（`<= 256 KiB` 归小池，`> 256 KiB` 归 64 MiB 大池）。
pub(crate) const SMALL_TEX_MAX: u64 = 256 << 10;
/// 编码 `Hosted::pool_block` 时的最高位标志：置位表示 `TEXTURES_SMALL` 块号，清零表示 `TEXTURES` 大块号。
pub(crate) const POOL_BLOCK_SMALL_BIT: u32 = 1 << 31;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
#[cfg(test)]
const STAGING_KEPT: usize = 8;
/// 充裕内存主机（`!limited_host_ram()`）保留的 64 MiB staging 块上限（12 × 64 MiB = 768 MiB），
/// 覆盖跨区大纹理上传突发；16 GB RAM 主机仍由 `staging_spares_for` 严格限为 `<= 4`（256 MiB）。
const STAGING_KEPT_ABUNDANT: usize = 12;
/// How many empty 64 MiB large texture blocks are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
/// How many empty 16 MiB small texture blocks are kept now.
static SPARES_SMALL: AtomicUsize = AtomicUsize::new(1);
/// How many empty 64 MiB system-RAM staging blocks are kept now（与显存 `SPARES` 独立，防 `rested()` 二次钳位）。
static SPARES_STAGING: AtomicUsize = AtomicUsize::new(SPARE);

/// 判断纹理对齐后尺寸是否路由至独立 16 MiB 小纹理池（`<= 256 KiB`）。
#[inline]
pub(crate) const fn is_small_texture_size(size: u64) -> bool {
    size > 0 && size <= SMALL_TEX_MAX
}

/// 将 `(块索引, 是否小纹理池)` 编码为 `Hosted::pool_block` 使用的紧凑 `u32`（`u32::MAX` 保留表非池化）。
#[inline]
pub(crate) fn encode_pool_block(block: usize, is_small: bool) -> u32 {
    let Ok(idx) = u32::try_from(block) else {
        return u32::MAX;
    };
    if idx >= (POOL_BLOCK_SMALL_BIT - 1) {
        return u32::MAX;
    }
    if is_small {
        idx | POOL_BLOCK_SMALL_BIT
    } else {
        idx
    }
}

/// 解码 `Hosted::pool_block` 为 `(是否小纹理池, 块索引)`；`u32::MAX` 返回 `None`。
#[inline]
pub(crate) fn decode_pool_block(encoded: u32) -> Option<(bool, usize)> {
    if encoded == u32::MAX {
        return None;
    }
    let is_small = (encoded & POOL_BLOCK_SMALL_BIT) != 0;
    let idx = (encoded & !POOL_BLOCK_SMALL_BIT) as usize;
    Some((is_small, idx))
}

/// `VICTORY_POOL_RECLAIM`: sweep empty 64 MiB texture blocks as soon as VRAM
/// reaches 85 % of budget (even without `VICTORY_RESIDENCY=1`; `0`: as before;
/// on by default).
pub(crate) fn reclaim_on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_RECLAIM") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_RECLAIM").is_none_or(|v| v != "0"))
}

/// Sets the empty texture block limit and sweeps idle upload memory once a second:
/// drops empty-block retention to `0` while raw physical VRAM is in high-pressure
/// hysteresis so drained 64 MiB heaps return to WDDM immediately.
pub(crate) fn room(memory: Option<[u64; 4]>, host_pressure: bool) {
    let raw_high = crate::resource::raw_vram_pressure(memory).is_some_and(|(_, _, high)| high);
    let residency = crate::residency::on();
    let keep_textures = crate::host::keep_freed() && !(residency && host_pressure);
    let policy = crate::residency::vram_policy();
    let tex_limit = spares_for(
        memory,
        keep_textures,
        policy.pool_reclaim_percent,
        policy.pool_spare_kept,
        raw_high,
    );
    let limited_ram = crate::residency::limited_host_ram();
    let small_limit = small_tex_spares_for(tex_limit, raw_high, limited_ram);
    // `STAGING` 位于系统内存（非显存），其留存上限独立写入 `SPARES_STAGING`，
    // 绝不受显存 `SPARES`（16 GB 档 6 块或 `raw_high` 0 块）二次钳位；
    // 16 GB RAM 基线仍由 `staging_spares_for` 严守 `<= 4` 块（256 MiB），紧绷/压力立即清零或降至 1 块。
    let stage_base = if keep_textures { STAGING_KEPT_ABUNDANT } else { SPARE };
    let staging_limit = staging_spares(
        stage_base,
        host_pressure,
        crate::residency::critical_commit(),
        crate::host::is_shared_tight(),
    );
    SPARES.store(tex_limit, Ordering::Relaxed);
    SPARES_SMALL.store(small_limit, Ordering::Relaxed);
    SPARES_STAGING.store(staging_limit, Ordering::Relaxed);
    let tick = now();
    let sweep_tex = residency || raw_high || (reclaim_on() && tex_limit < policy.pool_spare_kept);
    // 严格遵守“先释大池锁再取小池锁”零嵌套原则，且淘汰的空堆一律移出锁外析构，杜绝持锁 WDDM 等待。
    let mut drop_large = Vec::new();
    if sweep_tex && let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, tex_limit, true);
        let (whole, frag) = pool.spare_and_fragmented_room();
        record_large_tex_room(whole, frag);
        record_large_totals(&pool);
        drop_large = pool.take_evicted();
    }
    drop(drop_large);
    let mut drop_small = Vec::new();
    if sweep_tex && let Ok(mut pool) = TEXTURES_SMALL.try_lock() {
        pool.reclaim(tick, small_limit, true);
        let (whole, frag) = pool.spare_and_fragmented_room();
        record_small_tex_room(whole, frag);
        record_small_totals(&pool);
        drop_small = pool.take_evicted();
    }
    drop(drop_small);
    let mut drop_staging = Vec::new();
    if let Ok(mut pool) = STAGING.try_lock() {
        pool.reclaim(tick, staging_limit, true);
        LAST_STAGING_TOTAL.store(pool.total_bytes(), Ordering::Relaxed);
        drop_staging = pool.take_evicted();
    }
    drop(drop_staging);
}

/// 16 MiB 小纹理池整块空闲保留上限：原始显存高压归零；16 GB RAM 基线至多 1 块（16 MiB）；充裕内存至多 2 块（32 MiB）。
fn small_tex_spares_for(large_limit: usize, raw_high: bool, limited_ram: bool) -> usize {
    if raw_high || large_limit == 0 {
        0
    } else if limited_ram {
        large_limit.min(1)
    } else {
        large_limit.min(2)
    }
}

fn staging_spares_for(
    limit: usize,
    host_pressure: bool,
    critical_commit: bool,
    shared_tight: bool,
    limited_ram: bool,
) -> usize {
    if critical_commit || shared_tight {
        0
    } else if host_pressure {
        limit.min(1)
    } else if limited_ram {
        limit.min(4)
    } else {
        limit.min(STAGING_KEPT_ABUNDANT)
    }
}

fn staging_spares(limit: usize, host_pressure: bool, critical_commit: bool, shared_tight: bool) -> usize {
    staging_spares_for(
        limit,
        host_pressure,
        critical_commit,
        shared_tight,
        crate::residency::limited_host_ram(),
    )
}

/// Empty-block retention cap: drops to `0` under raw physical VRAM hysteresis
/// so drained whole-empty 64 MiB heaps return to WDDM immediately and
/// `ripe.ahead` pre-allocation pauses.
fn spares_for(
    memory: Option<[u64; 4]>,
    keep: bool,
    reclaim_pct: u64,
    spare_kept: usize,
    raw_high: bool,
) -> usize {
    if raw_high {
        return 0;
    }
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * u128::from(reclaim_pct) => {
            spare_kept.min(SPARE_KEPT)
        }
        _ => SPARE,
    }
}

#[cfg(test)]
fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    spares_for(memory, keep, crate::host::VRAM_EVICT_SOFT_PCT, SPARE_KEPT, false)
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;
const STAGING_REST: u64 = 250;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn now_small() -> Ripe {
        let (started, finished) = crate::host::submissions();
        Ripe { started, finished, ahead: ahead().min(SPARES_SMALL.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// Finds the smallest free span in this block that holds `len` bytes at a
    /// multiple of `align` (tie-breaking by lowest offset), returning
    /// `(range_start, range_size, aligned_offset)`.
    fn best_fit(&self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        if len == 0 {
            return None;
        }
        let align = align.max(1);
        let mut best: Option<(u64, u64, u64)> = None;
        for (&start, &size) in &self.0 {
            if size < len {
                continue;
            }
            let Some(at) = start.checked_next_multiple_of(align) else {
                continue;
            };
            let Some(end) = at.checked_add(len) else {
                continue;
            };
            if end <= start.saturating_add(size) {
                if size == len && at == start {
                    return Some((start, size, at));
                }
                match best {
                    Some((best_start, best_size, _)) if (size, start) >= (best_size, best_start) => {}
                    _ => best = Some((start, size, at)),
                }
            }
        }
        best
    }

    /// Carves `[at, at + len)` out of the known free range `(start, size)`.
    fn take_at(&mut self, start: u64, size: u64, at: u64, len: u64) -> u64 {
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        at
    }

    /// Best-fit place for `len` bytes at a multiple of `align`.
    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.best_fit(len, align)?;
        Some(self.take_at(start, size, at, len))
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// Total free bytes currently available in `free` (excluding resting pieces).
    free_bytes: u64,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// 单块字节大小（大纹理/staging 为 `64 MiB`，小纹理池为 `16 MiB`）。
    block_size: u64,
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// Bytes reserved by pieces, including those still resting after release.
    unavailable: u64,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// 本池绑定的动态整块空闲上限（大纹理 `SPARES` / 小纹理 `SPARES_SMALL` / 暂存 `SPARES_STAGING`）。
    spares: &'static AtomicUsize,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
    rest: u64,
    /// 已从 `blocks` 移出但尚未析构的整空块，由调用方在释放池锁后统一析构（避免锁内触发 WDDM 堆释放阻塞）。
    evicted: Vec<B>,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Self::with_block_size(BLOCK, most, REST, &SPARES)
    }

    const fn with_rest(most: usize, rest: u64, spares: &'static AtomicUsize) -> Pool<B> {
        Self::with_block_size(BLOCK, most, rest, spares)
    }

    const fn with_block_size(
        block_size: u64,
        most: usize,
        rest: u64,
        spares: &'static AtomicUsize,
    ) -> Pool<B> {
        Pool {
            block_size,
            blocks: Vec::new(),
            resting: VecDeque::new(),
            unavailable: 0,
            spare: 0,
            most,
            spares,
            retry_growth_at: 0,
            rest,
            evicted: Vec::new(),
        }
    }

    /// 取出待锁外析构的已淘汰空块列表（无淘汰时零堆分配）。
    #[inline]
    fn take_evicted(&mut self) -> Vec<B> {
        std::mem::take(&mut self.evicted)
    }

    #[inline]
    fn default_spare_limit(&self) -> usize {
        self.spares.load(Ordering::Relaxed)
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// Picks the best block and free span for `(len, align)`:
    /// 1. Prefer higher-occupancy (smaller `free_bytes`) non-empty ripe blocks
    ///    and their smallest sufficient free span (best-fit), so low-occupancy
    ///    tail 64 MiB heaps stop taking new textures and drain to `whole(BLOCK)`
    ///    to return physical VRAM to WDDM.
    /// 2. When `non_empty_only` is `false`, fall back to whole-empty ripe blocks,
    ///    then (when `ripe.ahead > 0`) to the oldest unripe block.
    /// 3. When `non_empty_only` is `true`, never touch whole-empty blocks and
    ///    never allocate a new WDDM heap.
    fn pick_candidate(
        &self,
        len: u64,
        align: u64,
        ripe: Ripe,
        non_empty_only: bool,
    ) -> Option<(usize, u64, u64, u64)> {
        let mut best_ripe: Option<((bool, u64, u64, usize), (usize, u64, u64, u64))> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block.as_ref() else {
                continue;
            };
            if !ripe.is(block) || block.free_bytes < len {
                continue;
            }
            let is_empty = block.free.whole(self.block_size);
            if non_empty_only && is_empty {
                continue;
            }
            if let Some((best_rank, _)) = best_ripe
                && (is_empty, block.free_bytes) > (best_rank.0, best_rank.1)
            {
                continue;
            }
            let Some((hole_start, hole_size, at)) = block.free.best_fit(len, align) else {
                continue;
            };
            let rank = (is_empty, block.free_bytes, hole_size, i);
            if best_ripe.is_none_or(|(best_rank, _)| rank < best_rank) {
                best_ripe = Some((rank, (i, hole_start, hole_size, at)));
            }
        }
        if let Some((_, picked)) = best_ripe {
            return Some(picked);
        }
        if ripe.ahead > 0 {
            let mut best_unripe: Option<((u64, bool, u64, u64, usize), (usize, u64, u64, u64))> = None;
            for (i, block) in self.blocks.iter().enumerate() {
                let Some(block) = block.as_ref() else {
                    continue;
                };
                if ripe.is(block) || block.free_bytes < len {
                    continue;
                }
                let is_empty = block.free.whole(self.block_size);
                if non_empty_only && is_empty {
                    continue;
                }
                if let Some((best_rank, _)) = best_unripe
                    && (block.made, is_empty, block.free_bytes) > (best_rank.0, best_rank.1, best_rank.2)
                {
                    continue;
                }
                let Some((hole_start, hole_size, at)) = block.free.best_fit(len, align) else {
                    continue;
                };
                let rank = (block.made, is_empty, block.free_bytes, hole_size, i);
                if best_unripe.is_none_or(|(best_rank, _)| rank < best_rank) {
                    best_unripe = Some((rank, (i, hole_start, hole_size, at)));
                }
            }
            if let Some((_, picked)) = best_unripe {
                return Some(picked);
            }
        }
        None
    }

    /// Returns whether any already-occupied block has a free span able to hold
    /// `(len, align)` without allocating a new block or touching whole-empty blocks.
    fn has_non_empty_hole(&self, len: u64, align: u64, ripe: Ripe) -> bool {
        len > 0 && len <= self.block_size && self.pick_candidate(len, align, ripe, true).is_some()
    }

    /// Sub-allocates only from existing non-empty blocks via best-fit clustering:
    /// never calls `make` to create a new WDDM heap and never consumes whole-empty
    /// spare blocks waiting to be returned to WDDM.
    fn take_existing_non_empty(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
    ) -> Option<(Piece, B, bool)> {
        if len == 0 || len > self.block_size {
            return None;
        }
        self.rested(now);
        let (i, hole_start, hole_size, at) = self.pick_candidate(len, align, ripe, true)?;
        let start = {
            let block = self.blocks[i].as_mut()?;
            let start = block.free.take_at(hole_start, hole_size, at, len);
            block.free_bytes -= len;
            start
        };
        self.unavailable += len;
        if ripe.ahead > 0 && !ripe.is(self.blocks[i].as_ref()?) {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { self.block_size } else { self.block_size / 2 } {
            return None;
        }
        self.rested(now);
        let found = self.pick_candidate(len, align, ripe, false).and_then(|(i, hole_start, hole_size, at)| {
            let block = self.blocks[i].as_mut()?;
            let start = block.free.take_at(hole_start, hole_size, at, len);
            block.free_bytes -= len;
            Some((i, start))
        });
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                let block = self.blocks[i].as_mut()?;
                let (hole_start, hole_size, at) = block.free.best_fit(len, align)?;
                let start = block.free.take_at(hole_start, hole_size, at, len);
                block.free_bytes -= len;
                (i, start)
            }
        };
        self.unavailable += len;
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let mut empty = 0usize;
            let mut ripe_free_bytes = 0u64;
            for b in self.blocks.iter().flatten() {
                if b.free.whole(self.block_size) {
                    empty += 1;
                }
                if ripe.is(b) {
                    ripe_free_bytes = ripe_free_bytes.saturating_add(b.free_bytes);
                }
            }
            // 已有整空块且现有熟块空洞总量已覆盖 `ahead * block_size` 时停止继续预建空堆，
            // 避免显存刚退出高压滞回就在数 GiB 可复用空洞上连建多块 64 MiB 空堆引发乒乓。
            let ahead_target = (ripe.ahead as u64).saturating_mul(self.block_size);
            let need_ahead = empty == 0 || ripe_free_bytes < ahead_target;
            if empty < ripe.ahead
                && need_ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (codec-d/cool_fox 08e4574d: a refused 64 MiB block is not asked for
    /// again for each small texture; the blocks there are still used).
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(self.block_size),
            free_bytes: self.block_size,
            used_to: 0,
            made,
            since: crate::host::now_ms(),
        });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + self.rest, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        let limit = self.default_spare_limit();
        self.reclaim(now, limit, false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.free_bytes += piece.len;
                self.unavailable -= piece.len;
                any |= block.free.whole(self.block_size);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(self.block_size)) {
                    spare += 1;
                    if spare > most
                        && let Some(evicted) = block.take()
                    {
                        self.evicted.push(evicted.memory);
                    }
                }
            }
        }
    }

    /// 仅用于高压失衡救灾：先让到期静置块归位，再把全部已整块排空的空闲堆移出返回，
    /// 由调用方在释放池锁后析构，避免在池锁内触发 WDDM 堆销毁抖动。
    fn reclaim_empty_now(&mut self, now: u64) -> (Vec<B>, u64) {
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.free_bytes += piece.len;
                self.unavailable -= piece.len;
            }
        }
        let mut released = Vec::new();
        for slot in &mut self.blocks {
            if slot.as_ref().is_some_and(|b| b.free.whole(self.block_size))
                && let Some(block) = slot.take()
            {
                released.push(block.memory);
            }
        }
        let freed = released.len() as u64 * self.block_size;
        (released, freed)
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    fn total_bytes(&self) -> u64 {
        self.blocks() as u64 * self.block_size
    }

    fn reusable_bytes(&mut self, now: u64) -> u64 {
        // Admission can stop new allocations. Expire resting pieces here
        // too, so it can resume without needing a successful take first.
        self.rested(now);
        self.total_bytes() - self.unavailable
    }

    /// Splits immediately free pool bytes into `(whole_spare_bytes, fragmented_free_bytes)`:
    /// completely empty blocks returnable to WDDM vs. free holes scattered
    /// inside partially occupied blocks (excluding pieces still in `resting`).
    fn spare_and_fragmented_room(&self) -> (u64, u64) {
        let mut whole_spare = 0u64;
        let mut fragmented = 0u64;
        for block in self.blocks.iter().flatten() {
            if block.free.whole(self.block_size) {
                whole_spare += self.block_size;
            } else {
                fragmented += block.free_bytes;
            }
        }
        (whole_spare, fragmented)
    }

    /// 返回各块槽当前的空闲字节快照（仅非空活跃块填入 `free_bytes`，空槽与整块空闲填 `0`），
    /// 供 `resource::let_go_idle` 优先聚块驱逐最接近排空的尾块以促成整块堆归还 WDDM。
    fn block_free_bytes_snapshot(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .map(|slot| match slot {
                Some(b) if !b.free.whole(self.block_size) => b.free_bytes,
                _ => 0,
            })
            .collect()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
/// 专收 `<= 256 KiB` 小贴图与局部 mip 贴图的 16 MiB 独立堆池，彻底隔离常驻小图与 64 MiB 大场景堆。
static TEXTURES_SMALL: Mutex<Pool<ID3D12Heap>> =
    Mutex::new(Pool::with_block_size(BLOCK_SMALL, SPARE_KEPT, REST, &SPARES_SMALL));
static STAGING: Mutex<Pool<Upload>> =
    Mutex::new(Pool::with_rest(STAGING_KEPT_ABUNDANT, STAGING_REST, &SPARES_STAGING));
/// 最近一次采样到的大小双池整块空闲、碎片空洞及总量/占用镜像，供非阻塞清扫与 5 秒遥测在锁竞争时零阻塞回退。
static LAST_TEX_LARGE_WHOLE: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_LARGE_FRAG: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_SMALL_WHOLE: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_SMALL_FRAG: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_LARGE_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_LARGE_UNAVAIL: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_SMALL_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_TEX_SMALL_UNAVAIL: AtomicU64 = AtomicU64::new(0);
static LAST_STAGING_TOTAL: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_large_tex_room(whole: u64, frag: u64) {
    LAST_TEX_LARGE_WHOLE.store(whole, Ordering::Relaxed);
    LAST_TEX_LARGE_FRAG.store(frag, Ordering::Relaxed);
}

#[inline]
fn record_small_tex_room(whole: u64, frag: u64) {
    LAST_TEX_SMALL_WHOLE.store(whole, Ordering::Relaxed);
    LAST_TEX_SMALL_FRAG.store(frag, Ordering::Relaxed);
}

#[inline]
fn record_large_totals<B: Clone>(pool: &Pool<B>) {
    LAST_TEX_LARGE_TOTAL.store(pool.total_bytes(), Ordering::Relaxed);
    LAST_TEX_LARGE_UNAVAIL.store(pool.unavailable, Ordering::Relaxed);
}

#[inline]
fn record_small_totals<B: Clone>(pool: &Pool<B>) {
    LAST_TEX_SMALL_TOTAL.store(pool.total_bytes(), Ordering::Relaxed);
    LAST_TEX_SMALL_UNAVAIL.store(pool.unavailable, Ordering::Relaxed);
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// 大小双纹理池非空块空闲字节快照，供 `resource::let_go_idle` 按池聚块排空稀疏尾块。
pub(crate) struct BlockFreeSnapshot {
    pub(crate) large: Vec<u64>,
    pub(crate) small: Vec<u64>,
}

impl BlockFreeSnapshot {
    /// 按编码块号查询 `(是否小纹理池, 该非空块当前空闲字节)`；非池化或空块返回 `None`。
    #[inline]
    pub(crate) fn free_for(&self, encoded_block: u32) -> Option<(bool, u64)> {
        let (is_small, idx) = decode_pool_block(encoded_block)?;
        let free = if is_small {
            self.small.get(idx).copied().unwrap_or(0)
        } else {
            self.large.get(idx).copied().unwrap_or(0)
        };
        (free > 0).then_some((is_small, free))
    }
}

/// Free bytes in existing texture blocks (64 MiB large + 16 MiB small), excluding
/// reservations and pieces still resting after release（非阻塞 `try_lock`，锁争用时读上次原子镜像，淘汰堆一律锁外析构）。
pub(crate) fn texture_room() -> u64 {
    let t = now();
    let (large, drop_l) = match TEXTURES.try_lock() {
        Ok(mut pool) => {
            let r = pool.reusable_bytes(t);
            record_large_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            let r = pool.reusable_bytes(t);
            record_large_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            LAST_TEX_LARGE_TOTAL
                .load(Ordering::Relaxed)
                .saturating_sub(LAST_TEX_LARGE_UNAVAIL.load(Ordering::Relaxed)),
            Vec::new(),
        ),
    };
    drop(drop_l);
    let (small, drop_s) = match TEXTURES_SMALL.try_lock() {
        Ok(mut pool) => {
            let r = pool.reusable_bytes(t);
            record_small_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            let r = pool.reusable_bytes(t);
            record_small_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            LAST_TEX_SMALL_TOTAL
                .load(Ordering::Relaxed)
                .saturating_sub(LAST_TEX_SMALL_UNAVAIL.load(Ordering::Relaxed)),
            Vec::new(),
        ),
    };
    drop(drop_s);
    large + small
}

/// Splits free texture-pool memory across large (64 MiB) and small (16 MiB) pools
/// into `(whole_spare_bytes, fragmented_free_bytes)`.
pub(crate) fn spare_and_fragmented_room() -> (u64, u64) {
    let t = now();
    let ((lw, lf), drop_l) = {
        let mut pool = lock(&TEXTURES);
        pool.rested(t);
        let r = pool.spare_and_fragmented_room();
        record_large_tex_room(r.0, r.1);
        record_large_totals(&pool);
        (r, pool.take_evicted())
    };
    drop(drop_l);
    let ((sw, sf), drop_s) = {
        let mut pool = lock(&TEXTURES_SMALL);
        pool.rested(t);
        let r = pool.spare_and_fragmented_room();
        record_small_tex_room(r.0, r.1);
        record_small_totals(&pool);
        (r, pool.take_evicted())
    };
    drop(drop_s);
    (lw + sw, lf + sf)
}

/// 非阻塞采样大小双纹理池 `(整块空闲字节, 碎片空洞字节)`；先释大池锁再采小池锁，单锁竞争时各自回退上次缓存值，淘汰堆一律锁外析构。
pub(crate) fn try_spare_and_fragmented_room() -> (u64, u64) {
    let t = now();
    let ((lw, lf), drop_l) = match TEXTURES.try_lock() {
        Ok(mut pool) => {
            pool.rested(t);
            let r = pool.spare_and_fragmented_room();
            record_large_tex_room(r.0, r.1);
            record_large_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            pool.rested(t);
            let r = pool.spare_and_fragmented_room();
            record_large_tex_room(r.0, r.1);
            record_large_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            (
                LAST_TEX_LARGE_WHOLE.load(Ordering::Relaxed),
                LAST_TEX_LARGE_FRAG.load(Ordering::Relaxed),
            ),
            Vec::new(),
        ),
    };
    drop(drop_l);
    let ((sw, sf), drop_s) = match TEXTURES_SMALL.try_lock() {
        Ok(mut pool) => {
            pool.rested(t);
            let r = pool.spare_and_fragmented_room();
            record_small_tex_room(r.0, r.1);
            record_small_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            pool.rested(t);
            let r = pool.spare_and_fragmented_room();
            record_small_tex_room(r.0, r.1);
            record_small_totals(&pool);
            (r, pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            (
                LAST_TEX_SMALL_WHOLE.load(Ordering::Relaxed),
                LAST_TEX_SMALL_FRAG.load(Ordering::Relaxed),
            ),
            Vec::new(),
        ),
    };
    drop(drop_s);
    (lw + sw, lf + sf)
}

/// 非阻塞顺序采样大小双纹理池各非空块的空闲字节分布（零锁嵌套）。
pub(crate) fn try_block_free_bytes() -> BlockFreeSnapshot {
    let large = match TEXTURES.try_lock() {
        Ok(pool) => pool.block_free_bytes_snapshot(),
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().block_free_bytes_snapshot(),
        Err(std::sync::TryLockError::WouldBlock) => Vec::new(),
    };
    let small = match TEXTURES_SMALL.try_lock() {
        Ok(pool) => pool.block_free_bytes_snapshot(),
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().block_free_bytes_snapshot(),
        Err(std::sync::TryLockError::WouldBlock) => Vec::new(),
    };
    BlockFreeSnapshot { large, small }
}

/// 大小双纹理池（64 MiB 大池 / 16 MiB 小池）各自的非空块可复用空洞探测结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DualPoolHoles {
    pub(crate) large: bool,
    pub(crate) small: bool,
}

/// 独立探测大小双纹理池各自既有非空块内是否存在可复用空洞（零锁嵌套、绝不跨池误报）。
pub(crate) fn dual_pool_holes(large_size: u64, small_size: u64, alignment: u64) -> DualPoolHoles {
    if !on() {
        return DualPoolHoles { large: false, small: false };
    }
    let t = now();
    let (large, drop_l) = {
        let ripe = Ripe::now();
        let mut pool = lock(&TEXTURES);
        pool.rested(t);
        record_large_totals(&pool);
        (pool.has_non_empty_hole(large_size, alignment, ripe), pool.take_evicted())
    };
    drop(drop_l);
    let (small, drop_s) = {
        let ripe = Ripe::now_small();
        let mut pool = lock(&TEXTURES_SMALL);
        pool.rested(t);
        record_small_totals(&pool);
        (pool.has_non_empty_hole(small_size, alignment, ripe), pool.take_evicted())
    };
    drop(drop_s);
    DualPoolHoles { large, small }
}

/// 高压失衡救灾：仅在 `!allow_new_texture_heap_lately()`（禁止新 WDDM 堆）期间生效，
/// 非阻塞尝试释放富余侧纹理池（`release_small == true` 释放 16 MiB 小池，`false` 释放 64 MiB 大池）
/// 的全部已整块排空空闲堆以归还 WDDM 物理显存，在池锁外析构堆句柄。
///
/// 严格防乒乓不变量（兼容 `fcbab530`）：`allow_new_texture_heap_lately() == true` 时直接返回 `0`，
/// 绝不与 `take_ripe` 的预建空堆逻辑同时触发。
pub(crate) fn try_release_empty_blocks_from(release_small: bool) -> u64 {
    if !on() || crate::resource::allow_new_texture_heap_lately() {
        return 0;
    }
    let t = now();
    let (released, freed) = if release_small {
        let mut pool = match TEXTURES_SMALL.try_lock() {
            Ok(pool) => pool,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return 0,
        };
        let res = pool.reclaim_empty_now(t);
        let (w, f) = pool.spare_and_fragmented_room();
        record_small_tex_room(w, f);
        record_small_totals(&pool);
        res
    } else {
        let mut pool = match TEXTURES.try_lock() {
            Ok(pool) => pool,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return 0,
        };
        let res = pool.reclaim_empty_now(t);
        let (w, f) = pool.spare_and_fragmented_room();
        record_large_tex_room(w, f);
        record_large_totals(&pool);
        res
    };
    if !released.is_empty() {
        if crate::host::emergency_pressure() {
            drop(released);
        } else {
            crate::host::retire(released);
        }
    }
    freed
}

/// Texture blocks (large + small) and the bytes their pieces hold (resting ones too),
/// for the card census（非阻塞 `try_lock`，争用时读上次原子镜像）。
pub(crate) fn texture_fill() -> [u64; 2] {
    let (lt, lu) = match TEXTURES.try_lock() {
        Ok(pool) => {
            record_large_totals(&pool);
            (pool.total_bytes(), pool.unavailable)
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let pool = e.into_inner();
            record_large_totals(&pool);
            (pool.total_bytes(), pool.unavailable)
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            LAST_TEX_LARGE_TOTAL.load(Ordering::Relaxed),
            LAST_TEX_LARGE_UNAVAIL.load(Ordering::Relaxed),
        ),
    };
    let (st, su) = match TEXTURES_SMALL.try_lock() {
        Ok(pool) => {
            record_small_totals(&pool);
            (pool.total_bytes(), pool.unavailable)
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let pool = e.into_inner();
            record_small_totals(&pool);
            (pool.total_bytes(), pool.unavailable)
        }
        Err(std::sync::TryLockError::WouldBlock) => (
            LAST_TEX_SMALL_TOTAL.load(Ordering::Relaxed),
            LAST_TEX_SMALL_UNAVAIL.load(Ordering::Relaxed),
        ),
    };
    [lt + st, lu + su]
}

/// 返回大小双纹理池拆分遥测 `[大池总量MiB, 大池空闲MiB, 小池总量MiB, 小池空闲MiB]`（非阻塞 `try_lock` + 锁外析构）。
#[allow(dead_code)]
pub(crate) fn texture_pool_split_mb() -> [u64; 4] {
    let t = now();
    let ((lt, lf), drop_l) = match TEXTURES.try_lock() {
        Ok(mut pool) => {
            let free = pool.reusable_bytes(t);
            let total = pool.total_bytes();
            record_large_totals(&pool);
            ((total >> 20, free >> 20), pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            let free = pool.reusable_bytes(t);
            let total = pool.total_bytes();
            record_large_totals(&pool);
            ((total >> 20, free >> 20), pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            let total = LAST_TEX_LARGE_TOTAL.load(Ordering::Relaxed);
            let free = total.saturating_sub(LAST_TEX_LARGE_UNAVAIL.load(Ordering::Relaxed));
            ((total >> 20, free >> 20), Vec::new())
        }
    };
    drop(drop_l);
    let ((st, sf), drop_s) = match TEXTURES_SMALL.try_lock() {
        Ok(mut pool) => {
            let free = pool.reusable_bytes(t);
            let total = pool.total_bytes();
            record_small_totals(&pool);
            ((total >> 20, free >> 20), pool.take_evicted())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut pool = e.into_inner();
            let free = pool.reusable_bytes(t);
            let total = pool.total_bytes();
            record_small_totals(&pool);
            ((total >> 20, free >> 20), pool.take_evicted())
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            let total = LAST_TEX_SMALL_TOTAL.load(Ordering::Relaxed);
            let free = total.saturating_sub(LAST_TEX_SMALL_UNAVAIL.load(Ordering::Relaxed));
            ((total >> 20, free >> 20), Vec::new())
        }
    };
    drop(drop_s);
    [lt, lf, st, sf]
}

/// For the memory line: blocks of textures (large + small) and of staging buffers, in MiB（非阻塞 `try_lock`，遇争用读缓存镜像）。
pub(crate) fn memory() -> [u64; 2] {
    let large_bytes = match TEXTURES.try_lock() {
        Ok(pool) => {
            record_large_totals(&pool);
            pool.total_bytes()
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let pool = e.into_inner();
            record_large_totals(&pool);
            pool.total_bytes()
        }
        Err(std::sync::TryLockError::WouldBlock) => LAST_TEX_LARGE_TOTAL.load(Ordering::Relaxed),
    };
    let small_bytes = match TEXTURES_SMALL.try_lock() {
        Ok(pool) => {
            record_small_totals(&pool);
            pool.total_bytes()
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let pool = e.into_inner();
            record_small_totals(&pool);
            pool.total_bytes()
        }
        Err(std::sync::TryLockError::WouldBlock) => LAST_TEX_SMALL_TOTAL.load(Ordering::Relaxed),
    };
    let staging_bytes = match STAGING.try_lock() {
        Ok(pool) => {
            let total = pool.total_bytes();
            LAST_STAGING_TOTAL.store(total, Ordering::Relaxed);
            total
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let pool = e.into_inner();
            let total = pool.total_bytes();
            LAST_STAGING_TOTAL.store(total, Ordering::Relaxed);
            total
        }
        Err(std::sync::TryLockError::WouldBlock) => LAST_STAGING_TOTAL.load(Ordering::Relaxed),
    };
    [(large_bytes + small_bytes) >> 20, staging_bytes >> 20]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
/// `VICTORY_STAGING_BAR=1`: staging blocks in resizable-BAR card memory (off by default).
fn staging_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_BAR").is_some_and(|v| v == "1"))
}

/// Cap for `STAGING` blocks allocated in `NON_LOCAL` (shared PC GPU memory) when
/// Resizable BAR (`GPU_UPLOAD`) is unavailable. On 16 GB RAM PCs (`shared_budget <= 8.5 GiB`),
/// unbounded 64 MiB upload blocks fill the 7.47 GiB WDDM shared segment during world entry
/// and trigger `E_OUTOFMEMORY (0x8007000E)`. Existing blocks in the ring are reused continuously.
fn staging_nonlocal_cap_bytes(shared_budget: u64) -> u64 {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if let Some(bytes) = *OVERRIDE.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_STAGING_MAX_MB")
            .filter(|&mb| mb > 0)
            .map(|mb| mb << 20)
    }) {
        return bytes;
    }
    const EIGHT_HALF_GIB: u64 = (8 << 30) + (512 << 20);
    if shared_budget > 0 && shared_budget <= EIGHT_HALF_GIB {
        let cap_mb = crate::residency::vram_policy().staging_nonlocal_cap_mb;
        if cap_mb == u64::MAX { 512 << 20 } else { cap_mb << 20 }
    } else {
        u64::MAX
    }
}

/// Number of `STAGING` blocks currently allocated in `NON_LOCAL` (system) memory.
static STAGING_NONLOCAL: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (taken, evicted) = {
        let mut pool = lock(&STAGING);
        let current_blocks = pool.blocks() as u64;
        let taken = pool.take(bytes, 512, now(), || {
            // (`VICTORY_RESIDENCY=1`: no new block for a texture picked by index
            // while commit is short; those a draw samples now still get one.)
            let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
            if speculative && !crate::residency::allow_staging_growth(false) {
                crate::residency::note_staging_deferred();
                return None;
            }
            let vmem = host.video_memory();
            // `VICTORY_STAGING_BAR=1`: the block in the card's memory the CPU maps
            // (resizable BAR) while the card is under 85 % of its budget, so that
            // staging takes none of the PC's memory; else the PC's, as before.
            let on_card = staging_bar()
                && host.mapped_card_memory()
                && vmem.is_none_or(|[budget, used, ..]| {
                    used + BLOCK <= budget / 100 * crate::residency::vram_policy().pool_reclaim_percent
                });
            if let Some((buffer, data)) = on_card.then(|| host.mapped_card_buffer(BLOCK, false)).flatten() {
                crate::host::name(&buffer, || "staging of textures (a BAR block)".into());
                return Some(Upload(buffer, data));
            }
            // Falling back to NON_LOCAL (system GPU memory): enforce ring cap and
            // shared-segment headroom for speculative bindless textures so we never
            // exhaust WDDM's 50%-of-RAM shared GPU segment.
            if speculative && let Some([_, _, s_budget, s_used]) = vmem {
                let cap = staging_nonlocal_cap_bytes(s_budget);
                let at_ring_cap = (current_blocks + 1) * BLOCK > cap;
                let over_shared = s_budget > 0 && u128::from(s_used + BLOCK) * 100 >= u128::from(s_budget) * 72;
                if at_ring_cap || over_shared {
                    crate::residency::note_staging_deferred();
                    return None;
                }
            }
            let (buffer, data) = host.upload_buffer(BLOCK)?;
            STAGING_NONLOCAL.fetch_add(1, Ordering::Relaxed);
            crate::host::name(&buffer, || "staging of textures (a block)".into());
            Some(Upload(buffer, data))
        });
        LAST_STAGING_TOTAL.store(pool.total_bytes(), Ordering::Relaxed);
        (taken, pool.take_evicted())
    };
    drop(evicted);
    let (piece, memory, again) = taken?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// `true` 归还至 16 MiB `TEXTURES_SMALL` 池，`false` 归还至 64 MiB `TEXTURES` 大池（位于尾部，保持 `methods` 偏移 0）。
    small: bool,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            let pool = if gone.small { &TEXTURES_SMALL } else { &TEXTURES };
            lock(pool).give(gone.piece, now());
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_some_and(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Makes `texture` give `piece` back to its owning pool when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece, small: bool) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        small,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`.
const TIGHT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);

/// Maximum placement alignment a 64 KiB-aligned pool heap can satisfy
/// (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const BLOCK_ALIGNMENT: u64 = 64 << 10;

/// Whether `device` places resources with tight alignment
/// (`D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT`, tier 1 or higher).
fn tight(device: &ID3D12Device) -> bool {
    static TIER: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *TIER.get_or_init(|| {
        let mut tier = 0i32;
        // SAFETY: the feature's data is a single `i32` tier written in place.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE(54), (&raw mut tier).cast(), size_of::<i32>() as u32)
        };
        let tier = if asked.is_ok() { tier } else { 0 };
        tracing::info!(tier, "pool: the host's tight alignment tier");
        tier
    }) >= 1
}

/// Validates `(size, alignment)` reported by `GetResourceAllocationInfo` against
/// a 64 KiB-aligned `BLOCK` heap. Rejects refused descriptors, zero/oversized
/// allocations, non-power-of-two alignments, and alignments above 64 KiB (such as
/// 4 MiB MSAA placement requirements) so callers fall back safely.
fn placement_layout(info: D3D12_RESOURCE_ALLOCATION_INFO) -> Option<(u64, u64)> {
    if info.SizeInBytes == 0 || info.SizeInBytes == u64::MAX || info.SizeInBytes > BLOCK {
        return None;
    }
    let align = if info.Alignment == 0 { BLOCK_ALIGNMENT } else { info.Alignment };
    if align > BLOCK_ALIGNMENT || !align.is_power_of_two() {
        return None;
    }
    Some((info.SizeInBytes, align))
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
#[cfg(all(test, feature = "diagnostics"))]
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    // SAFETY: 同调用方前置条件。
    unsafe { texture_in_block(device, desc, state) }.map(|(made, _)| made)
}

/// 与 [`texture`] 相同，按尺寸严格分流至 16 MiB 小纹理池（`<= 256 KiB`）或 64 MiB 大纹理池（`> 256 KiB`），
/// 并返回带池位标志编码的块号（[`encode_pool_block`]），供驱逐路径按块聚集排空稀疏尾块。
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture_in_block(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u32)> {
    if !on() {
        return None;
    }
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    // Pool heaps use 64 KiB default alignment and cannot host 4 MiB-aligned MSAA textures.
    if d.SampleDesc.Count > 1 {
        return None;
    }
    let info = if tight(device) {
        // Asked with tight alignment where the host has it: the piece is then
        // what the host says the texture takes at the alignment it says, less
        // than 64 KiB for a small one (at 64 KiB each, 1.1 GB of 2.7 GB of
        // pieces was rounding), and as before for a large one. The host is
        // asked once and never refuses a texture for the flag, so the
        // description the size was asked for is the one the texture is made
        // with (`small_textures_placed_back_to_back_keep_their_own_bytes`).
        d.Alignment = 0;
        d.Flags |= TIGHT;
        // SAFETY: plain query.
        let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        if info.SizeInBytes == u64::MAX {
            d.Flags &= !TIGHT;
            // SAFETY: plain query fallback without tight flag.
            info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        }
        info
    } else {
        // Small textures lie at multiples of 4 KiB where the host allows it
        // (the top mip is 64 KiB at most) and [`small_placement`] says so:
        // 64 KiB each otherwise.
        d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
        // SAFETY: plain queries.
        let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        if d.Alignment != 0 && (info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment) {
            d.Alignment = 0;
            info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        }
        info
    };
    // A block is a heap aligned to 64 KiB, and a piece's place in it is only
    // as aligned as that: a texture wanting more (e.g. a multisampled one
    // wanting 4 MiB) would be misplaced. `placement_layout` rejects it even
    // in release builds.
    debug_assert!(
        info.SizeInBytes == u64::MAX || info.Alignment <= BLOCK_ALIGNMENT,
        "a texture aligned past a block's 64 KiB: {}",
        info.Alignment
    );
    let (size, align) = placement_layout(info)?;
    let is_small = is_small_texture_size(size);
    let (pool_mutex, block_size, ripe) = if is_small {
        (&TEXTURES_SMALL, BLOCK_SMALL, Ripe::now_small())
    } else {
        (&TEXTURES, BLOCK, Ripe::now())
    };
    let now_ms = now();
    let (taken, evicted) = if crate::resource::allow_new_texture_heap_lately() {
        let mut pool = lock(pool_mutex);
        let taken = pool.take_ripe(size, align, now_ms, ripe, || {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: block_size,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, block_mb = block_size >> 20, "no block of texture memory");
            }
            if let Some(h) = &heap
                && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
            {
                tracing::warn!(error = %e, block_mb = block_size >> 20, "a block of texture memory is not resident");
                return None;
            }
            heap
        });
        if is_small {
            record_small_totals(&pool);
        } else {
            record_large_totals(&pool);
        }
        (taken, pool.take_evicted())
    } else {
        // 黄金不变量：高压空洞复用态下严格仅在本池查找现有非空块空洞，绝不让小纹理跨池写入 64 MiB 大块。
        let mut pool = lock(pool_mutex);
        let taken = pool.take_existing_non_empty(size, align, now_ms, ripe);
        if is_small {
            record_small_totals(&pool);
        } else {
            record_large_totals(&pool);
        }
        (taken, pool.take_evicted())
    };
    drop(evicted);
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = match taken {
        Some(hit) => hit,
        None => {
            if !crate::resource::allow_new_texture_heap_lately() {
                // 必须在释放 `pool_mutex` 后再通知 `resource`（后者可能非阻塞尝试释放另一侧池的整空块），杜绝锁序环。
                crate::resource::note_pool_hole_miss(is_small);
            }
            return None;
        }
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            give_back_with(&made, piece, is_small);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, block_size);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool_mutex).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of {}block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        if is_small { "small " } else { "" },
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some((made, encode_pool_block(piece.block, is_small)))
        }
        _ => {
            lock(pool_mutex).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusable_bytes_exclude_reserved_and_resting_pieces() {
        let mut pool = Pool::new(SPARE);
        let (piece, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        // A piece is reserved before CreatePlacedResource can succeed.
        assert_eq!(pool.reusable_bytes(0), BLOCK / 2);
        pool.give(piece, 0);
        assert_eq!(pool.reusable_bytes(REST - 1), BLOCK / 2);
        // A budget query alone makes the rested piece available again.
        assert_eq!(pool.reusable_bytes(REST), BLOCK);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.reusable_bytes(REST), 0);
    }

    #[test]
    fn reusable_bytes_track_alignment_and_block_slot_reuse() {
        let mut pool = Pool::new(SPARE);
        let (first, _, _) = pool.take(100, 64, 0, || Some(1)).unwrap();
        let (second, _, _) = pool.take(100, 64, 0, || Some(1)).unwrap();
        assert_eq!((first.start, second.start), (0, 128));
        assert_eq!(pool.reusable_bytes(0), BLOCK - 200);
        // Alignment padding remains available to smaller allocations.
        let (padding, _, _) = pool.take(28, 4, 0, || None).unwrap();
        assert_eq!(padding.start, 100);
        assert_eq!(pool.reusable_bytes(0), BLOCK - 228);
        for piece in [first, second, padding] {
            pool.give(piece, 0);
        }
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.reusable_bytes(REST), 0);
        let (next, _, _) = pool.take(512, 512, REST, || Some(2)).unwrap();
        assert_eq!(next.block, first.block);
        assert_eq!(pool.reusable_bytes(REST), BLOCK - 512);
    }

    #[test]
    fn reusable_bytes_match_free_ranges_through_allocation_and_reclaim() {
        let mut pool = Pool::new(SPARE);
        let mut held = VecDeque::new();
        for tick in 0..400 {
            let now = tick * 100;
            let size = (tick % 7 + 1) * 65536;
            let ripe = Ripe { started: tick, finished: tick.saturating_sub(2), ahead: 2 };
            let (piece, _, _) = pool.take_ripe(size, 65536, now, ripe, || Some(1)).unwrap();
            held.push_back(piece);
            if held.len() > 7 {
                pool.give(held.pop_front().unwrap(), now);
            }
            let reusable = pool.reusable_bytes(now);
            let free: u64 = pool.blocks.iter().flatten().flat_map(|b| b.free.0.values()).sum();
            assert_eq!(reusable, free, "tick {tick}");
        }
        for piece in held {
            pool.give(piece, 40000);
        }
        pool.reclaim(40000 + REST, 0, true);
        assert_eq!(pool.reusable_bytes(40000 + REST), 0);
        assert_eq!(pool.unavailable, 0);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, staging_spares(SPARE_KEPT, false, false, false), true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, staging_spares(SPARE_KEPT, true, false, false), true);
        assert_eq!(pool.blocks(), 2);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, staging_spares(SPARE_KEPT, true, true, false), true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// Whether a block of the card's memory counts in this process's private
    /// bytes (commit) on this host: `cargo test -p victory-gpu --lib --
    /// --ignored pool::tests::vram_commit --nocapture`.
    #[test]
    #[ignore]
    fn vram_commit() {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let private = || {
            let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            // SAFETY: a structure of its size.
            unsafe { GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
            c.PrivateUsage as f64 / f64::from(1u32 << 30)
        };
        let Some(host) = crate::host::host() else { return };
        let before = private();
        let mut heaps = Vec::new();
        for kind in [D3D12_HEAP_TYPE_DEFAULT] {
            for _ in 0..32 {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: BLOCK,
                    Properties: D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                };
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: plain creation.
                unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
                heaps.push(heap.unwrap());
            }
        }
        let after = private();
        println!("2 GiB of DEFAULT texture heaps: private bytes {before:.2} -> {after:.2} GiB");
    }

    /// Holds `VICTORY_HOG_GB` GiB (default 8) of the card's memory for
    /// `VICTORY_HOG_S` seconds (default 330), so a game started meanwhile sees
    /// the budget of a smaller card: `cargo test -p victory-gpu --lib --
    /// --ignored pool::tests::vram_hog --nocapture`.
    #[test]
    #[ignore]
    fn vram_hog() {
        let Some(host) = crate::host::host() else { return };
        let gb: u64 = std::env::var("VICTORY_HOG_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let secs: u64 = std::env::var("VICTORY_HOG_S").ok().and_then(|v| v.parse().ok()).unwrap_or(330);
        let mut heaps = Vec::new();
        for _ in 0..gb * 16 {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            if unsafe { host.device.CreateHeap(&desc, &mut heap) }.is_err() {
                break;
            }
            heaps.push(heap.unwrap());
        }
        println!("holding {} MiB of the card's memory for {secs} s", heaps.len() as u64 * (BLOCK >> 20));
        std::thread::sleep(std::time::Duration::from_secs(secs));
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // 256×256 RGBA8（256 KiB <= SMALL_TEX_MAX）应落入 16 MiB 小纹理池并在最终释引用时归还 `TEXTURES_SMALL`。
        // SAFETY: a valid description.
        let Some((t, blk_small)) = (unsafe { texture_in_block(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(decode_pool_block(blk_small).map(|(s, _)| s), Some(true));
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting_small = || lock(&TEXTURES_SMALL).resting.len();
        let before = resting_small();
        let other = t.clone();
        drop(t);
        assert_eq!(resting_small(), before);
        drop(other);
        assert_eq!(resting_small(), before + 1);

        // 512×512 RGBA8（1 MiB > SMALL_TEX_MAX）应落入 64 MiB 大纹理池并在最终释引用时归还 `TEXTURES`。
        let mut big_desc = desc;
        big_desc.Width = 512;
        big_desc.Height = 512;
        // SAFETY: a valid description.
        let Some((tb, blk_large)) = (unsafe { texture_in_block(&host.device, &big_desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(decode_pool_block(blk_large).map(|(s, _)| s), Some(false));
        let resting_large = || lock(&TEXTURES).resting.len();
        let before_l = resting_large();
        drop(tb);
        assert_eq!(resting_large(), before_l + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn best_fit_drains_low_occupancy_tail_block_to_whole_free() {
        const MIB: u64 = 1 << 20;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut next = 0u32;
        let mut make = || {
            next += 1;
            Some(next)
        };
        // Fill block 1 completely with 4 x 16 MiB pieces (64 MiB).
        let mut b0 = Vec::new();
        for _ in 0..4 {
            let (p, id, _) = pool.take(16 * MIB, 65536, 0, &mut make).unwrap();
            assert_eq!(id, 1);
            b0.push(p);
        }
        // Tail block 2 has low occupancy: a single 4 MiB piece (60 MiB free).
        let (tail_piece, tail_id, _) = pool.take(4 * MIB, 65536, 0, &mut make).unwrap();
        assert_eq!(tail_id, 2);
        assert_eq!(pool.blocks(), 2);

        // Free one 16 MiB piece in block 1. While resting, only block 2's 60 MiB
        // is immediately free; once REST elapses, fragmented room grows to 76 MiB.
        pool.give(b0.remove(1), 10);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 60 * MIB));
        pool.reclaim(10 + REST, SPARE_KEPT, false);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 76 * MIB));

        // Subsequent 4 MiB and 8 MiB placements must pack into higher-occupancy
        // block 1 rather than refilling low-occupancy tail block 2.
        let (c1, id1, _) = pool.take(4 * MIB, 65536, 10 + REST, &mut make).unwrap();
        let (c2, id2, _) = pool.take(8 * MIB, 65536, 10 + REST, &mut make).unwrap();
        assert_eq!(
            id1, 1,
            "higher-occupancy block 1 must absorb new placements first"
        );
        assert_eq!(
            id2, 1,
            "higher-occupancy block 1 must continue clustering placements"
        );
        assert!(c1.start.is_multiple_of(65536) && c2.start.is_multiple_of(65536));

        // Releasing tail block 2's lone piece drains it to whole(BLOCK); with
        // spare limit 0 under VRAM pressure it is reclaimed immediately.
        pool.give(tail_piece, 20);
        pool.reclaim(20 + REST, 0, true);
        assert_eq!(
            pool.blocks(),
            1,
            "drained low-occupancy tail block should return to WDDM"
        );
        assert_eq!(pool.spare_and_fragmented_room(), (0, 4 * MIB));
    }

    #[test]
    fn existing_non_empty_only_reuses_holes_without_making_or_touching_empty_blocks() {
        const MIB: u64 = 1 << 20;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut made = 0u32;
        let mut make = || {
            made += 1;
            Some(made)
        };
        // Block 1 holds 62 MiB (2 MiB fragmented hole); block 2 becomes whole-empty spare.
        let (p_big, id_a, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        let (p_mid, id_b, _) = pool.take(30 * MIB, 65536, 0, &mut make).unwrap();
        assert_eq!((id_a, id_b), (1, 1));
        let (p_tmp, id_empty, _) = pool.take(16 * MIB, 65536, 0, &mut make).unwrap();
        assert_eq!(id_empty, 2);
        pool.give(p_tmp, 10);
        pool.reclaim(10 + REST, SPARE_KEPT, false);
        assert_eq!(pool.spare_and_fragmented_room(), (BLOCK, 2 * MIB));

        // 1 MiB fits block 1's hole; 8 MiB must NOT touch whole-empty block 2.
        assert!(pool.has_non_empty_hole(MIB, 65536, Ripe::ALL));
        assert!(!pool.has_non_empty_hole(8 * MIB, 65536, Ripe::ALL));
        assert!(
            pool.take_existing_non_empty(8 * MIB, 65536, 10 + REST, Ripe::ALL)
                .is_none()
        );

        let before_made = made;
        let (reused, reused_id, _) = pool
            .take_existing_non_empty(MIB, 65536, 10 + REST, Ripe::ALL)
            .unwrap();
        assert_eq!(reused_id, 1);
        assert_eq!(made, before_made);
        assert_eq!(reused.len, MIB);
        assert_eq!(pool.spare_and_fragmented_room(), (BLOCK, MIB));
        assert_eq!(pool.reusable_bytes(10 + REST), BLOCK + MIB);
        let _ = (p_big, p_mid);
    }

    #[test]
    fn spares_drops_to_zero_under_raw_vram_hysteresis() {
        const MIB: u64 = 1 << 20;
        let budget = 13_579 * MIB;
        let used_86 = budget * 86 / 100;
        let used_84 = budget * 84 / 100;
        let used_813 = budget * 813 / 1000;

        // Crossing 86% enters raw high pressure -> spare retention drops to 0.
        let high_enter = crate::resource::raw_vram_high_for(budget, used_86, false);
        assert!(high_enter);
        assert_eq!(
            spares_for(
                Some([budget, used_86, 0, 0]),
                true,
                crate::host::VRAM_EVICT_SOFT_PCT,
                SPARE_KEPT,
                high_enter
            ),
            0
        );

        // Inside the 82%..86% hysteresis band -> stays at 0 without oscillating.
        let high_hold = crate::resource::raw_vram_high_for(budget, used_84, high_enter);
        assert!(high_hold);
        assert_eq!(
            spares_for(
                Some([budget, used_84, 0, 0]),
                true,
                crate::host::VRAM_EVICT_SOFT_PCT,
                SPARE_KEPT,
                high_hold
            ),
            0
        );

        // Below 82% exit line with margin <= 85% -> exits pressure and restores spares.
        let high_exit = crate::resource::raw_vram_high_for(budget, used_813, high_hold);
        assert!(!high_exit);
        assert_eq!(
            spares_for(
                Some([budget, used_813, 0, 0]),
                true,
                crate::host::VRAM_EVICT_SOFT_PCT,
                SPARE_KEPT,
                high_exit
            ),
            SPARE_KEPT
        );
    }

    #[test]
    fn high_pressure_hole_reuse_never_opens_new_heap_and_rejects_oversized_cleanly() {
        const MIB: u64 = 1 << 20;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut made = 0u32;
        let mut make = || {
            made += 1;
            Some(made)
        };
        // 块 1 留出 4 MiB 空洞，块 2 留出 2 MiB 空洞，块 3 排空成整块待归还 WDDM。
        let (b1_a, id1_a, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        let (b1_b, id1_b, _) = pool.take(28 * MIB, 65536, 0, &mut make).unwrap();
        let (b2_a, id2_a, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        let (b2_b, id2_b, _) = pool.take(30 * MIB, 65536, 0, &mut make).unwrap();
        let (b3_tmp, id3, _) = pool.take(16 * MIB, 65536, 0, &mut make).unwrap();
        assert_eq!((id1_a, id1_b, id2_a, id2_b, id3), (1, 1, 2, 2, 3));
        pool.give(b3_tmp, 10);

        // 原始高压下 spares=0：整块空闲的块 3 立即归还，仅保留有活跃贴图的块 1 和块 2。
        let budget = 13_413 * MIB;
        let raw_881 = 11_813 * MIB;
        assert!(crate::resource::raw_vram_high_for(budget, raw_881, false));
        let limit = spares_for(
            Some([budget, raw_881, 0, 0]),
            true,
            crate::host::VRAM_EVICT_SOFT_PCT,
            SPARE_KEPT,
            true,
        );
        assert_eq!(limit, 0);
        pool.reclaim(10 + REST, limit, true);
        assert_eq!(pool.blocks(), 2);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 6 * MIB));

        // 8 MiB 大贴图及超 64 MiB 贴图装不进既有 4 MiB / 2 MiB 空洞：必须直接返回 None，绝不新开堆。
        let before_blocks = pool.blocks();
        let before_made = made;
        assert!(!pool.has_non_empty_hole(8 * MIB, 65536, Ripe::ALL));
        assert!(pool.take_existing_non_empty(8 * MIB, 65536, 10 + REST, Ripe::ALL).is_none());
        assert!(pool.take_existing_non_empty(BLOCK + 65536, 65536, 10 + REST, Ripe::ALL).is_none());
        assert_eq!(pool.blocks(), before_blocks);
        assert_eq!(made, before_made);

        // 2 MiB 贴图优先落入更高占用率的块 2（2 MiB 空洞），4 MiB 贴图落入块 1，全程零新堆。
        let (fit_small, fit_small_id, _) = pool
            .take_existing_non_empty(2 * MIB, 65536, 10 + REST, Ripe::ALL)
            .unwrap();
        let (fit_mid, fit_mid_id, _) = pool
            .take_existing_non_empty(4 * MIB, 65536, 10 + REST, Ripe::ALL)
            .unwrap();
        assert_eq!((fit_small_id, fit_mid_id), (2, 1));
        assert_eq!(pool.blocks(), before_blocks);
        assert_eq!(made, before_made);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 0));
        assert!(!pool.has_non_empty_hole(64 * 1024, 65536, Ripe::ALL));
        let _ = (b1_a, b1_b, b2_a, b2_b, fit_small, fit_mid);
    }

    #[test]
    fn tight_alignment_placement_layout_enforces_heap_constraints() {
        let info = |size, align| D3D12_RESOURCE_ALLOCATION_INFO { SizeInBytes: size, Alignment: align };
        // Tight sub-64 KiB alignments and default 64 KiB alignment all fit a 64 KiB-aligned heap.
        assert_eq!(placement_layout(info(256, 256)), Some((256, 256)));
        assert_eq!(placement_layout(info(4096, 4096)), Some((4096, 4096)));
        assert_eq!(placement_layout(info(20_480, 4096)), Some((20_480, 4096)));
        assert_eq!(placement_layout(info(32_768, 16_384)), Some((32_768, 16_384)));
        assert_eq!(placement_layout(info(65_536, 65_536)), Some((65_536, 65_536)));
        assert_eq!(placement_layout(info(BLOCK, BLOCK_ALIGNMENT)), Some((BLOCK, BLOCK_ALIGNMENT)));
        // Zero alignment falls back conservatively to 64 KiB heap alignment.
        assert_eq!(placement_layout(info(65_536, 0)), Some((65_536, BLOCK_ALIGNMENT)));
        // MSAA (4 MiB alignment), refused descriptors, oversized, zero-sized, or non-pow2 alignments are rejected.
        assert_eq!(placement_layout(info(4 << 20, 4 << 20)), None);
        assert_eq!(placement_layout(info(u64::MAX, 65_536)), None);
        assert_eq!(placement_layout(info(0, 4096)), None);
        assert_eq!(placement_layout(info(BLOCK + 4096, 65_536)), None);
        assert_eq!(placement_layout(info(4096, 6144)), None);
    }

    #[test]
    fn tight_aligned_small_pieces_pack_reclaim_and_reuse_holes() {
        const KIB: u64 = 1 << 10;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut next = 0u32;
        let mut make = || {
            next += 1;
            Some(next)
        };

        // Place tight-aligned 4 KiB and 256 B pieces followed by a 64 KiB-aligned piece.
        // The alignment gap `[4 KiB + 256 B, 64 KiB)` must remain reusable for smaller tight pieces.
        let (p4k, id0, _) = pool.take(4 * KIB, 4 * KIB, 0, &mut make).unwrap();
        let (p256, id1, _) = pool.take(256, 256, 0, &mut make).unwrap();
        let (p64k, id2, _) = pool.take(64 * KIB, 64 * KIB, 0, &mut make).unwrap();
        assert_eq!((id0, id1, id2), (1, 1, 1));
        assert_eq!((p4k.start, p256.start, p64k.start), (0, 4 * KIB, 64 * KIB));
        assert_eq!(pool.reusable_bytes(0), BLOCK - (4 * KIB + 256 + 64 * KIB));

        // Best-fit must pack subsequent tight 4 KiB and 16 KiB pieces directly into the
        // `[4 KiB + 256 B, 64 KiB)` alignment gap instead of growing the tail.
        let (gap_4k, gid0, _) = pool.take(4 * KIB, 4 * KIB, 0, &mut make).unwrap();
        let (gap_16k, gid1, _) = pool.take(16 * KIB, 16 * KIB, 0, &mut make).unwrap();
        assert_eq!((gid0, gid1), (1, 1));
        assert_eq!(gap_4k.start, 8 * KIB);
        assert_eq!(gap_16k.start, 16 * KIB);
        assert!(gap_4k.start.is_multiple_of(4 * KIB));
        assert!(gap_16k.start.is_multiple_of(16 * KIB));

        // Free the middle 16 KiB piece and verify exact-size hole reuse under high-pressure
        // non-empty-only admission (zero new heaps, exact alignment & offset).
        pool.give(gap_16k, 10);
        assert!(!pool.has_non_empty_hole(16 * KIB, 16 * KIB, Ripe::ALL) || pool.reusable_bytes(10) > 16 * KIB);
        pool.reclaim(10 + REST, 0, false);
        assert!(pool.has_non_empty_hole(16 * KIB, 16 * KIB, Ripe::ALL));
        let before_made = next;
        let (reused_16k, rid, again) = pool
            .take_existing_non_empty(16 * KIB, 16 * KIB, 10 + REST, Ripe::ALL)
            .unwrap();
        assert_eq!((rid, reused_16k.start, again), (1, 16 * KIB, true));
        assert_eq!(next, before_made);

        // Return all pieces and confirm every byte coalesces back into a single whole block
        // that returns immediately to WDDM when spare limit is 0.
        for p in [p4k, p256, p64k, gap_4k, reused_16k] {
            pool.give(p, 20);
        }
        pool.reclaim(20 + REST, 0, true);
        assert_eq!(pool.blocks(), 0);
        assert_eq!(pool.unavailable, 0);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 0));
    }

    #[test]
    fn tight_aligned_high_pressure_best_fit_drains_tail_block() {
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1 << 10;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut next = 0u32;
        let mut make = || {
            next += 1;
            Some(next)
        };

        // Block 1 almost full (64 MiB - 32 KiB used, leaving one 32 KiB hole after freeing).
        let (a, _, _) = pool.take(32 * MIB, 64 * KIB, 0, &mut make).unwrap();
        let (b, _, _) = pool.take(32 * MIB - 64 * KIB, 64 * KIB, 0, &mut make).unwrap();
        let (c, _, _) = pool.take(32 * KIB, 4 * KIB, 0, &mut make).unwrap();
        let (d, _, _) = pool.take(32 * KIB, 4 * KIB, 0, &mut make).unwrap();
        // Tail block 2 has low occupancy: a single tight 12 KiB piece.
        let (tail, tail_id, _) = pool.take(12 * KIB, 4 * KIB, 0, &mut make).unwrap();
        assert_eq!(tail_id, 2);
        assert_eq!(pool.blocks(), 2);

        // Free one 32 KiB tight piece in block 1 -> subsequent tight 4 KiB / 20 KiB pieces
        // must cluster into higher-occupancy block 1, leaving tail block 2 untouched to drain.
        pool.give(c, 5);
        pool.reclaim(5 + REST, SPARE_KEPT, false);
        let (t1, tid1, _) = pool.take(4 * KIB, 4 * KIB, 5 + REST, &mut make).unwrap();
        let (t2, tid2, _) = pool.take(20 * KIB, 4 * KIB, 5 + REST, &mut make).unwrap();
        assert_eq!((tid1, tid2), (1, 1));
        assert!(t1.start.is_multiple_of(4 * KIB) && t2.start.is_multiple_of(4 * KIB));

        // Release tail block 2's lone tight piece under high-pressure spares=0 -> drains to 1 block.
        pool.give(tail, 10);
        pool.reclaim(10 + REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.spare_and_fragmented_room(), (0, 8 * KIB));
        let _ = (a, b, d, t1, t2);
    }

    /// Small textures placed back to back in one heap, each at the size and
    /// alignment the device reports for the way it was asked (alignment 0,
    /// alignment 4 KiB, the tight flag), keep their own bytes: every level
    /// of each is written with bytes of its own and read back by a copy,
    /// then read by a shader through a view of the whole chain and through
    /// one of each level, which must see what it sees of the same texture
    /// on a 64 KiB multiple. A texture the card lays out outside the bytes
    /// it reported lands on a neighbour. The first piece starts 0x6000 into
    /// its heap and is a 256x256 block-compressed texture of 7 levels: the
    /// kind and the place of the two device losses of 2026-11-25 with small
    /// textures at 4 KiB, whose cause was not proven (they do not happen
    /// here).
    #[test]
    fn small_textures_placed_back_to_back_keep_their_own_bytes() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return;
        };
        let device = &host.device;
        let tex = |format, side: u32, levels: u16, layers: u16| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(side),
            Height: side,
            DepthOrArraySize: layers,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let kinds = [
            ("BC1 256 7 levels", tex(DXGI_FORMAT_BC1_UNORM, 256, 7, 1)),
            ("BC3 256 7 levels", tex(DXGI_FORMAT_BC3_UNORM, 256, 7, 1)),
            ("BC7 256 9 levels", tex(DXGI_FORMAT_BC7_UNORM, 256, 9, 1)),
            ("BC7 128 8 levels", tex(DXGI_FORMAT_BC7_UNORM, 128, 8, 1)),
            ("BC1 64 7 levels", tex(DXGI_FORMAT_BC1_UNORM, 64, 7, 1)),
            ("BC3 4 1 level", tex(DXGI_FORMAT_BC3_UNORM, 4, 1, 1)),
            ("RGBA8 64 1 level", tex(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 1, 1)),
            ("RGBA8 64 7 levels", tex(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 7, 1)),
            ("RGBA8 128 1 level", tex(DXGI_FORMAT_R8G8B8A8_UNORM, 128, 1, 1)),
            ("BC1 256 1 level, 4 layers", tex(DXGI_FORMAT_BC1_UNORM, 256, 1, 4)),
            ("BC7 512 10 levels", tex(DXGI_FORMAT_BC7_UNORM, 512, 10, 1)),
        ];
        let modes = [
            ("alignment 0", 0u64, D3D12_RESOURCE_FLAG_NONE),
            ("alignment 4 KiB", 4096, D3D12_RESOURCE_FLAG_NONE),
            ("the tight flag", 0, TIGHT),
        ];
        // Two texels of one level through one view, to `seen`.
        const READ: &str = r#"
#define RS "DescriptorTable(SRV(t0)), RootConstants(num32BitConstants=4, b0), UAV(u0)"
Texture2DArray<float4> tex : register(t0);
cbuffer C : register(b0) { uint level; uint layer; uint slot; uint side; };
RWStructuredBuffer<float4> seen : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)]
void main() {
    seen[slot * 2] = tex.Load(int4(0, 0, layer, level));
    seen[slot * 2 + 1] = tex.Load(int4(side / 2, side / 2, layer, level));
}
"#;
        // What the shader saw of (kind and round, whole chain or one level,
        // subresource) with the texture on a 64 KiB multiple.
        let mut reference: std::collections::HashMap<(usize, bool, usize), [u32; 8]> = std::collections::HashMap::new();
        let mut compared = 0usize;
        // The byte of texture `t`, subresource `s`, row `r`, column `b`.
        let byte = |t: usize, s: usize, r: usize, b: usize| {
            (t.wrapping_mul(131) ^ s.wrapping_mul(31) ^ r.wrapping_mul(7) ^ b.wrapping_mul(3)).wrapping_add(t + s) as u8
        };
        // SAFETY: plain creations and calls on a live device throughout; the
        // mappings are of buffers this test owns and are written and read
        // inside their sizes.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut signalled = 0u64;
            let (root, pso) = {
                use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
                let mut code = None;
                let mut errors: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                let compiled = D3DCompile(
                    READ.as_ptr().cast(),
                    READ.len(),
                    windows::core::s!("read"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                );
                if let Some(errors) = errors {
                    let text = std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize());
                    println!("{}", String::from_utf8_lossy(text));
                }
                compiled.unwrap();
                let code = code.unwrap();
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
                let pso: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                        ..Default::default()
                    })
                    .unwrap();
                (root, pso)
            };
            let turn = |resource: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(resource),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let buffer = |bytes: u64, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS| {
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
                made.unwrap()
            };
            let mut failures: Vec<String> = Vec::new();
            for (mode, alignment, flags) in modes {
                let heap = {
                    let mut heap: Option<ID3D12Heap> = None;
                    device
                        .CreateHeap(
                            &D3D12_HEAP_DESC {
                                SizeInBytes: 16 << 20,
                                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                                Alignment: 0,
                                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                            },
                            &mut heap,
                        )
                        .unwrap();
                    heap.unwrap()
                };
                // Each kind three times over, so that every kind has every
                // other as a neighbour on some side.
                struct Placed {
                    name: &'static str,
                    /// The kind and the round: the same bytes go into it
                    /// however it is placed.
                    key: usize,
                    desc: D3D12_RESOURCE_DESC,
                    texture: ID3D12Resource,
                    layouts: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
                    rows: Vec<u32>,
                    row_bytes: Vec<u64>,
                    base: u64,
                    at: u64,
                    len: u64,
                }
                let mut placed: Vec<Placed> = Vec::new();
                // Not on a 64 KiB multiple, where the alignment allows it.
                let mut cursor = 0x6000u64;
                let mut total = 0u64;
                for round in 0..3 {
                    for (i, (name, desc)) in kinds.iter().enumerate() {
                        let (name, mut d) = (*name, *desc);
                        // Other neighbours each round.
                        if (i + round) % 3 == 2 && round != 0 {
                            continue;
                        }
                        d.Alignment = alignment;
                        d.Flags = flags;
                        let info = device.GetResourceAllocationInfo(0, &[d]);
                        if info.SizeInBytes == u64::MAX {
                            if round == 0 {
                                println!("{mode}: {name}: refused by the device");
                            }
                            continue;
                        }
                        if round == 0 {
                            println!("{mode}: {name}: {} bytes at {}", info.SizeInBytes, info.Alignment);
                        }
                        let at = cursor.next_multiple_of(info.Alignment.max(1));
                        let mut made: Option<ID3D12Resource> = None;
                        if let Err(e) = device.CreatePlacedResource(&heap, at, &d, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made) {
                            println!("{mode}: {name}: not placed at {at:#x}: {e}");
                            continue;
                        }
                        cursor = at + info.SizeInBytes;
                        let subs = usize::from(d.MipLevels) * usize::from(d.DepthOrArraySize);
                        let mut layouts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs];
                        let (mut rows, mut row_bytes, mut bytes) = (vec![0u32; subs], vec![0u64; subs], 0u64);
                        device.GetCopyableFootprints(
                            &d,
                            0,
                            subs as u32,
                            0,
                            Some(layouts.as_mut_ptr()),
                            Some(rows.as_mut_ptr()),
                            Some(row_bytes.as_mut_ptr()),
                            Some(&raw mut bytes),
                        );
                        placed.push(Placed {
                            name,
                            key: i * 3 + round,
                            desc: d,
                            texture: made.unwrap(),
                            layouts,
                            rows,
                            row_bytes,
                            base: total,
                            at,
                            len: info.SizeInBytes,
                        });
                        total += bytes.next_multiple_of(512);
                    }
                }
                if placed.is_empty() {
                    println!("{mode}: skipped (device refused descriptors for this mode)");
                    continue;
                }
                println!("{mode}: {} textures in {} KiB of the heap", placed.len(), (cursor - 0x6000) >> 10);
                let none = D3D12_RESOURCE_FLAG_NONE;
                let up = buffer(total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, none);
                let back = buffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, none);
                let reads: usize = placed.iter().map(|p| p.layouts.len() * 2).sum();
                let seen = buffer(
                    reads as u64 * 32,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let seen_back = buffer(reads as u64 * 32, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, none);
                let views: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: reads as u32,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap();
                let mut data = std::ptr::null_mut();
                up.Map(0, None, Some(&raw mut data)).unwrap();
                let bytes = std::slice::from_raw_parts_mut(data.cast::<u8>(), total as usize);
                for p in &placed {
                    let t = p.key;
                    for (s, layout) in p.layouts.iter().enumerate() {
                        for r in 0..p.rows[s] as usize {
                            let row = (p.base + layout.Offset) as usize + r * layout.Footprint.RowPitch as usize;
                            for b in 0..p.row_bytes[s] as usize {
                                bytes[row + b] = byte(t, s, r, b);
                            }
                        }
                    }
                }
                up.Unmap(0, None);
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index as u32 },
                };
                let rows_of = |buffer: &ID3D12Resource, p: &Placed, s: usize| {
                    let mut footprint = p.layouts[s];
                    footprint.Offset += p.base;
                    D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    }
                };
                // All written first, then all read: a texture written over
                // by a later neighbour shows.
                for p in &placed {
                    for s in 0..p.layouts.len() {
                        list.CopyTextureRegion(&part(&p.texture, s), 0, 0, 0, &rows_of(&up, p, s), None);
                    }
                }
                for p in &placed {
                    list.ResourceBarrier(&[turn(&p.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                }
                for p in &placed {
                    for s in 0..p.layouts.len() {
                        list.CopyTextureRegion(&rows_of(&back, p, s), 0, 0, 0, &part(&p.texture, s), None);
                    }
                }
                // Then every level of each is read by a shader, through a
                // view of the whole chain and through one of that level.
                for p in &placed {
                    list.ResourceBarrier(&[turn(
                        &p.texture,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                list.SetDescriptorHeaps(&[Some(views.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRootUnorderedAccessView(2, seen.GetGPUVirtualAddress());
                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let (cpu, gpu) = (views.GetCPUDescriptorHandleForHeapStart(), views.GetGPUDescriptorHandleForHeapStart());
                let mut slots: Vec<(usize, bool, usize)> = Vec::new();
                for p in &placed {
                    let (levels, layers) = (u32::from(p.desc.MipLevels), u32::from(p.desc.DepthOrArraySize));
                    for s in 0..p.layouts.len() {
                        let (level, layer) = (s as u32 % levels, s as u32 / levels);
                        let side = (p.desc.Width as u32 >> level).max(1);
                        for whole in [true, false] {
                            let slot = slots.len();
                            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: p.desc.Format,
                                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                                        MostDetailedMip: if whole { 0 } else { level },
                                        MipLevels: if whole { levels } else { 1 },
                                        FirstArraySlice: 0,
                                        ArraySize: layers,
                                        PlaneSlice: 0,
                                        ResourceMinLODClamp: 0.0,
                                    },
                                },
                            };
                            device.CreateShaderResourceView(
                                &p.texture,
                                Some(&view),
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step },
                            );
                            list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + (slot * step) as u64 });
                            let constants = [if whole { level } else { 0 }, layer, slot as u32, side];
                            list.SetComputeRoot32BitConstants(1, 4, constants.as_ptr().cast(), 0);
                            list.Dispatch(1, 1, 1);
                            slots.push((p.key, whole, s));
                        }
                    }
                }
                list.ResourceBarrier(&[turn(&seen, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyResource(&seen_back, &seen);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                signalled += 1;
                queue.Signal(&fence, signalled).unwrap();
                // (A null event: the call returns when the fence is there.)
                fence.SetEventOnCompletion(signalled, windows::Win32::Foundation::HANDLE::default()).unwrap();
                if let Err(e) = device.GetDeviceRemovedReason() {
                    failures.push(format!("{mode}: the device was removed: {e}"));
                    break;
                }
                let mut data = std::ptr::null_mut();
                back.Map(0, None, Some(&raw mut data)).unwrap();
                let bytes = std::slice::from_raw_parts(data.cast::<u8>(), total as usize);
                for (t, p) in placed.iter().enumerate() {
                    let wrong = p.layouts.iter().enumerate().find(|&(s, layout)| {
                        (0..p.rows[s] as usize).any(|r| {
                            let row = (p.base + layout.Offset) as usize + r * layout.Footprint.RowPitch as usize;
                            (0..p.row_bytes[s] as usize).any(|b| bytes[row + b] != byte(p.key, s, r, b))
                        })
                    });
                    if let Some((s, _)) = wrong {
                        failures.push(format!(
                            "{mode}: texture {t} ({}) at {:#x}, {} bytes: subresource {s} does not hold its bytes",
                            p.name, p.at, p.len
                        ));
                    }
                }
                back.Unmap(0, None);
                let mut data = std::ptr::null_mut();
                seen_back.Map(0, None, Some(&raw mut data)).unwrap();
                let texels = std::slice::from_raw_parts(data.cast::<[u32; 8]>(), reads);
                let first = reference.is_empty();
                let mut differ = 0usize;
                for (slot, at) in slots.iter().enumerate() {
                    if first {
                        reference.insert(*at, texels[slot]);
                    } else if let Some(there) = reference.get(at) {
                        compared += 1;
                        if *there != texels[slot] {
                            differ += 1;
                            if differ <= 8 {
                                let name = placed.iter().find(|p| p.key == at.0).map_or("", |p| p.name);
                                failures.push(format!(
                                    "{mode}: {name} (key {}), {} view, subresource {}: the shader read {:x?}, on a 64 KiB multiple {:x?}",
                                    at.0,
                                    if at.1 { "whole" } else { "one level" },
                                    at.2,
                                    texels[slot],
                                    there
                                ));
                            }
                        }
                    }
                }
                println!("{mode}: {} shader reads, {differ} differ from those on a 64 KiB multiple", slots.len());
                seen_back.Unmap(0, None);
            }
            // The reads say something: the shader wrote, and what it read
            // differs from texture to texture.
            let distinct: std::collections::HashSet<[u32; 8]> = reference.values().copied().collect();
            println!("{} reference reads, {} distinct, {compared} compared", reference.len(), distinct.len());
            assert!(distinct.len() > reference.len() / 4, "the shader's reads say nothing");
            assert!(compared > 100);
            assert!(failures.is_empty(), "{failures:#?}");
        }
    }

    #[test]
    fn block_free_bytes_snapshot_exposes_non_empty_tail_blocks_and_zeros_whole_empty() {
        const MIB: u64 = 1 << 20;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut next = 0u32;
        let mut make = || {
            next += 1;
            Some(next)
        };
        // 块 0 塞满 60 MiB（仅剩 4 MiB）；块 1 仅放 8 MiB（剩 56 MiB 尾块）；块 2 先放后释放成整块空闲。
        let (p0a, _, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        let (p0b, _, _) = pool.take(28 * MIB, 65536, 0, &mut make).unwrap();
        let (p1, _, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        let (p1_small, _, _) = pool.take(8 * MIB, 65536, 0, &mut make).unwrap();
        let (p2, _, _) = pool.take(32 * MIB, 65536, 0, &mut make).unwrap();
        assert_eq!((p0a.block, p0b.block, p1.block, p1_small.block, p2.block), (0, 0, 1, 1, 2));
        pool.give(p1, 10);
        pool.give(p2, 10);
        pool.rested(10 + REST);

        let snap = pool.block_free_bytes_snapshot();
        assert_eq!(snap.len(), 3);
        assert_eq!(snap[0], 4 * MIB);
        assert_eq!(snap[1], 56 * MIB);
        // 整块空闲块标记为 0（无需再驱逐纹理，待 reclaim 直接归还 WDDM）。
        assert_eq!(snap[2], 0);
        let _ = (p0a, p0b, p1_small);
    }

    #[test]
    fn staging_spares_scales_to_12_on_abundant_ram_and_keeps_16gb_cap() {
        // 16 GB RAM 基线仍严格受限于 4 块（256 MiB），压力态 1 块，临界提交或共享段紧绷 0 块。
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, false, false, true), 4);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, true, false, false, true), 1);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, true, false, true), 0);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, false, true, true), 0);
        // 充裕内存主机与 VRAM `pool_spare_kept` 解耦，真正放行至 12 块（768 MiB），受压/紧绷仍立即归 1 / 0。
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, false, false, false), 12);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, true, false, false, false), 1);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, true, false, false), 0);
        assert_eq!(staging_spares_for(STAGING_KEPT_ABUNDANT, false, false, true, false), 0);
    }

    #[test]
    fn small_vs_large_pool_routing_block_encoding_and_16mib_reclaim() {
        const MIB: u64 = 1 << 20;
        // 路由阈值严格区分 `<= 256 KiB` 小纹理与 `> 256 KiB` 大纹理。
        assert!(!is_small_texture_size(0));
        assert!(is_small_texture_size(4096));
        assert!(is_small_texture_size(SMALL_TEX_MAX));
        assert!(!is_small_texture_size(SMALL_TEX_MAX + 1));
        assert!(!is_small_texture_size(4 * MIB));

        // 块号编码区分大/小池并保留 `u32::MAX` 为非池化。
        let large_blk = encode_pool_block(7, false);
        let small_blk = encode_pool_block(7, true);
        assert_ne!(large_blk, small_blk);
        assert_eq!(decode_pool_block(large_blk), Some((false, 7)));
        assert_eq!(decode_pool_block(small_blk), Some((true, 7)));
        assert_eq!(decode_pool_block(u32::MAX), None);

        // 16 GB RAM 小池整块空闲严格 `<= 1`（16 MiB），充裕内存 `<= 2`（32 MiB），高压归零。
        assert_eq!(small_tex_spares_for(6, true, false), 0);
        assert_eq!(small_tex_spares_for(6, false, true), 1);
        assert_eq!(small_tex_spares_for(6, false, false), 2);
        assert_eq!(small_tex_spares_for(0, false, false), 0);

        // 16 MiB 小池与 64 MiB 大池彻底隔离：小纹理耗尽小池后在高压空洞复用态绝不跨池污染大池；
        // 大池清空全部大纹理即可达 `whole(64 MiB)` 并归还 WDDM。
        let mut small_pool: Pool<u32> = Pool::with_block_size(BLOCK_SMALL, SPARE_KEPT, REST, &SPARES_SMALL);
        let mut large_pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let mut sid = 0u32;
        let mut lid = 0u32;
        // 塞满 1 个 16 MiB 小池块（64 × 256 KiB = 16 MiB）。
        let mut small_pieces = Vec::new();
        for _ in 0..64 {
            let (p, _, _) = small_pool.take(SMALL_TEX_MAX, 65536, 0, || {
                sid += 1;
                Some(sid)
            }).unwrap();
            small_pieces.push(p);
        }
        assert_eq!(small_pool.total_bytes(), BLOCK_SMALL);
        // 大池有 48 MiB 空洞（1 块里放了 16 MiB 大纹理），但高压空洞复用态下小池满则拒绝，绝不跨池挤占大块。
        let (big_p, _, _) = large_pool.take(16 * MIB, 65536, 0, || {
            lid += 1;
            Some(lid)
        }).unwrap();
        assert!(large_pool.has_non_empty_hole(SMALL_TEX_MAX, 65536, Ripe::ALL));
        assert!(small_pool.take_existing_non_empty(SMALL_TEX_MAX, 65536, 0, Ripe::ALL).is_none());

        // 释放大池大纹理后，因无任何小纹理钉住，大池立刻整块清空并可经 `reclaim(0)` 归还 WDDM（总量降至 0）。
        large_pool.give(big_p, 10);
        large_pool.reclaim(10 + REST, 0, true);
        assert_eq!(large_pool.total_bytes(), 0);
        // 同时 `BlockFreeSnapshot::free_for` 准确分辨大/小池块空闲字节。
        let (s_half, _, _) = small_pool.take(SMALL_TEX_MAX, 65536, 20, || {
            sid += 1;
            Some(sid)
        }).unwrap();
        let snap = BlockFreeSnapshot {
            large: vec![48 * MIB],
            small: small_pool.block_free_bytes_snapshot(),
        };
        assert_eq!(snap.free_for(encode_pool_block(0, false)), Some((false, 48 * MIB)));
        assert_eq!(snap.free_for(encode_pool_block(1, true)), Some((true, BLOCK_SMALL - SMALL_TEX_MAX)));
        assert_eq!(snap.free_for(encode_pool_block(0, true)), None); // 满块空闲 0
        let _ = (small_pieces, s_half);
    }

    #[test]
    fn staging_pool_rested_follows_independent_spares_staging_not_vram_spares() {
        // 校验三个全局静态池各自绑定独立原子上限，零交叉钳位。
        assert!(std::ptr::eq(lock(&TEXTURES).spares, &SPARES));
        assert!(std::ptr::eq(lock(&TEXTURES_SMALL).spares, &SPARES_SMALL));
        assert!(std::ptr::eq(lock(&STAGING).spares, &SPARES_STAGING));

        // 使用测试局部原子模拟显存 `SPARES=0/6`（raw_high / 16 GB 档）与系统内存 `SPARES_STAGING=12`。
        static TEST_VRAM_SPARES: AtomicUsize = AtomicUsize::new(0);
        static TEST_STAGING_SPARES: AtomicUsize = AtomicUsize::new(STAGING_KEPT_ABUNDANT);

        let mut vram_pool: Pool<u32> = Pool::with_block_size(BLOCK, SPARE_KEPT, REST, &TEST_VRAM_SPARES);
        let mut staging_pool: Pool<u32> =
            Pool::with_rest(STAGING_KEPT_ABUNDANT, STAGING_REST, &TEST_STAGING_SPARES);
        for i in 0..12u32 {
            vram_pool.add(i, 0);
            staging_pool.add(i, 0);
        }
        vram_pool.reclaim(0, 12, true);
        staging_pool.reclaim(0, 12, true);
        assert_eq!(vram_pool.blocks(), 12);
        assert_eq!(staging_pool.blocks(), 12);

        // 显存上限为 0（raw_high）时：显存池 `rested()` 清空全部空闲块，但 STAGING 池 `rested()` / `take()` 完整保住 12 块。
        TEST_VRAM_SPARES.store(0, Ordering::Relaxed);
        TEST_STAGING_SPARES.store(STAGING_KEPT_ABUNDANT, Ordering::Relaxed);
        vram_pool.rested(10);
        staging_pool.rested(10);
        assert_eq!(vram_pool.blocks(), 0);
        assert_eq!(staging_pool.blocks(), 12);

        // 显存上限为 6（16 GB VRAM 档）时，下一次 `staging.take()` 经 `rested()` 绝不把 12 块重钳回 6 块。
        TEST_VRAM_SPARES.store(6, Ordering::Relaxed);
        let (piece, _, _) = staging_pool.take(4096, 512, 20, || None).unwrap();
        assert_eq!(staging_pool.blocks(), 12);
        staging_pool.give(piece, 20);
        staging_pool.rested(20 + STAGING_REST);
        assert_eq!(staging_pool.blocks(), 12);

        // 系统内存紧绷 / 临界提交将 `SPARES_STAGING` 置 0 后，`rested()` 立即排空全部 12 块。
        TEST_STAGING_SPARES.store(0, Ordering::Relaxed);
        staging_pool.rested(30 + STAGING_REST);
        assert_eq!(staging_pool.blocks(), 0);
    }

    #[test]
    fn take_ripe_skips_ahead_growth_when_ripe_holes_cover_target() {
        const MIB: u64 = 1 << 20;
        static TEST_SPARES: AtomicUsize = AtomicUsize::new(SPARE_KEPT);
        let mut pool: Pool<u32> = Pool::with_block_size(BLOCK, SPARE_KEPT, REST, &TEST_SPARES);
        let made = std::cell::Cell::new(0u32);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };

        // 构造 8 块熟块（made=0），每块仅占 8 MiB、留 56 MiB 空洞（总熟空闲 448 MiB >= 6 * 64 MiB），且 `empty == 0`。
        let mut kept = Vec::new();
        for _ in 0..8 {
            let (a, _, _) = pool.take(28 * MIB, 65536, 0, make).unwrap();
            let (b, _, _) = pool.take(28 * MIB, 65536, 0, make).unwrap();
            let (k, _, _) = pool.take(8 * MIB, 65536, 0, make).unwrap();
            pool.give(a, 0);
            pool.give(b, 0);
            kept.push(k);
        }
        pool.rested(REST);
        assert_eq!(made.get(), 8);
        assert_eq!(pool.blocks(), 8);
        assert_eq!(pool.reusable_bytes(REST), 8 * 56 * MIB);

        // `empty == 0` 时仅补 1 块整空堆以保底大纹理与 `UNRIPE` 安全。
        let ripe_six = Ripe { started: 10, finished: 10, ahead: 6 };
        let (first, _, _) = pool.take_ripe(4 * MIB, 65536, REST, ripe_six, make).unwrap();
        kept.push(first);
        assert_eq!(made.get(), 9);
        assert_eq!(pool.blocks(), 9);

        // 此后 `empty == 1` 且熟块空闲总量仍远超 `6 * 64 MiB`，连续分配不再继续 `grow` 扩空堆。
        for _ in 0..10 {
            let (p, _, _) = pool.take_ripe(4 * MIB, 65536, REST, ripe_six, make).unwrap();
            kept.push(p);
        }
        assert_eq!(made.get(), 9);
        assert_eq!(pool.blocks(), 9);

        // 校验熟块空闲不足时（且未成熟空块不计入熟块空闲）仍照常预建空堆；待该空块成熟覆盖目标后立即停扩。
        let mut tight: Pool<u32> = Pool::with_block_size(BLOCK, SPARE_KEPT, REST, &TEST_SPARES);
        let made2 = std::cell::Cell::new(0u32);
        let make2 = || {
            made2.set(made2.get() + 1);
            Some(made2.get())
        };
        let mut kept2 = Vec::new();
        for _ in 0..3 {
            let (a, _, _) = tight.take(28 * MIB, 65536, 0, make2).unwrap();
            let (b, _, _) = tight.take(28 * MIB, 65536, 0, make2).unwrap();
            let (k, _, _) = tight.take(8 * MIB, 65536, 0, make2).unwrap();
            tight.give(a, 0);
            tight.give(b, 0);
            kept2.push(k);
        }
        tight.rested(REST);
        assert_eq!(made2.get(), 3);
        // 加入 1 块未成熟空堆（made=5），此时总空闲 232 MiB >= 192 MiB，但熟空闲仅 168 MiB < 192 MiB。
        tight.add(99, 5);
        let (p1, _, _) = tight
            .take_ripe(4 * MIB, 65536, REST, Ripe { started: 6, finished: 4, ahead: 3 }, make2)
            .unwrap();
        kept2.push(p1);
        assert_eq!(made2.get(), 4);
        assert_eq!(tight.blocks(), 5);

        // 提交 5 完成后块 99 变为熟块（熟空闲 224 MiB >= 192 MiB，empty=2 < ahead=3），不再触发扩容。
        let (p2, _, _) = tight
            .take_ripe(4 * MIB, 65536, REST, Ripe { started: 7, finished: 5, ahead: 3 }, make2)
            .unwrap();
        kept2.push(p2);
        assert_eq!(made2.get(), 4);
        assert_eq!(tight.blocks(), 5);
        assert_eq!(kept.len(), 19);
        assert_eq!(kept2.len(), 5);
    }

    #[test]
    fn dual_pool_hole_checks_and_high_pressure_empty_reclaim_prevent_ping_pong() {
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1 << 10;
        static TEST_LARGE_SPARES: AtomicUsize = AtomicUsize::new(2);
        static TEST_SMALL_SPARES: AtomicUsize = AtomicUsize::new(4);

        let mut large: Pool<u32> = Pool::with_block_size(BLOCK, 4, REST, &TEST_LARGE_SPARES);
        let mut small: Pool<u32> = Pool::with_block_size(BLOCK_SMALL, 8, REST, &TEST_SMALL_SPARES);
        let next_id = std::cell::Cell::new(0u32);
        let make = || {
            next_id.set(next_id.get() + 1);
            Some(next_id.get())
        };

        // 1. 大池 1 个 64 MiB 块全部占满（2×32 MiB，0 空洞）；
        //    小池：块 0 占用 12 MiB（留 4 MiB 空洞），块 1 占满后于 t=0 释放，块 2 占满后于 t=REST 释放。
        let _l_a = large.take(BLOCK / 2, 64 * KIB, 0, make).unwrap();
        let _l_b = large.take(BLOCK / 2, 64 * KIB, 0, make).unwrap();
        assert_eq!(large.blocks(), 1);

        let (s_keep1, _, _) = small.take(BLOCK_SMALL / 2, 64 * KIB, 0, make).unwrap();
        let (s_keep2, _, _) = small.take(4 * MIB, 64 * KIB, 0, make).unwrap();
        let (s_a1, _, _) = small.take(BLOCK_SMALL / 2, 64 * KIB, 0, make).unwrap();
        let (s_a2, _, _) = small.take(BLOCK_SMALL / 2, 64 * KIB, 0, make).unwrap();
        let (s_b1, _, _) = small.take(BLOCK_SMALL / 2, 64 * KIB, 0, make).unwrap();
        let (s_b2, _, _) = small.take(BLOCK_SMALL / 2, 64 * KIB, 0, make).unwrap();
        assert_eq!(small.blocks(), 3);
        small.give(s_a1, 0);
        small.give(s_a2, 0);
        small.give(s_b1, REST);
        small.give(s_b2, REST);
        small.rested(REST);

        // 独立探测：大池无 2 MiB 空洞，小池有 64 KiB 空洞，两者绝不互相遮蔽。
        assert!(!large.has_non_empty_hole(crate::resource::LARGE_HOLE_PROBE_BYTES, 64 * KIB, Ripe::ALL));
        assert!(small.has_non_empty_hole(crate::resource::SMALL_HOLE_PROBE_BYTES, 64 * KIB, Ripe::ALL));
        assert_eq!(small.blocks(), 3);

        // 2. 高压失衡救灾 `reclaim_empty_now`：仅释放已到期且整块全空的块，不动非空块也不动仍在静置期的块。
        let (released1, freed1) = small.reclaim_empty_now(REST);
        assert_eq!(released1.len(), 1);
        assert_eq!(freed1, BLOCK_SMALL);
        assert_eq!(small.blocks(), 2);

        // 3. 静置期满后再次 `reclaim_empty_now`：释放新成熟空块，仅留非空块。
        let (released2, freed2) = small.reclaim_empty_now(REST * 2);
        assert_eq!(released2.len(), 1);
        assert_eq!(freed2, BLOCK_SMALL);
        assert_eq!(small.blocks(), 1);

        // 4. 压力退出后恢复正常 `take_ripe`（兼容 `fcbab530`）：按 `ahead` 正常补建熟块后不再振荡。
        let (s_after, _, _) = small
            .take_ripe(256 * KIB, 64 * KIB, REST * 2, Ripe { started: 10, finished: 9, ahead: 1 }, make)
            .unwrap();
        assert_eq!(small.blocks(), 2);
        let (s_after2, _, _) = small
            .take_ripe(256 * KIB, 64 * KIB, REST * 2, Ripe { started: 11, finished: 10, ahead: 1 }, make)
            .unwrap();
        assert_eq!(small.blocks(), 2);
        let _ = (s_keep1, s_keep2, s_after, s_after2);
    }

    #[test]
    fn large_pool_2mib_probe_rejects_fragmented_1_5mib_holes_and_allows_2mib_hole() {
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1 << 10;
        static TEST_SPARES: AtomicUsize = AtomicUsize::new(2);

        let mut large: Pool<u32> = Pool::with_block_size(BLOCK, 4, REST, &TEST_SPARES);
        let next_id = std::cell::Cell::new(0u32);
        let make = || {
            next_id.set(next_id.get() + 1);
            Some(next_id.get())
        };

        // 构造 2 个 64 MiB 大块，每块均已用 62.5 MiB、仅剩 1.5 MiB 碎片空洞（总空闲 3 MiB >= 2 MiB，但无连续 2 MiB 洞）。
        let (b0_a, _, _) = large.take(32 * MIB, 64 * KIB, 0, make).unwrap();
        let (b0_b, _, _) = large.take(30 * MIB, 64 * KIB, 0, make).unwrap();
        let (b0_c, _, _) = large.take(512 * KIB, 64 * KIB, 0, make).unwrap();
        let (b1_a, _, _) = large.take(32 * MIB, 64 * KIB, 0, make).unwrap();
        let (b1_b, _, _) = large.take(30 * MIB + 512 * KIB, 64 * KIB, 0, make).unwrap();
        assert_eq!(large.blocks(), 2);
        assert_eq!(large.reusable_bytes(0), 3 * MIB);

        // 旧 512 KiB 探针会误判有洞，新 2 MiB 探针（LARGE_HOLE_PROBE_BYTES）正确拒绝碎片洞。
        assert!(large.has_non_empty_hole(512 * KIB, 64 * KIB, Ripe::ALL));
        assert!(!large.has_non_empty_hole(crate::resource::LARGE_HOLE_PROBE_BYTES, 64 * KIB, Ripe::ALL));

        // 释放与块 0 尾洞相邻的 512 KiB 块并静置到期，合并出真实连续 2 MiB 空洞后正常放行。
        large.give(b0_c, 0);
        large.rested(REST);
        assert!(large.has_non_empty_hole(crate::resource::LARGE_HOLE_PROBE_BYTES, 64 * KIB, Ripe::ALL));
        let _ = (b0_a, b0_b, b1_a, b1_b);
    }
}
