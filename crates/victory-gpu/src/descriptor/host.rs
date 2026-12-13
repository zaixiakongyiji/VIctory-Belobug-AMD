//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// 置位槽位并返回此前是否未置位（`true` 表示本次新加入，已有位时无写放大）。
    fn put_new(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit == 0 && bits.fetch_or(bit, AcqRel) & bit == 0
        })
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            out.push(n as u32 * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }

    /// The set slots selected by the same mask in each 64-slot word, in order.
    fn all(&self, mask: u64) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire) & mask, &mut out);
        }
        out
    }

    /// One part of a round-robin scan. The pattern repeats at every word boundary.
    fn part<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        const { assert!(PARTS > 0 && u64::BITS % PARTS == 0) };
        if part >= PARTS {
            return Vec::new();
        }
        let mask = (part..u64::BITS)
            .step_by(PARTS as usize)
            .fold(0, |mask, bit| mask | (1 << bit));
        self.all(mask)
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few thousandth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
/// 128 字节对齐分片锁，隔离 64B 缓存行与相邻行硬件预取对，消除大堆并发写伪共享。
#[repr(align(128))]
struct PaddedMadeLock(Mutex<()>);

/// 按堆规模选择紧凑或缓存行隔离的分片锁表（小堆 `< 16384` 保持紧凑，避免无谓多占 ~2 MiB）。
enum MadeLocks {
    Compact(Box<[Mutex<()>]>),
    Padded(Box<[PaddedMadeLock]>),
}

impl MadeLocks {
    const PADDED_THRESHOLD: usize = 16_384;

    fn new(count: usize, shards: usize) -> Self {
        if count >= Self::PADDED_THRESHOLD {
            Self::Padded((0..shards).map(|_| PaddedMadeLock(Mutex::new(()))).collect())
        } else {
            Self::Compact((0..shards).map(|_| Mutex::new(())).collect())
        }
    }

    #[inline]
    fn at(&self, shard: usize) -> &Mutex<()> {
        match self {
            Self::Compact(locks) => &locks[shard],
            Self::Padded(locks) => &locks[shard].0,
        }
    }
}

struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: MadeLocks,
}

impl Made {
    const LOCKS: usize = 1 << 14;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: MadeLocks::new(count, Self::LOCKS) }
    }

    #[inline]
    fn lock_index(index: u32) -> usize {
        index.wrapping_mul(0x9E37_79B1) as usize >> (32 - 14)
    }

    /// The lock slot `index` is made under. Neighbours have different ones,
    /// and so have the slots that threads which go through parts of a heap in
    /// step are at (with one of 512 by the slot's lowest bits, they stood 2 to
    /// 4 ms a frame of each in each other's way, run b5-small).
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks.at(Self::lock_index(index)).lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 按分片编号加锁（单分片分组批提交与微批提交复用）。
    fn lock_shard(&self, shard: usize) -> std::sync::MutexGuard<'_, ()> {
        self.locks.at(shard).lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 将待处理槽号按 `(Self::lock_index(idx), idx)` 排序去重，使同分片槽位相邻聚合，
    /// 供批处理循环在任意时刻至多持有 1 把 `Made` 分片锁。
    #[inline]
    fn sort_and_dedup_by_shard(slots: &mut Vec<u32>) {
        slots.sort_unstable_by_key(|&idx| (Self::lock_index(idx), idx));
        slots.dedup();
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Bitmask backing [`HostHeap::dynamic`] / [`HostHeap::release`] (64 slots per
/// word, 32 KiB for 262,144 slots: L1-resident and 64x faster to scan than
/// `Vec<bool>` under the contended `next` mutex).
struct DynamicBits {
    words: Vec<u64>,
    len: usize,
}

impl DynamicBits {
    fn new(len: usize) -> Self {
        Self { words: vec![0u64; len.div_ceil(64)], len }
    }

    /// Finds the first contiguous run of `n` free slots in `[lo, hi)`.
    fn find_in(&self, lo: usize, hi: usize, n: usize) -> Option<usize> {
        if hi <= lo || hi - lo < n {
            return None;
        }
        if n == 1 {
            let mut i = lo;
            while i < hi {
                let w_idx = i >> 6;
                let bit = i & 63;
                let end_bit = (hi - (w_idx << 6)).min(64);
                let mask = if end_bit == 64 { u64::MAX } else { (1u64 << end_bit) - 1 } & !((1u64 << bit) - 1);
                let free = !self.words[w_idx] & mask;
                if free != 0 {
                    return Some((w_idx << 6) + free.trailing_zeros() as usize);
                }
                i = (w_idx + 1) << 6;
            }
            return None;
        }
        let mut run = 0usize;
        let mut i = lo;
        while i < hi {
            let w_idx = i >> 6;
            let bit = i & 63;
            let end_bit = (hi - (w_idx << 6)).min(64);
            let avail = end_bit - bit;
            let word = self.words[w_idx];
            if bit == 0 && avail == 64 {
                if word == 0 {
                    run += 64;
                    if run >= n {
                        return Some(i + 64 - run);
                    }
                    i += 64;
                    continue;
                }
                if word == u64::MAX {
                    run = 0;
                    i += 64;
                    continue;
                }
            }
            for b in bit..end_bit {
                if (word & (1u64 << b)) != 0 {
                    run = 0;
                } else {
                    run += 1;
                    if run == n {
                        return Some((w_idx << 6) + b + 1 - n);
                    }
                }
            }
            i = (w_idx + 1) << 6;
        }
        None
    }

    fn find_run(&self, cursor: usize, n: usize) -> Option<usize> {
        if n == 0 || n > self.len {
            return None;
        }
        if let Some(at) = self.find_in(cursor, self.len, n) {
            return Some(at);
        }
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(self.len);
        self.find_in(0, second_end, n)
    }

    /// Whether slot `index` is marked taken. `None` when `index` is past the mask.
    fn occupied(&self, index: usize) -> Option<bool> {
        if index >= self.len {
            return None;
        }
        let word = *self.words.get(index >> 6)?;
        Some(word & (1u64 << (index & 63)) != 0)
    }

    #[inline]
    fn is_set(&self, index: usize) -> bool {
        self.occupied(index).unwrap_or(false)
    }

    #[inline]
    fn set_bit(&mut self, index: usize) {
        if index < self.len {
            self.words[index >> 6] |= 1u64 << (index & 63);
        }
    }

    #[inline]
    fn clear_bit(&mut self, index: usize) {
        if index < self.len {
            self.words[index >> 6] &= !(1u64 << (index & 63));
        }
    }

    fn set_range(&mut self, first: usize, n: usize) {
        let mut i = first;
        let end = first + n;
        while i < end {
            let w = i >> 6;
            let bit = i & 63;
            let take = (64 - bit).min(end - i);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            self.words[w] |= mask;
            i += take;
        }
    }

    /// Clears `first..end` and returns how many slots were previously taken.
    fn clear_range(&mut self, first: usize, end: usize) -> u32 {
        let mut given = 0u32;
        let mut i = first;
        while i < end {
            let w = i >> 6;
            let bit = i & 63;
            let take = (64 - bit).min(end - i);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            i += take;
        }
        given
    }
}

/// `HostHeap::queue_texture` / `tabled_in` 写端 16 分片异步入队缓冲项，消除录制/同步线程对 `self.textures` 的锁争用。
const TEX_PENDING_SHARDS: usize = 16;

#[derive(Clone, Copy)]
enum PendingTexWrite {
    Written { index: u32, frame: u64, due: u64, seen: bool },
    Remove { index: u32 },
    TakeOutTabled { index: u32 },
}

#[repr(align(64))]
struct PaddedTexPending(Mutex<Vec<PendingTexWrite>>);

impl PaddedTexPending {
    fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

pub(crate) struct HostHeap {
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    /// `VICTORY_SWEEP_PER_HEAP=1` 模式下原子认领帧戳（先抢占再进 `WHOLE_PASS`，消除兄弟线程陪等）。
    pub(crate) buffer_claimed: std::sync::atomic::AtomicU64,
    /// `changed` 缓冲变更位图单调版本号，供 `heap_buffer_pass` 同帧零变更快速跳过重复入队。
    buffer_changes_seq: std::sync::atomic::AtomicU64,
    /// 按 64 槽分块的标题槽位修改版本号（每写入/镜像/清零递增），供 `draw::State::tables` 免重哈希复用 `FreshTable`。
    slot_block_ver: Vec<std::sync::atomic::AtomicU64>,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// 非采样器标题槽（`0..count`）原子状态字（低 3 位为静态空视图种类 `NULL_*`，高 5 位编码
    /// `SLOT_HAS_KEPT`/`SLOT_IN_BUFFERS`/`SLOT_SPANNED`/`SLOT_HAS_TWIN`/`SLOT_STRIDES_DIRTY`），
    /// 供 `sync_heaps` 与 `hbp_work` 无锁秒跳已干净空槽。
    slot_state: Vec<std::sync::atomic::AtomicU8>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// Lock-free count mirror of `away.len()` so `texture_slot_here` skips locking when empty.
    away_len: std::sync::atomic::AtomicU32,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Raw COM pointer mirror of `kept` for lock-free same-resource fast-path
    /// on exclusively-owned dynamic slots (`index >= self.count`).
    kept_raw: Box<[std::sync::atomic::AtomicUsize]>,
    /// 标志本堆动态区（`index >= self.count`）是否曾通过旧路径写入过非空 `kept`；
    /// 未写入时 `make_listed_slot`/`keep_none_fast` 可直接跳过 2 MiB `kept_raw` 数组探测。
    dyn_kept_any: std::sync::atomic::AtomicBool,
    /// Last frame on which incremental `kept` reclamation ran for this heap.
    kept_sweep_frame: std::sync::atomic::AtomicU64,
    /// Rolling cursor across `0..self.dynamic` for idle dynamic-slot `kept` reclamation.
    kept_dyn_cursor: std::sync::atomic::AtomicU32,
    /// Rolling cursor across `0..self.count` for dead title-slot `kept` reclamation.
    kept_title_cursor: std::sync::atomic::AtomicU32,
    /// Where the search for free dynamic slots starts, which are taken
    /// (by lists not yet reset), and which free slots have already stayed
    /// unused across one full `kept` sweep cycle (`idle_seen`).
    next: Mutex<(u32, DynamicBits, DynamicBits)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// 写端 16 分片待合并缓冲队列（由 `heap_textures` 侧批量排空进 `textures`），彻底解除录制/同步线程锁争用。
    tex_pending: Box<[PaddedTexPending]>,
    /// `tex_pending` 待排空事件总数（空时 `drain_pending_textures` 零锁直退）。
    tex_pending_count: std::sync::atomic::AtomicUsize,
    /// `textures.writes` 无锁原子镜像，供 `texture_news()` 零锁读取。
    texture_writes: std::sync::atomic::AtomicU64,
    /// Its slots ([`Queued`]).
    queued: std::sync::Arc<Queued>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// 每 32 个标题槽共享一个 64-bit 原子字 `[高 32 位: 帧戳 | 低 32 位: 本帧已置位位图]`，
    /// 供 `slots_tabled(first, n, frame)` 在 `n > 1` 时批量原子置位并跳过同帧重复标脏。
    tabled_fast: Vec<std::sync::atomic::AtomicU64>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
}

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=0`:
/// its lock is taken for every write, as before).
///
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (run city4, timeline 113).
/// What is done is the same: forgetting a slot that is not there does
/// nothing.
///
/// Run heapsync-ab3 (A/B in the street): 13,300 of 13,500 such writes a
/// frame left it alone; making views 1.7 ms a frame against 2.4, the pass
/// 11.7-12.0 ms against 13.2-13.8; the picture the same.
/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_none_or(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
    /// When it was asked (`crate::host::now_ms`), for `crate::texlate`.
    asked: u64,
    /// 是否要求对应宿主纹理已确认完成首传落地（`show_after` / `show_ahead` 为 `true`）；
    /// 若所属列表未实际上传（如 `staging()` 暂挂或 `detile_checked` 失败），重入队列而非暴露脏回收显存。
    require_uploaded: bool,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER`, on; 0: at once, as before; A/B-able).
///
/// [`show_after`] left out slots made "at once" from a draw's table, the
/// texture pass's paths that are no upload of theirs, and the heap's own
/// look at buffer views: the device losses of steps-ab2, start-3 and the
/// user's play-1125-2107 (no ray tracing) were all page faults at the first
/// byte of a texture in a block made that millisecond, its slot changed "at
/// once" while lists sent before read that slot by index (its neighbours,
/// shown after their upload, did not fault).
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_none_or(|v| v != "0"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record.
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run ([`crate::pool::begun_before`]). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn neutral_hits() -> u64 {
    LATE[3].load(std::sync::atomic::Ordering::Relaxed)
}

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// Whether a slot that is let go, or whose view waits or could not be made,
/// keeps a neutral grey stand-in resource handle (`VICTORY_GRAY_WAITING=1`;
/// unset: off).
fn gray_waiting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_GRAY_WAITING").is_some_and(|v| v == "1");
        if on {
            tracing::info!("slots let go or waiting show the neutral grey, not black (VICTORY_GRAY_WAITING)");
        }
        on
    })
}

/// The slices [`neutral`] has, for a 2D array's view: one slice would leave
/// every slice after the first reading zeros (a null), which colour transforms
/// decode as green. More than any array resource observed; loads past it still
/// return zero.
const NEUTRAL_SLICES: u32 = 256;

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                // RGB = 0x80 (~0.502 neutral midpoint for diffuse/normal/roughness),
                // A = 0x7F (~0.498 < 0.5) so alpha-cutout foliage/leaf cards cleanly
                // discard while streaming instead of flashing solid/stippled grey quads.
                for pixel in std::slice::from_raw_parts_mut(data, 256).chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[0x80, 0x80, 0x80, 0x7F]);
                }
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: NEUTRAL_SLICES as u16,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                for slice in 0..NEUTRAL_SLICES {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&made),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: slice },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                }
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Whether a view in `format` reads as colour, which [`neutral`]'s grey
/// stands in for. Integer views read the grey bytes as an integer (a
/// garbage value where a null gave zero, which a title may use as an index
/// or a mask), and depth/stencil views are compared against a reference
/// rather than sampled as colour (devices disagree on what a grey RGBA8
/// comparison gives), so both keep their null.
fn neutral_format(format: u32) -> bool {
    use crate::resource::{DEPTH_FORMATS, pc_format};
    let format = pc_format(format);
    // The depth plane of 16-bit depth-stencil formats (118-120 become 45-47)
    // and the R24G8 family's planes.
    const DEPTH_VIEWS: [u32; 10] = [19, 20, 21, 22, 40, 44, 45, 46, 47, 55];
    if DEPTH_FORMATS.iter().any(|&(typed, _)| typed == format) || DEPTH_VIEWS.contains(&format) {
        return false;
    }
    // DXGI's *_UINT and *_SINT formats: 22 and 47 are stencil planes.
    !matches!(
        format,
        3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 22 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 47 | 50 | 52
            | 57 | 59 | 62 | 64
    )
}

/// Binds [`neutral`] at `at` as a 2D texture's view or an array's, the
/// dimensions it has, if `format` reads as colour (and it is not a depth
/// texture's: `depth`); false: nothing is written.
fn neutral_at(
    format: u32,
    dimension: u32,
    array_size: u32,
    depth: bool,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    if depth || !neutral_format(format) {
        return false;
    }
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: array_size.clamp(1, NEUTRAL_SLICES),
                    ..Default::default()
                },
            },
        },
        _ => return false,
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        return false;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    true
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D colour texture's or an array's; else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let (format, dimension, array_size, depth) = match view {
        View::Shader(r, Some(desc)) => (
            desc[0],
            desc[1],
            desc[7],
            crate::resource::is_depth(*r as crate::object::This),
        ),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            (desc[0], desc[1], desc[7], resource[12] & 2 != 0)
        }
        _ => (0, 0, 0, false),
    };
    if neutral_at(format, dimension, array_size, depth, at) {
        return neutral().cloned();
    }
    null_for(view, at);
    None
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Texture slots whose `ahead` copy-queue upload failed or returned empty/incomplete:
/// `(heap_ptr, slot_index, handle, record_key)`. Drained by `texture_slots_remapped`
/// so the slot is immediately re-queued for normal list upload instead of remaining
/// permanently stuck on the flat grey `neutral` placeholder.
static AHEAD_REQUEUE: Mutex<Vec<(usize, u32, u64, u64)>> = Mutex::new(Vec::new());
static AHEAD_REQUEUE_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Zero-overhead atomic texture-lifecycle health telemetry (logged every 5s as `TEX_HEALTH`):
/// `[0]` flip `make()` returned `None` (re-queued), `[1]` flip found unmapped (re-queued),
/// `[2]` `mirror()` dropped `keep_shown` to `NULL` due to `!room_lately()`,
/// `[3]` `ahead` copy-queue failure/empty re-queued, `[4]` upload refused due to `!room`,
/// `[5]` successful `texture_slots_flip`, `[6]` flip skipped because slot key changed/gone.
pub(crate) static TEX_HEALTH: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

fn requeue_ahead(heap: usize, index: u32, handle: u64, key: u64) {
    TEX_HEALTH[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut pending = AHEAD_REQUEUE.lock().unwrap_or_else(|e| e.into_inner());
    pending.push((heap, index, handle, key));
    AHEAD_REQUEUE_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// 经由 `read_into` 安全读取标题描述符槽位的记录键；页未映射时返回 `None`，非视图记录返回 `Some(0)`。
fn safe_record_key(handle: u64) -> Option<u64> {
    if handle == 0 {
        return None;
    }
    let mut raw = [0u8; 12];
    if !crate::host::read_into(handle as *const u8, &mut raw) {
        return None;
    }
    let tag = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let i = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let generation = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    Some(if tag == VIEW_TAG {
        u64::from(generation) << 32 | u64::from(i)
    } else {
        0
    })
}

/// 增量 `HostHeap::kept` 回收每帧限额常量：确保无锁快跳为主、每帧耗时 < 50 µs 且永不挤占动态槽余量。
const DYN_KEPT_SCAN_BUDGET: u32 = 4096;
const DYN_KEPT_CLEAR_LIMIT: usize = 256;
const DYN_KEPT_MIN_FREE: u32 = 4096;
const TITLE_KEPT_SCAN_BUDGET: u32 = 1024;
const TITLE_KEPT_RECLAIM_LIMIT: usize = 64;
const TITLE_KEPT_LIVE_PROBES: usize = 64;
const TITLE_KEPT_MAPPED_PROBES: usize = 32;

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame). By description without
    /// its filler words (`crate::resource::without_filler`), which do not
    /// change the size.
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        let desc = crate::resource::without_filler(desc);
        *self.sizes.entry(desc).or_insert_with(|| crate::resource::placed_bytes(&desc))
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        // Uninitialized / placeholder views with address 0 must not enter
        // `Spans` or evict one another (prevented 146k+ false `unmake_stale`
        // null wipes and mutex storms in Wave 6).
        if start == 0 || end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with. Under `Rule::Start`, two
        // textures only clash if their byte ranges actually overlap AND one
        // starts inside the other's head block (`min(HEAD, len)`): small
        // packed textures (`256B_*` / `LINEAR`, 256-byte aligned on Scarlett)
        // placed adjacent (`old_end <= start`) must never evict each other.
        let new_head = HEAD.min(end - start);
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(new_head))
                .filter(|&(&at, &(old_end, _))| {
                    at < end
                        && start < old_end
                        && (at >= start || start < at.saturating_add(HEAD.min(old_end - at)))
                })
                .map(|(&at, _)| at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// `min(HEAD, len)` bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        let head = HEAD.min(end.saturating_sub(start));
        self.by_start.range(start.saturating_add(head)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static PAGE_WRITTEN_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
    PAGE_WRITTEN_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static REMAPPED_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
    REMAPPED_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    checked: TextureRecheck,
    /// When the slot first waited for this (`crate::host::now_ms`), for
    /// `crate::texlate`: kept over writes until it is brought up to date;
    /// and whether it waited for its memory meanwhile.
    since: u64,
    waited: bool,
    /// When a look last found its memory away (or no more of it): 0 none.
    away: u64,
}

/// The last whole upload of a texture picked by index. A zero fingerprint
/// means the slot has no recheck scheduled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextureRecheck {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) fingerprint: u64,
    pub(crate) unchanged_looks: u8,
    pub(crate) uploaded: u64,
    /// This descriptor has already had an in-place change without a notice.
    pub(crate) changed_in_place: bool,
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    /// 按 `(due_frame, slot_index)` 维护的到期有序索引，`all_due_and_census(frame)` 仅扫到期子集（O(due)）。
    by_due: std::collections::BTreeSet<(u64, u32)>,
    /// 增量计数：已查询未上传槽位数（`mapped == 0 && looks > 0`，对应 `census[2]`）。
    waiting_mem: u64,
    /// 增量计数：部分上传槽位数（`mapped > 0`，对应 `census[3]`）。
    partly_count: u64,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Which slots are in `slots`, for those who only want one out
    /// ([`Queued`]).
    queued: std::sync::Arc<Queued>,
}

/// 单条到期纹理槽的完整快照，供 `heap_textures` 单次拉取并跳过逐槽 `checked`/`mapped`/`since` 加锁。
#[derive(Clone, Copy)]
pub(crate) struct DueSlot {
    pub(crate) index: u32,
    pub(crate) write: u64,
    pub(crate) checked: Option<TextureRecheck>,
    pub(crate) mapped: u64,
    pub(crate) since: (u64, bool, u64),
}

/// 长期未映射僵尸槽的连续未命中阈值（`looks >= 4 && mapped == 0 && checked.fingerprint == 0`）。
pub(crate) const ZOMBIE_LOOKS_THRESHOLD: u8 = 4;
/// 长期未映射僵尸槽转入休眠（移出 `by_due` 定时轮询、仅留 `slots` 映射待重映射/覆写 1 帧唤醒）的阈值。
pub(crate) const ZOMBIE_DORMANT_LOOKS: u8 = 16;
/// 休眠僵尸槽的 `due` 哨兵值：凡 `due == DORMANT_DUE` 的条目不驻留 `by_due`，彻底退出周期轮询。
const DORMANT_DUE: u64 = u64::MAX;
/// 存在 `fresh`/`partly` 积压时，单轮允许轮询的僵尸槽上限（严格按 `by_due` 到期先后 FIFO）。
pub(crate) const ZOMBIE_POLL_QUOTA_WITH_FRESH: usize = 256;
/// 长期未映射僵尸槽的退避下限/上限帧数，以及按槽位散列打散的掩码（`index % 32`）。
pub(crate) const ZOMBIE_BACKOFF_MIN_FRAMES: u64 = 64;
pub(crate) const ZOMBIE_BACKOFF_MAX_FRAMES: u64 = 256;
const ZOMBIE_STAGGER_MASK: u64 = 31;

/// 根据近期帧耗（ms）计算长期未映射僵尸槽的退避上限帧数（约 6 s，钳位至 `[64, 256]` 帧），
/// 避免低帧率（`8–12 fps`）场景退避坍缩至 `2–4` 帧触发万级同步唤醒。
#[inline]
pub(crate) fn zombie_look_cap(frame_time_ms: u64) -> u64 {
    (6000 / frame_time_ms.max(1)).clamp(ZOMBIE_BACKOFF_MIN_FRAMES, ZOMBIE_BACKOFF_MAX_FRAMES)
}

/// `heap_textures` 循环内收集的队列状态变更，循环结束后在单次 `self.textures.lock()` 内批量提交。
#[derive(Clone, Copy)]
pub(crate) enum TextureQueueOp {
    Done {
        index: u32,
        write: u64,
        again: Option<(u64, u64)>,
    },
    Later {
        index: u32,
        write: u64,
        frame: u64,
        most: u64,
        zombie_most: u64,
    },
    Recheck {
        index: u32,
        write: u64,
        due: u64,
        checked: TextureRecheck,
    },
    Held {
        index: u32,
        write: u64,
        due: u64,
    },
}

/// A bit for each slot of a heap's [`TextureQueue`], changed under its lock
/// and read without it: most of the 50,000 descriptors a frame written,
/// looked at and made are not textures, and all of them took that lock to
/// take nothing out of the queue (12 ms a frame of waiting, run city1).
/// Empty: not known.
#[derive(Default)]
pub(crate) struct Queued(Box<[std::sync::atomic::AtomicU64]>);

impl Queued {
    fn new(slots: u32) -> Queued {
        Queued((0..slots.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    fn set(&self, slot: u32, there: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Some(word) = self.0.get(slot as usize / 64) {
            let bit = 1 << (slot % 64);
            if there {
                word.fetch_or(bit, SeqCst);
            } else {
                word.fetch_and(!bit, SeqCst);
            }
        }
    }

    /// Whether `slot` may be in the queue.
    fn may(&self, slot: u32) -> bool {
        let word = self.0.get(slot as usize / 64);
        word.is_none_or(|w| w.load(std::sync::atomic::Ordering::SeqCst) >> (slot % 64) & 1 != 0)
    }
}

/// 到期纹理槽的三级分桶快照：
/// - 桶 1（最高优先）：`partly`（`mapped > 0`）+ `fresh`（`looks == 0 && mapped == 0`）；
/// - 桶 2（次优先）：`recent`（`0 < looks < 4` 短期重试或 `checked.fingerprint != 0` 定期复查）；
/// - 桶 3（最低优先）：`zombie`（`looks >= 4 && mapped == 0 && checked.fingerprint == 0`，保持 `by_due` FIFO 序）。
#[derive(Default)]
struct DueBuckets {
    partly: Vec<(u64, DueSlot)>,
    fresh: Vec<(u64, DueSlot)>,
    recent: Vec<(u64, DueSlot)>,
    zombie: Vec<DueSlot>,
}

impl TextureQueue {
    #[inline]
    fn count_delta(w: &Waiting) -> (u64, u64) {
        if w.mapped > 0 {
            (0, 1)
        } else if w.looks > 0 {
            (1, 0)
        } else {
            (0, 0)
        }
    }

    fn insert(&mut self, index: u32, mut waiting: Waiting) {
        if waiting.due == DORMANT_DUE {
            waiting.due = DORMANT_DUE - 1;
        }
        let new_due = waiting.due;
        let (nw, np) = Self::count_delta(&waiting);
        if let Some(old) = self.slots.insert(index, waiting) {
            if old.due != DORMANT_DUE {
                self.by_due.remove(&(old.due, index));
            }
            let (ow, op) = Self::count_delta(&old);
            self.waiting_mem = self.waiting_mem - ow + nw;
            self.partly_count = self.partly_count - op + np;
        } else {
            self.queued.set(index, true);
            self.waiting_mem += nw;
            self.partly_count += np;
        }
        self.by_due.insert((new_due, index));
    }

    #[cfg(test)]
    fn take_out(&mut self, index: u32) -> bool {
        if self.take_out_keep_queued(index) {
            self.queued.set(index, false);
            true
        } else {
            false
        }
    }

    /// 将 `index` 移出 `slots`/`by_due` 但暂不清除 `queued` 原子位，交由 `HostHeap` 持写端分片锁核对无在途 `Written` 后安全清位。
    fn take_out_keep_queued(&mut self, index: u32) -> bool {
        if let Some(old) = self.slots.remove(&index) {
            if old.due != DORMANT_DUE {
                self.by_due.remove(&(old.due, index));
            }
            let (ow, op) = Self::count_delta(&old);
            self.waiting_mem -= ow;
            self.partly_count -= op;
            true
        } else {
            false
        }
    }

    /// 原子同步 `by_due` 索引与增量计数器，防止任何状态转换造成索引漂移。
    fn update_same(&mut self, index: u32, write: u64, f: impl FnOnce(&mut Waiting)) -> bool {
        let Some(w) = self.slots.get_mut(&index).filter(|w| w.write == write) else {
            return false;
        };
        let old_due = w.due;
        let (ow, op) = Self::count_delta(w);
        f(w);
        let new_due = w.due;
        let (nw, np) = Self::count_delta(w);
        if new_due != old_due {
            if old_due != DORMANT_DUE {
                self.by_due.remove(&(old_due, index));
            }
            if new_due != DORMANT_DUE {
                self.by_due.insert((new_due, index));
            }
        }
        self.waiting_mem = self.waiting_mem - ow + nw;
        self.partly_count = self.partly_count - op + np;
        true
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: TextureRecheck::default(), since, waited, away });
    }

    /// What a slot written again keeps of its wait.
    fn kept(&self, index: u32) -> (u64, bool, u64) {
        self.slots.get(&index).map_or_else(
            || (crate::host::now_ms(), false, 0),
            |w| (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away),
        )
    }

    #[cfg(test)]
    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _, _) = self.all_due_and_census(frame, max > 0);
        Self::in_order(due, max).into_iter().map(|d| (d.index, d.write)).collect()
    }

    /// 按 `by_due.range(..=(frame, u32::MAX))` 仅扫描到期槽（O(due)），产出三级分桶、精确 `census`
    /// 与真实积压数 `fresh_due`（`partly + fresh`）。
    fn all_due_and_census(&self, frame: u64, collect: bool) -> (DueBuckets, [u64; 5], usize) {
        let mut due = DueBuckets::default();
        let mut due_count = 0u64;
        let mut max_wait = 0u64;
        let mut fresh_due = 0usize;
        for &(_, index) in self.by_due.range(..=(frame, u32::MAX)) {
            let Some(w) = self.slots.get(&index) else {
                continue;
            };
            due_count += 1;
            max_wait = max_wait.max(frame.saturating_sub(w.written));
            let is_partly = w.mapped > 0;
            let is_fresh = !is_partly && w.looks == 0;
            if is_partly || is_fresh {
                fresh_due += 1;
            }
            if collect {
                let item = DueSlot {
                    index,
                    write: w.write,
                    checked: (w.checked.fingerprint != 0).then_some(w.checked),
                    mapped: w.mapped,
                    since: (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away),
                };
                if is_partly {
                    due.partly.push((w.written, item));
                } else if is_fresh {
                    due.fresh.push((w.written, item));
                } else if w.looks < ZOMBIE_LOOKS_THRESHOLD || w.checked.fingerprint != 0 {
                    due.recent.push((w.written, item));
                } else {
                    due.zombie.push(item);
                }
            }
        }
        let census = [
            self.slots.len() as u64,
            due_count,
            self.waiting_mem,
            self.partly_count,
            max_wait,
        ];
        (due, census, fresh_due)
    }

    /// 按三级严格优先队列组装单轮到期列表：
    /// 1. 桶 1：`partly` -> `fresh`（同桶内按写序号新旧交替，杜绝单端饥饿）；
    /// 2. 桶 2：`recent`（短期重试与定期复查，同桶内新旧交替）；
    /// 3. 桶 3：`zombie`（长期未映射僵尸槽，保持 `by_due` 到期 FIFO 序；存在 `fresh`/`partly` 积压时
    ///    限额 `<= ZOMBIE_POLL_QUOTA_WITH_FRESH`，空闲时不受限，零丢弃、零饥饿）。
    fn in_order(due: DueBuckets, max: usize) -> Vec<DueSlot> {
        if max == 0 {
            return Vec::new();
        }
        let has_fresh = !due.partly.is_empty() || !due.fresh.is_empty();
        let total = due.partly.len() + due.fresh.len() + due.recent.len() + due.zombie.len();
        let mut order: Vec<DueSlot> = Vec::with_capacity(max.min(total));
        let push_alternating = |mut items: Vec<(u64, DueSlot)>, order: &mut Vec<DueSlot>| {
            if order.len() >= max || items.is_empty() {
                return;
            }
            items.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.write));
            let (mut hi, mut lo) = (0usize, items.len());
            let mut take_new = true;
            while order.len() < max && hi < lo {
                let item = if take_new {
                    let v = items[hi];
                    hi += 1;
                    v
                } else {
                    lo -= 1;
                    items[lo]
                };
                take_new = !take_new;
                order.push(item.1);
            }
        };
        push_alternating(due.partly, &mut order);
        push_alternating(due.fresh, &mut order);
        push_alternating(due.recent, &mut order);
        if order.len() < max && !due.zombie.is_empty() {
            let remaining = max - order.len();
            let limit = if has_fresh {
                remaining.min(ZOMBIE_POLL_QUOTA_WITH_FRESH)
            } else {
                remaining
            };
            order.extend(due.zombie.into_iter().take(limit));
        }
        order
    }

    /// Slot `index` is up to date: out of the queue until written again.
    #[cfg(test)]
    fn done(&mut self, index: u32, write: u64) {
        if self.slots.get(&index).is_some_and(|w| w.write == write) {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now:
    /// - 短期未映射（`looks < 4`）或部分已映射（`mapped > 0`）沿用 `most`（`VICTORY_TEXTURE_LOOK_MS`）快退避；
    /// - 长期未映射僵尸槽（`4 <= looks < 16 && mapped == 0`）升级至 `zombie_most`（`64..=256` 帧）并叠加
    ///   `index % 32` 错峰，避免低帧率下万级僵尸槽同帧集中惊群；
    /// - 持续未映射达 `ZOMBIE_DORMANT_LOOKS`（16）且 `mapped == 0 && checked.fingerprint == 0` 时移出
    ///   `by_due` 进入休眠（`due = DORMANT_DUE`），仍保留于 `slots` 与 `Spans`，由 `REMAPPED`/`written`/`changed`
    ///   1 帧即时唤醒归队，彻底消除 5 小时后 `bk` 与红黑树膨胀。
    fn later_with_cap(&mut self, index: u32, write: u64, frame: u64, most: u64, zombie_most: u64) {
        self.update_same(index, write, |w| {
            if w.mapped == 0 {
                w.checked = TextureRecheck::default();
            }
            let prev_looks = w.looks;
            let next_looks = prev_looks.saturating_add(1);
            w.looks = next_looks;
            w.away = crate::host::now_ms();
            if w.mapped == 0 && w.checked.fingerprint == 0 && next_looks >= ZOMBIE_DORMANT_LOOKS {
                w.due = DORMANT_DUE;
            } else {
                let wait = if w.mapped > 0 || prev_looks < ZOMBIE_LOOKS_THRESHOLD {
                    (1u64 << prev_looks.min(16)).min(most.max(1))
                } else {
                    let cap = zombie_most.clamp(ZOMBIE_BACKOFF_MIN_FRAMES, ZOMBIE_BACKOFF_MAX_FRAMES);
                    let base = (1u64 << prev_looks.saturating_add(2).min(16)).clamp(ZOMBIE_BACKOFF_MIN_FRAMES, cap);
                    base.saturating_add(u64::from(index) & ZOMBIE_STAGGER_MASK)
                };
                w.due = frame.saturating_add(wait).min(DORMANT_DUE - 1);
            }
        });
    }

    #[cfg(test)]
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        self.later_with_cap(index, write, frame, most, ZOMBIE_BACKOFF_MIN_FRAMES);
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]).
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if self.update_same(index, write, |w| {
            let clamped = due.min(DORMANT_DUE - 1);
            w.due = if w.due == DORMANT_DUE { clamped } else { w.due.max(clamped) };
        }) {
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if self.update_same(index, write, |w| {
                w.due = w.due.min(frame);
            }) {
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        self.update_same(index, write, |w| {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        });
    }

    /// Look at the texture again from frame `due`, unless its descriptor
    /// was rewritten during the pass.
    fn recheck(&mut self, index: u32, write: u64, due: u64, checked: TextureRecheck) {
        self.update_same(index, write, |w| {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = checked;
        });
    }

    /// 批量应用一轮 `heap_textures` 收集的队列状态变更（单锁提交），同时收集被移出队列的槽位供调用方分片安全清 `queued`。
    fn apply_batch_collect(&mut self, ops: &[TextureQueueOp], removed: &mut Vec<u32>) {
        for &op in ops {
            match op {
                TextureQueueOp::Done { index, write, again } => match again {
                    Some((frame, mapped)) => self.partly(index, write, frame, mapped),
                    None => {
                        if self.slots.get(&index).is_some_and(|w| w.write == write)
                            && self.take_out_keep_queued(index)
                        {
                            removed.push(index);
                        }
                    }
                },
                TextureQueueOp::Later { index, write, frame, most, zombie_most } => {
                    self.later_with_cap(index, write, frame, most, zombie_most);
                }
                TextureQueueOp::Recheck { index, write, due, checked } => {
                    self.recheck(index, write, due, checked);
                }
                TextureQueueOp::Held { index, write, due } => {
                    self.hold(index, write, due);
                }
            }
        }
    }

    #[cfg(test)]
    fn apply_batch(&mut self, ops: &[TextureQueueOp]) {
        let mut removed = Vec::new();
        self.apply_batch_collect(ops, &mut removed);
        for index in removed {
            self.queued.set(index, false);
        }
    }

    #[cfg(test)]
    fn checked(&self, index: u32, write: u64) -> Option<TextureRecheck> {
        self.slots
            .get(&index)
            .filter(|w| w.write == write && w.checked.fingerprint != 0)
            .map(|w| w.checked)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: TextureRecheck::default(), since, waited, away });
    }

    #[cfg(test)]
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// O(due) 统计（测试用；生产路径直接由 `all_due_and_census` 一次返回）。
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        self.all_due_and_census(frame, false).1
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// What else the table of strides says of a typed buffer view of an integer
/// format (`victory_shader::emit::VIEW_INTEGER`); 0 for any other view.
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). With no raw twin,
/// an untyped structured view also needs that copy to be 16-byte aligned.
/// A typed view of 12-byte elements also needs its own copy when its start
/// is a multiple of 16 but not a multiple of 12.
/// Where in its host copy a buffer view may start: on its element, and a
/// raw view on 16 bytes. The host refuses a raw view whose first byte is
/// not 16-byte aligned in its buffer (`DXGI_ERROR_INVALID_CALL`), where
/// the console takes any dword.
fn copy_alignment(element: u64, raw: bool) -> u64 {
    if raw {
        element.max(u64::from(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT))
    } else {
        element
    }
}

/// Whether `view` is made as a raw buffer view on the host: constant
/// buffers and buffer views with the raw flag.
#[cfg(test)]
fn view_raw(view: &View) -> bool {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Constant(..) => return true,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => (*unordered, words),
            Err(_) => return false,
        },
        _ => return false,
    };
    if words[1] != 1 {
        return false;
    }
    if unordered {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { uav_desc(words).Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0
    } else {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { srv_desc(words).Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
    }
}

fn off_elements(offset: u64, stride: u32, raw: bool, element: u64, has_raw_twins: bool) -> bool {
    let needs_raw = stride > 0 && stride.is_multiple_of(4) && !has_raw_twins;
    let align = copy_alignment(element, raw || needs_raw);
    if raw || needs_raw {
        !offset.is_multiple_of(align)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        align > 0 && !offset.is_multiple_of(align)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    // Pick the same copy when creating the descriptor and when refreshing it,
    // even if the latter lookup comes before the title creates its view heap.
    if stride > 0 {
        probe_view_limit();
    }
    let has_raw_twins = victory_shader::emit::raw_views() != 0;
    if !off_elements(offset, stride, raw, element, has_raw_twins) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host
                .next
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .1
                .occupied((index - host.count) as usize);
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        // (hazza) `VICTORY_VIEW_HEAP_BITS=22`: heaps of twice the views where the host takes
        // them, some three million dynamic slots in place of one: the open world asks for more
        // than a million a frame in its busier places, and a draw that does not get its table is
        // not drawn. Shaders are translated for the heap's size, so a change re-translates them.
        let big = std::env::var("VICTORY_VIEW_HEAP_BITS").is_ok_and(|v| v.trim() == "22")
            && fits(if raw_twins() { 4 * RAW_TWINS } else { 2 * UNCAPPED_VIEWS });
        BIG_HEAP.store(big, std::sync::atomic::Ordering::Relaxed);
        let scale = if big { 2 } else { 1 };
        let twins = raw_twins() && fits(2 * scale * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(scale * RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            scale * RAW_TWINS
        } else if fits(scale * UNCAPPED_VIEWS) {
            scale * UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Whether view heaps are of the bigger size (`VICTORY_VIEW_HEAP_BITS=22`, and the host took one).
static BIG_HEAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). 2^18 ran out in the title's bigger places (session
/// play-1125-0127: 27,000 to 35,000 tables a frame, up to 3,285 of them
/// refused, with 2,639 indirect draws and dispatches).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if BIG_HEAP.load(std::sync::atomic::Ordering::Relaxed) { u32::MAX } else { DYNAMIC << 2 })
    });
    if null < PORTABLE_VIEWS {
        return DYNAMIC;
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        // Sampler heaps always back the full 2,048 hardware limit and reserve
        // slot 2,047 as a permanent null point sampler so `umin(index, 2047)`
        // in `victory-shader` never reads past smaller title sampler heaps.
        const SAMPLERS: u32 = 2048;
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            SAMPLERS - 1
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if sampler {
            let fitted = count.min(SAMPLERS - 1);
            match make(SAMPLERS) {
                Ok(heap) => (heap, fitted, SAMPLERS),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // The strides, then the views' title addresses
                // (`victory_shader::emit::VIEW_ADDRESSES`).
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_BYTES);
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let queued = std::sync::Arc::new(Queued::new(if sampler { 0 } else { count }));
        let h = HostHeap {
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(0),
            buffer_claimed: std::sync::atomic::AtomicU64::new(0),
            buffer_changes_seq: std::sync::atomic::AtomicU64::new(0),
            slot_block_ver: (0..if sampler { 0 } else { (count as usize).div_ceil(64) })
                .map(|_| std::sync::atomic::AtomicU64::new(1))
                .collect(),
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            slot_state: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU8::new(NULL_NONE))
                .collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            away_len: std::sync::atomic::AtomicU32::new(0),
            kept: (0..count + extra).map(|_| Mutex::new(None)).collect(),
            kept_raw: (0..count + extra).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            dyn_kept_any: std::sync::atomic::AtomicBool::new(false),
            kept_sweep_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            kept_dyn_cursor: std::sync::atomic::AtomicU32::new(0),
            kept_title_cursor: std::sync::atomic::AtomicU32::new(0),
            next: Mutex::new((0, DynamicBits::new(extra as usize), DynamicBits::new(extra as usize))),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue { queued: queued.clone(), ..Default::default() }),
            tex_pending: if sampler {
                Box::new([])
            } else {
                (0..TEX_PENDING_SHARDS).map(|_| PaddedTexPending::new()).collect()
            },
            tex_pending_count: std::sync::atomic::AtomicUsize::new(0),
            texture_writes: std::sync::atomic::AtomicU64::new(0),
            queued,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            tabled_fast: (0..if sampler { 0 } else { (count as usize).div_ceil(32) })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        } else if !sampler {
            // `fill_null` 已用 `null_view` 填满全部标题槽（`0..count`），标记初始态为 2D 空纹理 SRV。
            for st in &h.slot_state {
                st.store(NULL_TEX2D_SRV, std::sync::atomic::Ordering::Relaxed);
            }
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        // 小堆（如 2,048 槽采样器堆）按实际总槽数封顶，避免无谓分配 65,536 槽临时 CPU 堆。
        let block_size = fill_null_block_size(total);
        if block_size == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: block_size,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < block_size {
                    let n = filled.min(block_size - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = block_size.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// 动态描述符耗尽日志节流：首次及每满 1024 次拒分配打印一次告警，便于观测池耗尽趋势且不刷屏。
#[inline]
fn dynamic_refusal_due(refusals: u64) -> bool {
    refusals > 0 && (refusals == 1 || refusals.is_multiple_of(1024))
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_prefer(n, None)
    }

    /// 优先尝试复用调用线程上次释放的亲和动态槽区间（提升 `kept_raw` 无锁短路率且不人为切碎全局动态区），
    /// 若该区间仍在飞行中则无缝回退全局环形 `find_run` 分配。
    pub(crate) fn dynamic_prefer(&self, n: u32, preferred: Option<u32>) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken, idle_seen) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n_usize = n as usize;
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let found = if enough {
            let pref_hit = preferred
                .and_then(|p| p.checked_sub(self.count))
                .filter(|&at| (at as usize) + n_usize <= end)
                .and_then(|at| {
                    let lo = at as usize;
                    let hi = lo.saturating_add(n_usize.saturating_mul(4)).min(end);
                    taken.find_in(lo, hi, n_usize)
                });
            pref_hit.or_else(|| taken.find_run(cursor, n_usize))
        } else {
            None
        };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            static REFUSALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let refusals = REFUSALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if dynamic_refusal_due(refusals) {
                let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
                let too_long = self.too_long.load(std::sync::atomic::Ordering::Relaxed);
                tracing::warn!(
                    n,
                    refusals,
                    free,
                    too_long,
                    "no free dynamic descriptor slots: a table is not made"
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken.set_range(first, n_usize);
        idle_seen.clear_range(first, first + n_usize);
        self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n_usize) % end) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// 缓冲槽集合变更单调序列号：每次 `self.changed.put` 递增，供 `heap_buffer_pass` 同帧无变更零开销短路。
    #[inline]
    pub(crate) fn buffer_changes_seq(&self) -> u64 {
        self.buffer_changes_seq.load(std::sync::atomic::Ordering::Acquire)
    }

    /// 递增标题槽 `index` 所属 64 槽块的修改版本号，使覆盖该块的 `FreshTable` 地址级快路径失效。
    #[inline]
    pub(crate) fn bump_slot_block(&self, index: u32) {
        self.bump_slot_block_idx(index >> 6);
    }

    /// 按 64 槽块号递增修改版本号。
    #[inline]
    pub(crate) fn bump_slot_block_idx(&self, block: u32) {
        if let Some(ver) = self.slot_block_ver.get(block as usize) {
            ver.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// 读取 `[first, first + n)` 所覆盖的全部 64 槽块版本号（最多 5 块，即 `n <= 256` 必可完整覆盖）。
    #[inline]
    pub(crate) fn read_slot_block_vers(&self, first: u32, n: u32) -> Option<(u32, u8, [u64; 5])> {
        if n == 0 || self.slot_block_ver.is_empty() {
            return None;
        }
        let last = first.checked_add(n - 1)?;
        let b0 = first >> 6;
        let b1 = last >> 6;
        let count = (b1 - b0 + 1) as usize;
        if count > 5 || (b1 as usize) >= self.slot_block_ver.len() {
            return None;
        }
        let mut vers = [0u64; 5];
        for (i, dst) in vers.iter_mut().take(count).enumerate() {
            *dst = self.slot_block_ver[b0 as usize + i].load(std::sync::atomic::Ordering::Acquire);
        }
        Some((b0, count as u8, vers))
    }

    /// 返回 `tabled_fast[word_idx]` 在 `frame` 下保证处于 `copied_tabled` 宽限期内的 32 槽位图；
    /// 位为 1 必满足 `copied_tabled == true`（零假阳），位为 0 回退单槽精确检查（零假阴）。
    #[inline]
    pub(crate) fn tabled_fast_mask(&self, word_idx: usize, frame: u64) -> u32 {
        if !self.copied_waits() {
            return 0;
        }
        let Some(entry) = self.tabled_fast.get(word_idx) else {
            return 0;
        };
        let val = entry.load(std::sync::atomic::Ordering::Acquire);
        let s_now = (val >> 32) as u32;
        if s_now == 0 {
            return 0;
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        if (now.wrapping_sub(s_now) & !TABLED_READ) <= COPIED_FRAMES {
            val as u32
        } else {
            0
        }
    }

    /// 写端向 16 分片 `tex_pending` 缓冲入队，避免录制/同步线程争抢 `self.textures` 全局锁。
    /// 对 `Written` 在同一分片锁内同步置位 `self.queued` 并递增 `self.texture_writes`，保证零假阴与立即可见。
    fn push_pending_tex(&self, index: u32, op: PendingTexWrite) {
        if self.tex_pending.is_empty() {
            return;
        }
        let is_written = matches!(op, PendingTexWrite::Written { .. });
        let shard = &self.tex_pending[(index as usize) & (TEX_PENDING_SHARDS - 1)];
        let mut q = shard.0.lock().unwrap_or_else(|e| e.into_inner());
        q.push(op);
        if is_written {
            self.queued.set(index, true);
        }
        self.tex_pending_count.fetch_add(1, std::sync::atomic::Ordering::Release);
        drop(q);
        if is_written {
            self.texture_writes.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// 持 `self.textures` 锁期间安全清除已移出队列槽位的 `queued` 标志：
    /// 逐分片核对无并发新入队的 `Written` 后再清位，严格遵循 `textures -> shard` 锁序，零死锁、零假阴。
    fn clear_queued_slots(&self, textures: &TextureQueue, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        if self.tex_pending.is_empty() {
            for &idx in slots {
                if !textures.slots.contains_key(&idx) {
                    self.queued.set(idx, false);
                }
            }
            return;
        }
        let mut by_shard: [Vec<u32>; TEX_PENDING_SHARDS] = std::array::from_fn(|_| Vec::new());
        for &idx in slots {
            if !textures.slots.contains_key(&idx) {
                by_shard[(idx as usize) & (TEX_PENDING_SHARDS - 1)].push(idx);
            }
        }
        for (s, list) in by_shard.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let q = self.tex_pending[s].0.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                for idx in list {
                    self.queued.set(idx, false);
                }
            } else {
                for idx in list {
                    if !q.iter().any(|op| matches!(op, PendingTexWrite::Written { index, .. } if *index == idx)) {
                        self.queued.set(idx, false);
                    }
                }
            }
        }
    }

    /// 持 `self.textures` 锁时批量排空 16 分片 `tex_pending` 至 `TextureQueue`，保持同槽严格 FIFO 语义。
    fn drain_pending_textures(&self, textures: &mut TextureQueue) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        if self.tex_pending.is_empty() || self.tex_pending_count.load(Acquire) == 0 {
            return;
        }
        let mut removed: Vec<u32> = Vec::new();
        for (s, shard) in self.tex_pending.iter().enumerate() {
            if self.tex_pending_count.load(Acquire) == 0 {
                break;
            }
            let taken = {
                let mut q = shard.0.lock().unwrap_or_else(|e| e.into_inner());
                if q.is_empty() {
                    continue;
                }
                let ops = std::mem::take(&mut *q);
                self.tex_pending_count.fetch_sub(ops.len(), Release);
                ops
            };
            removed.clear();
            for op in taken {
                match op {
                    PendingTexWrite::Written { index, frame, due, seen } => {
                        textures.written(index, frame, due, seen);
                    }
                    PendingTexWrite::Remove { index } => {
                        textures.take_out_keep_queued(index);
                        removed.push(index);
                    }
                    PendingTexWrite::TakeOutTabled { index } => {
                        if textures.take_out_keep_queued(index) {
                            TABLED_WRITES[1].fetch_add(1, Relaxed);
                        }
                        removed.push(index);
                    }
                }
            }
            if !removed.is_empty() {
                let q = self.tex_pending[s].0.lock().unwrap_or_else(|e| e.into_inner());
                for &idx in &removed {
                    if !textures.slots.contains_key(&idx)
                        && (q.is_empty()
                            || !q.iter().any(|op| {
                                matches!(op, PendingTexWrite::Written { index, .. } if *index == idx)
                            }))
                    {
                        self.queued.set(idx, false);
                    }
                }
            }
        }
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number and snapshot metadata, plus O(due) queue counts
    /// and the real `partly + fresh` backlog count (`fresh_due`).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<DueSlot>, [u64; 5], usize) {
        let (due, census, fresh_due) = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_pending_textures(&mut textures);
            textures.all_due_and_census(frame, max > 0)
        };
        (TextureQueue::in_order(due, max), census, fresh_due)
    }

    /// 无锁检查纹理队列写序列号及 `REMAPPED`/`PAGE_WRITTEN`/`AHEAD_REQUEUE` 原子非空镜像。
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        use std::sync::atomic::Ordering::Acquire;
        let writes = self.texture_writes.load(Acquire);
        let noted = REMAPPED_NONEMPTY.load(Acquire)
            || PAGE_WRITTEN_NONEMPTY.load(Acquire)
            || AHEAD_REQUEUE_NONEMPTY.load(Acquire);
        (writes, noted)
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        textures
            .by_due
            .range(..=(frame, u32::MAX))
            .filter_map(|&(_, index)| {
                let w = textures.slots.get(&index)?;
                Some((index, w.mapped > 0 || w.checked.fingerprint != 0))
            })
            .collect()
    }

    /// 单锁批量提交一轮 `heap_textures` 收集的队列状态变更（`done`/`later`/`recheck`/`held`）。
    pub(crate) fn commit_texture_queue_ops(&self, ops: &[TextureQueueOp]) {
        if ops.is_empty() {
            return;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        let mut removed = Vec::new();
        textures.apply_batch_collect(ops, &mut removed);
        self.clear_queued_slots(&textures, &removed);
    }

    #[cfg(test)]
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => {
                if textures.slots.get(&index).is_some_and(|w| w.write == write)
                    && textures.take_out_keep_queued(index)
                {
                    self.clear_queued_slots(&textures, &[index]);
                }
            }
        }
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        textures.room(frame)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        self.texture_slots_page_written(frame);
        let mut requeued = 0usize;
        if AHEAD_REQUEUE_NONEMPTY.load(Acquire) {
            let mut pending = AHEAD_REQUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                let own = std::ptr::from_ref(self) as usize;
                let (mine, rest): (Vec<_>, Vec<_>) = pending.drain(..).partition(|&(h, _, _, _)| h == own);
                let rest_nonempty = !rest.is_empty();
                *pending = rest;
                AHEAD_REQUEUE_NONEMPTY.store(rest_nonempty, Release);
                drop(pending);
                if !mine.is_empty() {
                    let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                    self.drain_pending_textures(&mut textures);
                    for (_, index, handle, key) in mine {
                        if key != 0 && record_key(handle) == key && !self.tabled_lately(index, frame) {
                            textures.changed(index, frame, frame);
                            requeued += 1;
                        }
                    }
                    if requeued > 0 {
                        self.texture_writes.fetch_add(requeued as u64, Release);
                    }
                }
            } else {
                AHEAD_REQUEUE_NONEMPTY.store(false, Release);
            }
        }
        if !REMAPPED_NONEMPTY.load(Acquire) {
            return requeued;
        }
        let mut ranges = {
            let mut guard = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            let taken = std::mem::take(&mut *guard);
            REMAPPED_NONEMPTY.store(false, Release);
            taken
        };
        if ranges.is_empty() {
            return requeued;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if !slots.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_pending_textures(&mut textures);
            for &slot in &slots {
                textures.changed(slot, frame, frame + 1);
            }
            self.texture_writes.fetch_add(slots.len() as u64, Release);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len() + requeued
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if !slots.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_pending_textures(&mut textures);
            for &slot in &slots {
                textures.changed(slot, frame, frame + 1);
            }
            self.texture_writes.fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Release);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if !PAGE_WRITTEN_NONEMPTY.load(Acquire) {
            return 0;
        }
        let ranges = {
            let mut guard = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            let taken = std::mem::take(&mut *guard);
            PAGE_WRITTEN_NONEMPTY.store(false, Release);
            taken
        };
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.fingerprint != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        if !slots.is_empty() {
            self.texture_writes.fetch_add(slots.len() as u64, Release);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        // 无锁快路径：`quick` 仅在描述符与 `kept`/`kept_raw` 全部发布后才 Release 写入 `key`，
        // 命中时直接检查 `kept_raw != 0` 即可免去 `self.made.lock(index)` 与 `self.kept` 锁争用。
        if quick_mirror()
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(Acquire) == key)
        {
            return self
                .kept_raw
                .get(index as usize)
                .is_some_and(|r| r.load(Acquire) != 0);
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key)
            && self
                .kept_raw
                .get(index as usize)
                .is_some_and(|r| r.load(Acquire) != 0)
    }

    /// Whether a texture of about `bytes` made for slot `index` would take
    /// the place of the one the slot shows now, no smaller than it, with a
    /// full card ([`HostHeap::texture_slot_made_from`]'s next case): the slot
    /// lets the old one go when the new one shows ([`HostHeap::keep`]), so the
    /// card holds about as much as before. Without it a full card refused the
    /// new texture for good and showed the old one meanwhile (1.12 million
    /// slots "kept showing" in the user's drive of 2026-11-29: roads loading
    /// late or never).
    pub(crate) fn texture_slot_swaps(&self, index: u32, bytes: u64) -> bool {
        bytes > 0 && self.kept_in(index).is_some_and(|old| crate::resource::host_bytes(&old) >= bytes)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if !slots.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_pending_textures(&mut textures);
            for &slot in &slots {
                textures.changed(slot, frame, frame + 1);
            }
            self.texture_writes.fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Release);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                self.bump_slot_block(slot);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        // 绝大多数未映射流式槽从未建成宿主描述符，无锁检查即可立即短路免取槽锁与预算查询。
        if self.made.get(index).unwrap_or(0) == 0 {
            return false;
        }
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        // Under VRAM pressure (`!room_lately`), release already-unmapped textures
        // promptly (500 ms) so dead streamed-out slots do not starve live cutscene textures.
        let wait = if crate::resource::room_lately() { wait } else { wait.min(500) };
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                    self.away_len.store(away.len() as u32, std::sync::atomic::Ordering::Release);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    self.away_len.store(away.len() as u32, std::sync::atomic::Ordering::Release);
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| keeps_with(kin(&old, &view), keep_shown(), crate::resource::room_lately()));
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
                self.bump_slot_block(index);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let wait_flights = show_new_later();
        let min_after = if wait_flights { job.begun_before().unwrap_or(0) } else { 0 };
        let late = Some(crate::frame::current());
        let asked = crate::host::now_ms();
        job.then(move || {
            // PR #636: wait for every submission begun by the time the upload
            // completes so no in-flight list reads a descriptor rewritten under it.
            let after = if wait_flights {
                min_after.max(crate::host::submissions().0)
            } else {
                0
            };
            let flip = Flip { after, heap, index, handle, key, late, asked, require_uploaded: true };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
        job.on_fail(move || requeue_ahead(heap, index, handle, key));
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_copy(resource as crate::object::This)
                .is_some_and(|copy| !copy.is_uploaded_on_gpu())
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    /// 仅用于 `mirror_listed_after` / `mirror_listed_after_batch` 的非跨段真实纹理快速入账：
    /// 调用前已确认该槽为近期表内纹理（`tabled_lately == true`）、不在 `spanned` 集合且开启 `spans_quick`，
    /// 无需二次 `view_at()` 与 `placed` 锁。
    #[inline]
    fn can_fast_note_listed_texture(&self, index: u32, frame: u64, resolved_texture: Option<usize>) -> bool {
        if !resolved_texture.is_some_and(|r| r != 0) || !spans_quick() || !self.tabled_lately(index, frame) {
            return false;
        }
        let bit = 1u64 << (index % 64);
        self.spanned
            .0
            .get(index as usize / 64)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit == 0)
    }

    #[inline]
    fn note_buffer_fast_listed_texture(&self, index: u32, frame: u64) {
        self.queue_texture(index, true, true, frame);
        SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
            && self.is_strides_dirty(index)
        {
            // SAFETY: `index < SLOT_STRIDES_COUNT` 位于 `strides` 映射内；真实纹理视图 stride/kind/view_address 均为 0。
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(0) };
            write_view_address_raw(*data, index, 0);
            self.slot_state_clear_bits(index, SLOT_STRIDES_DIRTY);
        }
        if self.buffers.remove(index) {
            self.slot_state_clear_bits(index, SLOT_IN_BUFFERS);
            if should_mark_buffer_changed(false, false, true, true, false) {
                self.changed.put(index);
                self.buffer_changes_seq.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// `mirror_after` 的 `ListViews` 快速路径：
    /// 1) 标题槽位已通过 `quick` 原子键匹配当前记录时零锁直接返回；
    /// 2) 否则复用 `ListViews` 已构造好的 CPU 描述符句柄直拷标题堆（传入 `slot_idx` 时 O(1) 直索），跳过二次 `view()`、`placed_texture()` 与 `make_twinned()`；
    /// 3) 命中 `show_after` 或 `show_new_later` 时严格沿用原延迟翻页护栏。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mirror_listed_after(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
        words: [u32; 3],
        views: &ListViews,
        slot_idx: Option<u32>,
    ) {
        if index >= self.count || self.sampler {
            return;
        }
        // 热路径：95%+ 标题槽位已镜像同一记录，单次 Acquire 原子读零锁返回。
        if self.is_quick_made(index, words) {
            return;
        }
        let Some(made) = (match slot_idx {
            Some(idx) => views.get_at(idx, words),
            None => views.get(&words),
        }) else {
            self.mirror_after(list, index, handle);
            return;
        };
        let key = record_pack(words);
        let resolved_texture = match made.resolved {
            ResolvedTarget::Texture { resource, .. } => Some(resource),
            _ => None,
        };
        if show_after()
            && self.made.get(index).unwrap_or(0) != key
            && let Some(res) = resolved_texture
            && made.kept.is_some()
            && crate::resource::made_copy(res as crate::object::This)
                .is_some_and(|copy| !copy.is_uploaded_on_gpu())
            && !crate::texture::ahead::there(res as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        if shown == key {
            return;
        }
        if record_key(handle) != key {
            drop(held);
            self.mirror(index, handle, true);
            return;
        }
        // 保留 `show_new_later` 防并发飞行列表脏读护栏。
        if show_new_later() && made.kept.as_ref().is_some_and(|t| crate::pool::begun_before(t).is_some()) {
            drop(held);
            self.mirror(index, handle, true);
            return;
        }
        let frame = views.frame;
        let stale = if made.listed.texture
            && !made.listed.is_buffer
            && self.can_fast_note_listed_texture(index, frame, resolved_texture)
        {
            self.note_buffer_fast_listed_texture(index, frame);
            Vec::new()
        } else {
            let Some(view) = super::view_at(words[1], words[2]) else {
                drop(held);
                self.mirror(index, handle, true);
                return;
            };
            self.note_buffer(index, Some(&view), true)
        };
        #[cfg(feature = "diagnostics")]
        note_before(index, shown, "at once (listed)");
        self.quick_is(index, 0);
        self.made.set(index, key);
        self.clear_null_kind(index);
        let src_handle = if made.main_null_cbv {
            static_null_cbv().unwrap_or_else(|| views.slot_handle(made.at))
        } else {
            views.slot_handle(made.at)
        };
        if let Some(host) = host() {
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
            // SAFETY: `self.cpu(index)` 为标题堆有效槽位，`src_handle` 为当前线程非着色器可见 `ListViews`/`StaticNulls` 槽位。
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(index),
                    src_handle,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.clear_twin(index);
        let old_kept = self.keep_ref_swap(index, made.kept.as_ref());
        self.quick_is(index, key);
        self.bump_slot_block(index);
        drop(held);
        if let Some(old) = old_kept {
            crate::host::retire_resource(old);
        }
        self.unmake_stale(index, stale);
    }

    /// 批量版 [`HostHeap::mirror_listed_after`]：按 `HBP_LOCK_BATCH` 微批升序获取 `Made` 分片锁，
    /// 合并主槽与 `clear_twin` 描述符拷贝为单次 `CopyDescriptors`，释放锁后统一回收旧 COM 资源与过期跨段槽。
    pub(crate) fn mirror_listed_after_batch(
        &self,
        list: &crate::host::HostList,
        views: &ListViews,
        items: &[MirrorListedItem],
    ) {
        if self.sampler || items.is_empty() {
            return;
        }
        let mut pending: Vec<&MirrorListedItem> = Vec::new();
        for item in items {
            if item.index < self.count && !self.is_quick_made(item.index, item.words) {
                pending.push(item);
            }
        }
        if pending.is_empty() {
            return;
        }
        if pending.len() == 1 {
            let it = pending[0];
            self.mirror_listed_after(list, it.index, it.handle, it.words, views, it.slot_idx);
            return;
        }
        let frame = views.frame;
        let show_after_on = show_after();
        let show_new_on = show_new_later();
        let mut batch = CopyBatch::new();
        let mut shards: Vec<usize> = Vec::with_capacity(HBP_LOCK_BATCH);
        let mut flushed_quick: Vec<(u32, u64)> = Vec::with_capacity(HBP_LOCK_BATCH);
        let mut to_retire: Vec<ID3D12Resource> = Vec::with_capacity(HBP_LOCK_BATCH);
        let mut all_stale: Vec<(u32, Vec<(u32, u64)>)> = Vec::new();
        let mut fallbacks: Vec<(u8, u32, u64)> = Vec::new();

        for chunk in pending.chunks(HBP_LOCK_BATCH) {
            let mut ready: Vec<(&MirrorListedItem, u64, &ListView, Option<usize>)> =
                Vec::with_capacity(chunk.len());
            for &it in chunk {
                let Some(made) = (match it.slot_idx {
                    Some(idx) => views.get_at(idx, it.words),
                    None => views.get(&it.words),
                }) else {
                    fallbacks.push((0, it.index, it.handle));
                    continue;
                };
                let key = record_pack(it.words);
                let resolved_texture = match made.resolved {
                    ResolvedTarget::Texture { resource, .. } => Some(resource),
                    _ => None,
                };
                if show_after_on
                    && self.made.get(it.index).unwrap_or(0) != key
                    && let Some(res) = resolved_texture
                    && made.kept.is_some()
                    && crate::resource::made_copy(res as crate::object::This)
                        .is_some_and(|copy| !copy.is_uploaded_on_gpu())
                    && !crate::texture::ahead::there(res as crate::object::This)
                {
                    fallbacks.push((1, it.index, it.handle));
                    continue;
                }
                if show_new_on
                    && made.kept.as_ref().is_some_and(|t| crate::pool::begun_before(t).is_some())
                {
                    fallbacks.push((2, it.index, it.handle));
                    continue;
                }
                ready.push((it, key, made, resolved_texture));
            }
            if ready.is_empty() {
                continue;
            }
            shards.clear();
            shards.extend(ready.iter().map(|(it, ..)| Made::lock_index(it.index)));
            shards.sort_unstable();
            shards.dedup();
            let shard_guards: Vec<_> = shards.iter().map(|&s| self.made.lock_shard(s)).collect();

            flushed_quick.clear();
            for (it, key, made, resolved_texture) in ready {
                let shown = self.made.get(it.index).unwrap_or(0);
                if shown == key {
                    continue;
                }
                if record_key(it.handle) != key {
                    fallbacks.push((2, it.index, it.handle));
                    continue;
                }
                if made.listed.texture
                    && !made.listed.is_buffer
                    && self.can_fast_note_listed_texture(it.index, frame, resolved_texture)
                {
                    self.note_buffer_fast_listed_texture(it.index, frame);
                } else {
                    let Some(view) = super::view_at(it.words[1], it.words[2]) else {
                        fallbacks.push((2, it.index, it.handle));
                        continue;
                    };
                    let stale = self.note_buffer(it.index, Some(&view), true);
                    if !stale.is_empty() {
                        all_stale.push((it.index, stale));
                    }
                }
                #[cfg(feature = "diagnostics")]
                note_before(it.index, shown, "at once (listed batch)");
                self.quick_is(it.index, 0);
                self.made.set(it.index, key);
                self.clear_null_kind(it.index);
                let src_handle = if made.main_null_cbv {
                    static_null_cbv().unwrap_or_else(|| views.slot_handle(made.at))
                } else {
                    views.slot_handle(made.at)
                };
                batch.push_main(self, it.index, src_handle);
                self.clear_twin_batched(it.index, Some(&mut batch));
                if let Some(old) = self.keep_ref_swap(it.index, made.kept.as_ref()) {
                    to_retire.push(old);
                }
                flushed_quick.push((it.index, key));
            }
            batch.flush(self);
            for &(idx, key) in &flushed_quick {
                self.quick_is(idx, key);
                self.bump_slot_block(idx);
            }
            drop(shard_guards);
            for old in to_retire.drain(..) {
                crate::host::retire_resource(old);
            }
            for (idx, stale) in all_stale.drain(..) {
                self.unmake_stale(idx, stale);
            }
        }
        for (kind, idx, handle) in fallbacks {
            match kind {
                0 => self.mirror_after(list, idx, handle),
                1 => self.texture_slot_show_after(list, idx, handle),
                _ => {
                    let _ = self.mirror(idx, handle, true);
                }
            }
        }
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let asked = crate::host::now_ms();
        list.defer_host(move || {
            let after = crate::host::submissions().0;
            // `texture_slot_show_after` 与 `texture_slot_flip`（`shows_other` 换图）统一要求目标纹理已首传落地；
            // RTV/DSV/UAV 等非流式纹理创建即 `UPLOAD_READY`，不会被误拦。
            let flip = Flip { after, heap, index, handle, key, late, asked, require_uploaded: true };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut requeue: Vec<u32> = Vec::new();
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                TEX_HEALTH[6].fetch_add(1, Relaxed);
                continue;
            };
            // Its memory went meanwhile: re-queue so the texture pass picks it up once mapped again.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    TEX_HEALTH[1].fetch_add(1, Relaxed);
                    requeue.push(f.index);
                    continue;
                }
            }
            // 确认延迟翻页的流式纹理已真正完成首传落地；若所属列表因 staging 暂挂、解平铺失败未实际上传，
            // 或宿主副本在翻页前被淘汰（`made_copy == None` 且需 CPU 首传），维持原图/`neutral` 占位并重入队列，
            // 严禁落入 `make()` 现分配未上传池块暴露脏回收显存。
            if f.require_uploaded
                && let Some(View::Shader(res, _)) = placed_texture(&view).or_else(|| Some(view.clone()))
                && crate::resource::buffer_bytes(res as crate::object::This).is_none()
                && !crate::resource::is_texture_uploaded_on_gpu(res as crate::object::This)
            {
                TEX_HEALTH[0].fetch_add(1, Relaxed);
                requeue.push(f.index);
                continue;
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                TEX_HEALTH[5].fetch_add(1, Relaxed);
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                self.quick_is(f.index, f.key);
                self.bump_slot_block(f.index);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                crate::texlate::note(
                    if f.late.is_some() { crate::texlate::Kind::New } else { crate::texlate::Kind::Sharper },
                    f.asked,
                );
                if let Some(since) = f.late {
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            } else {
                // `make()` returned `None` (e.g., host copy evicted before flip ran):
                // re-queue immediately instead of stranding the slot on `neutral` / `NULL`.
                TEX_HEALTH[0].fetch_add(1, Relaxed);
                requeue.push(f.index);
            }
        }
        if !requeue.is_empty() {
            let frame = crate::frame::current();
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_pending_textures(&mut textures);
            let n = requeue.len() as u64;
            for slot in requeue {
                textures.changed(slot, frame, frame + 1);
            }
            self.texture_writes.fetch_add(n, std::sync::atomic::Ordering::Release);
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        if self.away_len.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if away.remove(&index).is_some() {
            self.away_len.store(away.len() as u32, std::sync::atomic::Ordering::Release);
        }
    }

    /// Makes host slot `index` read nothing again, as it is before its view
    /// is made: the neutral texture for a 2D colour texture's view or an
    /// array's (as the waiting paths show), a null view of the kind it held
    /// for the others. Under its lock ([`Made`]).
    ///
    /// A null 2D view reads zeros, and a shader that unpacks normal channels
    /// turns zeros into an invalid normal (neon green flashes while memory is
    /// reclaimed). Grey yields a usable midpoint normal while streaming.
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        let kept = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) if gray_waiting() => neutral_for(&view, self.at(index)),
            Some(view) => {
                null_for(&view, self.at(index));
                None
            }
            None => {
                null_view(self.at(index));
                None
            }
        };
        if kept.is_some() {
            UNMADE_NEUTRAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.put(index);
        self.clear_twin(index);
        self.keep(index, kept);
        self.bump_slot_block(index);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, are unmade ([`HostHeap::unmake`]).
    /// None of their locks is held here; one made from another record
    /// meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] 的已知帧号版本（免重复读全局帧计数）。
    #[inline]
    pub(crate) fn texture_slot_tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in(index, read, frame);
    }

    /// 零锁判断标题槽位 `index` 在帧 `frame` 是否已被登记为 `read == true` 的表内纹理槽。
    #[inline]
    pub(crate) fn is_tabled_read(&self, index: u32, frame: u64) -> bool {
        let Some(stamp) = self.tabled.get(index as usize) else {
            return false;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp.load(std::sync::atomic::Ordering::Relaxed) == (now | TABLED_READ)
    }

    /// 零锁判断标题槽位 `index` 在帧 `frame` 是否已被标记为表内槽位（无论 `read` 标志）。
    #[inline]
    pub(crate) fn is_tabled_marked(&self, index: u32, frame: u64) -> bool {
        let Some(stamp) = self.tabled.get(index as usize) else {
            return false;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        (stamp.load(std::sync::atomic::Ordering::Relaxed) & !TABLED_READ) == now
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() && self.queued.may(index) {
                self.push_pending_tex(index, PendingTexWrite::TakeOutTabled { index });
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        // (A slot is written by one thread at a time.)
        if !(texture && !read_now) && !self.queued.may(index) {
            return;
        }
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            self.push_pending_tex(index, PendingTexWrite::Written { index, frame, due, seen });
        } else {
            self.push_pending_tex(index, PendingTexWrite::Remove { index });
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// Stamps `n` contiguous title slots starting at `first` as belonging to a
    /// draw's table in `frame`, reading the frame counter once.
    /// 当 `n > 1` 时按 64-bit 原子字（32 槽位图 + 32 位帧戳）批量原子跳过与置位，保持单槽精确帧语义。
    pub(crate) fn slots_tabled(&self, first: u32, n: u32, frame: u64) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        if n == 0 || self.tabled.is_empty() {
            return;
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let start = first as usize;
        let end = start.saturating_add(n as usize).min(self.tabled.len());
        if start >= end {
            return;
        }
        if end - start == 1 || now == 0 {
            for stamp in &self.tabled[start..end] {
                if stamp.load(Relaxed) & !TABLED_READ != now {
                    stamp.store(now, Relaxed);
                }
            }
            return;
        }
        let mut i = start;
        while i < end {
            let w = i >> 5;
            let bit = i & 31;
            let take = (32 - bit).min(end - i);
            let want: u32 = if take == 32 { u32::MAX } else { ((1u32 << take) - 1) << bit };
            let cur = self.tabled_fast[w].load(Relaxed);
            let cur_now = (cur >> 32) as u32;
            let cur_mask = cur as u32;
            if cur_now == now && (cur_mask & want) == want {
                i += take;
                continue;
            }
            let base = w << 5;
            let mut missing = if cur_now == now { want & !cur_mask } else { want };
            while missing != 0 {
                let b = missing.trailing_zeros() as usize;
                missing &= missing - 1;
                let stamp = &self.tabled[base + b];
                if stamp.load(Relaxed) & !TABLED_READ != now {
                    stamp.store(now, Relaxed);
                }
            }
            let mut state = cur;
            loop {
                let s_now = (state >> 32) as u32;
                let next = if s_now == now {
                    let merged = (state as u32) | want;
                    if merged == (state as u32) {
                        break;
                    }
                    (u64::from(now) << 32) | u64::from(merged)
                } else if s_now == 0 || (now.wrapping_sub(s_now) & !TABLED_READ) <= 0x3FFF_FFFF {
                    (u64::from(now) << 32) | u64::from(want)
                } else {
                    break;
                };
                match self.tabled_fast[w].compare_exchange_weak(state, next, Release, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => state = actual,
                }
            }
            i += take;
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(u64::MAX)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `PARTS` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        self.buffers.part::<PARTS>(part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_inner(index, view, seen, false)
    }

    fn note_buffer_inner(&self, index: u32, view: Option<&View>, seen: bool, from_hbp: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    self.slot_state_set_bits(index, SLOT_SPANNED);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    self.slot_state_clear_bits(index, SLOT_SPANNED);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            for &(slot, _) in &stale {
                if self.queued.may(slot) {
                    self.push_pending_tex(slot, PendingTexWrite::Remove { index: slot });
                }
            }
        }
        let stride = view.and_then(view_stride);
        let kind = view.map_or(0, view_kind);
        let stride_word = stride.unwrap_or(0) | kind;
        let addr_val = view.and_then(view_address).unwrap_or(0);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            let dirty = stride_word != 0 || addr_val != 0;
            if dirty || self.is_strides_dirty(index) {
                // SAFETY: inside the mapping; shaders read it while we write (a
                // dword, either value is one the slot had).
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_word) };
                write_view_address_raw(*data, index, addr_val);
                if dirty {
                    self.slot_state_set_bits(index, SLOT_STRIDES_DIRTY);
                } else {
                    self.slot_state_clear_bits(index, SLOT_STRIDES_DIRTY);
                }
            }
        }
        let (newly_added, was_removed) = if stride.is_some() {
            let added = self.buffers.put_new(index);
            self.slot_state_set_bits(index, SLOT_IN_BUFFERS);
            (added, false)
        } else {
            let removed = self.buffers.remove(index);
            self.slot_state_clear_bits(index, SLOT_IN_BUFFERS);
            (false, removed)
        };
        if should_mark_buffer_changed(stride.is_some(), newly_added, was_removed, seen, from_hbp) {
            self.changed.put(index);
            self.buffer_changes_seq.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        stale
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    #[allow(dead_code)]
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if (at as usize) < end {
            let given = guard.1.clear_range(at as usize, end);
            guard.2.clear_range(at as usize, end);
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Gives back a batch of `(first, n)` dynamic slot ranges under a single
    /// `self.next` lock acquisition.
    pub(crate) fn release_batch(&self, ranges: &[(u32, u32)]) {
        if ranges.is_empty() {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let mut given_total = 0u32;
        for &(first, n) in ranges {
            let Some(at) = first.checked_sub(self.count) else {
                continue;
            };
            let end = (at + n).min(self.dynamic) as usize;
            if (at as usize) < end {
                given_total = given_total.saturating_add(guard.1.clear_range(at as usize, end));
                guard.2.clear_range(at as usize, end);
            }
        }
        if given_total > 0 {
            self.free.fetch_add(given_total, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// 每帧至多触发一次增量 `kept` 保活资源清扫（分别处理跨周期未复用动态槽与已确证死亡标题槽）。
    pub(crate) fn sweep_kept_once_per_frame(&self, frame: u64, title_start: u64, step: u64) -> (usize, usize) {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed};
        if self.sampler || super::has_pending_sync_round() {
            return (0, 0);
        }
        if self.kept_sweep_frame.load(Relaxed) == frame {
            return (0, 0);
        }
        if self.kept_sweep_frame.swap(frame, AcqRel) == frame {
            return (0, 0);
        }
        self.sweep_kept_incremental(
            frame,
            title_start,
            step,
            DYN_KEPT_SCAN_BUDGET,
            DYN_KEPT_CLEAR_LIMIT,
            TITLE_KEPT_SCAN_BUDGET,
            TITLE_KEPT_RECLAIM_LIMIT,
        )
    }

    /// 增量回收 `HostHeap::kept` 滞留的 COM 引用，同时严守 0 GPU UAF 与 0 误清常驻 bindless 资源：
    /// 1) 动态槽（`index >= self.count`）：经 `kept_raw != 0` 无锁预筛 + `idle_seen` 整轮宽限后独占认领，
    ///    覆写 `StaticNulls` 空描述符、清 `kept`/`kept_raw` 并归还动态位图，旧资源经 `retire_resource` 延后释放；
    /// 2) 标题槽（`index < self.count`）：仅清扫 100% 证实死亡的槽位（`!is_view_live`、标题堆已清零或非近期
    ///    覆写改道、未映射流式 placed 纹理经 `texture_slot_gone` 宽限卸载、或未映射 CBV），绝不触碰仍映射的常驻视图。
    #[allow(clippy::too_many_arguments)]
    fn sweep_kept_incremental(
        &self,
        frame: u64,
        title_start: u64,
        step: u64,
        dyn_scan: u32,
        dyn_clear: usize,
        title_scan: u32,
        title_reclaim: usize,
    ) -> (usize, usize) {
        if super::has_pending_sync_round() {
            return (0, 0);
        }
        let dyn_freed = self.sweep_idle_dynamic_kept(dyn_scan, dyn_clear);
        if super::has_pending_sync_round() {
            return (dyn_freed, 0);
        }
        let title_freed = self.sweep_dead_title_kept(frame, title_start, step, title_scan, title_reclaim);
        (dyn_freed, title_freed)
    }

    /// 增量回收跨整轮扫描仍空闲未复用的动态槽（`self.count .. self.count + self.dynamic`）中的 `kept` 引用：
    /// 首次见空闲仅置 `idle_seen` 位以保全 `dynamic_prefer` 热槽零 `AddRef` 复用；下一轮仍空闲则独占认领后
    /// 覆写静态空描述符、清零 `kept`/`kept_raw`、归还槽位并经 `retire_resource` 延后释放 COM 引用。
    fn sweep_idle_dynamic_kept(&self, scan_budget: u32, clear_limit: usize) -> usize {
        self.sweep_idle_dynamic_kept_inner(scan_budget, clear_limit, super::has_pending_sync_round)
    }

    /// 可抢占让出的动态槽 `kept` 增量清扫内核：扫描步进与认领前均核查 `should_yield`，
    /// 检测到新提交轮时立即写回已推进的 `kept_dyn_cursor` 并退出，绝不持槽泄漏。
    fn sweep_idle_dynamic_kept_inner(
        &self,
        scan_budget: u32,
        clear_limit: usize,
        mut should_yield: impl FnMut() -> bool,
    ) -> usize {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if self.sampler || self.dynamic == 0 || scan_budget == 0 || clear_limit == 0 || should_yield() {
            return 0;
        }
        let total = self.dynamic;
        let min_free = DYN_KEPT_MIN_FREE.min(total / 2);
        if self.free.load(Relaxed) <= min_free {
            return 0;
        }
        let start = self.kept_dyn_cursor.load(Relaxed) % total;
        let scan = scan_budget.min(total);
        let mut candidates: Vec<u32> = Vec::new();
        let mut advanced = 0u32;
        let mut yielded = false;
        for step_i in 0..scan {
            if should_yield() {
                yielded = true;
                break;
            }
            advanced = step_i + 1;
            let rel = (start + step_i) % total;
            let idx = (self.count + rel) as usize;
            if self.kept_raw[idx].load(Acquire) != 0 {
                candidates.push(rel);
                if candidates.len() >= clear_limit {
                    break;
                }
            }
        }
        self.kept_dyn_cursor.store((start + advanced) % total, Relaxed);
        if yielded || candidates.is_empty() || should_yield() {
            return 0;
        }
        let mut claimed: Vec<u32> = Vec::new();
        {
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let avail_free = self.free.load(Relaxed);
            let claim_cap = avail_free.saturating_sub(min_free) as usize;
            if claim_cap > 0 {
                for rel in candidates {
                    let r = rel as usize;
                    if guard.1.is_set(r) {
                        guard.2.clear_bit(r);
                    } else if !guard.2.is_set(r) {
                        guard.2.set_bit(r);
                    } else if claimed.len() < claim_cap {
                        guard.1.set_bit(r);
                        guard.2.clear_bit(r);
                        claimed.push(rel);
                    }
                }
                if !claimed.is_empty() {
                    self.free.fetch_sub(claimed.len() as u32, Relaxed);
                }
            }
        }
        if claimed.is_empty() {
            return 0;
        }
        claimed.sort_unstable();
        let mut batch = CopyBatch::new();
        let mut to_retire: Vec<ID3D12Resource> = Vec::with_capacity(claimed.len());
        let static_null = static_null_tex2d_srv();
        for &rel in &claimed {
            let index = self.count + rel;
            if let Some(src) = static_null {
                batch.push_main(self, index, src);
            } else {
                null_view(self.at(index));
                self.put(index);
            }
            self.clear_twin_batched(index, Some(&mut batch));
            if let Some(old) = self.keep_swap(index, None) {
                to_retire.push(old);
            }
        }
        batch.flush(self);
        let mut release_ranges: Vec<(u32, u32)> = Vec::new();
        let mut i = 0usize;
        while i < claimed.len() {
            let start_rel = claimed[i];
            let mut end_rel = start_rel + 1;
            i += 1;
            while i < claimed.len() && claimed[i] == end_rel {
                end_rel += 1;
                i += 1;
            }
            release_ranges.push((self.count + start_rel, end_rel - start_rel));
        }
        self.release_batch(&release_ranges);
        let reclaimed = to_retire.len();
        for old in to_retire {
            crate::host::retire_resource(old);
        }
        if reclaimed > 0 {
            crate::host::flush_retired_tls();
        }
        reclaimed
    }

    /// 增量回收标题可见堆槽位（`0..self.count`）中 100% 证实已失活的 `kept` 资源：
    /// - 利用 `kept_raw[idx] == 0` 无锁秒跳空槽，单轮严格限制扫描数、活跃探查数、映射探测数与回收数；
    /// - 仅处理：① `!is_view_live`（资源已释放/遗忘）；② 标题堆记录已清零或非近期改写；
    ///   ③ 流式 placed 纹理全 mip 未映射（交由 `texture_slot_gone` 按 `VICTORY_TEXTURE_AWAY_MS` 安全卸载）；
    ///   ④ `View::Constant` 目标内存完全未映射。绝不误清仍有效映射的常驻 bindless 纹理/LUT/缓冲。
    fn sweep_dead_title_kept(
        &self,
        frame: u64,
        title_start: u64,
        step: u64,
        scan_budget: u32,
        reclaim_limit: usize,
    ) -> usize {
        self.sweep_dead_title_kept_inner(
            frame,
            title_start,
            step,
            scan_budget,
            reclaim_limit,
            super::has_pending_sync_round,
        )
    }

    /// 可抢占让出的标题槽死 `kept` 增量回收内核：
    /// 在每步扫描及每次 `live_probes`、`reclaim_dead_title_slot`、`mirror`、`mapped_bytes` 与 `texture_slot_gone` 前
    /// 均检查 `should_yield`，新提交轮到达时微秒级中断并写回已推进的 `kept_title_cursor`。
    fn sweep_dead_title_kept_inner(
        &self,
        frame: u64,
        title_start: u64,
        step: u64,
        scan_budget: u32,
        reclaim_limit: usize,
        mut should_yield: impl FnMut() -> bool,
    ) -> usize {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if self.sampler || self.count == 0 || scan_budget == 0 || reclaim_limit == 0 || should_yield() {
            return 0;
        }
        let total = self.count;
        let start = self.kept_title_cursor.load(Relaxed) % total;
        let scan = scan_budget.min(total);
        let mut advanced = 0u32;
        let mut reclaimed = 0usize;
        let mut live_probes = 0usize;
        let mut mapped_probes = 0usize;

        for step_i in 0..scan {
            if reclaimed >= reclaim_limit || live_probes >= TITLE_KEPT_LIVE_PROBES || should_yield() {
                break;
            }
            let index = (start + step_i) % total;
            if self.kept_raw[index as usize].load(Acquire) == 0 {
                advanced = step_i + 1;
                continue;
            }
            let Some(made_key) = self.made.get(index).filter(|&k| k != 0) else {
                // `made == 0 && kept_raw != 0` 为全局共享 1×1 `neutral()` 灰图替身，非池内纹理/缓冲。
                advanced = step_i + 1;
                continue;
            };
            if should_yield() {
                break;
            }
            live_probes += 1;
            let (i, generation) = (made_key as u32, (made_key >> 32) as u32);
            if !super::is_view_live(i, generation) {
                if should_yield() {
                    break;
                }
                if self.reclaim_dead_title_slot(index, made_key, NULL_TEX2D_SRV, None, true, || {
                    !super::is_view_live(i, generation)
                }) {
                    reclaimed += 1;
                }
                advanced = step_i + 1;
                continue;
            }
            if title_start != 0 && step != 0 {
                let handle = title_start.saturating_add(u64::from(index).saturating_mul(step));
                if let Some(cur_key) = safe_record_key(handle) {
                    if cur_key == 0 {
                        if should_yield() {
                            break;
                        }
                        if self.reclaim_dead_title_slot(index, made_key, NULL_TEX2D_SRV, None, true, || {
                            safe_record_key(handle) == Some(0)
                        }) {
                            reclaimed += 1;
                        }
                        advanced = step_i + 1;
                        continue;
                    }
                    if cur_key != made_key {
                        if !self.tabled_lately(index, frame) {
                            if should_yield() {
                                break;
                            }
                            let before_raw = self.kept_raw[index as usize].load(Acquire);
                            let _ = self.mirror(index, handle, false);
                            if self.kept_raw[index as usize].load(Acquire) != before_raw {
                                reclaimed += 1;
                            }
                        }
                        advanced = step_i + 1;
                        continue;
                    }
                }
            }
            if mapped_probes >= TITLE_KEPT_MAPPED_PROBES {
                advanced = step_i + 1;
                continue;
            }
            let Some(view) = view_at(i, generation) else {
                advanced = step_i + 1;
                continue;
            };
            match view {
                View::Placed(false, resource, desc) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let first = crate::resource::first_mip(&desc);
                    let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                    if address != 0 && len > 0 {
                        if should_yield() {
                            break;
                        }
                        mapped_probes += 1;
                        if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                            if should_yield() {
                                break;
                            }
                            if self.texture_slot_gone(index) {
                                reclaimed += 1;
                            }
                        } else {
                            self.texture_slot_here(index);
                        }
                    }
                }
                View::Constant(address, size) if address != 0 && size > 0 => {
                    if should_yield() {
                        break;
                    }
                    mapped_probes += 1;
                    let check_len = (size as usize).clamp(1, 64 << 10);
                    if crate::texture::mapped_bytes(address as *const u8, check_len) == 0 {
                        if should_yield() {
                            break;
                        }
                        let fallback = View::Constant(0, 0);
                        if self.reclaim_dead_title_slot(index, made_key, NULL_CBV, Some(&fallback), false, || {
                            crate::texture::mapped_bytes(address as *const u8, check_len) == 0
                        }) {
                            reclaimed += 1;
                        }
                    }
                }
                _ => {}
            }
            advanced = step_i + 1;
        }
        self.kept_title_cursor.store((start + advanced) % total, Relaxed);
        if reclaimed > 0 {
            crate::host::flush_retired_tls();
        }
        reclaimed
    }

    /// 持 `Made` 槽锁二次校验并回收单个已证死亡的标题槽位：先清 `quick`/`made`、覆写 `StaticNulls` 空描述符
    /// 并清 raw twin，再摘出 `kept` 旧资源于释放 `Made` 锁后交由 `retire_resource` 延后至 GPU fence 释放。
    fn reclaim_dead_title_slot(
        &self,
        index: u32,
        expected_key: u64,
        null_kind: u8,
        fallback_view: Option<&View>,
        clear_meta: bool,
        still_dead: impl FnOnce() -> bool,
    ) -> bool {
        if index >= self.count || expected_key == 0 || self.sampler {
            return false;
        }
        let old = {
            let _held = self.made.lock(index);
            if self.made.get(index) != Some(expected_key) || !still_dead() {
                return false;
            }
            self.quick_is(index, 0);
            self.made.set(index, 0);
            if !self.null_kind_is(index, null_kind) {
                self.write_static_null(index, null_kind, fallback_view, None);
            }
            self.clear_twin(index);
            let old = self.keep_swap(index, None);
            if clear_meta {
                let _ = self.note_buffer(index, None, false);
            }
            self.bump_slot_block(index);
            old
        };
        if let Some(res) = old {
            self.texture_slot_here(index);
            crate::host::retire_resource(res);
            true
        } else {
            false
        }
    }

    /// [`HostHeap::make_at_dynamic`]：在动态槽 `index` 构造视图，并通过 `keep_dynamic` 交由列表级 `DetachedTables`
    /// 去重保活，避免触碰 2 MiB `kept_raw` 与逐槽 `Mutex`。
    pub(crate) fn make_at_dynamic(
        &self,
        index: u32,
        view: &View,
        mut keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        let kept = make_twinned(view, self.at(index), self.twin(index));
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        let res = kept.flatten();
        if index >= self.count {
            self.keep_none_fast(index);
            if let Some(r) = res.as_ref() {
                keep_dynamic(r);
            }
        } else {
            self.keep(index, res);
        }
    }

    /// 当动态描述符槽对应的流式纹理尚未完成首传且本列表未能排入有效上传（如 `staging()` 暂挂或 `detile_checked` 失败）时，
    /// 用安全 `neutral_for`（或对应空视图）覆写动态槽 `index`，严禁将未初始化回收显存直接暴露给着色器。
    pub(crate) fn make_neutral_dynamic(
        &self,
        index: u32,
        view: &View,
        mut keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        let kept = neutral_for(view, self.at(index));
        self.put(index);
        self.clear_twin(index);
        if index >= self.count {
            self.keep_none_fast(index);
            if let Some(r) = kept.as_ref() {
                keep_dynamic(r);
            }
        } else {
            self.keep(index, kept);
        }
    }

    /// 供 `ListViews` 动态表快速路径按槽记录词覆写安全 `neutral` 占位视图；
    /// 若并发下视图已失效（`view_at` 返回 `None`），立即回退 `make_null` 清空动态槽防脏 SRV 残留。
    pub(crate) fn make_neutral_dynamic_words(
        &self,
        index: u32,
        words: [u32; 3],
        keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        if let Some(view) = super::view_at(words[1], words[2]) {
            self.make_neutral_dynamic(index, &view, keep_dynamic);
        } else {
            self.make_null(index);
        }
    }

    /// 在已借用的跨帧 [`ListViews`] 会话中构造或复用单个动态描述符槽，
    /// 主槽、raw twin 与 `clear_twin` 空描述符统一入批（整表一次多段 `CopyDescriptors` 刷出）；
    /// 内联瞬态 `View::Constant` 走独立 2,048 槽 `cbv_ring` 防污染稳态 `store`，
    /// 命中按 `(buf_epoch, tex_epoch)` 精确跳过冗余 `Weak::upgrade()` 与 `Arc` 引用计数弹跳。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make_listed_slot(
        &self,
        views: &mut ListViews,
        words: [u32; 3],
        index: u32,
        recording_id: u64,
        buf_epoch: u64,
        tex_epoch: u64,
        tested_depth: usize,
        wgen: usize,
        kind_override: Option<victory_shader::native::ResourceType>,
        is_selected: bool,
        batch: &mut CopyBatch,
        mut keep_dynamic: impl FnMut(&ID3D12Resource),
    ) -> ListedOutcome {
        if self.sampler {
            return ListedOutcome::Fallback;
        }
        let twins = self.twins.get(index as usize).is_some();
        let (heap_start, heap_step, cur_frame) = (views.start, views.step, views.frame);
        let slot_h = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: heap_start + i as usize * heap_step,
        };
        let mut emit_batch_and_keep =
            |at: u32, main_null_cbv: bool, twin_ok: bool, kept_ref: Option<&ID3D12Resource>, batch: &mut CopyBatch| {
                self.clear_null_kind(index);
                let main_src = if main_null_cbv {
                    static_null_cbv().unwrap_or_else(|| slot_h(at))
                } else {
                    slot_h(at)
                };
                batch.push_main(self, index, main_src);
                if twin_ok && twins {
                    batch.push_twin(self, self.raw + index, slot_h(at + 1));
                    let flag = &self.twins[index as usize];
                    if !flag.load(std::sync::atomic::Ordering::Relaxed) {
                        flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.slot_state_set_bits(index, SLOT_HAS_TWIN);
                } else if let Some(flag) = self.twins.get(index as usize)
                    && flag.load(std::sync::atomic::Ordering::Relaxed)
                {
                    let cleared = if index >= self.count {
                        flag.store(false, std::sync::atomic::Ordering::Relaxed);
                        true
                    } else {
                        flag.swap(false, std::sync::atomic::Ordering::Relaxed)
                    };
                    if cleared {
                        self.slot_state_clear_bits(index, SLOT_HAS_TWIN);
                        if let Some(null_buf) = static_null_buffer_srv() {
                            batch.push_twin(self, self.raw + index, null_buf);
                        } else {
                            null_buffer_view(self.at(self.raw + index));
                            self.put(self.raw + index);
                        }
                    }
                }
                if index >= self.count {
                    // 动态槽由列表级 `State` -> `DetachedTables` 去重保活并走完 `bury_lag`，免逐槽互斥锁与 COM 引用弹跳。
                    if self.dyn_kept_any.load(std::sync::atomic::Ordering::Acquire)
                        && self
                            .kept_raw
                            .get(index as usize)
                            .is_some_and(|r| r.load(std::sync::atomic::Ordering::Relaxed) != 0)
                    {
                        self.keep_none_fast(index);
                    }
                    if let Some(res) = kept_ref {
                        keep_dynamic(res);
                    }
                } else {
                    self.keep_ref(index, kept_ref);
                }
            };
        let calc_need_resolved = |listed: &Listed| -> bool {
            if listed.cbv_direct == 2 {
                listed.ready.0 != recording_id || listed.ready.1 != buf_epoch || listed.ready.2 != wgen
            } else if listed.cbv_direct == 0 {
                let effective_kind =
                    kind_override.or_else(|| is_selected.then_some(()).and(listed.kind));
                effective_kind.is_some_and(|k| {
                    if k != victory_shader::native::ResourceType::Srv {
                        return true;
                    }
                    if listed.is_buffer {
                        !(buf_epoch != 0
                            && listed.ready.0 == recording_id
                            && listed.ready.1 == buf_epoch)
                    } else {
                        let want_depth = if listed.is_depth { tested_depth } else { 0 };
                        !(tex_epoch != 0
                            && listed.ready.0 == recording_id
                            && listed.ready.1 == tex_epoch
                            && listed.ready.2 == want_depth)
                    }
                })
            } else {
                false
            }
        };

        let key = record_pack(words);
        let is_inline_cbv = (words[2] >> super::KIND_SHIFT) == super::CONSTANT;

        // 内联瞬态 `View::Constant` 走独立 2,048 槽 2-way `cbv_ring`，避免冲刷稳态 `store` 触发 2 帧剪枝风暴。
        if is_inline_cbv {
            let cur_batch = views.batch_seq;
            let mut ring_invalidated_flush = false;
            if let Some((ring_idx, existing)) = views.cbv_ring.find_mut(key) {
                let mut live = match existing.epoch {
                    ListViewEpoch::Buffer { address, epochs } => {
                        crate::shadow::buffer_epochs(address) == epochs
                    }
                    _ => false,
                };
                let need_resolved = live && calc_need_resolved(&existing.listed);
                let need_gpu_check =
                    live && existing.listed.cbv_direct == 2 && crate::port_cbv::shadow_mode() == 2;
                let mut upgraded_shadow = None;
                if (need_resolved || need_gpu_check)
                    && let ResolvedTarget::Buffer { shadow, .. } = &existing.resolved
                {
                    let up = shadow.upgrade();
                    if up.as_ref().is_none_or(|sh| sh.is_invalidated()) {
                        live = false;
                    } else {
                        upgraded_shadow = up;
                    }
                }
                if live {
                    if need_gpu_check
                        && let ResolvedTarget::Buffer { address, len, .. } = &existing.resolved
                    {
                        let Some(sh) = upgraded_shadow.as_ref() else {
                            return ListedOutcome::ConstantCopy {
                                address: *address,
                                size: *len as u32,
                                shadow_absent: true,
                            };
                        };
                        if sh.is_gpu_written_in(*address, *len) {
                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTED_RECHECK);
                            return ListedOutcome::ConstantCopy {
                                address: *address,
                                size: *len as u32,
                                shadow_absent: true,
                            };
                        }
                    }
                    existing.last_frame = cur_frame;
                    existing.last_batch = cur_batch;
                    emit_batch_and_keep(
                        existing.at,
                        existing.main_null_cbv,
                        true,
                        existing.kept.as_ref(),
                        batch,
                    );
                    let out_resolved = if need_resolved {
                        match (&existing.resolved, upgraded_shadow) {
                            (ResolvedTarget::Buffer { address, len, .. }, Some(sh)) => {
                                Some(ResolvedUse::Buffer { shadow: sh, address: *address, len: *len })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    return ListedOutcome::Hit {
                        slot_idx: CBV_RING_TAG | (ring_idx as u32),
                        listed: existing.listed,
                        resolved: out_resolved,
                    };
                }
                drop(upgraded_shadow);
                ring_invalidated_flush = existing.last_batch == cur_batch;
                existing.occupied = false;
                existing.kept = None;
                existing.resolved = ResolvedTarget::None;
            }
            if ring_invalidated_flush {
                batch.flush_with_views(self, views);
            }
            let Some(View::Constant(address, size)) = super::view_at(words[1], words[2]) else {
                return ListedOutcome::Fallback;
            };
            let built = match prepare_listed_constant(views, twins, address, size) {
                Ok(b) => b,
                Err(outcome) => return outcome,
            };
            let (ring_idx, needs_flush) = views.cbv_ring.pick_victim(key, views.batch_seq);
            if needs_flush {
                batch.flush_with_views(self, views);
            }
            let at = views.cbv_ring.slot_at(ring_idx);
            let Some(main_null_cbv) = write_listed_constant_descs(views, at, &built) else {
                return ListedOutcome::Fallback;
            };
            let kept = Some(built.shadow.buffer.clone());
            let resolved = ResolvedTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&built.shadow),
                address,
                len: u64::from(size),
            };
            let listed = Listed {
                kind: Some(victory_shader::native::ResourceType::Cbv),
                texture: false,
                is_buffer: true,
                is_depth: false,
                cbv_direct: built.direct_kind,
                cbv_size: size,
                ready: (0, 0, 0, false),
                tabled: None,
            };
            let view_epoch = ListViewEpoch::Buffer { address, epochs: built.buf_epochs };
            emit_batch_and_keep(at, main_null_cbv, true, kept.as_ref(), batch);
            let out_resolved = calc_need_resolved(&listed).then(|| ResolvedUse::Buffer {
                shadow: built.shadow,
                address,
                len: u64::from(size),
            });
            let batch_now = views.batch_seq;
            views.cbv_ring.write(
                ring_idx,
                CbvRingEntry {
                    key,
                    at,
                    occupied: true,
                    main_null_cbv,
                    kept,
                    epoch: view_epoch,
                    resolved,
                    listed,
                    last_batch: batch_now,
                    last_frame: cur_frame,
                },
            );
            return ListedOutcome::Hit {
                slot_idx: CBV_RING_TAG | (ring_idx as u32),
                listed,
                resolved: out_resolved,
            };
        }

        // 单次紧凑 `u64` 索引查找：命中按需校验、刷新 `last_frame`、入批并返回，携带 `slot_idx` 供 Pass 2 O(1) 回写。
        if let Some((slot_idx, existing)) = views.store.get_mut(key) {
            let mut live = super::is_view_live(words[1], words[2])
                && match existing.epoch {
                    ListViewEpoch::None => true,
                    ListViewEpoch::Buffer { address, epochs } => {
                        crate::shadow::buffer_epochs(address) == epochs
                    }
                    ListViewEpoch::Texture { resource, epoch } => {
                        crate::resource::tex_desc_epoch(resource) == epoch
                    }
                };
            let need_resolved = live && calc_need_resolved(&existing.listed);
            let need_gpu_check =
                live && existing.listed.cbv_direct == 2 && crate::port_cbv::shadow_mode() == 2;
            // 有分片 `buffer_epochs` 兜底且不需要 `Arc<Shadow>` 时跳过 `Weak::upgrade()`（免跨核原子计数弹跳）；
            // 需要 Pass 2 或 `shadow_mode == 2` 时仅升级一次并直接转交 `ResolvedUse::Buffer`。
            let need_shadow_upgrade = live
                && matches!(&existing.resolved, ResolvedTarget::Buffer { .. })
                && (need_resolved
                    || need_gpu_check
                    || !matches!(existing.epoch, ListViewEpoch::Buffer { .. }));
            let mut upgraded_shadow = None;
            if need_shadow_upgrade
                && let ResolvedTarget::Buffer { shadow, .. } = &existing.resolved
            {
                let up = shadow.upgrade();
                if up.as_ref().is_none_or(|sh| sh.is_invalidated()) {
                    live = false;
                } else {
                    upgraded_shadow = up;
                }
            }
            if live && existing.mip_deferred {
                if let (
                    ListViewEpoch::Texture { resource, epoch: prev_epoch },
                    ResolvedTarget::Texture { first_mip, unordered: false, .. },
                ) = (existing.epoch, &existing.resolved)
                {
                    let (still_valid, new_deferred) = eval_list_view_mip_retry(
                        existing.mip_deferred,
                        crate::resource::room_lately(),
                        prev_epoch,
                        || {
                            crate::resource::want_level(resource as crate::object::This, *first_mip);
                            (
                                crate::resource::tex_desc_epoch(resource),
                                crate::resource::room_lately(),
                            )
                        },
                    );
                    existing.mip_deferred = new_deferred;
                    live = still_valid;
                } else {
                    existing.mip_deferred = false;
                }
            }
            if live {
                existing.last_frame = cur_frame;
                // `shadow_mode == 2` 下若缓存的 direct CBV 区间后续收到 GPU 写入，回退 scratch 拷贝路径。
                if need_gpu_check
                    && let ResolvedTarget::Buffer { address, len, .. } = &existing.resolved
                {
                    let Some(sh) = upgraded_shadow.as_ref() else {
                        return ListedOutcome::ConstantCopy {
                            address: *address,
                            size: *len as u32,
                            shadow_absent: true,
                        };
                    };
                    if sh.is_gpu_written_in(*address, *len) {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_LISTED_RECHECK);
                        return ListedOutcome::ConstantCopy {
                            address: *address,
                            size: *len as u32,
                            shadow_absent: true,
                        };
                    }
                }
                emit_batch_and_keep(existing.at, existing.main_null_cbv, existing.twin, existing.kept.as_ref(), batch);
                let resolved = if need_resolved {
                    Some(match &existing.resolved {
                        ResolvedTarget::None => ResolvedUse::None,
                        ResolvedTarget::Buffer { address, len, .. } => match upgraded_shadow {
                            Some(sh) => ResolvedUse::Buffer { shadow: sh, address: *address, len: *len },
                            None => ResolvedUse::None,
                        },
                        ResolvedTarget::Texture { resource, first_mip, unordered, .. } => {
                            ResolvedUse::Texture {
                                resource: *resource,
                                first_mip: *first_mip,
                                unordered: *unordered,
                            }
                        }
                    })
                } else {
                    None
                };
                return ListedOutcome::Hit { slot_idx, listed: existing.listed, resolved };
            }
            drop(upgraded_shadow);
            // 失效条目不原位覆写、不表内强刷 `batch.flush(self)`：
            // 将旧槽号暂存至 `batch.deferred_free`，待表末 `flush_copy_batch`（或满槽刷新）后再统一归还 `free_slots`。
            if let Some(old) = views.store.remove(key) {
                batch.defer_free(old.at);
            }
        }

        let Some(view) = super::view_at(words[1], words[2]) else {
            return ListedOutcome::Fallback;
        };
        let mut from_free = !views.free_slots.is_empty();
        // 若 CPU 堆无剩余槽位且无空闲回收槽，先安全刷空当前批次并将本表暂存的 `deferred_free` 归还 `free_slots`；
        // 仅当仍无可用槽位时再剪枝或兜底整表清零，避免重场景误清长期稳定缓存。
        if !from_free && views.next_slot + 2 > ListViews::SLOTS {
            batch.flush_with_views(self, views);
            from_free = !views.free_slots.is_empty() || views.recover_when_full();
        }
        let at = if from_free {
            views.free_slots.last().copied().unwrap_or(views.next_slot)
        } else {
            views.next_slot
        };
        let h_main = views.slot_handle(at);
        let h_twin = views.slot_handle(at + 1);
        let commit_slot = |views: &mut ListViews| {
            if from_free {
                let _ = views.free_slots.pop();
            } else {
                views.next_slot = at + 2;
            }
        };

        if let View::Constant(address, size) = view {
            let built = match prepare_listed_constant(views, twins, address, size) {
                Ok(b) => b,
                Err(outcome) => return outcome,
            };
            let Some(main_null_cbv) = write_listed_constant_descs(views, at, &built) else {
                return ListedOutcome::Fallback;
            };
            let kept = Some(built.shadow.buffer.clone());
            let resolved = ResolvedTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&built.shadow),
                address,
                len: u64::from(size),
            };
            let listed = Listed {
                kind: Some(victory_shader::native::ResourceType::Cbv),
                texture: false,
                is_buffer: true,
                is_depth: false,
                cbv_direct: built.direct_kind,
                cbv_size: size,
                ready: (0, 0, 0, false),
                tabled: None,
            };
            let view_epoch = ListViewEpoch::Buffer { address, epochs: built.buf_epochs };
            emit_batch_and_keep(at, main_null_cbv, true, kept.as_ref(), batch);
            let out_resolved = calc_need_resolved(&listed).then(|| ResolvedUse::Buffer {
                shadow: built.shadow,
                address,
                len: u64::from(size),
            });
            commit_slot(views);
            let slot_idx = views.store.insert(
                key,
                ListView {
                    key,
                    at,
                    twin: true,
                    main_null_cbv,
                    kept,
                    epoch: view_epoch,
                    resolved,
                    listed,
                    mip_deferred: false,
                    last_frame: cur_frame,
                },
            );
            return ListedOutcome::Hit { slot_idx, listed, resolved: out_resolved };
        }

        // 预解析一次 `placed_texture`，既供 `make_twinned_resolved` 直接使用（免二次解析），又捕获精确失效代数。
        let placed = placed_texture(&view);
        let resolved_view = placed.as_ref().unwrap_or(&view);
        let (buf_ep, tex_target) = match resolved_view {
            View::Shader(res, desc)
                if crate::resource::buffer_bytes(*res as crate::object::This).is_none() =>
            {
                let first_mip = match (&placed, desc) {
                    (Some(_), Some(d)) => crate::resource::first_mip(d),
                    _ => 0,
                };
                let is_depth = crate::resource::is_depth(*res as crate::object::This);
                (ListViewEpoch::None, Some((*res, first_mip, false, is_depth)))
            }
            View::Unordered(res, _, _)
                if crate::resource::buffer_bytes(*res as crate::object::This).is_none() =>
            {
                let is_depth = crate::resource::is_depth(*res as crate::object::This);
                (ListViewEpoch::None, Some((*res, 0, true, is_depth)))
            }
            _ => {
                let ep = if let Some(lookup_addr) = buffer_lookup_addr(resolved_view) {
                    ListViewEpoch::Buffer {
                        address: lookup_addr,
                        epochs: crate::shadow::buffer_epochs(lookup_addr),
                    }
                } else {
                    ListViewEpoch::None
                };
                (ep, None)
            }
        };
        let twin = twinned(resolved_view);
        let Some((kept, buf_resolved)) = make_twinned_resolved(resolved_view, h_main, Some(h_twin)) else {
            return ListedOutcome::Fallback;
        };
        // 纹理分片代数在 `make_twinned_resolved` 之后采样，避免首次触发 `hosted()` 推进代数导致下一张表多重建一次。
        let view_epoch = if let Some((resource, ..)) = tex_target {
            ListViewEpoch::Texture {
                resource,
                epoch: crate::resource::tex_desc_epoch(resource),
            }
        } else {
            buf_ep
        };
        let mut owned_buf = None;
        let (resolved, is_buffer, is_depth) = if let Some((resource, first_mip, unordered, depth)) = tex_target {
            (
                ResolvedTarget::Texture { resource, first_mip, unordered, is_depth: depth },
                false,
                depth,
            )
        } else if let Some((shadow, address, len)) = buf_resolved.or_else(|| buffer_copy(resolved_view)) {
            let weak = std::sync::Arc::downgrade(&shadow);
            owned_buf = Some((shadow, address, len));
            (ResolvedTarget::Buffer { shadow: weak, address, len }, true, false)
        } else {
            (ResolvedTarget::None, false, false)
        };
        let listed = Listed {
            kind: crate::draw::view_kind(&view),
            texture: is_texture_view(&view),
            is_buffer,
            is_depth,
            cbv_direct: 0,
            cbv_size: 0,
            ready: (0, 0, 0, false),
            tabled: None,
        };
        // 若 `View::Placed` SRV 构造后的宿主副本首层仍低于视图期望首层（如受降级/上限约束），
        // 标记 `mip_deferred` 以便后续 `room_lately()` 恢复时补触发 `want_level`。
        let mip_deferred = if placed.is_some()
            && let Some((resource, first_mip, false, _)) = tex_target
        {
            crate::resource::made_copy(resource as crate::object::This)
                .is_some_and(|copy| copy.base > first_mip)
        } else {
            false
        };
        emit_batch_and_keep(at, false, twin, kept.as_ref(), batch);
        let out_resolved = if calc_need_resolved(&listed) {
            Some(if let Some((resource, first_mip, unordered, _)) = tex_target {
                ResolvedUse::Texture { resource, first_mip, unordered }
            } else if let Some((shadow, address, len)) = owned_buf {
                ResolvedUse::Buffer { shadow, address, len }
            } else {
                ResolvedUse::None
            })
        } else {
            None
        };
        commit_slot(views);
        let slot_idx = views.store.insert(
            key,
            ListView {
                key,
                at,
                twin,
                main_null_cbv: false,
                kept,
                epoch: view_epoch,
                resolved,
                listed,
                mip_deferred,
                last_frame: cur_frame,
            },
        );
        ListedOutcome::Hit { slot_idx, listed, resolved: out_resolved }
    }

    /// Flushes any pending batched descriptor copies for a dynamic table,
    /// then safely returns any deferred invalidated `ListViews` slots to `free_slots`.
    pub(crate) fn flush_copy_batch(&self, batch: &mut CopyBatch) {
        batch.flush(self);
        batch.reclaim_deferred();
    }

    /// 将主槽与 raw twin 槽的所有有序段合并为单次多段 `CopyDescriptors` COM 调用
    ///（同步合并连续目标与连续源区间；仅单段连续时升格为 `CopyDescriptorsSimple`），大幅削减零散 COM 拷贝调用数。
    fn copy_combined(
        &self,
        a: &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)],
        b: &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)],
    ) {
        let total = a.len() + b.len();
        if total == 0 {
            return;
        }
        let Some(host) = host() else { return };
        #[cfg(feature = "diagnostics")]
        if !self.written.is_empty() {
            let now = crate::host::coarse_ms() as u32;
            for slice in [a, b] {
                for &(to, _) in slice {
                    if let Some(written) = self.written.get(to as usize) {
                        written.store(now, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        if total == 1 {
            let (dst0, src0) = if !a.is_empty() { a[0] } else { b[0] };
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
            // SAFETY: 目标为本堆有效槽位，源为非着色器可见 `ListViews`/`StaticNulls` 堆槽位。
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(dst0),
                    src0,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            return;
        }
        const MAX_BATCH: usize = CopyBatch::CAP * 2;
        debug_assert!(total <= MAX_BATCH);
        let mut dst_starts = [const { std::mem::MaybeUninit::<D3D12_CPU_DESCRIPTOR_HANDLE>::uninit() }; MAX_BATCH];
        let mut dst_sizes = [const { std::mem::MaybeUninit::<u32>::uninit() }; MAX_BATCH];
        let mut src_starts = [const { std::mem::MaybeUninit::<D3D12_CPU_DESCRIPTOR_HANDLE>::uninit() }; MAX_BATCH];
        let mut src_sizes = [const { std::mem::MaybeUninit::<u32>::uninit() }; MAX_BATCH];
        let static_bases = static_null_run_bases();
        let (num_dst, num_src) = coalesce_copy_ranges(
            self.cpu,
            self.step as usize,
            static_bases,
            a,
            b,
            &mut dst_starts,
            &mut dst_sizes,
            &mut src_starts,
            &mut src_sizes,
        );
        if num_dst == 1 && num_src == 1 {
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
            // SAFETY: `num_dst == 1 && num_src == 1` 已写入索引 0，源/目标均为长度 `total` 的连续有效描述符区间。
            unsafe {
                host.device.CopyDescriptorsSimple(
                    total as u32,
                    dst_starts[0].assume_init(),
                    src_starts[0].assume_init(),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            return;
        }
        crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC);
        // SAFETY: 所有目标范围位于本堆且 `main` 与 `twins` 区域互不重叠，`0..num_dst` 与 `0..num_src` 均已初始化且总槽数相等。
        unsafe {
            host.device.CopyDescriptors(
                num_dst as u32,
                dst_starts.as_ptr().cast::<D3D12_CPU_DESCRIPTOR_HANDLE>(),
                Some(dst_sizes.as_ptr().cast::<u32>()),
                num_src as u32,
                src_starts.as_ptr().cast::<D3D12_CPU_DESCRIPTOR_HANDLE>(),
                Some(src_sizes.as_ptr().cast::<u32>()),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }

    #[inline]
    fn slot_state_load(&self, index: u32) -> u8 {
        self.slot_state
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Acquire))
    }

    #[inline]
    fn slot_state_set_bits(&self, index: u32, bits: u8) {
        if let Some(s) = self.slot_state.get(index as usize)
            && (s.load(std::sync::atomic::Ordering::Relaxed) & bits) != bits
        {
            s.fetch_or(bits, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    fn slot_state_clear_bits(&self, index: u32, bits: u8) {
        if let Some(s) = self.slot_state.get(index as usize)
            && (s.load(std::sync::atomic::Ordering::Relaxed) & bits) != 0
        {
            s.fetch_and(!bits, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    fn set_slot_kept_bit(&self, index: u32, has_kept: bool) {
        if has_kept {
            self.slot_state_set_bits(index, SLOT_HAS_KEPT);
        } else {
            self.slot_state_clear_bits(index, SLOT_HAS_KEPT);
        }
    }

    #[inline]
    fn is_strides_dirty(&self, index: u32) -> bool {
        (self.slot_state_load(index) & SLOT_STRIDES_DIRTY) != 0
    }

    /// 无锁判断标题槽 `index` 是否已彻底干净为空（`made == 0`、无保活资源/缓冲/跨段/twin/stride/纹理队列残留，
    /// 且已装入有效静态空描述符 `null_kind != NULL_NONE`）。
    #[inline]
    pub(crate) fn is_clean_null(&self, index: u32) -> bool {
        if self.sampler {
            return self.shows_none(index);
        }
        if self.made.get(index).unwrap_or(1) != 0 {
            return false;
        }
        let Some(state) = self
            .slot_state
            .get(index as usize)
            .map(|s| s.load(std::sync::atomic::Ordering::Acquire))
        else {
            return false;
        };
        (state & SLOT_DIRTY_MASK) == 0
            && (state & SLOT_NULL_MASK) != NULL_NONE
            && !self.queued.may(index)
            && spans_quick()
    }

    /// 无锁判断 `hbp_work` 死槽是否已彻底干净（`shown == 0` 且无缓冲/跨段/保活/twin/stride/队列残留），
    /// 满足时连 `Made` 分片锁与 `note_buffer_inner` 均可直接跳过。
    #[inline]
    fn is_clean_dead_for_hbp(&self, index: u32) -> bool {
        if self.sampler || !spans_quick() {
            return false;
        }
        if self.made.get(index).unwrap_or(1) != 0 {
            return false;
        }
        let Some(state) = self
            .slot_state
            .get(index as usize)
            .map(|s| s.load(std::sync::atomic::Ordering::Acquire))
        else {
            return false;
        };
        (state & SLOT_DIRTY_MASK) == 0 && !self.queued.may(index)
    }

    #[inline]
    fn clear_null_kind(&self, index: u32) {
        self.slot_state_clear_bits(index, SLOT_NULL_MASK);
    }

    #[inline]
    fn set_null_kind(&self, index: u32, kind: u8) {
        debug_assert!(kind <= SLOT_NULL_MASK);
        if let Some(s) = self.slot_state.get(index as usize) {
            let mut cur = s.load(std::sync::atomic::Ordering::Relaxed);
            loop {
                let next = (cur & !SLOT_NULL_MASK) | (kind & SLOT_NULL_MASK);
                if next == cur {
                    break;
                }
                match s.compare_exchange_weak(
                    cur,
                    next,
                    std::sync::atomic::Ordering::Release,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    #[inline]
    fn null_kind_is(&self, index: u32, want: u8) -> bool {
        want != NULL_NONE
            && self
                .slot_state
                .get(index as usize)
                .is_some_and(|s| (s.load(std::sync::atomic::Ordering::Acquire) & SLOT_NULL_MASK) == want)
    }

    #[cfg(test)]
    fn null_kind_of(&self, index: u32) -> u8 {
        self.slot_state
            .get(index as usize)
            .map_or(NULL_NONE, |s| s.load(std::sync::atomic::Ordering::Acquire) & SLOT_NULL_MASK)
    }

    #[inline]
    fn keep_none_fast(&self, index: u32) {
        if index >= self.count && !self.dyn_kept_any.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        if self
            .kept_raw
            .get(index as usize)
            .is_some_and(|r| r.load(std::sync::atomic::Ordering::Acquire) == 0)
        {
            return;
        }
        self.keep(index, None);
    }

    /// 将指定种类的预烘焙静态空视图写入主槽 `index`（若传入 `batch` 则推入批拷贝队列），
    /// 并在完成后更新 `self.null_kind[index] = kind`（须在 `Made` 锁保护下调用）。
    fn write_static_null(
        &self,
        index: u32,
        kind: u8,
        fallback_view: Option<&View>,
        batch: Option<&mut CopyBatch>,
    ) {
        if let Some(src) = static_null_handle(kind) {
            if let Some(batch) = batch {
                batch.push_main(self, index, src);
                self.set_null_kind(index, kind);
                return;
            }
            if let Some(host) = host() {
                crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
                // SAFETY: 目标为本堆有效槽位，源为预烘焙只读非着色器可见 `StaticNulls` 句柄。
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        self.cpu(index),
                        src,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get(index as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                self.set_null_kind(index, kind);
                return;
            }
        }
        match fallback_view {
            Some(view) => null_for(view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.set_null_kind(index, kind);
    }

    #[inline]
    fn keep_none_or_retire(&self, index: u32, to_retire: Option<&mut Vec<ID3D12Resource>>) {
        if index >= self.count && !self.dyn_kept_any.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        if self
            .kept_raw
            .get(index as usize)
            .is_some_and(|r| r.load(std::sync::atomic::Ordering::Acquire) == 0)
        {
            return;
        }
        if let Some(old) = self.keep_swap(index, None) {
            if let Some(vec) = to_retire {
                vec.push(old);
            } else {
                crate::host::retire_resource(old);
            }
        }
    }

    #[inline]
    fn keep_or_retire(
        &self,
        index: u32,
        resource: Option<ID3D12Resource>,
        to_retire: Option<&mut Vec<ID3D12Resource>>,
    ) {
        if let Some(old) = self.keep_swap(index, resource) {
            if let Some(vec) = to_retire {
                vec.push(old);
            } else {
                crate::host::retire_resource(old);
            }
        }
    }

    fn make_null_batched(
        &self,
        index: u32,
        mut batch: Option<&mut CopyBatch>,
        to_retire: Option<&mut Vec<ID3D12Resource>>,
    ) {
        if self.sampler {
            self.null_sampler(index);
        } else if !self.null_kind_is(index, NULL_TEX2D_SRV) {
            self.write_static_null(index, NULL_TEX2D_SRV, None, batch.as_deref_mut());
        }
        self.clear_twin_batched(index, batch);
        self.keep_none_or_retire(index, to_retire);
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        self.make_null_batched(index, None, None);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            if !shown.load(std::sync::atomic::Ordering::Relaxed) {
                shown.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            self.slot_state_set_bits(index, SLOT_HAS_TWIN);
        }
    }

    /// The raw twin of slot `index` is a null view again (batched when `batch` is provided).
    fn clear_twin_batched(&self, index: u32, batch: Option<&mut CopyBatch>) {
        if let Some(made) = self.twins.get(index as usize)
            && made.load(std::sync::atomic::Ordering::Relaxed)
        {
            let cleared = if index >= self.count {
                made.store(false, std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                made.swap(false, std::sync::atomic::Ordering::Relaxed)
            };
            if !cleared {
                return;
            }
            self.slot_state_clear_bits(index, SLOT_HAS_TWIN);
            if let Some(src) = static_null_buffer_srv() {
                if let Some(batch) = batch {
                    batch.push_twin(self, self.raw + index, src);
                    return;
                }
                if let Some(host) = host() {
                    crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
                    // SAFETY: 本堆有效 raw twin 槽位与预烘焙非着色器可见空缓冲 SRV 句柄。
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(self.raw + index),
                            src,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                    return;
                }
            }
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        self.clear_twin_batched(index, None);
    }

    /// 将槽 `index` 的保活资源切换为 `resource`（指针未变时零 `AddRef`/`Release`），
    /// 并返回需由调用方在释放外层锁后延后调用 `retire_resource` 的旧资源。
    /// 调用方须持有对应 `Made` 分片锁（标题槽）或独占动态槽所有权，确保无并发写同一槽 `kept`。
    fn keep_ref_swap(&self, index: u32, resource: Option<&ID3D12Resource>) -> Option<ID3D12Resource> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        use windows::core::Interface;
        let idx = index as usize;
        let slot = self.kept.get(idx)?;
        let want_raw = resource.map_or(0usize, |r| r.as_raw() as usize);
        if self.kept_raw[idx].load(Acquire) == want_raw {
            return None;
        }
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        if index >= self.count && want_raw != 0 && !self.dyn_kept_any.load(Relaxed) {
            self.dyn_kept_any.store(true, Release);
        }
        if slot.as_ref().map_or(0usize, |r| r.as_raw() as usize) == want_raw {
            self.kept_raw[idx].store(want_raw, Release);
            self.set_slot_kept_bit(index, want_raw != 0);
            return None;
        }
        let old = std::mem::replace(&mut *slot, resource.cloned());
        self.kept_raw[idx].store(want_raw, Release);
        self.set_slot_kept_bit(index, want_raw != 0);
        old
    }

    /// Slot `index` now views `resource` (or nothing of the host's), avoiding
    /// COM `AddRef`/`Release` when the slot already holds the same resource.
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        if let Some(old) = self.keep_ref_swap(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// 将槽 `index` 的保活资源替换为所有权参数 `resource`，返回待锁外回收的旧资源。
    /// 调用方须持有对应 `Made` 分片锁（标题槽）或独占动态槽所有权，确保无并发写同一槽 `kept`。
    fn keep_swap(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        use windows::core::Interface;
        let idx = index as usize;
        let slot = self.kept.get(idx)?;
        let want_raw = resource.as_ref().map_or(0usize, |r| r.as_raw() as usize);
        if self.kept_raw[idx].load(Acquire) == want_raw {
            return None;
        }
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        if index >= self.count && want_raw != 0 && !self.dyn_kept_any.load(Relaxed) {
            self.dyn_kept_any.store(true, Release);
        }
        // The same again: nothing to retire.
        if slot.as_ref().map_or(0usize, |r| r.as_raw() as usize) == want_raw {
            self.kept_raw[idx].store(want_raw, Release);
            self.set_slot_kept_bit(index, want_raw != 0);
            return None;
        }
        let old = std::mem::replace(&mut *slot, resource);
        self.kept_raw[idx].store(want_raw, Release);
        self.set_slot_kept_bit(index, want_raw != 0);
        old
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = self.keep_swap(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    #[cfg(test)]
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_at_inner(index, buffer, offset, len, None::<fn(&ID3D12Resource)>);
    }

    /// [`HostHeap::raw_at`] 的动态槽保活版本：通过 `keep_dynamic` 交由列表级 `DetachedTables` 去重保活。
    pub(crate) fn raw_at_dynamic(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        self.raw_at_inner(index, buffer, offset, len, Some(keep_dynamic));
    }

    fn raw_at_inner(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        mut keep_dynamic: Option<impl FnMut(&ID3D12Resource)>,
    ) {
        if !offset.is_multiple_of(16) || len < 4 {
            self.null_raw_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        if index >= self.count
            && let Some(keep_fn) = keep_dynamic.as_mut()
        {
            self.keep_none_fast(index);
            keep_fn(buffer);
        } else {
            self.keep_ref(index, Some(buffer));
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.keep_none_fast(index);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_uav_at_inner(index, buffer, offset, len, None::<fn(&ID3D12Resource)>);
    }

    /// [`HostHeap::raw_uav_at`] 的动态槽保活版本：通过 `keep_dynamic` 交由列表级 `DetachedTables` 去重保活。
    pub(crate) fn raw_uav_at_dynamic(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        self.raw_uav_at_inner(index, buffer, offset, len, Some(keep_dynamic));
    }

    fn raw_uav_at_inner(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        mut keep_dynamic: Option<impl FnMut(&ID3D12Resource)>,
    ) {
        if !offset.is_multiple_of(16) || len < 4 {
            self.null_raw_uav_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        if index >= self.count
            && let Some(keep_fn) = keep_dynamic.as_mut()
        {
            self.keep_none_fast(index);
            keep_fn(buffer);
        } else {
            self.keep_ref(index, Some(buffer));
        }
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep_none_fast(index);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        // SAFETY: a live buffer that holds the range.
        let offset = gpu.saturating_sub(unsafe { buffer.GetGPUVirtualAddress() });
        self.constant_at_known(index, buffer, gpu, offset, size);
    }

    /// [`HostHeap::constant_at`] when the byte `offset` inside `buffer` is already known,
    /// avoiding a redundant `GetGPUVirtualAddress()` COM call per slot.
    pub(crate) fn constant_at_known(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, offset: u64, size: u32) {
        self.constant_at_known_inner(index, buffer, gpu, offset, size, None::<fn(&ID3D12Resource)>);
    }

    /// [`HostHeap::constant_at_known`] 的动态槽保活版本：将动态槽保活路由至列表级 `DetachedTables`。
    pub(crate) fn constant_at_known_dynamic(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        size: u32,
        keep_dynamic: impl FnMut(&ID3D12Resource),
    ) {
        self.constant_at_known_inner(index, buffer, gpu, offset, size, Some(keep_dynamic));
    }

    fn constant_at_known_inner(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        size: u32,
        mut keep_dynamic: Option<impl FnMut(&ID3D12Resource)>,
    ) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            let first = offset / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        self.twin_made(index, twin.is_some());
        if index >= self.count
            && let Some(keep_fn) = keep_dynamic.as_mut()
        {
            self.keep_none_fast(index);
            if holds {
                keep_fn(buffer);
            }
        } else {
            // After the descriptor: what it showed is let go when nothing shows
            // it any more.
            self.keep_ref(index, holds.then_some(buffer));
        }
    }

    /// Renderer port 5 (`crate::port_cbv`): makes slot `index` (a dynamic
    /// one) show the constant buffer of `size` bytes at `gpu` of `buffer`
    /// with nothing copied: its raw twin a raw view of those bytes, which
    /// translated shaders read; the slot itself a constant buffer view where
    /// 256-byte aligned. Whether the twin was made (`false`: caller copies).
    #[allow(dead_code)]
    pub(crate) fn constant_raw_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        // SAFETY: a live buffer.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        let Some(offset) = gpu.checked_sub(base) else {
            return false;
        };
        self.constant_raw_at_known(index, buffer, gpu, offset, width, size)
    }

    /// [`HostHeap::constant_raw_at`] with pre-cached `offset` and `width` from `Shadow`,
    /// avoiding 2 COM calls per constant buffer (~46,000/frame).
    pub(crate) fn constant_raw_at_known(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        width: u64,
        size: u32,
    ) -> bool {
        self.constant_raw_at_known_inner(index, buffer, gpu, offset, width, size, None::<fn(&ID3D12Resource)>)
    }

    /// [`HostHeap::constant_raw_at_known`] 的动态槽保活版本：将动态槽保活路由至列表级 `DetachedTables`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn constant_raw_at_known_dynamic(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        width: u64,
        size: u32,
        keep_dynamic: impl FnMut(&ID3D12Resource),
    ) -> bool {
        self.constant_raw_at_known_inner(index, buffer, gpu, offset, width, size, Some(keep_dynamic))
    }

    #[allow(clippy::too_many_arguments)]
    fn constant_raw_at_known_inner(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        offset: u64,
        width: u64,
        size: u32,
        mut keep_dynamic: Option<impl FnMut(&ID3D12Resource)>,
    ) -> bool {
        let Some(host) = host() else { return false };
        let Some(twin) = self.twin(index) else { return false };
        if offset >= width || !crate::port_cbv::raw_ok(offset) {
            return false;
        }
        let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
        if bytes == 0 {
            return false;
        }
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: (bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // With `VICTORY_PORT_CBV=1`, translated shaders read table CBVs through
        // the raw twin; only populate the primary CBV slot when 256-byte aligned
        // (unaligned CBVs cannot be bound as a D3D12 CBV anyway).
        let cbv_size = if gpu.is_multiple_of(256) {
            constant_bytes(size).min(((width - offset) & !255) as u32)
        } else {
            0
        };
        // SAFETY: slots of our heaps; the ranges lie in the live buffer.
        unsafe {
            if cbv_size > 0 {
                let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu,
                    SizeInBytes: cbv_size,
                };
                host.device.CreateConstantBufferView(Some(&cbv), self.at(index));
                self.put(index);
            }
            host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
        }
        self.twin_made(index, true);
        if index >= self.count
            && let Some(keep_fn) = keep_dynamic.as_mut()
        {
            self.keep_none_fast(index);
            keep_fn(buffer);
        } else {
            self.keep_ref(index, Some(buffer));
        }
        true
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.clear_null_kind(index);
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        let mut last_blk = u32::MAX;
        for &slot in &slots {
            let blk = slot >> 6;
            if blk != last_blk {
                self.bump_slot_block_idx(blk);
                last_blk = blk;
            }
        }
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), pre-filtered against `copied_tabled` before
    /// `sort_unstable + dedup`, plus the count of skipped table slots.
    pub(crate) fn copied_before(&self, frame: u64) -> (Vec<u32>, u64) {
        let mut popped: Vec<Vec<u32>> = Vec::new();
        {
            let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
            while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
                if let Some((_, slots)) = waiting.pop_front() {
                    popped.push(slots);
                }
            }
        }
        if popped.is_empty() {
            return (Vec::new(), 0);
        }
        let mut out = Vec::new();
        let mut skipped_tabled = 0u64;
        for slots in popped {
            for slot in slots {
                if self.copied_tabled(slot, frame) {
                    skipped_tabled += 1;
                } else {
                    out.push(slot);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        (out, skipped_tabled)
    }

    /// Lock-free check whether title slot `index` still holds `expected_key`,
    /// its host descriptor is already mirrored to `expected_key`, and the
    /// underlying view entry is still live. Allows `heap_buffer_pass` to skip
    /// `mirror()` and `buffer_copy()` on unchanged slots.
    #[inline]
    pub(crate) fn quick_record_matches(&self, index: u32, handle: u64, expected_key: u64) -> bool {
        if expected_key == 0 || !quick_mirror() {
            return false;
        }
        // SAFETY: `handle` is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        key == expected_key
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && super::is_record_live(i, generation)
    }

    /// Lock-free check that host slot `index` already holds the view described
    /// by title record `words` (single atomic load).
    #[inline]
    pub(crate) fn is_quick_made(&self, index: u32, words: [u32; 3]) -> bool {
        if index >= self.count || words[0] != VIEW_TAG || !quick_mirror() {
            return false;
        }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        key != 0
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// 无锁判断标题纹理槽 `index` 是否已按 `words` 完成镜像且持有非空宿主资源：
    /// 满足时等价于 `texture_slot_made_from == true` 且 `mirror()` 命中 `quick` 快径，
    /// 供 `FreshTable` 新表址命中安全跳过 `mirror_after` 与 `list.deferred()` 锁，且绝不漏掉仍需延迟翻页的空/替身槽。
    #[inline]
    pub(crate) fn is_quick_texture_ready(&self, index: u32, words: [u32; 3]) -> bool {
        self.is_quick_made(index, words)
            && self
                .kept_raw
                .get(index as usize)
                .is_some_and(|raw| raw.load(std::sync::atomic::Ordering::Acquire) != 0)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let held = self.made.lock(index);
        let mut flushed_quick = Vec::new();
        let mut to_retire = Vec::new();
        let (view, stale) =
            self.mirror_slot_locked(index, handle, for_draw, None, &mut flushed_quick, Some(&mut to_retire));
        drop(held);
        for old in to_retire {
            crate::host::retire_resource(old);
        }
        if !stale.is_empty() {
            self.unmake_stale(index, stale);
        }
        view
    }

    /// 已持有 `self.made` 槽锁的统一镜像内核（供单槽 `mirror` 与 `for_draw == false` 批镜像 `mirror_chunk` 共用）：
    /// - 对 `later == true` 且归属 3 种静态空视图的槽位：若 `shown == 0 && null_kind == want` 直接零 COM 跳过，
    ///   否则经 `batch`（批模式）或 `CopyDescriptorsSimple`（单槽模式）写入并记录 `null_kind`；
    /// - 写入真实视图、灰图或非静态空视图时均强制清 `null_kind = NULL_NONE`；
    /// - 返回待锁外处理的 `(view, stale)`，旧 `kept` COM 资源统一写入 `to_retire` 延后至释放 `Made` 锁后回收。
    fn mirror_slot_locked(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        mut batch: Option<&mut CopyBatch>,
        flushed_quick: &mut Vec<(u32, u64)>,
        to_retire: Option<&mut Vec<ID3D12Resource>>,
    ) -> (Option<View>, Vec<(u32, u64)>) {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null_batched(index, batch, to_retire);
                let _ = self.note_buffer(index, None, false);
                self.bump_slot_block(index);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return (None, Vec::new());
        };
        if shown == key {
            return (Some(view), Vec::new());
        }
        self.bump_slot_block(index);
        // Views of other textures in the memory this one describes
        // are stale: their host slots read nothing from here on, and
        // let go of the host copies they held.
        // (When this slot's lock is let go: a lock at a time.)
        let stale = self.note_buffer(index, Some(&view), for_draw);
        // A view of a texture object that has no host copy yet waits
        // for it, as buffer views wait for a draw: the slot is made
        // when the texture is first used (`super::make_waiting`), or
        // here when a draw reads the slot through a table.
        let waiting = if for_draw { None } else { view.waiting_texture() };
        if let Some(texture) = waiting {
            super::wait_for(texture, handle);
        }
        let later = !for_draw && (view.defer_until_use() || waiting.is_some());
        // Another view of the placed texture the slot shows already (a
        // title that streams a texture in writes its view again with
        // more mips each time some arrive): the slot goes on showing
        // the old view until a draw or the texture pass makes the new
        // one and uploads what it shows. Made null here, the texture
        // read as nothing for as long as it waited in the queue, every
        // time it got sharper.
        if later
            && keep_views()
            && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
        {
            let kin = kin(&old, &view);
            if kin == Kin::Same {
                KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return (Some(view), stale);
            }
            // And of another texture that can stand for it
            // ([`keep_shown`]): black, then grey for a frame or two is
            // what popped.
            if is_texture_view(&old) {
                let keep = keep_shown();
                let eligible = kin.kept(keep);
                // Never drop an already-resident Same/Moved/Sized texture to NULL
                // on a transient `!room_lately()` dip — keeping the existing GPU
                // texture costs zero extra VRAM. `VICTORY_KEEP_SHOWN=3` also keeps
                // `Other` regardless of room.
                let room_ok =
                    matches!(kin, Kin::Moved | Kin::Sized) || keep >= 3 || crate::resource::room_lately();
                let kept = room_ok && eligible;
                if !room_ok && eligible {
                    TEX_HEALTH[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                rewritten(kin, kept);
                if kept {
                    return (Some(view), stale);
                }
            }
        }
        // A texture made while lists sent before it may still run: those
        // read this slot by index, and must not find it ([`show_new_later`]).
        // The slot shows what it showed (or the neutral texture), and the
        // new view when they have all run.
        if !later
            && !self.sampler
            && show_new_later()
            && is_texture_view(&view)
            && let Some(after) = begun_before(&view)
        {
            // Asked again (each draw that reads the slot, each pass)
            // while it waits: nothing more to do.
            let own = (std::ptr::from_ref(self) as usize, index, key);
            if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                return (Some(view), stale);
            }
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept =
                old.is_some_and(|old| keeps_with(kin(&old, &view), keep_shown(), crate::resource::room_lately()));
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral, new texture");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin_batched(index, batch);
                self.keep_or_retire(index, kept, to_retire);
            }
            let late = Some(crate::frame::current());
            let flip = Flip {
                after,
                heap: std::ptr::from_ref(self) as usize,
                index,
                handle,
                key,
                late,
                asked: crate::host::now_ms(),
                require_uploaded: false,
            };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
            NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return (Some(view), stale);
        }
        #[cfg(feature = "diagnostics")]
        if !self.sampler && is_texture_view(&view) {
            note_before(index, shown, if later { "null, waits" } else { "at once" });
        }
        self.quick_is(index, 0);
        if later {
            self.made.set(index, 0);
            if !self.sampler {
                if let Some(want) = classify_static_null(&view) {
                    if !(shown == 0 && self.null_kind_is(index, want)) {
                        self.write_static_null(index, want, Some(&view), batch.as_deref_mut());
                    }
                    self.clear_twin_batched(index, batch);
                    self.keep_none_or_retire(index, to_retire);
                    return (Some(view), stale);
                }
                let stand_in = if gray_waiting() {
                    neutral_for(&view, self.at(index))
                } else {
                    null_for(&view, self.at(index));
                    None
                };
                self.put(index);
                self.clear_twin_batched(index, batch);
                self.keep_or_retire(index, stand_in, to_retire);
                return (Some(view), stale);
            }
            self.clear_twin_batched(index, batch);
            self.keep_none_or_retire(index, to_retire);
            return (Some(view), stale);
        }
        self.made.set(index, key);
        let kept = make_twinned(&view, self.at(index), self.twin(index));
        let stand_in = if kept.is_none() && !self.sampler {
            if gray_waiting() {
                neutral_for(&view, self.at(index))
            } else {
                null_for(&view, self.at(index));
                None
            }
        } else {
            None
        };
        if kept.is_some() || !self.sampler {
            self.put(index);
        }
        if kept.is_some() && twinned(&view) {
            self.twin_made(index, true);
        } else {
            self.clear_twin_batched(index, batch.as_deref_mut());
        }
        self.keep_or_retire(index, kept.flatten().or(stand_in), to_retire);
        if batch.is_some() {
            flushed_quick.push((index, key));
        } else {
            self.quick_is(index, key);
        }
        (Some(view), stale)
    }

    /// 已持有 `Made` 分片锁时对无效/死槽执行轻量归空（供 `clear_null_chunk` 与 `mirror_buffer_batch` 共用）：
    /// - 仅在对应状态位标脏时清理 `textures`/`placed`/`strides`/`buffers`，避开无关锁与写放大；
    /// - 主槽与 raw twin 归空均入 `CopyBatch`，旧 COM 资源收集至 `to_retire` 待锁外统一释放。
    fn clear_null_slot_locked(
        &self,
        index: u32,
        from_hbp: bool,
        batch: &mut CopyBatch,
        to_retire: &mut Vec<ID3D12Resource>,
    ) {
        let shown = self.made.get(index).unwrap_or(0);
        let state = self.slot_state_load(index);
        if shown != 0 {
            self.quick_is(index, 0);
            self.made.set(index, 0);
        }
        let has_kept = (state & SLOT_HAS_KEPT) != 0
            || self
                .kept_raw
                .get(index as usize)
                .is_some_and(|r| r.load(std::sync::atomic::Ordering::Acquire) != 0);
        if !self.sampler
            && (!from_hbp || shown != 0 || has_kept)
            && !self.null_kind_is(index, NULL_TEX2D_SRV)
        {
            self.write_static_null(index, NULL_TEX2D_SRV, None, Some(batch));
        }
        if (state & SLOT_HAS_TWIN) != 0 {
            self.clear_twin_batched(index, Some(batch));
        }
        if has_kept && let Some(old) = self.keep_swap(index, None) {
            to_retire.push(old);
        }
        if self.queued.may(index) {
            self.push_pending_tex(index, PendingTexWrite::Remove { index });
        }
        if (state & SLOT_SPANNED) != 0 || !spans_quick() {
            SPANS_QUICK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.forget(index);
            self.spanned.remove(index);
            self.slot_state_clear_bits(index, SLOT_SPANNED);
        } else {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
            && (state & SLOT_STRIDES_DIRTY) != 0
        {
            // SAFETY: `index < SLOT_STRIDES_COUNT` 位于 `strides` 映射内。
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(0) };
            write_view_address_raw(*data, index, 0);
            self.slot_state_clear_bits(index, SLOT_STRIDES_DIRTY);
        }
        if (state & SLOT_IN_BUFFERS) != 0 {
            let removed = self.buffers.remove(index);
            self.slot_state_clear_bits(index, SLOT_IN_BUFFERS);
            if removed && !from_hbp {
                self.changed.put(index);
                self.buffer_changes_seq.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        if shown != 0 || has_kept {
            self.bump_slot_block(index);
        }
    }

    /// `sync_heaps` 专用的纯空槽轻量批归空入口：
    /// 无锁跳过已干净空槽，剩余槽按 `(Made::lock_index(idx), idx)` 排序去重并按单个分片分组，
    /// 任意时刻每条线程至多仅持有 1 把 `Made` 分片锁（彻底消除跨分片多锁队头阻塞），
    /// 同分片内复用 `CopyBatch` 刷出 `StaticNulls`，旧 COM 资源与并发改写槽全部移出分片锁后处理。
    pub(crate) fn clear_null_chunk(&self, slots: &[u32], start: u64, step: u64) {
        if slots.is_empty() {
            return;
        }
        if self.sampler || static_nulls().is_none() {
            self.mirror_chunk(slots, start, step);
            return;
        }
        const MAX_CHUNK: usize = 64;
        for chunk in slots.chunks(MAX_CHUNK) {
            let mut pending: Vec<u32> = Vec::with_capacity(chunk.len());
            let mut raced: Vec<u32> = Vec::new();
            for &index in chunk {
                if index >= self.count {
                    self.mirror(index, start + u64::from(index) * step, false);
                    continue;
                }
                let handle = start + u64::from(index) * step;
                // SAFETY: `handle` 是标题描述符堆有效槽位。
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                if tag == VIEW_TAG && super::is_view_live(i, generation) {
                    raced.push(index);
                    continue;
                }
                if self.is_clean_null(index) {
                    continue;
                }
                pending.push(index);
            }
            if !pending.is_empty() {
                Made::sort_and_dedup_by_shard(&mut pending);

                let mut batch = CopyBatch::new();
                let mut to_retire: Vec<ID3D12Resource> = Vec::new();
                for group in pending.chunk_by(|&a, &b| Made::lock_index(a) == Made::lock_index(b)) {
                    let shard = Made::lock_index(group[0]);
                    let _guard = self.made.lock_shard(shard);
                    for &index in group {
                        let handle = start + u64::from(index) * step;
                        // SAFETY: `handle` 是标题描述符堆有效槽位。
                        let [t2, i2, g2] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                        if t2 == VIEW_TAG && view_at(i2, g2).is_some() {
                            raced.push(index);
                            continue;
                        }
                        self.clear_null_slot_locked(index, false, &mut batch, &mut to_retire);
                    }
                    batch.flush(self);
                    drop(_guard);
                }

                for old in to_retire {
                    crate::host::retire_resource(old);
                }
                crate::host::flush_retired_tls();
            }
            for index in raced {
                self.mirror(index, start + u64::from(index) * step, false);
            }
        }
    }

    /// `sync_heaps`（`for_draw == false`）专用批镜像入口：
    /// 1) 无锁过滤 `quick` 已命中槽与已干净空槽，剩余槽按 `(Made::lock_index(idx), idx)` 排序去重并按单个分片分组，
    ///    任意时刻每条线程至多仅持有 1 把 `Made` 分片锁（彻底消除跨分片多锁队头阻塞）；
    /// 2) 同分片内复用 `CopyBatch` 合并静态空视图与 `clear_twin` 为单次 `CopyDescriptors` 刷出；
    /// 3) 对 `shown == 0` 且待写静态空视图种类与 `null_kind` 一致的槽位实现零 COM 零拷贝跳过；
    /// 4) 同分片刷出完成后才 Release 发布 `flushed_quick` 并立刻释放该单把分片锁，
    ///    全部处理完毕后再统一回收旧 COM 资源、`unmake_stale` 与 `flush_retired_tls`。
    pub(crate) fn mirror_chunk(&self, slots: &[u32], start: u64, step: u64) {
        if slots.is_empty() {
            return;
        }
        if self.sampler || slots.len() == 1 || static_nulls().is_none() {
            for &index in slots {
                self.mirror(index, start + u64::from(index) * step, false);
            }
            return;
        }
        const MAX_CHUNK: usize = 64;
        let qm = quick_mirror();
        for chunk in slots.chunks(MAX_CHUNK) {
            let mut pending: Vec<u32> = Vec::with_capacity(chunk.len());
            for &index in chunk {
                if index >= self.count {
                    self.mirror(index, start + u64::from(index) * step, false);
                    continue;
                }
                let handle = start + u64::from(index) * step;
                // SAFETY: `handle` 是标题描述符堆有效槽位。
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                if tag == VIEW_TAG
                    && qm
                    && self
                        .quick
                        .get(index as usize)
                        .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
                    && view_at(i, generation).is_some()
                {
                    continue;
                }
                let dead_entry = tag == VIEW_TAG
                    && generation >> super::KIND_SHIFT == 0
                    && !super::is_view_live(i, generation);
                if (tag != VIEW_TAG || dead_entry) && self.is_clean_null(index) {
                    continue;
                }
                pending.push(index);
            }
            if pending.is_empty() {
                continue;
            }
            Made::sort_and_dedup_by_shard(&mut pending);

            let mut batch = CopyBatch::new();
            let mut flushed_quick: Vec<(u32, u64)> = Vec::new();
            let mut to_retire: Vec<ID3D12Resource> = Vec::new();
            let mut all_stale: Vec<(u32, Vec<(u32, u64)>)> = Vec::new();

            for group in pending.chunk_by(|&a, &b| Made::lock_index(a) == Made::lock_index(b)) {
                let shard = Made::lock_index(group[0]);
                let _guard = self.made.lock_shard(shard);
                flushed_quick.clear();
                for &index in group {
                    let handle = start + u64::from(index) * step;
                    let (_, stale) = self.mirror_slot_locked(
                        index,
                        handle,
                        false,
                        Some(&mut batch),
                        &mut flushed_quick,
                        Some(&mut to_retire),
                    );
                    if !stale.is_empty() {
                        all_stale.push((index, stale));
                    }
                }
                batch.flush(self);
                for &(idx, key) in &flushed_quick {
                    self.quick_is(idx, key);
                }
                drop(_guard);
            }

            for old in to_retire {
                crate::host::retire_resource(old);
            }
            for (idx, stale) in all_stale {
                self.unmake_stale(idx, stale);
            }
            crate::host::flush_retired_tls();
        }
    }

    /// `heap_buffer_pass` 专用 64 槽批镜像入口：
    /// 1) 在线程私有非着色器可见 `HbpStage` 堆与有界 `HbpBufCache`（仅持 `Weak<Shadow>`、零强 COM 引用）
    ///    无锁复用或构造缓冲 SRV/UAV 与 raw twin，同时直接返回解析后的 `(Arc<Shadow>, addr, len)` 免二次 `buffer_copy` / `shadow::find`；
    /// 2) 拆分为 `HBP_LOCK_BATCH`（8 槽）微批按严格升序持有 `Made` 分片锁提交，压低 3 条 `victory-views` 与 `heap-sync` 锁冲突，
    ///    并将旧 `self.keep` 资源与 `unmake_stale` 全部移出分片锁后再统一回收；
    /// 3) 全程对 `note_buffer_inner` 传 `from_hbp = true`，彻底消除缓冲槽与死槽自回灌 `self.changed` 乒乓。
    #[allow(clippy::type_complexity)]
    pub(crate) fn mirror_buffer_batch(
        &self,
        heap: &super::Heap,
        slots: &[u32],
        frame: u64,
        picked_on: bool,
    ) -> Vec<(u32, Option<((std::sync::Arc<crate::shadow::Shadow>, u64, u64), u64, bool)>)> {
        let mut results: Vec<(u32, Option<((std::sync::Arc<crate::shadow::Shadow>, u64, u64), u64, bool)>)> =
            slots.iter().map(|&index| (index, None)).collect();
        if slots.is_empty() {
            return results;
        }
        let fallback_one = |index: u32| -> Option<((std::sync::Arc<crate::shadow::Shadow>, u64, u64), u64, bool)> {
            let handle = heap.handle(index)?;
            let rkey = super::record_key(handle);
            let view = {
                let _p2_m = crate::phase2_prof::span(crate::phase2_prof::t::HBP_MIRROR);
                self.mirror(index, handle, true)?
            };
            crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_MIRRORED);
            let (shadow, address, len) = {
                let _p2_bc = crate::phase2_prof::span(crate::phase2_prof::t::HBP_BUF_COPY);
                buffer_copy(&view)?
            };
            crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_COPIED);
            let written = picked_on && crate::draw::view_kind(&view) == Some(victory_shader::native::ResourceType::Uav);
            Some(((shadow, address, address + len), rkey, written))
        };
        if self.sampler || slots.len() > HbpStage::MAX_SLOTS {
            for (pos, &index) in slots.iter().enumerate() {
                if self.copied_tabled(index, frame) {
                    crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_SKIP_TABLED);
                    continue;
                }
                results[pos].1 = fallback_one(index);
            }
            return results;
        }

        HBP_STAGE.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.is_none() {
                *guard = HbpStage::new();
            }
            let Some(stage) = guard.as_mut() else {
                for (pos, &index) in slots.iter().enumerate() {
                    if self.copied_tabled(index, frame) {
                        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_SKIP_TABLED);
                        continue;
                    }
                    results[pos].1 = fallback_one(index);
                }
                return;
            };
            stage.cache.sync_reclaim();

            struct StagedBuf {
                out_pos: usize,
                index: u32,
                handle: u64,
                key: u64,
                view: View,
                kept: Kept,
                buf_info: Option<BufferResolved>,
                has_twin: bool,
                h_main: D3D12_CPU_DESCRIPTOR_HANDLE,
                h_twin: D3D12_CPU_DESCRIPTOR_HANDLE,
            }

            let twins_on = !self.twins.is_empty();
            let qm = quick_mirror();
            let mut dead_slots: Vec<(usize, u32, u64)> = Vec::new();
            let mut to_stage: Vec<(usize, u32, u64, u64, [u32; 3], View)> = Vec::with_capacity(slots.len());
            let mut raced: Vec<(usize, u32)> = Vec::new();

            // 阶段 A（`HBP_MIRROR` 计时外）：过滤 `copied_tabled` 跳过项、处理 `quick` 命中（优先命中 `HbpBufCache` 免二次 `shadow::find`），
            // 分流真正需要镜像/清理的缓冲与死槽，避免将跳过项和内层 `buffer_copy` 双重计入 `HBP_MIRROR`。
            for (out_pos, &index) in slots.iter().enumerate() {
                if self.copied_tabled(index, frame) {
                    crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_SKIP_TABLED);
                    continue;
                }
                if index >= self.count {
                    continue;
                }
                let Some(handle) = heap.handle(index) else {
                    continue;
                };
                // SAFETY: `handle` 是标题描述符堆有效槽位。
                let words @ [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                if tag == VIEW_TAG
                    && qm
                    && key != 0
                    && self
                        .quick
                        .get(index as usize)
                        .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
                {
                    if let Some((_, _, (shadow, address, len), is_uav)) =
                        stage.cache.lookup(words, false, |w| super::is_view_live(w[1], w[2]))
                    {
                        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_MIRRORED);
                        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_COPIED);
                        results[out_pos].1 = Some(((shadow, address, address + len), key, picked_on && is_uav));
                        continue;
                    }
                    if let Some(view) = view_at(i, generation) {
                        crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_MIRRORED);
                        if let Some((shadow, address, len)) = {
                            let _p2_bc = crate::phase2_prof::span(crate::phase2_prof::t::HBP_BUF_COPY);
                            buffer_copy(&view)
                        } {
                            crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_COPIED);
                            let written = picked_on
                                && crate::draw::view_kind(&view) == Some(victory_shader::native::ResourceType::Uav);
                            results[out_pos].1 = Some(((shadow, address, address + len), key, written));
                        }
                        continue;
                    }
                }
                let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
                let Some(view) = view else {
                    dead_slots.push((out_pos, index, handle));
                    continue;
                };
                if view_stride(&view).is_none() {
                    // 非缓冲视图（含纹理）统一经 `raced` 走持 `Made` 锁的完整 `self.mirror()`，
                    // 保证 `made`/`quick`/`kept`/`placed`/`strides`/描述符原子一致（内部 `queue_texture` 已走 16 分片无锁队列）。
                    raced.push((out_pos, index));
                    continue;
                }
                to_stage.push((out_pos, index, handle, key, words, view));
            }

            let mut resolved_post: Vec<(usize, u64, View, Option<BufferResolved>)> =
                Vec::with_capacity(to_stage.len());

            // 阶段 B（精确 `HBP_MIRROR` 口径）：仅计时死槽清理、缓冲描述符暂存/缓存复用与微批锁提交。
            if !dead_slots.is_empty() || !to_stage.is_empty() {
                let _p2_m = crate::phase2_prof::span(crate::phase2_prof::t::HBP_MIRROR);
                // 1) 无锁预筛已彻底干净的死槽；其余死槽按 `(Made::lock_index(idx), idx)` 分组，
                //    任意时刻至多持有 1 把 `Made` 分片锁，同分片内经 `CopyBatch` 刷出 `StaticNulls` 与 `clear_twin_batched`，
                //    旧 COM 资源移出分片锁回收。
                let mut dirty_dead: Vec<(usize, u32, u64)> = Vec::new();
                for (out_pos, index, handle) in dead_slots {
                    if !self.is_clean_dead_for_hbp(index) {
                        dirty_dead.push((out_pos, index, handle));
                    }
                }
                if !dirty_dead.is_empty() {
                    dirty_dead.sort_unstable_by_key(|&(_, idx, _)| (Made::lock_index(idx), idx));
                    let mut batch = CopyBatch::new();
                    let mut to_retire: Vec<ID3D12Resource> = Vec::with_capacity(dirty_dead.len());
                    for group in dirty_dead.chunk_by(|&(_, a, _), &(_, b, _)| {
                        Made::lock_index(a) == Made::lock_index(b)
                    }) {
                        let shard = Made::lock_index(group[0].1);
                        let _guard = self.made.lock_shard(shard);
                        for &(out_pos, index, handle) in group {
                            // SAFETY: `handle` 是标题描述符堆有效槽位。
                            let [t2, i2, g2] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                            if t2 == VIEW_TAG && view_at(i2, g2).is_some() {
                                raced.push((out_pos, index));
                                continue;
                            }
                            self.clear_null_slot_locked(index, true, &mut batch, &mut to_retire);
                        }
                        batch.flush(self);
                        drop(_guard);
                    }
                    for old in to_retire {
                        crate::host::retire_resource(old);
                    }
                }

                // 跟踪本 64 槽批次已引用的 `HbpBufCache` 槽位，防止同批淘汰覆写待拷描述符。
                let mut cache_pinned = [0u64; HbpBufCache::CAP / 64];
                let mut staged_items: Vec<StagedBuf> = Vec::with_capacity(to_stage.len());
                for (stage_pos, (out_pos, index, handle, key, words, view)) in to_stage.into_iter().enumerate() {
                    // 一级命中：4-way 精确 `words[12]` 命中（免 `resolve_buffer_view` 与 2× `Create*View`）。
                    if let Some((cache_idx, has_twin, buf_resolved, _)) =
                        stage.cache.lookup(words, twins_on, |w| super::is_view_live(w[1], w[2]))
                    {
                        cache_pinned[cache_idx >> 6] |= 1u64 << (cache_idx & 63);
                        let h_main = stage.cache_main_handle(cache_idx);
                        let h_twin = stage.cache_twin_handle(cache_idx);
                        staged_items.push(StagedBuf {
                            out_pos,
                            index,
                            handle,
                            key,
                            view,
                            kept: None,
                            buf_info: Some(buf_resolved),
                            has_twin: has_twin && twins_on,
                            h_main,
                            h_twin,
                        });
                        continue;
                    }

                    let buf_ep_before = buffer_lookup_addr(&view)
                        .map(|a| (a, crate::shadow::buffer_epochs(a)));
                    if let Some(resolved) = resolve_buffer_view(&view) {
                        // 二级命中：解析后语义键 `(shadow_ptr, offset_bytes, byte_len, fmt, stride, raw, is_uav)` 命中，
                        // 二次核验 `is_view_live`、`buffer_epochs` 与 `Arc::ptr_eq` 防重映射 ABA，免 2× `Create*View`。
                        if let Some((lookup_addr, buf_epochs)) = buf_ep_before
                            && let Some((sem_idx, has_twin)) = stage.cache.lookup_semantic(
                                resolved.sem_key(),
                                resolved.shadow(),
                                words,
                                lookup_addr,
                                buf_epochs,
                                twins_on,
                                |w| super::is_view_live(w[1], w[2]),
                            )
                        {
                            cache_pinned[sem_idx >> 6] |= 1u64 << (sem_idx & 63);
                            let h_main = stage.cache_main_handle(sem_idx);
                            let h_twin = stage.cache_twin_handle(sem_idx);
                            staged_items.push(StagedBuf {
                                out_pos,
                                index,
                                handle,
                                key,
                                view,
                                kept: None,
                                buf_info: Some(resolved.into_buf_resolved()),
                                has_twin: has_twin && twins_on,
                                h_main,
                                h_twin,
                            });
                            continue;
                        }

                        let victim = stage.cache.pick_victim(words, &cache_pinned);
                        let (h_main, h_twin) = if let Some(cache_idx) = victim {
                            cache_pinned[cache_idx >> 6] |= 1u64 << (cache_idx & 63);
                            (stage.cache_main_handle(cache_idx), stage.cache_twin_handle(cache_idx))
                        } else {
                            let sp = stage_pos as u32;
                            (stage.slot_handle(sp * 2), stage.slot_handle(sp * 2 + 1))
                        };
                        let twin_dst = twins_on.then_some(h_twin);
                        if create_buffer_view_from_resolved(&resolved, h_main, twin_dst).is_some() {
                            let sem_key = resolved.sem_key();
                            let has_twin = twins_on;
                            let (sh, addr, len) = resolved.into_buf_resolved();
                            if let (Some(cache_idx), Some((lookup_addr, buf_epochs))) = (victim, buf_ep_before) {
                                stage.cache.store(
                                    cache_idx,
                                    HbpBufCacheEntry {
                                        words,
                                        sem_key,
                                        sem_valid: true,
                                        has_twin,
                                        twins_built: twins_on,
                                        is_uav: sem_key.is_uav,
                                        lookup_addr,
                                        buf_epochs,
                                        shadow: std::sync::Arc::downgrade(&sh),
                                        address: addr,
                                        len,
                                    },
                                );
                            } else if let Some(cache_idx) = victim {
                                stage.cache.clear_slot(cache_idx);
                            }
                            staged_items.push(StagedBuf {
                                out_pos,
                                index,
                                handle,
                                key,
                                view,
                                kept: None,
                                buf_info: Some((sh, addr, len)),
                                has_twin,
                                h_main,
                                h_twin,
                            });
                            continue;
                        }
                        if let Some(cache_idx) = victim {
                            stage.cache.clear_slot(cache_idx);
                        }
                    }

                    // 视图未通过解析或宿主设备不可用：落入本批临时暂存槽，不污染 `HbpBufCache` 有效项。
                    let sp = stage_pos as u32;
                    let h_main = stage.slot_handle(sp * 2);
                    let h_twin = stage.slot_handle(sp * 2 + 1);
                    let stand_in = if gray_waiting() {
                        neutral_for(&view, h_main)
                    } else {
                        null_for(&view, h_main);
                        None
                    };
                    staged_items.push(StagedBuf {
                        out_pos,
                        index,
                        handle,
                        key,
                        view,
                        kept: stand_in,
                        buf_info: None,
                        has_twin: false,
                        h_main,
                        h_twin,
                    });
                }

                if !staged_items.is_empty() {
                    // 按标题槽号排序使相邻目标落入同微批，放大 `CopyBatch` 连续区合并收益。
                    staged_items.sort_unstable_by_key(|it| it.index);
                    // 拆分为最多 `HBP_LOCK_BATCH`（8）槽的微批加锁提交，将多 `victory-views` 线程与
                    // `heap-sync` 之间的 `Made` 分片锁碰撞压至 <1%，并将 `retire_resource` / `unmake_stale` 移出临界区。
                    let mut chunk: Vec<StagedBuf> = Vec::with_capacity(HBP_LOCK_BATCH);
                    let mut shards: Vec<usize> = Vec::with_capacity(HBP_LOCK_BATCH);
                    let mut batch = CopyBatch::new();
                    let mut flushed_quick: Vec<(u32, u64)> = Vec::with_capacity(HBP_LOCK_BATCH);
                    let mut all_stale: Vec<(u32, Vec<(u32, u64)>)> = Vec::new();
                    let mut to_retire: Vec<ID3D12Resource> = Vec::with_capacity(HBP_LOCK_BATCH);
                    let mut remaining = staged_items.len();
                    let mut staged_iter = staged_items.into_iter();

                    while remaining > 0 {
                        let take = hbp_chunk_len(remaining);
                        remaining -= take;
                        chunk.extend(staged_iter.by_ref().take(take));

                        shards.clear();
                        shards.extend(chunk.iter().map(|it| Made::lock_index(it.index)));
                        shards.sort_unstable();
                        shards.dedup();
                        let shard_guards: Vec<_> = shards.iter().map(|&s| self.made.lock_shard(s)).collect();

                        flushed_quick.clear();
                        for item in chunk.drain(..) {
                            if super::record_key(item.handle) != item.key {
                                raced.push((item.out_pos, item.index));
                                continue;
                            }
                            let shown = self.made.get(item.index).unwrap_or(0);
                            if shown != item.key {
                                let stale = self.note_buffer_inner(item.index, Some(&item.view), true, true);
                                if !stale.is_empty() {
                                    all_stale.push((item.index, stale));
                                }
                                self.quick_is(item.index, 0);
                                self.made.set(item.index, item.key);
                                self.clear_null_kind(item.index);
                                batch.push_main(self, item.index, item.h_main);
                                if item.has_twin {
                                    batch.push_twin(self, self.raw + item.index, item.h_twin);
                                    let flag = &self.twins[item.index as usize];
                                    if !flag.load(std::sync::atomic::Ordering::Relaxed) {
                                        flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    self.slot_state_set_bits(item.index, SLOT_HAS_TWIN);
                                } else if let Some(flag) = self.twins.get(item.index as usize)
                                    && flag.load(std::sync::atomic::Ordering::Relaxed)
                                    && flag.swap(false, std::sync::atomic::Ordering::Relaxed)
                                {
                                    self.slot_state_clear_bits(item.index, SLOT_HAS_TWIN);
                                    if let Some(null_buf) = static_null_buffer_srv() {
                                        batch.push_twin(self, self.raw + item.index, null_buf);
                                    } else {
                                        null_buffer_view(self.at(self.raw + item.index));
                                        self.put(self.raw + item.index);
                                    }
                                }
                                let old_kept = if let Some(kept) = item.kept {
                                    self.keep_swap(item.index, Some(kept))
                                } else if let Some((sh, ..)) = &item.buf_info {
                                    self.keep_ref_swap(item.index, Some(&sh.buffer))
                                } else {
                                    self.keep_swap(item.index, None)
                                };
                                if let Some(old) = old_kept {
                                    to_retire.push(old);
                                }
                                flushed_quick.push((item.index, item.key));
                            }
                            resolved_post.push((item.out_pos, item.key, item.view, item.buf_info));
                        }

                        // 在持微批分片锁期间单次刷出本微批描述符拷贝，完成后才 Release 公布 `quick`。
                        batch.flush(self);
                        for &(idx, key) in &flushed_quick {
                            self.quick_is(idx, key);
                            self.bump_slot_block(idx);
                        }
                        drop(shard_guards);

                        // 释放 `Made` 分片锁后统一回收旧 `ID3D12Resource` 与清理过期槽位，最大限度缩短临界区。
                        for old in to_retire.drain(..) {
                            crate::host::retire_resource(old);
                        }
                        for (idx, stale) in all_stale.drain(..) {
                            self.unmake_stale(idx, stale);
                        }
                    }
                }
            }

            // 阶段 C（`HBP_MIRROR` 计时外）：产出已解析的缓冲范围（兜底 `buffer_copy` 仅计入 `HBP_BUF_COPY`）。
            for (out_pos, key, view, buf_info) in resolved_post {
                crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_MIRRORED);
                let resolved = buf_info.or_else(|| {
                    let _p2_bc = crate::phase2_prof::span(crate::phase2_prof::t::HBP_BUF_COPY);
                    buffer_copy(&view)
                });
                if let Some((shadow, address, len)) = resolved {
                    crate::phase2_prof::inc(crate::phase2_prof::c::HBP_SLOTS_COPIED);
                    let written = picked_on
                        && crate::draw::view_kind(&view) == Some(victory_shader::native::ResourceType::Uav);
                    results[out_pos].1 = Some(((shadow, address, address + len), key, written));
                }
            }

            for (out_pos, index) in raced {
                results[out_pos].1 = fallback_one(index);
            }
            crate::host::flush_retired_tls();
        });
        results
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_pending_textures(&mut textures);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.fingerprint != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// Enters the title address of `view` (0 for none, or a view that is no
/// buffer's or structure's) at title slot `index` of the view addresses
/// after the strides in the mapping at `data`
/// (`victory_shader::emit::VIEW_ADDRESSES`): shaders that pick a view at a
/// computed index and read its address as a pointer read it there.
#[cfg(test)]
fn write_view_address(data: usize, index: u32, view: Option<&View>) {
    write_view_address_raw(data, index, view.and_then(view_address).unwrap_or(0));
}

#[inline]
fn write_view_address_raw(data: usize, index: u32, address: u64) {
    use victory_shader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
    if index >= SLOT_STRIDES_COUNT {
        return;
    }
    let at = (data + VIEW_ADDRESSES as usize) as *mut u32;
    // SAFETY: inside the mapping (`SLOT_STRIDES_BYTES`); shaders read it
    // while we write (each dword is one the slot had or has).
    unsafe {
        at.add(2 * index as usize).write_volatile(address as u32);
        at.add(2 * index as usize + 1).write_volatile((address >> 32) as u32);
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

/// 缓冲视图构造时同步返回的 `(Shadow, 标题起始地址, 字节数)`，供 `ListViews` 与 `hbp_work` 直接复用免二次查表。
type BufferResolved = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// 判定 `note_buffer_inner` 是否需要把槽位标入 `self.changed`：
/// - `from_hbp == true`：`heap_buffer_pass` 本轮正在直接更新 `BufferSweep`，绝不把已处理槽或死槽自回灌进下帧 `changed`；
/// - `has_stride == true`：非 `seen`（标题新写）或首次新加入 `self.buffers` 时才标脏，已在表中的 `for_draw=true` 镜像不反复自回灌；
/// - `has_stride == false`：仅当此前确实在 `self.buffers` 中被移除时标脏通知 `BufferSweep` 清理。
#[inline]
fn should_mark_buffer_changed(
    has_stride: bool,
    newly_added: bool,
    was_removed: bool,
    seen: bool,
    from_hbp: bool,
) -> bool {
    if from_hbp {
        return false;
    }
    if has_stride {
        !seen || newly_added
    } else {
        was_removed
    }
}

/// 非 `raw_window` 类型化缓冲 SRV/UAV 视图允许在末元素后延伸的宽容字节数（4 KiB），
/// 严格按宿主缓冲 `width` 钳制，避免越界 append 被宿主置空引起残影且绝不越出资源边界。
const VIEW_SLACK: u64 = 4096;

/// 宿主缓冲总宽 `width` 内从第 `first` 个元素起最多可容纳的完整元素数（严格不越界）。
#[inline]
fn elements_inside(first: u64, element: u64, width: u64) -> u32 {
    if element == 0 {
        return 0;
    }
    let Some(start) = first.checked_mul(element) else {
        return 0;
    };
    if start >= width {
        return 0;
    }
    ((width - start) / element).min(u64::from(u32::MAX)) as u32
}

/// 为非 `raw_window` 类型化缓冲视图增加最多 `VIEW_SLACK` 字节余量并严格按 `width` 钳制；
/// 若原始视图本已越界（`count > inside`）或 `count == 0`，原样返回交由 `buffer_view_ok` 拒绝。
#[inline]
fn with_slack(first: u64, count: u32, element: u64, width: u64) -> u32 {
    if count == 0 || element == 0 {
        return count;
    }
    let inside = elements_inside(first, element, width);
    if count > inside {
        return count;
    }
    let extra = (VIEW_SLACK / element).min(u64::from(u32::MAX)) as u32;
    count.saturating_add(extra).min(inside)
}

/// 缓冲 SRV/UAV 规范化语义复用键：唯一决定主描述符与 raw twin 的全部 D3D12 参数。
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct HbpSemanticKey {
    shadow_ptr: usize,
    offset_bytes: u64,
    byte_len: u64,
    fmt: u32,
    stride: u32,
    raw: bool,
    is_uav: bool,
}

enum ResolvedBufferDesc {
    Srv {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        start: u64,
        title_len: u64,
        desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
        first: u64,
        count: u32,
        stride: u32,
        raw: bool,
        width: u64,
        sem_key: HbpSemanticKey,
    },
    Uav {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        start: u64,
        title_len: u64,
        desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
        first: u64,
        count: u32,
        stride: u32,
        raw: bool,
        width: u64,
        sem_key: HbpSemanticKey,
    },
}

impl ResolvedBufferDesc {
    #[inline]
    fn shadow(&self) -> &std::sync::Arc<crate::shadow::Shadow> {
        match self {
            Self::Srv { shadow, .. } | Self::Uav { shadow, .. } => shadow,
        }
    }

    #[inline]
    fn sem_key(&self) -> HbpSemanticKey {
        match self {
            Self::Srv { sem_key, .. } | Self::Uav { sem_key, .. } => *sem_key,
        }
    }

    #[inline]
    fn into_buf_resolved(self) -> BufferResolved {
        match self {
            Self::Srv { shadow, start, title_len, .. } | Self::Uav { shadow, start, title_len, .. } => {
                (shadow, start, title_len)
            }
        }
    }

    #[inline]
    fn into_kept_and_buf(self) -> (Kept, BufferResolved) {
        let (shadow, start, title_len) = self.into_buf_resolved();
        let kept = Some(shadow.buffer.clone());
        (kept, (shadow, start, title_len))
    }
}

fn resolve_buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> Option<ResolvedBufferDesc> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let byte_len = u64::from(own.NumElements) * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, byte_len, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, mut count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if window.is_none() && !raw && stride == 0 {
        count = with_slack(first, count, element, width);
        buffer.NumElements = count;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let elem_bytes = if raw { 4 } else if stride > 0 { u64::from(stride) } else { element };
    let sem_key = HbpSemanticKey {
        shadow_ptr: std::sync::Arc::as_ptr(&shadow) as usize,
        offset_bytes: first.saturating_mul(elem_bytes),
        byte_len: u64::from(count).saturating_mul(elem_bytes),
        fmt: desc.Format.0 as u32,
        stride,
        raw,
        is_uav: false,
    };
    Some(ResolvedBufferDesc::Srv {
        shadow,
        start,
        title_len: byte_len,
        desc,
        first,
        count,
        stride,
        raw,
        width,
        sem_key,
    })
}

fn resolve_buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
) -> Option<ResolvedBufferDesc> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let byte_len = u64::from(own.NumElements) * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, byte_len, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, mut count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    let width = shadow.width();
    if window.is_none() && !raw && stride == 0 {
        count = with_slack(first, count, element, width);
        buffer.NumElements = count;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let elem_bytes = if raw { 4 } else if stride > 0 { u64::from(stride) } else { element };
    let sem_key = HbpSemanticKey {
        shadow_ptr: std::sync::Arc::as_ptr(&shadow) as usize,
        offset_bytes: first.saturating_mul(elem_bytes),
        byte_len: u64::from(count).saturating_mul(elem_bytes),
        fmt: desc.Format.0 as u32,
        stride,
        raw,
        is_uav: true,
    };
    Some(ResolvedBufferDesc::Uav {
        shadow,
        start,
        title_len: byte_len,
        desc,
        first,
        count,
        stride,
        raw,
        width,
        sem_key,
    })
}

fn resolve_buffer_view(view: &View) -> Option<ResolvedBufferDesc> {
    match view {
        View::Shader(resource, Some(desc)) => {
            let resource = *resource as crate::object::This;
            if crate::resource::host_copy(resource).is_some() {
                return None;
            }
            let (data, len) = crate::resource::buffer_bytes(resource)?;
            resolve_buffer_srv(data as u64, len, srv_desc(desc))
        }
        View::Unordered(resource, _, Some(desc)) => {
            let resource = *resource as crate::object::This;
            if crate::resource::host_resource(resource).is_some() {
                return None;
            }
            let (data, len) = crate::resource::buffer_bytes(resource)?;
            resolve_buffer_uav(data as u64, len, uav_desc(desc))
        }
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            if len == 0 {
                return None;
            }
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            if *unordered {
                resolve_buffer_uav(address, len, uav_desc(words))
            } else {
                resolve_buffer_srv(address, len, srv_desc(words))
            }
        }
        _ => None,
    }
}

fn create_buffer_view_from_resolved(
    resolved: &ResolvedBufferDesc,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<()> {
    let host = host()?;
    match resolved {
        ResolvedBufferDesc::Srv { shadow, desc, first, count, stride, raw, width, .. } => {
            let mut desc = *desc;
            // SAFETY: a live buffer and a slot of our heap.
            unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
            };
            if let Some(twin) = twin {
                let window = twin_window(desc.Format, *first, *count, *stride, *raw, *width);
                if let Some((first, count, by)) = window {
                    desc.Format = DXGI_FORMAT_R32_TYPELESS;
                    desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: count,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    };
                    // SAFETY: a live buffer and a slot of our heap.
                    let start = {
                        unsafe {
                            host.device
                                .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                        }
                        shadow.gpu(shadow.span().0) + first * 4
                    };
                    if by > 0 && !(is_cpu_staged_slot(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                        TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        null_buffer_view(twin);
                    }
                } else {
                    null_buffer_view(twin);
                }
            }
        }
        ResolvedBufferDesc::Uav { shadow, desc, first, count, stride, raw, width, .. } => {
            let mut desc = *desc;
            // SAFETY: a live buffer and a slot of our heap.
            unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
            };
            if let Some(twin) = twin {
                let window = twin_window(desc.Format, *first, *count, *stride, *raw, *width);
                if let Some((first, count, by)) = window {
                    desc.Format = DXGI_FORMAT_R32_TYPELESS;
                    desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                        FirstElement: first,
                        NumElements: count,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    };
                    // SAFETY: a live buffer and a slot of our heap.
                    let start = {
                        unsafe {
                            host.device
                                .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                        }
                        shadow.gpu(shadow.span().0) + first * 4
                    };
                    if by > 0 && !(is_cpu_staged_slot(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                        TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        null_buffer_view(twin);
                    }
                } else {
                    null_buffer_view(twin);
                }
            }
        }
    }
    Some(())
}

fn buffer_srv_resolved(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, BufferResolved)> {
    let resolved = resolve_buffer_srv(address, len, desc)?;
    create_buffer_view_from_resolved(&resolved, at, twin)?;
    Some(resolved.into_kept_and_buf())
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav_resolved(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, BufferResolved)> {
    let resolved = resolve_buffer_uav(address, len, desc)?;
    create_buffer_view_from_resolved(&resolved, at, twin)?;
    Some(resolved.into_kept_and_buf())
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
/// Whether the host can store to a typed unordered access view in `format`.
fn typed_store(format: u32) -> bool {
    static SEEN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = seen.iter().find(|&&(f, _)| f == format) {
        return ok;
    }
    let Some(host) = host() else {
        return false;
    };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: plain feature query on a live device.
    let ok = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    }
    .is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
    seen.push((format, ok));
    ok
}

fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    // A typed unordered view in a format the host cannot store to (such as
    // B5G5R5A1_UNORM on some drivers) removes the device when made: keep the
    // slot null instead. Check the format the view is actually made in.
    let made_format = if view == 0 || !typeless { own } else { view };
    if unordered && !(view == 0 && typeless) && !typed_store(made_format) {
        once!(view = made_format, own, "an unordered view in a format the host cannot store");
        return false;
    }
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// 计算 direct CBV 主槽的有效 256B 对齐字节数；未 256B 对齐或尾部不足 256B 时返回 `0`。
#[inline]
fn direct_cbv_main_size(gpu: u64, offset: u64, width: u64, size: u32) -> u32 {
    if gpu.is_multiple_of(256) && offset < width {
        u64::from(constant_bytes(size)).min((width - offset) & !255) as u32
    } else {
        0
    }
}

/// 判定 `make_listed_slot` 是否仍需对主槽调用 `CreateConstantBufferView`：
/// - `cbv_size > 0`（256B 对齐）时必须创建真实 CBV，保护混合源 PHI 回退 `cbufferLoadLegacy` 读主槽路径；
/// - `cbv_size == 0`（非 256B 对齐）且预烘焙 `static_null_cbv` 可用时跳过 `CreateConstantBufferView`，由 `CopyBatch` 复用静态空 CBV。
#[inline]
fn should_create_listed_main_cbv(cbv_size: u32, has_static_null_cbv: bool) -> bool {
    cbv_size > 0 || !has_static_null_cbv
}

/// Renderer port 5 ([`crate::port_cbv`]): the constant buffer of `size` bytes
/// at `gpu` of `buffer` as a constant buffer view at `at` where it can be (on
/// 256 bytes; else a null one) and a raw view of its bytes at `twin`, which
/// translated shaders read. `false` (nothing made): not on 16 bytes.
fn constant_twinned(
    buffer: &ID3D12Resource,
    gpu: u64,
    size: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> bool {
    let Some(host) = host() else { return false };
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
        return false;
    };
    let room = width - offset;
    let cbv_size = direct_cbv_main_size(gpu, offset, width, size);
    let bytes = u64::from(constant_bytes(size)).min(room) & !3;
    // SAFETY: slots of our heaps; the ranges lie in the live buffer.
    unsafe {
        if cbv_size > 0 {
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_CBV);
            let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: cbv_size,
            };
            host.device.CreateConstantBufferView(Some(&cbv), at);
        } else if let Some(null_cbv) = static_null_cbv() {
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_COPY_DESC_SIMPLE);
            host.device.CopyDescriptorsSimple(
                1,
                at,
                null_cbv,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        } else {
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_CBV);
            let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            host.device.CreateConstantBufferView(Some(&null_cbv), at);
        }
        if let Some(twin) = twin {
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: offset / 4,
                        NumElements: (bytes / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            if bytes == 0 {
                null_buffer_view(twin);
            } else {
                crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_SRV);
                host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
            }
            crate::port_cbv::twinned();
        }
    }
    true
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    make_twinned_resolved(view, at, twin).map(|(kept, _)| kept)
}

fn make_twinned_resolved(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, Option<BufferResolved>)> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if crate::port_cbv::on() {
                // Renderer port 5: shaders read constant buffers as raw bytes
                // through the twin; a constant buffer view there would be read
                // raw, with no end on AMD.
                return constant_twinned(&shadow.buffer, gpu, size, at, twin)
                    .then(|| (Some(shadow.buffer.clone()), None));
            }
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some((Some(shadow.buffer.clone()), None))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    // SAFETY: a live resource.
                    let own_mips = u32::from(unsafe { texture.GetDesc() }.MipLevels);
                    from_base(desc, copy.base, own_mips);
                }
                // Made whole from the store: all its levels.
                let prefilled = copy.prefilled.load(std::sync::atomic::Ordering::Relaxed);
                if prefilled > 0
                    && let Some(desc) = &mut desc
                {
                    show_prefilled(desc, prefilled);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some((Some(texture.clone()), None))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv_resolved(data as u64, len, srv_desc(desc), at, twin)
                    .map(|(kept, resolved)| (kept, Some(resolved)))
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav_resolved(data as u64, len, uav_desc(desc), at, twin)
                            .map(|(kept, resolved)| (kept, Some(resolved)))
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some((Some(texture.clone()), None))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, None))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, None))
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at).map(|kept| (kept, None));
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if address != 0 {
                    if *unordered {
                        once!(address, ?resource, ?desc, "could not resolve placed texture UAV");
                    } else {
                        once!(address, ?resource, ?desc, "could not resolve placed texture SRV");
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav_resolved(address, len, uav_desc(words), at, twin)
                    .map(|(kept, resolved)| (kept, Some(resolved)))
            } else {
                buffer_srv_resolved(address, len, srv_desc(words), at, twin)
                    .map(|(kept, resolved)| (kept, Some(resolved)))
            }
        }
    }
}

/// The view `desc` of a host copy whose levels below `levels` the store
/// filled (`crate::texstore`): from level 0, if it showed from one of them.
fn show_prefilled(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, levels: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    if t.MostDetailedMip == 0 || t.MostDetailedMip > levels {
        return;
    }
    if t.MipLevels != u32::MAX {
        t.MipLevels += t.MostDetailedMip;
    }
    t.MostDetailedMip = 0;
    t.ResourceMinLODClamp = 0.0;
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, own_mips: u32) {
    let clamp_mips = |most: &mut u32, levels: &mut u32, lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if own_mips > 0 {
            *most = (*most).min(own_mips - 1);
        }
        if *levels != u32::MAX {
            *levels = levels.saturating_sub(lost).max(1);
            if own_mips > 0 {
                *levels = (*levels).min(own_mips.saturating_sub(*most)).max(1);
            }
        }
        *lod = (*lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots unmade because their memory was found to be another texture's or
/// gone ([`HostHeap::unmake`]), since the start, that show the neutral
/// texture until their new view is made (the others: a null of their kind).
pub(crate) static UNMADE_NEUTRAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Slots a null 2D texture view was written for ([`null_for`]) that show the
/// neutral texture instead, since the start.
pub(crate) static NULL_NEUTRAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it falls back to the neutral texture /
/// null; 1: one of the same kind in another place or size; 2: any of the
/// same dimension while the card has room (Moved/Sized always kept); 3: as 2,
/// and any of the same dimension even while short of room.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = std::env::var("VICTORY_KEEP_SHOWN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|v| *v <= 3)
            .unwrap_or(1);
        if keep != 1 {
            tracing::info!(keep, "slots written with another texture keep what they show (VICTORY_KEEP_SHOWN)");
        }
        keep
    })
}

/// Whether `kin` is kept by `keep` and whether the card had room lately.
fn keeps_with(kin: Kin, keep: u8, room: bool) -> bool {
    // Same/Moved/Sized are always kept when eligible (zero extra VRAM for the
    // already-resident texture); 3 also keeps Other regardless of room.
    kin.kept(keep) && (room || keep >= 3 || matches!(kin, Kin::Same | Kin::Moved | Kin::Sized))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// Resolve both view types through the same placed resource. UAV words use
/// a different union layout and must never be interpreted as SRV mip limits.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else {
        return None;
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let allow_uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    if resource[0] == BUFFER || address == 0 || (*unordered && resource[12] & allow_uav == 0) {
        return None;
    }
    let texture = crate::resource::texture_at(address, resource)? as usize;
    let words = Some(desc[..10].try_into().ok()?);
    if *unordered {
        Some(View::Unordered(texture, 0, words))
    } else {
        crate::resource::want_level(texture as crate::object::This, crate::resource::first_mip(desc));
        Some(View::Shader(texture, words))
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped; reads give zeros, save a 2D colour
/// texture's view or an array's, which shows [`neutral`] ([`neutral_at`]):
/// a null 2D view decodes as green in colour/normal unpacking shaders.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D. One a shader reads as a 2D colour texture's
        // (or an array's) is shown as the neutral texture instead: zeros
        // decode as green in the title's own colour transforms.
        View::Shader(r, Some(desc)) => {
            let depth = crate::resource::is_depth(*r as crate::object::This);
            if neutral_at(desc[0], desc[1], desc[7], depth, at) {
                NULL_NEUTRAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            return null_like(desc, at);
        }
        View::Placed(false, resource, desc) => {
            if neutral_at(desc[0], desc[1], desc[7], resource[12] & 2 != 0, at) {
                NULL_NEUTRAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    if buffer {
        null_buffer_uav(at);
        return;
    }
    let desc = null_uav_desc(dimension);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// 空缓冲 UAV 描述符（`DXGI_FORMAT_R32_UINT` / `D3D12_UAV_DIMENSION_BUFFER`）：供 `null_for` 与 `StaticNulls` 共享。
fn null_buffer_uav(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw views (constant buffers are made raw too) start on 16 bytes of
    /// their host copy, other views on their element: the host refuses a
    /// raw view 4, 8 or 12 bytes past a 16-byte boundary and removes the
    /// device (`DXGI_ERROR_INVALID_CALL`).
    #[test]
    fn raw_views_start_on_16_bytes_of_their_copy() {
        let uav = |format, stride, flags| {
            View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]))
        };
        let srv = |flags| View::Shader(0, Some([0, 1, 5768, 0, 0, 0, 64, 0, flags, 0]));
        for (view, raw) in [
            (uav(0, 0, 1), true),
            (srv(1), true),
            (View::Constant(0x1008, 256), true),
            (uav(12, 0, 0), false),
            (uav(0, 16, 0), false),
            (srv(0), false),
        ] {
            assert_eq!(view_raw(&view), raw, "{view:?}");
        }
        assert_eq!(copy_alignment(4, true), 16);
        assert_eq!(copy_alignment(4, false), 4);
        assert_eq!(copy_alignment(12, false), 12);
        assert_eq!(copy_alignment(32, true), 32);
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 2, 16, 0, true, 128));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 4, 16, 0, true, 128));
    }

    #[test]
    fn typed_store_checks_host_uav_format_support() {
        let Some(host) = host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_B5G5R5A1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid test resource query.
        if unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut tex,
            )
        }
        .is_ok()
        {
            let tex = tex.unwrap();
            let mut f = DXGI_FORMAT_B5G5R5A1_UNORM;
            let expected = typed_store(DXGI_FORMAT_B5G5R5A1_UNORM.0 as u32);
            assert_eq!(fits(&tex, Some(&mut f), true), expected);
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        }
    }

    /// Every host sampler heap backs all 2,048 hardware descriptors and
    /// reserves slot 2,047 as a null sentinel so `umin(index, 2047)` in
    /// `victory-shader` never reads past smaller title sampler heaps.
    #[test]
    fn sampler_heaps_back_2048_slots_and_reserve_null_sentinel() {
        let Some(small) = HostHeap::new(true, 16) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { small.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(small.count, 16);
        let Some(full) = HostHeap::new(true, 2048) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { full.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(full.count, 2047);
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3, 10);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// 2D textures and arrays have a neutral stand-in, others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            assert!(neutral_for(&view(9), at).is_none());
            assert!(neutral_for(&view(8), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn placed_texture_uav_writes_reach_the_readable_resource() {
        let Some(host) = host() else {
            eprintln!("skipping placed texture readback: no D3D12 device");
            return;
        };
        // The placed-resource registry retains this allocation for the run.
        let backing = Box::leak(Box::new([0u32; 64 * 64]));
        let address = backing.as_ptr() as u64;
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 42, 1, 0, 0, 4, 0];
        let placed = |write: bool, address: u64| {
            let mut words = [0; 16];
            words[0] = 42; // R32_UINT
            words[1] = 4; // TEXTURE2D
            if !write {
                words[2] = 5768;
                words[5] = 1;
            }
            words[10] = address as u32;
            words[11] = (address >> 32) as u32;
            View::Placed(write, resource, words)
        };
        assert!(placed_texture(&placed(true, 0)).is_none());
        assert!(placed_texture(&placed(false, 0)).is_none());
        let writable = placed(true, address);
        let readable = placed(false, address);
        let View::Placed(_, mut read_only, words) = writable.clone() else { unreachable!() };
        read_only[12] = 0;
        assert!(placed_texture(&View::Placed(true, read_only, words)).is_none());
        assert!(!writable.defer_until_use());
        assert!(readable.defer_until_use());
        let heap = HostHeap::new(false, 2).unwrap();
        // D3D12 clears need a CPU-only descriptor as well as the visible one.
        // SAFETY: both descriptors name the same live texture. The readback
        // is mapped only after the list has finished.
        unsafe {
            let cpu: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            }).unwrap();
            let handle = cpu.GetCPUDescriptorHandleForHeapStart();
            let written = make(&writable, handle).unwrap().unwrap();
            let mut slot = [0u64; 4];
            let slot = slot.as_mut_ptr() as u64;
            crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &words, slot);
            heap.mirror(0, slot, false);
            assert_eq!(heap.shows(0, &written), Some(true));
            let read = make(&readable, heap.cpu(1)).unwrap().unwrap();
            assert_eq!(written, read);
            let list = host.new_list().unwrap();
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let cmds = &list.list;
            cmds.ResourceBarrier(&[crate::host::transition(&written, D3D12_RESOURCE_STATE_COMMON, uav)]);
            cmds.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            let value = 0x735a_981d;
            cmds.ClearUnorderedAccessViewUint(heap.gpu_handle(0), handle, &written, &[value; 4], &[]);
            cmds.ResourceBarrier(&[crate::host::transition(&read, uav, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let (buffer, footprint) = crate::capture::read_back(&host.device, cmds, &read).unwrap();
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut data = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut data)).unwrap();
            for row in 0..64 {
                let offset = footprint.Offset as usize + row * footprint.Footprint.RowPitch as usize;
                let start = data.cast::<u8>().add(offset).cast::<u32>();
                assert!(std::slice::from_raw_parts(start, 64).iter().all(|&pixel| pixel == value));
            }
            buffer.Unmap(0, None);
        }
    }

    /// A null view of a 2D texture (or an array of them) is the neutral
    /// texture instead: zeros decode as green in the title's own colour
    /// transforms. Every other kind keeps its null.
    #[test]
    fn a_null_2d_texture_view_is_the_neutral_texture() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(host) = host() else { return };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        // Format, dimension, then mips, slices (64: an array's), plane.
        let view = |format, dimension| {
            View::Shader(0, Some([format, dimension, 5768, 0, 0, 1, 0, 64, 0, 0]))
        };
        let neutral = NULL_NEUTRAL.load(Relaxed);
        null_for(&view(98, 4), heap.cpu(0));
        null_for(&view(98, 5), heap.cpu(1));
        assert_eq!(NULL_NEUTRAL.load(Relaxed), neutral + 2);
        // (A 3D texture's and a cube's stay null; so do buffers'.)
        null_for(&view(98, 8), heap.cpu(2));
        null_for(&view(98, 9), heap.cpu(3));
        null_for(&view(98, 1), heap.cpu(4));
        assert_eq!(NULL_NEUTRAL.load(Relaxed), neutral + 2);
        // An integer view reads the grey bytes as an integer, and a depth
        // format's is compared, not sampled: both keep their null.
        null_for(&view(42, 4), heap.cpu(5));
        null_for(&view(40, 4), heap.cpu(6));
        // A depth texture named by its resource, in a colour format's view.
        let mut depth = [0u32; 14];
        (depth[0], depth[12]) = (3, 2);
        let placed = View::Placed(
            false,
            depth,
            [98, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        null_for(&placed, heap.cpu(7));
        assert_eq!(NULL_NEUTRAL.load(Relaxed), neutral + 2);
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn keep_shown_levels_respect_room_and_kind() {
        assert!(!keeps_with(Kin::Moved, 0, true));
        assert!(keeps_with(Kin::Moved, 1, true) && keeps_with(Kin::Moved, 1, false));
        assert!(keeps_with(Kin::Sized, 1, false));
        assert!(!keeps_with(Kin::Other, 1, true));
        assert!(keeps_with(Kin::Moved, 2, false) && keeps_with(Kin::Sized, 2, false));
        assert!(!keeps_with(Kin::Other, 2, false) && keeps_with(Kin::Other, 2, true));
        assert!(!keeps_with(Kin::None, 2, true));
        assert!(keeps_with(Kin::Other, 3, false) && keeps_with(Kin::Moved, 3, false));
        assert!(!keeps_with(Kin::None, 3, false));
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// A view's title address goes after the strides, at two dwords per
    /// slot; a view that is no buffer's, and none, enter 0.
    #[test]
    fn view_addresses_follow_the_strides() {
        use victory_shader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        let mut table = vec![0xdead_beefu32; SLOT_STRIDES_BYTES as usize / 4];
        let data = table.as_mut_ptr() as usize;
        // A ray-tracing structure's view: its address in words 4 and 5.
        const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        let mut desc = [0u32; 10];
        (desc[1], desc[4], desc[5]) = (STRUCTURE, 0x1234_5600, 0x42);
        let view = View::Shader(0, Some(desc));
        assert_eq!(view_address(&view), Some(0x42_1234_5600));
        write_view_address(data, 7, Some(&view));
        write_view_address(data, 8, None);
        write_view_address(data, SLOT_STRIDES_COUNT - 1, Some(&view));
        // Past the table: nothing written.
        write_view_address(data, SLOT_STRIDES_COUNT, Some(&view));
        let at = VIEW_ADDRESSES as usize / 4;
        assert_eq!(table[at + 14..at + 18], [0x1234_5600, 0x42, 0, 0]);
        assert_eq!(table[at + 12..at + 14], [0xdead_beef; 2], "slot 6 untouched");
        let last = at + 2 * (SLOT_STRIDES_COUNT as usize - 1);
        assert_eq!(table[last..], [0x1234_5600, 0x42]);
        assert_eq!(table[..at].iter().filter(|&&w| w != 0xdead_beef).count(), 0, "the strides untouched");
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        // Descriptors are the driver's own: a copy holds the bytes made
        // beside the heap (WARP's point to an object of their own, made anew
        // each time), or those of the same view made in place (AMD's name
        // the slot they are in, and change as they are copied in).
        let copied_as_made = |made_in_place: &dyn Fn()| {
            let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
            made_in_place();
            slot == beside || slot == bytes(heap.cpu(index))
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 64 / 4,
                    NumElements: 1024 / 4,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        let raw = || unsafe { host.device.CreateShaderResourceView(&buffer, Some(&desc), heap.cpu(index)) };
        assert!(copied_as_made(&raw), "copied as it was made");
        heap.null_raw_at(index);
        assert!(copied_as_made(&|| null_buffer_view(heap.cpu(index))), "another view since, copied as it was made");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4, true));
        assert!(!off_elements(0, 0, true, 4, true));
        assert!(!off_elements(48, 0, true, 4, true));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0, true));
        assert!(!off_elements(32, 456, false, 0, true));
        assert!(off_elements(100, 456, false, 0, true));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12, true));
        assert!(!off_elements(48, 0, false, 12, true));
        assert!(!off_elements(12, 0, false, 4, true));
        assert!(off_elements(12, 0, false, 8, true));
        // With no raw twin, a structured view is read as raw at its own slot.
        assert!(off_elements(56, 56, false, 0, false));
        assert!(!off_elements(56, 56, false, 0, true));
        assert!(!off_elements(112, 56, false, 0, false));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        // Register the backing range so the host copy starts at `start`,
        // independent of the loose memory window that contains the allocation.
        let mut v = view(start, false);
        let View::Placed(_, _, desc) = &mut v else { unreachable!() };
        desc[4] = 1; // FirstElement, at byte offset 456 in the copy
        desc[6] = 3; // NumElements
        let key = start as usize;
        crate::shadow::register(key, start, 4 * 456);
        let made = make(&v, at);
        let refreshed = buffer_copy(&v);
        crate::shadow::unregister(key, start);
        let made = made.expect("a view").expect("a buffer");
        let (copy, address, bytes) = refreshed.unwrap();
        assert_eq!((address, bytes), (start + 456, 3 * 456));
        assert_eq!(made, copy.buffer, "the descriptor and refresh share a copy");
        if victory_shader::emit::raw_views() == 0 {
            assert_eq!(copy.span(), (address, bytes));
            eprintln!("the structured slot without a raw twin uses a view-relative copy");
        } else {
            assert_eq!(copy.span(), (start, 4 * 456));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // 三级优先队列下，未映射重试槽位让位于桶 1（fresh/partly），但在到期集合尾部仍按期轮询。
            let now = q.due(frame, 100);
            assert_eq!(now.len(), 9);
            assert_eq!(now.last().unwrap().0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    #[test]
    fn a_descriptor_rewrite_clears_periodic_texture_rechecks() {
        let mut queue = TextureQueue::default();
        queue.written(1, 1, 1, false);
        let write = queue.due(1, 1)[0].1;
        let checked = TextureRecheck {
            address: 0x10000,
            bytes: 0x2000,
            fingerprint: 1,
            unchanged_looks: 4,
            uploaded: 1,
            changed_in_place: true,
        };
        queue.recheck(1, write, 401, checked);
        assert!(queue.due(400, 1).is_empty());
        assert_eq!(queue.due(401, 1), [(1, write)]);
        assert_eq!(queue.checked(1, write), Some(checked));

        queue.written(1, 402, 402, false);
        let new_write = queue.due(402, 1)[0].1;
        queue.recheck(1, write, 801, checked);
        assert_eq!(queue.due(402, 1), [(1, new_write)]);
        assert_eq!(queue.checked(1, new_write), None);
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// 验证 `TextureQueue::by_due` 到期有序索引与增量计数 `waiting_mem`/`partly_count`
    /// 在全部状态流转与批量提交下，与朴素全表扫描严格一致且无残留漂移。
    #[test]
    fn texture_queue_by_due_and_incremental_census_match_full_scan() {
        let full_scan_census = |q: &TextureQueue, frame: u64| -> [u64; 5] {
            let mut c = [q.slots.len() as u64, 0, 0, 0, 0];
            for w in q.slots.values() {
                if w.mapped > 0 {
                    c[3] += 1;
                } else if w.looks > 0 {
                    c[2] += 1;
                }
                if w.due <= frame {
                    c[1] += 1;
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
            }
            c
        };
        let check_invariants = |q: &TextureQueue, frame: u64| {
            assert_eq!(q.by_due.len(), q.slots.len(), "by_due 与 slots 长度必须严格一致");
            for (&idx, w) in &q.slots {
                assert!(q.by_due.contains(&(w.due, idx)), "slot {idx} 缺失于 by_due");
            }
            assert_eq!(q.census(frame), full_scan_census(q, frame));
        };

        let mut q = TextureQueue::default();
        for i in 0..20u32 {
            q.written(i, u64::from(i % 5) + 1, u64::from(i % 4) * 3, false);
        }
        check_invariants(&q, 5);
        check_invariants(&q, 10);

        let due5 = q.due(5, 100);
        let ops = vec![
            TextureQueueOp::Later {
                index: due5[0].0,
                write: due5[0].1,
                frame: 5,
                most: 16,
                zombie_most: ZOMBIE_BACKOFF_MIN_FRAMES,
            },
            TextureQueueOp::Done { index: due5[1].0, write: due5[1].1, again: Some((7, 4096)) },
            TextureQueueOp::Recheck {
                index: due5[2].0,
                write: due5[2].1,
                due: 12,
                checked: TextureRecheck {
                    address: 0x2000,
                    bytes: 0x1000,
                    fingerprint: 42,
                    unchanged_looks: 0,
                    uploaded: 5,
                    changed_in_place: false,
                },
            },
            TextureQueueOp::Held { index: due5[3].0, write: due5[3].1, due: 50 },
            TextureQueueOp::Done { index: due5[4].0, write: due5[4].1, again: None },
            // 过期写序号不得污染任何索引或计数。
            TextureQueueOp::Done { index: due5[0].0, write: due5[0].1 + 999, again: None },
        ];
        q.apply_batch(&ops);
        check_invariants(&q, 5);
        check_invariants(&q, 7);
        check_invariants(&q, 12);
        check_invariants(&q, 50);

        // 复写与内存变更后重新校验。
        q.changed(due5[1].0, 8, 9);
        q.written(due5[2].0, 9, 9, false);
        assert_eq!(q.room(8), 1);
        check_invariants(&q, 8);
        check_invariants(&q, 9);

        // 全量移除后索引与计数器均归零。
        for i in 0..20u32 {
            q.remove(i);
        }
        check_invariants(&q, 100);
        assert_eq!(q.census(100), [0, 0, 0, 0, 0]);
    }

    /// 验证长期未映射僵尸槽的分级退避、`index % 32` 错峰、低帧率保护、
    /// `looks < 4` / `partly` 快退避保留，以及 `changed()`/`written()` 立即回桶 1。
    #[test]
    fn texture_queue_zombie_backoff_staggers_and_preserves_fast_recent_and_partly_retries() {
        // 1. 低帧率（100 ms/f = 10 fps）钳位至 64 帧（6.4 s+），60 fps（16 ms/f）上限 256 帧（~4.1 s+）。
        assert_eq!(zombie_look_cap(100), 64);
        assert_eq!(zombie_look_cap(125), 64);
        assert_eq!(zombie_look_cap(50), 120);
        assert_eq!(zombie_look_cap(16), 256);
        assert_eq!(zombie_look_cap(0), 256);

        // 2. 低帧率（100 ms/f，most = 3，zombie_most = 64）下：
        //    looks = 0..4 保留 350 ms 快退避（1, 2, 3, 3），looks >= 4 升级为 64 + (index % 32)。
        let mut q = TextureQueue::default();
        q.written(35, 10, 10, false); // 35 % 32 == 3
        q.written(47, 10, 10, false); // 47 % 32 == 15
        let w35 = q.due(10, 16).iter().find(|d| d.0 == 35).unwrap().1;
        let w47 = q.due(10, 16).iter().find(|d| d.0 == 47).unwrap().1;

        let mut frame = 10u64;
        for expected_wait in [1u64, 2, 3, 3] {
            q.later_with_cap(35, w35, frame, 3, zombie_look_cap(100));
            q.later_with_cap(47, w47, frame, 3, zombie_look_cap(100));
            assert!(!q.due(frame + expected_wait - 1, 16).iter().any(|d| d.0 == 35));
            frame += expected_wait;
            assert!(q.due(frame, 16).iter().any(|d| d.0 == 35));
            assert!(q.due(frame, 16).iter().any(|d| d.0 == 47));
        }
        // 第 5 次（looks == 4）：升级僵尸退避并按 `index % 32` 错峰，打破同帧惊群。
        q.later_with_cap(35, w35, frame, 3, zombie_look_cap(100));
        q.later_with_cap(47, w47, frame, 3, zombie_look_cap(100));
        assert_eq!(q.slots[&35].due, frame + 64 + (35 % 32));
        assert_eq!(q.slots[&47].due, frame + 64 + (47 % 32));
        assert_ne!(q.slots[&35].due, q.slots[&47].due);

        // 3. 高帧率（16 ms/f，zombie_most = 256）下，looks = 4, 5, 6 顺滑爬升 64 -> 128 -> 256 + stagger。
        q.written(64, 100, 100, false); // 64 % 32 == 0
        let w64 = q.due(100, 16).iter().find(|d| d.0 == 64).unwrap().1;
        let mut f60 = 100u64;
        for expected_wait in [1u64, 2, 4, 8] {
            q.later_with_cap(64, w64, f60, 21, zombie_look_cap(16));
            assert_eq!(q.slots[&64].due, f60 + expected_wait);
            f60 += expected_wait;
        }
        for expected_wait in [64u64, 128, 256, 256] {
            q.later_with_cap(64, w64, f60, 21, zombie_look_cap(16));
            assert_eq!(q.slots[&64].due, f60 + expected_wait);
            f60 += expected_wait;
        }

        // 4. `partly`（mapped > 0）即使连续多次 `later_with_cap` 也始终保留 `most` 快退避，不落入僵尸桶。
        q.written(80, 200, 200, false);
        let w80 = q.due(200, 16).iter().find(|d| d.0 == 80).unwrap().1;
        q.partly(80, w80, 200, 4096);
        let mut fp = 200u64;
        for expected_wait in [1u64, 2, 3, 3, 3, 3] {
            q.later_with_cap(80, w80, fp, 3, zombie_look_cap(100));
            assert_eq!(q.slots[&80].due, fp + expected_wait);
            fp += expected_wait;
        }

        // 5. 已上传槽位被换出（`mapped == 0` 后 `later_with_cap`）必须清空旧 `checked` 指纹，避免长期锁在桶 2。
        q.written(90, 300, 300, false);
        let w90 = q.due(300, 16).iter().find(|d| d.0 == 90).unwrap().1;
        q.recheck(
            90,
            w90,
            304,
            TextureRecheck {
                address: 0x4000,
                bytes: 0x1000,
                fingerprint: 11,
                unchanged_looks: 0,
                uploaded: 300,
                changed_in_place: false,
            },
        );
        q.later_with_cap(90, w90, 304, 3, 64);
        assert_eq!(q.slots[&90].checked.fingerprint, 0);

        // 6. 僵尸槽（原定第 86 帧到期）收到内存重映射/改写通知（`changed`）后立即提前到期、清零 `looks` 并回升桶 1。
        assert!(q.slots[&35].due > 25);
        q.changed(35, 25, 25);
        assert_eq!(q.slots[&35].looks, 0);
        assert_eq!(q.slots[&35].due, 25);
        let (due_25, _, fresh_25) = q.all_due_and_census(25, true);
        assert_eq!(fresh_25, 1);
        assert_eq!(TextureQueue::in_order(due_25, 16)[0].index, 35);
    }

    /// 验证三级严格优先队列顺序（partly -> fresh -> recent/recheck -> zombie）、
    /// 有 `fresh`/`partly` 积压时僵尸槽限额 `<= 256` 且 FIFO 公平推进，以及空闲时全量释放僵尸槽。
    #[test]
    fn texture_queue_three_bucket_priority_and_zombie_quota() {
        let mut q = TextureQueue::default();

        // 构造 600 个长期僵尸槽（索引 1000..1600，按递增 due 排列用于验证 FIFO 顺序）。
        for i in 0..600u32 {
            let idx = 1000 + i;
            q.written(idx, 1, 1, false);
            let w = q.slots[&idx].write;
            for step in 0..4u64 {
                q.later_with_cap(idx, w, 1 + step, 1, 64);
            }
            // 将到期帧手工规范为 50 + i 对应的错峰分布，验证 `by_due` FIFO。
            let target_due = 50 + u64::from(i);
            q.update_same(idx, w, |slot| {
                slot.due = target_due;
            });
        }

        // 桶 2：2 个短期重试槽（looks = 1, 2）与 2 个定期复查槽（checked.fingerprint != 0）。
        for idx in [200u32, 201] {
            q.written(idx, 10, 10, false);
            let w = q.slots[&idx].write;
            q.later_with_cap(idx, w, 10, 4, 64);
        }
        for idx in [300u32, 301] {
            q.written(idx, 10, 10, false);
            let w = q.slots[&idx].write;
            q.recheck(
                idx,
                w,
                20,
                TextureRecheck {
                    address: u64::from(idx) << 12,
                    bytes: 4096,
                    fingerprint: 99,
                    unchanged_looks: 1,
                    uploaded: 10,
                    changed_in_place: false,
                },
            );
        }

        // 桶 1：3 个 fresh 槽与 2 个 partly 槽。
        for idx in [10u32, 11, 12] {
            q.written(idx, 20, 20, false);
        }
        for idx in [1u32, 2] {
            q.written(idx, 20, 20, false);
            let w = q.slots[&idx].write;
            q.partly(idx, w, 20, 8192);
        }

        // 在 frame = 1000（所有 609 个槽位均到期）拉取 max = 4096：
        let (due_buckets, census, fresh_due) = q.all_due_and_census(1000, true);
        assert_eq!(census[0], 609);
        assert_eq!(census[1], 609);
        assert_eq!(fresh_due, 5); // 2 partly + 3 fresh
        let ordered = TextureQueue::in_order(due_buckets, 4096);
        let indices: Vec<u32> = ordered.iter().map(|d| d.index).collect();

        // 总长度必须为 2 (partly) + 3 (fresh) + 4 (recent/recheck) + 256 (zombie quota) = 265。
        assert_eq!(indices.len(), 2 + 3 + 4 + ZOMBIE_POLL_QUOTA_WITH_FRESH);

        // 严格顺序检验：前 2 位为 partly，次 3 位为 fresh，再 4 位为 recent/recheck，尾 256 位为 FIFO 僵尸。
        let mut p = indices[0..2].to_vec();
        p.sort_unstable();
        assert_eq!(p, [1, 2]);
        let mut f = indices[2..5].to_vec();
        f.sort_unstable();
        assert_eq!(f, [10, 11, 12]);
        let mut r = indices[5..9].to_vec();
        r.sort_unstable();
        assert_eq!(r, [200, 201, 300, 301]);
        let z_first: Vec<u32> = (1000..1000 + ZOMBIE_POLL_QUOTA_WITH_FRESH as u32).collect();
        assert_eq!(&indices[9..], &z_first[..]);

        // 对首轮取出的 256 个僵尸推迟后，下一轮 FIFO 必须紧接 1256..1512（零饥饿）。
        for d in &ordered[9..] {
            q.later_with_cap(d.index, d.write, 1000, 3, 64);
        }
        let (due_next, _, fresh_next) = q.all_due_and_census(1000, true);
        assert_eq!(fresh_next, 5);
        let ordered_next = TextureQueue::in_order(due_next, 4096);
        let z_second: Vec<u32> = (1000 + ZOMBIE_POLL_QUOTA_WITH_FRESH as u32
            ..1000 + (ZOMBIE_POLL_QUOTA_WITH_FRESH as u32) * 2)
            .collect();
        let got_second: Vec<u32> = ordered_next[9..].iter().map(|d| d.index).collect();
        assert_eq!(got_second, z_second);

        // 移除全部桶 1（partly + fresh）后进入空闲态：剩余 344 个到期僵尸全部不受 256 限额约束。
        for idx in [1u32, 2, 10, 11, 12] {
            q.remove(idx);
        }
        let (due_idle, _, fresh_idle) = q.all_due_and_census(1000, true);
        assert_eq!(fresh_idle, 0);
        let ordered_idle = TextureQueue::in_order(due_idle, 4096);
        assert_eq!(ordered_idle.len(), 4 + (600 - ZOMBIE_POLL_QUOTA_WITH_FRESH));
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// Small Scarlett textures (`256B_*` / `LINEAR`, 256-byte aligned) packed
    /// directly adjacent (`old_end == start`) within 4 KiB of each other do not
    /// overlap and must never evict each other under `Rule::Start`.
    #[test]
    fn packed_small_adjacent_textures_do_not_evict_each_other() {
        let mut spans = Spans::default();
        let base = 0x5_5589_7200u64;
        // 2,560-byte adjacent textures (exact pattern from open-world log).
        for i in 0..8u64 {
            let start = base + i * 0xa00;
            assert!(spans.note(100 + i as u32, start, start + 0xa00, true).is_empty());
        }
        // 256-byte adjacent textures.
        let tiny = 0x6_4308_cb00u64;
        for i in 0..16u64 {
            let start = tiny + i * 0x100;
            assert!(spans.note(200 + i as u32, start, start + 0x100, true).is_empty());
        }
        assert_eq!(spans.by_slot.len(), 24);
        // Replacing one tiny texture at its exact start with a different size evicts only it.
        assert_eq!(spans.note(300, tiny + 0x300, tiny + 0x380, true), [203]);
        assert_eq!(spans.by_slot.len(), 24);
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.index).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let first = heap.texture_slots_due(u64::MAX, 8).0[0];
        let (queued, write) = (first.index, first.write);
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.index).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let first = heap.texture_slots_due(u64::MAX, 8).0[0];
        let (queued, write) = (first.index, first.write);
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(u64::MAX).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(u64::MAX).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(u64::MAX), [0, 63, 64, 130, 199]);
        assert_eq!(set.part::<2>(0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    #[test]
    fn spread_scan_visits_each_live_slot_in_its_original_part() {
        let set = Slots::new(201);
        let live: Vec<u32> = (0..201).filter(|slot| slot % 5 != 2).collect();
        for &slot in &live {
            set.put(slot);
        }
        for part in 0..16 {
            let expected: Vec<_> = live.iter().copied().filter(|slot| slot % 16 == part).collect();
            assert_eq!(set.part::<16>(part), expected);
        }
        assert!(set.part::<16>(16).is_empty());
        assert_eq!(set.take(), live);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.index).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_bits_handle_word_boundaries() {
        let mut bits = DynamicBits::new(200);
        // Take 0..63, leaving 63..200 free.
        bits.set_range(0, 63);
        // Run crossing word boundary 63..66 (3 slots).
        let at = bits.find_run(0, 3).unwrap();
        assert_eq!(at, 63);
        bits.set_range(at, 3);
        // Take 66..198, leaving 198..200 free (2 slots).
        bits.set_range(66, 132);
        assert_eq!(bits.find_run(66, 3), None);
        assert_eq!(bits.find_run(66, 2), Some(198));
        // Release 60..68 (8 slots) across word boundary and verify count.
        let freed = bits.clear_range(60, 68);
        assert_eq!(freed, 8);
        assert_eq!(bits.find_run(190, 8), Some(60));
        // Double-clear returns 0.
        assert_eq!(bits.clear_range(60, 68), 0);
    }

    #[test]
    fn list_view_mip_retry_upgrades_on_room_recovery_and_avoids_spin() {
        // 1. 非延迟条目：零回调，直接命中。
        let mut called = 0u32;
        assert_eq!(
            eval_list_view_mip_retry(false, true, 10, || {
                called += 1;
                (11, true)
            }),
            (true, false)
        );
        assert_eq!(called, 0);

        // 2. 空间仍不足：保留 `mip_deferred = true` 等待后续重试，不触发 `want_level`。
        assert_eq!(
            eval_list_view_mip_retry(true, false, 10, || {
                called += 1;
                (11, false)
            }),
            (true, true)
        );
        assert_eq!(called, 0);

        // 3. 空间恢复且 `want_level` 推进了纹理代计数：失效当前低 Mip 缓存条目，触发原位重建。
        assert_eq!(
            eval_list_view_mip_retry(true, true, 10, || {
                called += 1;
                (11, true)
            }),
            (false, false)
        );
        assert_eq!(called, 1);

        // 4. 空间恢复但未推进代数（如受 `over_cap` 上限约束）且空间仍为真：保持命中并清 `mip_deferred` 防止死循环重调。
        assert_eq!(
            eval_list_view_mip_retry(true, true, 10, || {
                called += 1;
                (10, true)
            }),
            (true, false)
        );
        assert_eq!(called, 2);

        // 5. 并发瞬间空间回落为假导致未升清：保留 `mip_deferred = true` 以便空间再次恢复时重试。
        assert_eq!(
            eval_list_view_mip_retry(true, true, 10, || {
                called += 1;
                (10, false)
            }),
            (true, true)
        );
        assert_eq!(called, 3);
    }

    #[test]
    fn note_buffer_changed_policy_stops_hbp_and_seen_ping_pong() {
        // 1. 标题新写（seen=false, from_hbp=false）：缓冲槽必入 changed，移除旧缓冲槽必入 changed，非缓冲未移除不入。
        assert!(should_mark_buffer_changed(true, true, false, false, false));
        assert!(should_mark_buffer_changed(true, false, false, false, false));
        assert!(should_mark_buffer_changed(false, false, true, false, false));
        assert!(!should_mark_buffer_changed(false, false, false, false, false));

        // 2. 绘制态镜像（seen=true, from_hbp=false）：已登记的缓冲槽不再反复自回灌；新发现的缓冲槽仍登记一次。
        assert!(!should_mark_buffer_changed(true, false, false, true, false));
        assert!(should_mark_buffer_changed(true, true, false, true, false));
        assert!(should_mark_buffer_changed(false, false, true, true, false));

        // 3. `heap_buffer_pass` 本轮处理（from_hbp=true）：无论缓冲槽还是死槽均绝不回灌下帧 `changed`。
        assert!(!should_mark_buffer_changed(true, true, false, true, true));
        assert!(!should_mark_buffer_changed(true, false, false, true, true));
        assert!(!should_mark_buffer_changed(false, false, true, true, true));
        assert!(!should_mark_buffer_changed(false, false, false, true, true));
    }

    #[test]
    fn note_buffer_inner_does_not_requeue_seen_or_hbp_dead_slots() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let mut desc = [0u32; 16];
        desc[0] = 61; // DXGI_FORMAT_R8_UNORM
        desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
        desc[5] = 16; // NumElements
        let buf_view = View::Placed(false, [1, 0, 0, 0, 64, 0, 1, 0x1_0001, 0, 1, 0, 0, 0, 0], desc);

        // 标题首次写入 -> 入 `buffers` 且入 `changed`。
        assert!(heap.note_buffer_inner(2, Some(&buf_view), false, false).is_empty());
        assert_eq!(heap.buffer_slots(), [2]);
        assert_eq!(heap.buffer_changes(), [2]);

        // `for_draw=true` 再次镜像已知缓冲槽 -> 留存 `buffers`，不回灌 `changed`。
        assert!(heap.note_buffer_inner(2, Some(&buf_view), true, false).is_empty());
        assert_eq!(heap.buffer_slots(), [2]);
        assert!(heap.buffer_changes().is_empty());

        // `hbp_work` 清理死槽（from_hbp=true）-> 移出 `buffers` 且绝不回灌 `changed`。
        assert!(heap.note_buffer_inner(2, None, true, true).is_empty());
        assert!(heap.buffer_slots().is_empty());
        assert!(heap.buffer_changes().is_empty());
    }

    #[test]
    fn list_views_cross_frame_prune_and_recording_guard() {
        // 1. 同帧绝对不再重复剪枝（即使 `len` 远超软上限），根治每帧上万次 `retain()` 空转风暴。
        assert!(!should_prune_list_views(5, 5, ListViews::PRUNE_SOFT_LIMIT + 5000));
        assert!(!should_prune_list_views(100, 100, ListViews::SLOTS as usize));

        // 2. 超软上限按 `PRUNE_SOFT_INTERVAL_FRAMES (2)` 节流；未超软上限按 `PRUNE_INTERVAL_FRAMES (16)` 节流。
        assert!(!should_prune_list_views(5, 4, ListViews::PRUNE_SOFT_LIMIT + 1));
        assert!(should_prune_list_views(6, 4, ListViews::PRUNE_SOFT_LIMIT + 1));
        assert!(!should_prune_list_views(15, 0, 1000));
        assert!(should_prune_list_views(16, 0, 1000));

        // 3. 120 帧内活跃保留，超过 120 帧判定过期。
        assert!(!list_view_expired(200, 80, ListViews::PRUNE_IDLE_FRAMES));
        assert!(list_view_expired(201, 80, ListViews::PRUNE_IDLE_FRAMES));

        // 4. 跨列表 `recording_id` 与跨帧 `tabled.frame` 隔离检查。
        let listed = Listed {
            kind: Some(victory_shader::native::ResourceType::Srv),
            texture: true,
            is_buffer: false,
            is_depth: false,
            cbv_direct: 0,
            cbv_size: 0,
            ready: (101, 7, 0, false),
            tabled: Some((50, 0x1000, 3, true)),
        };
        assert_ne!(listed.ready.0, 102);
        assert_ne!(listed.tabled.map(|t| t.0), Some(51));
    }

    #[test]
    fn list_views_prune_reclaims_dead_and_transient_cbvs_preserving_stable_and_same_frame() {
        let mk_entry = |words: [u32; 3],
                        at: u32,
                        kind: Option<victory_shader::native::ResourceType>,
                        cbv_direct: u8,
                        resolved: ResolvedTarget,
                        last_frame: u64| ListView {
            key: record_pack(words),
            at,
            twin: cbv_direct != 0,
            main_null_cbv: false,
            kept: None,
            epoch: ListViewEpoch::None,
            resolved,
            listed: Listed {
                kind,
                texture: cbv_direct == 0 && kind != Some(victory_shader::native::ResourceType::Cbv),
                is_buffer: cbv_direct != 0,
                is_depth: false,
                cbv_direct,
                cbv_size: 256,
                ready: (0, 0, 0, false),
                tabled: None,
            },
            mip_deferred: false,
            last_frame,
        };

        let frame = 500u64;
        let mut store = ListViewStore::default();
        let mut free_slots = Vec::new();
        let mut next_at = 0u32;
        let mut push_one = |k: [u32; 3],
                            kind: Option<victory_shader::native::ResourceType>,
                            cbv_direct: u8,
                            resolved: ResolvedTarget,
                            last_frame: u64| {
            let at = next_at;
            next_at += 2;
            store.insert(record_pack(k), mk_entry(k, at, kind, cbv_direct, resolved, last_frame));
            at
        };

        // 填充超过 `PRUNE_SOFT_LIMIT` 的稳定活跃条目（上一帧刚命中）以确保进入第二遍软上限收紧。
        let mut stable_keys = Vec::new();
        for i in 0..(ListViews::PRUNE_SOFT_LIMIT as u32 + 10) {
            let k = [VIEW_TAG, i + 1, 1];
            push_one(k, None, 0, ResolvedTarget::None, frame - 1);
            if i < 4 {
                stable_keys.push(k);
            }
        }
        // 死视图（即使当帧访问也必须回收）
        let dead_key = [VIEW_TAG, 90_001, 1];
        let dead_at = push_one(dead_key, None, 0, ResolvedTarget::None, frame);
        // 失活 Shadow 的缓冲条目（`Weak::strong_count() == 0`）
        let dead_buf_key = [VIEW_TAG, 90_002, 1];
        let dead_buf_at = push_one(
            dead_buf_key,
            None,
            0,
            ResolvedTarget::Buffer { shadow: std::sync::Weak::new(), address: 0x1000, len: 64 },
            frame,
        );
        // 强引用尚存但已 `invalidate()` 的 Shadow 必须立即淘汰；未失效的活 Shadow 必须保留。
        let live_shadow = crate::shadow::Shadow::unbacked(0x7000_0000, std::ptr::null_mut(), 4096, false);
        let live_buf_key = [VIEW_TAG, 90_008, 1];
        push_one(
            live_buf_key,
            None,
            0,
            ResolvedTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&live_shadow),
                address: 0x7000_0000,
                len: 64,
            },
            frame - 1,
        );
        let inv_shadow = crate::shadow::Shadow::unbacked(0x7001_0000, std::ptr::null_mut(), 4096, false);
        inv_shadow.invalidate();
        let inv_buf_key = [VIEW_TAG, 90_009, 1];
        let inv_buf_at = push_one(
            inv_buf_key,
            None,
            0,
            ResolvedTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&inv_shadow),
                address: 0x7001_0000,
                len: 64,
            },
            frame,
        );
        // 121 帧超期老条目
        let old_key = [VIEW_TAG, 90_003, 1];
        let old_at = push_one(old_key, None, 0, ResolvedTarget::None, frame - 121);
        // 17 帧非 CBV 闲置条目（超软上限紧缩回收）
        let tight_idle_key = [VIEW_TAG, 90_004, 1];
        let tight_idle_at = push_one(tight_idle_key, None, 0, ResolvedTarget::None, frame - 17);
        // 2 帧前的瞬态 CBV（软上限下优先回收）
        let cbv_tag_gen = (super::super::CONSTANT << super::super::KIND_SHIFT) | 1;
        let old_cbv_key = [VIEW_TAG, 90_005, cbv_tag_gen];
        let old_cbv_at = push_one(
            old_cbv_key,
            Some(victory_shader::native::ResourceType::Cbv),
            1,
            ResolvedTarget::None,
            frame - 2,
        );
        // 2 帧前的非 direct CBV（仅凭 `listed.kind == Some(Cbv)` 识别为瞬态 CBV）
        let old_listed_cbv_key = [VIEW_TAG, 90_010, 1];
        let old_listed_cbv_at = push_one(
            old_listed_cbv_key,
            Some(victory_shader::native::ResourceType::Cbv),
            0,
            ResolvedTarget::None,
            frame - 2,
        );
        // 1 帧前的活跃 CBV（保留）
        let recent_cbv_key = [VIEW_TAG, 90_006, cbv_tag_gen];
        push_one(
            recent_cbv_key,
            Some(victory_shader::native::ResourceType::Cbv),
            1,
            ResolvedTarget::None,
            frame - 1,
        );
        // 当帧瞬态 CBV（绝对不淘汰）
        let same_frame_cbv_key = [VIEW_TAG, 90_007, cbv_tag_gen];
        push_one(
            same_frame_cbv_key,
            Some(victory_shader::native::ResourceType::Cbv),
            1,
            ResolvedTarget::None,
            frame,
        );

        prune_list_view_store(&mut store, &mut free_slots, frame, |k| k != dead_key);

        assert!(!store.contains_key(&dead_key));
        assert!(!store.contains_key(&dead_buf_key));
        assert!(!store.contains_key(&inv_buf_key));
        assert!(!store.contains_key(&old_key));
        assert!(!store.contains_key(&tight_idle_key));
        assert!(!store.contains_key(&old_cbv_key));
        assert!(!store.contains_key(&old_listed_cbv_key));
        for at in [
            dead_at,
            dead_buf_at,
            inv_buf_at,
            old_at,
            tight_idle_at,
            old_cbv_at,
            old_listed_cbv_at,
        ] {
            assert!(free_slots.contains(&at), "evicted slot {at} must return to free_slots");
            assert!(store.slots[(at >> 1) as usize].is_none(), "evicted slot {at} must be cleared");
        }
        // 活跃稳定条目、未失效活缓冲、1 帧前 CBV 与当帧条目全部保留。
        for k in stable_keys {
            assert!(store.contains_key(&k));
        }
        assert!(store.contains_key(&live_buf_key));
        assert!(store.contains_key(&recent_cbv_key));
        assert!(store.contains_key(&same_frame_cbv_key));
    }

    #[test]
    fn list_views_recover_when_full_prunes_before_clearing() {
        let mk_entry = |words: [u32; 3], at: u32, cbv_direct: u8, last_frame: u64| ListView {
            key: record_pack(words),
            at,
            twin: cbv_direct != 0,
            main_null_cbv: false,
            kept: None,
            epoch: ListViewEpoch::None,
            resolved: ResolvedTarget::None,
            listed: Listed {
                kind: None,
                texture: cbv_direct == 0,
                is_buffer: cbv_direct != 0,
                is_depth: false,
                cbv_direct,
                cbv_size: 256,
                ready: (0, 0, 0, false),
                tabled: None,
            },
            mip_deferred: false,
            last_frame,
        };

        // 场景 A：槽位耗尽但存在可回收的死视图/瞬态 CBV -> 优先剪枝复用 `free_slots`，不整清稳定缓存。
        let frame = 600u64;
        let mut store = ListViewStore::default();
        let mut free_slots = Vec::new();
        let mut next_slot = ListViews::SLOTS;
        let mut last_prune = 590u64;
        let stable_key = [VIEW_TAG, 1, 1];
        let dead_key = [VIEW_TAG, 2, 1];
        store.insert(record_pack(stable_key), mk_entry(stable_key, 0, 0, frame - 1));
        store.insert(record_pack(dead_key), mk_entry(dead_key, 2, 0, frame - 1));

        let reused = recover_list_views_when_full(
            &mut store,
            &mut free_slots,
            &mut next_slot,
            &mut last_prune,
            frame,
            |k| k != dead_key,
        );
        assert!(reused, "should recover slots via pruning instead of clearing stable cache");
        assert_eq!(free_slots, [2]);
        assert!(store.contains_key(&stable_key));
        assert!(store.slots[1].is_none());
        assert_eq!(next_slot, ListViews::SLOTS);
        assert_eq!(last_prune, frame);

        // 场景 B：全部为当帧活跃有效条目，剪枝无法释放空槽 -> 安全兜底整表清零归位。
        free_slots.clear();
        store.clear();
        store.insert(record_pack(stable_key), mk_entry(stable_key, 0, 0, frame));
        let reused_full = recover_list_views_when_full(
            &mut store,
            &mut free_slots,
            &mut next_slot,
            &mut last_prune,
            frame,
            |_| true,
        );
        assert!(!reused_full);
        assert!(store.is_empty());
        assert!(store.slots.is_empty());
        assert!(free_slots.is_empty());
        assert_eq!(next_slot, 0);
        assert_eq!(last_prune, frame);
    }

    #[test]
    fn list_view_store_bidirectional_consistency_and_o1_update() {
        let mk = |words: [u32; 3], at: u32, ready_rec: u64| ListView {
            key: record_pack(words),
            at,
            twin: false,
            main_null_cbv: false,
            kept: None,
            epoch: ListViewEpoch::None,
            resolved: ResolvedTarget::None,
            listed: Listed {
                kind: Some(victory_shader::native::ResourceType::Srv),
                texture: true,
                is_buffer: false,
                is_depth: false,
                cbv_direct: 0,
                cbv_size: 0,
                ready: (ready_rec, 1, 0, false),
                tabled: None,
            },
            mip_deferred: false,
            last_frame: 10,
        };
        let mut store = ListViewStore::default();
        let k1 = [VIEW_TAG, 11, 1];
        let k2 = [VIEW_TAG, 22, 1];
        let idx1 = store.insert(record_pack(k1), mk(k1, 4, 1));
        let idx2 = store.insert(record_pack(k2), mk(k2, 8, 2));
        assert_eq!((idx1, idx2), (2, 4));
        assert_eq!(store.len(), 2);

        // O(1) 直索查询与回写。
        let mut updated = store.get_at(idx1, record_pack(k1)).expect("k1 hit").listed;
        updated.ready = (99, 7, 0x2000, true);
        store.update_listed_at(idx1, record_pack(k1), updated);
        assert_eq!(store.get(record_pack(k1)).unwrap().1.listed.ready, (99, 7, 0x2000, true));

        // 槽位被复用于新键后，旧 `slot_idx` 传给 `get_at` / `update_listed_at` 必须校验键不串项。
        let k3 = [VIEW_TAG, 33, 1];
        let removed = store.remove(record_pack(k1)).expect("remove k1");
        assert_eq!(removed.at, 4);
        assert!(store.slots[idx1 as usize].is_none());
        let idx3 = store.insert(record_pack(k3), mk(k3, 4, 3));
        assert_eq!(idx3, idx1);
        assert!(store.get_at(idx1, record_pack(k1)).is_none());
        assert_eq!(store.get_at(idx1, record_pack(k3)).unwrap().listed.ready.0, 3);

        // 同键迁移到新槽位时，旧槽同步清空不残留。
        let idx2_new = store.insert(record_pack(k2), mk(k2, 12, 4));
        assert_eq!(idx2_new, 6);
        assert!(store.slots[idx2 as usize].is_none());
        // 用陈旧 `idx2` 更新 `k2` 仍能回退索引命中新槽位。
        let mut u2 = store.get(record_pack(k2)).unwrap().1.listed;
        u2.ready.0 = 44;
        store.update_listed_at(idx2, record_pack(k2), u2);
        assert_eq!(store.get_at(idx2_new, record_pack(k2)).unwrap().listed.ready.0, 44);

        // 非空槽位直接插入另一键时，旧键从索引同步摘除维持严格双射。
        let k4 = [VIEW_TAG, 44, 1];
        store.insert(record_pack(k4), mk(k4, 12, 5));
        assert!(!store.contains_key(&k2));
        assert_eq!(store.get_at(idx2_new, record_pack(k4)).unwrap().listed.ready.0, 5);
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn cbv_shadow_cache_validates_chunk_epochs_invalidation_and_eviction() {
        let mut cache = CbvShadowCache::default();
        let base = 0x7D00_0000_0000u64;
        let len = 8u64 << 20; // 跨 2 个 4 MiB 分片
        let sh = crate::shadow::Shadow::unbacked(base, std::ptr::null_mut(), len, false);
        let ep_a = (0u64, 10, 20);

        // 1. 同 4 MiB 分片内命中；跨 4 MiB 分片边界（`+4 MiB - 64` 跨 256 B）与不同分片地址均安全未命中。
        cache.insert_entry(base + 0x100, 256, ep_a, &sh);
        let hit = cache.lookup_cached(base + 0x2000, 512, ep_a).expect("same chunk hit");
        assert!(std::sync::Arc::ptr_eq(&hit, &sh));
        assert!(cache.lookup_cached(base + (4 << 20) - 64, 256, ep_a).is_none());
        assert!(cache.lookup_cached(base + (4 << 20) + 0x100, 256, ep_a).is_none());

        // 2. 分片 `buffer_epochs` 变化立即失效。
        assert!(cache.lookup_cached(base + 0x2000, 512, (0, 11, 20)).is_none());
        assert!(cache.lookup_cached(base + 0x2000, 512, (0, 10, 21)).is_none());

        // 3. `Shadow::invalidate()` 与死 `Weak`（模拟释放）均立即拒绝复用。
        sh.invalidate();
        assert!(cache.lookup_cached(base + 0x2000, 512, ep_a).is_none());
        let sh2_addr = base + (16 << 20);
        let sh2 = crate::shadow::Shadow::unbacked(sh2_addr, std::ptr::null_mut(), 1 << 20, false);
        cache.insert_entry(sh2_addr, 256, ep_a, &sh2);
        assert!(cache.lookup_cached(sh2_addr + 64, 256, ep_a).is_some());
        // `Shadow::unbacked` 故意 `mem::forget` 一份强引用避免假空句柄触发 `Shadow::drop`，
        // 直接置空该槽 `Weak` 检验 `Weak::upgrade() == None` 拒绝复用路径。
        let sh2_entry = cache
            .entries
            .iter_mut()
            .find(|e| e.start == sh2_addr)
            .expect("sh2 slot must exist");
        sh2_entry.shadow = std::sync::Weak::new();
        assert!(cache.lookup_cached(sh2_addr + 64, 256, ep_a).is_none());

        // 4. 超过 16 槽环形覆盖与 `clear()` 完整清零。
        let mut live = Vec::new();
        for i in 0..18u64 {
            let a = base + ((32 + i * 8) << 20);
            let s = crate::shadow::Shadow::unbacked(a, std::ptr::null_mut(), 1 << 20, false);
            cache.insert_entry(a, 256, ep_a, &s);
            live.push((a, s));
        }
        assert!(cache.lookup_cached(live[17].0, 256, ep_a).is_some());
        assert!(cache.lookup_cached(live[0].0, 256, ep_a).is_none());
        cache.clear();
        assert!(cache.lookup_cached(live[17].0, 256, ep_a).is_none());
    }

    #[test]
    fn fill_null_block_size_clamps_small_heaps_and_zero() {
        assert_eq!(fill_null_block_size(0), 0);
        assert_eq!(fill_null_block_size(1), 1);
        assert_eq!(fill_null_block_size(2048), 2048);
        assert_eq!(fill_null_block_size(65_535), 65_535);
        assert_eq!(fill_null_block_size(65_536), 65_536);
        assert_eq!(fill_null_block_size(131_072), 65_536);
    }

    #[test]
    fn record_pack_bijection_and_cbv_ring_rollover_flush_safety() {
        // 1. `record_pack` / `record_unpack` 双射覆盖普通条目、`CONSTANT` 与 `PLACED` 标志位。
        for words in [
            [VIEW_TAG, 0, 1],
            [VIEW_TAG, u32::MAX, (super::super::CONSTANT << super::super::KIND_SHIFT) | 0x1234],
            [VIEW_TAG, 0xABCD_EF01, (super::super::PLACED << super::super::KIND_SHIFT) | 0x3FFF_FFFF],
        ] {
            let packed = record_pack(words);
            assert_eq!(record_unpack(packed), words);
        }

        // 2. 找 3 个落入同一 2-way 组的键，验证同批覆写保护（`needs_flush`）与非本批路优先淘汰。
        let k0 = record_pack([VIEW_TAG, 100, (super::super::CONSTANT << super::super::KIND_SHIFT) | 1]);
        let target_set = cbv_ring_set(k0);
        let mut same_set = vec![k0];
        for i in 101u32..50_000 {
            let cand = record_pack([VIEW_TAG, i, (super::super::CONSTANT << super::super::KIND_SHIFT) | 1]);
            if cbv_ring_set(cand) == target_set {
                same_set.push(cand);
                if same_set.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(same_set.len(), 4);

        let mut ring = CbvRing::new(ListViews::SLOTS);
        let mk_ring = |key: u64, at: u32, last_batch: u64, last_frame: u64| CbvRingEntry {
            key,
            at,
            occupied: true,
            main_null_cbv: false,
            kept: None,
            epoch: ListViewEpoch::None,
            resolved: ResolvedTarget::None,
            listed: Listed {
                kind: Some(victory_shader::native::ResourceType::Cbv),
                texture: false,
                is_buffer: true,
                is_depth: false,
                cbv_direct: 1,
                cbv_size: 256,
                ready: (0, 0, 0, false),
                tabled: None,
            },
            last_batch,
            last_frame,
        };

        // 空组两路依次分配无需刷批。
        let (idx0, flush0) = ring.pick_victim(same_set[0], 10);
        assert!(!flush0);
        let at0 = ring.slot_at(idx0);
        assert!(at0 >= ListViews::SLOTS && at0 + 2 <= ListViews::TOTAL_SLOTS);
        ring.write(idx0, mk_ring(same_set[0], at0, 10, 100));

        let (idx1, flush1) = ring.pick_victim(same_set[1], 10);
        assert!(!flush1 && idx1 != idx0);
        let at1 = ring.slot_at(idx1);
        ring.write(idx1, mk_ring(same_set[1], at1, 10, 100));

        // 同批（batch 10）第 3 个同组键：两路均在未刷批次中，必须触发 `needs_flush = true` 保护未刷源槽。
        let (idx2, flush2) = ring.pick_victim(same_set[2], 10);
        assert!(flush2, "evicting a way used in the same unflushed batch must request flush");
        let at2 = ring.slot_at(idx2);
        ring.write(idx2, mk_ring(same_set[2], at2, 11, 100));

        // 批次推进至 11 后，另一路（仍停在 batch 10）优先被淘汰且 `needs_flush == false`（零多余刷批）。
        let (idx3, flush3) = ring.pick_victim(same_set[3], 11);
        assert!(!flush3, "non-busy way from earlier batch must be evicted without flush");
        assert_ne!(idx3, idx2);
        let at3 = ring.slot_at(idx3);
        ring.write(idx3, mk_ring(same_set[3], at3, 11, 100));

        // O(1) `update_listed_at` 精确回写；`prune_stale` 清理超 16 帧闲置项。
        let mut u = ring.find(same_set[2]).expect("k2 present").listed;
        u.ready = (77, 88, 99, false);
        ring.update_listed_at(idx2, same_set[2], u);
        assert_eq!(ring.find(same_set[2]).unwrap().listed.ready, (77, 88, 99, false));

        ring.prune_stale(100 + ListViews::PRUNE_TIGHT_IDLE_FRAMES + 1);
        assert!(ring.find(same_set[2]).is_none());
        assert!(ring.find(same_set[3]).is_none());
    }

    #[test]
    fn copy_batch_deferred_free_reclaims_only_after_flush_and_on_drop() {
        // 1. `ListView` 瘦身护栏：移除内嵌 124 B `View` 后结构体体积应远小于原 ~288 B。
        assert!(
            std::mem::size_of::<ListView>() <= 192,
            "ListView grew unexpectedly to {} B",
            std::mem::size_of::<ListView>()
        );

        // 2. 失效旧槽暂存 `deferred_free`：未刷批前绝不进入 `free_slots`，防止同表新槽提前覆写待拷源槽。
        let mut free_slots = vec![4u32];
        let next_slot = 12u32;
        let mut batch = CopyBatch::new();
        batch.defer_free(2);
        batch.defer_free(6);
        assert_eq!(free_slots, [4]);
        assert!(!free_slots.contains(&2));
        assert!(!free_slots.contains(&6));

        // 模拟表内新槽分配只能取 `free_slots` 中的 `4`，不会碰到未刷的 `2`/`6`。
        let allocated = free_slots.pop().unwrap();
        assert_eq!(allocated, 4);
        assert!(free_slots.is_empty());

        // 3. 刷批完成后统一归还 `free_slots`，并过滤 `>= next_slot`（整清复位后）的越界旧槽。
        batch.defer_free(16); // `>= next_slot (12)` 必须被过滤
        reclaim_deferred_slots(&mut batch.deferred_free, &mut free_slots, next_slot);
        assert!(batch.deferred_free.is_empty());
        assert_eq!(free_slots, [2, 6]);

        // 4. 未调 `flush_copy_batch` 即早退/异常析构时，`Drop for CopyBatch` 自动安全归还槽位不泄漏且不触发 RefCell 重入 panic。
        LIST_VIEWS_DEFERRED_SPILL.with(|s| s.borrow_mut().clear());
        LIST_VIEWS_SPILL_NONEMPTY.with(|f| f.set(false));
        LIST_VIEWS.with(|cell| {
            let _borrowed = cell.borrow_mut();
            let mut dropped_batch = CopyBatch::new();
            dropped_batch.defer_free(8);
            dropped_batch.defer_free(10);
        });
        assert!(LIST_VIEWS_SPILL_NONEMPTY.with(std::cell::Cell::get));
        let spilled = LIST_VIEWS_DEFERRED_SPILL.with(|s| std::mem::take(&mut *s.borrow_mut()));
        LIST_VIEWS_SPILL_NONEMPTY.with(|f| f.set(false));
        assert_eq!(spilled, [8, 10], "Drop for CopyBatch must reclaim deferred slots without leaking");
    }

    #[test]
    fn slots_put_new_reports_only_first_insertion() {
        let set = Slots::new(128);
        assert!(set.put_new(7));
        assert!(!set.put_new(7));
        assert!(set.remove(7));
        assert!(set.put_new(7));
    }

    #[test]
    fn dynamic_prefer_reuses_released_slab_and_falls_back_cleanly() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic_prefer(128, None).unwrap();
        let b = heap.dynamic_prefer(128, None).unwrap();
        assert_eq!((a, b), (4, 132));
        // 释放 `a` 后再次以 `Some(a)` 亲和请求应直接命中原槽位 `a`（即使全局 cursor 已在 `260`）。
        heap.release(a, 128);
        assert_eq!(heap.dynamic_prefer(128, Some(a)), Some(a));
        // `a` 被占时以 `Some(a)` 亲和请求无缝回退空闲区间，绝不失败。
        let c = heap.dynamic_prefer(128, Some(a)).unwrap();
        assert_ne!(c, a);
        assert_ne!(c, b);
    }

    #[test]
    fn null_kind_tracks_real_views_skips_same_static_null_and_recopies_different_kind() {
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        // 初始 `fill_null` 完成后，全部非采样器标题槽均处于 `NULL_TEX2D_SRV (1)`。
        assert_eq!(heap.null_kind_of(0), NULL_TEX2D_SRV);
        assert_eq!(heap.null_kind_of(15), NULL_TEX2D_SRV);

        // `StaticNulls` 四种预烘焙空视图（含 `null_cbv`）均存在且句柄互异。
        let h_tex = static_null_tex2d_srv().expect("static tex2d srv");
        let h_buf = static_null_buffer_srv().expect("static buffer srv");
        let h_uav = static_null_buffer_uav().expect("static buffer uav");
        let h_cbv = static_null_cbv().expect("static null cbv");
        assert_ne!(h_tex.ptr, h_buf.ptr);
        assert_ne!(h_tex.ptr, h_uav.ptr);
        assert_ne!(h_tex.ptr, h_cbv.ptr);
        assert_ne!(h_buf.ptr, h_uav.ptr);
        assert_ne!(h_buf.ptr, h_cbv.ptr);
        assert_ne!(h_uav.ptr, h_cbv.ptr);

        // 校验 direct CBV 主槽 256B 对齐判定与静态空 CBV 跳检不变量：
        // - 非 256B 对齐或尾部不足 256B -> `cbv_size == 0`，存在 `static_null_cbv` 时跳过 `CreateConstantBufferView`；
        // - 256B 对齐且尾部 >= 256B -> `cbv_size > 0`，必须保留真实 CBV 创建以兼容混合源 PHI 回退读。
        assert_eq!(direct_cbv_main_size(0x1000_0010, 0x10, 4096, 256), 0);
        assert_eq!(direct_cbv_main_size(0x1000_0100, 0x100, 0x180, 256), 0);
        assert_eq!(direct_cbv_main_size(0x1000_0100, 0x100, 4096, 64), 256);
        assert_eq!(direct_cbv_main_size(0x1000_0000, 0, 4096, 512), 512);
        assert_eq!(direct_cbv_main_size(0x1000_0000, 0, 1u64 << 32, 512), 512);
        assert!(!should_create_listed_main_cbv(0, true));
        assert!(should_create_listed_main_cbv(0, false));
        assert!(should_create_listed_main_cbv(256, true));
        assert!(should_create_listed_main_cbv(256, false));

        // 构造真实可读客体内存用于 `for_draw=true` 真实缓冲视图物化。
        let mut backing = vec![0x5Au8; 4096];
        let backing_addr = backing.as_mut_ptr() as u64;
        let make_placed_buf = |uav: bool, addr: u64, elems: u32| {
            let mut desc = [0u32; 16];
            desc[0] = 42; // R32_UINT
            desc[1] = 1; // BUFFER
            desc[5] = elems;
            desc[6] = elems;
            desc[7] = 4;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(uav, [1, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 0, 0, 0], desc)
        };
        let buf_srv_a = make_placed_buf(false, backing_addr, 64);
        let buf_srv_b = make_placed_buf(false, backing_addr + 256, 32);
        let buf_uav_a = make_placed_buf(true, backing_addr, 64);
        let tex_2d = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 0, 1, 0, 0, 0, 0], [0; 16]);
        let tex_uav = View::Placed(true, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 0, 1, 0, 0, 0, 0], [0; 16]);

        assert_eq!(classify_static_null(&buf_srv_a), Some(NULL_BUFFER_SRV));
        assert_eq!(classify_static_null(&buf_uav_a), Some(NULL_BUFFER_UAV));
        assert_eq!(classify_static_null(&View::Shader(0, None)), Some(NULL_TEX2D_SRV));
        assert_eq!(classify_static_null(&tex_2d), None);
        assert_eq!(classify_static_null(&tex_uav), None);
        assert_eq!(classify_static_null(&View::Constant(backing_addr, 256)), None);

        let mut records = [[0u32; 8]; 16];
        let slot = 3u32;
        let handle = records[slot as usize].as_mut_ptr() as u64;

        // 1) 初始态 `NULL_TEX2D_SRV(1)` 写入延迟缓冲 SRV -> 切为 `NULL_BUFFER_SRV(2)`，入 `CopyBatch` 1 条。
        crate::descriptor::record(handle, buf_srv_a.clone());
        {
            let _held = heap.made.lock(slot);
            let mut batch = CopyBatch::new();
            let mut fq = Vec::new();
            let (v, _) = heap.mirror_slot_locked(slot, handle, false, Some(&mut batch), &mut fq, None);
            assert!(v.is_some());
            assert_eq!(batch.main_len, 1, "transition 1 -> 2 must copy");
            batch.flush(&heap);
        }
        assert!(!heap.made(slot));
        assert_eq!(heap.null_kind_of(slot), NULL_BUFFER_SRV);

        // 2) 同槽再写另一条延迟缓冲 SRV（`shown == 0 && null_kind == 2`）-> 零 COM 跳过（`batch.main_len == 0`）。
        crate::descriptor::record(handle, buf_srv_b);
        {
            let _held = heap.made.lock(slot);
            let mut batch = CopyBatch::new();
            let mut fq = Vec::new();
            let (v, _) = heap.mirror_slot_locked(slot, handle, false, Some(&mut batch), &mut fq, None);
            assert!(v.is_some());
            assert_eq!(batch.main_len, 0, "same static null kind must skip COM copy");
            assert_eq!(batch.twin_len, 0);
        }
        assert_eq!(heap.null_kind_of(slot), NULL_BUFFER_SRV);

        // 3) 切换为不同类静态空（缓冲 UAV）-> 必须重拷贝并切换至 `NULL_BUFFER_UAV(3)`。
        crate::descriptor::record(handle, buf_uav_a.clone());
        {
            let _held = heap.made.lock(slot);
            let mut batch = CopyBatch::new();
            let mut fq = Vec::new();
            let (v, _) = heap.mirror_slot_locked(slot, handle, false, Some(&mut batch), &mut fq, None);
            assert!(v.is_some());
            assert_eq!(batch.main_len, 1, "different static null kind 2 -> 3 must re-copy");
            batch.flush(&heap);
        }
        assert_eq!(heap.null_kind_of(slot), NULL_BUFFER_UAV);

        // 4) `for_draw=true` 物化真实缓冲视图 -> `made(slot) == true` 且 `null_kind` 必须清 0。
        crate::descriptor::record(handle, buf_srv_a);
        assert!(heap.mirror(slot, handle, true).is_some());
        assert!(heap.made(slot));
        assert_eq!(heap.null_kind_of(slot), NULL_NONE);

        // 5) 真实视图槽被覆盖为延迟缓冲 UAV（`shown != 0 && null_kind == 0`）-> 绝不误跳，回落 `NULL_BUFFER_UAV(3)`。
        crate::descriptor::record(handle, buf_uav_a);
        {
            let _held = heap.made.lock(slot);
            let mut batch = CopyBatch::new();
            let mut fq = Vec::new();
            let (v, _) = heap.mirror_slot_locked(slot, handle, false, Some(&mut batch), &mut fq, None);
            assert!(v.is_some());
            assert_eq!(batch.main_len, 1, "live real view slot must never be skipped");
            batch.flush(&heap);
        }
        assert!(!heap.made(slot));
        assert_eq!(heap.null_kind_of(slot), NULL_BUFFER_UAV);

        // 6) 再写一次真实视图后清成死记录 -> 归回 `NULL_TEX2D_SRV(1)`。
        let buf_srv_c = make_placed_buf(false, backing_addr, 32);
        crate::descriptor::record(handle, buf_srv_c);
        assert!(heap.mirror(slot, handle, true).is_some());
        assert_eq!(heap.null_kind_of(slot), NULL_NONE);
        // SAFETY: `handle` 指向 `records[slot]` 有效对齐内存。
        unsafe { (handle as *mut [u32; 3]).write_unaligned([0; 3]) };
        assert!(heap.mirror(slot, handle, false).is_none());
        assert!(!heap.made(slot));
        assert_eq!(heap.null_kind_of(slot), NULL_TEX2D_SRV);
    }

    #[test]
    fn mirror_chunk_batches_32_slots_and_preserves_null_kind_and_clears() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let mut backing = vec![0x33u8; 4096];
        let backing_addr = backing.as_mut_ptr() as u64;
        let make_placed_buf = |uav: bool, off: u64| {
            let addr = backing_addr + off;
            let mut desc = [0u32; 16];
            desc[0] = 42;
            desc[1] = 1;
            desc[5] = 16;
            desc[6] = 16;
            desc[7] = 4;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(uav, [1, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 0, 0, 0], desc)
        };

        let mut records = [[0u32; 8]; 40];
        let base = records.as_mut_ptr() as u64;
        const STEP: u64 = 32;

        // 预物化 0..8 槽为真实视图，随后清空为死记录测试批清理。
        for i in 0..8u32 {
            let h = base + u64::from(i) * STEP;
            crate::descriptor::record(h, make_placed_buf(false, u64::from(i) * 64));
            assert!(heap.mirror(i, h, true).is_some());
            assert_eq!(heap.null_kind_of(i), NULL_NONE);
            // SAFETY: `h` 指向 `records[i]` 有效内存。
            unsafe { (h as *mut [u32; 3]).write_unaligned([0; 3]) };
        }
        // 8..20 槽写延迟缓冲 SRV，20..32 槽写延迟缓冲 UAV。
        for i in 8..20u32 {
            crate::descriptor::record(base + u64::from(i) * STEP, make_placed_buf(false, u64::from(i) * 64));
        }
        for i in 20..32u32 {
            crate::descriptor::record(base + u64::from(i) * STEP, make_placed_buf(true, u64::from(i) * 64));
        }

        // 故意传入乱序 + 重复槽号验证去重排序与批刷安全性。
        let mut indices: Vec<u32> = (0..32u32).rev().collect();
        indices.push(10);
        indices.push(25);
        heap.mirror_chunk(&indices, base, STEP);

        for i in 0..8u32 {
            assert!(!heap.made(i));
            assert_eq!(heap.null_kind_of(i), NULL_TEX2D_SRV);
        }
        for i in 8..20u32 {
            assert!(!heap.made(i));
            assert_eq!(heap.null_kind_of(i), NULL_BUFFER_SRV);
        }
        for i in 20..32u32 {
            assert!(!heap.made(i));
            assert_eq!(heap.null_kind_of(i), NULL_BUFFER_UAV);
        }
        let buf_slots = heap.buffer_slots();
        for i in 8..32u32 {
            assert!(buf_slots.contains(&i), "buffer slot {i} should be registered");
        }

        // 第二遍在相同记录上执行 `mirror_chunk` 全部零故障保持原态。
        heap.mirror_chunk(&indices, base, STEP);
        for i in 8..20u32 {
            assert_eq!(heap.null_kind_of(i), NULL_BUFFER_SRV);
        }
        for i in 20..32u32 {
            assert_eq!(heap.null_kind_of(i), NULL_BUFFER_UAV);
        }
    }

    #[test]
    fn hbp_micro_batch_split_and_tls_buffer_cache_bounds_invalidation() {
        // 1. 微批切分验证：64 槽严格拆成 8 批 × <= `HBP_LOCK_BATCH (8)` 槽，覆盖完整无重叠。
        let collect_chunks = |mut n: usize| {
            let mut out = Vec::new();
            while n > 0 {
                let take = hbp_chunk_len(n);
                assert!(take > 0 && take <= HBP_LOCK_BATCH);
                out.push(take);
                n -= take;
            }
            out
        };
        assert!(collect_chunks(0).is_empty());
        assert_eq!(collect_chunks(5), vec![5]);
        assert_eq!(collect_chunks(8), vec![8]);
        assert_eq!(collect_chunks(19), vec![8, 8, 3]);
        assert_eq!(collect_chunks(64), vec![8; 8]);

        // 2. 有界 4-way `HbpBufCache`：固定容量 2048（512 sets × 4 ways）、零强引用保活（不钉死 `Shadow`）、
        //    支持一级精确 `words` 与二级语义键复用，精准校验 `is_view_live`/分片代数/`is_invalidated`/`twins_built`/`reclaim_gen`。
        let mut cache = HbpBufCache::new();
        assert_eq!(cache.entries.len(), HbpBufCache::CAP);
        assert_eq!(HbpBufCache::CAP, 2048);
        assert_eq!(HbpBufCache::SETS, 512);
        assert_eq!(HbpBufCache::WAYS, 4);

        let addr_a = 0x7C10_0000_0000u64;
        let addr_b = 0x7C10_0400_0000u64;
        let sh_a = crate::shadow::Shadow::unbacked(addr_a, std::ptr::null_mut(), 0x1_0000, false);
        let sh_b = crate::shadow::Shadow::unbacked(addr_b, std::ptr::null_mut(), 0x1_0000, false);
        let words_a = [VIEW_TAG, 1001, 1];
        let words_b = [VIEW_TAG, 1002, 1];
        let pinned_none = [0u64; HbpBufCache::CAP / 64];
        let idx_a = cache.pick_victim(words_a, &pinned_none).expect("slot a");
        let sem_a = HbpSemanticKey {
            shadow_ptr: std::sync::Arc::as_ptr(&sh_a) as usize,
            offset_bytes: 64,
            byte_len: 256,
            fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
            stride: 0,
            raw: true,
            is_uav: true,
        };

        let strong_before = std::sync::Arc::strong_count(&sh_a);
        let ep_a = crate::shadow::buffer_epochs(addr_a);
        cache.store(
            idx_a,
            HbpBufCacheEntry {
                words: words_a,
                sem_key: sem_a,
                sem_valid: true,
                has_twin: true,
                twins_built: true,
                is_uav: true,
                lookup_addr: addr_a,
                buf_epochs: ep_a,
                shadow: std::sync::Arc::downgrade(&sh_a),
                address: addr_a + 64,
                len: 256,
            },
        );
        // 仅存 `Weak<Shadow>`，绝不增加强引用计数。
        assert_eq!(std::sync::Arc::strong_count(&sh_a), strong_before);

        // 一级精确 `words` 命中返回精确升级后的 `Arc<Shadow>` 与元数据。
        let (hit_idx, has_twin, (got_sh, got_addr, got_len), is_uav) = cache
            .lookup(words_a, true, |_| true)
            .expect("live cached buffer must hit");
        assert_eq!(hit_idx, idx_a);
        assert!(has_twin);
        assert!(std::sync::Arc::ptr_eq(&got_sh, &sh_a));
        assert_eq!((got_addr, got_len, is_uav), (addr_a + 64, 256, true));
        drop(got_sh);

        // 二级语义键命中：不同 `words` 但相同语义参数时直接复用同一 `HbpStage` 槽；
        // `!is_live`、不同 `Arc<Shadow>` 或 `buffer_epochs` 失配时严格拒绝防 ABA。
        let words_a_alias = [VIEW_TAG, 9999, 7];
        assert!(cache.lookup(words_a_alias, true, |_| true).is_none());
        assert_eq!(
            cache.lookup_semantic(sem_a, &sh_a, words_a_alias, addr_a, ep_a, true, |_| true),
            Some((idx_a, true))
        );
        assert!(
            cache
                .lookup_semantic(sem_a, &sh_a, words_a_alias, addr_a, ep_a, true, |_| false)
                .is_none()
        );
        assert!(
            cache
                .lookup_semantic(sem_a, &sh_b, words_a_alias, addr_a, ep_a, true, |_| true)
                .is_none()
        );
        assert!(
            cache
                .lookup_semantic(
                    sem_a,
                    &sh_a,
                    words_a_alias,
                    addr_a,
                    (ep_a.0.wrapping_add(1), ep_a.1, ep_a.2),
                    true,
                    |_| true,
                )
                .is_none()
        );

        // `!is_live` 立即未命中。
        assert!(cache.lookup(words_a, true, |_| false).is_none());

        // `Shadow::invalidate()` 立即精准失效，一级与二级均绝不返回已拆除缓冲。
        sh_a.invalidate();
        assert!(cache.lookup(words_a, true, |_| true).is_none());
        assert!(
            cache
                .lookup_semantic(sem_a, &sh_a, words_a_alias, addr_a, ep_a, true, |_| true)
                .is_none()
        );

        // 4-way 组相联校验：同一 set 内 4 个碰撞键可并存命中；全部被钉住时 `pick_victim` 返回 `None`。
        let target_set = hbp_words_set(words_b);
        let mut same_set_words = vec![words_b];
        for cand_i in 1003..10_000u32 {
            let w = [VIEW_TAG, cand_i, 1];
            if hbp_words_set(w) == target_set {
                same_set_words.push(w);
                if same_set_words.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(same_set_words.len(), 4);
        let mut pinned_set = [0u64; HbpBufCache::CAP / 64];
        let ep_b = crate::shadow::buffer_epochs(addr_b);
        for (way_i, &w) in same_set_words.iter().enumerate() {
            let slot = cache.pick_victim(w, &pinned_set).expect("free way in 4-way set");
            pinned_set[slot >> 6] |= 1u64 << (slot & 63);
            cache.store(
                slot,
                HbpBufCacheEntry {
                    words: w,
                    sem_key: HbpSemanticKey {
                        shadow_ptr: std::sync::Arc::as_ptr(&sh_b) as usize,
                        offset_bytes: (way_i as u64) * 512,
                        byte_len: 512,
                        fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                        stride: 0,
                        raw: true,
                        is_uav: false,
                    },
                    sem_valid: true,
                    has_twin: way_i != 0,
                    twins_built: way_i != 0,
                    is_uav: false,
                    lookup_addr: addr_b,
                    buf_epochs: ep_b,
                    shadow: std::sync::Arc::downgrade(&sh_b),
                    address: addr_b + (way_i as u64) * 512,
                    len: 512,
                },
            );
        }
        // 4 路全部钉住时再请求同组新槽返回 `None`，绝不覆写本批待拷槽位。
        assert!(cache.pick_victim([VIEW_TAG, same_set_words[0][1], 1], &pinned_set).is_none());
        // 4 路同时命中；第 0 路未构造 twin，在 `need_twins == true` 拒绝、`false` 允许。
        assert!(cache.lookup(same_set_words[0], true, |_| true).is_none());
        assert!(cache.lookup(same_set_words[0], false, |_| true).is_some());
        for &w in &same_set_words[1..] {
            assert!(cache.lookup(w, true, |_| true).is_some());
        }

        // 分片 `buffer_epochs` 变化（如 `register`/`unregister`）立即失效。
        crate::shadow::register(0xB001, addr_b, 0x1_0000);
        assert!(cache.lookup(same_set_words[0], false, |_| true).is_none());
        assert!(cache.lookup(same_set_words[1], true, |_| true).is_none());
        crate::shadow::unregister(0xB001, addr_b);

        // 紧急回收代计数推进后 `sync_reclaim` 清空全部一级与二级索引。
        let idx_b = cache.pick_victim(words_b, &pinned_none).expect("slot b");
        cache.store(
            idx_b,
            HbpBufCacheEntry {
                words: words_b,
                sem_key: HbpSemanticKey {
                    shadow_ptr: std::sync::Arc::as_ptr(&sh_b) as usize,
                    offset_bytes: 0,
                    byte_len: 512,
                    fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                    stride: 0,
                    raw: true,
                    is_uav: false,
                },
                sem_valid: true,
                has_twin: true,
                twins_built: true,
                is_uav: false,
                lookup_addr: addr_b,
                buf_epochs: crate::shadow::buffer_epochs(addr_b),
                shadow: std::sync::Arc::downgrade(&sh_b),
                address: addr_b,
                len: 512,
            },
        );
        assert!(cache.lookup(words_b, true, |_| true).is_some());
        bump_list_views_reclaim();
        cache.sync_reclaim();
        assert!(cache.lookup(words_b, true, |_| true).is_none());
        assert!(cache.sem_index.iter().all(|&s| s == u16::MAX));

        // 3. `is_quick_made` / `is_quick_texture_ready` 与锁外 `keep_swap` 行为校验（需宿主设备）。
        if let Some(heap) = HostHeap::new(false, 8) {
            let zero_words = [VIEW_TAG, 0, 0];
            assert!(!heap.is_quick_made(0, zero_words), "key==0 must never match empty quick slot");
            assert!(!heap.is_quick_texture_ready(0, zero_words));

            let valid_words = [VIEW_TAG, 7, 3];
            let valid_key = u64::from(valid_words[2]) << 32 | u64::from(valid_words[1]);
            heap.quick_is(1, valid_key);
            // `quick` 匹配但 `kept_raw == 0`（无宿主资源，如空替身槽）：`is_quick_made == true` 但 `is_quick_texture_ready == false`！
            assert!(heap.is_quick_made(1, valid_words));
            assert!(!heap.is_quick_texture_ready(1, valid_words));

            // 当 `kept_raw != 0` 且 `quick == key` 时才放行 `is_quick_texture_ready`。
            heap.kept_raw[1].store(0x1000, std::sync::atomic::Ordering::Release);
            assert!(heap.is_quick_texture_ready(1, valid_words));
            // `keep_swap(2, None)` 对本就为空的槽位返回 `None`，不触发多余回收。
            assert!(heap.keep_swap(2, None).is_none());
        }
    }

    /// 验证 `TextureQueue` 长期未映射僵尸槽达 `ZOMBIE_DORMANT_LOOKS`（16）后自动移出 `by_due` 休眠，
    /// 彻底脱离定时轮询；同时 `partly` 永不休眠，且 `changed()`（`REMAPPED`）与 `written()` 均能 1 帧复活归队。
    #[test]
    fn texture_queue_dormant_zombie_eviction_and_one_frame_wakeup() {
        let mut q = TextureQueue::default();

        // 槽 100 / 101：长期未映射僵尸槽，连续 15 轮仍在 `by_due`，第 16 轮转入休眠并移出 `by_due`。
        q.written(100, 1, 1, false);
        q.written(101, 1, 1, false);
        let w100 = q.slots[&100].write;
        let w101 = q.slots[&101].write;
        let mut f = 1u64;
        for step in 1..ZOMBIE_DORMANT_LOOKS {
            q.later_with_cap(100, w100, f, 3, ZOMBIE_BACKOFF_MIN_FRAMES);
            q.later_with_cap(101, w101, f, 3, ZOMBIE_BACKOFF_MIN_FRAMES);
            assert_eq!(q.slots[&100].looks, step);
            assert_ne!(q.slots[&100].due, DORMANT_DUE);
            assert!(q.by_due.contains(&(q.slots[&100].due, 100)));
            f = q.slots[&100].due;
        }
        assert_eq!(q.by_due.len(), 2);

        // 第 16 轮未命中：两个槽均进入休眠（`due == DORMANT_DUE`），从 `by_due` 摘除但保留在 `slots` 中。
        q.later_with_cap(100, w100, f, 3, ZOMBIE_BACKOFF_MIN_FRAMES);
        q.later_with_cap(101, w101, f, 3, ZOMBIE_BACKOFF_MIN_FRAMES);
        assert_eq!(q.slots[&100].looks, ZOMBIE_DORMANT_LOOKS);
        assert_eq!(q.slots[&100].due, DORMANT_DUE);
        assert_eq!(q.slots[&101].due, DORMANT_DUE);
        assert_eq!(q.slots.len(), 2);
        assert!(q.by_due.is_empty(), "休眠僵尸槽必须移出 by_due");
        let (due_max, census_max, fresh_max) = q.all_due_and_census(u64::MAX, true);
        assert_eq!(census_max[0], 2);
        assert_eq!(census_max[1], 0, "休眠僵尸槽在任意帧（含 u64::MAX）均不应被轮询唤醒");
        assert_eq!(fresh_max, 0);
        assert!(TextureQueue::in_order(due_max, 64).is_empty());

        // 槽 200：`partly`（`mapped > 0`）即使连续 20 次 `later_with_cap` 也永不休眠。
        q.written(200, 10, 10, false);
        let w200 = q.slots[&200].write;
        q.partly(200, w200, 10, 4096);
        for step in 0..20u64 {
            q.later_with_cap(200, w200, 10 + step * 4, 3, ZOMBIE_BACKOFF_MIN_FRAMES);
        }
        assert_ne!(q.slots[&200].due, DORMANT_DUE);
        assert_eq!(q.by_due.len(), 1);
        q.remove(200);
        assert!(q.by_due.is_empty());

        // 槽 100 经 `changed()`（模拟 `REMAPPED` 页面映射到达）1 帧即时复活入桶 1（`fresh`）。
        q.changed(100, 500, 501);
        assert_eq!(q.slots[&100].looks, 0);
        assert_eq!(q.slots[&100].due, 501);
        assert!(q.by_due.contains(&(501, 100)));
        let (due_501, census_501, fresh_501) = q.all_due_and_census(501, true);
        assert_eq!(census_501[1], 1);
        assert_eq!(fresh_501, 1);
        assert_eq!(TextureQueue::in_order(due_501, 16)[0].index, 100);

        // 槽 101 经 `written()`（模拟标题覆写描述符）1 帧复活入桶 1。
        q.written(101, 502, 502, false);
        assert_eq!(q.slots[&101].looks, 0);
        assert_eq!(q.slots[&101].due, 502);
        assert!(q.by_due.contains(&(502, 101)));

        // 再把槽 101 送回休眠后执行 `remove(101)`，验证计数与 `queued` 位图无残留漂移。
        let w101_b = q.slots[&101].write;
        for step in 0..ZOMBIE_DORMANT_LOOKS {
            q.later_with_cap(101, w101_b, 502 + u64::from(step), 1, ZOMBIE_BACKOFF_MIN_FRAMES);
        }
        assert_eq!(q.slots[&101].due, DORMANT_DUE);
        q.remove(101);
        q.remove(100);
        assert!(q.slots.is_empty());
        assert!(q.by_due.is_empty());
        assert_eq!(q.waiting_mem, 0);
        assert_eq!(q.partly_count, 0);
    }

    /// 验证 `HostHeap::kept` 增量安全回收：
    /// 1) 动态槽（`index >= count`）：在飞态不触碰；释放后首轮置 `idle_seen` 宽限（保留热复用），
    ///    被重分配则重置宽限；跨整轮持续空闲后独占认领、覆写静态空描述符、清零 `kept`/`kept_raw` 并归还；
    /// 2) 标题槽（`index < count`）：活跃映射视图绝不误清；`forget()` 失活或标题清零后精准置空并释出 `kept`，
    ///    清零 `quick`/`made` 以便后续复触达无缝重建。
    #[test]
    fn host_heap_kept_reclaims_idle_dynamic_and_dead_title_slots_safely() {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let Some(host) = host() else { return };
        let Some(heap) = HostHeap::new(false, 8) else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: 创建 256 B 测试缓冲以验证 `kept` 引用计数回收路径。
        if unsafe {
            host.device.CreateCommittedResource(
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
        }
        .is_err()
        {
            return;
        }
        let res = buf.unwrap();

        // 1. 动态槽：在飞态绝不清理。
        let d = heap.dynamic(2).expect("alloc 2 dynamic slots");
        assert_eq!(d, heap.count);
        heap.keep_ref(d, Some(&res));
        heap.keep_ref(d + 1, Some(&res));
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);
        assert_eq!(heap.sweep_idle_dynamic_kept(64, 64), 0);
        heap.kept_dyn_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_idle_dynamic_kept(64, 64), 0);
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);

        // 释放后第 1 轮扫描仅置 `idle_seen` 宽限（保留热复用），不清理 `kept`。
        heap.release(d, 2);
        heap.kept_dyn_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_idle_dynamic_kept(64, 64), 0);
        assert_eq!(heap.kept_dyn_cursor.load(Relaxed), 64 % heap.dynamic);
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);

        // 若在宽限期内被 `dynamic_prefer` 复用并再次释放，`idle_seen` 重置，下一轮仍保留。
        let d_reused = heap.dynamic_prefer(2, Some(d)).expect("reuse dynamic slots");
        assert_eq!(d_reused, d);
        heap.release(d_reused, 2);
        heap.kept_dyn_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_idle_dynamic_kept(64, 64), 0);
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);

        // 跨整轮未被复用：第 2 轮扫描独占认领、清零 `kept`/`kept_raw` 并归还动态槽。
        heap.kept_dyn_cursor.store(0, Relaxed);
        let dyn_freed = heap.sweep_idle_dynamic_kept(64, 64);
        assert_eq!(dyn_freed, 2);
        assert_eq!(heap.kept_raw[d as usize].load(Acquire), 0);
        assert_eq!(heap.kept_raw[(d + 1) as usize].load(Acquire), 0);
        assert!(heap.kept_in(d).is_none());
        assert_eq!(heap.free.load(Relaxed), heap.dynamic);

        // 2. 标题槽：活跃视图受保护；`forget()` 失活与标题堆清零均被安全回收并清 `quick`/`made`。
        let fake_res_a = 0x77A0_1001usize;
        let fake_res_b = 0x77A0_1002usize;
        let words_a = super::super::words_for(View::Shader(fake_res_a, None));
        let words_b = super::super::words_for(View::Shader(fake_res_b, None));
        let key_a = u64::from(words_a[1]) << 32 | u64::from(words_a[0]);
        let key_b = u64::from(words_b[1]) << 32 | u64::from(words_b[0]);
        let mut title_mem = [[0u32; 8]; 8]; // 32 B/槽，对齐标题描述符步长
        title_mem[1][0] = VIEW_TAG;
        title_mem[1][1] = words_a[0];
        title_mem[1][2] = words_a[1];
        title_mem[2][0] = VIEW_TAG;
        title_mem[2][1] = words_b[0];
        title_mem[2][2] = words_b[1];
        let step = 32u64;

        heap.made.set(1, key_a);
        heap.quick_is(1, key_a);
        heap.keep_ref(1, Some(&res));
        heap.made.set(2, key_b);
        heap.quick_is(2, key_b);
        heap.keep_ref(2, Some(&res));

        // 活跃且记录匹配：绝不误清。
        heap.kept_title_cursor.store(0, Relaxed);
        let title_start = title_mem.as_ptr() as u64;
        assert_eq!(heap.sweep_dead_title_kept(100, title_start, step, 8, 8), 0);
        assert_ne!(heap.kept_raw[1].load(Acquire), 0);
        assert_ne!(heap.kept_raw[2].load(Acquire), 0);
        assert!(heap.made(1) && heap.made(2));

        // 槽 1 资源 `forget()` 失活 -> 精准回收并清零 `quick`/`made`/`kept_raw`；槽 2 仍活跃不动。
        super::super::forget(fake_res_a);
        heap.kept_title_cursor.store(0, Relaxed);
        let title_start = title_mem.as_ptr() as u64;
        assert_eq!(heap.sweep_dead_title_kept(101, title_start, step, 8, 8), 1);
        assert_eq!(heap.kept_raw[1].load(Acquire), 0);
        assert!(!heap.made(1));
        assert!(!heap.is_quick_made(1, [VIEW_TAG, words_a[0], words_a[1]]));
        assert_ne!(heap.kept_raw[2].load(Acquire), 0);

        // 槽 2 被标题堆清零（`cur_key == 0`）-> 精准回收；清零后允许重新镜像恢复。
        title_mem[2][0] = 0;
        title_mem[2][1] = 0;
        title_mem[2][2] = 0;
        heap.kept_title_cursor.store(0, Relaxed);
        let title_start = title_mem.as_ptr() as u64;
        assert_eq!(heap.sweep_dead_title_kept(102, title_start, step, 8, 8), 1);
        assert_eq!(heap.kept_raw[2].load(Acquire), 0);
        assert!(!heap.made(2));
        assert!(!heap.is_quick_made(2, [VIEW_TAG, words_b[0], words_b[1]]));

        // 复触达重镜像验证：恢复标题记录并 `keep_ref` 后可正常再次进入活跃态，且不被误回收。
        title_mem[2][0] = VIEW_TAG;
        title_mem[2][1] = words_b[0];
        title_mem[2][2] = words_b[1];
        heap.made.set(2, key_b);
        heap.quick_is(2, key_b);
        heap.keep_ref(2, Some(&res));
        assert!(heap.is_quick_texture_ready(2, [VIEW_TAG, words_b[0], words_b[1]]));
        heap.kept_title_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_dead_title_kept(103, title_mem.as_ptr() as u64, step, 8, 8), 0);
        assert_ne!(heap.kept_raw[2].load(Acquire), 0);

        super::super::forget(fake_res_b);
    }

    #[test]
    fn padded_made_locks_cbv_ring_view_slack_refusal_log_and_copy_coalesce() {
        // 1. 分片锁 128B 对齐与大小堆选型。
        assert_eq!(std::mem::align_of::<PaddedMadeLock>(), 128);
        assert_eq!(std::mem::size_of::<PaddedMadeLock>(), 128);
        let small = Made::new(1024);
        assert!(matches!(small.locks, MadeLocks::Compact(_)));
        let large = Made::new(MadeLocks::PADDED_THRESHOLD);
        assert!(matches!(large.locks, MadeLocks::Padded(_)));
        drop(large.lock(42));
        drop(large.lock_shard(Made::lock_index(42)));

        // 2. `CBV_RING_SETS` 扩容至 4096（2-way = 8192 槽）。
        assert_eq!(CBV_RING_SETS, 4096);
        assert_eq!(CBV_RING_WAYS, 2);
        assert_eq!(CBV_RING_ENTRIES, 8192);

        // 3. `with_slack`（4 KiB）严格按 `width` 钳制且不放行本已越界视图。
        assert_eq!(elements_inside(0, 4, 4096), 1024);
        assert_eq!(elements_inside(512, 4, 4096), 512);
        assert_eq!(elements_inside(1024, 4, 4096), 0);
        // 合法视图在充足宿主宽内延伸 +4096 B（+1024 个 4B 元素）。
        assert_eq!(with_slack(0, 16, 4, 65_536), 16 + 1024);
        // 合法视图接近宿主末尾时严格钳制至 `inside`，绝不越界。
        assert_eq!(with_slack(100, 16, 4, 512), 28);
        assert!(buffer_view_ok(DXGI_FORMAT_R32_UINT, 100, with_slack(100, 16, 4, 512), 0, false, 512));
        // 原已越界视图保持原 `count`，继续由 `buffer_view_ok` 拒绝。
        assert_eq!(with_slack(100, 40, 4, 512), 40);
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_UINT, 100, with_slack(100, 40, 4, 512), 0, false, 512));
        assert_eq!(with_slack(0, 0, 4, 4096), 0);

        // 4. 动态描述符耗尽节流日志（首次及每 1024 次）。
        assert!(!dynamic_refusal_due(0));
        assert!(dynamic_refusal_due(1));
        assert!(!dynamic_refusal_due(2));
        assert!(!dynamic_refusal_due(1023));
        assert!(dynamic_refusal_due(1024));
        assert!(!dynamic_refusal_due(1025));
        assert!(dynamic_refusal_due(2048));

        // 5. `coalesce_copy_ranges`：连续目标+连续源合为单段，重复 `StaticNulls` 按 `STATIC_NULL_RUN` 合并并安全切段。
        const STEP: usize = 32;
        const DST_BASE: usize = 0x1000_0000;
        const SRC_BASE: usize = 0x2000_0000;
        let null_bases = [0x3000_0000usize, 0x3000_0200, 0x3000_0400, 0x3000_0600];
        let mut dst_starts = [const { std::mem::MaybeUninit::uninit() }; 64];
        let mut dst_sizes = [const { std::mem::MaybeUninit::uninit() }; 64];
        let mut src_starts = [const { std::mem::MaybeUninit::uninit() }; 64];
        let mut src_sizes = [const { std::mem::MaybeUninit::uninit() }; 64];

        let contig: Vec<_> = (0..8u32)
            .map(|i| (10 + i, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: SRC_BASE + i as usize * STEP }))
            .collect();
        let (nd, ns) = coalesce_copy_ranges(
            DST_BASE,
            STEP,
            null_bases,
            &contig,
            &[],
            &mut dst_starts,
            &mut dst_sizes,
            &mut src_starts,
            &mut src_sizes,
        );
        assert_eq!((nd, ns), (1, 1));
        // SAFETY: `nd == 1 && ns == 1` 已初始化索引 0。
        unsafe {
            assert_eq!(dst_sizes[0].assume_init(), 8);
            assert_eq!(src_sizes[0].assume_init(), 8);
        }

        // 18 个连续同种 `StaticNulls` 目标：合并为 1 段目标（18）与 2 段源（16 + 2）。
        let nulls: Vec<_> = (0..18u32)
            .map(|i| (100 + i, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: null_bases[0] }))
            .collect();
        let (nd2, ns2) = coalesce_copy_ranges(
            DST_BASE,
            STEP,
            null_bases,
            &nulls,
            &[],
            &mut dst_starts,
            &mut dst_sizes,
            &mut src_starts,
            &mut src_sizes,
        );
        assert_eq!((nd2, ns2), (1, 2));
        // SAFETY: `nd2 == 1 && ns2 == 2` 已初始化对应范围。
        unsafe {
            assert_eq!(dst_sizes[0].assume_init(), 18);
            assert_eq!(src_sizes[0].assume_init(), STATIC_NULL_RUN);
            assert_eq!(src_sizes[1].assume_init(), 2);
        }
    }

    #[test]
    fn slots_tabled_bitmap_and_clean_null_clear_chunk() {
        let Some(heap) = HostHeap::new(false, 96) else {
            return; // no host GPU
        };
        // 1. 初始标题槽均为干净空槽（`is_clean_null == true`）。
        assert!(heap.is_clean_null(0));
        assert!(heap.is_clean_null(63));

        // 2. `slots_tabled` 跨 32 槽边界批量置位，保留 `TABLED_READ` 且跨帧准确推进。
        heap.tabled_in(35, true, 50);
        heap.slots_tabled(10, 60, 50);
        assert!(!heap.is_tabled_marked(9, 50));
        for s in 10..70u32 {
            assert!(heap.is_tabled_marked(s, 50), "slot {s} should be marked in frame 50");
        }
        assert!(heap.is_tabled_read(35, 50), "batch slots_tabled must preserve TABLED_READ");
        assert!(!heap.is_tabled_marked(70, 50));
        // 同帧重复调用命中 64-bit 位图快径，结果保持一致。
        heap.slots_tabled(10, 60, 50);
        assert!(heap.is_tabled_read(35, 50));
        // 下一帧推进并测试部分区段（仅 20..40 应为帧 51，10..20 保持帧 50）。
        heap.slots_tabled(20, 20, 51);
        assert!(heap.is_tabled_marked(15, 50));
        assert!(!heap.is_tabled_marked(15, 51));
        assert!(heap.is_tabled_marked(25, 51));
        assert!(!heap.is_tabled_read(35, 51));

        // 3. `clear_null_chunk` 批量清理已物化缓冲槽、真实 `with_slack` 钳制与静态槽 `kept_raw` 快径验证。
        let mut backing = vec![0x5Au8; 4096];
        let backing_addr = backing.as_mut_ptr() as u64;
        let shadow_tag = 0x77C0_9911usize;
        crate::shadow::register(shadow_tag, backing_addr, backing.len() as u64);
        let mut records = [[0u32; 8]; 16];
        let base = records.as_mut_ptr() as u64;
        const STEP: u64 = 32;
        let make_typed_buf = |off: u64, num_elems: u32| {
            let addr = backing_addr + off;
            let mut desc = [0u32; 16];
            desc[0] = DXGI_FORMAT_R32_UINT.0 as u32;
            desc[1] = 1;
            desc[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc[6] = num_elems;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(false, [1, 0, 0, 0, 4096 - off as u32, 0, 1, 0x1_0001, 0, 1, 0, 0, 0, 0], desc)
        };
        // 类型化 SRV 经 `with_slack` 在 4096B 宿主缓冲内延伸并严格钳制到 `width`，且同切片不同视图生成一致语义键。
        let v_sem_a = make_typed_buf(0, 16);
        let v_sem_b = make_typed_buf(0, 16);
        if let (Some(r_a), Some(r_b)) = (resolve_buffer_view(&v_sem_a), resolve_buffer_view(&v_sem_b)) {
            assert_eq!(r_a.sem_key(), r_b.sem_key());
            assert!(r_a.sem_key().byte_len >= 64 && r_a.sem_key().byte_len <= r_a.shadow().width());
        }
        for i in 0..12u32 {
            let v = make_typed_buf(u64::from(i) * 64, 16);
            let h = base + u64::from(i) * STEP;
            crate::descriptor::record(h, v);
            assert!(heap.mirror(i, h, true).is_some());
            assert!(!heap.is_clean_null(i));
            // 静态槽 `keep_ref_swap` 走 `kept_raw` 快径：同资源返回 `None` 且不释放原保活资源。
            let cur_kept = heap.kept_in(i).expect("backed buffer view must hold kept resource");
            {
                let _g = heap.made.lock(i);
                assert!(heap.keep_ref_swap(i, Some(&cur_kept)).is_none());
            }
            // SAFETY: 清空本地标题测试记录槽。
            unsafe { (h as *mut [u32; 3]).write_unaligned([0; 3]) };
        }
        let slots: Vec<u32> = (0..12u32).rev().collect();
        heap.clear_null_chunk(&slots, base, STEP);
        for i in 0..12u32 {
            assert!(!heap.made(i));
            assert!(heap.kept_in(i).is_none());
            assert!(heap.is_clean_null(i), "slot {i} must be clean null after clear_null_chunk");
            assert_eq!(heap.null_kind_of(i), NULL_TEX2D_SRV);
        }
        assert!(heap.buffer_slots().is_empty());
        crate::shadow::unregister(shadow_tag, backing_addr);
    }

    #[test]
    fn slot_block_ver_tabled_fast_and_sharded_tex_pending() {
        let Some(heap) = HostHeap::new(false, 256) else {
            return; // no host GPU
        };
        // 1. 64 槽块版本号按覆盖块精确递增且超过 5 块返回 None。
        let (b0, cnt, v0) = heap.read_slot_block_vers(60, 10).expect("spans 2 blocks");
        assert_eq!((b0, cnt), (0, 2));
        heap.bump_slot_block(65);
        let (_, _, v1) = heap.read_slot_block_vers(60, 10).expect("spans 2 blocks");
        assert_eq!(v1[0], v0[0]);
        assert_eq!(v1[1], v0[1] + 1);
        assert!(heap.read_slot_block_vers(0, 321).is_none());

        // 2. `tabled_fast_mask` 严格对齐 `COPIED_FRAMES` 窗口（零假阳）。
        heap.slots_tabled(32, 8, 100);
        assert_eq!(heap.tabled_fast_mask(1, 100) & 0xFF, 0xFF);
        assert_eq!(heap.tabled_fast_mask(1, 100 + u64::from(COPIED_FRAMES)) & 0xFF, 0xFF);
        assert_eq!(heap.tabled_fast_mask(1, 100 + u64::from(COPIED_FRAMES) + 1), 0);

        // 3. 分片 `tex_pending` 写端无锁递增 `texture_news()`、保持同槽 FIFO，且排空/移除后精准清 `queued`。
        let w_before = heap.texture_news().0;
        heap.queue_texture(7, true, false, 200);
        assert!(heap.queued.may(7));
        assert!(heap.texture_news().0 > w_before);
        let (due, _, _) = heap.texture_slots_due(200, 16);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].index, 7);
        // 排空后移除再写（同分片 FIFO：Remove -> Written），最终必须保留在队列且 `queued == true`。
        heap.queue_texture(7, false, false, 201);
        heap.queue_texture(7, true, false, 202);
        let (due2, _, _) = heap.texture_slots_due(202, 16);
        assert_eq!(due2.len(), 1);
        assert_eq!(due2[0].index, 7);
        assert!(heap.queued.may(7));
        // 提交 `Done` 后应安全清除 `queued`。
        heap.commit_texture_queue_ops(&[TextureQueueOp::Done {
            index: 7,
            write: due2[0].write,
            again: None,
        }]);
        assert!(!heap.queued.may(7));
    }

    #[test]
    fn single_shard_grouping_and_kept_sweep_preemption() {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};

        // 1. 单分片分组正确性：构造故意同分片碰撞 + 乱序 + 重复槽号，验证排序去重与每组至多 1 把分片锁。
        let mut by_shard: std::collections::HashMap<usize, Vec<u32>> = std::collections::HashMap::new();
        let mut collided_a: Option<(usize, Vec<u32>)> = None;
        let mut collided_b: Option<(usize, Vec<u32>)> = None;
        for idx in 0..100_000u32 {
            let s = Made::lock_index(idx);
            let entry = by_shard.entry(s).or_default();
            entry.push(idx);
            if entry.len() == 3 {
                if collided_a.is_none() {
                    collided_a = Some((s, entry.clone()));
                } else if collided_b.is_none() && collided_a.as_ref().is_some_and(|(sa, _)| *sa != s) {
                    collided_b = Some((s, entry.clone()));
                    break;
                }
            }
        }
        let (shard_a, slots_a) = collided_a.expect("must find 3 colliding slots for shard A");
        let (shard_b, slots_b) = collided_b.expect("must find 3 colliding slots for shard B");
        let mut raw = vec![
            slots_b[2], slots_a[1], slots_b[0], slots_a[2], slots_a[1], slots_b[1], slots_a[0], slots_b[2],
        ];
        let mut expected_unique = slots_a.clone();
        expected_unique.extend_from_slice(&slots_b);
        expected_unique.sort_unstable();

        Made::sort_and_dedup_by_shard(&mut raw);
        let mut flattened = raw.clone();
        flattened.sort_unstable();
        assert_eq!(flattened, expected_unique);

        let made = Made::new(64);
        let mut prev_shard: Option<usize> = None;
        let mut group_count = 0usize;
        for group in raw.chunk_by(|&a, &b| Made::lock_index(a) == Made::lock_index(b)) {
            group_count += 1;
            let shard = Made::lock_index(group[0]);
            if let Some(ps) = prev_shard {
                assert!(ps < shard, "shard groups must be strictly ascending");
            }
            prev_shard = Some(shard);
            assert_eq!(group.len(), 3);
            for w in group.windows(2) {
                assert!(w[0] < w[1], "indices within a shard group must be strictly ascending");
                assert_eq!(Made::lock_index(w[0]), shard);
                assert_eq!(Made::lock_index(w[1]), shard);
            }
            let _guard = made.lock_shard(shard);
            // 仅持有当前单把分片锁，另一分片锁仍可立即无阻塞 `try_lock`。
            let other = if shard == shard_a { shard_b } else { shard_a };
            assert!(made.locks.at(other).try_lock().is_ok());
        }
        assert_eq!(group_count, 2);

        // 2. `sweep_idle_dynamic_kept_inner` 与 `sweep_dead_title_kept_inner` 抢占让出与游标回写验证。
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let Some(host) = host() else {
            return;
        };
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: 创建 256 B 测试缓冲验证可抢占 `kept` 清扫。
        if unsafe {
            host.device.CreateCommittedResource(
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
        }
        .is_err()
        {
            return;
        }
        let res = buf.unwrap();

        // 2a. 动态槽：先完成第 1 轮置 `idle_seen`，第 2 轮在步进中途触发 `should_yield`，
        //     必须立即中止、写回已扫描游标、不泄漏动态槽且不误认领。
        let d = heap.dynamic(2).expect("alloc 2 dynamic slots");
        heap.keep_ref(d, Some(&res));
        heap.keep_ref(d + 1, Some(&res));
        heap.release(d, 2);
        heap.kept_dyn_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_idle_dynamic_kept_inner(64, 64, || false), 0);
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);

        heap.kept_dyn_cursor.store(0, Relaxed);
        let mut dyn_checks = 0usize;
        let yielded_dyn = heap.sweep_idle_dynamic_kept_inner(64, 64, || {
            dyn_checks += 1;
            dyn_checks >= 4 // 入口 1 次 + step 0,1 后在第 3 步（step_i == 2）触发让出
        });
        assert_eq!(yielded_dyn, 0);
        assert_eq!(heap.kept_dyn_cursor.load(Relaxed), 2);
        assert_eq!(heap.free.load(Relaxed), heap.dynamic, "yielding must not leak dynamic slots");
        assert_ne!(heap.kept_raw[d as usize].load(Acquire), 0);

        // 立即让出不推进游标。
        assert_eq!(heap.sweep_idle_dynamic_kept_inner(64, 64, || true), 0);
        assert_eq!(heap.kept_dyn_cursor.load(Relaxed), 2);

        // 空闲恢复后从 0 完整回收这 2 个动态槽。
        heap.kept_dyn_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_idle_dynamic_kept_inner(64, 64, || false), 2);
        assert_eq!(heap.kept_raw[d as usize].load(Acquire), 0);
        assert_eq!(heap.kept_raw[(d + 1) as usize].load(Acquire), 0);
        assert_eq!(heap.free.load(Relaxed), heap.dynamic);

        // 2b. 标题槽：准备 3 个失活死槽（索引 1, 2, 3），回收完槽 1 后触发 `should_yield`，
        //     必须立刻中止于槽 2 并写回 `kept_title_cursor == 2`，下次空闲直接续扫回收槽 2、3。
        let fake_res = [0x77B0_2001usize, 0x77B0_2002usize, 0x77B0_2003usize];
        let mut title_mem = [[0u32; 8]; 8];
        for (k, &r) in fake_res.iter().enumerate() {
            let slot = (k + 1) as u32;
            let words = super::super::words_for(View::Shader(r, None));
            let key = u64::from(words[1]) << 32 | u64::from(words[0]);
            title_mem[slot as usize][0] = VIEW_TAG;
            title_mem[slot as usize][1] = words[0];
            title_mem[slot as usize][2] = words[1];
            heap.made.set(slot, key);
            heap.quick_is(slot, key);
            heap.keep_ref(slot, Some(&res));
            super::super::forget(r);
        }
        let title_start = title_mem.as_ptr() as u64;
        let step = 32u64;

        // 入口即让出：零回收且游标不动。
        heap.kept_title_cursor.store(0, Relaxed);
        assert_eq!(heap.sweep_dead_title_kept_inner(200, title_start, step, 8, 8, || true), 0);
        assert_eq!(heap.kept_title_cursor.load(Relaxed), 0);
        assert_ne!(heap.kept_raw[1].load(Acquire), 0);

        // 槽 1 回收完成后（`kept_raw[1] == 0`）触发让出：仅回收槽 1，游标精准停在 2，槽 2/3 保留。
        let first_pass = heap.sweep_dead_title_kept_inner(201, title_start, step, 8, 8, || {
            heap.kept_raw[1].load(Acquire) == 0
        });
        assert_eq!(first_pass, 1);
        assert_eq!(heap.kept_title_cursor.load(Relaxed), 2);
        assert_eq!(heap.kept_raw[1].load(Acquire), 0);
        assert_ne!(heap.kept_raw[2].load(Acquire), 0);
        assert_ne!(heap.kept_raw[3].load(Acquire), 0);

        // 不重置游标直接续跑：从槽 2 起回收剩余 2 个死槽。
        let second_pass = heap.sweep_dead_title_kept_inner(202, title_start, step, 8, 8, || false);
        assert_eq!(second_pass, 2);
        assert_eq!(heap.kept_raw[2].load(Acquire), 0);
        assert_eq!(heap.kept_raw[3].load(Acquire), 0);
        assert!(!heap.made(1) && !heap.made(2) && !heap.made(3));
    }

    #[test]
    fn show_after_flip_requires_uploaded_once_past_1000ms_and_dynamic_neutral_fallback() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let stream_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let stream_bytes = crate::resource::placed_bytes(&stream_desc).unwrap() as usize;
        let stream_buf = Box::leak(vec![0x42u8; stream_bytes].into_boxed_slice());
        let stream_tex = crate::resource::texture_at(stream_buf.as_ptr() as u64, &stream_desc).unwrap();
        let stream_copy = crate::resource::host_copy(stream_tex).unwrap();
        assert!(stream_copy.is_never_uploaded());
        assert!(!stream_copy.is_uploaded_on_gpu());

        // 超过原 `pool::fresh` 1000 ms 墙钟窗口后，只要未完成首传，仍必须严格受首传守卫保护。
        std::thread::sleep(std::time::Duration::from_millis(1050));
        assert!(!stream_copy.is_uploaded_on_gpu());

        let srv_desc = [98u32, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 0, 0, 0, 0];
        let mut records = [[0u32; 8]; 4];
        let h_stream = records[0].as_mut_ptr() as u64;
        let view_stream = View::Shader(stream_tex as usize, Some(srv_desc));
        crate::descriptor::record(h_stream, view_stream.clone());
        let key_stream = record_key(h_stream);
        assert_ne!(key_stream, 0);

        // `show_later` 将标题槽置于 `neutral` 占位，且 `require_uploaded = true` 的 `Flip` 在未上传时禁止翻成真实 SRV 并自动重入队。
        assert!(heap.show_later(5, h_stream));
        assert!(!heap.made(5));
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 5,
            handle: h_stream,
            key: key_stream,
            late: Some(1),
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert!(!heap.made(5), "未完成首传的流式纹理绝不可翻成真实 SRV 暴露脏显存");
        assert!(heap.queued.may(5), "被首传守卫拦截的槽位必须重入纹理队列等待重试");

        // 一旦首传落地，`Flip` 立即放行真实 SRV。
        stream_copy.mark_uploaded_ready();
        assert!(stream_copy.is_uploaded_on_gpu());
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 5,
            handle: h_stream,
            key: key_stream,
            late: Some(1),
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert!(heap.made(5), "完成首传后必须立即放行真实 SRV");

        // RTV 目标纹理创建即就绪，绝不被 `require_uploaded` 误拦。
        let rt_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 1, 0];
        let rt_buf = Box::leak(vec![0u8; 64 * 64 * 4].into_boxed_slice());
        let rt_tex = crate::resource::texture_at(rt_buf.as_ptr() as u64, &rt_desc).unwrap();
        let rt_copy = crate::resource::host_copy(rt_tex).unwrap();
        assert!(rt_copy.is_uploaded_on_gpu());
        let h_rt = records[1].as_mut_ptr() as u64;
        let rt_srv = [28u32, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::record(h_rt, View::Shader(rt_tex as usize, Some(rt_srv)));
        let key_rt = record_key(h_rt);
        assert!(heap.show_later(6, h_rt));
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 6,
            handle: h_rt,
            key: key_rt,
            late: Some(1),
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert!(heap.made(6), "RTV 目标纹理必须立即可翻页放行");

        // 验证动态表安全占位覆写 `make_neutral_dynamic` 与失效记录词回退 `make_null`。
        let mut kept_neutral = false;
        heap.make_neutral_dynamic(heap.count, &view_stream, |_| {
            kept_neutral = true;
        });
        assert!(kept_neutral);
        heap.make_neutral_dynamic_words(heap.count + 1, [0, 0, 0], |_| {});

        // 回归 1：`made_copy == None`（尚未创建或翻页前被淘汰）的流式纹理必须被 `require_uploaded` 拦截重排，
        // 且不得在拦截过程中触发 `host_copy` 分配；同条件下 RTV 纹理仍应直接放行。
        let evicted_buf = Box::leak(vec![0x19u8; stream_bytes].into_boxed_slice());
        let evicted_tex = crate::resource::texture_at(evicted_buf.as_ptr() as u64, &stream_desc).unwrap();
        assert!(crate::resource::made_copy(evicted_tex).is_none());
        let h_evicted = records[2].as_mut_ptr() as u64;
        crate::descriptor::record(h_evicted, View::Shader(evicted_tex as usize, Some(srv_desc)));
        let key_evicted = record_key(h_evicted);
        assert!(heap.show_later(7, h_evicted));
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 7,
            handle: h_evicted,
            key: key_evicted,
            late: Some(1),
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert!(!heap.made(7), "made_copy == None 的流式纹理严禁绕过首传守卫");
        assert!(crate::resource::made_copy(evicted_tex).is_none(), "拦截路径不得触发宿主纹理分配");
        assert!(heap.queued.may(7), "被拦截的淘汰纹理槽位必须重入纹理队列");

        let unmade_rt_buf = Box::leak(vec![0u8; 64 * 64 * 4].into_boxed_slice());
        let unmade_rt_tex = crate::resource::texture_at(unmade_rt_buf.as_ptr() as u64, &rt_desc).unwrap();
        assert!(crate::resource::made_copy(unmade_rt_tex).is_none());
        let h_unmade_rt = records[3].as_mut_ptr() as u64;
        crate::descriptor::record(h_unmade_rt, View::Shader(unmade_rt_tex as usize, Some(rt_srv)));
        let key_unmade_rt = record_key(h_unmade_rt);
        assert!(heap.show_later(8, h_unmade_rt));
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 8,
            handle: h_unmade_rt,
            key: key_unmade_rt,
            late: Some(1),
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert!(heap.made(8), "made_copy == None 的 RTV 目标纹理必须放行");

        // 回归 2：`texture_slot_flip`（`shows_other` 换图，`late == None`）同样受 `require_uploaded` 保护，
        // 未完成首传的新纹理必须保留原有效视图并重入队，首传落地后再完成翻页。
        let newer_buf = Box::leak(vec![0x55u8; stream_bytes].into_boxed_slice());
        let newer_tex = crate::resource::texture_at(newer_buf.as_ptr() as u64, &stream_desc).unwrap();
        let newer_copy = crate::resource::host_copy(newer_tex).unwrap();
        assert!(!newer_copy.is_uploaded_on_gpu());
        // 槽 6 当前已展示有效 RTV（`key_rt`）；将记录原地替换为未首传新纹理后执行 `late: None` 翻页。
        crate::descriptor::record(h_rt, View::Shader(newer_tex as usize, Some(srv_desc)));
        let key_newer = record_key(h_rt);
        assert_ne!(key_newer, key_rt);
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 6,
            handle: h_rt,
            key: key_newer,
            late: None,
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert_eq!(heap.made.get(6), Some(key_rt), "未首传新纹理的 shows_other 翻页必须保留完好旧视图");
        assert!(heap.queued.may(6), "被拦截的 shows_other 槽位必须重入队列");
        newer_copy.mark_uploaded_ready();
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(Flip {
            after: 0,
            heap: std::ptr::from_ref(&heap) as usize,
            index: 6,
            handle: h_rt,
            key: key_newer,
            late: None,
            asked: crate::host::now_ms(),
            require_uploaded: true,
        });
        let _ = heap.texture_slots_flip();
        assert_eq!(heap.made.get(6), Some(key_newer), "新纹理首传落地后 shows_other 翻页立即生效");
    }
}

/// 标题槽位原子状态字（`HostHeap::slot_state`）位布局：
/// - 低 3 位（`0..=2`）：静态空描述符种类（`0` = 非空/真实/中性/特化空，`1` = 2D 空纹理 SRV，`2` = 空缓冲 SRV，`3` = 空缓冲 UAV，`4` = 空 CBV）；
/// - 位 3..=7：分别镜像 `has_kept`、`in_buffers`、`spanned`、`has_twin`、`strides_dirty`。
const NULL_NONE: u8 = 0;
const NULL_TEX2D_SRV: u8 = 1;
const NULL_BUFFER_SRV: u8 = 2;
const NULL_BUFFER_UAV: u8 = 3;
const NULL_CBV: u8 = 4;
const SLOT_NULL_MASK: u8 = 0x07;
const SLOT_HAS_KEPT: u8 = 1 << 3;
const SLOT_IN_BUFFERS: u8 = 1 << 4;
const SLOT_SPANNED: u8 = 1 << 5;
const SLOT_HAS_TWIN: u8 = 1 << 6;
const SLOT_STRIDES_DIRTY: u8 = 1 << 7;
const SLOT_DIRTY_MASK: u8 =
    SLOT_HAS_KEPT | SLOT_IN_BUFFERS | SLOT_SPANNED | SLOT_HAS_TWIN | SLOT_STRIDES_DIRTY;

/// 判定 `view` 的回退空描述符是否与 `StaticNulls` 中 3 种预烘焙空视图之一逐位等价：
/// 仅当 `neutral_for` / `null_for` 必然产出该静态空视图（绝不命中 `neutral_at` 灰图或特化维度空视图）时返回 `Some(kind)`。
fn classify_static_null(view: &View) -> Option<u8> {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Unordered(r, _, desc) => {
            (is_buffer(r) || desc.is_some_and(|d| d[1] == 1)).then_some(NULL_BUFFER_UAV)
        }
        View::Placed(true, resource, _) => (resource[0] == 1).then_some(NULL_BUFFER_UAV),
        View::Shader(r, desc) => {
            if desc.is_some_and(|d| d[1] == 1)
                || (is_buffer(r) && !desc.is_some_and(|d| matches!(d[1], 4 | 5)))
            {
                Some(NULL_BUFFER_SRV)
            } else if desc.is_none() {
                Some(NULL_TEX2D_SRV)
            } else {
                None
            }
        }
        View::Placed(false, resource, _) => (resource[0] == 1).then_some(NULL_BUFFER_SRV),
        View::Constant(..) | View::Sampler(..) | View::ConsoleSampler(..) => None,
    }
}

/// `StaticNulls` 每种预烘焙空描述符连续复制份数，供 `CopyBatch` 合并连续重复空描述符源区间。
const STATIC_NULL_RUN: u32 = 16;

/// 全局预烘焙只读非着色器可见空描述符堆（消除 `make_null`/`clear_twin`/`mirror_chunk`/`make_listed_slot` 热路径重复 `Create*View`）。
struct StaticNulls {
    _heap: ID3D12DescriptorHeap,
    tex2d_srv: D3D12_CPU_DESCRIPTOR_HANDLE,
    raw_buf_srv: D3D12_CPU_DESCRIPTOR_HANDLE,
    buf_uav: D3D12_CPU_DESCRIPTOR_HANDLE,
    null_cbv: D3D12_CPU_DESCRIPTOR_HANDLE,
}

// SAFETY: 只读非着色器可见 CPU 描述符堆，一次性创建后内容不可变，跨线程拷贝源安全。
unsafe impl Send for StaticNulls {}
unsafe impl Sync for StaticNulls {}

static STATIC_NULLS: std::sync::OnceLock<StaticNulls> = std::sync::OnceLock::new();

fn static_nulls() -> Option<&'static StaticNulls> {
    if let Some(n) = STATIC_NULLS.get() {
        return Some(n);
    }
    let host = host()?;
    // SAFETY: 静态非着色器可见 CPU 描述符堆（4 类 × `STATIC_NULL_RUN` 连续副本）。
    let heap: ID3D12DescriptorHeap = unsafe {
        host.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: STATIC_NULL_RUN * 4,
                ..Default::default()
            })
            .ok()?
    };
    let step = unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
    let run_bytes = STATIC_NULL_RUN as usize * step;
    let tex2d_srv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start };
    let raw_buf_srv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + run_bytes };
    let buf_uav = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + run_bytes * 2 };
    let null_cbv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + run_bytes * 3 };
    null_view(tex2d_srv);
    null_buffer_view(raw_buf_srv);
    null_buffer_uav(buf_uav);
    let empty_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
    // SAFETY: 刚创建的只读 CPU 堆内有效连续槽位。
    unsafe {
        host.device.CreateConstantBufferView(Some(&empty_cbv), null_cbv);
        for base in [tex2d_srv, raw_buf_srv, buf_uav, null_cbv] {
            for k in 1..STATIC_NULL_RUN {
                host.device.CopyDescriptorsSimple(
                    1,
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + k as usize * step },
                    base,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
    }
    let _ = STATIC_NULLS.set(StaticNulls { _heap: heap, tex2d_srv, raw_buf_srv, buf_uav, null_cbv });
    STATIC_NULLS.get()
}

#[inline]
fn static_null_run_bases() -> [usize; 4] {
    match STATIC_NULLS.get() {
        Some(n) => [n.tex2d_srv.ptr, n.raw_buf_srv.ptr, n.buf_uav.ptr, n.null_cbv.ptr],
        None => [0; 4],
    }
}

/// 将 `CopyBatch` 的 `(dst_slot, src_handle)` 序列同时合并为连续目标区间与连续源区间：
/// - 相邻目标槽（`dst == prev_dst + 1`）合并为单段目标范围；
/// - 相邻源句柄（`src == prev_start + prev_len * step`）或同种 `StaticNulls` 基址（最多 `STATIC_NULL_RUN` 连续份）合并为单段源范围。
#[allow(clippy::too_many_arguments)]
fn coalesce_copy_ranges(
    dst_base: usize,
    step: usize,
    static_bases: [usize; 4],
    a: &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)],
    b: &[(u32, D3D12_CPU_DESCRIPTOR_HANDLE)],
    dst_starts: &mut [std::mem::MaybeUninit<D3D12_CPU_DESCRIPTOR_HANDLE>],
    dst_sizes: &mut [std::mem::MaybeUninit<u32>],
    src_starts: &mut [std::mem::MaybeUninit<D3D12_CPU_DESCRIPTOR_HANDLE>],
    src_sizes: &mut [std::mem::MaybeUninit<u32>],
) -> (usize, usize) {
    let mut num_dst = 0usize;
    let mut num_src = 0usize;
    let mut prev_dst: u32 = 0;
    let mut cur_dst_len: u32 = 0;
    let mut cur_src_start: usize = 0;
    let mut cur_src_len: u32 = 0;
    let mut cur_src_is_null = false;

    for slice in [a, b] {
        for &(dst, src) in slice {
            if num_dst > 0 && dst == prev_dst.wrapping_add(1) {
                cur_dst_len += 1;
                dst_sizes[num_dst - 1].write(cur_dst_len);
            } else {
                dst_starts[num_dst].write(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dst_base + dst as usize * step,
                });
                cur_dst_len = 1;
                dst_sizes[num_dst].write(1);
                num_dst += 1;
            }
            prev_dst = dst;

            let is_null_base = src.ptr != 0 && static_bases.contains(&src.ptr);
            let merge_null =
                num_src > 0 && is_null_base && cur_src_is_null && src.ptr == cur_src_start && cur_src_len < STATIC_NULL_RUN;
            let merge_contig = num_src > 0
                && !is_null_base
                && !cur_src_is_null
                && src.ptr == cur_src_start + cur_src_len as usize * step;
            if merge_null || merge_contig {
                cur_src_len += 1;
                src_sizes[num_src - 1].write(cur_src_len);
            } else {
                src_starts[num_src].write(src);
                cur_src_start = src.ptr;
                cur_src_len = 1;
                cur_src_is_null = is_null_base;
                src_sizes[num_src].write(1);
                num_src += 1;
            }
        }
    }
    (num_dst, num_src)
}

#[inline]
fn static_null_tex2d_srv() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static_nulls().map(|n| n.tex2d_srv)
}

#[inline]
fn static_null_buffer_srv() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static_nulls().map(|n| n.raw_buf_srv)
}

#[inline]
fn static_null_buffer_uav() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static_nulls().map(|n| n.buf_uav)
}

#[inline]
fn static_null_cbv() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static_nulls().map(|n| n.null_cbv)
}

#[inline]
fn static_null_handle(kind: u8) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    match kind {
        NULL_TEX2D_SRV => static_null_tex2d_srv(),
        NULL_BUFFER_SRV => static_null_buffer_srv(),
        NULL_BUFFER_UAV => static_null_buffer_uav(),
        NULL_CBV => static_null_cbv(),
        _ => None,
    }
}

#[inline]
fn fill_null_block_size(total: u32) -> u32 {
    total.min(1 << 16)
}

/// 批量 `mirror_listed_after_batch` 项。
#[derive(Clone, Copy, Default)]
pub(crate) struct MirrorListedItem {
    pub(crate) index: u32,
    pub(crate) handle: u64,
    pub(crate) words: [u32; 3],
    pub(crate) slot_idx: Option<u32>,
}

/// 将标准 `VIEW_TAG` 记录字 `[tag, i, gen]` 紧缩为单 `u64` 键（供 `AddressHash` 单次乘法哈希）。
#[inline]
fn record_pack(words: [u32; 3]) -> u64 {
    debug_assert_eq!(words[0], VIEW_TAG);
    u64::from(words[1]) | (u64::from(words[2]) << 32)
}

#[inline]
fn record_unpack(key: u64) -> [u32; 3] {
    [VIEW_TAG, key as u32, (key >> 32) as u32]
}

struct PreparedListedConstant {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    direct_kind: u8,
    buf_epochs: (u64, u64, u64),
    gpu: u64,
    offset: u64,
    width: u64,
    bytes: u64,
    size: u32,
}

fn prepare_listed_constant(
    views: &mut ListViews,
    twins: bool,
    address: u64,
    size: u32,
) -> Result<PreparedListedConstant, ListedOutcome> {
    if !crate::port_cbv::on() {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: true });
    }
    if !crate::port_cbv::in_place_on() {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PLACE_OFF);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: true });
    }
    if !twins {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NO_TWINS);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: false });
    }
    let smode = crate::port_cbv::shadow_mode();
    let buf_epochs = crate::shadow::buffer_epochs(address);
    let Some(shadow) = views.cbv_shadows.lookup_or_find(address, size, buf_epochs) else {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_FIND_NONE);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: true });
    };
    let direct_kind = if shadow.in_place() {
        1u8
    } else if shadow.carded()
        && (smode == 1
            || (smode == 2 && !shadow.is_gpu_written_in(address, u64::from(size))))
    {
        2u8
    } else {
        if smode == 0 {
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_INPLACE_SM0);
        } else if !shadow.carded() {
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_CARDED);
        } else if shadow.is_gpu_written_in(address, u64::from(size)) {
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_GPU_WRITTEN);
        } else {
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_WRITES_PENDING);
        }
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: true });
    };
    let offset = shadow.offset(address);
    let width = shadow.width();
    if offset >= width || !crate::port_cbv::raw_ok(offset) {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: false });
    }
    let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
    if bytes == 0 {
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
        return Err(ListedOutcome::ConstantCopy { address, size, shadow_absent: false });
    }
    let gpu = shadow.gpu(address);
    Ok(PreparedListedConstant {
        shadow,
        direct_kind,
        buf_epochs,
        gpu,
        offset,
        width,
        bytes,
        size,
    })
}

fn write_listed_constant_descs(
    views: &ListViews,
    at: u32,
    built: &PreparedListedConstant,
) -> Option<bool> {
    let host = host()?;
    let h_main = views.slot_handle(at);
    let h_twin = views.slot_handle(at + 1);
    let cbv_size = direct_cbv_main_size(built.gpu, built.offset, built.width, built.size);
    let has_static_null_cbv = static_null_cbv().is_some();
    let create_main_cbv = should_create_listed_main_cbv(cbv_size, has_static_null_cbv);
    let main_null_cbv = cbv_size == 0 && has_static_null_cbv;
    let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: built.offset / 4,
                NumElements: (built.bytes / 4) as u32,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: `h_main`/`h_twin` 位于本线程非着色器可见 `ListViews` 堆，`built.shadow.buffer` 存活。
    // `cbv_size == 0`（非 256B 对齐）时免调 `CreateConstantBufferView`，由 `CopyBatch` 复用预烘焙 `static_null_cbv`；
    // `cbv_size > 0` 时保留真实 CBV 创建以兼容混合源 PHI 回退读。
    if create_main_cbv {
        crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_CBV);
    }
    crate::phase2_prof::inc(crate::phase2_prof::c::COM_CREATE_SRV);
    unsafe {
        if cbv_size > 0 {
            let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: built.gpu,
                SizeInBytes: cbv_size,
            };
            host.device.CreateConstantBufferView(Some(&cbv), h_main);
        } else if create_main_cbv {
            let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            host.device.CreateConstantBufferView(Some(&null_cbv), h_main);
        }
        host.device
            .CreateShaderResourceView(&built.shadow.buffer, Some(&raw), h_twin);
    }
    Some(main_null_cbv)
}

/// Stack-allocated batch of `(dst_slot, src_handle)` descriptor copies for a
/// dynamic table, flushed as one multi-range `CopyDescriptors` COM call.
pub(crate) struct CopyBatch {
    main: [std::mem::MaybeUninit<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>; Self::CAP],
    main_len: usize,
    twins: [std::mem::MaybeUninit<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>; Self::CAP],
    twin_len: usize,
    /// 本表失效淘汰的 `ListViews` 旧槽号；等本批 `CopyDescriptors` 刷出后再归还 `ListViews::free_slots`，
    /// 彻底消除失效分支的表内强刷 `batch.flush(self)` 并防止提前覆写未刷源槽位。
    deferred_free: Vec<u32>,
}

impl CopyBatch {
    const CAP: usize = 128;

    pub(crate) fn new() -> Self {
        Self {
            main: [const { std::mem::MaybeUninit::uninit() }; Self::CAP],
            main_len: 0,
            twins: [const { std::mem::MaybeUninit::uninit() }; Self::CAP],
            twin_len: 0,
            deferred_free: Vec::new(),
        }
    }

    #[inline]
    fn defer_free(&mut self, slot: u32) {
        self.deferred_free.push(slot);
    }

    #[inline]
    fn push_main(&mut self, heap: &HostHeap, dst: u32, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.main_len == Self::CAP {
            self.flush(heap);
        }
        self.main[self.main_len].write((dst, src));
        self.main_len += 1;
    }

    #[inline]
    fn push_twin(&mut self, heap: &HostHeap, dst: u32, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.twin_len == Self::CAP {
            self.flush(heap);
        }
        self.twins[self.twin_len].write((dst, src));
        self.twin_len += 1;
    }

    fn flush(&mut self, heap: &HostHeap) {
        if self.main_len > 0 || self.twin_len > 0 {
            // SAFETY: `0..self.main_len` 与 `0..self.twin_len` 均已通过 `MaybeUninit::write` 初始化。
            let main = unsafe {
                std::slice::from_raw_parts(
                    self.main.as_ptr().cast::<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>(),
                    self.main_len,
                )
            };
            let twins = unsafe {
                std::slice::from_raw_parts(
                    self.twins.as_ptr().cast::<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)>(),
                    self.twin_len,
                )
            };
            heap.copy_combined(main, twins);
            self.main_len = 0;
            self.twin_len = 0;
        }
    }

    /// 刷出本批全部待拷贝描述符，并立即将 `deferred_free` 安全归还当前已借用的 `views.free_slots`，
    /// 同时推进 `views.batch_seq` 以释放 `cbv_ring` 同批覆写保护。
    fn flush_with_views(&mut self, heap: &HostHeap, views: &mut ListViews) {
        self.flush(heap);
        reclaim_deferred_slots(&mut self.deferred_free, &mut views.free_slots, views.next_slot);
        views.batch_seq = views.batch_seq.wrapping_add(1).max(1);
    }

    /// 刷批完成后归还本表暂存的失效旧槽至当前线程 `ListViews::free_slots`（空时零 TLS 开销）。
    fn reclaim_deferred(&mut self) {
        if !self.deferred_free.is_empty() {
            reclaim_deferred_slots_to_tls(&mut self.deferred_free);
        }
    }
}

impl Drop for CopyBatch {
    fn drop(&mut self) {
        if !self.deferred_free.is_empty() {
            reclaim_deferred_slots_to_tls(&mut self.deferred_free);
        }
    }
}

/// 将已刷批次暂存的失效槽号归还 `free_slots`，自动忽略已因整清复位而越界（`>= next_slot`）的旧槽号。
#[inline]
fn reclaim_deferred_slots(deferred: &mut Vec<u32>, free_slots: &mut Vec<u32>, next_slot: u32) {
    for at in deferred.drain(..) {
        if at < next_slot {
            free_slots.push(at);
        }
    }
}

fn reclaim_deferred_slots_to_tls(deferred: &mut Vec<u32>) {
    if deferred.is_empty() {
        return;
    }
    let reclaimed = LIST_VIEWS
        .try_with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut()
                && let Some(views) = guard.as_mut()
            {
                reclaim_deferred_slots(deferred, &mut views.free_slots, views.next_slot);
                return true;
            }
            false
        })
        .unwrap_or(false);
    if !reclaimed && !deferred.is_empty() {
        let _ = LIST_VIEWS_DEFERRED_SPILL.try_with(|spill| {
            if let Ok(mut s) = spill.try_borrow_mut() {
                s.append(deferred);
                LIST_VIEWS_SPILL_NONEMPTY.with(|flag| flag.set(true));
            }
        });
    }
}

/// 计算非常量缓冲视图对应的 `shadow::buffer_epochs` 查表基址，供 `ListViews` 与 `FreshTable` 共享一致的失效口径。
pub(crate) fn buffer_lookup_addr(view: &View) -> Option<u64> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    let lookup_addr = if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        && address >= base
        && address - base < width.max(1)
    {
        base
    } else {
        address
    };
    Some(lookup_addr)
}

/// 判定 `ListViews` 命中带有 `mip_deferred` 标记的纹理视图时是否应补触发 `want_level`：
/// 返回 `(still_valid, new_mip_deferred)`：
/// - 空间仍不足：保持命中有效并保留 `mip_deferred = true` 等待后续重试；
/// - 空间已恢复且 `want_level` 推进了 `tex_desc_epoch`：返回 `(false, false)` 触发原位高 Mip 重建；
/// - 空间已恢复但 `want_level` 未推进代数（如受 `over_cap` 封顶）：若复查仍 `room_after` 则清 `mip_deferred = false` 避免同帧死循环重调。
fn eval_list_view_mip_retry(
    mip_deferred: bool,
    room_before: bool,
    prev_epoch: u64,
    retry: impl FnOnce() -> (u64, bool),
) -> (bool, bool) {
    if !mip_deferred || !room_before {
        return (true, mip_deferred);
    }
    let (epoch_after, room_after) = retry();
    if epoch_after != prev_epoch {
        (false, false)
    } else if room_after {
        (true, false)
    } else {
        (true, true)
    }
}

/// 帧级 `ListViews` 条目的零锁失效校验凭证。
#[derive(Clone, Copy)]
pub(crate) enum ListViewEpoch {
    None,
    Buffer {
        address: u64,
        epochs: (u64, u64, u64),
    },
    Texture {
        resource: usize,
        epoch: u64,
    },
}

/// `ListViews` 预解析后的底层目标，供 `draw.rs` 长期缓存（持有 `Weak<Shadow>` 不钉死空闲缓冲）。
#[derive(Clone)]
pub(crate) enum ResolvedTarget {
    None,
    Buffer {
        shadow: std::sync::Weak<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    Texture {
        resource: usize,
        first_mip: u32,
        unordered: bool,
        is_depth: bool,
    },
}

/// Pass 1 -> Pass 2 瞬态直传目标（对缓冲直接转移单次升级后的 `Arc<Shadow>`，免二次 `Weak::upgrade()`）。
pub(crate) enum ResolvedUse {
    None,
    Buffer {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    Texture {
        resource: usize,
        first_mip: u32,
        unordered: bool,
    },
}

/// [`HostHeap::make_listed_slot`] 返回结果。
pub(crate) enum ListedOutcome {
    Hit {
        slot_idx: u32,
        listed: Listed,
        resolved: Option<ResolvedUse>,
    },
    /// 常量缓冲不满足 direct CBV 条件（免二次 `view_from_words` / `shadow::find`）。
    ConstantCopy {
        address: u64,
        size: u32,
        shadow_absent: bool,
    },
    Fallback,
}

/// What is known of a record a list's tables hold, persisted across frames
/// ([`HostHeap::make_listed_slot`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// 是否为缓冲视图（校验 `buf_epoch` 且不受 `tested_depth` 翻转影响）。
    pub(crate) is_buffer: bool,
    /// 是否为深度/模板纹理（仅深度纹理受 `tested_depth` 翻转影响）。
    pub(crate) is_depth: bool,
    /// `0`: not a direct CBV; `1`: in-place CBV; `2`: card-backed shadow CBV
    /// (needs page-coalesced refresh once per recording/buf_epoch/write-gen).
    pub(crate) cbv_direct: u8,
    pub(crate) cbv_size: u32,
    /// `(recording_id, buf_or_tex_epoch, tested_depth_or_wgen, depth_hit)`，防跨帧/跨命令列表串号。
    pub(crate) ready: (u64, u64, usize, bool),
    /// 最近为之标记/镜像的 `(frame, heap_ptr, title_slot, used)`，按帧隔离防跨帧过期。
    pub(crate) tabled: Option<(u64, usize, u32, bool)>,
}

struct ListView {
    /// 紧缩记录键（`record_pack(words)`），供 `slot_idx` O(1) 直索核对防槽位复用串项。
    key: u64,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    /// `cbv_size == 0` 的 direct CBV 主槽复用预烘焙 `static_null_cbv`，无需在 `ListViews` 堆中写入 `h_main`。
    main_null_cbv: bool,
    kept: Kept,
    epoch: ListViewEpoch,
    resolved: ResolvedTarget,
    listed: Listed,
    /// 首次构造 `View::Placed` SRV 时副本首层高于视图首层（如受降级/上限延迟升清），需在显存恢复后补调 `want_level`。
    mip_deferred: bool,
    /// 最近命中的帧号，供跨帧惰性剪枝释放闲置 `Kept` COM 引用与 CPU 描述符槽。
    last_frame: u64,
}

/// `ListViews` 冷热分离存储：紧凑索引 `HashMap<u64, u32>`（单次乘法哈希、12 B/桶驻留 L2）
/// + 按 `at >> 1` 直索的 `slots: Vec<Option<ListView>>`，严格维持双向一致与 O(1) 回写。
#[derive(Default)]
struct ListViewStore {
    index: std::collections::HashMap<
        u64,
        u32,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    slots: Vec<Option<ListView>>,
}

impl ListViewStore {
    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[cfg(test)]
    #[inline]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[cfg(test)]
    #[inline]
    fn contains_key(&self, words: &[u32; 3]) -> bool {
        self.index.contains_key(&record_pack(*words))
    }

    #[inline]
    fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
    }

    #[inline]
    fn insert(&mut self, key: u64, entry: ListView) -> u32 {
        let slot_idx = entry.at >> 1;
        let idx = slot_idx as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        // 目标槽若残留另一键的旧项，先从索引摘除以维持严格双射。
        if let Some(evicted) = self.slots[idx].take()
            && evicted.key != key
            && self.index.get(&evicted.key).copied() == Some(slot_idx)
        {
            self.index.remove(&evicted.key);
        }
        // 若同键此前映射在另一槽位，清空旧槽保持双向一致。
        if let Some(prev_idx) = self.index.insert(key, slot_idx)
            && prev_idx != slot_idx
            && let Some(slot) = self.slots.get_mut(prev_idx as usize)
        {
            *slot = None;
        }
        self.slots[idx] = Some(entry);
        slot_idx
    }

    #[inline]
    fn remove(&mut self, key: u64) -> Option<ListView> {
        let slot_idx = self.index.remove(&key)?;
        self.slots.get_mut(slot_idx as usize).and_then(Option::take)
    }

    #[inline]
    fn get(&self, key: u64) -> Option<(u32, &ListView)> {
        let &slot_idx = self.index.get(&key)?;
        let entry = self.slots.get(slot_idx as usize)?.as_ref()?;
        Some((slot_idx, entry))
    }

    #[inline]
    fn get_mut(&mut self, key: u64) -> Option<(u32, &mut ListView)> {
        let &slot_idx = self.index.get(&key)?;
        let entry = self.slots.get_mut(slot_idx as usize)?.as_mut()?;
        Some((slot_idx, entry))
    }

    #[inline]
    fn get_at(&self, slot_idx: u32, key: u64) -> Option<&ListView> {
        if let Some(Some(entry)) = self.slots.get(slot_idx as usize)
            && entry.key == key
        {
            return Some(entry);
        }
        self.get(key).map(|(_, e)| e)
    }

    #[inline]
    fn update_listed_at(&mut self, slot_idx: u32, key: u64, listed: Listed) {
        if let Some(Some(entry)) = self.slots.get_mut(slot_idx as usize)
            && entry.key == key
        {
            entry.listed = listed;
            return;
        }
        if let Some((_, entry)) = self.get_mut(key) {
            entry.listed = listed;
        }
    }
}

const CBV_RING_SETS: usize = 4096;
const CBV_RING_WAYS: usize = 2;
const CBV_RING_ENTRIES: usize = CBV_RING_SETS * CBV_RING_WAYS;
const CBV_RING_TAG: u32 = 1 << 31;

#[inline]
fn cbv_ring_set(key: u64) -> usize {
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h ^ (h >> 32)) as usize) & (CBV_RING_SETS - 1)
}

struct CbvRingEntry {
    key: u64,
    at: u32,
    occupied: bool,
    main_null_cbv: bool,
    kept: Kept,
    epoch: ListViewEpoch,
    resolved: ResolvedTarget,
    listed: Listed,
    /// 最近写入未刷 `CopyBatch` 的批次序号，用于同批冲突淘汰前强制刷批保护。
    last_batch: u64,
    last_frame: u64,
}

impl CbvRingEntry {
    fn empty(at: u32) -> Self {
        Self {
            key: 0,
            at,
            occupied: false,
            main_null_cbv: false,
            kept: None,
            epoch: ListViewEpoch::None,
            resolved: ResolvedTarget::None,
            listed: Listed {
                kind: None,
                texture: false,
                is_buffer: true,
                is_depth: false,
                cbv_direct: 0,
                cbv_size: 0,
                ready: (0, 0, 0, false),
                tabled: None,
            },
            last_batch: 0,
            last_frame: 0,
        }
    }
}

/// 线程局部 8,192 槽（4,096 组 × 2 路）瞬态内联 CBV 环：
/// 将每帧滚动的动态 CBV 与稳态 `ListViewStore` 隔离，避免 `store` 膨胀越过软上限。
struct CbvRing {
    entries: Box<[CbvRingEntry]>,
    rr: Box<[u8]>,
}

impl CbvRing {
    fn new(base_slot: u32) -> Self {
        let entries = (0..CBV_RING_ENTRIES)
            .map(|i| CbvRingEntry::empty(base_slot + (i as u32) * 2))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            entries,
            rr: vec![0u8; CBV_RING_SETS].into_boxed_slice(),
        }
    }

    #[inline]
    fn slot_at(&self, ring_idx: usize) -> u32 {
        self.entries[ring_idx].at
    }

    #[inline]
    fn find(&self, key: u64) -> Option<&CbvRingEntry> {
        let base = cbv_ring_set(key) * CBV_RING_WAYS;
        let a = &self.entries[base];
        if a.occupied && a.key == key {
            return Some(a);
        }
        let b = &self.entries[base + 1];
        if b.occupied && b.key == key {
            return Some(b);
        }
        None
    }

    #[inline]
    fn find_mut(&mut self, key: u64) -> Option<(usize, &mut CbvRingEntry)> {
        let base = cbv_ring_set(key) * CBV_RING_WAYS;
        if self.entries[base].occupied && self.entries[base].key == key {
            return Some((base, &mut self.entries[base]));
        }
        if self.entries[base + 1].occupied && self.entries[base + 1].key == key {
            return Some((base + 1, &mut self.entries[base + 1]));
        }
        None
    }

    /// 选定 2-way 组内槽位并返回 `(ring_idx, needs_flush)`；优先空路，其次非本批活跃路，
    /// 仅当两路均在当前未刷批次中被引用时返回 `needs_flush = true` 提示调用方先刷批再覆写。
    #[inline]
    fn pick_victim(&mut self, key: u64, cur_batch: u64) -> (usize, bool) {
        let set = cbv_ring_set(key);
        let base = set * CBV_RING_WAYS;
        let a = &self.entries[base];
        if !a.occupied {
            return (base, false);
        }
        let b = &self.entries[base + 1];
        if !b.occupied {
            return (base + 1, false);
        }
        let a_busy = a.last_batch == cur_batch;
        let b_busy = b.last_batch == cur_batch;
        if !a_busy && b_busy {
            return (base, false);
        }
        if a_busy && !b_busy {
            return (base + 1, false);
        }
        let way = (self.rr[set] & 1) as usize;
        self.rr[set] ^= 1;
        let victim = base + way;
        (victim, self.entries[victim].last_batch == cur_batch)
    }

    #[inline]
    fn write(&mut self, ring_idx: usize, entry: CbvRingEntry) {
        self.entries[ring_idx] = entry;
    }

    #[inline]
    fn update_listed_at(&mut self, ring_idx: usize, key: u64, listed: Listed) {
        if let Some(entry) = self.entries.get_mut(ring_idx)
            && entry.occupied
            && entry.key == key
        {
            entry.listed = listed;
            return;
        }
        if let Some((_, entry)) = self.find_mut(key) {
            entry.listed = listed;
        }
    }

    fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            if e.occupied {
                e.occupied = false;
                e.key = 0;
                e.kept = None;
                e.resolved = ResolvedTarget::None;
                e.last_batch = 0;
                e.last_frame = 0;
            }
        }
        self.rr.fill(0);
    }

    /// 定期释放闲置超 `PRUNE_TIGHT_IDLE_FRAMES` 的 CBV `kept` COM 引用。
    fn prune_stale(&mut self, frame: u64) {
        for e in self.entries.iter_mut() {
            if e.occupied
                && e.last_frame != frame
                && list_view_expired(frame, e.last_frame, ListViews::PRUNE_TIGHT_IDLE_FRAMES)
            {
                e.occupied = false;
                e.key = 0;
                e.kept = None;
                e.resolved = ResolvedTarget::None;
            }
        }
    }
}

/// 与 `shadow::BUFFER_CHUNK_SHIFT`（4 MiB 分片粒度）一致。
const CBV_SHADOW_CHUNK_SHIFT: u32 = 22;

#[derive(Default)]
struct CbvShadowEntry {
    start: u64,
    end: u64,
    chunk: u64,
    epochs: (u64, u64, u64),
    shadow: std::sync::Weak<crate::shadow::Shadow>,
}

/// 线程局部 16 槽常量缓冲 `Shadow` 缓存（仅驻留 TLS `ListViews`，零 `State`/`List` 内存）：
/// 缓存 `shadow.in_place() || shadow.carded()` 且单 4 MiB 分片内的常量缓冲区间，命中严格核验
/// `chunk`、`buffer_epochs(address)`、`Weak::upgrade()` 与 `!is_invalidated()`。
#[derive(Default)]
struct CbvShadowCache {
    entries: [CbvShadowEntry; 16],
    next: usize,
}

impl CbvShadowCache {
    #[inline]
    fn clear(&mut self) {
        for e in &mut self.entries {
            *e = CbvShadowEntry::default();
        }
        self.next = 0;
    }

    #[inline]
    fn lookup_cached(
        &self,
        address: u64,
        size: u32,
        cur_epochs: (u64, u64, u64),
    ) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        let len = u64::from(size).max(1);
        let req_end = address.checked_add(len)?;
        let chunk = address >> CBV_SHADOW_CHUNK_SHIFT;
        if ((req_end - 1) >> CBV_SHADOW_CHUNK_SHIFT) != chunk {
            return None;
        }
        for e in &self.entries {
            if e.end != 0
                && e.chunk == chunk
                && address >= e.start
                && req_end <= e.end
                && e.epochs == cur_epochs
                && let Some(sh) = e.shadow.upgrade()
                && !sh.is_invalidated()
            {
                return Some(sh);
            }
        }
        None
    }

    #[inline]
    fn insert_entry(
        &mut self,
        address: u64,
        size: u32,
        cur_epochs: (u64, u64, u64),
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
    ) {
        let (start, span_len) = shadow.span();
        let Some(end) = start.checked_add(span_len) else {
            return;
        };
        let len = u64::from(size).max(1);
        let Some(req_end) = address.checked_add(len) else {
            return;
        };
        if address < start || req_end > end {
            return;
        }
        let chunk = address >> CBV_SHADOW_CHUNK_SHIFT;
        if ((req_end - 1) >> CBV_SHADOW_CHUNK_SHIFT) != chunk {
            return;
        }
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.end == end && e.start == start && e.chunk == chunk)
        {
            existing.epochs = cur_epochs;
            existing.shadow = std::sync::Arc::downgrade(shadow);
            return;
        }
        let slot = self.next & (self.entries.len() - 1);
        self.next = self.next.wrapping_add(1);
        self.entries[slot] = CbvShadowEntry {
            start,
            end,
            chunk,
            epochs: cur_epochs,
            shadow: std::sync::Arc::downgrade(shadow),
        };
    }

    fn lookup_or_find(
        &mut self,
        address: u64,
        size: u32,
        cur_epochs: (u64, u64, u64),
    ) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        if let Some(sh) = self.lookup_cached(address, size, cur_epochs) {
            return Some(sh);
        }
        let sh = crate::shadow::find(address, u64::from(size))?;
        if sh.in_place() || sh.carded() {
            // `shadow::find` 新建就地或卡端副本可能推进分片代数，重采当前代数免首拍二次 miss；
            // 若采样前副本已并发拆除，放弃入缓存。
            let fresh_epochs = crate::shadow::buffer_epochs(address);
            if !sh.is_invalidated() {
                self.insert_entry(address, size, fresh_epochs, &sh);
            }
        }
        Some(sh)
    }
}

#[inline]
fn should_prune_list_views(frame: u64, last_prune: u64, len: usize) -> bool {
    if frame == last_prune {
        return false;
    }
    let elapsed = frame.saturating_sub(last_prune);
    if len > ListViews::PRUNE_SOFT_LIMIT {
        elapsed >= ListViews::PRUNE_SOFT_INTERVAL_FRAMES
    } else {
        elapsed >= ListViews::PRUNE_INTERVAL_FRAMES
    }
}

#[inline]
fn list_view_expired(frame: u64, last_frame: u64, max_idle: u64) -> bool {
    frame.saturating_sub(last_frame) > max_idle
}

#[inline]
fn is_transient_cbv(key: u64, v: &ListView) -> bool {
    v.listed.cbv_direct != 0
        || v.listed.kind == Some(victory_shader::native::ResourceType::Cbv)
        || ((key >> 32) as u32 >> super::KIND_SHIFT) == super::CONSTANT
}

/// 跨帧惰性剪枝核心实现（严格维护 `index` 与 `slots` 双向一致）：
/// - 第一遍：无锁淘汰失活记录（`!is_view_live`）、已回收或已置失效的缓冲（`upgrade().is_none_or(is_invalidated)`）与超 `PRUNE_IDLE_FRAMES`（120 帧）条目；
/// - 第二遍（仅当清理后仍超 `PRUNE_SOFT_LIMIT`）：保护当帧条目（`last_frame == frame`），优先回收 2 帧未命中的瞬态 CBV 与超 `PRUNE_TIGHT_IDLE_FRAMES`（16 帧）闲置条目。
fn prune_list_view_store(
    store: &mut ListViewStore,
    free_slots: &mut Vec<u32>,
    frame: u64,
    is_live: impl Fn([u32; 3]) -> bool,
) {
    let slots = &mut store.slots;
    store.index.retain(|&key, &mut slot_idx| {
        let Some(v) = slots.get(slot_idx as usize).and_then(Option::as_ref) else {
            return false;
        };
        let buf_dead = matches!(
            &v.resolved,
            ResolvedTarget::Buffer { shadow, .. }
                if shadow.upgrade().is_none_or(|sh| sh.is_invalidated())
        );
        let dead = !is_live(record_unpack(key)) || buf_dead;
        let expired = v.last_frame != frame
            && list_view_expired(frame, v.last_frame, ListViews::PRUNE_IDLE_FRAMES);
        if dead || expired {
            if let Some(old) = slots.get_mut(slot_idx as usize).and_then(Option::take) {
                free_slots.push(old.at);
            }
            false
        } else {
            true
        }
    });
    if store.index.len() > ListViews::PRUNE_SOFT_LIMIT {
        let slots = &mut store.slots;
        store.index.retain(|&key, &mut slot_idx| {
            let Some(v) = slots.get(slot_idx as usize).and_then(Option::as_ref) else {
                return false;
            };
            if v.last_frame == frame {
                return true;
            }
            let transient = is_transient_cbv(key, v)
                && frame.saturating_sub(v.last_frame) >= ListViews::PRUNE_TRANSIENT_CBV_IDLE_FRAMES;
            let tight_expired = list_view_expired(frame, v.last_frame, ListViews::PRUNE_TIGHT_IDLE_FRAMES);
            if transient || tight_expired {
                if let Some(old) = slots.get_mut(slot_idx as usize).and_then(Option::take) {
                    free_slots.push(old.at);
                }
                false
            } else {
                true
            }
        });
    }
}

/// 槽位耗尽（`next_slot + 2 > SLOTS`）时的恢复策略：先剪枝尝试回收 `free_slots` 保留稳定缓存；
/// 仅当剪枝后 `free_slots` 仍空时兜底整表清零归位。返回 `true` 表示已产出可复用 `free_slots`。
fn recover_list_views_when_full(
    store: &mut ListViewStore,
    free_slots: &mut Vec<u32>,
    next_slot: &mut u32,
    last_prune_frame: &mut u64,
    frame: u64,
    is_live: impl Fn([u32; 3]) -> bool,
) -> bool {
    prune_list_view_store(store, free_slots, frame, is_live);
    *last_prune_frame = frame;
    if !free_slots.is_empty() {
        true
    } else {
        store.clear();
        free_slots.clear();
        *next_slot = 0;
        false
    }
}

/// 跨帧持久化线程局部 CPU 描述符缓存（仅紧急回收或剪枝仍无法腾出槽位时整清，常规跨帧通过无锁校验复用并按帧惰性剪枝释放闲置 `Kept` 引用），
/// 彻底避免每帧在 4 条 `victory-list` 线程上重建全部稳定 CBV/SRV/UAV。
pub(crate) struct ListViews {
    frame: u64,
    last_prune_frame: u64,
    reclaim_gen: u64,
    batch_seq: u64,
    next_slot: u32,
    free_slots: Vec<u32>,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    store: ListViewStore,
    cbv_ring: CbvRing,
    cbv_shadows: CbvShadowCache,
}

impl ListViews {
    const SLOTS: u32 = 32768;
    const CBV_RING_SLOTS: u32 = (CBV_RING_ENTRIES * 2) as u32;
    const TOTAL_SLOTS: u32 = Self::SLOTS + Self::CBV_RING_SLOTS;
    const PRUNE_INTERVAL_FRAMES: u64 = 16;
    const PRUNE_SOFT_INTERVAL_FRAMES: u64 = 2;
    const PRUNE_IDLE_FRAMES: u64 = 120;
    const PRUNE_SOFT_LIMIT: usize = 12_288;
    const PRUNE_TIGHT_IDLE_FRAMES: u64 = 16;
    const PRUNE_TRANSIENT_CBV_IDLE_FRAMES: u64 = 2;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::TOTAL_SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            LIST_VIEWS_RANGE.with(|r| r.set((start, start + step * Self::TOTAL_SLOTS as usize)));
            Some(ListViews {
                frame: 0,
                last_prune_frame: 0,
                reclaim_gen: 0,
                batch_seq: 1,
                next_slot: 0,
                free_slots: Vec::new(),
                heap,
                step,
                start,
                store: ListViewStore::default(),
                cbv_ring: CbvRing::new(Self::SLOTS),
                cbv_shadows: CbvShadowCache::default(),
            })
        }
    }

    #[inline]
    fn slot_handle(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::TOTAL_SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }

    #[inline]
    fn get(&self, words: &[u32; 3]) -> Option<&ListView> {
        self.store.get(record_pack(*words)).map(|(_, e)| e)
    }

    #[inline]
    fn get_at(&self, slot_idx: u32, words: [u32; 3]) -> Option<&ListView> {
        self.store.get_at(slot_idx, record_pack(words))
    }

    /// Pass 2 O(1) 槽位直索回写 `Listed` 元数据（校验键一致，失配自动回退索引查表；自动分派 `cbv_ring` 与 `store`）。
    #[inline]
    pub(crate) fn update_listed_at(&mut self, slot_idx: u32, words: [u32; 3], listed: Listed) {
        let key = record_pack(words);
        if slot_idx & CBV_RING_TAG != 0 {
            self.cbv_ring
                .update_listed_at((slot_idx & !CBV_RING_TAG) as usize, key, listed);
        } else {
            self.store.update_listed_at(slot_idx, key, listed);
        }
    }

    /// 按需在 Pass 2 将 `ListViews` 已缓存条目的 `ResolvedTarget` 升级为 `ResolvedUse`
    /// （仅当 Pass 1 免升级后、同表前置槽位推进了列表代数时触发）。
    pub(crate) fn upgrade_resolved_at(&self, slot_idx: u32, words: [u32; 3]) -> Option<ResolvedUse> {
        let key = record_pack(words);
        let target = if slot_idx & CBV_RING_TAG != 0 {
            let e = self.cbv_ring.entries.get((slot_idx & !CBV_RING_TAG) as usize)?;
            if !e.occupied || e.key != key {
                return None;
            }
            &e.resolved
        } else {
            let e = self.store.get_at(slot_idx, key)?;
            &e.resolved
        };
        match target {
            ResolvedTarget::None => Some(ResolvedUse::None),
            ResolvedTarget::Buffer { shadow, address, len } => {
                let sh = shadow.upgrade().filter(|s| !s.is_invalidated())?;
                Some(ResolvedUse::Buffer { shadow: sh, address: *address, len: *len })
            }
            ResolvedTarget::Texture { resource, first_mip, unordered, .. } => {
                Some(ResolvedUse::Texture {
                    resource: *resource,
                    first_mip: *first_mip,
                    unordered: *unordered,
                })
            }
        }
    }

    /// 跨帧惰性剪枝：回收死视图、失活缓冲、超期条目及软上限压力下的瞬态 CBV。
    fn prune_stale(&mut self, frame: u64) {
        prune_list_view_store(&mut self.store, &mut self.free_slots, frame, |k| {
            super::is_view_live(k[1], k[2])
        });
        self.cbv_ring.prune_stale(frame);
        self.last_prune_frame = frame;
    }

    /// 槽位将满时优先剪枝复用 `free_slots`，仅当剪枝后仍无空槽时整表清零。
    fn recover_when_full(&mut self) -> bool {
        recover_list_views_when_full(
            &mut self.store,
            &mut self.free_slots,
            &mut self.next_slot,
            &mut self.last_prune_frame,
            self.frame,
            |k| super::is_view_live(k[1], k[2]),
        )
    }
}

/// 无锁窥视当前线程 `ListViews` 中已缓存记录的预解析目标与失效凭证（供多 PSO `FreshTable` 复用，免二次解析）。
pub(crate) fn peek_list_view_resolved(words: [u32; 3]) -> Option<(ResolvedTarget, ListViewEpoch, bool)> {
    LIST_VIEWS
        .try_with(|cell| {
            let guard = cell.try_borrow().ok()?;
            let views = guard.as_ref()?;
            let key = record_pack(words);
            if (words[2] >> super::KIND_SHIFT) == super::CONSTANT {
                let made = views.cbv_ring.find(key)?;
                return Some((made.resolved.clone(), made.epoch, false));
            }
            let (_, made) = views.store.get(key)?;
            Some((made.resolved.clone(), made.epoch, made.mip_deferred))
        })
        .ok()
        .flatten()
}

/// `mirror_buffer_batch` 微批加锁提交上限（8 槽/批），将 3 条 `victory-views` 与 `heap-sync` 之间的
/// `Made` 分片锁碰撞概率由 64 槽大锁批的 ~25% 压至 <1%，同时保持单批 `CopyDescriptors` 摊薄收益。
const HBP_LOCK_BATCH: usize = 8;

#[inline]
fn hbp_chunk_len(remaining: usize) -> usize {
    remaining.min(HBP_LOCK_BATCH)
}

#[inline]
fn hbp_words_set(words: [u32; 3]) -> usize {
    let h = (u64::from(words[1]) | (u64::from(words[2]) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 55) as usize) & (HbpBufCache::SETS - 1)
}

#[inline]
fn hbp_semantic_set(k: HbpSemanticKey) -> usize {
    let mut h = (k.shadow_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= k.offset_bytes.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= k.byte_len.wrapping_mul(0x94D0_49BB_1331_11EB);
    let meta = (u64::from(k.fmt) << 32)
        | (u64::from(k.stride) << 2)
        | (u64::from(k.raw) << 1)
        | u64::from(k.is_uav);
    h ^= meta.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 27)) as usize) & (HbpBufCache::SETS - 1)
}

/// `HbpStage` 线程局部 2048 槽（512 sets × 4 ways）缓冲视图缓存条目：
/// 仅持有 `Weak<Shadow>`（零强 COM 引用，绝不钉死已淘汰/空闲 D3D12 缓冲），
/// 同时支持精确 `words[12]` 一级命中与解析后 `HbpSemanticKey` 二级语义复用，
/// 命中时严格校验 `is_view_live` + 分片 `buffer_epochs` + `Weak::upgrade()` + `!is_invalidated()`。
#[derive(Default)]
struct HbpBufCacheEntry {
    words: [u32; 3],
    sem_key: HbpSemanticKey,
    sem_valid: bool,
    has_twin: bool,
    twins_built: bool,
    is_uav: bool,
    lookup_addr: u64,
    buf_epochs: (u64, u64, u64),
    shadow: std::sync::Weak<crate::shadow::Shadow>,
    address: u64,
    len: u64,
}

struct HbpBufCache {
    reclaim_gen: u64,
    entries: Box<[HbpBufCacheEntry]>,
    rr: Box<[u8]>,
    sem_index: Box<[u16]>,
    sem_rr: Box<[u8]>,
}

impl HbpBufCache {
    const SETS: usize = 512;
    const WAYS: usize = 4;
    const CAP: usize = Self::SETS * Self::WAYS;

    fn new() -> Self {
        Self {
            reclaim_gen: LIST_VIEWS_RECLAIM_GEN.load(std::sync::atomic::Ordering::Acquire),
            entries: (0..Self::CAP).map(|_| HbpBufCacheEntry::default()).collect(),
            rr: vec![0u8; Self::SETS].into_boxed_slice(),
            sem_index: vec![u16::MAX; Self::CAP].into_boxed_slice(),
            sem_rr: vec![0u8; Self::SETS].into_boxed_slice(),
        }
    }

    #[inline]
    fn sync_reclaim(&mut self) {
        let reclaim = LIST_VIEWS_RECLAIM_GEN.load(std::sync::atomic::Ordering::Acquire);
        if self.reclaim_gen != reclaim {
            self.reclaim_gen = reclaim;
            for e in self.entries.iter_mut() {
                *e = HbpBufCacheEntry::default();
            }
            self.sem_index.fill(u16::MAX);
            self.rr.fill(0);
            self.sem_rr.fill(0);
        }
    }

    #[inline]
    fn lookup(
        &self,
        words: [u32; 3],
        need_twins: bool,
        is_live: impl Fn([u32; 3]) -> bool,
    ) -> Option<(usize, bool, BufferResolved, bool)> {
        let base = hbp_words_set(words) * Self::WAYS;
        for way in 0..Self::WAYS {
            let idx = base + way;
            let e = &self.entries[idx];
            if e.words != words || (need_twins && !e.twins_built) {
                continue;
            }
            if !is_live(words) || crate::shadow::buffer_epochs(e.lookup_addr) != e.buf_epochs {
                continue;
            }
            let Some(sh) = e.shadow.upgrade() else {
                continue;
            };
            if sh.is_invalidated() {
                continue;
            }
            return Some((idx, e.has_twin, (sh, e.address, e.len), e.is_uav));
        }
        None
    }

    /// 二级语义键复用查找：严格校验当前视图存活、`lookup_addr` 与缓存项 `buffer_epochs` 均未变化、
    /// 以及 `Weak::upgrade()` 指向完全相同的存活 `Arc<Shadow>`，杜绝重映射 ABA 后直接复用 `HbpStage` 描述符。
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn lookup_semantic(
        &self,
        sem_key: HbpSemanticKey,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        words: [u32; 3],
        lookup_addr: u64,
        buf_epochs: (u64, u64, u64),
        need_twins: bool,
        is_live: impl Fn([u32; 3]) -> bool,
    ) -> Option<(usize, bool)> {
        if !is_live(words) || crate::shadow::buffer_epochs(lookup_addr) != buf_epochs {
            return None;
        }
        let base = hbp_semantic_set(sem_key) * Self::WAYS;
        for way in 0..Self::WAYS {
            let raw_slot = self.sem_index[base + way];
            if raw_slot == u16::MAX {
                continue;
            }
            let idx = raw_slot as usize;
            let e = &self.entries[idx];
            if !e.sem_valid || e.sem_key != sem_key || (need_twins && !e.twins_built) {
                continue;
            }
            if crate::shadow::buffer_epochs(e.lookup_addr) != e.buf_epochs {
                continue;
            }
            let Some(cached_sh) = e.shadow.upgrade() else {
                continue;
            };
            if !std::sync::Arc::ptr_eq(&cached_sh, shadow) || cached_sh.is_invalidated() {
                continue;
            }
            return Some((idx, e.has_twin));
        }
        None
    }

    /// 在 4-way 组内挑选未被本批钉住（`pinned`）的写入槽位：优先同 `words` 覆盖，其次空槽或已死亡 `Weak` 槽，再轮转淘汰。
    #[inline]
    fn pick_victim(&mut self, words: [u32; 3], pinned: &[u64; Self::CAP / 64]) -> Option<usize> {
        let set = hbp_words_set(words);
        let base = set * Self::WAYS;
        let is_pinned = |idx: usize| (pinned[idx >> 6] & (1u64 << (idx & 63))) != 0;
        for way in 0..Self::WAYS {
            let idx = base + way;
            if !is_pinned(idx) && self.entries[idx].words == words {
                return Some(idx);
            }
        }
        for way in 0..Self::WAYS {
            let idx = base + way;
            if !is_pinned(idx)
                && (self.entries[idx].words[0] == 0 || self.entries[idx].shadow.strong_count() == 0)
            {
                return Some(idx);
            }
        }
        let start = (self.rr[set] as usize) & (Self::WAYS - 1);
        for step in 0..Self::WAYS {
            let way = (start + step) & (Self::WAYS - 1);
            let idx = base + way;
            if !is_pinned(idx) {
                self.rr[set] = ((way + 1) & (Self::WAYS - 1)) as u8;
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn store(&mut self, idx: usize, entry: HbpBufCacheEntry) {
        let sem_opt = entry.sem_valid.then_some(entry.sem_key);
        self.entries[idx] = entry;
        if let Some(sem_key) = sem_opt {
            let sem_set = hbp_semantic_set(sem_key);
            let sem_base = sem_set * Self::WAYS;
            let target = idx as u16;
            for way in 0..Self::WAYS {
                if self.sem_index[sem_base + way] == target {
                    return;
                }
            }
            for way in 0..Self::WAYS {
                let cur = self.sem_index[sem_base + way];
                if cur == u16::MAX {
                    self.sem_index[sem_base + way] = target;
                    return;
                }
                let ce = &self.entries[cur as usize];
                if !ce.sem_valid
                    || hbp_semantic_set(ce.sem_key) != sem_set
                    || ce.shadow.strong_count() == 0
                {
                    self.sem_index[sem_base + way] = target;
                    return;
                }
            }
            let way = (self.sem_rr[sem_set] as usize) & (Self::WAYS - 1);
            self.sem_rr[sem_set] = ((way + 1) & (Self::WAYS - 1)) as u8;
            self.sem_index[sem_base + way] = target;
        }
    }

    #[inline]
    fn clear_slot(&mut self, idx: usize) {
        self.entries[idx] = HbpBufCacheEntry::default();
    }
}

/// `heap_buffer_pass` 专用线程局部 CPU 非着色器可见暂存 + 2048 槽 4-way 复用堆：
/// 前 128 槽供同批碰撞/不可缓存项暂存，后 4096 槽支撑 2048 项 `HbpBufCache`（每项主槽 + raw twin）。
struct HbpStage {
    heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    cache: HbpBufCache,
}

impl HbpStage {
    const MAX_SLOTS: usize = 64;
    const CACHE_BASE: u32 = (Self::MAX_SLOTS * 2) as u32;
    const TOTAL_SLOTS: u32 = Self::CACHE_BASE + (HbpBufCache::CAP * 2) as u32;

    fn new() -> Option<Self> {
        let host = host()?;
        // SAFETY: 纯 CPU 非着色器可见描述符堆创建。
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::TOTAL_SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            HBP_STAGE_RANGE.with(|r| r.set((start, start + step * Self::TOTAL_SLOTS as usize)));
            Some(Self { heap, start, step, cache: HbpBufCache::new() })
        }
    }

    #[inline]
    fn slot_handle(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::TOTAL_SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }

    #[inline]
    fn cache_main_handle(&self, cache_idx: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.slot_handle(Self::CACHE_BASE + cache_idx as u32 * 2)
    }

    #[inline]
    fn cache_twin_handle(&self, cache_idx: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.slot_handle(Self::CACHE_BASE + cache_idx as u32 * 2 + 1)
    }
}

static LIST_VIEWS_RECLAIM_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 紧急内存回收时推进全局代计数，促使各线程 `ListViews` 在下次访问时立刻释放持有的 `Kept` COM 引用。
pub(crate) fn bump_list_views_reclaim() {
    LIST_VIEWS_RECLAIM_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
    /// `(start, end)` CPU handle range of this thread's non-shader-visible `ListViews` heap,
    /// readable without borrowing `LIST_VIEWS` so `move_raw` can safely patch unaligned raw twins
    /// built in `make_listed_slot` instead of zeroing them to `null_buffer_view`.
    static LIST_VIEWS_RANGE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// 若 `CopyBatch` 在 `LIST_VIEWS` 仍被借用或未初始化时析构，暂存其未归还的失效槽号，待下次 `with_list_views` 统一吸收。
    static LIST_VIEWS_DEFERRED_SPILL: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    static LIST_VIEWS_SPILL_NONEMPTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HBP_STAGE: std::cell::RefCell<Option<HbpStage>> = const { std::cell::RefCell::new(None) };
    static HBP_STAGE_RANGE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// 整张动态描述符表循环外单次借用线程局部跨帧 `ListViews`：
/// 仅在紧急回收代数变化或帧号回退时整表清空，常规跨帧持续复用并按周期惰性剪枝释放闲置条目。
pub(crate) fn with_list_views<R>(enabled: bool, f: impl FnOnce(Option<&mut ListViews>) -> R) -> R {
    if !enabled {
        return f(None);
    }
    LIST_VIEWS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = ListViews::new();
        }
        if let Some(views) = guard.as_mut() {
            let frame = crate::frame::current();
            let reclaim = LIST_VIEWS_RECLAIM_GEN.load(std::sync::atomic::Ordering::Acquire);
            if views.reclaim_gen != reclaim || frame < views.frame {
                views.frame = frame;
                views.last_prune_frame = frame;
                views.reclaim_gen = reclaim;
                views.batch_seq = views.batch_seq.wrapping_add(1).max(1);
                views.store.clear();
                views.cbv_ring.clear();
                views.cbv_shadows.clear();
                views.free_slots.clear();
                views.next_slot = 0;
                if LIST_VIEWS_SPILL_NONEMPTY.with(std::cell::Cell::get) {
                    LIST_VIEWS_DEFERRED_SPILL.with(|s| s.borrow_mut().clear());
                    LIST_VIEWS_SPILL_NONEMPTY.with(|f| f.set(false));
                }
            } else {
                views.frame = frame;
                views.batch_seq = views.batch_seq.wrapping_add(1).max(1);
                if LIST_VIEWS_SPILL_NONEMPTY.with(std::cell::Cell::get) {
                    LIST_VIEWS_DEFERRED_SPILL.with(|s| {
                        reclaim_deferred_slots(
                            &mut s.borrow_mut(),
                            &mut views.free_slots,
                            views.next_slot,
                        );
                    });
                    LIST_VIEWS_SPILL_NONEMPTY.with(|f| f.set(false));
                }
                if should_prune_list_views(frame, views.last_prune_frame, views.store.len()) {
                    views.prune_stale(frame);
                }
            }
        }
        f(guard.as_mut())
    })
}

/// True when `at` belongs to one of this thread's private CPU-only descriptor heaps
/// (`staged(false, 1)`, `ListViews`, or `HbpStage`), where `move_raw` may safely patch the AMD descriptor.
#[inline]
fn is_cpu_staged_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    if staged(false, 1).is_some_and(|s| s.ptr == at.ptr) {
        return true;
    }
    let (start, end) = LIST_VIEWS_RANGE.with(std::cell::Cell::get);
    if start != 0 && at.ptr >= start && at.ptr < end {
        return true;
    }
    let (h_start, h_end) = HBP_STAGE_RANGE.with(std::cell::Cell::get);
    h_start != 0 && at.ptr >= h_start && at.ptr < h_end
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}