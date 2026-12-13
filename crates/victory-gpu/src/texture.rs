//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    /// The title texture's shape, for `crate::texstore`.
    shape: crate::texstore::Shape,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a list's prelude last
    /// uploaded it, and whether one has uploaded it at all: a list's prelude
    /// records `CopyTextureRegion` at submission time (after `refresh()`)
    /// only when `!uploaded || dirty`.
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// 是否已在关闭期异步预刷队列或工作线程中（无锁 CAS 去重，避免同帧多列表重复投递）。
    pre_queued: std::sync::atomic::AtomicBool,
    /// 最近一次有效异步预刷完成时的帧号（`u64::MAX` 表示无），供调度层轻量估权。
    pre_done_frame: std::sync::atomic::AtomicU64,
    /// 最近一次有效异步预刷快照时的 `PRE_WRITE_SEQ`（0 表示无）。
    pre_done_seq: std::sync::atomic::AtomicU64,
}

/// 局部映射纹理在无页重映射变化时的常规复检冷却帧数。
const PARTIAL_RECHECK_FRAMES: u64 = 30;
/// 局部映射纹理检测到 `watch::remap_epoch()` 递增时的最短防抖帧数。
const PARTIAL_REMAP_DEBOUNCE_FRAMES: u64 = 2;

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The last attempted conversion failed. A new upload must wait for a retry.
    incomplete: bool,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// 上次读取局部映射纹理时观测到的 `watch::remap_epoch()`。
    partial_remap_epoch: u64,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// 关闭期异步预刷完成时的帧号（`None` 表示尚无有效同帧预刷）。
    pre_frame: Option<u64>,
    /// 异步预刷开始前记录的 `watch::changes()` 映射变更戳。
    pre_changes: u64,
    /// 异步预刷开始前记录的 `watch::remap_epoch()`。
    pre_remap_epoch: u64,
    /// 异步预刷开始前记录的客体写失效序号（`PRE_WRITE_SEQ`）。
    pre_write_seq: u64,
    /// 异步预刷在当帧是否已完成完整内容校验/转换（含首刷、`hot`、`turn` 或脏重刷）。
    pre_verified: bool,
}

impl Last {
    /// 记录同帧异步预刷快照，供提交线程 O(1) 判定是否可直接短路。
    fn note_prerefresh(
        &mut self,
        frame: u64,
        changes: u64,
        remap_epoch: u64,
        write_seq: u64,
        verified: bool,
    ) {
        self.pre_frame = Some(frame);
        self.pre_changes = changes;
        self.pre_remap_epoch = remap_epoch;
        self.pre_write_seq = write_seq;
        self.pre_verified = verified;
    }

    fn clear_prerefresh(&mut self) {
        self.pre_frame = None;
        self.pre_changes = 0;
        self.pre_remap_epoch = 0;
        self.pre_write_seq = 0;
        self.pre_verified = false;
    }

    /// 校验当帧是否存在未被映射变更或客体写入失效的完整异步预刷快照。
    fn prerefresh_valid(
        &self,
        frame: u64,
        changes: u64,
        remap_epoch: u64,
        invalidated: bool,
    ) -> bool {
        !self.incomplete
            && self.pre_frame == Some(frame)
            && self.pre_changes == changes
            && self.pre_remap_epoch == remap_epoch
            && !invalidated
    }
    /// 判断局部映射纹理在 `frame` 与 `remap_epoch` 下是否仍应跳过复检：
    /// 若期间 `remap_epoch` 推进且距上次读取至少间隔 `PARTIAL_REMAP_DEBOUNCE_FRAMES` 帧，
    /// 立即提前结束 30 帧盲等以加速流式高 mip 升清。
    fn partial_skip(&self, frame: u64, remap_epoch: u64) -> bool {
        let Some(at) = self.partial else {
            return false;
        };
        if frame < at.saturating_add(PARTIAL_REMAP_DEBOUNCE_FRAMES) {
            return true;
        }
        if remap_epoch != self.partial_remap_epoch {
            return false;
        }
        frame < at.saturating_add(PARTIAL_RECHECK_FRAMES)
    }

    fn note_partial(&mut self, frame: u64, remap_epoch: u64) {
        self.partial = Some(frame);
        self.partial_remap_epoch = remap_epoch;
    }

    fn clear_partial(&mut self) {
        self.partial = None;
        self.partial_remap_epoch = 0;
    }

    /// True when this call produced a new complete staging image.
    /// Write-watched memory has no digest and always converts when due.
    fn convert(&mut self, hash: Option<Digest>, convert: impl FnOnce() -> bool) -> bool {
        if hash.is_some() && self.hash == hash {
            return false;
        }
        self.incomplete = !convert();
        if self.incomplete {
            self.hash = None;
            self.asked = 0;
            return false;
        }
        self.hash = hash;
        true
    }

    /// Claims an upload for the prelude only when the last conversion finished.
    fn claim(
        &self,
        uploaded: &std::sync::atomic::AtomicBool,
        dirty: &std::sync::atomic::AtomicBool,
    ) -> Option<bool> {
        use std::sync::atomic::Ordering::AcqRel;
        if self.incomplete {
            return None;
        }
        let was_uploaded = uploaded.swap(true, AcqRel);
        let was_dirty = dirty.swap(false, AcqRel);
        (!was_uploaded || was_dirty).then_some(!was_uploaded)
    }
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `STAGING` 64 分片 `RwLock` 哈希表：热命中仅持单分片读锁，未命中在锁外完成布局与缓冲分配后再持单分片写锁 double-check 插入。
const STAGING_SHARDS: usize = 64;

#[inline]
fn staging_shard_index(resource: usize) -> usize {
    ((resource.wrapping_mul(0x9E37_79B9_7F4A_7C15usize)) >> (usize::BITS - 6)) & (STAGING_SHARDS - 1)
}

enum InsertAction {
    /// 保留表中现有项并返回现有项（调用方在锁外释放候选值）。
    KeepExisting,
    /// 保留表中更新的现有项，不覆写表，但返回候选值供调用方自用。
    KeepExistingReturnNew,
    /// 用候选值覆写表项（调用方在锁外释放被替换的旧项）。
    Replace,
}

struct ShardedMap<V> {
    shards: [std::sync::RwLock<crate::host::ByCopy<V>>; STAGING_SHARDS],
    /// 本映射 64 分片当前条目总数的无锁原子镜像（按实例隔离，避免单测污染全局 `STAGING` 统计）。
    kept: std::sync::atomic::AtomicU64,
}

impl<V> ShardedMap<V> {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| std::sync::RwLock::new(crate::host::ByCopy::default())),
            kept: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    #[inline]
    fn len(&self) -> u64 {
        self.kept.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    fn shard(&self, key: usize) -> &std::sync::RwLock<crate::host::ByCopy<V>> {
        &self.shards[staging_shard_index(key)]
    }

    fn contains(&self, key: usize) -> bool {
        self.shard(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key)
    }

    fn remove(&self, key: usize) -> Option<V> {
        let removed = self
            .shard(key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        if removed.is_some() {
            self.kept.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        removed
    }
}

impl<V: Clone> ShardedMap<V> {
    fn get_cloned(&self, key: usize) -> Option<V> {
        self.shard(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    }

    fn insert_double_checked<F>(&self, key: usize, candidate: V, decide: F) -> (V, Option<V>)
    where
        F: FnOnce(&V, &V) -> InsertAction,
    {
        let mut map = self.shard(key).write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            return match decide(existing, &candidate) {
                InsertAction::KeepExisting => (existing.clone(), Some(candidate)),
                InsertAction::KeepExistingReturnNew => (candidate, None),
                InsertAction::Replace => {
                    let prev = map.insert(key, candidate.clone());
                    (candidate, prev)
                }
            };
        }
        map.insert(key, candidate.clone());
        self.kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (candidate, None)
    }
}

static STAGING: std::sync::OnceLock<ShardedMap<Arc<Staging>>> = std::sync::OnceLock::new();

#[inline]
fn staging_table() -> &'static ShardedMap<Arc<Staging>> {
    STAGING.get_or_init(ShardedMap::new)
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);
/// `THROUGH` 是否非空（空表时免去 `forget` 抢锁）。
static THROUGH_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                THROUGH_ANY.store(true, std::sync::atomic::Ordering::Release);
                through
            }
        }
    };
    list.first_use(placed as usize);
    // An upload of this view from title memory earlier in the list has used
    // `placed as usize` already: track alias copies under a separate key so a
    // prior title-memory upload never suppresses the alias copy.
    const ALIASED: usize = 1 << 61;
    let first = list.first_use(ALIASED | placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    before_card_copy(placed);
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The most bytes a thread's read buffer keeps between reads
/// (`VICTORY_READ_KEEP_MB`; unset, all it ever grew to). A buffer grows to
/// the largest texture its thread read and stays that size for the run; one
/// over this is let go after the read, and the next read makes it anew.
fn read_keep() -> Option<usize> {
    static MOST: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_READ_KEEP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    })
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    with_read_keeping(size, read_keep(), f)
}

/// [`with_read`], the buffer let go after `f` if it holds more than `keep`
/// bytes.
fn with_read_keeping<R>(size: usize, keep: Option<usize>, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let out = f(&mut read[..size]);
        if keep.is_some_and(|most| read.capacity() > most) {
            *read = Vec::new();
        }
        out
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    let _census = crate::census::tag();
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes of staging buffers alive ([`crate::residency`]).
pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING.get().map_or(0, ShardedMap::len);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// How long a staging buffer no list used is kept, in milliseconds, in place
/// of what free memory decides (`VICTORY_STAGING_IDLE_MS`; unset, that).
/// With 12 GiB or more free that is five minutes, each buffer system memory
/// the size of its texture; a shorter time lets go of them sooner.
fn staging_idle_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_STAGING_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// The idle time to use: `over` if one was set, no shorter than the 2 s
/// free memory alone can come down to (`crate::host::ram_idle_ms` under
/// high pressure), else `computed`.
pub(crate) fn idle_ms(over: Option<u64>, computed: u64) -> u64 {
    over.map_or(computed, |ms| ms.max(2_000))
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(table) = STAGING.get() else {
        return;
    };
    let emergency = crate::host::emergency_pressure();
    let idle_frames = if emergency { 1 } else { 4 };
    let idle_ms = if emergency {
        0
    } else {
        idle_ms(staging_idle_ms(), crate::host::ram_idle_ms(crate::host::available_physical_ram()))
    };
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running. 待淘汰项收集到分片锁外再析构，避免持分片写锁触发 `pool::STAGING` 归还。
    let (mut went, mut bytes) = (0u64, 0u64);
    let mut dropped: Vec<Arc<Staging>> = Vec::new();
    for shard in &table.shards {
        if shard.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
            continue;
        }
        let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, s| {
            let keep = Arc::strong_count(s) > 1
                || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, idle_frames);
            if !keep {
                LET_GO[0].fetch_add(1, Relaxed);
                LET_GO[1].fetch_add(s.bytes, Relaxed);
                went += 1;
                bytes += s.bytes;
                dropped.push(s.clone());
            }
            keep
        });
    }
    if went > 0 {
        table.kept.fetch_sub(went, Relaxed);
    }
    drop(dropped);
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    before_card_copy(resource);
    let new = crate::resource::mark_host_written(resource);
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
            HOST_WRITTEN_AT_ANY.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());
/// `HOST_WRITTEN_AT` 是否非空（空集快速短路，避免 `placed_in_host_written` / `forget` 无谓加锁）。
static HOST_WRITTEN_AT_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    if !HOST_WRITTEN_AT_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. 零锁读取 `Resource.host.host_written` 原子标志。
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_written_flag(resource as This)
}

/// A list is about to record a write of `resource`'s host copy by a copy or a
/// resolve: an upload on its way on the copy queue lands first, and none is
/// taken after it ([`ahead`]). It would land on what the card wrote.
fn before_card_copy(resource: This) {
    if let Some(copy) = crate::resource::host_copy(resource)
        && title_written(&copy.texture)
    {
        ahead::listed(&copy);
    }
}

/// Bits that tell subresources apart; the last one stands for all the rest.
const SUBS: u32 = 64;
/// Every subresource.
const EVERY_SUB: u64 = u64::MAX;

/// The bit of subresource `sub`.
fn sub_bit(sub: u32) -> u64 {
    1 << sub.min(SUBS - 1)
}

/// Uploads left out because a list submitted before them wrote their texture
/// on the card, since the start.
static LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Monotonic recording sequence for ordering uploads and card copies within
/// the same command list recording.
static NEXT_REC_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Default)]
struct CardWriters {
    prev_card: u64,
    /// `(list_rec, write_seq, subs)` of the most recent list recording that ran
    /// its deferred card-write step for this texture.
    last_writer: Option<(u64, u64, u64)>,
}

/// 内嵌于 `HostTexture` 的提交期 GPU 写卡与初始化子资源状态：
/// - 99.9%+ 未发生 GPU 写卡的标题纹理仅经 `card_written` / `brought` 无锁原子快路径；
/// - 随 `HostTexture` 析构自动 O(1) 释放，彻底根除全局表泄漏与 `O(N) retain()`。
#[derive(Default)]
pub(crate) struct CardState {
    card_written: std::sync::atomic::AtomicBool,
    brought: std::sync::atomic::AtomicU64,
    writers: Mutex<CardWriters>,
}

impl CardState {
    pub(crate) fn note_card_write(&self, list_rec: u64, write_seq: u64, subs: u64, whole: u64) {
        let mut guard = self.writers.lock().unwrap_or_else(|e| e.into_inner());
        let w = &mut *guard;
        match &mut w.last_writer {
            Some((rec, seq, cur)) if *rec == list_rec => {
                *seq = (*seq).max(write_seq);
                *cur |= subs;
            }
            other => {
                if let Some((_, _, old_subs)) = other.take() {
                    w.prev_card |= old_subs;
                }
                *other = Some((list_rec, write_seq, subs));
            }
        }
        if whole != 0 {
            self.brought.fetch_or(whole, std::sync::atomic::Ordering::Release);
        }
        // 在锁内完成 `writers` 与 `brought` 更新后再以 `Release` 置位，
        // 保证 `skip_mask` 的 `Acquire` 观察到 `true` 时必定可见完整状态。
        self.card_written.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Returns `(left, card)` for a prelude upload of `mine` subresources
    /// recorded on `list_rec` at `rec_seq`. A list recording's own later card
    /// write does not suppress its own prelude (the prelude executes ahead of
    /// the list), while card writes submitted by earlier list recordings do.
    pub(crate) fn skip_mask(&self, list_rec: u64, rec_seq: u64, mine: u64) -> (u64, u64) {
        if !self.card_written.load(std::sync::atomic::Ordering::Acquire) {
            return (0, 0);
        }
        let w = self.writers.lock().unwrap_or_else(|e| e.into_inner());
        let own_later = w
            .last_writer
            .is_some_and(|(rec, w_seq, _)| rec == list_rec && rec_seq < w_seq);
        let card = if own_later {
            w.prev_card
        } else {
            w.prev_card | w.last_writer.map_or(0, |(_, _, subs)| subs)
        };
        let brought = self.brought.load(std::sync::atomic::Ordering::Acquire);
        let left = mine & card & brought;
        (left, card)
    }

    pub(crate) fn note_brought(&self, mask: u64) {
        if mask != 0 {
            self.brought.fetch_or(mask, std::sync::atomic::Ordering::Release);
        }
    }
}

/// `(list_rec, host_texture_raw)` pairs that [`zeros`] initialized whole on
/// `list_rec` before a subsequent [`card_writes`].
static ZEROED: Mutex<Option<std::collections::HashSet<(u64, usize)>>> = Mutex::new(None);

/// The title released a texture resource (`BUFFER` resources skip this call in `Resource::drop`).
pub(crate) fn forget(resource: usize, host_written: bool) {
    if let Some(table) = STAGING.get()
        && table.contains(resource)
    {
        let removed = table.remove(resource);
        drop(removed);
    }
    // 仅当该纹理曾被 `host_written` 标记时才清理 `HOST_WRITTEN_AT`（消除 99.9% 普通释放的全局锁与遍历）。
    if host_written && HOST_WRITTEN_AT_ANY.load(std::sync::atomic::Ordering::Acquire) {
        let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, d| d.5 != resource);
        if map.is_empty() {
            HOST_WRITTEN_AT_ANY.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    if THROUGH_ANY.load(std::sync::atomic::Ordering::Acquire) {
        let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = through.as_mut() {
            map.remove(&resource);
            if map.is_empty() {
                THROUGH_ANY.store(false, std::sync::atomic::Ordering::Release);
            }
        }
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Registers, once per list, `resource`'s staging buffer so that at submission
/// time its memory is refreshed and, if changed (or never uploaded), copied
/// into its host texture on the list's prelude command list.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// 128-bit 纹理摘要常量键（供 AES-NI 与标量回退共用）。
const DIGEST_K: [u64; 8] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
    0x1d8e_4e27_c47d_124f,
    0xeb44_acca_b455_d165,
    0x9e37_79b9_7f4a_7c15,
    0xc2b2_ae3d_27d4_eb4f,
];

/// 单遍计算 128-bit 纹理内容摘要并融合全零检测（`blank == bytes.iter().all(|&b| b == 0)`）：
/// x86_64 运行时检测到 `aes + sse4.1` 时走 4 路 `_mm_aesenc_si128` 向量化流水线，
/// 否则回退至 4 路 64B 标量折叠乘法，彻底消除独立的全零二次内存遍历。
pub(crate) fn digest_and_zero(bytes: &[u8]) -> (Digest, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: 已在运行时验证当前 CPU 支持 `aes` 与 `sse4.1` 指令集。
            return unsafe { digest_and_zero_aesni(bytes) };
        }
    }
    digest_and_zero_scalar(bytes)
}

/// 4 路 `_mm_aesenc_si128` 流水线摘要 + `_mm_or_si128`/`_mm_testz_si128` 融合全零检测。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes,sse4.1")]
unsafe fn digest_and_zero_aesni(bytes: &[u8]) -> (Digest, bool) {
    use std::arch::x86_64::*;

    let k0 = _mm_set_epi64x(DIGEST_K[1] as i64, DIGEST_K[0] as i64);
    let k1 = _mm_set_epi64x(DIGEST_K[3] as i64, DIGEST_K[2] as i64);
    let k2 = _mm_set_epi64x(DIGEST_K[5] as i64, DIGEST_K[4] as i64);
    let k3 = _mm_set_epi64x(DIGEST_K[7] as i64, DIGEST_K[6] as i64);
    let (mut s0, mut s1, mut s2, mut s3) = (k0, k1, k2, k3);
    let mut zero_acc = _mm_setzero_si128();

    let mut ptr = bytes.as_ptr();
    let chunks = bytes.len() / 64;
    for _ in 0..chunks {
        // SAFETY: 循环次数严格受 `bytes.len() / 64` 约束，每次读取 64 字节均位于 `bytes` 边界内。
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(16).cast()),
                _mm_loadu_si128(ptr.add(32).cast()),
                _mm_loadu_si128(ptr.add(48).cast()),
            )
        };
        zero_acc = _mm_or_si128(zero_acc, _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3)));
        s0 = _mm_aesenc_si128(s0, v0);
        s1 = _mm_aesenc_si128(s1, v1);
        s2 = _mm_aesenc_si128(s2, v2);
        s3 = _mm_aesenc_si128(s3, v3);
        // SAFETY: 每次步进 64 字节，最终不超过 `bytes.as_ptr().add(chunks * 64)`。
        ptr = unsafe { ptr.add(64) };
    }

    // 尾部不足 64 字节安全拷入零填充栈缓冲，绝不越界读相邻页。
    let rem = bytes.len() & 63;
    if rem != 0 {
        let mut tail = [0u8; 64];
        tail[..rem].copy_from_slice(&bytes[bytes.len() - rem..]);
        let tp = tail.as_ptr();
        // SAFETY: `tail` 为固定 64 字节本地栈数组。
        let (t0, t1, t2, t3) = unsafe {
            (
                _mm_loadu_si128(tp.cast()),
                _mm_loadu_si128(tp.add(16).cast()),
                _mm_loadu_si128(tp.add(32).cast()),
                _mm_loadu_si128(tp.add(48).cast()),
            )
        };
        zero_acc = _mm_or_si128(zero_acc, _mm_or_si128(_mm_or_si128(t0, t1), _mm_or_si128(t2, t3)));
        s0 = _mm_aesenc_si128(s0, t0);
        s1 = _mm_aesenc_si128(s1, t1);
        s2 = _mm_aesenc_si128(s2, t2);
        s3 = _mm_aesenc_si128(s3, t3);
    }

    let len = bytes.len() as u64;
    let len_vec = _mm_set_epi64x(
        len.wrapping_mul(DIGEST_K[6]) as i64,
        len.wrapping_mul(DIGEST_K[7]).rotate_left(17) as i64,
    );
    s0 = _mm_aesenc_si128(s0, _mm_xor_si128(k0, len_vec));
    s1 = _mm_aesenc_si128(s1, _mm_xor_si128(k1, len_vec));
    s2 = _mm_aesenc_si128(s2, _mm_xor_si128(k2, len_vec));
    s3 = _mm_aesenc_si128(s3, _mm_xor_si128(k3, len_vec));
    let lo = _mm_aesenc_si128(s0, s1);
    let hi = _mm_aesenc_si128(s2, s3);
    let mut out = _mm_aesenc_si128(lo, hi);
    out = _mm_aesenc_si128(out, _mm_xor_si128(k0, len_vec));
    out = _mm_aesenc_si128(out, k3);

    let mut raw = [0u8; 16];
    // SAFETY: `raw` 为 16 字节本地栈数组。
    unsafe { _mm_storeu_si128(raw.as_mut_ptr().cast(), out) };
    let blank = _mm_testz_si128(zero_acc, zero_acc) != 0;
    (Digest(u128::from_le_bytes(raw)), blank)
}

/// 标量回退路径：4 路 64 字节折叠乘法 + 融合非零位 OR 检测。
fn digest_and_zero_scalar(bytes: &[u8]) -> (Digest, bool) {
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [DIGEST_K[0], DIGEST_K[1], DIGEST_K[2], DIGEST_K[3]];
    let mut non_zero = 0u64;
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            non_zero |= a | b;
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ DIGEST_K[4 + i], b ^ *lane)
                .wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41))
                ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ DIGEST_K[1], lanes[1] ^ len)
        ^ fold(lanes[2] ^ DIGEST_K[3], lanes[3] ^ DIGEST_K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ DIGEST_K[6], lanes[2] ^ len)
        ^ fold(lanes[1].rotate_left(32) ^ DIGEST_K[7], lanes[3] ^ DIGEST_K[2]);
    (Digest(u128::from(low) << 64 | u128::from(high)), non_zero == 0)
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed:
/// dispatches to [`digest_and_zero`] (AES-NI 4-lane pipeline with scalar fallback).
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    digest_and_zero(bytes).0
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(pub(crate) u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() { first } else { 0 };
    // 先查列表级 `first_use` 去重，再查全局 `HOST_WRITTEN`，消除同列表重复绘制的全局锁争用。
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    if host_wrote(resource as usize) {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let _ = upload_from_inner(list, resource, &copy, first);
}

/// 列表内记录该资源已成功挂接有效 `PreludeUpload` 的去重键位（bit 62，与 bit 63/61 互不冲突）。
const STAGED_ON_LIST: usize = 1 << 62;

/// 已持有 `HostTexture` 副本时的 [`upload_from`] 快速入口，跳过二次 `resource::host_copy` 加锁。
/// 返回 `true` 表示该纹理对本列表着色器安全可读（已完成过首传、已被 GPU 写入，或已成功为本列表挂接有效序幕上传）；
/// 返回 `false` 表示该纹理从未首传且本次未能排入有效上传（如 `staging()` 暂挂或上次 `detile_checked` 失败），
/// 调用方须在动态描述符表中回退 `neutral`，严禁暴露未初始化回收显存。
pub(crate) fn upload_from_with(
    list: &HostList,
    resource: This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    first: u32,
) -> bool {
    let first = if crate::resource::held_only() { first } else { 0 };
    let (first_mip_use, first_res_use) =
        list.first_use_pair(1 << 63 | (resource as usize) << 4 | first as usize & 15, resource as usize);
    if !first_mip_use {
        return !copy.is_never_uploaded()
            || host_wrote(resource as usize)
            || list.used(STAGED_ON_LIST | resource as usize);
    }
    if !first_res_use && staged_from(resource) <= first {
        return !copy.is_never_uploaded()
            || host_wrote(resource as usize)
            || list.used(STAGED_ON_LIST | resource as usize);
    }
    if host_wrote(resource as usize) {
        return true;
    }
    upload_from_inner(list, resource, copy, first)
}

fn upload_from_inner(
    list: &HostList,
    resource: This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    first: u32,
) -> bool {
    ahead::listed(copy);
    let Some(staging) = staging(resource, copy, first) else {
        return !copy.is_never_uploaded();
    };
    use std::sync::atomic::Ordering::Relaxed;
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list's prelude.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    // At submission time, `staging.refresh()` runs first (in parallel via
    // `Batch::refresh_front` or `Batch::refresh_textures`), and only then does
    // `PreludeUpload::finish_refresh` decide whether the list's prelude must
    // record `CopyTextureRegion`. This guarantees zero frames of latency when
    // title memory changes (including 3-buffer Bink video rings) and eliminates
    // the race with `VICTORY_JOIN_PARTS` / `VICTORY_THIN`.
    // 若从未完成首传且上次 `detile_checked` 已失败（`incomplete == true`），仍允许挂接序幕以便自愈重试，
    // 但向本列表返回 `false`，令动态表槽回退 `neutral` 而非在本次绘制暴露脏回收显存。
    let prev_incomplete = copy.is_never_uploaded()
        && staging.last.lock().unwrap_or_else(|e| e.into_inner()).incomplete;
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    list.defer_texture(PreludeUpload {
        staging,
        copy: copy.clone(),
        resource: resource as usize,
        on_demand,
        list_rec: list.recording_id(),
        rec_seq: NEXT_REC_SEQ.fetch_add(1, Relaxed),
        skip: Arc::new([
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        ]),
    });
    if !prev_incomplete {
        list.first_use(STAGED_ON_LIST | resource as usize);
        true
    } else {
        false
    }
}

/// A title texture deferred to submission time so `staging.refresh()` runs
/// before deciding whether `HostList::prelude` must record `CopyTextureRegion`.
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    pub(crate) staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    resource: usize,
    on_demand: Option<crate::resource::OnDemand>,
    list_rec: u64,
    rec_seq: u64,
    /// `[left, card]` bitmasks computed in [`Self::finish_refresh`] and read in
    /// [`Self::record`].
    skip: Arc<[std::sync::atomic::AtomicU64; 2]>,
}

impl PreludeUpload {
    /// The host subresource of footprint `i`.
    fn sub(&self, i: usize) -> u32 {
        self.staging.first - self.staging.level0 + i as u32
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        self.staging.memory()
    }

    /// Called on the submitting thread after `self.staging.refresh()` has
    /// completed for this submission. Returns `Some(first_upload)` when the
    /// list's prelude must record `CopyTextureRegion` into `self.copy.texture`.
    ///
    /// Subresources that a list submitted before wrote on the card (and whose
    /// background was already brought) are left out so a stale CPU upload
    /// cannot overwrite what the GPU baked or copied.
    pub(crate) fn finish_refresh(&self) -> Option<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let mine = (0..self.staging.footprints.len()).fold(0, |subs, i| subs | sub_bit(self.sub(i)));
        let (left, card) = self.copy.card.skip_mask(self.list_rec, self.rec_seq, mine);
        self.skip[0].store(left, Relaxed);
        self.skip[1].store(card, Relaxed);
        if left != 0 && left == mine {
            let n = LEFT_OUT.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    texture = format_args!("{:#x}", self.resource),
                    "an upload submitted behind a list that wrote its texture on the card is left out"
                );
            }
            if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
                crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
            }
            return None;
        }
        let last = self.staging.last.lock().unwrap_or_else(|e| e.into_inner());
        let Some(first_upload) = last.claim(&self.staging.uploaded, &self.staging.dirty) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        let hash = last.hash;
        drop(last);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        // Levels on demand (`crate::tiles`): after `refresh()` has detiled,
        // give the held levels their memory on the queue before the prelude
        // copies into them; otherwise record what the host copy now holds.
        if let Some(on_demand) = &self.on_demand {
            let waiting = on_demand.uploaded(
                self.staging.detiled.load(Relaxed),
                self.staging.memory as u64,
            );
            self.staging.waiting.store(
                if waiting { crate::host::moment().max(1) } else { 0 },
                Relaxed,
            );
            // A texture picked by index has no staging buffer after this
            // upload: its slots are made due again by the texture pass.
            if waiting {
                crate::descriptor::host::levels_waiting(self.staging.memory as u64);
            }
        } else if left == 0 {
            *self.staging.holds.lock().unwrap_or_else(|e| e.into_inner()) =
                hash.map(|hash| (self.staging.first, hash));
        }
        let whole = if self.staging.first == self.staging.level0 {
            EVERY_SUB
        } else {
            mine & !sub_bit(SUBS)
        };
        self.copy.card.note_brought(whole & !left);
        Some(first_upload)
    }

    /// Records `CopyTextureRegion` (and any `texstore` prefill) onto `cmd_list`
    /// (the prelude command list). `self.copy.texture` must already be in
    /// `D3D12_RESOURCE_STATE_COPY_DEST`.
    pub(crate) fn record(&self, host_list: &HostList, cmd_list: &ID3D12GraphicsCommandList) {
        use std::sync::atomic::Ordering::Relaxed;
        let left = self.skip[0].load(Relaxed);
        let card = self.skip[1].load(Relaxed);
        let texture = &self.copy.texture;
        // A host copy made whole from the store (`crate::texstore`): its larger
        // levels, once, before the ones from title memory. (Not over what the
        // card wrote.)
        let prefill = if card != 0 {
            None
        } else {
            self.copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).take()
        };
        let mut copied = false;
        if let Some((levels, bytes)) = prefill {
            let _p2_pf = crate::phase2_prof::span(crate::phase2_prof::t::PREL_PREFILL);
            if prefill_levels(host_list, cmd_list, &self.copy, self.resource, levels, &bytes) {
                let prefilled_mask = (0..levels.min(SUBS - 1)).fold(0, |subs, level| subs | sub_bit(level));
                self.copy.card.note_brought(prefilled_mask);
                crate::texlate::whole(self.resource);
                copied = true;
            }
        }
        // The staging buffer lives as long as `self.staging`, which the list's
        // deferred steps hold until the list is reset after GPU completion.
        for (i, footprint) in self.staging.footprints.iter().enumerate() {
            if left & sub_bit(self.sub(i)) != 0 {
                continue;
            }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.sub(i),
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&self.staging.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: self.staging.base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open prelude list; both locations name live resources.
            unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
            copied = true;
        }
        if copied && (self.on_demand.is_none() || self.staging.detiled.load(Relaxed) != 0) {
            // 直连队列序幕已录制真实拷贝，待本次提交号落地后对共享标题堆全面放行。
            self.copy
                .mark_uploaded_in_submission(crate::host::submissions().0);
        }
    }
}

/// Records copies of levels `0..levels` of `copy` (in the copy destination
/// state) from `bytes`, laid out as the host lays out those subresources;
/// its views show them from then on.
fn prefill_levels(
    host_list: &HostList,
    cmd_list: &ID3D12GraphicsCommandList,
    copy: &crate::resource::HostTexture,
    resource: usize,
    levels: u32,
    bytes: &[u8],
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(host) = host() else {
        return false;
    };
    let texture = &copy.texture;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if levels == 0 || levels > u32::from(d.MipLevels) || d.DepthOrArraySize != 1 {
        return false;
    }
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels as usize];
    let mut total = 0;
    // SAFETY: outputs for `levels` subresources.
    unsafe {
        host.device.GetCopyableFootprints(&d, 0, levels, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total));
    }
    if total as usize > bytes.len() {
        return false;
    }
    let Some((buffer, data)) = host.upload_buffer(total) else {
        return false;
    };
    // SAFETY: the mapping holds `total` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, total as usize) };
    host_list.keep(&buffer);
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    copy.prefilled.store(levels, std::sync::atomic::Ordering::Release);
    crate::resource::bump_tex_desc_epoch(resource);
    crate::texstore::PREFILLED.fetch_add(1, Relaxed);
    true
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    let key = (list.recording_id(), windows::core::Interface::as_raw(texture) as usize);
    ZEROED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(key);
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// Also records the submission-time card-write bitmask so stale CPU uploads
/// submitted behind this list never overwrite what the GPU wrote.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    if let Some(copy) = crate::resource::host_copy(resource)
        && title_written(texture)
    {
        ahead::listed(&copy);
        let list_rec = list.recording_id();
        let tex_raw = windows::core::Interface::as_raw(texture) as usize;
        let zeroed = ZEROED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .is_some_and(|set| set.remove(&(list_rec, tex_raw)));
        let subs = match level {
            Some(sub) => sub_bit(sub),
            None => EVERY_SUB,
        };
        let whole = if level.is_none() || zeroed { EVERY_SUB } else { 0 };
        let write_seq = NEXT_REC_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        list.defer_host(move || {
            copy.card.note_card_write(list_rec, write_seq, subs, whole);
            copy.mark_uploaded_in_submission(crate::host::submissions().0);
        });
    }
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { self.layout.slice_size } else { mips[level - 1].offset };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }
}

/// 关闭期异步纹理预刷的客体写失效序号与有限写区间日志（O(1) 无锁快判）。
const PRE_WRITE_LOG_CAP: usize = 128;
static PRE_WRITE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PRE_INVALIDATE_ALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRE_WRITE_LOG: Mutex<std::collections::VecDeque<(u64, usize, usize)>> =
    Mutex::new(std::collections::VecDeque::new());

#[inline]
fn pre_write_seq() -> u64 {
    PRE_WRITE_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// `Step::Run` 等未知范围客体写后调用，全局失效此前全部纹理预刷快照。
pub(crate) fn invalidate_prerefresh_all() {
    let seq = PRE_WRITE_SEQ
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .wrapping_add(1);
    PRE_INVALIDATE_ALL_SEQ.fetch_max(seq, std::sync::atomic::Ordering::Release);
}

/// `Step::Copy`/`Step::Placed`（含物理页别名）写 `[from, to)` 后调用，仅失效重叠区间内的预刷快照。
pub(crate) fn invalidate_prerefresh_range(from: usize, to: usize) {
    if from >= to {
        return;
    }
    let mut log = PRE_WRITE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    let seq = PRE_WRITE_SEQ
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .wrapping_add(1);
    while log.len() >= PRE_WRITE_LOG_CAP {
        if let Some((old_seq, _, _)) = log.pop_front() {
            PRE_INVALIDATE_ALL_SEQ.fetch_max(old_seq, std::sync::atomic::Ordering::Release);
        }
    }
    log.push_back((seq, from, to));
}

/// 检查自 `since_seq` 以来是否发生影响 `[from, to)` 的客体写；常态零写时仅 1 次原子读。
fn prerefresh_invalidated(since_seq: u64, from: usize, to: usize) -> bool {
    if since_seq == 0 {
        return true;
    }
    if PRE_WRITE_SEQ.load(std::sync::atomic::Ordering::Acquire) == since_seq {
        return false;
    }
    if PRE_INVALIDATE_ALL_SEQ.load(std::sync::atomic::Ordering::Acquire) > since_seq {
        return true;
    }
    let log = PRE_WRITE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    // 再复核一次溢出水位线，防止读取期间老条目被逐出。
    if PRE_INVALIDATE_ALL_SEQ.load(std::sync::atomic::Ordering::Acquire) > since_seq {
        return true;
    }
    log.iter()
        .rev()
        .take_while(|&&(seq, _, _)| seq > since_seq)
        .any(|&(_, a, b)| a < to && from < b)
}

/// 判定关闭期预刷在提交点是否允许 O(1) 短路：
/// 仅当受守卫监视、期间无新脏页、非盲写热点（`!hot`）且存在有效完整同帧预刷快照时放行；
/// `hot` 盲写纹理与非守卫（`!guarded_hit`）纹理严禁短路，防止漏刷列表关闭至提交点之间的 CPU 晚写。
#[inline]
const fn prerefresh_can_short_circuit(
    guarded_hit: bool,
    unwritten: bool,
    hot: bool,
    pre_valid: bool,
    pre_verified: bool,
) -> bool {
    guarded_hit && unwritten && !hot && pre_valid && pre_verified
}

/// 判定非写监视路径下关闭期预刷完成后是否允许打标 `pre_done_frame` / `pre_verified`：
/// 仅允许受守卫监视且非盲写热点的纹理打标，`hot` 与非守卫纹理禁止打标以免被降权或误判为已就绪。
#[inline]
const fn prerefresh_can_stamp_non_watched(guarded_hit: bool, hot: bool) -> bool {
    guarded_hit && !hot
}

/// 关闭期异步纹理预刷有界工作池：非阻塞投递、弱引用保活零泄漏、工作后限缩 TLS 读缓冲。
const PRE_REFRESH_QUEUE_CAP: usize = 64;

struct PreRefreshState {
    queue: std::collections::VecDeque<std::sync::Weak<Staging>>,
    idle_workers: usize,
}

struct PreRefreshPool {
    state: Mutex<PreRefreshState>,
    wake: std::sync::Condvar,
}

static PRE_REFRESH_POOL: std::sync::OnceLock<Arc<PreRefreshPool>> = std::sync::OnceLock::new();

fn pre_refresh_pool() -> &'static Arc<PreRefreshPool> {
    PRE_REFRESH_POOL.get_or_init(|| {
        let pool = Arc::new(PreRefreshPool {
            state: Mutex::new(PreRefreshState {
                queue: std::collections::VecDeque::with_capacity(PRE_REFRESH_QUEUE_CAP),
                idle_workers: 0,
            }),
            wake: std::sync::Condvar::new(),
        });
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let workers = if logical <= 6 || crate::residency::limited_host_ram() { 1 } else { 2 };
        for idx in 0..workers {
            let worker_pool = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("victory-tex-pre-{idx}"))
                .spawn(move || pre_refresh_worker(worker_pool));
        }
        pool
    })
}

fn pre_refresh_worker(pool: Arc<PreRefreshPool>) {
    // 维持标准 NORMAL 优先级，避免高 CPU 占用切区时被饿死导致流式纹理预刷断流。
    loop {
        let weak = {
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(w) = st.queue.pop_front() {
                    break w;
                }
                st.idle_workers += 1;
                st = pool.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                st.idle_workers -= 1;
            }
        };
        let Some(staging) = weak.upgrade() else {
            continue;
        };
        struct ClearQueued<'a>(&'a Staging);
        impl Drop for ClearQueued<'_> {
            fn drop(&mut self) {
                self.0
                    .pre_queued
                    .store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _guard = ClearQueued(&staging);
        if crate::host::emergency_pressure() || crate::residency::critical_commit() {
            continue;
        }
        let cur_frame = crate::frame::current();
        if !staging.is_prerefresh_ready(cur_frame) {
            staging.pre_refresh_one();
        }
        // 限制后台预刷线程 TLS 读缓冲上限，严守 16 GB RAM 内存水位。
        let keep_cap = if crate::residency::limited_host_ram() {
            1 << 20
        } else {
            8 << 20
        };
        READ.with(|read| {
            let mut buf = read.borrow_mut();
            if buf.capacity() > keep_cap {
                *buf = Vec::new();
            }
        });
    }
}

/// 在录制线程关闭命令列表构造 `ListFront` 后，非阻塞投递纹理异步预刷（遇压或队满直接跳过）。
pub(crate) fn enqueue_pre_refresh(staged: &[Arc<Staging>]) {
    if staged.is_empty()
        || crate::host::emergency_pressure()
        || crate::residency::critical_commit()
    {
        return;
    }
    let cur_frame = crate::frame::current();
    let mut claimed: Vec<&Arc<Staging>> = Vec::new();
    for s in staged {
        if s.is_prerefresh_ready(cur_frame) {
            continue;
        }
        if s.pre_queued
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
        {
            claimed.push(s);
            if claimed.len() >= PRE_REFRESH_QUEUE_CAP {
                break;
            }
        }
    }
    if claimed.is_empty() {
        return;
    }
    let pool = pre_refresh_pool();
    let Ok(mut st) = pool.state.try_lock() else {
        for s in claimed {
            s.pre_queued
                .store(false, std::sync::atomic::Ordering::Release);
        }
        return;
    };
    let mut pushed = 0usize;
    for s in claimed {
        if st.queue.len() >= PRE_REFRESH_QUEUE_CAP {
            s.pre_queued
                .store(false, std::sync::atomic::Ordering::Release);
            continue;
        }
        st.queue.push_back(Arc::downgrade(s));
        pushed += 1;
    }
    let wake_count = pushed.min(st.idle_workers);
    drop(st);
    for _ in 0..wake_count {
        pool.wake.notify_one();
    }
}

impl Staging {
    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        *last = Last { incomplete: last.incomplete, ..Last::default() };
        self.clear_prerefresh_atomic();
    }

    #[inline]
    fn clear_prerefresh_atomic(&self) {
        self.pre_done_frame
            .store(u64::MAX, std::sync::atomic::Ordering::Release);
        self.pre_done_seq
            .store(0, std::sync::atomic::Ordering::Release);
    }

    /// 无锁快查该纹理是否已在 `frame` 完成关闭期预刷且未被后续客体写失效（用于提交期 LPT 调度降权与重复投递去重）。
    #[inline]
    pub(crate) fn is_prerefresh_ready(&self, frame: u64) -> bool {
        if self.pre_done_frame.load(std::sync::atomic::Ordering::Acquire) != frame {
            return false;
        }
        let seq = self.pre_done_seq.load(std::sync::atomic::Ordering::Acquire);
        !prerefresh_invalidated(seq, self.memory as usize, (self.memory as usize).saturating_add(self.read))
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// Record the content the ahead queue uploaded into the host copy.
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// 后台预刷入口：不计入提交线程 `PREPARING[2..4]` 墙钟，完成后打上当帧快照戳。
    fn pre_refresh_one(&self) {
        let _ = self.refresh_timed_inner(true);
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed_inner(false);
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed_inner(&self, is_pre: bool) -> usize {
        let _census = crate::census::tag();
        let size = self.read;
        let start = self.memory as usize;
        let mut last = if is_pre {
            // 后台预刷非阻塞加锁：若提交线程已持有锁则立即让步，不争抢提交路径也不污染等待统计。
            let Ok(guard) = self.last.try_lock() else {
                return 0;
            };
            guard
        } else {
            waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()))
        };
        let last = &mut *last;
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && last.hash.is_some() {
            return 0;
        }
        let frame = crate::frame::current();
        let changes_before = crate::watch::changes();
        let remap_before = crate::watch::remap_epoch();
        let write_seq_before = pre_write_seq();
        let pre_invalidated = prerefresh_invalidated(last.pre_write_seq, start, start.saturating_add(size));
        let pre_valid = !is_pre && last.prerefresh_valid(frame, changes_before, remap_before, pre_invalidated);

        let finish_pre = |last: &mut Last, verified: bool| {
            if is_pre
                && !last.incomplete
                && crate::watch::changes() == changes_before
                && !prerefresh_invalidated(write_seq_before, start, start.saturating_add(size))
            {
                last.note_prerefresh(frame, changes_before, remap_before, write_seq_before, verified);
                self.pre_done_seq
                    .store(write_seq_before, std::sync::atomic::Ordering::Release);
                self.pre_done_frame
                    .store(frame, std::sync::atomic::Ordering::Release);
            }
        };
        let clear_pre = |last: &mut Last| {
            last.clear_prerefresh();
            self.clear_prerefresh_atomic();
        };
        let ask_writes = |guarded: bool| {
            if is_pre {
                crate::watch::writes(start, start + size, guarded)
            } else {
                waited(1, || crate::watch::writes(start, start + size, guarded))
            }
        };

        if !alone && let Some((now, written)) = ask_writes(false) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                finish_pre(last, false);
                return 0;
            }
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page. Hash before detile:
            // a spurious or coalesced write-watch notification can mark bytes
            // written when content is unchanged; digest is cheaper than detile.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let (hash, blank) = digest_and_zero(read);
                if last.hash == Some(hash) || last.convert(Some(hash), || self.detile_checked(read, blank)) {
                    last.asked = now;
                }
            });
            if is_pre {
                finish_pre(last, true);
            } else {
                clear_pre(last);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        let mut guarded_hit = false;
        let mut is_hot = false;
        let mut pre_guarded_now: Option<u64> = None;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = ask_writes(true)
        {
            guarded_hit = true;
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            is_hot = hot;
            if is_pre {
                // `hot` 盲写纹理提交点必须重算哈希，后台预刷直接让出且不修改 `last.asked` / `pre_done_frame`。
                if hot {
                    return 0;
                }
                if unwritten && !turn {
                    if !last.incomplete {
                        last.asked = now;
                    }
                    finish_pre(last, false);
                    return 0;
                }
                // 延迟到完整读校验成功后再推进 `last.asked`，防止部分未映射空读误抑制提交点复检。
                pre_guarded_now = Some(now);
            } else {
                if !last.incomplete {
                    last.asked = now;
                }
                if unwritten && !turn && !hot {
                    return 0;
                }
                // 提交线程命中同帧异步预刷：仅受守卫、无新脏页且非盲写热点（`!hot`）时允许 O(1) 短路返回。
                if prerefresh_can_short_circuit(guarded_hit, unwritten, hot, pre_valid, last.pre_verified) {
                    return 0;
                }
            }
            blind = unwritten;
        }
        // 非守卫纹理与盲写热点纹理严禁短路，且预刷完成后不打标 `pre_done_frame` / `pre_verified`。
        let can_stamp_pre = prerefresh_can_stamp_non_watched(guarded_hit, is_hot);
        let commit_pre_guarded = |last: &mut Last| {
            if let Some(now) = pre_guarded_now
                && !last.incomplete
            {
                last.asked = now;
            }
            finish_pre(last, true);
        };
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                let got = self.refresh_unlocked(last, size);
                if is_pre {
                    if got > 0 && can_stamp_pre {
                        commit_pre_guarded(last);
                    }
                } else {
                    clear_pre(last);
                }
                return got;
            };
            mapped
        } else if is_pre {
            crate::watch::title_memory_reading()
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        let remap_epoch = crate::watch::remap_epoch();
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // 当 `watch::remap_epoch()` 递增且满足 2 帧短防抖时立即提前唤醒复检，否则维持 30 帧保底间隔。
            if last.partial_skip(frame, remap_epoch) {
                return 0;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let (changed, blank) = with_read(size, |read| {
                crate::host::copy_mapped_sparse(read.as_mut_ptr(), self.memory, size);
                let (hash, blank) = digest_and_zero(read);
                if blank {
                    return (false, true);
                }
                (last.convert(Some(hash), || self.detile_checked(read, blank)), false)
            });
            // 关闭期预刷绝不提前写入 `partial` 冷却，确保提交点能立即校验新到页或非守卫晚写。
            if !is_pre {
                last.note_partial(frame, remap_epoch);
            }
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            if is_pre {
                if !blank && can_stamp_pre {
                    commit_pre_guarded(last);
                }
            } else {
                clear_pre(last);
            }
            return size;
        }
        last.clear_partial();
        let mut refresh_whole = |tiled: &[u8]| {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let (hash, blank) = digest_and_zero(tiled);
            if last.convert(Some(hash), || self.detile_checked(tiled, blank)) {
                found_blind(last);
                self.keep_whole(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if is_pre {
                if can_stamp_pre {
                    commit_pre_guarded(last);
                }
            } else {
                clear_pre(last);
            }
            size
        };
        if through_copy() {
            return with_title(self.memory, size, refresh_whole);
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        refresh_whole(tiled)
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let (hash, blank) = digest_and_zero(read);
            if last.convert(Some(hash), || self.detile_checked(read, blank)) {
                self.keep_whole(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let remap_epoch = crate::watch::remap_epoch();
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                let (hash, blank) = digest_and_zero(read);
                last.convert(Some(hash), || self.detile_checked(read, blank));
            }
            got
        });
        last.note_partial(crate::frame::current(), remap_epoch);
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// `tiled`, read whole, was detiled: a texture of all its levels from
    /// level 0 is given to the store (`crate::texstore`), detiled again
    /// into memory of ours (the staging buffer is the card's to read, slow
    /// for the processor).
    fn keep_whole(&self, tiled: &[u8]) {
        if !crate::texstore::on()
            || self.first != 0
            || self.level0 != 0
            || self.on_demand
            || self.layout.slices != 1
            || tiled.len() as u64 != self.layout.size
            || self.footprints.len() != self.mips as usize
        {
            return;
        }
        // (The detiling, digests and writing on the store's thread: here
        // only a copy of the memory, once per content.)
        let parts: Vec<(u64, u32, u32)> = self
            .footprints
            .iter()
            .zip(&self.rows)
            .map(|(f, &rows)| (f.Offset, f.Footprint.RowPitch, rows * f.Footprint.Depth))
            .collect();
        crate::texstore::keep(self.shape, &self.layout, tiled, parts);
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer, reusing
    /// the fused `blank` flag from [`digest_and_zero`] without a second scan.
    fn detile_checked(&self, tiled: &[u8], #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] blank: bool) -> bool {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let judged = self.on_demand.then(|| self.judgement());
        let held = judged.map_or(u32::MAX, |judged| self.held_levels(judged));
        #[cfg(feature = "diagnostics")]
        if blank {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        let parts = self.footprints.iter().zip(&self.rows).enumerate().map(
            |(i, (footprint, &rows))| {
                let (mip, slice) = self.part(i);
                let f = footprint.Footprint;
                let pitch = f.RowPitch as usize;
                let depth_pitch = pitch * rows as usize;
                // The last row of the last subresource is not padded to its pitch.
                let start = footprint.Offset as usize;
                let end = start
                    .saturating_add(depth_pitch.saturating_mul(f.Depth as usize))
                    .min(self.bytes as usize);
                DetilePart { mip, slice, range: start..end, pitch, depth_pitch }
            },
        );
        // SAFETY: the mapped staging allocation (or its pool piece) holds
        // exactly this byte range. Refreshes are serialized by `last`.
        let staging = unsafe { std::slice::from_raw_parts_mut(self.data, self.bytes as usize) };
        if let Err((e, mip, slice)) = detile_parts(&self.layout, tiled, staging, parts, held) {
            tracing::warn!(?e, mip, slice, "texture not detiled");
            return false;
        }
        if let Some(judged) = judged {
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            self.detiled.store(held, Relaxed);
        }
        self.dirty.store(true, Release);
        true
    }
}

struct DetilePart {
    mip: u32,
    slice: u32,
    range: std::ops::Range<usize>,
    pitch: usize,
    depth_pitch: usize,
}

fn detile_parts(
    layout: &victory_formats::texture::Layout,
    tiled: &[u8],
    staging: &mut [u8],
    parts: impl Iterator<Item = DetilePart> + Clone,
    held: u32,
) -> Result<(), (victory_formats::texture::Error, u32, u32)> {
    use victory_formats::texture::Error;
    // An already recorded copy can still read these bytes. Validate every
    // part before changing any, including the zeros written for absent mips.
    for check in [true, false] {
        for DetilePart { mip, slice, range, pitch, depth_pitch } in parts.clone() {
            let linear = staging.get_mut(range).ok_or((Error::TooSmall, mip, slice))?;
            if mip < 32 && held & (1 << mip) == 0 {
                if !check {
                    linear.fill(0);
                }
                continue;
            }
            let result = if check {
                layout.check_detile(tiled.len(), mip, slice, linear.len(), pitch, depth_pitch)
            } else {
                layout.detile(tiled, mip, slice, linear, pitch, depth_pitch)
            };
            result.map_err(|e| (e, mip, slice))?;
        }
    }
    Ok(())
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let Some(table) = STAGING.get() else {
        return;
    };
    let removed = table.remove(resource as usize);
    drop(removed);
}

/// 单次分片写锁移除并返回标题纹理的 staging 摘要，合并 `staged()` + `staged_memory()` + `unstage()`：
/// 返回 `Some((bytes, whole, memory))`，其中 `memory` 仅在 `need_memory` 为真时返回 `Some((at, len))`；
/// `committed` 检查与 `Arc<Staging>` 析构均在释放分片写锁后执行。
pub(crate) fn take_staged_info(
    resource: This,
    ask_committed: bool,
    need_memory: bool,
) -> Option<(u64, bool, Option<(u64, u64)>)> {
    let table = STAGING.get()?;
    let s = table.remove(resource as usize)?;
    let (at, len) = s.memory();
    let bytes = len as u64;
    let whole = !ask_committed || committed(s.memory, len);
    let memory = need_memory.then_some((at as u64, bytes));
    drop(s);
    Some((bytes, whole, memory))
}

/// Most bytes [`fingerprint`] reads whole. It was 48 KiB, the three windows'
/// size: the title's smallest tiled textures are 64 KiB, of which the windows
/// leave 16 KiB unread, and what it wrote there alone was never found.
const WHOLE_BYTES: usize = 64 << 10;

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to [`WHOLE_BYTES`], else of 16 KiB at its start, its middle and its
/// end (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(WHOLE_BYTES, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len <= WHOLE_BYTES {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let table = STAGING.get()?;
    let key = resource as usize;
    let map = table.shard(key).read().unwrap_or_else(|e| e.into_inner());
    let staging = map.get(&key)?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let Some(table) = STAGING.get() else {
        return u32::MAX;
    };
    let key = resource as usize;
    let map = table.shard(key).read().unwrap_or_else(|e| e.into_inner());
    map.get(&key).map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    STAGING.get().is_some_and(|table| table.contains(resource as usize))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = STAGING.get()?.get_cloned(resource as usize)?;
    Some((s.read as u64, !ask || committed(s.memory, s.read)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
/// 热命中仅持 64 分片之一的读锁；未命中时完全在分片锁外完成布局、footprints、
/// `pool::staging`、`video_memory` 与 `upload_buffer` 分配，随后再持单分片写锁 double-check 插入。
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let key = resource as usize;
    let table = staging_table();
    let want_first = first.max(copy.base);
    {
        let map = table.shard(key).read().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = map.get(&key)
            && s.first <= want_first
            && s.serial == copy.serial
        {
            return Some(s.clone());
        }
    }
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        None => {
            // (`VICTORY_RESIDENCY=1` or NON_LOCAL ring cap: no buffer of its own
            // for a texture picked by index while staging/shared memory is tight;
            // it stays due and retries on the next frame.)
            let speculative = PICKING.get().is_some() && !BAKING.get();
            let deferred = crate::residency::take_staging_deferred();
            let over_shared = speculative
                && host.video_memory().is_some_and(|[_, _, s_budget, s_used]| {
                    s_budget > 0 && u128::from(s_used + total) * 100 >= u128::from(s_budget) * 75
                });
            if deferred
                || over_shared
                || crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(total)?;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, buffer, 0, data)
        }
    };
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        data,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        shape: desc.shape(),
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        pre_queued: std::sync::atomic::AtomicBool::new(false),
        pre_done_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
        pre_done_seq: std::sync::atomic::AtomicU64::new(0),
    });
    let (winner, dropped) = table.insert_double_checked(key, s, |existing, cand| {
        if existing.serial == cand.serial && existing.first <= cand.first {
            InsertAction::KeepExisting
        } else if existing.serial > cand.serial {
            InsertAction::KeepExistingReturnNew
        } else {
            InsertAction::Replace
        }
    });
    drop(dropped);
    Some(winner)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// No override leaves free memory's time as it was; one under 2 s is 2 s.
    #[test]
    fn an_idle_override_is_two_seconds_or_more() {
        use super::idle_ms;
        assert_eq!(idle_ms(None, 300_000), 300_000);
        assert_eq!(idle_ms(None, 2_000), 2_000);
        assert_eq!(idle_ms(Some(10_000), 300_000), 10_000);
        assert_eq!(idle_ms(Some(0), 300_000), 2_000);
        assert_eq!(idle_ms(Some(1_999), 10_000), 2_000);
    }

    /// A read buffer over the most kept is let go after the read; the next,
    /// smaller read still gets its bytes.
    #[test]
    fn a_read_buffer_over_the_most_is_let_go() {
        use super::{READ, with_read_keeping};
        const MOST: usize = 1 << 20;
        with_read_keeping(4 * MOST, Some(MOST), |bytes| {
            assert_eq!(bytes.len(), 4 * MOST)
        });
        assert_eq!(READ.with(|read| read.borrow().capacity()), 0);
        with_read_keeping(1000, Some(MOST), |bytes| assert_eq!(bytes.len(), 1000));
        let kept = READ.with(|read| read.borrow().capacity());
        assert!((1000..=MOST).contains(&kept), "{kept}");
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

#[cfg(test)]
mod detile_retry {
    use super::{DetilePart, Last, detile_parts, digest};
    use victory_formats::texture::{Desc, Dimension, Error, Layout, Swizzle};

    fn layout() -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4,
            height: 1,
            depth: 1,
            mips: 2,
            element_bytes: 1,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap()
    }

    // The output rows occupy four and two bytes. Truncating the second row
    // lets the first detile finish before the second reports TooSmall.
    fn refresh(
        last: &mut Last,
        layout: &Layout,
        input: &[u8],
        output: &mut [u8],
        calls: &mut usize,
    ) -> bool {
        last.convert(Some(digest(input)), || {
            *calls += 1;
            let (first, second) = output.split_at_mut(4);
            layout.detile(input, 0, 0, first, 4, 4).unwrap();
            layout.detile(input, 1, 0, second, 2, 2).is_ok()
        })
    }

    #[test]
    fn unchanged_input_retries_a_failed_detile_then_skips_a_completed_one() {
        let layout = layout();
        let input = vec![0x42; layout.size as usize];
        let mut output = [0; 6];
        let mut last = Last::default();
        let mut calls = 0;
        assert!(!refresh(&mut last, &layout, &input, &mut output[..5], &mut calls));
        assert_eq!(output, [0x42, 0x42, 0x42, 0x42, 0, 0]);
        assert!(refresh(&mut last, &layout, &input, &mut output, &mut calls));
        assert_eq!(output, [0x42; 6]);
        assert!(!last.incomplete);
        assert_eq!(last.hash, Some(digest(&input)));
        assert!(!refresh(&mut last, &layout, &input, &mut output, &mut calls));
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_partial_replacement_cannot_skip_restoring_the_last_complete_input() {
        let layout = layout();
        let a = vec![0xa1; layout.size as usize];
        let b = vec![0xb2; layout.size as usize];
        let mut output = [0; 6];
        let mut last = Last::default();
        let mut calls = 0;
        assert!(refresh(&mut last, &layout, &a, &mut output, &mut calls));
        assert_eq!(output, [0xa1; 6]);
        last.asked = 7;
        assert!(!refresh(&mut last, &layout, &b, &mut output[..5], &mut calls));
        assert_eq!(output, [0xb2, 0xb2, 0xb2, 0xb2, 0xa1, 0xa1]);
        assert!(last.incomplete);
        assert_eq!(last.hash, None);
        assert_eq!(last.asked, 0);

        assert!(refresh(&mut last, &layout, &a, &mut output, &mut calls));
        assert_eq!(output, [0xa1; 6]);
        assert_eq!(calls, 3);
    }

    #[test]
    fn keeps_staging_intact_when_a_later_mip_is_short() {
        let layout = layout();
        let tiled = vec![0x42; layout.size as usize];
        let parts = |end| {
            [(0, 0..4, 4), (1, 4..end, 2)].into_iter().map(|(mip, range, pitch)| {
                DetilePart { mip, slice: 0, range, pitch, depth_pitch: pitch }
            })
        };
        // The earlier mip would be overwritten on ordinary textures or zeroed
        // when only mip 1 is held. Neither write may reach a queued upload.
        for held in [u32::MAX, 0b10] {
            let mut staging = [0xa1; 6];
            assert_eq!(
                detile_parts(&layout, &tiled, &mut staging, parts(5), held),
                Err((Error::TooSmall, 1, 0))
            );
            assert_eq!(staging, [0xa1; 6]);
            detile_parts(&layout, &tiled, &mut staging, parts(6), held).unwrap();
            assert_eq!(staging[..4], [if held == u32::MAX { 0x42 } else { 0 }; 4]);
            assert_eq!(staging[4..], [0x42; 2]);
        }
    }

    #[test]
    fn failed_watched_conversion_preserves_the_pending_upload_for_a_retry() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

        let mut last = Last { asked: 7, ..Last::default() };
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        assert!(!last.convert(None, || false));
        assert_eq!(last.asked, 0);
        assert_eq!(last.claim(&uploaded, &dirty), None);
        assert!(!uploaded.load(Relaxed));
        assert!(dirty.load(Relaxed));

        assert!(last.convert(None, || true));
        assert_eq!(last.claim(&uploaded, &dirty), Some(true));
        assert_eq!(last.claim(&uploaded, &dirty), None);
    }
}

#[cfg(test)]
mod prelude_upload_tests {
    use super::Last;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let last = Last::default();
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);

        // Frame 1: first upload runs after refresh() detiled into staging.
        assert_eq!(last.claim(&uploaded, &dirty), Some(true));
        // Second list in the same submission skips redundant copy.
        assert_eq!(last.claim(&uploaded, &dirty), None);

        // Frame 2: texture unchanged — refresh() does not detile, prelude skips.
        assert_eq!(last.claim(&uploaded, &dirty), None);

        // Frame 3: texture changed — refresh()/detile() runs BEFORE claim_upload,
        // so upload is claimed on the exact same frame (0 frames late).
        dirty.store(true, Release);
        assert_eq!(last.claim(&uploaded, &dirty), Some(false));

        // Frame 4: consecutive change (e.g. refresh_front() on every frame)
        // must also upload immediately, never alternating upload/skip.
        dirty.store(true, Release);
        assert_eq!(last.claim(&uploaded, &dirty), Some(false));
    }

    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let last = Last::default();
        let ring: [(AtomicBool, AtomicBool); 3] =
            std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut gpu_frame = [0u32; 3];

        // 12 decoded frames cycling through the 3-buffer ring (like Bink intro),
        // with frame 5 repeated once to exercise the clean-frame transition.
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false), // held frame: unchanged
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),  // immediately after held frame: must NOT be stale!
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];

        for (slot, video_frame, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if last.claim(uploaded, dirty).is_some() {
                gpu_frame[slot] = video_frame;
            }
            assert_eq!(
                gpu_frame[slot], video_frame,
                "slot {slot} displayed stale frame {} instead of {video_frame}",
                gpu_frame[slot]
            );
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use super::{WHOLE_BYTES, fingerprint};

    /// A byte changed anywhere in memory of up to 64 KiB changes its
    /// fingerprint, also between the windows read of larger memory; of larger
    /// memory one within the windows does.
    #[test]
    fn a_change_anywhere_in_64_kib_is_found() {
        for len in [4096usize, 48 << 10, (48 << 10) + 4096, WHOLE_BYTES] {
            let mut memory = vec![0x5au8; len];
            let print = |m: &[u8]| fingerprint(m.as_ptr() as u64, m.len() as u64);
            let before = print(&memory);
            assert_eq!(print(&memory), before);
            for at in (0..len).step_by(1024).chain([len - 1]) {
                memory[at] ^= 1;
                assert_ne!(print(&memory), before, "byte {at} of {len}");
                memory[at] ^= 1;
            }
            assert_eq!(print(&memory), before);
        }
        let mut memory = vec![0x5au8; 1 << 20];
        let before = fingerprint(memory.as_ptr() as u64, 1 << 20);
        for at in [0, (16 << 10) - 1, 512 << 10, (1 << 20) - 1] {
            memory[at] ^= 1;
            assert_ne!(fingerprint(memory.as_ptr() as u64, 1 << 20), before, "byte {at}");
            memory[at] ^= 1;
        }
    }
}

#[cfg(test)]
mod card_write_tests {
    use super::{
        CardState, EVERY_SUB, InsertAction, Last, STAGING_SHARDS, ShardedMap,
        staging_shard_index, sub_bit, take_staged_info,
    };
    use std::sync::{Arc, Barrier};

    /// A list's own prelude upload ahead of its card copy runs and initializes
    /// `brought`, while a stale upload recorded earlier on another list (or a
    /// recycled recording of the same list after `reset`) skips card-written
    /// subresources instead of overwriting what the GPU baked.
    #[test]
    fn stale_cpu_upload_does_not_overwrite_card_written_subresources() {
        let state = CardState::default();
        let list_a_rec1 = 101u64;
        let list_b_rec1 = 102u64;
        let mine = sub_bit(0) | sub_bit(1);

        // List B (rec 102) recorded a prelude upload (seq 10) and then a partial
        // GPU bake into subresource 0 (seq 11). On submission of List B, its
        // deferred card-write step runs before its prelude `finish_refresh`:
        // List B's own prelude must still run so the background is uploaded first.
        state.note_card_write(list_b_rec1, 11, sub_bit(0), 0);
        assert_eq!(state.skip_mask(list_b_rec1, 10, mine), (0, 0));
        state.note_brought(EVERY_SUB);

        // List A (rec 101) recorded an earlier CPU upload (seq 5) and is submitted
        // after List B: subresource 0 is left out, subresource 1 is still allowed.
        assert_eq!(state.skip_mask(list_a_rec1, 5, mine), (sub_bit(0), sub_bit(0)));
        assert_eq!(state.skip_mask(list_a_rec1, 5, sub_bit(0)), (sub_bit(0), sub_bit(0)));

        // Suppose List B is recycled (`reset` assigns a new recording id 103) and
        // records a new upload (seq 15) + partial bake into subresource 1 (seq 16).
        // Because `list_rec` changed (103 != 102), subresource 0 from rec 102 is
        // flushed into `prev_card` and MUST be skipped by rec 103's prelude, while
        // subresource 1 (baked later in rec 103 itself) is still uploaded first.
        let list_b_rec2 = 103u64;
        state.note_card_write(list_b_rec2, 16, sub_bit(1), 0);
        assert_eq!(state.skip_mask(list_b_rec2, 15, mine), (sub_bit(0), sub_bit(0)));

        // Any subsequent recording sees both subresources 0 and 1 protected.
        let list_c_rec1 = 104u64;
        assert_eq!(state.skip_mask(list_c_rec1, 25, mine), (mine, mine));
    }

    /// 内嵌 `CardState` 在未写卡时走零锁快退，随宿主副本析构自动归零无任何全局表残留。
    #[test]
    fn embedded_card_state_fast_path_and_drop_zero_residue() {
        let holder = Arc::new(CardState::default());
        let weak = Arc::downgrade(&holder);
        let mine = sub_bit(0) | sub_bit(2);

        // 未发生 GPU 写卡：即使多次 `note_brought`，`skip_mask` 始终零锁快退 `(0, 0)`。
        holder.note_brought(mine);
        assert!(!holder.card_written.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(holder.skip_mask(1, 1, mine), (0, 0));

        // 发生写卡后立即可见先前 `note_brought` 累积的掩码。
        holder.note_card_write(10, 5, sub_bit(2), 0);
        assert!(holder.card_written.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(holder.skip_mask(11, 1, mine), (sub_bit(2), sub_bit(2)));

        // 宿主副本析构后强引用归零，无全局表持有或泄漏。
        drop(holder);
        assert!(weak.upgrade().is_none());
    }

    /// 64 分片 `ShardedMap` 并发读命中、锁外构造后 double-check 插入与旧 serial 不覆写保护。
    #[test]
    fn staging_sharded_map_concurrent_hits_and_double_check() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Entry {
            serial: u64,
            first: u32,
            id: usize,
        }

        // 对齐地址分布应分散至多个分片（远高于单锁）。
        let mut shards_hit = [false; STAGING_SHARDS];
        for i in 0..256usize {
            let addr = 0x1_0000_0000usize + i * 0x100;
            shards_hit[staging_shard_index(addr)] = true;
        }
        let distinct = shards_hit.iter().filter(|&&b| b).count();
        assert!(distinct >= 32, "expected wide shard distribution, got {distinct}");

        let table = Arc::new(ShardedMap::<Arc<Entry>>::new());
        // 同键并发 double-check：8 线程同时插入同一 serial/first，仅 1 个成为表内赢家。
        const THREADS: usize = 8;
        let barrier = Arc::new(Barrier::new(THREADS));
        let key = 0x2000_4000usize;
        let winners: Vec<Arc<Entry>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..THREADS)
                .map(|t| {
                    let table = table.clone();
                    let barrier = barrier.clone();
                    s.spawn(move || {
                        barrier.wait();
                        let cand = Arc::new(Entry { serial: 7, first: 2, id: t });
                        let (w, dropped) = table.insert_double_checked(key, cand, |e, c| {
                            if e.serial == c.serial && e.first <= c.first {
                                InsertAction::KeepExisting
                            } else if e.serial > c.serial {
                                InsertAction::KeepExistingReturnNew
                            } else {
                                InsertAction::Replace
                            }
                        });
                        drop(dropped);
                        w
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let first_id = winners[0].id;
        assert!(winners.iter().all(|w| w.id == first_id));

        // 并发读命中验证。
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let table = table.clone();
                s.spawn(move || {
                    for _ in 0..500 {
                        let got = table.get_cloned(key).expect("hot hit");
                        assert_eq!(got.id, first_id);
                    }
                });
            }
        });

        // 同 serial 但更宽 mip (`first = 0 < 2`) 替换旧项，并返回旧项供锁外释放。
        let wider = Arc::new(Entry { serial: 7, first: 0, id: 99 });
        let (w, prev) = table.insert_double_checked(key, wider, |e, c| {
            if e.serial == c.serial && e.first <= c.first {
                InsertAction::KeepExisting
            } else if e.serial > c.serial {
                InsertAction::KeepExistingReturnNew
            } else {
                InsertAction::Replace
            }
        });
        assert_eq!(w.first, 0);
        assert_eq!(prev.expect("replaced narrower").first, 2);

        // 旧 serial (`serial = 6 < 7`) 不得覆写表内更新项。
        let stale = Arc::new(Entry { serial: 6, first: 0, id: 100 });
        let (ret, prev) = table.insert_double_checked(key, stale, |e, c| {
            if e.serial == c.serial && e.first <= c.first {
                InsertAction::KeepExisting
            } else if e.serial > c.serial {
                InsertAction::KeepExistingReturnNew
            } else {
                InsertAction::Replace
            }
        });
        assert_eq!(ret.serial, 6);
        assert!(prev.is_none());
        assert_eq!(table.get_cloned(key).unwrap().serial, 7);
        assert_eq!(table.len(), 1);

        // 移除后表内清空，同时核验 `take_staged_info` 空指针快退安全。
        assert_eq!(table.remove(key).unwrap().serial, 7);
        assert!(!table.contains(key));
        assert_eq!(table.len(), 0);
        assert_eq!(take_staged_info(std::ptr::null_mut(), false, true), None);
    }

    /// 局部映射纹理在 `remap_epoch` 递增且过 2 帧防抖后立即提前唤醒，无重映射时保持 30 帧冷却。
    #[test]
    fn partial_remap_epoch_wakes_early_after_debounce() {
        let mut last = Last::default();
        assert!(!last.partial_skip(100, 10));

        last.note_partial(100, 10);
        // 同帧或仅隔 1 帧：即使 remap_epoch 已递增，仍受 2 帧短防抖保护。
        assert!(last.partial_skip(100, 10));
        assert!(last.partial_skip(101, 10));
        assert!(last.partial_skip(101, 11));

        // 达到 2 帧防抖且 remap_epoch 递增：立即唤醒提前结束 30 帧盲等。
        assert!(!last.partial_skip(102, 11));

        // 若 remap_epoch 未变：维持 30 帧常规冷却，直至 frame == 130。
        assert!(last.partial_skip(102, 10));
        assert!(last.partial_skip(129, 10));
        assert!(!last.partial_skip(130, 10));

        // 全提交后清除 partial 状态，后续若再局部映射立即读取。
        last.clear_partial();
        assert!(!last.partial_skip(130, 10));
    }

    /// 校验 AES-NI 与标量 `digest_and_zero` 对齐/非对齐/尾部/大图的全零检测与单字节区分能力。
    #[test]
    fn digest_and_zero_aesni_and_scalar_detect_all_changes_and_zero_buffers() {
        use super::{digest_and_zero, digest_and_zero_scalar};

        let check_fn = |name: &str, f: fn(&[u8]) -> (super::Digest, bool)| {
            // 空与各长度全零缓冲必须全部判 `blank == true` 且摘要互不碰撞。
            let zeros = [0u8; 400];
            let mut seen = Vec::new();
            for len in 0..=400 {
                let (d, blank) = f(&zeros[..len]);
                assert!(blank, "{name}: len {len} zeros must be blank");
                seen.push(d);
            }
            // 任一位置写入单字节非零值必须立即判 `blank == false` 且摘要唯一。
            for at in [0usize, 1, 7, 15, 16, 31, 48, 63, 64, 65, 127, 128, 255, 399] {
                let mut buf = zeros;
                buf[at] = 1;
                let (d, blank) = f(&buf);
                assert!(!blank, "{name}: byte at {at} must clear blank");
                seen.push(d);
            }
            let n = seen.len();
            seen.sort_unstable_by_key(|d| d.0);
            seen.dedup();
            assert_eq!(seen.len(), n, "{name}: digest collision detected");

            // 4 KiB 非对齐子切片末尾单字节变更检测。
            let mut big = vec![0u8; 4101];
            let (_, b0) = f(&big[3..4099]);
            assert!(b0, "{name}: unaligned 4 KiB zeros must be blank");
            big[4098] = 0x80;
            let (d1, b1) = f(&big[3..4099]);
            assert!(!b1, "{name}: last byte non-zero must clear blank");
            let (d2, _) = f(&big[3..4099]);
            assert_eq!(d1, d2, "{name}: digest must be deterministic");
        };

        check_fn("runtime", digest_and_zero);
        check_fn("scalar", digest_and_zero_scalar);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("sse4.1") {
            check_fn("aesni", |b| {
                // SAFETY: 已在上方检测 `aes` 与 `sse4.1` 特性。
                unsafe { super::digest_and_zero_aesni(b) }
            });
        }
    }

    /// 验证关闭期纹理预刷的区间写失效、全局写失效、日志溢出水位线与同帧快照校验。
    #[test]
    fn prerefresh_invalidation_and_last_snapshot_rules() {
        use super::{
            PRE_WRITE_LOG_CAP, invalidate_prerefresh_all, invalidate_prerefresh_range,
            pre_write_seq, prerefresh_invalidated,
        };

        let mut last = Last::default();
        let s0 = pre_write_seq();
        assert!(!prerefresh_invalidated(s0, 0x10_0000, 0x11_0000));
        last.note_prerefresh(50, 7, 3, s0, true);
        assert!(last.prerefresh_valid(50, 7, 3, prerefresh_invalidated(last.pre_write_seq, 0x10_0000, 0x11_0000)));
        // 跨帧 / 映射变更 / remap_epoch 递增均立即失效。
        assert!(!last.prerefresh_valid(51, 7, 3, false));
        assert!(!last.prerefresh_valid(50, 8, 3, false));
        assert!(!last.prerefresh_valid(50, 7, 4, false));

        // 不相交区间写不影响 `[0x10_0000, 0x11_0000)`；重叠区间写立即失效。
        invalidate_prerefresh_range(0x20_0000, 0x20_1000);
        assert!(!prerefresh_invalidated(s0, 0x10_0000, 0x11_0000));
        invalidate_prerefresh_range(0x10_F000, 0x11_1000);
        assert!(prerefresh_invalidated(s0, 0x10_0000, 0x11_0000));

        // 超过日志容量溢出时，较早序号通过 `PRE_INVALIDATE_ALL_SEQ` 保守失效，不漏任何写入。
        let s_old = pre_write_seq();
        for i in 0..=PRE_WRITE_LOG_CAP {
            let base = 0x40_0000 + i * 0x1000;
            invalidate_prerefresh_range(base, base + 0x100);
        }
        assert!(prerefresh_invalidated(s_old, 0x90_0000, 0x90_1000));

        // 全局失效（`Step::Run`）覆盖全部先前序号。
        let s_before_all = pre_write_seq();
        invalidate_prerefresh_all();
        assert!(prerefresh_invalidated(s_before_all, 0x90_0000, 0x90_1000));

        // 仅受守卫、无新脏页、非盲写热点（`!hot`）且预刷完整有效时允许短路与打标；
        // `hot` 盲写纹理与非守卫（`!guarded_hit`）纹理严禁短路或打标，防漏刷晚写。
        assert!(super::prerefresh_can_short_circuit(true, true, false, true, true));
        assert!(!super::prerefresh_can_short_circuit(true, true, true, true, true));
        assert!(!super::prerefresh_can_short_circuit(false, true, false, true, true));
        assert!(!super::prerefresh_can_short_circuit(true, false, false, true, true));
        assert!(!super::prerefresh_can_short_circuit(true, true, false, false, true));
        assert!(!super::prerefresh_can_short_circuit(true, true, false, true, false));
        assert!(super::prerefresh_can_stamp_non_watched(true, false));
        assert!(!super::prerefresh_can_stamp_non_watched(true, true));
        assert!(!super::prerefresh_can_stamp_non_watched(false, false));
        assert!(!super::prerefresh_can_stamp_non_watched(false, true));
    }

    #[test]
    fn upload_from_with_reports_unsafe_on_incomplete_unuploaded_texture_and_recovers_after_upload() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let bytes = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let backing = Box::leak(vec![0x77u8; bytes].into_boxed_slice());
        let tex = crate::resource::texture_at(backing.as_ptr() as u64, &desc).unwrap();
        let copy = crate::resource::host_copy(tex).unwrap();
        assert!(copy.is_never_uploaded());

        // 先构造该纹理的 staging，并模拟上次 `detile_checked` 失败（`incomplete == true`）。
        let st = super::staging(tex, &copy, 0).expect("staging must allocate for 64x64 BC7");
        st.last.lock().unwrap_or_else(|e| e.into_inner()).incomplete = true;

        let list1 = host.new_list().unwrap();
        assert!(
            !super::upload_from_with(&list1, tex, &copy, 0),
            "从未首传且上次解平铺失败的纹理必须返回 false 以触发动态表 neutral 回退"
        );
        // 同列表二次调用同样必须保持返回 false，不因 first_use 去重误判安全。
        assert!(!super::upload_from_with(&list1, tex, &copy, 0));

        // 模拟解平铺恢复正常后的新列表：成功挂接序幕上传后立即返回 true。
        st.last.lock().unwrap_or_else(|e| e.into_inner()).incomplete = false;
        let list2 = host.new_list().unwrap();
        assert!(super::upload_from_with(&list2, tex, &copy, 0));
        assert!(super::upload_from_with(&list2, tex, &copy, 0));

        // 即使再次出现 incomplete，只要纹理已经完成过首传，仍返回 true（不再暴露脏回收显存）。
        st.last.lock().unwrap_or_else(|e| e.into_inner()).incomplete = true;
        copy.mark_uploaded_ready();
        let list3 = host.new_list().unwrap();
        assert!(super::upload_from_with(&list3, tex, &copy, 0));
    }
}
