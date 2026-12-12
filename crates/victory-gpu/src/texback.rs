//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the five water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        // 64x64f50 (R8G8_UNORM): the water flow map of rivers and pools, read
        // by the title's CPU; without it the player and boats were dragged one way.
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36,64x64f50";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back, and its console
/// layout one its texels can be put in (else the copy and the read of it would
/// be made for nothing: [`land`] could not tile them).
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
        && match crate::resource::untileable(resource) {
            None => true,
            Some(kind) => {
                note_left_out(kind);
                false
            }
        }
}

/// Says each kind (width, height, format, layout, flags) left out for its
/// layout, once; whether it was said now.
fn note_left_out(kind: [u32; 5]) -> bool {
    thread_local! {
        /// The kinds this thread noted (a few; asked per draw: no lock then).
        static NOTED: std::cell::RefCell<Vec<[u32; 5]>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let known = NOTED.with_borrow_mut(|noted| {
        let known = noted.contains(&kind);
        if !known {
            noted.push(kind);
        }
        known
    });
    if known {
        return false;
    }
    static SAID: Mutex<std::collections::BTreeSet<[u32; 5]>> =
        Mutex::new(std::collections::BTreeSet::new());
    let first = SAID.lock().unwrap_or_else(|e| e.into_inner()).insert(kind);
    if first {
        let [width, height, format, layout, flags] = kind;
        tracing::info!(
            width,
            height,
            format,
            layout = format_args!("{layout:#x}"),
            flags = format_args!("{flags:#x}"),
            "a texture written by shaders is not copied back: texels cannot be put in its layout"
        );
    }
    first
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
    /// Serializes `put` against `invalidate` for this allocation only, without
    /// blocking on the global `MAPPING` rwlock during unrelated 4K remaps.
    busy: Mutex<()>,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

struct Kept {
    entries: Vec<((usize, usize, usize), Vec<u8>)>,
    bytes: usize,
}

impl Kept {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
        }
    }

    fn take(&mut self, key: (usize, usize, usize), size: usize) -> Option<Vec<u8>> {
        let pos = self
            .entries
            .iter()
            .position(|(k, bytes)| *k == key && bytes.len() == size)?;
        let (_, bytes) = self.entries.swap_remove(pos);
        self.bytes = self.bytes.saturating_sub(bytes.len());
        Some(bytes)
    }

    fn store(&mut self, key: (usize, usize, usize), bytes: Vec<u8>, cap: usize) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let old = self.entries.swap_remove(pos).1;
            self.bytes = self.bytes.saturating_sub(old.len());
        }
        let len = bytes.len();
        if len > cap {
            return;
        }
        while self.bytes.saturating_add(len) > cap && !self.entries.is_empty() {
            let evicted = self.entries.remove(0).1;
            self.bytes = self.bytes.saturating_sub(evicted.len());
        }
        self.bytes = self.bytes.saturating_add(len);
        self.entries.push((key, bytes));
    }

    fn retain_by(&mut self, mut keep: impl FnMut(usize, usize, usize) -> bool) {
        self.entries.retain(|((owner, at, end), bytes)| {
            let kept = keep(*owner, *at, *end);
            if !kept {
                self.bytes = self.bytes.saturating_sub(bytes.len());
            }
            kept
        });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::new());

struct Pool {
    by_size: BTreeMap<u64, Vec<ID3D12Resource>>,
    bytes: u64,
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    by_size: BTreeMap::new(),
    bytes: 0,
});

fn pool_cap() -> u64 {
    if crate::residency::limited_host_ram() {
        8 << 20
    } else {
        32 << 20
    }
}

fn kept_cap() -> usize {
    if crate::residency::limited_host_ram() {
        8 << 20
    } else {
        32 << 20
    }
}

fn pooled(size: u64) -> bool {
    (1..=1 << 20).contains(&size)
}

fn ready_buffer(size: u64) -> Option<ID3D12Resource> {
    if !pooled(size) {
        return None;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let group = pool.by_size.get_mut(&size)?;
    let buffer = group.pop()?;
    if group.is_empty() {
        pool.by_size.remove(&size);
    }
    pool.bytes = pool.bytes.saturating_sub(size.next_multiple_of(65536));
    Some(buffer)
}

fn recycle(size: u64, buffer: ID3D12Resource) {
    if !pooled(size) {
        return;
    }
    let overflow = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let charge = size.next_multiple_of(65536);
        if pool.bytes.saturating_add(charge) <= pool_cap() {
            pool.bytes = pool.bytes.saturating_add(charge);
            pool.by_size.entry(size).or_default().push(buffer);
            None
        } else {
            Some(buffer)
        }
    };
    // 超额回读缓冲在释放 `POOL` 锁后析构，避免持锁触发驱动 COM 释放阻塞。
    drop(overflow);
}

static WAITING: Mutex<Vec<Back>> = Mutex::new(Vec::new());
static WAITS: AtomicBool = AtomicBool::new(false);

/// Releases cached readback buffers and tiled scratch buffers under host RAM pressure.
pub(crate) fn trim() {
    let dropped: Vec<ID3D12Resource> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.bytes = 0;
        std::mem::take(&mut pool.by_size)
            .into_values()
            .flatten()
            .collect()
    };
    drop(dropped);
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket {
        owner,
        at,
        end,
        valid: AtomicBool::new(true),
        busy: Mutex::new(()),
    });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(usize, usize, usize) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    let hit: Vec<Arc<Ticket>> = {
        let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
        let mut hit = Vec::new();
        tickets.retain(|weak| {
            let Some(ticket) = weak.upgrade() else {
                return false;
            };
            if matches(ticket.owner, ticket.at, ticket.end) {
                ticket.valid.store(false, Ordering::Release);
                hit.push(ticket);
            }
            true
        });
        hit
    };
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain_by(|owner, at, end| !matches(owner, at, end));
    for ticket in hit {
        drop(ticket.busy.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

pub(crate) fn released(owner: usize) {
    invalidate(|of, _, _| of == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|_, start, _| start == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|_, start, stop| at < stop && start < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    fn key(&self) -> (usize, usize, usize) {
        (self.ticket.owner, self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let buffer = ready_buffer(total).or_else(|| host.read_back_buffer(total))?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back {
        buffer,
        size: total,
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
    })
}

/// Whether completed texture readbacks are waiting to be tiled into title memory.
pub(crate) fn has_waiting() -> bool {
    WAITS.load(Ordering::Acquire)
}

/// Queues completed readbacks, superseding older copies of the same texture
/// allocation and recycling their readback buffers back to the pool.
pub(crate) fn enqueue(backs: Vec<Back>) {
    if backs.is_empty() {
        return;
    }
    let mut superseded: Vec<(u64, ID3D12Resource)> = Vec::new();
    {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        for back in backs {
            let key = back.key();
            if let Some(pos) = waiting.iter().position(|older| older.key() == key) {
                let older = waiting.swap_remove(pos);
                superseded.push((older.size, older.buffer));
            }
            waiting.push(back);
        }
        WAITS.store(true, Ordering::Release);
    }
    for (size, buffer) in superseded {
        recycle(size, buffer);
    }
}

/// Queues and immediately tiles completed readbacks into title memory.
pub(crate) fn land(backs: Vec<Back>) {
    enqueue(backs);
    flush();
}

/// 校验一组客体内存半开区间 `[at, end)` 是否两两互不重叠；
/// 仅当全部目标地址互不相交时才允许并行写回，避免跨 `owner` 别名纹理并发覆写撕裂或新旧帧乱序。
fn ranges_disjoint<T>(items: &[T], mut range_of: impl FnMut(&T) -> (usize, usize)) -> bool {
    for i in 0..items.len() {
        let (a_start, a_end) = range_of(&items[i]);
        for item in &items[i + 1..] {
            let (b_start, b_end) = range_of(item);
            if a_start < b_end && b_start < a_end {
                return false;
            }
        }
    }
    true
}

/// Tiles all queued completed readbacks into title memory and recycles their buffers.
/// 当批量存在多个目标客体地址两两互不重叠的已完成纹理回读时，复用 `land::each` 并行执行 `layout.tile` + `copy_mapped`；
/// 若存在任意跨 `owner` 区间重叠则严格按入队顺序串行写回，保证新旧帧顺序与内存一致性。
pub(crate) fn flush() {
    if !WAITS.load(Ordering::Acquire) {
        return;
    }
    let backs = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        WAITS.store(false, Ordering::Release);
        std::mem::take(&mut *waiting)
    };
    if backs.len() > 1 && ranges_disjoint(&backs, Back::range) {
        crate::land::each(backs.len(), &|i| put(&backs[i]));
    } else {
        for back in &backs {
            put(back);
        }
    }
    for back in backs {
        recycle(back.size, back.buffer);
    }
}

/// Once the list has run, tile its texels back into the same title allocation.
fn put(back: &Back) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    static UNTILED: AtomicU64 = AtomicU64::new(0);
    let _busy = back.ticket.busy.lock().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let key = back.key();
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take(key, size);
    let mut tiled = match kept {
        Some(tiled) => tiled,
        None => {
            let mut tiled = vec![0u8; size];
            // Keep title bytes the subresources do not cover.
            if !crate::host::read_into(at as *const u8, &mut tiled) {
                return;
            }
            tiled
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
    }
    for (i, (footprint, &rows)) in back.footprints.iter().zip(&back.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(&mut tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            let failed = UNTILED.fetch_add(1, Ordering::Relaxed) + 1;
            if failed.is_power_of_two() {
                let d = &back.layout.desc;
                tracing::warn!(
                    ?e,
                    failed,
                    mip,
                    slice,
                    swizzle = d.swizzle.0,
                    width = d.width,
                    height = d.height,
                    element_bytes = d.element_bytes,
                    "a texture copied back could not be tiled; title memory keeps what it had"
                );
            }
            // SAFETY: mapped above.
            unsafe { back.buffer.Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { back.buffer.Unmap(0, None) };
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check validity under KEPT lock so concurrent invalidate() never leaves an orphan.
        if back.ticket.valid.load(Ordering::Acquire) {
            kept.store(key, tiled, kept_cap());
        }
    }
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(
            copied,
            bytes = size,
            swizzle = back.layout.desc.swizzle.0,
            not_tiled = UNTILED.load(Ordering::Relaxed),
            "texture readback landed"
        );
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A texture of a kind copied back is left out where its layout cannot be
    /// tiled (here the library's pick for a render target, but for the one
    /// whose addresses are known: the ocean's height map), before anything
    /// is recorded; each kind is said once.
    #[test]
    fn a_layout_that_cannot_be_tiled_is_not_copied_back() {
        type Release = extern "system" fn(This) -> u32;
        let made =
            |format, layout, flags| crate::resource::test_texture(256, 256, format, layout, flags);
        // The library's pick without and with the render target flag (4:
        // unordered access), linear, 64 KiB standard and its XOR form.
        for (format, layout, flags, want) in [
            (41, 0, 4, true),
            (41, 0, 5, true),
            (16, 0, 5, false),
            (41, 1, 5, true),
            (41, 0x109, 4, true),
            (41, 0x119, 4, false),
        ] {
            let texture = made(format, layout, flags);
            assert_eq!(
                wanted(texture),
                want,
                "format {format} layout {layout:#x} flags {flags}"
            );
            assert_eq!(wanted(texture), want);
            assert_eq!(crate::object::slot::<Release>(texture, 0x10)(texture), 0);
        }
        assert!(note_left_out([1, 2, 3, 4, 5]));
        assert!(note_left_out([1, 2, 3, 4, 6]));
        assert!(!note_left_out([1, 2, 3, 4, 5]));
        assert!(!note_left_out([1, 2, 3, 4, 5]));
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn invalidate_waits_only_for_matching_ticket_busy_not_unrelated_ones() {
        let water = track(191, 0x10_0000, 0x14_0000);
        let other = track(192, 0x80_0000, 0x84_0000);
        let busy = water.busy.lock().unwrap();

        // Remapping an unrelated 4K texture range must not block on `water.busy`.
        remapped(0x80_0000, 0x4_0000);
        assert!(!other.valid.load(Ordering::Acquire));
        assert!(water.valid.load(Ordering::Acquire));

        // Remapping the overlapping water range must invalidate and wait until `busy` drops.
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = done.clone();
        let handle = std::thread::spawn(move || {
            remapped(0x11_0000, 0x1_0000);
            done_bg.store(true, Ordering::Release);
        });
        while water.valid.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(busy);
        handle.join().unwrap();
        assert!(done.load(Ordering::Acquire));
    }

    #[test]
    fn kept_buffer_cache_replaces_and_caps_bytes() {
        let mut kept = Kept::new();
        kept.store((1, 0x1000, 0x1100), vec![1u8; 256], 512);
        kept.store((2, 0x2000, 0x2100), vec![2u8; 256], 512);
        assert_eq!(kept.bytes, 512);

        // Storing a 3rd entry evicts the oldest one to stay within cap.
        kept.store((3, 0x3000, 0x3100), vec![3u8; 256], 512);
        assert_eq!(kept.bytes, 512);
        assert!(kept.take((1, 0x1000, 0x1100), 256).is_none());

        // Replacing an existing key updates bytes without duplicating.
        kept.store((2, 0x2000, 0x2100), vec![9u8; 256], 512);
        assert_eq!(kept.bytes, 512);
        let got = kept.take((2, 0x2000, 0x2100), 256).unwrap();
        assert_eq!(got[0], 9);
        assert_eq!(kept.bytes, 256);

        // Invalidating matching entries clears both entries and byte count.
        kept.retain_by(|owner, _, _| owner != 3);
        assert_eq!(kept.bytes, 0);
    }

    #[test]
    fn ranges_disjoint_detects_cross_owner_overlap_and_allows_adjacent_or_disjoint() {
        let id = |r: &(usize, usize)| *r;
        assert!(ranges_disjoint(&[], id));
        assert!(ranges_disjoint(&[(0x1000, 0x2000)], id));
        // 首尾相接但不相交：允许并行。
        assert!(ranges_disjoint(&[(0x1000, 0x2000), (0x2000, 0x3000), (0x5000, 0x6000)], id));
        // 跨 owner 部分重叠或完全重合：必须退回串行按序写回。
        assert!(!ranges_disjoint(&[(0x1000, 0x3000), (0x2800, 0x4000)], id));
        assert!(!ranges_disjoint(&[(0x1000, 0x2000), (0x4000, 0x5000), (0x1000, 0x2000)], id));
    }
}
