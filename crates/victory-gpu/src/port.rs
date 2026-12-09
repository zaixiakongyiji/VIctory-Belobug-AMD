//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VICTORY_PORT_CONSTANTS`, off by default).
//!
//! What the title does (game_scarlett_master.exe, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten: its RAII guard is retired through `crate::host::retire` and
//! unmaps our view once every placed buffer and the `ID3D12Heap` itself have
//! been completely destroyed.
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{Placed, cover, stretch};

const K64: u64 = 64 << 10;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VICTORY_PORT_CONSTANTS`: `1` turns renderer port #1 on (title buffers
/// and windows of title memory in the title's 32-bit graphics memory, view
/// memory that is one stretch of a section, used in place); unset or
/// anything else: off, everything as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #1.
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1") || all())
}

/// `VICTORY_PORT_ALL=1`: renderer port #1 for all of the title's memory
/// that is one stretch of a section, not only its 32-bit graphics memory
/// (turns the port on by itself).
fn all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("VICTORY_PORT_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// 挂载在 placed `ID3D12Resource` 或 `ID3D12Heap` 私有数据上的极轻 COM 析构哨兵：
/// - `PlacedBuffer`：当 placed buffer 彻底销毁触发 `Release()` 时递减 `live_buffers`；
/// - `HeapDestroyed`：当 `ID3D12Heap` 彻底销毁触发 `Release()` 时将 `heap_destroyed` 置为 `true`。
enum GuardAction {
    PlacedBuffer(Arc<AtomicUsize>),
    HeapDestroyed(Arc<AtomicBool>),
}

#[repr(C)]
struct ComReleaseGuard {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    action: GuardAction,
}

struct GuardMethods([*const (); 3]);
// SAFETY: 仅包含静态 COM 函数指针，跨线程只读共享安全。
unsafe impl Sync for GuardMethods {}

static GUARD_METHODS: GuardMethods = GuardMethods([
    guard_query as *const (),
    guard_add_ref as *const (),
    guard_release as *const (),
]);

unsafe extern "system" fn guard_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: 遵循 COM `IUnknown::QueryInterface` 约定；`out` 与 `iid` 均已判空。
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            guard_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn guard_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` 指向存活的 `ComReleaseGuard` 堆对象。
    unsafe { (*this.cast::<ComReleaseGuard>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn guard_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` 指向存活的 `ComReleaseGuard`；末引用释放 Box 并执行回调。
    unsafe {
        let left = (*this.cast::<ComReleaseGuard>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<ComReleaseGuard>());
            match gone.action {
                GuardAction::PlacedBuffer(ref count) => {
                    count.fetch_sub(1, Ordering::AcqRel);
                }
                GuardAction::HeapDestroyed(ref flag) => {
                    flag.store(true, Ordering::Release);
                }
            }
        }
        left
    }
}

/// 将析构计数哨兵绑定到 placed `ID3D12Resource`；若挂载失败则保持 `live_buffers >= 1`（安全失败，永不误解映）。
fn attach_placed_guard(buffer: &ID3D12Resource, live_buffers: &Arc<AtomicUsize>) {
    const KEY: GUID = GUID::from_u128(0x9a2c4b8e_1d3f_4a7b_8c6e_5d2f1a0e9c34);
    live_buffers.fetch_add(1, Ordering::AcqRel);
    let made = Box::into_raw(Box::new(ComReleaseGuard {
        methods: &GUARD_METHODS.0,
        references: AtomicU32::new(1),
        action: GuardAction::PlacedBuffer(Arc::clone(live_buffers)),
    }));
    // SAFETY: 新建 COM 对象初始计数为 1；`IUnknown::from_raw` 接管该计数并在离开作用域时释放，
    // 成功时 D3D12 内部已自行 AddRef；失败则 `mem::forget(object)` 避免误减 `live_buffers`。
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            std::mem::forget(object);
        }
    }
}

/// 将堆析构哨兵绑定到 `ID3D12Heap`；成功返回 `true`，失败返回 `false`（放弃自动解映以保安全）。
fn attach_heap_guard(heap: &ID3D12Heap, heap_destroyed: &Arc<AtomicBool>) -> bool {
    const KEY: GUID = GUID::from_u128(0x4f7e2d1a_8b9c_4e35_a120_6c8b3f5e7d91);
    let made = Box::into_raw(Box::new(ComReleaseGuard {
        methods: &GUARD_METHODS.0,
        references: AtomicU32::new(1),
        action: GuardAction::HeapDestroyed(Arc::clone(heap_destroyed)),
    }));
    // SAFETY: 新建 COM 对象初始计数为 1；`IUnknown::from_raw` 接管该计数并在离开作用域时释放，
    // 成功时 D3D12 内部已自行 AddRef；失败则 `mem::forget(object)` 保持 `heap_destroyed == false`。
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if heap.SetPrivateDataInterface(&KEY, &object).is_err() {
            std::mem::forget(object);
            return false;
        }
    }
    true
}

/// A stretch of title memory opened as a heap through a view of ours.
struct Region {
    start: u64,
    end: u64,
    heap: ID3D12Heap,
    /// 本模块经 `MapViewOfFile` 映射的独立视图基址（`0` 表示放弃自动解映）。
    view: usize,
    /// 该堆上尚未彻底析构的 placed `ID3D12Resource` 数量。
    live_buffers: Arc<AtomicUsize>,
    /// `ID3D12Heap` 自身私有数据析构回调是否已触发。
    heap_destroyed: Arc<AtomicBool>,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Region {}

/// 已被 [`forget`] 移出的区域视图 RAII 回收卫兵：
/// 经由 [`crate::host::retire`] 延后至少 `bury_lag()` 个提交后再检查回收；
/// 仅当全部 placed buffer 已析构（`live_buffers == 0`）、外部无堆克隆（`references == 1`）、
/// 释放最后一份 `ID3D12Heap` 且确认其私有数据析构回调已触发（`heap_destroyed == true`）后，
/// 才调用一次 `UnmapViewOfFile` 并立即清零 `view`，彻底杜绝 UAF 与双重解映。
struct RetiredRegion {
    heap: Option<ID3D12Heap>,
    view: usize,
    live_buffers: Arc<AtomicUsize>,
    heap_destroyed: Arc<AtomicBool>,
}

// SAFETY: D3D12 heaps are free-threaded; `view` is an opaque address exclusively owned by this guard.
unsafe impl Send for RetiredRegion {}

const MAX_PENDING_UNMAP: usize = 256;
static PENDING_UNMAP: Mutex<Vec<RetiredRegion>> = Mutex::new(Vec::new());
static PENDING_UNMAP_COUNT: AtomicUsize = AtomicUsize::new(0);
static UNMAPPED_VIEWS: AtomicU64 = AtomicU64::new(0);

impl RetiredRegion {
    /// 尝试立即释放堆并解除视图映射；返回 `true` 表示已解映或无需解映，`false` 表示仍有活引用需延后。
    fn try_unmap_now(&mut self) -> bool {
        if self.view == 0 {
            return true;
        }
        if self.live_buffers.load(Ordering::Acquire) != 0 {
            return false;
        }
        if self.heap.as_ref().is_some_and(|heap| crate::host::references(heap) != 1) {
            return false;
        }
        // 所有 placed buffer 均已销毁且无其他外部堆引用，同步释放最后一份 `ID3D12Heap`。
        drop(self.heap.take());
        // 核验 `ID3D12Heap` 私有数据销毁回调确已执行（确保内核 `ExistingSysMem` 页锁已解除）。
        if !self.heap_destroyed.load(Ordering::Acquire) {
            return false;
        }
        // SAFETY: `self.view` 为 `open_region` 经 `MapViewOfFile` 映射的独占视图；
        // 全部 placed buffer 与 `ID3D12Heap` 已彻底销毁，且解映成功后立即清零 `self.view` 防双重解映。
        let ok = unsafe {
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.view as *mut _,
            })
        };
        if ok != 0 {
            self.view = 0;
            UNMAPPED_VIEWS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }
}

impl Drop for RetiredRegion {
    fn drop(&mut self) {
        if self.view == 0 {
            return;
        }
        if self.try_unmap_now() {
            return;
        }
        let mut parked = RetiredRegion {
            heap: self.heap.take(),
            view: std::mem::replace(&mut self.view, 0),
            live_buffers: Arc::clone(&self.live_buffers),
            heap_destroyed: Arc::clone(&self.heap_destroyed),
        };
        let mut pending = PENDING_UNMAP.lock().unwrap_or_else(|e| e.into_inner());
        if pending.len() < MAX_PENDING_UNMAP {
            pending.push(parked);
            PENDING_UNMAP_COUNT.store(pending.len(), Ordering::Release);
        } else {
            // 达到有界上限时保守放弃该视图自动解映，先清零 `view` 再在锁外析构，严防重入死锁。
            parked.view = 0;
            drop(pending);
            drop(parked);
        }
    }
}

/// 排空此前因外部引用未归零而延后解映的视图（零锁快径：队列为空时仅一次原子加载）。
fn drain_pending_unmaps() {
    if PENDING_UNMAP_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let batch = {
        let mut pending = PENDING_UNMAP.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            PENDING_UNMAP_COUNT.store(0, Ordering::Release);
            return;
        }
        PENDING_UNMAP_COUNT.store(0, Ordering::Release);
        std::mem::take(&mut *pending)
    };
    // 严格在锁外执行堆释放与 `UnmapViewOfFile`，避免持 `PENDING_UNMAP` 锁触发 D3D12 Release 或 Drop 重入。
    let mut keep = Vec::new();
    for mut region in batch {
        if !region.try_unmap_now() {
            keep.push(region);
        }
    }
    if !keep.is_empty() {
        let mut overflow = Vec::new();
        {
            let mut pending = PENDING_UNMAP.lock().unwrap_or_else(|e| e.into_inner());
            for mut region in keep {
                if pending.len() < MAX_PENDING_UNMAP {
                    pending.push(region);
                } else {
                    region.view = 0;
                    overflow.push(region);
                }
            }
            PENDING_UNMAP_COUNT.store(pending.len(), Ordering::Release);
        }
        drop(overflow);
    }
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory.
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && at.checked_add(len).is_some_and(|end| (end <= LOW || all()) && len > 0)
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap. `None` leaves the caller to do what it did before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !wanted(start, len) {
        return None;
    }
    let host = crate::host::host()?;
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region holding the pages of `[start, start +
/// len)`, opened if none does, and a buffer placed in it. `Err` with the
/// statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    drain_pending_unmaps();
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            let region = open_region(device, at, end)?;
            regions.push(region);
            let n = regions.len() - 1;
            let r = &regions[n];
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(r.end - r.start, Ordering::Relaxed);
            bounds(&regions);
            n
        }
    };
    let region = &regions[i];
    let buffer = crate::inplace::place(device, &region.heap, at - region.start, end - at).map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    attach_placed_guard(&buffer, &region.live_buffers);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at })
}

/// Opens the stretch around `[at, end)` (64 KiB aligned) as a heap through
/// a view of ours of the same pages.
fn open_region(device: &ID3D12Device, at: u64, end: u64) -> Result<Region, (usize, String)> {
    let Some((first, bytes, section, offset)) = stretch(at as usize, (end - at) as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, (end - at) as usize))));
    };
    // The whole stretch, kept to what may be ported: the next buffer in it
    // finds the region made.
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if !all() && first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if bytes > MOST {
        // Only what was asked for.
        offset += at - first;
        (first, bytes) = (at, end - at);
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((5, format!("no view of the stretch: {}", std::io::Error::last_os_error())));
    }
    let unmap = || {
        // SAFETY: our own view, nothing opened on it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    };
    if !committed(view, bytes as usize) {
        unmap();
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view, bytes as usize)) {
        Ok(heap) => {
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{section:#x}"),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{view:#x}"),
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            let live_buffers = Arc::new(AtomicUsize::new(0));
            let heap_destroyed = Arc::new(AtomicBool::new(false));
            // 仅当堆析构哨兵挂载成功时记录 `view`，待 `forget()` 经 `host::retire` 确认全部缓冲与堆销毁后安全解映。
            let view = if attach_heap_guard(&heap, &heap_destroyed) { view } else { 0 };
            Ok(Region {
                start: first,
                end: first + bytes,
                heap,
                view,
                live_buffers,
                heap_destroyed,
            })
        }
        Err(e) => {
            unmap();
            Err((5, format!("refused by the host: {e}")))
        }
    }
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at + len {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

fn bounds(regions: &[Region]) {
    let lo = regions.iter().map(|r| r.start).min().unwrap_or(0);
    let hi = regions.iter().map(|r| r.end).max().unwrap_or(0);
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if BOUNDS[1].load(Ordering::Relaxed) <= at || BOUNDS[0].load(Ordering::Relaxed) >= end {
        drain_pending_unmaps();
        return;
    }
    let gone: Vec<RetiredRegion> = {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        let mut keep = Vec::with_capacity(regions.len());
        let mut gone = Vec::new();
        for r in regions.drain(..) {
            if r.end <= at || r.start >= end {
                keep.push(r);
            } else {
                gone.push(RetiredRegion {
                    heap: Some(r.heap),
                    view: r.view,
                    live_buffers: r.live_buffers,
                    heap_destroyed: r.heap_destroyed,
                });
            }
        }
        *regions = keep;
        STATS[7].fetch_add(gone.len() as u64, Ordering::Relaxed);
        bounds(&regions);
        gone
    };
    if !gone.is_empty() {
        // 经由 `host::retire` 延迟至少 `bury_lag()` 个提交后再尝试释放堆并解除视图映射。
        crate::host::retire(gone);
    }
    drain_pending_unmaps();
}

/// Whether `[at, at + len)` touches ported memory (a quick look).
fn touches(at: usize, len: usize) -> bool {
    let hi = BOUNDS[1].load(Ordering::Relaxed);
    hi != 0 && (at as u64) < hi && (at as u64).saturating_add(len as u64) > BOUNDS[0].load(Ordering::Relaxed)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    drain_pending_unmaps();
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let unmapped = UNMAPPED_VIEWS.load(Ordering::Relaxed);
    tracing::info!(
        "renderer port 1 (VICTORY_PORT_CONSTANTS=1): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer; {} regions \
         forgotten ({} views unmapped, other pages mapped there)",
        s[0],
        s[1] >> 20,
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        unmapped,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the title's 32-bit memory is asked for.
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        // The switch is read once from the environment; tests do not set
        // it, so nothing is wanted.
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe_1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// 验证 `RetiredRegion` 严格等待 placed buffer 与 `ID3D12Heap` 全部释放后才解除视图映射，
    /// 期间经 `PENDING_UNMAP` 安全延后，解映后绝不发生双重解映或 UAF。
    #[test]
    fn warp_forgotten_region_view_unmaps_only_after_buffers_and_heap_release() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY: 测试内自建匿名 section 与独立映射视图，并在结束前彻底释放。
        unsafe {
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                (2 * K) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, 2 * K).Value as usize;
            assert_ne!(view, 0, "{}", std::io::Error::last_os_error());
            assert!(committed(view, 2 * K));

            let heap = crate::inplace::open(&device, crate::inplace::From::Part(view, 2 * K))
                .expect("open heap on committed section view");
            let live_buffers = Arc::new(AtomicUsize::new(0));
            let heap_destroyed = Arc::new(AtomicBool::new(false));
            assert!(attach_heap_guard(&heap, &heap_destroyed));

            let buffer = crate::inplace::place(&device, &heap, 0, K as u64).expect("place buffer in heap");
            attach_placed_guard(&buffer, &live_buffers);
            let extra_heap = heap.clone();

            let mut retired = RetiredRegion {
                heap: Some(heap),
                view,
                live_buffers: Arc::clone(&live_buffers),
                heap_destroyed: Arc::clone(&heap_destroyed),
            };

            // 1. placed buffer 仍存活（live_buffers == 1）：禁止释放堆或解映视图。
            assert_eq!(live_buffers.load(Ordering::Acquire), 1);
            assert!(!retired.try_unmap_now());
            assert!(!heap_destroyed.load(Ordering::Acquire));
            assert!(committed(view, 2 * K));

            // 2. placed buffer 析构后（live_buffers == 0），若仍有外部堆克隆（references == 2）：仍禁止解映。
            drop(buffer);
            assert_eq!(live_buffers.load(Ordering::Acquire), 0);
            assert!(!retired.try_unmap_now());
            assert!(!heap_destroyed.load(Ordering::Acquire));
            assert!(committed(view, 2 * K));

            // 3. 在外部堆克隆仍存活时析构 `RetiredRegion`：应停泊进 `PENDING_UNMAP`，`drain_pending_unmaps` 也不提前解映。
            drop(retired);
            assert!(PENDING_UNMAP_COUNT.load(Ordering::Acquire) >= 1);
            drain_pending_unmaps();
            assert!(!heap_destroyed.load(Ordering::Acquire));
            assert!(committed(view, 2 * K));

            // 4. 释放最后一份外部堆克隆并排空 `PENDING_UNMAP`：堆彻底析构并安全解除视图映射。
            let before_unmapped = UNMAPPED_VIEWS.load(Ordering::Relaxed);
            drop(extra_heap);
            drain_pending_unmaps();
            assert!(heap_destroyed.load(Ordering::Acquire));
            assert!(UNMAPPED_VIEWS.load(Ordering::Relaxed) >= before_unmapped + 1);
            assert!(!PENDING_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|r| r.view == view));

            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let queried = mem::VirtualQuery(view as *const _, &mut info, size_of_val(&info));
            assert!(
                queried == 0 || info.State == mem::MEM_FREE || info.AllocationBase as usize != view,
                "view {view:#x} should be unmapped after heap destruction"
            );

            // 5. 再次排空不会双重解映。
            drain_pending_unmaps();
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// 不依赖 D3D12 设备的状态机单测：核验 `live_buffers` / `heap_destroyed` 门控与防双重解映清零不变量。
    #[test]
    fn retired_region_guards_prevent_early_or_double_unmap_without_d3d() {
        const K: usize = 64 << 10;
        // SAFETY: 测试内自建匿名 section 与视图，并在结束前释放。
        unsafe {
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, K).Value as usize;
            assert_ne!(view, 0);

            let live_buffers = Arc::new(AtomicUsize::new(1));
            let heap_destroyed = Arc::new(AtomicBool::new(false));
            let mut retired = RetiredRegion {
                heap: None,
                view,
                live_buffers: Arc::clone(&live_buffers),
                heap_destroyed: Arc::clone(&heap_destroyed),
            };

            assert!(!retired.try_unmap_now());
            assert!(committed(view, K));

            live_buffers.store(0, Ordering::Release);
            assert!(!retired.try_unmap_now());
            assert!(committed(view, K));

            heap_destroyed.store(true, Ordering::Release);
            let before = UNMAPPED_VIEWS.load(Ordering::Relaxed);
            assert!(retired.try_unmap_now());
            assert_eq!(retired.view, 0);
            assert!(UNMAPPED_VIEWS.load(Ordering::Relaxed) >= before + 1);

            // 重复调用与随后 Drop 均为安全无操作（0 次双重解映）。
            assert!(retired.try_unmap_now());
            drop(retired);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }
}
