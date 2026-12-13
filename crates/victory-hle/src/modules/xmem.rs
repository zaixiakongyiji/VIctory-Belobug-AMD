//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEM_RESET, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile3, MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE,
    SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);
/// Exact bytes of physical-page sections currently owned by the title
/// (`XMemAllocatePhysicalPages` / `Section::drop`), reported in
/// `XMemGetWorkingSetStatistics` instead of host GPU VRAM commit.
static TITLE_PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Exact bytes of default-heap allocations currently owned by the title.
static TITLE_HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// Address space below 4 GiB kept free for the title's 32-bit heap (185 MB,
/// kind 0x42000, flags 7), reserved at start before host DLLs, drivers and
/// overlays scatter allocations over the low 4 GiB. Without it the title's
/// reservation failed on some PCs ("not enough memory resources", issue #2)
/// and the title stopped before its first frame, every start.
// ponytail: one fixed 192 MiB hold; size it from the title's request if another build asks for more.
const LOW_HOLD: usize = 192 << 20;
static LOW_HELD: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

/// Reserves [`LOW_HOLD`] below 4 GiB (above 64 KiB) for the title's 32-bit
/// heap. Call once, as early as possible. `VICTORY_LOW_HOLD=0`: not.
pub fn hold_low_address_space() {
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
    if std::env::var_os("VICTORY_LOW_HOLD").is_some_and(|v| v == "0") {
        return;
    }
    let mut held = LOW_HELD.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_some() {
        return;
    }
    // Lowest free 64 KiB-aligned stretch that fits, scanning up from 256 MiB
    // (where the title's heap lands on a clean start), then from 64 KiB.
    for start in [0x1000_0000usize, 0x1_0000] {
        let mut at = start;
        while at + LOW_HOLD <= u32::MAX as usize {
            // SAFETY: a plain reservation at a fixed address, or nothing.
            let p = unsafe { VirtualAlloc(at as *const c_void, LOW_HOLD, MEM_RESERVE, PAGE_NOACCESS) };
            if !p.is_null() {
                *held = Some(p as usize);
                tracing::info!(at = format_args!("{:#x}", p as usize), mb = LOW_HOLD >> 20, "low address space held for the title's 32-bit heap");
                return;
            }
            at += 16 << 20;
        }
    }
    tracing::warn!("no low address space could be held for the title's 32-bit heap");
}

/// Gives back the held stretch so a 32-bit request can take it.
fn release_low_hold() -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    let Some(at) = LOW_HELD.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return false;
    };
    // SAFETY: our own reservation, released whole.
    unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) != 0 }
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // The title's 32-bit heap: the stretch held for it is let go just before.
    if flags & ADDRESS_32BIT != 0 && base.is_null() {
        release_low_hold();
    }
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    let mut at = allocate(&mut parameter);
    // A 32-bit request that found no room below 4 GiB: the guards there
    // make way for it.
    if at.is_null() && constrained && highest < FOUR_GIB {
        at = low_guards::retry(size, || allocate(&mut parameter));
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    if !at.is_null() && !placeholder {
        victory_gpu::title_memory_allocated(at as usize, size);
    }
    // (The Starry Studio's sandbox asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    note_protection(asked, kind, flags, at as usize, size);
    at
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    victory_gpu::title_memory_protection(at, size, protect);
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        TITLE_HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        TITLE_HEAP_BYTES.fetch_sub(size, Ordering::Relaxed);
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
    /// File backing for `VICTORY_FILE_PHYSICAL=1`: keeps the mapping alive
    /// and is removed on drop (and automatically on process exit via
    /// `FILE_FLAG_DELETE_ON_CLOSE`).
    backing: Option<(std::fs::File, PathBuf)>,
    /// 当前在 `PHYSICAL.views` 中引用该 Section 的活跃视图计数（供慢调用探针低开销观测）。
    active_views: AtomicU32,
    /// 是否属于 Port 1 就地堆候选 Section（32 位图形堆或 `VICTORY_PORT_ALL=1` 多页连续区）。
    port1: AtomicBool,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `VICTORY_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("VICTORY_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            let file_backed = self.backing.is_some();
            if !commit(base + page * PAGE, run * PAGE, file_backed) {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        let file_backed = self.backing.is_some();
        let meta = CallMeta::from_section(base, len, self, index, false, false);
        if !counted_meta(Call::Commit, meta, || commit(base, len, file_backed)) {
            return false;
        }
        for p in pages {
            let (word, bit) = bit(p);
            word.fetch_or(bit, Ordering::AcqRel);
        }
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        TITLE_PHYSICAL_BYTES.fetch_sub(self.pages * PAGE, Ordering::Relaxed);
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        victory_gpu::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
        if let Some((file, path)) = self.backing.take() {
            drop(file);
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: BTreeMap<usize, usize>,
}

impl Physical {
    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }

    /// 登记新映射视图并同步维护所属 Section 的活跃视图数与 Port 1 标记。
    fn insert_view(&mut self, base: usize, len: usize, slice: Slice) {
        slice.section.active_views.fetch_add(1, Ordering::Relaxed);
        if (base < FOUR_GIB && port_on()) || (len > PAGE && port_all_on()) {
            slice.section.port1.store(true, Ordering::Relaxed);
        }
        if let Some((_, old)) = self.views.insert(base, (len, slice)) {
            old.section.active_views.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// 移除已映射视图并同步递减所属 Section 的活跃视图数。
    fn remove_view(&mut self, base: usize) -> Option<(usize, Slice)> {
        let removed = self.views.remove(&base)?;
        removed.1.section.active_views.fetch_sub(1, Ordering::Relaxed);
        Some(removed)
    }

    /// 已知某占位符洞是否恰好起始于 `at`。
    fn hole_starts(&self, at: usize) -> bool {
        self.holes.contains_key(&at)
    }

    /// 已知某占位符洞是否恰好结束于 `at`。
    fn hole_ends(&self, at: usize) -> bool {
        self.holes
            .range(..at)
            .next_back()
            .is_some_and(|(&start, &len)| start.saturating_add(len) == at)
    }

    /// 移除与 `[base, end)` 相交的全部已知洞记录，返回是否存在重叠洞（用于判断是否需合并占位符）。
    fn clear_holes_overlapping(&mut self, base: usize, end: usize) -> bool {
        let first = self
            .holes
            .range(..=base)
            .next_back()
            .filter(|(start, len)| start.saturating_add(**len) > base)
            .map(|(&start, _)| start);
        let keys: Vec<usize> = first
            .into_iter()
            .chain(self.holes.range(base.saturating_add(1)..end).map(|(&start, _)| start))
            .collect();
        if keys.is_empty() {
            return false;
        }
        for k in keys {
            self.holes.remove(&k);
        }
        true
    }

    /// 统计与 `[base, base + len)` 重叠的视图数量（达到 `cap` 即停止，用于自适应锁预算控制）。
    fn count_views_in(&self, base: usize, len: usize, cap: usize) -> usize {
        if len == 0 || cap == 0 {
            return 0;
        }
        let end = base.saturating_add(len);
        let mut count = 0usize;
        if self
            .views
            .range(..=base)
            .next_back()
            .is_some_and(|(&at, &(size, _))| at.saturating_add(size) > base)
        {
            count += 1;
            if count >= cap {
                return count;
            }
        }
        for _ in self.views.range(base.saturating_add(1)..end) {
            count += 1;
            if count >= cap {
                return count;
            }
        }
        count
    }

    /// 统计完全落入 `[base, base + len)` 内部的既有视图数（`at >= base && at + size <= end`），至多计数到 `cap`。
    /// 判定口径与 `unmap_excess_views_yielding` 严格一致，避免跨边界视图导致让锁循环空转。
    fn count_interior_views_in(&self, base: usize, len: usize, cap: usize) -> usize {
        if len == 0 || cap == 0 {
            return 0;
        }
        let end = base.saturating_add(len);
        let mut count = 0usize;
        for (&at, &(size, _)) in self.views.range(base..end) {
            if at >= base && at.saturating_add(size) <= end {
                count += 1;
                if count >= cap {
                    return count;
                }
            }
        }
        count
    }

    /// 判断 `at` 是否严格落入某条既有视图内部（`vbase < at < vbase + vlen`）。
    fn splits_existing_view(&self, at: usize) -> bool {
        self.views
            .range(..at)
            .next_back()
            .is_some_and(|(&vbase, &(vlen, _))| vbase < at && at < vbase.saturating_add(vlen))
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flatten().map(|&at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }

    /// 零分配判断某物理切片当前是否仍被任一客体虚拟视图映射。
    fn is_shown(&self, slice: &Slice) -> bool {
        let section = Arc::as_ptr(&slice.section) as usize;
        if self
            .pages
            .get(&(section, slice.index))
            .is_some_and(|v| !v.is_empty())
        {
            return true;
        }
        self.long
            .iter()
            .any(|&(_, len, of, index)| of == section && (index..index + len / PAGE).contains(&slice.index))
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);
/// 当前阻塞等待 `PHYSICAL` 锁的线程数，用于多批循环放锁后反插队让出。
static PHYSICAL_WAITERS: AtomicUsize = AtomicUsize::new(0);

fn physical() -> MutexGuard<'static, Physical> {
    if let Ok(guard) = PHYSICAL.try_lock() {
        return guard;
    }
    PHYSICAL_WAITERS.fetch_add(1, Ordering::Acquire);
    struct WaitGuard;
    impl Drop for WaitGuard {
        fn drop(&mut self) {
            PHYSICAL_WAITERS.fetch_sub(1, Ordering::Release);
        }
    }
    let _waiting = WaitGuard;
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// 获取 `PHYSICAL` 锁，并在开启流式日志时将锁等待耗时累计至 `costed.waited`。
fn lock_physical(costed: &mut Option<Costed>) -> MutexGuard<'static, Physical> {
    if let Some(c) = costed.as_mut() {
        let started = std::time::Instant::now();
        let guard = physical();
        c.waited = c.waited.saturating_add(started.elapsed().as_nanos() as u64);
        guard
    } else {
        physical()
    }
}

/// 若有其他线程正排队等待 `PHYSICAL`，在批次放锁后主动让出时间片，防止 Windows SRWLOCK 热核插队。
fn yield_if_physical_contended() {
    if PHYSICAL_WAITERS.load(Ordering::Acquire) > 0 {
        std::thread::yield_now();
    }
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let Some((handle, backing)) = create_physical_section(size) else {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    };
    let file_backed = backing.is_some();
    tracing::info!(
        n,
        mb = size >> 20,
        flags = format_args!("{flags:#x}"),
        file_backed,
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: file-backed mappings have storage.
    victory_gpu::title_memory_section(handle as usize, size as u64, on_wine() || file_backed);
    TITLE_PHYSICAL_BYTES.fetch_add(size, Ordering::Relaxed);
    let section = Arc::new(Section {
        handle,
        pages: n,
        window: std::sync::OnceLock::new(),
        committed: (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        backing,
        active_views: AtomicU32::new(0),
        port1: AtomicBool::new(false),
    });
    let mut table = page_table_mut();
    let first = table.next_page;
    table.next_page += n * FRAMES;
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        table.pages.insert(first + index * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Returns true if `dir`'s drive is backed by an NVMe storage bus
/// (`STORAGE_ADAPTER_DESCRIPTOR.BusType == BusTypeNvme (17)`), queried without
/// requiring administrator privileges (`dwDesiredAccess = 0`).
/// Never returns true for SATA SSDs or HDDs.
#[cfg(windows)]
fn is_nvme_volume(dir: &std::path::Path) -> bool {
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;

    let Some(drive) = dir.to_str().and_then(|s| {
        let b = s.as_bytes();
        (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':').then_some(b[0] as char)
    }) else {
        return false;
    };
    let vol: Vec<u16> = format!("\\\\.\\{drive}:\0").encode_utf16().collect();
    // SAFETY: read-only metadata query on a drive handle with `dwDesiredAccess = 0`.
    let handle = unsafe {
        CreateFileW(
            vol.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return false;
    }
    #[repr(C)]
    struct StoragePropertyQuery {
        property_id: u32,
        query_type: u32,
        additional: [u8; 4],
    }
    #[repr(C)]
    #[derive(Default)]
    struct StorageAdapterDescriptor {
        version: u32,
        size: u32,
        maximum_transfer_length: u32,
        maximum_physical_pages: u32,
        alignment_mask: u32,
        adapter_uses_pio: u8,
        adapter_scans_down: u8,
        command_queueing: u8,
        accelerated_transfer: u8,
        bus_type: u8,
        _pad: [u8; 3],
        bus_major_version: u16,
        bus_minor_version: u16,
        srb_type: u8,
        address_type: u8,
        _tail: [u8; 16],
    }
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const STORAGE_ADAPTER_PROPERTY: u32 = 1;
    const PROPERTY_STANDARD_QUERY: u32 = 0;
    const BUS_TYPE_NVME: u8 = 17;
    let query = StoragePropertyQuery {
        property_id: STORAGE_ADAPTER_PROPERTY,
        query_type: PROPERTY_STANDARD_QUERY,
        additional: [0; 4],
    };
    let mut desc = StorageAdapterDescriptor::default();
    let mut returned = 0u32;
    // SAFETY: valid input/output buffers and open volume handle.
    let ok = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&raw const query).cast(),
            size_of_val(&query) as u32,
            (&raw mut desc).cast(),
            size_of_val(&desc) as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    // SAFETY: closing the handle we just opened.
    unsafe { CloseHandle(handle) };
    ok != 0 && returned >= 25 && desc.bus_type == BUS_TYPE_NVME
}

#[cfg(not(windows))]
fn is_nvme_volume(_dir: &std::path::Path) -> bool {
    false
}

/// Resolves the target directory for `VICTORY_FILE_PHYSICAL`: prefers explicit
/// `VICTORY_FILE_PHYSICAL_DIR`, then `LOCALAPPDATA` (typically fast system
/// NVMe `C:`) over `VICTORY_CACHE_DIR` (which may live on a slower SATA SSD).
fn file_physical_dir() -> PathBuf {
    std::env::var_os("VICTORY_FILE_PHYSICAL_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|b| PathBuf::from(b).join("victory").join("physical"))
        })
        .or_else(|| std::env::var_os("TEMP").map(PathBuf::from))
        .or_else(|| std::env::var_os("VICTORY_CACHE_DIR").map(PathBuf::from))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

/// `VICTORY_FILE_PHYSICAL=1` (or `auto` on `<= 20 GiB` RAM hosts whose
/// `LOCALAPPDATA` / target volume is a verified NVMe SSD): back physical-page
/// sections with a temporary delete-on-close file instead of Windows pagefile
/// commit charge. Eliminates ~4.7-6 GiB of commit charge on 16 GB RAM hosts so
/// higher VRAM utilization stays well under 18 GB commit with 0 OOM.
/// Never auto-enables on SATA SSDs or HDDs.
fn file_physical_enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| match std::env::var("VICTORY_FILE_PHYSICAL") {
        Ok(v) if v.trim() == "1" => true,
        Ok(v) if v.trim() == "0" => false,
        Ok(v) if v.trim().eq_ignore_ascii_case("auto") => {
            let mut perf = PERFORMANCE_INFORMATION {
                cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
                ..Default::default()
            };
            // SAFETY: sized structure.
            let tight_ram = unsafe { K32GetPerformanceInfo(&mut perf, perf.cb) != 0 }
                && (perf.PhysicalTotal as u64).saturating_mul(perf.PageSize as u64) <= 20 * (1u64 << 30);
            let dir = file_physical_dir();
            let nvme = tight_ram && is_nvme_volume(&dir);
            tracing::info!(
                mode = "auto",
                tight_ram,
                nvme,
                dir = %dir.display(),
                "VICTORY_FILE_PHYSICAL auto probe"
            );
            nvme
        }
        _ => false,
    });
    *ON
}

fn create_physical_section(size: usize) -> Option<(HANDLE, Option<(std::fs::File, PathBuf)>)> {
    if file_physical_enabled() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = file_physical_dir();
        if std::fs::create_dir_all(&dir).is_ok() {
            let path = dir.join(format!(
                "victory-physical-{}-{}.bin",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            #[cfg(windows)]
            let open = {
                use std::os::windows::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .custom_flags(0x0400_0000 /* FILE_FLAG_DELETE_ON_CLOSE */)
                    // Temporary: the system keeps the pages in memory and writes
                    // them to the file only when it must. Without it the title's
                    // memory went out to disk and came back in while the world
                    // streamed (hard faults, frames of 200 ms and more).
                    .attributes(0x0000_0100 /* FILE_ATTRIBUTE_TEMPORARY */)
                    .share_mode(0x0000_0004 /* FILE_SHARE_DELETE */)
                    .open(&path)
            };
            #[cfg(not(windows))]
            let open = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path);
            if let Ok(file) = open {
                if file.set_len(size as u64).is_ok() {
                    // SAFETY: `file` remains open in the returned tuple.
                    let handle = unsafe {
                        CreateFileMappingW(
                            file.as_raw_handle() as HANDLE,
                            std::ptr::null(),
                            PAGE_READWRITE,
                            (size as u64 >> 32) as u32,
                            size as u32,
                            std::ptr::null(),
                        )
                    };
                    if !handle.is_null() {
                        return Some((handle, Some((file, path))));
                    }
                }
                drop(file);
                let _ = std::fs::remove_file(&path);
            }
        }
        tracing::warn!(
            mb = size >> 20,
            "VICTORY_FILE_PHYSICAL=1 requested but file-backed section failed; falling back to pagefile"
        );
    }

    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    (!handle.is_null()).then_some((handle, None))
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// 将待 `MEM_RESET` 的 `(section_window_base, page_index)` 按 `(base, index)` 排序去重，
/// 合并同一窗口内连续页为 `(addr, byte_len)` 区间，绝不跨越不同 `MapViewOfFile` 映射边界。
fn coalesce_section_page_runs(pages: &mut [(usize, usize)], page_size: usize) -> Vec<(usize, usize)> {
    if pages.is_empty() || page_size == 0 {
        return Vec::new();
    }
    pages.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut last_base = 0usize;
    let mut last_end_index = 0usize;
    for &(base, index) in pages.iter() {
        if let Some(last) = runs.last_mut()
            && base == last_base
        {
            if index < last_end_index {
                continue;
            }
            if index == last_end_index {
                last.1 = last.1.saturating_add(page_size);
                last_end_index = index.saturating_add(1);
                continue;
            }
        }
        runs.push((base.saturating_add(index.saturating_mul(page_size)), page_size));
        last_base = base;
        last_end_index = index.saturating_add(1);
    }
    runs
}

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    if !gone.is_empty() && !on_wine() {
        let mut reset_pages: Vec<(usize, usize)> = Vec::new();
        {
            let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
            for slice in &gone {
                if slice.section.backing.is_none()
                    && let Some(&base) = slice.section.window.get()
                    && base != 0
                    && (slice.section.committed[slice.index / 64].load(Ordering::Acquire)
                        >> (slice.index % 64)
                        & 1)
                        != 0
                    && !shown.is_shown(slice)
                {
                    reset_pages.push((base, slice.index));
                }
            }
        }
        // 已释放 `SHOWN.read()`，不再阻断并发 `unmap`/`map`/`CopyPageMappingsBatchX` 的 `SHOWN.write()`；
        // `gone` 持有 `Arc<Section>` 保活各 `Section::window`，且页号已从 `PAGES` 移出绝不会被重分配。
        for (addr, len) in coalesce_section_page_runs(&mut reset_pages, PAGE) {
            // SAFETY: 已从 `table.pages` 移除、未在 `SHOWN` 中，`gone` 保活窗口且区间严格位于同一窗口内；
            // `MEM_RESET` 允许系统免落盘回收物理页。
            unsafe {
                VirtualAlloc(addr as *const c_void, len, MEM_RESET, PAGE_READWRITE);
            }
        }
    }
    drop(gone);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len, slice.section.backing.is_some()) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `VICTORY_STREAM_NOTICE=0`: not told; what is then done is
/// `VICTORY_PAGE_WRITES`' to say (`victory_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        if stream_notice() {
            victory_gpu::kernel_will_write(at, bytes);
        } else {
            victory_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    probe::flush_summary();
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

impl Call {
    fn op_id(self) -> u8 {
        match self {
            Call::Unmap => 0,
            Call::Map => 1,
            Call::Split => 2,
            Call::Commit => 3,
        }
    }
}

/// 供零热路径开销慢调用探针携带的栈上轻量元数据（纯 `Copy`，无分配/无引用计数克隆）。
#[derive(Clone, Copy, Default)]
struct CallMeta {
    at: usize,
    len: usize,
    section_handle: usize,
    section_offset: u64,
    section_views: u32,
    /// bit0=had, bit1=own, bit2=file_backed, bit3=is_port1
    flags: u8,
}

impl CallMeta {
    fn addr(at: usize, len: usize) -> Self {
        Self { at, len, ..Default::default() }
    }

    fn from_section(at: usize, len: usize, section: &Section, index: usize, had: bool, own: bool) -> Self {
        let flags = u8::from(had)
            | (u8::from(own) << 1)
            | (u8::from(section.backing.is_some()) << 2)
            | (u8::from(section.port1.load(Ordering::Relaxed)) << 3);
        Self {
            at,
            len,
            section_handle: section.handle as usize,
            section_offset: (index * PAGE) as u64,
            section_views: section.active_views.load(Ordering::Relaxed),
            flags,
        }
    }

    fn from_slice(at: usize, len: usize, slice: Option<&Slice>, had: bool, own: bool) -> Self {
        match slice {
            Some(s) => Self::from_section(at, len, &s.section, s.index, had, own),
            None => Self {
                at,
                len,
                flags: u8::from(had) | (u8::from(own) << 1),
                ..Default::default()
            },
        }
    }
}

/// 慢调用探针：仅当 `VICTORY_XMEM_PROBE_US > 0` 且单次系统调用耗时 `>= threshold_us` 时通过
/// `try_lock()` 记录环形样本与聚合摘要；默认关闭（0）下热路径零计时、零锁、零分配。
mod probe {
    use std::cell::Cell;
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    use super::{Call, CallMeta};

    pub(super) const CALLER_OTHER: u8 = 0;
    pub(super) const CALLER_MAP_PAGES: u8 = 1;
    pub(super) const CALLER_MAP_ALIASES: u8 = 2;
    pub(super) const CALLER_SCATTER: u8 = 3;
    pub(super) const CALLER_UNMAP: u8 = 4;
    pub(super) const CALLER_MAP_ALIAS: u8 = 5;

    thread_local! {
        static CALLER: Cell<u8> = const { Cell::new(CALLER_OTHER) };
    }

    /// 线程局部调用源守卫，退出时自动还原外层调用源。
    pub(super) struct CallerGuard(u8);

    impl CallerGuard {
        pub(super) fn enter(caller: u8) -> Self {
            if threshold_us() == 0 {
                return Self(CALLER_OTHER);
            }
            let prev = CALLER.with(|c| c.replace(caller));
            Self(prev)
        }
    }

    impl Drop for CallerGuard {
        fn drop(&mut self) {
            if threshold_us() != 0 {
                CALLER.with(|c| c.set(self.0));
            }
        }
    }

    pub(super) fn threshold_us() -> u64 {
        static US: LazyLock<u64> = LazyLock::new(|| {
            std::env::var("VICTORY_XMEM_PROBE_US")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0)
        });
        *US
    }

    fn stack_enabled() -> bool {
        static ON: LazyLock<bool> = LazyLock::new(|| {
            std::env::var("VICTORY_XMEM_PROBE_STACK").is_ok_and(|v| v.trim() == "1")
        });
        *ON
    }

    #[derive(Clone, Copy)]
    pub(super) struct SlowCallSample {
        pub(super) op: u8,
        pub(super) caller: u8,
        pub(super) flags: u8,
        pub(super) cpu_id: u32,
        pub(super) tid: u32,
        pub(super) section_handle: usize,
        pub(super) section_views: u32,
        pub(super) at: usize,
        pub(super) len: usize,
        pub(super) section_offset: u64,
        pub(super) elapsed_us: u32,
    }

    const RING_CAP: usize = 512;

    #[derive(Default)]
    struct Bucket {
        count: u64,
        sum_us: u64,
        max_us: u32,
    }

    struct State {
        ring: VecDeque<SlowCallSample>,
        /// 分组键：`(section_handle, is_port1, op_id, len_pages_bucket)`。
        buckets: BTreeMap<(usize, bool, u8, u32), Bucket>,
        dropped: u64,
        last_flush: Instant,
    }

    static PROBE: LazyLock<Mutex<State>> = LazyLock::new(|| {
        Mutex::new(State {
            ring: VecDeque::with_capacity(RING_CAP),
            buckets: BTreeMap::new(),
            dropped: 0,
            last_flush: Instant::now(),
        })
    });
    static STACK_CAPTURES: AtomicU64 = AtomicU64::new(0);

    fn op_name(op: u8) -> &'static str {
        match op {
            0 => "Unmap",
            1 => "Map",
            2 => "Split",
            3 => "Commit",
            _ => "Other",
        }
    }

    fn caller_name(caller: u8) -> &'static str {
        match caller {
            CALLER_MAP_PAGES => "XMemMapPhysicalPages",
            CALLER_MAP_ALIASES => "map_aliases",
            CALLER_SCATTER => "scatter",
            CALLER_UNMAP => "unmap",
            CALLER_MAP_ALIAS => "map_alias",
            _ => "other",
        }
    }

    pub(super) fn record(call: Call, meta: CallMeta, elapsed_us: u64) {
        use windows_sys::Win32::System::Threading::{GetCurrentProcessorNumber, GetCurrentThreadId};
        // SAFETY: 读取当前线程 ID 与处理器编号，无副作用。
        let (cpu_id, tid) = unsafe { (GetCurrentProcessorNumber(), GetCurrentThreadId()) };
        let sample = SlowCallSample {
            op: call.op_id(),
            caller: CALLER.with(Cell::get),
            flags: meta.flags,
            cpu_id,
            tid,
            section_handle: meta.section_handle,
            section_views: meta.section_views,
            at: meta.at,
            len: meta.len,
            section_offset: meta.section_offset,
            elapsed_us: elapsed_us.min(u32::MAX as u64) as u32,
        };
        let mut flush_now: Option<(Vec<((usize, bool, u8, u32), Bucket)>, Option<SlowCallSample>, u64)> = None;
        if let Ok(mut st) = PROBE.try_lock() {
            if st.ring.len() == RING_CAP {
                st.ring.pop_front();
                st.dropped = st.dropped.saturating_add(1);
            }
            st.ring.push_back(sample);
            let is_port1 = (sample.flags & 0x8) != 0;
            let pages_bucket = ((sample.len / super::PAGE) as u32).next_power_of_two();
            let b = st
                .buckets
                .entry((sample.section_handle, is_port1, sample.op, pages_bucket))
                .or_default();
            b.count += 1;
            b.sum_us += u64::from(sample.elapsed_us);
            b.max_us = b.max_us.max(sample.elapsed_us);
            if !super::super::dstorage::stream_log::on() && st.last_flush.elapsed().as_secs() >= 1 {
                flush_now = take_summary(&mut st);
            }
        }
        if let Some((buckets, worst, dropped)) = flush_now {
            emit_summary(buckets, worst, dropped);
        }
        if stack_enabled() && STACK_CAPTURES.fetch_add(1, Ordering::Relaxed) < 16 {
            let bt = std::backtrace::Backtrace::force_capture();
            tracing::info!(
                op = op_name(sample.op),
                caller = caller_name(sample.caller),
                section = format_args!("{:#x}", sample.section_handle),
                is_port1 = (sample.flags & 0x8) != 0,
                views = sample.section_views,
                at = format_args!("{:#x}", sample.at),
                len = sample.len,
                offset = format_args!("{:#x}", sample.section_offset),
                elapsed_us = sample.elapsed_us,
                cpu_id = sample.cpu_id,
                tid = sample.tid,
                backtrace = %bt,
                "xmem slow-call probe stack (VICTORY_XMEM_PROBE_STACK)"
            );
        }
    }

    fn take_summary(
        st: &mut State,
    ) -> Option<(Vec<((usize, bool, u8, u32), Bucket)>, Option<SlowCallSample>, u64)> {
        if st.buckets.is_empty() {
            return None;
        }
        st.last_flush = Instant::now();
        let worst = st.ring.iter().copied().max_by_key(|s| s.elapsed_us);
        st.ring.clear();
        let buckets: Vec<_> = std::mem::take(&mut st.buckets).into_iter().collect();
        let dropped = std::mem::take(&mut st.dropped);
        Some((buckets, worst, dropped))
    }

    fn emit_summary(
        buckets: Vec<((usize, bool, u8, u32), Bucket)>,
        worst: Option<SlowCallSample>,
        dropped: u64,
    ) {
        let mut parts = Vec::with_capacity(buckets.len());
        for ((sec, is_port1, op, pg_bkt), b) in buckets {
            let avg = b.sum_us / b.count.max(1);
            parts.push(format!(
                "{}(sec={sec:#x},p1={},pg<={pg_bkt}):n={} avg={}us max={}us",
                op_name(op),
                u8::from(is_port1),
                b.count,
                avg,
                b.max_us
            ));
        }
        if let Some(w) = worst {
            tracing::info!(
                threshold_us = threshold_us(),
                dropped,
                worst_op = op_name(w.op),
                worst_caller = caller_name(w.caller),
                worst_us = w.elapsed_us,
                worst_sec = format_args!("{:#x}", w.section_handle),
                worst_p1 = (w.flags & 0x8) != 0,
                worst_views = w.section_views,
                worst_at = format_args!("{:#x}", w.at),
                worst_len = w.len,
                worst_off = format_args!("{:#x}", w.section_offset),
                worst_flags = format_args!("{:#x}", w.flags),
                worst_cpu = w.cpu_id,
                worst_tid = w.tid,
                summary = parts.join(" | "),
                "xmem slow-call probe (VICTORY_XMEM_PROBE_US)"
            );
        }
    }

    pub(super) fn flush_summary() {
        if threshold_us() == 0 {
            return;
        }
        let taken = PROBE.try_lock().ok().and_then(|mut st| take_summary(&mut st));
        if let Some((buckets, worst, dropped)) = taken {
            emit_summary(buckets, worst, dropped);
        }
    }
}

/// Runs `f`, a system call, and counts it while the streaming log or slow probe is on.
fn counted_meta<T>(call: Call, meta: CallMeta, f: impl FnOnce() -> T) -> T {
    let log_on = super::dstorage::stream_log::on();
    let probe_us = probe::threshold_us();
    if !log_on && probe_us == 0 {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    let ns = started.elapsed().as_nanos() as u64;
    if log_on {
        MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
        MAPPING[call as usize + 1].fetch_add(ns, Ordering::Relaxed);
    }
    if probe_us > 0 {
        let us = ns / 1_000;
        if us >= probe_us {
            probe::record(call, meta, us);
        }
    }
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings (`map_alias` / `map_aliases`).
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            // 补齐 `map_alias` / `map_aliases` 的 `PHYSICAL` 锁等待累计统计。
            MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`VICTORY_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`VICTORY_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use std::cell::Cell;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    // 线程局部缓存，避免每批映射重复触发 `GetThreadPriority` 系统调用。
    thread_local! {
        static LIFTED: Cell<bool> = const { Cell::new(false) };
    }
    if LIFTED.with(Cell::get) {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
    LIFTED.with(|c| c.set(true));
}

/// 是否开启全范围 Port 1（`VICTORY_PORT_ALL=1`）。
fn port_all_on() -> bool {
    static ALL: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_PORT_ALL").is_ok_and(|v| v.trim() == "1"));
    *ALL
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1` 或 `VICTORY_PORT_ALL=1`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1") || port_all_on()
    });
    *ON
}

/// The title's reservations of 64 KiB pages for 32-bit graphics memory:
/// base and bytes (one, of 185 MB, in the Starry Studio's sandbox).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// The Starry Studio's title takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    section.port1.store(true, Ordering::Relaxed);
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = table
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
        }
        if let Some(slice) = table.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// Whether `physical.views` has any view overlapping `[base, base + len)`.
fn has_view_in(physical: &Physical, base: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let end = base.saturating_add(len);
    if physical
        .views
        .range(..=base)
        .next_back()
        .is_some_and(|(&at, (size, _))| at + *size > base)
    {
        return true;
    }
    physical.views.range(base + 1..end).next().is_some()
}

/// Whether `at` (`PAGE`-aligned) is already mapped to `want`.
fn shows_slice(physical: &Physical, at: usize, want: &Slice) -> bool {
    let Some((&vbase, (vlen, have))) = physical.views.range(..=at).next_back() else {
        return false;
    };
    if at >= vbase + *vlen || !(at - vbase).is_multiple_of(PAGE) {
        return false;
    }
    let delta = (at - vbase) / PAGE;
    Arc::ptr_eq(&have.section, &want.section) && have.index + delta == want.index
}

/// Whether `[base, base + pages * PAGE)` is already covered by a single view
/// showing consecutive slices starting at `first` (preserving Port 1 contiguous views).
fn shows_run_single_view(physical: &Physical, base: usize, pages: usize, first: &Slice) -> bool {
    let len = pages * PAGE;
    let Some((&vbase, (vlen, have))) = physical.views.range(..=base).next_back() else {
        return false;
    };
    if base + len > vbase + *vlen || !(base - vbase).is_multiple_of(PAGE) {
        return false;
    }
    let delta = (base - vbase) / PAGE;
    Arc::ptr_eq(&have.section, &first.section) && have.index + delta == first.index
}

/// Whether a contiguous slice run `[base, base + run * PAGE)` already shows the
/// requested slices (requiring a single view below 4 GiB for renderer Port 1).
fn run_already_mapped(physical: &Physical, base: usize, run: usize, first: &Slice) -> bool {
    if run == 1 {
        return shows_slice(physical, base, first);
    }
    if shows_run_single_view(physical, base, run, first) {
        return true;
    }
    if base < FOUR_GIB {
        return false;
    }
    (0..run).all(|k| {
        let want = Slice {
            section: first.section.clone(),
            index: first.index + k,
        };
        shows_slice(physical, base + k * PAGE, &want)
    })
}

/// 过滤无需变更的映射项（支持单页与多页 `Op`）：
/// - `map_same_skip()` 开启时跳过已映射到目标连续物理切片的项（`< FOUR_GIB` 严守 Port 1 单视图不变量）；
/// - `>= FOUR_GIB` 多页项若首尾已有匹配页且切点不劈开既有视图，则修剪已匹配两端压缩系统调用；
/// - 跳过目标区间本就无映射视图的解映射项，避免为全无操作批次获取 `MAPPING.write()`。
fn filter_noop_ops(physical: &Physical, ops: &mut Vec<Op>) {
    let skip_same = map_same_skip();
    let mut skipped_same = 0u64;
    ops.retain_mut(|op| match op.slice.as_mut() {
        Some(want) if skip_same => {
            let pages = op.len / PAGE;
            if run_already_mapped(physical, op.at, pages, want) {
                skipped_same += pages as u64;
                return false;
            }
            if pages > 1 && op.at >= FOUR_GIB {
                let mut lead = 0usize;
                while lead < pages {
                    let s = Slice {
                        section: want.section.clone(),
                        index: want.index + lead,
                    };
                    if !shows_slice(physical, op.at + lead * PAGE, &s) {
                        break;
                    }
                    lead += 1;
                }
                while lead > 0 && physical.splits_existing_view(op.at + lead * PAGE) {
                    lead -= 1;
                }
                let mut tail = 0usize;
                while lead + tail < pages {
                    let idx = pages - 1 - tail;
                    let s = Slice {
                        section: want.section.clone(),
                        index: want.index + idx,
                    };
                    if !shows_slice(physical, op.at + idx * PAGE, &s) {
                        break;
                    }
                    tail += 1;
                }
                while tail > 0 && physical.splits_existing_view(op.at + (pages - tail) * PAGE) {
                    tail -= 1;
                }
                if lead + tail >= pages {
                    skipped_same += pages as u64;
                    return false;
                }
                if lead > 0 {
                    op.at += lead * PAGE;
                    op.len -= lead * PAGE;
                    want.index += lead;
                    skipped_same += lead as u64;
                }
                if tail > 0 {
                    op.len -= tail * PAGE;
                    skipped_same += tail as u64;
                }
            }
            true
        }
        Some(_) => true,
        None => has_view_in(physical, op.at, op.len),
    });
    if skipped_same > 0 {
        MAP_SAME.fetch_add(skipped_same, Ordering::Relaxed);
    }
}

/// 当 `[base, base + len)` 内存在超过 `max_remaining` 块内部既有视图时，
/// 按自适应批预算分段卸载并释放 `PHYSICAL` 与 `MAPPING.write()` 让出锁窗口，
/// 直至剩余内部视图数 `<= max_remaining.min(adaptive_group())` 后持 `PHYSICAL` 与累计卸载数返回，
/// 确保 `< 4 GiB` Port 1 最终仍可一次性整段多页映射且绝不因预算波动死循环。
fn unmap_excess_views_yielding(
    mut physical: MutexGuard<'static, Physical>,
    base: usize,
    len: usize,
    max_remaining: usize,
    costed: &mut Option<Costed>,
) -> (MutexGuard<'static, Physical>, usize) {
    if len == 0 {
        return (physical, 0);
    }
    let end = base.saturating_add(len);
    let target = max_remaining.max(MIN_GROUP);
    let mut total_unmapped = 0usize;
    loop {
        let stop_at = target.min(adaptive_group());
        let interior: Vec<usize> = physical
            .views
            .range(base..end)
            .filter_map(|(&at, &(size, _))| (at >= base && at.saturating_add(size) <= end).then_some(at))
            .take(stop_at + 1)
            .collect();
        if interior.len() <= stop_at {
            return (physical, total_unmapped);
        }
        let take_n = stop_at.max(1);
        let mut to_forget: Vec<(usize, usize, Slice)> = Vec::with_capacity(take_n);
        let mut unmapping_ranges: Vec<(usize, usize)> = Vec::with_capacity(take_n);
        let mut batch: Vec<Op> = Vec::with_capacity(take_n);
        for at in interior.into_iter().take(take_n) {
            if let Some((size, slice)) = physical.remove_view(at) {
                physical.holes.remove(&at);
                unmapping_ranges.push((at, size));
                to_forget.push((at, size, slice.clone()));
                batch.push(Op::new_unmap(at, size, slice));
            }
        }
        if batch.is_empty() {
            return (physical, total_unmapped);
        }
        total_unmapped += batch.len();
        {
            let mut shown = shown_mut();
            for (at, size, slice) in &to_forget {
                shown.forget(*at, *size, slice);
            }
        }
        let unmap_runs = coalesce_ranges(&mut unmapping_ranges);
        {
            let _changing = victory_gpu::title_memory_remapping();
            if !unmap_runs.is_empty() {
                victory_gpu::title_memory_unmapping_batch(&unmap_runs);
            }
            let started = std::time::Instant::now();
            let count = batch.len();
            for (op, done) in pool::all(batch) {
                if done {
                    physical.holes.insert(op.at, op.len);
                }
            }
            record_op_ema(started.elapsed().as_nanos() as u64, count);
        }
        drop(physical);
        yield_if_physical_contended();
        physical = lock_physical(costed);
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    if n == 0 {
        return address;
    }
    let _caller = probe::CallerGuard::enter(probe::CALLER_MAP_PAGES);
    let base = address as usize;
    lift_thread();
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    if port_on()
        && let Some(pages) = &pages
    {
        arrange(base, pages);
    }
    let mut costed = Costed::begin(Some(n));
    let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let Some(pages) = pages else {
        // 大范围解映射按 `adaptive_group()` 分块让出 `PHYSICAL` 与 `MAPPING.write()`，
        // 若某多页视图横跨分块右边界，则顺延至该视图末尾（上限 `total_end`）避免无谓拆分再卸载。
        let total_end = base + n * PAGE;
        let aligned = base.is_multiple_of(PAGE);
        let mut offset = 0usize;
        while offset < n {
            let chunk_pages = (n - offset).min(adaptive_group());
            let chunk_base = base + offset * PAGE;
            let mut end = chunk_base + chunk_pages * PAGE;
            let mut physical = lock_physical(&mut costed);
            if has_view_in(&physical, chunk_base, end - chunk_base) {
                if aligned
                    && end < total_end
                    && let Some((&vbase, &(vlen, _))) = physical.views.range(..end).next_back()
                    && vbase + vlen > end
                {
                    end = (vbase + vlen).min(total_end);
                }
                let _changing = victory_gpu::title_memory_remapping();
                unmap(&mut physical, chunk_base, end - chunk_base);
                offset = (end - base) / PAGE;
            } else {
                offset += chunk_pages;
            }
            drop(physical);
            yield_if_physical_contended();
        }
        return address;
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        pages.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let all_known = slices.iter().all(Option::is_some);
    if !all_known || !base.is_multiple_of(PAGE) {
        let (mut physical, _) =
            unmap_excess_views_yielding(lock_physical(&mut costed), base, n * PAGE, adaptive_group(), &mut costed);
        // Until the pages are mapped again: `unmap` takes whole views away and
        // maps what stays of them again, and a mapped view is a reservation
        // until it is committed. A read of title memory in place must not fall
        // into that gap (`victory_gpu::title_memory_remapping`).
        let _changing = victory_gpu::title_memory_remapping();
        unmap(&mut physical, base, n * PAGE);
        let mut i = 0;
        while i < n {
            let Some(first) = slices[i].clone() else {
                tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
                return std::ptr::null_mut();
            };
            // One view per run of consecutive slices of one section.
            let run = 1 + slices[i + 1..]
                .iter()
                .zip(1..)
                .take_while(|&(slice, k)| {
                    slice.as_ref().is_some_and(|s| {
                        Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                    })
                })
                .count();
            if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
                return std::ptr::null_mut();
            }
            i += run;
        }
        return address;
    }

    // Group consecutive slices of one section into runs so contiguous stretches
    // stay single multi-page views (preserving Port 1) while non-contiguous
    // pages use parallel `change()` + `map_same_skip()`.
    let mut runs: Vec<(usize, usize, Slice)> = Vec::new();
    let mut i = 0;
    while i < n {
        let first = slices[i].clone().expect("checked all_known");
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        runs.push((i, run, first));
        i += run;
    }

    let skip_same = map_same_skip();
    let all_single = runs.iter().all(|&(_, run, _)| run == 1);

    // Pure non-contiguous page batch: release `PHYSICAL` and `MAPPING.write()`
    // between `adaptive_group()`-sized chunks so large texture mappings never monopolize locks.
    if all_single && n >= 3 {
        let mut idx = 0usize;
        while idx < runs.len() {
            let chunk_len = adaptive_group().min(runs.len() - idx);
            let chunk = &runs[idx..idx + chunk_len];
            idx += chunk_len;
            let mut physical = lock_physical(&mut costed);
            if skip_same
                && chunk
                    .iter()
                    .all(|(off, _, slice)| shows_slice(&physical, base + off * PAGE, slice))
            {
                MAP_SAME.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                continue;
            }
            let ops: Vec<Op> = chunk
                .iter()
                .map(|(off, _, slice)| Op::new(base + off * PAGE, Some(slice.clone())))
                .collect();
            // 直接经 `change()` 在单次 `MAPPING.write()` 内合并卸载跨边界大视图并重映，杜绝并发读空洞。
            if !change(&mut physical, ops) {
                return std::ptr::null_mut();
            }
            drop(physical);
            yield_if_physical_contended();
        }
        return address;
    }

    // 混合长段按每窗约 `adaptive_group()` 页分批持锁（单段超预算时整段保留单视图以守住 Port 1），
    // 若单个大连续段下存在大量历史碎视图则先分段放锁卸载，在窗口间释放 `PHYSICAL` 与 `MAPPING.write()`。
    let mut run_idx = 0usize;
    while run_idx < runs.len() {
        let budget = adaptive_group();
        let start_idx = run_idx;
        let mut window_pages = 0usize;
        while run_idx < runs.len() && (window_pages == 0 || window_pages + runs[run_idx].1 <= budget) {
            window_pages += runs[run_idx].1;
            run_idx += 1;
        }
        let window = &runs[start_idx..run_idx];
        let mut physical = lock_physical(&mut costed);
        if skip_same
            && window
                .iter()
                .all(|(off, run, first)| run_already_mapped(&physical, base + off * PAGE, *run, first))
        {
            MAP_SAME.fetch_add(window_pages as u64, Ordering::Relaxed);
            continue;
        }

        let mut pending_singles: Vec<Op> = Vec::new();
        let flush_singles = |physical: &mut Physical, pending: &mut Vec<Op>| -> bool {
            if pending.is_empty() {
                return true;
            }
            change(physical, std::mem::take(pending))
        };

        for (off, run, first) in window {
            let r_base = base + off * PAGE;
            if *run == 1 {
                pending_singles.push(Op::new(r_base, Some(first.clone())));
                continue;
            }
            if !flush_singles(&mut physical, &mut pending_singles) {
                return std::ptr::null_mut();
            }
            if skip_same && run_already_mapped(&physical, r_base, *run, first) {
                MAP_SAME.fetch_add(*run as u64, Ordering::Relaxed);
                continue;
            }
            let run_len = *run * PAGE;
            (physical, _) = unmap_excess_views_yielding(physical, r_base, run_len, adaptive_group(), &mut costed);
            let _changing = victory_gpu::title_memory_remapping();
            unmap(&mut physical, r_base, run_len);
            if !map(&mut physical, r_base, run_len, first.clone()) {
                return std::ptr::null_mut();
            }
        }
        if !flush_singles(&mut physical, &mut pending_singles) {
            return std::ptr::null_mut();
        }
        drop(physical);
        yield_if_physical_contended();
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    lift_thread();
    // 单线程下同样走 64 页批处理与同页跳过（由 `pool::all` 在调用线程内联执行，零额外线程）。
    if n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0.is_multiple_of(PAGE)) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// 检查 `[start, end)` 与本批已修改区间 `touched` 的最早重叠点：
/// - `None` 表示完全无重叠；
/// - `Some(0)` 表示起址即落入已修改区间，当前批必须立即截断提交；
/// - `Some(avail)` 表示在交界之前仍有 `avail` 字节安全可用。
fn earliest_touched_overlap(touched: &[(usize, usize)], start: usize, end: usize) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &(a, b) in touched {
        if start < b && a < end {
            let dist = a.saturating_sub(start);
            best = Some(best.map_or(dist, |cur| cur.min(dist)));
            if dist == 0 {
                break;
            }
        }
    }
    best
}

/// 锁外静态预合并相邻且连续的 `(to, from, len)` 区间，跳过零长项。
fn pre_coalesce_alias_ranges(ranges: &[(u64, u64, u64)]) -> Vec<(usize, Option<usize>, usize)> {
    let mut out: Vec<(usize, Option<usize>, usize)> = Vec::with_capacity(ranges.len());
    for &(to_u64, from_u64, len_u64) in ranges {
        let len = len_u64 as usize;
        if len == 0 {
            continue;
        }
        let to = to_u64 as usize;
        let from = (from_u64 != 0).then_some(from_u64 as usize);
        if let Some((prev_to, prev_from, prev_len)) = out.last_mut()
            && prev_to.saturating_add(*prev_len) == to
            && match (*prev_from, from) {
                (None, None) => true,
                (Some(pf), Some(f)) => pf.saturating_add(*prev_len) == f,
                _ => false,
            }
        {
            *prev_len = prev_len.saturating_add(len);
            continue;
        }
        out.push((to, from, len));
    }
    out
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. 64 KiB 对齐时直接走多页合并路径，未对齐回退亦合并同 Section 连续物理切片。
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to_u, from_u, len_u) = (to as usize, from as usize, len as usize);
    if len_u == 0 {
        return true;
    }
    if to_u.is_multiple_of(PAGE) && len_u.is_multiple_of(PAGE) && (from_u == 0 || from_u.is_multiple_of(PAGE)) {
        return map_aliases(&[(to, from, len)]);
    }
    let _caller = probe::CallerGuard::enter(probe::CALLER_MAP_ALIAS);
    let mut costed = Costed::begin(None);
    let _busy = Busy::begin();
    let mut physical = lock_physical(&mut costed);
    if from_u == 0 && !has_view_in(&physical, to_u, len_u) {
        return true;
    }
    let _changing = victory_gpu::title_memory_remapping();
    unmap(&mut physical, to_u, len_u);
    if from_u == 0 {
        return true;
    }
    let mut k = 0usize;
    while k < len_u {
        let Some(first) = physical.slice_at(from_u + k) else {
            return false;
        };
        let mut run = PAGE.min(len_u - k);
        while k + run < len_u {
            let next_len = PAGE.min(len_u - (k + run));
            if next_len != PAGE {
                break;
            }
            let Some(next) = physical.slice_at(from_u + k + run) else {
                break;
            };
            if !Arc::ptr_eq(&next.section, &first.section) || next.index != first.index + run / PAGE {
                break;
            }
            run += PAGE;
        }
        if !map(&mut physical, to_u + k, run, first) {
            return false;
        }
        k += run;
    }
    true
}

/// [`map_alias`] of many ranges, in order: 扫描 `physical.views` 贪心合并同 Section 连续虚拟/物理页为多页 `Op`，
/// 维护区间级 `touched` 冲突截断，并按 `adaptive_group()` 自适应分批让出 `PHYSICAL` 与 `MAPPING.write()`。
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    if ranges.is_empty() {
        return true;
    }
    let _caller = probe::CallerGuard::enter(probe::CALLER_MAP_ALIASES);
    let mut costed = Costed::begin(None);
    lift_thread();
    if ranges.iter().any(|&(to, from, len)| {
        let (t, f, l) = (to as usize, from as usize, len as usize);
        l > 0 && (!l.is_multiple_of(PAGE) || !t.is_multiple_of(PAGE) || (f != 0 && !f.is_multiple_of(PAGE)))
    }) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    let merged = pre_coalesce_alias_ranges(ranges);
    if merged.is_empty() {
        return true;
    }
    let mut ok = true;
    let mut r_idx = 0usize;
    let mut r_off = 0usize;
    // 复用批缓冲，避免每次加锁循环反复堆分配。
    let mut ops: Vec<Op> = Vec::with_capacity(GROUP);
    let mut touched: Vec<(usize, usize)> = Vec::with_capacity(GROUP);

    while r_idx < merged.len() {
        let _busy = Busy::begin();
        let mut physical = lock_physical(&mut costed);
        let mut max_ops = adaptive_group();
        ops.clear();
        touched.clear();
        let mut cost_used = 0usize;

        while r_idx < merged.len() {
            let (base_to, base_from, total_len) = merged[r_idx];
            if r_off >= total_len {
                r_idx += 1;
                r_off = 0;
                continue;
            }
            let cur_to = base_to + r_off;
            let rem = total_len - r_off;
            let cur_from = base_from.map(|f| f + r_off);

            let mut avail = match earliest_touched_overlap(&touched, cur_to, cur_to + rem) {
                Some(0) => break,
                Some(cut) => cut,
                None => rem,
            };
            if let Some(f) = cur_from {
                avail = match earliest_touched_overlap(&touched, f, f + avail) {
                    Some(0) => break,
                    Some(cut) => avail.min(cut),
                    None => avail,
                };
                // 前向自重叠拷贝（`from < to < from + avail`）时截断到 `to - from`，
                // 确保后续页在批提交后再读取前序页写入的新映射，100% 保持逐页顺序语义。
                if f < cur_to && f.saturating_add(avail) > cur_to {
                    avail = avail.min(cur_to - f);
                }
            }
            if avail == 0 {
                break;
            }

            // 按 `physical.views` 一次解析一段连续物理切片（或空洞/解映射段）。
            let (piece_len, piece_slice, missing_source) = match cur_from {
                None => (avail, None, false),
                Some(f) => {
                    if let Some((&vbase, (vlen, vslice))) = physical
                        .views
                        .range(..=f)
                        .next_back()
                        .filter(|(vb, (vl, _))| f < **vb + *vl)
                    {
                        let len = avail.min(vbase + *vlen - f);
                        let slice = Slice {
                            section: vslice.section.clone(),
                            index: vslice.index + (f - vbase) / PAGE,
                        };
                        (len, Some(slice), false)
                    } else {
                        let next_v = physical
                            .views
                            .range(f + 1..f + avail)
                            .next()
                            .map(|(&vb, _)| vb);
                        let gap_len = next_v.map_or(avail, |vb| vb - f);
                        (gap_len, None, true)
                    }
                }
            };

            // 若当前单段目的区存在超过本批预算的严格内部碎视图（口径与 `unmap_excess_views_yielding` 一致），且不与来源区重叠：
            // 先提交已有 `ops`（如有），再分段放锁剥离多余内部碎视图；仅在实际卸下视图后刷新预算并重解此段。
            let source_overlaps_dest =
                cur_from.is_some_and(|f| f < cur_to + piece_len && cur_to < f + piece_len);
            let skip_unchanged = map_same_skip()
                && piece_slice
                    .as_ref()
                    .is_some_and(|s| run_already_mapped(&physical, cur_to, piece_len / PAGE, s));
            let interior_views = if skip_unchanged {
                0
            } else {
                physical.count_interior_views_in(cur_to, piece_len, max_ops + 1)
            };
            if interior_views > max_ops && !source_overlaps_dest {
                if !ops.is_empty() {
                    break;
                }
                let unmapped;
                (physical, unmapped) =
                    unmap_excess_views_yielding(physical, cur_to, piece_len, max_ops, &mut costed);
                max_ops = adaptive_group();
                if unmapped > 0 {
                    continue;
                }
            }
            let existing_views = if skip_unchanged {
                0
            } else {
                physical.count_views_in(cur_to, piece_len, max_ops + 1)
            };
            let piece_cost = existing_views.max(1);

            // 尝试与本批前一个 `Op` 贪心合并为更大连续多页视图（同为解映射或同 Section 物理页同步递增）。
            let can_merge = ops.last().is_some_and(|last| {
                last.at + last.len == cur_to
                    && match (&last.slice, &piece_slice) {
                        (None, None) => true,
                        (Some(ls), Some(ps)) => {
                            Arc::ptr_eq(&ls.section, &ps.section) && ps.index == ls.index + last.len / PAGE
                        }
                        _ => false,
                    }
            });

            if can_merge {
                // 目的区 >= 4 GiB 时防止单批内累积碎视图卸载突破自适应预算；< 4 GiB 强制合段保住 Port 1。
                if cur_to >= FOUR_GIB && cost_used + piece_cost > max_ops && !ops.is_empty() {
                    break;
                }
                if missing_source {
                    ok = false;
                }
                if let Some(last) = ops.last_mut() {
                    last.len += piece_len;
                }
                if let Some((_, t_end)) = touched.last_mut()
                    && *t_end == cur_to
                {
                    *t_end = cur_to + piece_len;
                } else {
                    touched.push((cur_to, cur_to + piece_len));
                }
                cost_used += existing_views;
                r_off += piece_len;
                continue;
            }

            if !ops.is_empty() && cost_used + piece_cost > max_ops {
                break;
            }
            if missing_source {
                ok = false;
            }
            ops.push(Op::new_run(cur_to, piece_len, piece_slice));
            touched.push((cur_to, cur_to + piece_len));
            cost_used += piece_cost;
            r_off += piece_len;
        }

        if !ops.is_empty() {
            let batch = std::mem::take(&mut ops);
            ok &= change(&mut physical, batch);
            ops = Vec::with_capacity(GROUP);
        }
        drop(physical);
        yield_if_physical_contended();
    }
    ok
}

/// 锁外贪心合并后的 `scatter` 连续映射/解映射段。
struct ScatterRun {
    at: usize,
    len: usize,
    slice: Option<Slice>,
}

/// 锁外一次性查 `PAGES.read()` 解析 `wanted` 中的物理页，并将相邻且虚拟地址连续、
/// 同为解映射或同 Section 物理页号连续递增的项贪心合并为多页段，避免逐页克隆 `Arc<Section>`。
fn coalesce_scatter_runs(wanted: &[(usize, usize)]) -> (Vec<ScatterRun>, bool) {
    let mut ok = true;
    let table = page_table();
    let mut runs: Vec<ScatterRun> = Vec::with_capacity(wanted.len());
    for &(to, page) in wanted {
        let slice_ref = if page == 0 {
            None
        } else {
            let s = table.pages.get(&page);
            if s.is_none() {
                tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                ok = false;
            }
            s
        };
        if let Some(last) = runs.last_mut()
            && last.at.saturating_add(last.len) == to
            && match (&last.slice, slice_ref) {
                (None, None) => true,
                (Some(ls), Some(ps)) => {
                    Arc::ptr_eq(&ls.section, &ps.section) && ps.index == ls.index + last.len / PAGE
                }
                _ => false,
            }
        {
            last.len = last.len.saturating_add(PAGE);
            continue;
        }
        runs.push(ScatterRun { at: to, len: PAGE, slice: slice_ref.cloned() });
    }
    (runs, ok)
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
/// 锁外合并同 Section 连续虚拟/物理页为多页 `Op` 后经多页 `change()` 执行，
/// 严格守住 `< 4 GiB` Port 1 单视图连续不变量、按 `adaptive_group()` 自适应分批并在批间让出 `PHYSICAL`。
fn scatter(wanted: &[(usize, usize)]) -> bool {
    if wanted.is_empty() {
        return true;
    }
    let _caller = probe::CallerGuard::enter(probe::CALLER_SCATTER);
    let mut costed = Costed::begin(Some(wanted.len()));
    let (mut runs, mut ok) = coalesce_scatter_runs(wanted);

    let mut idx = 0usize;
    let mut ops: Vec<Op> = Vec::with_capacity(GROUP.min(runs.len()));
    let mut touched: Vec<(usize, usize)> = Vec::with_capacity(GROUP.min(runs.len()));
    while idx < runs.len() {
        let _busy = Busy::begin();
        let mut physical = lock_physical(&mut costed);
        let mut max_ops = adaptive_group();
        ops.clear();
        touched.clear();
        let mut cost_used = 0usize;
        let mut skipped_same = 0u64;

        while idx < runs.len() {
            let cur_to = runs[idx].at;
            let run_len = runs[idx].len;
            let run_end = cur_to.saturating_add(run_len);

            // 若当前段与本批已入队区间存在任意重叠，先提交前序批次以保持严格顺序语义，
            // 同时避免切碎合并后的多页段（守住 `< 4 GiB` Port 1 单视图连续不变量）。
            if earliest_touched_overlap(&touched, cur_to, run_end).is_some() {
                break;
            }

            let skip_unchanged = match runs[idx].slice.as_ref() {
                Some(s) => map_same_skip() && run_already_mapped(&physical, cur_to, run_len / PAGE, s),
                None => !has_view_in(&physical, cur_to, run_len),
            };
            if skip_unchanged {
                if runs[idx].slice.is_some() {
                    skipped_same += (run_len / PAGE) as u64;
                }
                idx += 1;
                cost_used += 1;
                if cost_used >= max_ops {
                    break;
                }
                continue;
            }

            // 若单个合并多页段覆盖超过本批预算的严格内部碎视图，先提交已有 `ops`，
            // 再复用 `unmap_excess_views_yielding` 分段放锁剥离多余内部碎视图，最后一轮整段单视图映射。
            let interior_views = physical.count_interior_views_in(cur_to, run_len, max_ops + 1);
            if interior_views > max_ops {
                if !ops.is_empty() {
                    break;
                }
                let unmapped;
                (physical, unmapped) =
                    unmap_excess_views_yielding(physical, cur_to, run_len, max_ops, &mut costed);
                max_ops = adaptive_group();
                if unmapped > 0 {
                    continue;
                }
            }

            let existing_views = physical.count_views_in(cur_to, run_len, max_ops + 1);
            let op_cost = existing_views.max(1);
            if !ops.is_empty() && cost_used + op_cost > max_ops {
                break;
            }

            let slice = runs[idx].slice.take();
            ops.push(Op::new_run(cur_to, run_len, slice));
            if let Some((_, t_end)) = touched.last_mut()
                && *t_end == cur_to
            {
                *t_end = run_end;
            } else {
                touched.push((cur_to, run_end));
            }
            cost_used += op_cost;
            idx += 1;
        }

        if skipped_same > 0 {
            MAP_SAME.fetch_add(skipped_same, Ordering::Relaxed);
        }
        if !ops.is_empty() {
            let batch = std::mem::take(&mut ops);
            ok &= change(&mut physical, batch);
            ops = Vec::with_capacity(GROUP.min(runs.len().saturating_sub(idx)));
        }
        drop(physical);
        yield_if_physical_contended();
    }
    ok
}

/// 快态下每次持锁批处理的最大操作上限。
const GROUP: usize = 64;
/// 慢态下自适应批预算的最小操作下限（保障吞吐同时将单次持锁压至 ~3–6 ms）。
const MIN_GROUP: usize = 4;
/// 单批期望锁持有时间上限（微秒）。
const TARGET_LOCK_HOLD_US: u64 = 3_000;
/// 单次 `Op`（Unmap/Map）耗时指数移动平均（微秒，初始按快态 20 µs 设定）。
static EMA_OP_US: AtomicU64 = AtomicU64::new(20);

/// 由给定单操作 EMA 耗时（微秒）推导批大小，收敛于 `MIN_GROUP..=GROUP`。
const fn adaptive_group_for(ema_us: u64) -> usize {
    let denom = if ema_us == 0 { 1 } else { ema_us };
    let raw = TARGET_LOCK_HOLD_US / denom;
    if raw < MIN_GROUP as u64 {
        MIN_GROUP
    } else if raw > GROUP as u64 {
        GROUP
    } else {
        raw as usize
    }
}

/// 读取当前自适应批大小：快态保持 64，慢态自动收敛至 4..8。
fn adaptive_group() -> usize {
    adaptive_group_for(EMA_OP_US.load(Ordering::Relaxed))
}

/// 更新单操作耗时 EMA：进入慢态时采用 1/4 快起攻系数迅速收窄锁窗口，恢复快态时采用 1/8 平滑回升。
fn update_ema(prev: u64, sample_us: u64) -> u64 {
    let sample = sample_us.max(1);
    let next = if sample >= 200 && sample > prev {
        (prev.saturating_mul(3).saturating_add(sample)) >> 2
    } else {
        (prev.saturating_mul(7).saturating_add(sample)) >> 3
    };
    next.max(1)
}

fn record_op_ema(elapsed_ns: u64, ops_done: usize) {
    if ops_done == 0 {
        return;
    }
    let sample_us = (elapsed_ns / 1_000 / ops_done as u64).max(1);
    let _ = EMA_OP_US.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |prev| {
        Some(update_ema(prev, sample_us))
    });
}

/// Whether [`change`] passes over pages asked to show what they show
/// already (`VICTORY_MAP_SAME=0`: no).
fn map_same_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAP_SAME").is_none_or(|v| v != "0"))
}

/// Pages passed over by [`change`] since the start ([`map_same_skip`]).
pub(crate) static MAP_SAME: AtomicU64 = AtomicU64::new(0);

/// How many threads map a group of pages side by side (`VICTORY_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = victory_gpu::switched("VICTORY_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `VICTORY_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("VICTORY_MAP_THREADS") {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (VICTORY_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls; pages asked to show what they showed already, passed over so far: {}",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3,
                    MAP_SAME.load(Ordering::Relaxed)
                );
            }
        }
    }
}

/// A view of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    len: usize,
    slice: Option<Slice>,
    /// A view of this exact range is there, to be unmapped.
    had: bool,
    /// 旧视图所属切片（仅 `had == true` 时用于慢调用探针记录 Section 信息）。
    unmap_slice: Option<Slice>,
    /// The placeholder is this range's own (or will be, after the unmapping).
    own: bool,
    /// 已知区间由多块占位符组成（卸载了多块碎视图或清除了碎洞），直接合并占位符。
    needs_coalesce: bool,
    /// `[at, at + len)` 两端是否已知为占位符边界（供 `coalesce_with_known_ends` 跳过多余查询）。
    known_ends: [bool; 2],
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Self::new_run(at, PAGE, slice)
    }

    fn new_run(at: usize, len: usize, slice: Option<Slice>) -> Op {
        Op {
            at,
            len,
            slice,
            had: false,
            unmap_slice: None,
            own: false,
            needs_coalesce: false,
            known_ends: [false, false],
        }
    }

    fn new_unmap(at: usize, len: usize, old_slice: Slice) -> Op {
        Op {
            at,
            len,
            slice: None,
            had: true,
            unmap_slice: Some(old_slice),
            own: lean(),
            needs_coalesce: false,
            known_ends: [true, true],
        }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            let meta = CallMeta::from_slice(self.at, self.len, self.unmap_slice.as_ref(), true, self.own);
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted_meta(Call::Unmap, meta, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show_with(self.at, self.len, slice, self.own, self.needs_coalesce, self.known_ends)
    }
}

/// 将一批等长页起始地址按升序去重并合并为连续 `(start, len)` 区间。
#[cfg(test)]
fn coalesce_page_runs(pages: &mut [usize], page_size: usize) -> Vec<(usize, usize)> {
    if pages.is_empty() || page_size == 0 {
        return Vec::new();
    }
    pages.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &at in pages.iter() {
        if let Some(last) = runs.last_mut() {
            let end = last.0.saturating_add(last.1);
            if at < end {
                continue;
            }
            if at == end {
                last.1 = last.1.saturating_add(page_size);
                continue;
            }
        }
        runs.push((at, page_size));
    }
    runs
}

/// 将任意长度的 `(start, len)` 区间按起址排序并合并重叠/相邻区间，供多页视图批卸载与通知使用。
fn coalesce_ranges(ranges: &mut [(usize, usize)]) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for &(start, len) in ranges.iter() {
        if len == 0 {
            continue;
        }
        let end = start.saturating_add(len);
        if let Some(last) = merged.last_mut() {
            let last_end = last.0.saturating_add(last.1);
            if start <= last_end {
                if end > last_end {
                    last.1 = end - last.0;
                }
                continue;
            }
        }
        merged.push((start, len));
    }
    merged
}

/// 批量执行互斥（互不重叠）的 `ops`（支持单页与多页 `Op`）：
/// 1. 仅持 `PHYSICAL` 完成 `filter_noop_ops`、视图分类、未映射占位符 `split`/`coalesce` 与 `SHOWN.forget()`；
/// 2. 推迟至确认存在实际映射变更后单次获取 `MAPPING.write()`（`title_memory_remapping`），
///    依次合并卸载跨边界大视图（调用 `unmap` 消除多 op 共享同大视图时的二次漏检与 O(n^2) 拆分）、
///    通知 `title_memory_unmapping_batch`（完整多页区间，保住 Port 1 堆安全退休）、
///    Phase 1 并行卸载内部碎视图、串行 `coalesce`、Phase 2 并行映射、`SHOWN.note()`、
///    `title_memory_remapped_batch` 与 `title_memory_views_batch`，随后立即释放 `MAPPING.write()`。
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    filter_noop_ops(physical, &mut ops);
    if ops.is_empty() {
        return true;
    }

    let mut to_forget: Vec<(usize, usize, Slice)> = Vec::new();
    let mut unmapping_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pre_unmap_ops: Vec<Op> = Vec::new();
    let mut boundary_spans: Vec<(usize, usize)> = Vec::new();

    for op in &mut ops {
        let op_end = op.at + op.len;
        let first = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(vb, (vl, _))| **vb + *vl > op.at)
            .map(|(&vb, &(vl, _))| (vb, vl));
        let mut hits: Vec<(usize, usize)> = first
            .into_iter()
            .chain(physical.views.range(op.at + 1..op_end).map(|(&vb, &(vl, _))| (vb, vl)))
            .collect();

        if hits.is_empty() {
            // 情况 D：区间完全未映射。所有占位符切分/合并均在获取 `MAPPING.write()` 前串行完成。
            if physical.holes.get(&op.at) == Some(&op.len) {
                physical.holes.remove(&op.at);
                op.own = lean();
            } else {
                let known_ends = [physical.hole_starts(op.at), physical.hole_ends(op_end)];
                let had_sub_holes = physical.clear_holes_overlapping(op.at, op_end);
                if op.slice.is_some() {
                    if had_sub_holes && op.len > PAGE {
                        coalesce_with_known_ends(op.at, op.len, known_ends);
                    } else if !split(op.at, op.len)
                        && op.len > PAGE
                        && !is_exact_placeholder(op.at, op.len)
                    {
                        // `holes` 未登记时区间仍可能跨越多个历史占位符；在此串行合并，避免并发 worker 竞争。
                        coalesce_with_known_ends(op.at, op.len, known_ends);
                    }
                    op.own = true;
                }
            }
            continue;
        }

        if hits.len() == 1 && hits[0] == (op.at, op.len) {
            // 情况 B：单视图精确覆盖 `[op.at, op_end)` -> 一次 `UnmapViewOfFile2` + 一次 `MapViewOfFile3`。
            if let Some((size, slice)) = physical.remove_view(op.at) {
                to_forget.push((op.at, size, slice.clone()));
                unmapping_ranges.push((op.at, size));
                physical.holes.remove(&op.at);
                op.had = true;
                op.unmap_slice = Some(slice);
                op.own = lean();
            }
            continue;
        }

        // 情况 A/C：存在跨边界视图或多块/局部内部碎视图。
        let mut has_boundary = false;
        let mut interior_starts_at = false;
        let mut interior_ends_at = false;
        for (vb, vl) in hits.drain(..) {
            if vb >= op.at && vb + vl <= op_end {
                if vb == op.at {
                    interior_starts_at = true;
                }
                if vb + vl == op_end {
                    interior_ends_at = true;
                }
                if let Some((size, slice)) = physical.remove_view(vb) {
                    to_forget.push((vb, size, slice.clone()));
                    unmapping_ranges.push((vb, size));
                    physical.holes.remove(&vb);
                    pre_unmap_ops.push(Op::new_unmap(vb, size, slice));
                }
            } else {
                has_boundary = true;
            }
        }
        if has_boundary {
            boundary_spans.push((op.at, op.len));
            physical.clear_holes_overlapping(op.at, op_end);
            if op.slice.is_some() {
                op.needs_coalesce = op.len > PAGE;
                op.known_ends = [false, false];
            }
        } else {
            let known_ends = [
                interior_starts_at || physical.hole_starts(op.at),
                interior_ends_at || physical.hole_ends(op_end),
            ];
            physical.clear_holes_overlapping(op.at, op_end);
            if op.slice.is_some() {
                op.needs_coalesce = op.len > PAGE;
                op.known_ends = known_ends;
            }
        }
    }

    // 在获取 `MAPPING.write()` 前单次持有 `SHOWN.write()` 遗忘全部待卸载视图（严守锁序并缩短 `MAPPING.write()`）。
    if !to_forget.is_empty() {
        let mut shown = shown_mut();
        for (at, size, slice) in &to_forget {
            shown.forget(*at, *size, slice);
        }
    }

    let unmap_runs = coalesce_ranges(&mut unmapping_ranges);
    let boundary_runs = coalesce_ranges(&mut boundary_spans);
    let mut ok = true;
    let mut remapped_ranges: Vec<(usize, usize)> = Vec::new();
    let mut mapped_views: Vec<(usize, usize, usize, u64)> = Vec::new();

    {
        let _changing = victory_gpu::title_memory_remapping();

        // 1. 合并并卸载跨边界大视图（保留边界外余部），彻底处理同批多 op 覆盖同一大视图的情形。
        for (start, len) in boundary_runs {
            unmap(physical, start, len);
        }

        // 2. 统一通知 GPU 完整多页待卸载区间，确保 `UnmapViewOfFile2` 前精确退休重叠 Port 1 堆。
        if !unmap_runs.is_empty() {
            victory_gpu::title_memory_unmapping_batch(&unmap_runs);
        }

        // 3. Phase 1：并行卸载所有内部碎视图。
        if !pre_unmap_ops.is_empty() {
            let started = std::time::Instant::now();
            let count = pre_unmap_ops.len();
            let pre_done = pool::all(pre_unmap_ops);
            record_op_ema(started.elapsed().as_nanos() as u64, count);
            for (pre_op, done) in pre_done {
                if done {
                    physical.holes.insert(pre_op.at, pre_op.len);
                } else {
                    ok = false;
                }
            }
        }

        // 4. 在 Phase 2 并行映射前串行合并/切分刚清理出的多页占位符，避免多 worker 并发竞争同一父占位符。
        for op in &mut ops {
            if op.slice.is_none() || op.had {
                continue;
            }
            if op.needs_coalesce {
                if lean() && physical.holes.get(&op.at) == Some(&op.len) {
                    physical.holes.remove(&op.at);
                } else {
                    physical.clear_holes_overlapping(op.at, op.at + op.len);
                    coalesce_with_known_ends(op.at, op.len, op.known_ends);
                }
                op.own = true;
                op.needs_coalesce = false;
            } else if !op.own {
                if lean() && physical.holes.get(&op.at) == Some(&op.len) {
                    physical.holes.remove(&op.at);
                } else {
                    physical.clear_holes_overlapping(op.at, op.at + op.len);
                    if !split(op.at, op.len)
                        && op.len > PAGE
                        && !is_exact_placeholder(op.at, op.len)
                    {
                        coalesce_with_known_ends(op.at, op.len, op.known_ends);
                    }
                }
                op.own = true;
            }
        }

        // 5. Phase 2：并行执行精确单视图替换与新视图映射。
        let phase2_ops: Vec<Op> = ops.into_iter().filter(|op| op.had || op.slice.is_some()).collect();
        if !phase2_ops.is_empty() {
            let started = std::time::Instant::now();
            let count = phase2_ops.len();
            let done = pool::all(phase2_ops);
            record_op_ema(started.elapsed().as_nanos() as u64, count);
            let has_mapped = done.iter().any(|(op, is_done)| *is_done && op.slice.is_some());
            {
                let mut shown = has_mapped.then(shown_mut);
                for (op, is_done) in done {
                    match op.slice {
                        Some(slice) if is_done => {
                            if let Some(shown) = shown.as_mut() {
                                shown.note(op.at, op.len, &slice);
                            }
                            remapped_ranges.push((op.at, op.len));
                            mapped_views.push((
                                op.at,
                                op.len,
                                slice.section.handle as usize,
                                (slice.index * PAGE) as u64,
                            ));
                            physical.insert_view(op.at, op.len, slice);
                        }
                        None if op.had && is_done => {
                            physical.holes.insert(op.at, op.len);
                        }
                        _ => ok &= is_done,
                    }
                }
            }
        }

        let remap_runs = coalesce_ranges(&mut remapped_ranges);
        if !remap_runs.is_empty() {
            victory_gpu::title_memory_remapped_batch(&remap_runs);
        }
        if !mapped_views.is_empty() {
            victory_gpu::title_memory_views_batch(&mapped_views);
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (VICTORY_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls; when
        // `VICTORY_MAP_THREADS=1`, stay inline on the caller thread without
        // spawning background `ABOVE_NORMAL` worker threads.
        if ops.len() < 3 || side_by_side() <= 1 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op {
                    at: op.at,
                    len: op.len,
                    slice: op.slice.clone(),
                    had: op.had,
                    unmap_slice: op.unmap_slice.clone(),
                    own: op.own,
                    needs_coalesce: op.needs_coalesce,
                    known_ends: op.known_ends,
                };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let known_ends = [physical.hole_starts(base), physical.hole_ends(base + len)];
    let own = physical.holes.remove(&base) == Some(len) && lean();
    let had_sub_holes = if !own {
        physical.clear_holes_overlapping(base, base + len)
    } else {
        false
    };
    let needs_coalesce = !own && had_sub_holes && len > PAGE;
    if !show_with(base, len, &slice, own, needs_coalesce, known_ends) {
        return false;
    }
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.insert_view(base, len, slice);
    true
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder). 返回 `true` 表示确实从更大占位符中切出了精确子占位符。
fn split(base: usize, len: usize) -> bool {
    // SAFETY: acts only on a placeholder.
    counted_meta(Call::Split, CallMeta::addr(base, len), || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    }) != 0
}

/// 核验 `[base, base + len)` 当前是否已是单块精确未映射占位符（仅在 `split` 失败的多页低频路径调用）。
fn is_exact_placeholder(base: usize, len: usize) -> bool {
    // SAFETY: 零初始化后由 `VirtualQueryEx` 填充当前进程只读虚拟内存元数据。
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: 查询本进程地址空间，无副作用。
    let got = unsafe { VirtualQueryEx(GetCurrentProcess(), base as *const c_void, &mut m, size_of_val(&m)) };
    got != 0
        && m.State == MEM_RESERVE
        && m.BaseAddress as usize == base
        && m.AllocationBase as usize == base
        && m.RegionSize == len
}

/// 合并 `[base, base + len)` 内相邻占位符为单个多页占位符（参考上游 `6e5e6785`）：
/// 先直接尝试合并；失败时仅对未知边界端点执行单页 `split(edge, PAGE)` 确立占位符边界（跳过已知端点，免除 `VirtualQueryEx`）；
/// 若仍失败（记录过期），自动回退切分两端再合并，保证占位符状态机 100% 闭合。
fn coalesce_with_known_ends(base: usize, len: usize, known_ends: [bool; 2]) {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    let try_merge = || {
        // SAFETY: 仅作用于未映射占位符区间。
        counted_meta(Call::Split, CallMeta::addr(base, len), || unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
        })
    };
    if try_merge() != 0 {
        return;
    }
    let end_page = base + len - PAGE;
    let split_edges = |spared: [bool; 2]| {
        for (edge, is_spared) in [(base, spared[0]), (end_page, spared[1])] {
            if !is_spared {
                split(edge, PAGE);
            }
        }
    };
    if known_ends != [true, true] {
        split_edges(known_ends);
        if try_merge() != 0 {
            return;
        }
    }
    if known_ends != [false, false] {
        split_edges([false, false]);
        let _ = try_merge();
    }
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already; `needs_coalesce`: 已知区间跨多块占位符，直接合并跳过多余 `split + map` 试探。
fn show_with(
    base: usize,
    len: usize,
    slice: &Slice,
    own: bool,
    needs_coalesce: bool,
    known_ends: [bool; 2],
) -> bool {
    let map_view = || {
        let meta = CallMeta::from_slice(base, len, Some(slice), false, own);
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted_meta(Call::Map, meta, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own {
        map_view()
    } else if needs_coalesce && len > PAGE {
        coalesce_with_known_ends(base, len, known_ends);
        map_view()
    } else {
        MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() }
    };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base && len > PAGE {
        coalesce_with_known_ends(base, len, known_ends);
        view = map_view();
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize, file_backed: bool) -> bool {
    if file_backed || on_wine() {
        return true; // file-backed or whole-committed section
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let _caller = probe::CallerGuard::enter(probe::CALLER_UNMAP);
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    if hit.is_empty() {
        return;
    }
    // 将所有完全落入 `[base, end)` 内的整块视图（无论单页还是多页）全部纳入单次 `shown_mut()`、
    // 批量 `title_memory_unmapping_batch` 与 `pool::all` 并行卸载，仅将至多 2 块跨边界视图留给拆分路径。
    let mut interior_ops: Vec<Op> = Vec::new();
    let mut to_forget: Vec<(usize, usize, Slice)> = Vec::new();
    let mut unmapping_ranges: Vec<(usize, usize)> = Vec::new();
    let mut boundary: Vec<usize> = Vec::new();
    for at in hit {
        if at >= base
            && let Some(&(size, _)) = physical.views.get(&at)
            && at + size <= end
        {
            if let Some((size, slice)) = physical.remove_view(at) {
                to_forget.push((at, size, slice.clone()));
                unmapping_ranges.push((at, size));
                physical.holes.remove(&at);
                interior_ops.push(Op::new_unmap(at, size, slice));
            }
        } else {
            boundary.push(at);
        }
    }
    if !to_forget.is_empty() {
        let mut shown = shown_mut();
        for (at, size, slice) in &to_forget {
            shown.forget(*at, *size, slice);
        }
    }
    let unmap_runs = coalesce_ranges(&mut unmapping_ranges);
    if !unmap_runs.is_empty() {
        victory_gpu::title_memory_unmapping_batch(&unmap_runs);
    }
    if !interior_ops.is_empty() {
        let mut iter = interior_ops.into_iter();
        loop {
            let batch: Vec<Op> = iter.by_ref().take(adaptive_group()).collect();
            if batch.is_empty() {
                break;
            }
            let started = std::time::Instant::now();
            let count = batch.len();
            for (op, done) in pool::all(batch) {
                if done {
                    physical.holes.insert(op.at, op.len);
                }
            }
            record_op_ema(started.elapsed().as_nanos() as u64, count);
        }
    }
    for at in boundary {
        let Some((size, slice)) = physical.remove_view(at) else {
            continue;
        };
        shown_mut().forget(at, size, &slice);
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            victory_gpu::title_memory_splitting(at, size);
        }
        victory_gpu::title_memory_unmapping(at, size);
        let meta = CallMeta::from_slice(at, size, Some(&slice), true, lean());
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted_meta(Call::Unmap, meta, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        physical.clear_holes_overlapping(at, at + size);
        let left_ok = if at < base {
            map(physical, at, base - at, slice.clone())
        } else {
            true
        };
        let right_ok = if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice })
        } else {
            true
        };
        if gone != 0 && left_ok && right_ok {
            let hole_start = at.max(base);
            let hole_end = (at + size).min(end);
            if hole_start < hole_end
                && hole_start.is_multiple_of(PAGE)
                && (hole_end - hole_start).is_multiple_of(PAGE)
            {
                physical.holes.insert(hole_start, hole_end - hole_start);
            }
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let title_limit = (gpu_optimal + standard).saturating_sub(TRANSFERRED.load(Ordering::Relaxed));
    // Report the title's own physical + heap allocations rather than the
    // process's total WDDM commit (which includes host VRAM + shadow copies):
    // otherwise on Series S with 11-13 GB host VRAM in use, the title would
    // believe it is >200% over its 7.6 GB console budget and evict textures.
    let tracked = TITLE_PHYSICAL_BYTES
        .load(Ordering::Relaxed)
        .saturating_add(TITLE_HEAP_BYTES.load(Ordering::Relaxed));
    let title_used = if tracked > 0 {
        tracked.min(counters.PagefileUsage.max(tracked)).min(title_limit)
    } else {
        counters.PagefileUsage.min(title_limit)
    };
    let stats = WorkingSet {
        title_limit,
        title_used,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    unsafe { VirtualFree(address, size, kind) }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_page_runs_merges_contiguous_and_deduplicates() {
        assert_eq!(coalesce_page_runs(&mut [], PAGE), vec![]);
        assert_eq!(
            coalesce_page_runs(&mut [0x10_0000], PAGE),
            vec![(0x10_0000, PAGE)]
        );
        // 连续 64 页合并为单个区间（压低 `GUARDS` 写锁 64 倍）。
        let mut contiguous: Vec<usize> = (0..64).map(|i| 0x40_0000 + i * PAGE).collect();
        assert_eq!(
            coalesce_page_runs(&mut contiguous, PAGE),
            vec![(0x40_0000, 64 * PAGE)]
        );
        // 乱序 + 空洞 + 重复页：去重并合并相邻区间，不跨空洞桥接。
        let mut mixed = vec![
            0x20_0000 + 5 * PAGE,
            0x20_0000 + PAGE,
            0x20_0000,
            0x20_0000 + PAGE,
            0x20_0000 + 6 * PAGE,
            0x20_0000 + 2 * PAGE,
        ];
        assert_eq!(
            coalesce_page_runs(&mut mixed, PAGE),
            vec![
                (0x20_0000, 3 * PAGE),
                (0x20_0000 + 5 * PAGE, 2 * PAGE),
            ]
        );
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // The same mappings asked for again: nothing to change, the pages
        // are passed over (even on a single map thread) and still alias.
        let same_before = MAP_SAME.load(Ordering::Relaxed);
        assert!(map_aliases(&[(to, from, half)]));
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= same_before + (N / 2) as u64);
        }
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                first(N + k).write(9);
                assert_eq!(first(k).read(), 9);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn xmem_map_physical_pages_skips_unchanged_and_handles_multipage_partial_update() {
        let pages = allocate(6);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!base.is_null());

        // 1) Map 4 contiguous pages as a single multi-page view and tag each page.
        let initial = [pages[0], pages[1], pages[2], pages[3]];
        assert_eq!(XMemMapPhysicalPages(base, 4, initial.as_ptr()), base);
        for (i, byte) in [0x11u8, 0x22, 0x33, 0x44].into_iter().enumerate() {
            // SAFETY: mapped 4-page view above.
            unsafe { *(base as *mut u8).add(i * PAGE) = byte };
        }

        // 2) Re-mapping the exact same pages must hit map_same_skip without touching bytes.
        let before_same = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPages(base, 4, initial.as_ptr()), base);
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= before_same + 4);
        }
        for (i, want) in [0x11u8, 0x22, 0x33, 0x44].into_iter().enumerate() {
            assert_eq!(unsafe { *(base as *const u8).add(i * PAGE) }, want);
        }

        // 3) Replace only page 1 inside the 4-page view with pages[4] (tagged 0x99);
        //    pages 0, 2, 3 must remain valid with zero holes.
        let tmp = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(XMemMapPhysicalPages(tmp, 1, &pages[4]), tmp);
        unsafe { *(tmp as *mut u8) = 0x99 };
        assert_eq!(XMemMapPhysicalPages(tmp, 1, std::ptr::null()), tmp);

        let updated = [pages[0], pages[4], pages[2], pages[3]];
        assert_eq!(XMemMapPhysicalPages(base, 4, updated.as_ptr()), base);
        for (i, want) in [0x11u8, 0x99, 0x33, 0x44].into_iter().enumerate() {
            assert_eq!(unsafe { *(base as *const u8).add(i * PAGE) }, want);
        }

        // 3b) Re-map as a single 4-page view, then replace page 2 (leaving a skipped
        //     multi-page prefix [0, 1] followed by single-page tail [4, 3]): prefix must stay mapped.
        assert_eq!(XMemMapPhysicalPages(base, 4, initial.as_ptr()), base);
        let tail_updated = [pages[0], pages[1], pages[4], pages[3]];
        assert_eq!(XMemMapPhysicalPages(base, 4, tail_updated.as_ptr()), base);
        for (i, want) in [0x11u8, 0x22, 0x99, 0x44].into_iter().enumerate() {
            assert_eq!(unsafe { *(base as *const u8).add(i * PAGE) }, want);
        }

        // 4) Unmapping twice: second unmap hits fast no-view path cleanly.
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
    }

    #[test]
    fn xmem_map_physical_pages_large_scattered_batch_and_parallel_unmap() {
        const N: usize = GROUP + 20;
        let pages = allocate(N);
        // Reverse order forces all single-page non-contiguous runs (> GROUP).
        let reversed: Vec<usize> = pages.iter().rev().copied().collect();
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!base.is_null());

        assert_eq!(XMemMapPhysicalPages(base, N, reversed.as_ptr()), base);
        for i in 0..N {
            // SAFETY: page i is mapped.
            unsafe { *(base as *mut u8).add(i * PAGE) = (i & 0xff) as u8 };
        }

        // Re-mapping the exact same reversed batch must skip all N pages.
        let before = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPages(base, N, reversed.as_ptr()), base);
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= before + N as u64);
        }
        for i in 0..N {
            assert_eq!(unsafe { *(base as *const u8).add(i * PAGE) }, (i & 0xff) as u8);
        }

        // Parallel unmap of all N single-page views.
        assert_eq!(XMemMapPhysicalPages(base, N, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn scatter_and_map_aliases_skip_same_and_empty_unmaps() {
        const N: usize = 80; // 跨越 GROUP=64 边界
        let pages = allocate(N);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(a, 0);
        let at = |k: usize| (a + k * PAGE) as *mut c_void;

        // 1. 对尚未映射的区域做批量解映射（scatter 与 map_aliases / map_alias）应直接无操作成功。
        let addrs: Vec<*mut c_void> = (0..N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), N, std::ptr::null()), 1);
        assert!(map_alias(a as u64, 0, (N * PAGE) as u64));
        assert!(map_aliases(&[(at(N) as u64, 0, (N * PAGE) as u64)]));

        // 2. Scatter 首次映射并写入标记字节。
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), N, pages.as_ptr()), 1);
        for i in 0..N {
            // SAFETY: 第 i 页已映射可读写。
            unsafe { *at(i).cast::<u8>() = (i as u8).wrapping_mul(3).wrapping_add(1) };
        }

        // 3. 重复同一组 Scatter 映射：无论 VICTORY_MAP_THREADS=1 还是 8 都应命中同页跳过。
        let before = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), N, pages.as_ptr()), 1);
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= before + N as u64);
        }
        for i in 0..N {
            assert_eq!(
                unsafe { *at(i).cast::<u8>() },
                (i as u8).wrapping_mul(3).wrapping_add(1)
            );
        }

        // 4. map_alias 单段映射与重复跳过。
        let alias_len = (4 * PAGE) as u64;
        assert!(map_alias(at(N) as u64, a as u64, alias_len));
        let before = MAP_SAME.load(Ordering::Relaxed);
        assert!(map_alias(at(N) as u64, a as u64, alias_len));
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= before + 4);
        }
        for i in 0..4 {
            assert_eq!(unsafe { *at(N + i).cast::<u8>() }, unsafe { *at(i).cast::<u8>() });
        }

        // 5. map_aliases 多段映射（跨 GROUP=64）与重复跳过。
        let rest_len = ((N - 4) * PAGE) as u64;
        assert!(map_aliases(&[(at(N + 4) as u64, at(4) as u64, rest_len)]));
        let before = MAP_SAME.load(Ordering::Relaxed);
        assert!(map_aliases(&[(at(N) as u64, a as u64, (N * PAGE) as u64)]));
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= before + N as u64);
        }
        for i in 0..N {
            assert_eq!(unsafe { *at(N + i).cast::<u8>() }, unsafe { *at(i).cast::<u8>() });
        }

        // 6. 清理并验证重复解映射仍然幂等。
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn shown_is_shown_and_coalesce_section_page_runs() {
        // 1. 验证 `coalesce_section_page_runs` 同窗口合并连续页且绝不跨不同窗口基址桥接。
        assert_eq!(coalesce_section_page_runs(&mut [], PAGE), vec![]);
        let win_a = 0x1000_0000usize;
        let win_b = win_a + 4 * PAGE; // 刻意紧邻 win_a 末尾，验证绝不跨窗口合并
        let mut items = vec![
            (win_a, 3),
            (win_a, 1),
            (win_a, 2),
            (win_a, 2), // 重复页应去重
            (win_b, 0),
            (win_b, 1),
            (win_a, 5),
        ];
        assert_eq!(
            coalesce_section_page_runs(&mut items, PAGE),
            vec![
                (win_a + PAGE, 3 * PAGE),
                (win_a + 5 * PAGE, PAGE),
                (win_b, 2 * PAGE),
            ]
        );

        // 2. 验证 `coalesce_ranges` 合并相邻/重叠的不等长区间并跳过零长项。
        let mut ranges = vec![
            (0x30_0000, 4 * PAGE),
            (0x20_0000, 0),
            (0x20_0000, 2 * PAGE),
            (0x20_0000 + 2 * PAGE, 3 * PAGE),
            (0x30_0000 + PAGE, 5 * PAGE),
        ];
        assert_eq!(
            coalesce_ranges(&mut ranges),
            vec![
                (0x20_0000, 5 * PAGE),
                (0x30_0000, 6 * PAGE),
            ]
        );

        // 3. 验证 `Shown::is_shown` 在短视图（<= SHORT）与长视图（> SHORT）上与 `!shown.at(slice).is_empty()` 严格一致。
        let n = SHORT + 4;
        let pages = allocate(n);
        let (s0, s_mid, s_end) = {
            let table = page_table();
            (
                table.pages.get(&pages[0]).cloned().unwrap(),
                table.pages.get(&pages[2]).cloned().unwrap(),
                table.pages.get(&pages[n - 1]).cloned().unwrap(),
            )
        };
        let mut shown = Shown::default();
        assert!(!shown.is_shown(&s0));
        // 短视图：映射 3 页 [0..3)
        shown.note(0x5000_0000, 3 * PAGE, &s0);
        assert!(shown.is_shown(&s0));
        assert!(shown.is_shown(&s_mid));
        assert!(!shown.is_shown(&s_end));
        assert_eq!(shown.is_shown(&s_mid), !shown.at(&s_mid).is_empty());
        shown.forget(0x5000_0000, 3 * PAGE, &s0);
        assert!(!shown.is_shown(&s0));
        assert!(!shown.is_shown(&s_mid));
        // 长视图：映射 > SHORT 页 [0..n)
        shown.note(0x6000_0000, n * PAGE, &s0);
        assert!(shown.is_shown(&s0));
        assert!(shown.is_shown(&s_mid));
        assert!(shown.is_shown(&s_end));
        assert_eq!(shown.is_shown(&s_end), !shown.at(&s_end).is_empty());
        shown.forget(0x6000_0000, n * PAGE, &s0);
        assert!(!shown.is_shown(&s0));
        assert!(!shown.is_shown(&s_end));
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
    }

    #[test]
    fn unmap_batches_interior_multipage_views_and_chunked_null_unmap() {
        const N: usize = 140; // 跨越 2 个 GROUP=64 分块，同时覆盖内部多页视图与左右边界拆分
        let pages = allocate(N);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;

        // 构造多种视图混合布局：
        // [0..16), [16..32), [32..48), [48..60) 多页视图；
        // [60..76) 横跨首个 GROUP=64 边界的多页视图；
        // [76..92) 逆序离散单页视图；
        // [92..128) 多个内部多页视图；
        // [128..140) 右边界多页视图。
        for &(off, len) in &[(0, 16), (16, 16), (32, 16), (48, 12), (60, 16), (92, 18), (110, 18), (128, 12)] {
            assert_eq!(XMemMapPhysicalPages(at(off), len, pages[off..].as_ptr()), at(off));
        }
        let rev_pages: Vec<usize> = (76..92).rev().map(|i| pages[i]).collect();
        assert_eq!(XMemMapPhysicalPages(at(76), 16, rev_pages.as_ptr()), at(76));
        for i in 0..N {
            // SAFETY: 第 i 页已映射可读写。
            unsafe { *at(i).cast::<u8>() = (i as u8).wrapping_mul(5).wrapping_add(7) };
        }

        // 批量分块解映射 [4..132)（共 128 页 = 2*GROUP），同时拆分左右边界 [0..16) / [128..140) 并整块卸载全部内部多页+单页视图。
        assert_eq!(XMemMapPhysicalPages(at(4), 128, std::ptr::null()), at(4));

        // 1. 未解映射的左右边界剩余段必须保持原字节完好可读。
        for i in (0..4).chain(132..N) {
            assert_eq!(query(at(i)).host.State, MEM_COMMIT, "boundary page {i} should stay mapped");
            // SAFETY: 边界保留页仍处于映射提交状态。
            assert_eq!(
                unsafe { *at(i).cast::<u8>() },
                (i as u8).wrapping_mul(5).wrapping_add(7)
            );
        }
        // 2. 内部 [4..132) 必须全部回到占位符且从 `PHYSICAL.views` 移除。
        for i in 4..132 {
            assert_eq!(query(at(i)).host.State, MEM_RESERVE, "interior page {i} should be unmapped");
        }
        {
            let phys = physical();
            assert!(!has_view_in(&phys, base + 4 * PAGE, 128 * PAGE));
        }

        // 3. 清理剩余两端并经无锁合并 `MEM_RESET` 路径释放全部物理页。
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        assert_eq!(XMemMapPhysicalPages(at(132), N - 132, std::ptr::null()), at(132));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn map_aliases_coalesces_multipage_views_and_respects_touched_overlap() {
        const N: usize = 32;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(a, 0);
        let at = |k: usize| (a + k * PAGE) as *mut c_void;

        // 1. 逐页映射构造 N 块独立 64 KiB 源端碎视图（同 Section 连续页号），写入唯一字节。
        for i in 0..N {
            assert_eq!(XMemMapPhysicalPages(at(i), 1, &pages[i]), at(i));
            // SAFETY: 第 i 页已映射可读写。
            unsafe { *at(i).cast::<u64>() = 0xAA00_0000 + i as u64 };
        }
        assert_eq!(physical().views.range(a..a + N * PAGE).count(), N);

        // 2. 通过 `map_aliases` 跨两段连续范围复制到 `[N..2N)`：应自动贪心合并为 1 块整段多页视图。
        let half = (N / 2 * PAGE) as u64;
        assert!(map_aliases(&[
            (at(N) as u64, at(0) as u64, half),
            (at(N + N / 2) as u64, at(N / 2) as u64, half),
        ]));
        {
            let phys = physical();
            let dst_views: Vec<(usize, usize)> = phys
                .views
                .range(a + N * PAGE..a + 2 * N * PAGE)
                .map(|(&base, &(len, _))| (base, len))
                .collect();
            assert_eq!(
                dst_views,
                vec![(a + N * PAGE, N * PAGE)],
                "同 Section 连续源页应合并为单块多页视图"
            );
        }
        for i in 0..N {
            assert_eq!(unsafe { *at(N + i).cast::<u64>() }, 0xAA00_0000 + i as u64);
        }

        // 3. 区间级 `touched` 冲突与顺序覆盖：
        // (a) 段 1 写 `[2N..2N+8)`，段 2 读 `[2N..2N+8)` 写 `[2N+8..2N+16)`（读前写后依赖）；
        // (b) 段 3 覆盖写 `[2N+4..2N+12)`（跨越两段边界覆盖）；
        // (c) 段 4 前向自重叠拷贝 `from = 2N, to = 2N+2, len = 6*PAGE`（第 k 页读 k-2 页写入的新值）。
        assert!(map_aliases(&[
            (at(2 * N) as u64, at(0) as u64, (8 * PAGE) as u64),
            (at(2 * N + 8) as u64, at(2 * N) as u64, (8 * PAGE) as u64),
            (at(2 * N + 4) as u64, at(16) as u64, (8 * PAGE) as u64),
        ]));
        for k in 0..4 {
            assert_eq!(unsafe { *at(2 * N + k).cast::<u64>() }, 0xAA00_0000 + k as u64);
        }
        for k in 4..12 {
            assert_eq!(unsafe { *at(2 * N + k).cast::<u64>() }, 0xAA00_0000 + (16 + k - 4) as u64);
        }
        for k in 12..16 {
            assert_eq!(unsafe { *at(2 * N + k).cast::<u64>() }, 0xAA00_0000 + (k - 8) as u64);
        }

        // 前向自重叠拷贝：页 0,1 复制到 2,3，再由 2,3 复制到 4,5，再由 4,5 复制到 6,7。
        assert!(map_aliases(&[(at(2 * N + 2) as u64, at(2 * N) as u64, (6 * PAGE) as u64)]));
        for k in 0..8 {
            let expected = 0xAA00_0000 + (k % 2) as u64;
            assert_eq!(
                unsafe { *at(2 * N + k).cast::<u64>() },
                expected,
                "前向自重叠拷贝第 {k} 页结果必须与逐页顺序语义一致"
            );
        }

        // 4. 在 `[N..2N)`（>= 4 GiB）中仅改中间 4 页，首尾 12 页/16 页均未变；再以整段重映检查修剪/覆盖正确性。
        assert!(map_aliases(&[(at(N + 12) as u64, at(0) as u64, (4 * PAGE) as u64)]));
        for k in 0..12 {
            assert_eq!(unsafe { *at(N + k).cast::<u64>() }, 0xAA00_0000 + k as u64);
        }
        for k in 0..4 {
            assert_eq!(unsafe { *at(N + 12 + k).cast::<u64>() }, 0xAA00_0000 + k as u64);
        }
        for k in 16..N {
            assert_eq!(unsafe { *at(N + k).cast::<u64>() }, 0xAA00_0000 + k as u64);
        }

        assert!(map_aliases(&[(a as u64, 0, (3 * N * PAGE) as u64)]));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// 串行化修改全局 `EMA_OP_US` 的单元测试，防止并行执行互相踩踏自适应预算。
    static EMA_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct EmaGuard(u64);
    impl EmaGuard {
        fn set(us: u64) -> Self {
            Self(EMA_OP_US.swap(us, Ordering::Relaxed))
        }
    }
    impl Drop for EmaGuard {
        fn drop(&mut self) {
            EMA_OP_US.store(self.0, Ordering::Relaxed);
        }
    }

    #[test]
    fn port1_low_region_preserves_single_view_across_fragmented_yielding_remap() {
        let _ema_lock = EMA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const N: usize = 12;
        let pages = allocate(N);
        // 申请 `< 4 GiB`（ADDRESS_32BIT）占位符保留区模拟 Port 1 32 位图形堆。
        let low = XMemVirtualAlloc(
            std::ptr::null_mut(),
            N * PAGE,
            MEM_RESERVE | PAGES_64K,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(low, 0);
        assert!(low + N * PAGE <= FOUR_GIB, "32 位保留区必须位于 4 GiB 以下");
        let at = |k: usize| (low + k * PAGE) as *mut c_void;

        // 先逐页构造 N 块 64 KiB 碎视图（同 Section 连续页号），再模拟慢态缩窗（EMA -> 800us -> adaptive_group=4）。
        for i in 0..N {
            assert_eq!(XMemMapPhysicalPages(at(i), 1, &pages[i]), at(i));
            unsafe { *at(i).cast::<u32>() = 0x5500 + i as u32 };
        }
        assert_eq!(physical().views.range(low..low + N * PAGE).count(), N);
        let _ema = EmaGuard::set(800);
        assert_eq!(adaptive_group(), MIN_GROUP);

        // 即使 `pages` 映射与原内容完全一致，`< 4 GiB` 也严禁跳过碎片，必须经分段放锁卸载后合为单块连续视图！
        assert_eq!(XMemMapPhysicalPages(at(0), N, pages.as_ptr()), at(0));
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(low..low + N * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![(low, N * PAGE)],
                "< 4 GiB Port 1 区域经分段卸载后必须保持整段单视图连续"
            );
        }
        for i in 0..N {
            assert_eq!(unsafe { *at(i).cast::<u32>() }, 0x5500 + i as u32);
        }

        // 再次映射相同整段：`< 4 GiB` 既已是单视图，应命中 `run_already_mapped` 零改动跳过。
        let same_before = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPages(at(0), N, pages.as_ptr()), at(0));
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= same_before + N as u64);
        }

        drop(_ema);
        assert_eq!(XMemMapPhysicalPages(at(0), N, std::ptr::null()), at(0));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn adaptive_group_and_known_ends_coalesce_behave_accurately() {
        // 1. 自适应锁预算映射与快起攻/平滑恢复 EMA 验证。
        assert_eq!(adaptive_group_for(15), 64);
        assert_eq!(adaptive_group_for(45), 64);
        assert_eq!(adaptive_group_for(100), 30);
        assert_eq!(adaptive_group_for(400), 7);
        assert_eq!(adaptive_group_for(800), 4);
        assert_eq!(adaptive_group_for(5000), 4);

        let mut ema = 20u64;
        for _ in 0..4 {
            ema = update_ema(ema, 600);
        }
        assert!(
            adaptive_group_for(ema) <= 8,
            "进入慢态后应在数批内快速收缩至 4..8，当前 ema={ema}, group={}",
            adaptive_group_for(ema)
        );
        for _ in 0..32 {
            ema = update_ema(ema, 15);
        }
        assert_eq!(adaptive_group_for(ema), GROUP, "恢复快态后应平滑回到 GROUP=64");

        // 2. 占位符 `known_ends` 合并（含已知端点、未知端点与过期错误端点回退）。
        let pages = allocate(8);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            8 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;
        // 切出 [2..6) 的 4 块独立 64 KiB 占位符（左右 [0..2) 与 [6..8) 为未切大占位符）。
        for k in 2..6 {
            split(base + k * PAGE, PAGE);
        }
        // 故意传入过期错误 `known_ends = [true, true]` 合并 `[1..7)`，验证回退切分两端后仍能成功整段映射。
        coalesce_with_known_ends(base + PAGE, 6 * PAGE, [true, true]);
        assert_eq!(XMemMapPhysicalPages(at(1), 6, pages.as_ptr()), at(1));
        assert_eq!(query(at(1)).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(at(1), 6, std::ptr::null()), at(1));
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    #[test]
    fn change_handles_multiple_ops_splitting_single_multipage_view_without_leaks() {
        let pages = allocate(12);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            6 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;

        for i in 0..6 {
            assert!(write_physical(&pages[0..6], i * PAGE, &(0x1000u64 + i as u64).to_le_bytes()));
            assert!(write_physical(&pages[6..12], i * PAGE, &(0x2000u64 + i as u64).to_le_bytes()));
        }
        let new_slices: Vec<Slice> = {
            let table = page_table();
            pages[6..12].iter().map(|p| table.pages[p].clone()).collect()
        };

        // 1. 单块 6 页视图被同一 `change()` 批次中的相邻 3 个 op（映射 + 映射 + 解映射）共同切分覆盖：
        //    不得残留旧余部视图，也不得发生 `MapViewOfFile3` 冲突。
        assert_eq!(XMemMapPhysicalPages(at(0), 6, pages[0..6].as_ptr()), at(0));
        {
            let mut phys = physical();
            assert!(change(
                &mut phys,
                vec![
                    Op::new_run(base, PAGE, Some(new_slices[0].clone())),
                    Op::new_run(base + PAGE, 3 * PAGE, Some(new_slices[1].clone())),
                    Op::new_run(base + 4 * PAGE, 2 * PAGE, None),
                ],
            ));
            let views: Vec<(usize, usize)> = phys
                .views
                .range(base..base + 6 * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(views, vec![(base, PAGE), (base + PAGE, 3 * PAGE)]);
        }
        for i in 0..4 {
            assert_eq!(unsafe { *at(i).cast::<u64>() }, 0x2000 + i as u64);
        }
        for i in 4..6 {
            assert_eq!(query(at(i)).host.State, MEM_RESERVE, "解映射页 {i} 不得残留旧视图");
        }

        // 2. 单块 6 页视图被同一 `change()` 批次中的非相邻 3 个 op 局部改写/解映射：
        //    未触及页 [1] 与 [4] 须保留旧内容，改写与解映射精确生效。
        assert_eq!(XMemMapPhysicalPages(at(0), 6, pages[0..6].as_ptr()), at(0));
        {
            let mut phys = physical();
            assert!(change(
                &mut phys,
                vec![
                    Op::new_run(base, PAGE, Some(new_slices[0].clone())),
                    Op::new_run(base + 2 * PAGE, 2 * PAGE, Some(new_slices[2].clone())),
                    Op::new_run(base + 5 * PAGE, PAGE, None),
                ],
            ));
            let views: Vec<(usize, usize)> = phys
                .views
                .range(base..base + 6 * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![
                    (base, PAGE),
                    (base + PAGE, PAGE),
                    (base + 2 * PAGE, 2 * PAGE),
                    (base + 4 * PAGE, PAGE),
                ]
            );
        }
        assert_eq!(unsafe { *at(0).cast::<u64>() }, 0x2000);
        assert_eq!(unsafe { *at(1).cast::<u64>() }, 0x1001);
        assert_eq!(unsafe { *at(2).cast::<u64>() }, 0x2002);
        assert_eq!(unsafe { *at(3).cast::<u64>() }, 0x2003);
        assert_eq!(unsafe { *at(4).cast::<u64>() }, 0x1004);
        assert_eq!(query(at(5)).host.State, MEM_RESERVE);

        // 3. 验证 `unmap()` 裁切跨边界大视图后会精确登记释放出的中间占位符空洞。
        assert_eq!(XMemMapPhysicalPages(at(0), 6, pages[0..6].as_ptr()), at(0));
        {
            let mut phys = physical();
            let _changing = victory_gpu::title_memory_remapping();
            unmap(&mut phys, base + PAGE, 2 * PAGE);
            assert_eq!(
                phys.holes.get(&(base + PAGE)),
                Some(&(2 * PAGE)),
                "unmap 裁切跨边界视图后须将释放的中间空洞回写入 physical.holes"
            );
        }

        assert_eq!(XMemMapPhysicalPages(at(0), 6, std::ptr::null()), at(0));
        assert_eq!(XMemFreePhysicalPages(12, pages.as_ptr()), 1);
    }

    #[test]
    fn map_aliases_terminates_with_boundary_views_at_exact_adaptive_budget() {
        let _ema_lock = EMA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ema = EmaGuard::set(800);
        assert_eq!(adaptive_group(), MIN_GROUP);

        const SRC: usize = 24;
        let pages = allocate(SRC);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * SRC * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;

        assert_eq!(XMemMapPhysicalPages(at(0), SRC, pages.as_ptr()), at(0));
        for i in 0..SRC {
            unsafe { *at(i).cast::<u64>() = 0x7700 + i as u64 };
        }

        // 场景 A：目的区 [26..34) 内恰好有 `MIN_GROUP == 4` 块严格内部单页视图 [28..32)
        // 外加左右各 1 块跨边界视图 [24..28) 与 [32..36)（总重叠 6 > 4，但内部仅 4 == 4）。
        // 必须直接通过而绝不进入让锁空转死循环。
        assert_eq!(XMemMapPhysicalPages(at(24), 4, pages[12..16].as_ptr()), at(24));
        let mid_addrs: Vec<*mut c_void> = (28..32).map(at).collect();
        let mid_rev: Vec<usize> = pages[16..20].iter().rev().copied().collect();
        assert_eq!(XMemMapPhysicalPagesScatter(mid_addrs.as_ptr(), 4, mid_rev.as_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(at(32), 4, pages[20..24].as_ptr()), at(32));
        assert_eq!(physical().count_interior_views_in(base + 26 * PAGE, 8 * PAGE, 16), 4);

        assert!(map_aliases(&[(at(26) as u64, at(0) as u64, (8 * PAGE) as u64)]));
        assert_eq!(unsafe { *at(24).cast::<u64>() }, 0x7700 + 12);
        assert_eq!(unsafe { *at(25).cast::<u64>() }, 0x7700 + 13);
        for k in 0..8 {
            assert_eq!(unsafe { *at(26 + k).cast::<u64>() }, 0x7700 + k as u64);
        }
        assert_eq!(unsafe { *at(34).cast::<u64>() }, 0x7700 + 22);
        assert_eq!(unsafe { *at(35).cast::<u64>() }, 0x7700 + 23);

        // 场景 B：目的区 [26..40) 内有 10 块严格内部单页视图（> MIN_GROUP）+ 左右各 1 块跨边界视图，
        // 触发 `unmap_excess_views_yielding` 分段放锁剥离并最终合并为整段 14 页单视图。
        assert!(map_aliases(&[(at(24) as u64, 0, (SRC * PAGE) as u64)]));
        assert_eq!(XMemMapPhysicalPages(at(24), 4, pages[10..14].as_ptr()), at(24));
        let many_addrs: Vec<*mut c_void> = (28..38).map(at).collect();
        let many_rev: Vec<usize> = pages[14..24].iter().rev().copied().collect();
        assert_eq!(XMemMapPhysicalPagesScatter(many_addrs.as_ptr(), 10, many_rev.as_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(at(38), 4, pages[16..20].as_ptr()), at(38));
        assert_eq!(physical().count_interior_views_in(base + 26 * PAGE, 14 * PAGE, 16), 10);

        // 模拟慢态开始、让锁过程中 EMA 恢复变大仍不会回退空转。
        EMA_OP_US.store(800, Ordering::Relaxed);
        assert!(map_aliases(&[(at(26) as u64, at(0) as u64, (14 * PAGE) as u64)]));
        {
            let phys = physical();
            assert_eq!(phys.views.get(&(base + 26 * PAGE)).map(|&(l, _)| l), Some(14 * PAGE));
        }
        assert_eq!(unsafe { *at(24).cast::<u64>() }, 0x7700 + 10);
        assert_eq!(unsafe { *at(25).cast::<u64>() }, 0x7700 + 11);
        for k in 0..14 {
            assert_eq!(unsafe { *at(26 + k).cast::<u64>() }, 0x7700 + k as u64);
        }
        assert_eq!(unsafe { *at(40).cast::<u64>() }, 0x7700 + 18);
        assert_eq!(unsafe { *at(41).cast::<u64>() }, 0x7700 + 19);

        assert!(map_aliases(&[(base as u64, 0, (2 * SRC * PAGE) as u64)]));
        assert_eq!(XMemFreePhysicalPages(SRC, pages.as_ptr()), 1);
    }

    #[test]
    fn change_case_d_coalesces_unrecorded_multi_placeholders_safely_in_parallel() {
        const N: usize = 16;
        let pages = allocate(N);
        for i in 0..N {
            assert!(write_physical(&pages, i * PAGE, &(0x9900u64 + i as u64).to_le_bytes()));
        }
        let slices: Vec<Slice> = {
            let table = page_table();
            pages.iter().map(|p| table.pages[p].clone()).collect()
        };
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;

        // 故意在操作系统层面把整段拆成 16 块独立 64 KiB 占位符，但不在 `physical.holes` 中登记，
        // 复现 Case D `had_sub_holes == false` 下多页跨多占位符并发映射场景。
        for k in 0..N {
            let _ = split(base + k * PAGE, PAGE);
        }
        assert!(
            !is_exact_placeholder(base, 4 * PAGE),
            "被切散为 4 块独立 64 KiB 占位符的区间不得误判为精确多页占位符"
        );

        // 单批提交 4 个 4 页 Case D `Op`（>= 3 触发 `pool::all` 并行 worker）。
        {
            let mut phys = physical();
            phys.clear_holes_overlapping(base, base + N * PAGE);
            let ops = vec![
                Op::new_run(base, 4 * PAGE, Some(slices[0].clone())),
                Op::new_run(base + 4 * PAGE, 4 * PAGE, Some(slices[4].clone())),
                Op::new_run(base + 8 * PAGE, 4 * PAGE, Some(slices[8].clone())),
                Op::new_run(base + 12 * PAGE, 4 * PAGE, Some(slices[12].clone())),
            ];
            assert!(change(&mut phys, ops));
            let views: Vec<(usize, usize)> = phys
                .views
                .range(base..base + N * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![
                    (base, 4 * PAGE),
                    (base + 4 * PAGE, 4 * PAGE),
                    (base + 8 * PAGE, 4 * PAGE),
                    (base + 12 * PAGE, 4 * PAGE),
                ]
            );
        }
        for i in 0..N {
            assert_eq!(unsafe { *at(i).cast::<u64>() }, 0x9900 + i as u64);
        }

        assert_eq!(XMemMapPhysicalPages(at(0), N, std::ptr::null()), at(0));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn scatter_coalesces_contiguous_runs_splits_breaks_and_tracks_active_views() {
        let pages_a = allocate(16);
        let pages_b = allocate(8);
        let (sec_a, sec_b) = {
            let table = page_table();
            (table.pages[&pages_a[0]].section.clone(), table.pages[&pages_b[0]].section.clone())
        };
        assert!(!Arc::ptr_eq(&sec_a, &sec_b), "两次独立物理分配必须属于不同 Section");
        assert_eq!(sec_a.active_views.load(Ordering::Relaxed), 0);
        assert_eq!(sec_b.active_views.load(Ordering::Relaxed), 0);

        for i in 0..16 {
            assert!(write_physical(&pages_a, i * PAGE, &(0xA000u64 + i as u64).to_le_bytes()));
        }
        for i in 0..8 {
            assert!(write_physical(&pages_b, i * PAGE, &(0xB000u64 + i as u64).to_le_bytes()));
        }

        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            20 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        assert!(base >= FOUR_GIB);
        let at = |k: usize| (base + k * PAGE) as *mut c_void;

        // 1. 连续虚拟地址 + 同 Section 连续物理页 -> 合并为 1 块 12 页大视图，`active_views == 1`。
        let addrs12: Vec<*mut c_void> = (0..12).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(addrs12.as_ptr(), 12, pages_a[0..12].as_ptr()), 1);
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(base..base + 20 * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(views, vec![(base, 12 * PAGE)], "连续物理页必须合并为单块多页视图");
        }
        assert_eq!(sec_a.active_views.load(Ordering::Relaxed), 1, "多页大视图只计 1 个活跃内核视图");
        for i in 0..12 {
            assert_eq!(unsafe { *at(i).cast::<u64>() }, 0xA000 + i as u64);
        }

        // 2. 混合切分：连续段 + 跨 Section + 含 0 解映射 + 非连续物理页 + 虚拟地址跳跃（>=3 个 Op 走并行/内联双路径）。
        let mixed_addrs = vec![
            at(0), at(1), at(2), at(3), // [0..4): sec_a[4..8] -> 4 页视图
            at(4), at(5), at(6),        // [4..7): sec_b[0..3] -> 跨 Section 切分为 3 页视图
            at(7), at(8),               // [7..9): 0, 0 -> 连续解映射切分
            at(9), at(10),              // [9..11): sec_a[15], sec_a[12] -> 非连续物理页切分为 2 块单页视图
            at(11), at(12),             // [11..13): sec_b[4..6] -> 2 页视图
            at(14), at(15),             // [14..16): sec_b[6..8] -> 虚拟页跳过 13，必须切分为独立 2 页视图
        ];
        let mixed_pages = vec![
            pages_a[4], pages_a[5], pages_a[6], pages_a[7],
            pages_b[0], pages_b[1], pages_b[2],
            0, 0,
            pages_a[15], pages_a[12],
            pages_b[4], pages_b[5],
            pages_b[6], pages_b[7],
        ];
        assert_eq!(
            XMemMapPhysicalPagesScatter(mixed_addrs.as_ptr(), mixed_addrs.len(), mixed_pages.as_ptr()),
            1
        );
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(base..base + 20 * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![
                    (base, 4 * PAGE),
                    (base + 4 * PAGE, 3 * PAGE),
                    (base + 9 * PAGE, PAGE),
                    (base + 10 * PAGE, PAGE),
                    (base + 11 * PAGE, 2 * PAGE),
                    (base + 14 * PAGE, 2 * PAGE),
                ]
            );
        }
        assert_eq!(sec_a.active_views.load(Ordering::Relaxed), 3);
        assert_eq!(sec_b.active_views.load(Ordering::Relaxed), 3);
        for k in 0..4 {
            assert_eq!(unsafe { *at(k).cast::<u64>() }, 0xA004 + k as u64);
        }
        for k in 0..3 {
            assert_eq!(unsafe { *at(4 + k).cast::<u64>() }, 0xB000 + k as u64);
        }
        assert_eq!(query(at(7)).host.State, MEM_RESERVE);
        assert_eq!(query(at(8)).host.State, MEM_RESERVE);
        assert_eq!(unsafe { *at(9).cast::<u64>() }, 0xA00F);
        assert_eq!(unsafe { *at(10).cast::<u64>() }, 0xA00C);
        assert_eq!(unsafe { *at(11).cast::<u64>() }, 0xB004);
        assert_eq!(unsafe { *at(12).cast::<u64>() }, 0xB005);
        assert_eq!(query(at(13)).host.State, MEM_RESERVE);
        assert_eq!(unsafe { *at(14).cast::<u64>() }, 0xB006);
        assert_eq!(unsafe { *at(15).cast::<u64>() }, 0xB007);

        // 3. 同次 scatter 调用中后段与前序合并多页段重叠（含首部偏移 > 0 的区间重叠）：须分段提交保序。
        let overlap_addrs = vec![at(2), at(0), at(1), at(2), at(3), at(1), at(2)];
        let overlap_pages = vec![
            pages_b[7],
            pages_a[0], pages_a[1], pages_a[2], pages_a[3],
            pages_b[1], pages_b[2],
        ];
        assert_eq!(
            XMemMapPhysicalPagesScatter(overlap_addrs.as_ptr(), overlap_addrs.len(), overlap_pages.as_ptr()),
            1
        );
        assert_eq!(unsafe { *at(0).cast::<u64>() }, 0xA000);
        assert_eq!(unsafe { *at(1).cast::<u64>() }, 0xB001);
        assert_eq!(unsafe { *at(2).cast::<u64>() }, 0xB002);
        assert_eq!(unsafe { *at(3).cast::<u64>() }, 0xA003);

        // 4. 连续解映射全部页面并校验 `active_views` 精确归零。
        let all_addrs: Vec<*mut c_void> = (0..16).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(all_addrs.as_ptr(), 16, std::ptr::null()), 1);
        assert!(physical().views.range(base..base + 20 * PAGE).next().is_none());
        assert_eq!(sec_a.active_views.load(Ordering::Relaxed), 0);
        assert_eq!(sec_b.active_views.load(Ordering::Relaxed), 0);

        assert_eq!(XMemFreePhysicalPages(16, pages_a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(8, pages_b.as_ptr()), 1);
    }

    #[test]
    fn scatter_overwrites_fragmented_and_boundary_views_low_and_high_4gib() {
        let _ema_lock = EMA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ema = EmaGuard::set(800);
        assert_eq!(adaptive_group(), MIN_GROUP);

        let pages = allocate(20);
        let sec = page_table().pages[&pages[0]].section.clone();
        for i in 0..20 {
            assert!(write_physical(&pages, i * PAGE, &(0xC000u64 + i as u64).to_le_bytes()));
        }

        // 场景 A：`< 4 GiB` Port 1 保留区。先铺 12 块碎视图（> MIN_GROUP），再经 scatter 重映同内容：
        // 严禁跳过或修剪，必须经 `unmap_excess_views_yielding` 剥离后合并为单块 12 页连续视图。
        const LOW_N: usize = 12;
        let low = XMemVirtualAlloc(
            std::ptr::null_mut(),
            LOW_N * PAGE,
            MEM_RESERVE | PAGES_64K,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(low, 0);
        assert!(low + LOW_N * PAGE <= FOUR_GIB);
        let low_at = |k: usize| (low + k * PAGE) as *mut c_void;

        for i in 0..LOW_N {
            assert_eq!(XMemMapPhysicalPages(low_at(i), 1, &pages[i]), low_at(i));
        }
        assert_eq!(physical().views.range(low..low + LOW_N * PAGE).count(), LOW_N);
        assert_eq!(sec.active_views.load(Ordering::Relaxed), LOW_N as u32);

        let low_addrs: Vec<*mut c_void> = (0..LOW_N).map(low_at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(low_addrs.as_ptr(), LOW_N, pages[0..LOW_N].as_ptr()), 1);
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(low..low + LOW_N * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(views, vec![(low, LOW_N * PAGE)], "< 4 GiB scatter 合并段必须保持整段单视图");
        }
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 1);
        for i in 0..LOW_N {
            assert_eq!(unsafe { *low_at(i).cast::<u64>() }, 0xC000 + i as u64);
        }

        // 再次 scatter 映射相同 `< 4 GiB` 单视图应命中同页跳过。
        let same_before = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPagesScatter(low_addrs.as_ptr(), LOW_N, pages[0..LOW_N].as_ptr()), 1);
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= same_before + LOW_N as u64);
        }

        // 跨大视图中部覆写 `[4..8)` -> 精准拆分为 3 块多页视图且 `active_views == 3`。
        let mid_low: Vec<*mut c_void> = (4..8).map(low_at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(mid_low.as_ptr(), 4, pages[12..16].as_ptr()), 1);
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(low..low + LOW_N * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![(low, 4 * PAGE), (low + 4 * PAGE, 4 * PAGE), (low + 8 * PAGE, 4 * PAGE)]
            );
        }
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 3);
        for i in 0..4 {
            assert_eq!(unsafe { *low_at(i).cast::<u64>() }, 0xC000 + i as u64);
            assert_eq!(unsafe { *low_at(4 + i).cast::<u64>() }, 0xC00C + i as u64);
            assert_eq!(unsafe { *low_at(8 + i).cast::<u64>() }, 0xC008 + i as u64);
        }
        assert_eq!(XMemMapPhysicalPagesScatter(low_addrs.as_ptr(), LOW_N, std::ptr::null()), 1);
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 0);

        // 场景 B：`>= 4 GiB` 覆盖 10 块严格内部碎视图（> MIN_GROUP）+ 左右各 1 块跨边界大视图。
        let high = XMemVirtualAlloc(
            std::ptr::null_mut(),
            18 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(high, 0);
        assert!(high >= FOUR_GIB);
        let high_at = |k: usize| (high + k * PAGE) as *mut c_void;

        assert_eq!(XMemMapPhysicalPages(high_at(0), 4, pages[0..4].as_ptr()), high_at(0));
        let frag_addrs: Vec<*mut c_void> = (4..14).map(high_at).collect();
        let frag_rev: Vec<usize> = pages[10..20].iter().rev().copied().collect();
        assert_eq!(XMemMapPhysicalPagesScatter(frag_addrs.as_ptr(), 10, frag_rev.as_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(high_at(14), 4, pages[4..8].as_ptr()), high_at(14));
        assert_eq!(physical().count_interior_views_in(high + 2 * PAGE, 14 * PAGE, 16), 10);
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 12);

        EMA_OP_US.store(800, Ordering::Relaxed);
        let span_addrs: Vec<*mut c_void> = (2..16).map(high_at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(span_addrs.as_ptr(), 14, pages[0..14].as_ptr()), 1);
        {
            let phys = physical();
            let views: Vec<(usize, usize)> = phys
                .views
                .range(high..high + 18 * PAGE)
                .map(|(&b, &(l, _))| (b, l))
                .collect();
            assert_eq!(
                views,
                vec![(high, 2 * PAGE), (high + 2 * PAGE, 14 * PAGE), (high + 16 * PAGE, 2 * PAGE)]
            );
        }
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 3);
        assert_eq!(unsafe { *high_at(0).cast::<u64>() }, 0xC000);
        assert_eq!(unsafe { *high_at(1).cast::<u64>() }, 0xC001);
        for k in 0..14 {
            assert_eq!(unsafe { *high_at(2 + k).cast::<u64>() }, 0xC000 + k as u64);
        }
        assert_eq!(unsafe { *high_at(16).cast::<u64>() }, 0xC006);
        assert_eq!(unsafe { *high_at(17).cast::<u64>() }, 0xC007);

        // `>= 4 GiB` 重复 scatter 映射相同多页段命中跳过并归零清理。
        let same_before = MAP_SAME.load(Ordering::Relaxed);
        assert_eq!(XMemMapPhysicalPagesScatter(span_addrs.as_ptr(), 14, pages[0..14].as_ptr()), 1);
        if map_same_skip() {
            assert!(MAP_SAME.load(Ordering::Relaxed) >= same_before + 14);
        }
        let all_high: Vec<*mut c_void> = (0..18).map(high_at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(all_high.as_ptr(), 18, std::ptr::null()), 1);
        assert!(physical().views.range(high..high + 18 * PAGE).next().is_none());
        assert_eq!(sec.active_views.load(Ordering::Relaxed), 0);

        assert_eq!(XMemFreePhysicalPages(20, pages.as_ptr()), 1);
    }
}

/// The space below 4 GiB, which the title's 32-bit memory (`XMemVirtualAlloc`
/// with the 32-bit address flag) has to fit in.
const FOUR_GIB: usize = 1 << 32;

/// Guards over the space below 4 GiB. Windows places allocations bottom up,
/// so the host's own memory (the driver's, heaps, the shader and pipeline
/// caches read at startup) filled it first: with a large pipeline cache only
/// 22 MB was left, in pieces, when a title asked for a 185 MB
/// 32-bit placeholder at startup, the request was refused
/// (`ERROR_NOT_ENOUGH_MEMORY`) and the title stopped at an assertion. The
/// debug layer's memory did the same. So the free space below 4 GiB is
/// reserved at startup, past [`low_guards::SLACK`] left for the host, and a
/// 32-bit request that finds no room releases guards and tries again.
pub mod low_guards {
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    use super::FOUR_GIB;

    /// Free space left to the host below 4 GiB (the lowest free space).
    pub(crate) const SLACK: usize = 256 << 20;
    /// The allocation granularity of Windows.
    const GRANULE: usize = 64 << 10;

    /// The guards, `(base, bytes)`.
    static GUARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn guards() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        GUARDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The free runs in `[from, to)`, granule-aligned.
    fn free_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut at = from.max(GRANULE);
        while at < to {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let base = m.BaseAddress as usize;
            let end = (base + m.RegionSize).min(to);
            if m.State == MEM_FREE {
                let (start, end) = (
                    base.max(from).next_multiple_of(GRANULE),
                    end & !(GRANULE - 1),
                );
                if end > start {
                    runs.push((start, end - start));
                }
            }
            at = base + m.RegionSize;
        }
        runs
    }

    /// Reserves `[base, base + bytes)` as a guard; false if something took it.
    fn guard(base: usize, bytes: usize) -> bool {
        // SAFETY: a reservation of free address space; nothing refers to it.
        let at = unsafe { VirtualAlloc(base as *const _, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        at as usize == base
    }

    /// Reserves the free space below 4 GiB but the lowest [`SLACK`]. Call
    /// once, before the host allocates much (the GPU device, the caches).
    pub fn install() {
        let mut guards = guards();
        let mut slack = SLACK;
        for (mut base, mut bytes) in free_runs(0, FOUR_GIB) {
            let left = slack.min(bytes);
            (base, bytes, slack) = (base + left, bytes - left, slack - left);
            if bytes > 0 && guard(base, bytes) {
                guards.push((base, bytes));
            }
        }
        let total: usize = guards.iter().map(|g| g.1).sum();
        tracing::info!(
            guards = guards.len(),
            mb = total >> 20,
            "space below 4 GiB kept for the title"
        );
    }

    /// Try the smallest fitting guards first, then try smaller guards in
    /// descending size order. A replacement guard cannot be retried here.
    pub(crate) fn retry(
        bytes: usize,
        mut allocate: impl FnMut() -> *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

        // Preserve the allocation error across address queries and reservations.
        // SAFETY: reads this thread's last-error value.
        let mut error = unsafe { GetLastError() };
        let mut guards = guards();
        let mut candidates = guards.clone();
        candidates.sort_unstable_by_key(|&(_, size)| {
            let fits = size >= bytes;
            (!fits, if fits { size } else { usize::MAX - size })
        });
        for (base, size) in candidates {
            // SAFETY: our own reservation, with no allocations inside it.
            if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } == 0 {
                continue;
            }
            guards.retain(|&(b, _)| b != base);
            let at = allocate();
            // SAFETY: reads this thread's last-error value.
            error = unsafe { GetLastError() };
            for (start, len) in free_runs(base, base + size) {
                if guard(start, len) {
                    guards.push((start, len));
                }
            }
            if !at.is_null() {
                return at;
            }
        }
        // SAFETY: sets this thread's last-error value.
        unsafe { SetLastError(error) };
        std::ptr::null_mut()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static TEST: Mutex<()> = Mutex::new(());

        #[test]
        fn a_refused_retry_leaves_the_guards_in_place() {
            let _one = TEST.lock().unwrap();
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!hole.is_null());
            let first = hole as usize;
            // SAFETY: ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
            assert!(guard(first, 4 * GRANULE));
            guards().push((first, 4 * GRANULE));
            let mut attempts = 0;
            let result = retry(4 * GRANULE, || {
                attempts += 1;
                std::ptr::null_mut()
            });
            assert!(result.is_null());
            assert_eq!(attempts, 1);
            assert!(guards().contains(&(first, 4 * GRANULE)));
            guards().retain(|&(base, _)| base != first);
            // SAFETY: the guard the retry put back, ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
        }

        /// A released guard is guarded again around what took part of it.
        #[test]
        fn a_released_guard_is_guarded_again_around_what_took_it() {
            let _one = TEST.lock().unwrap();
            // A known hole of four granules: reserved, then freed.
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
                    as usize;
            assert_ne!(hole, 0);
            // SAFETY: ours.
            unsafe { VirtualFree(hole as *mut _, 0, MEM_RELEASE) };
            assert!(guard(hole, 4 * GRANULE));
            guards().push((hole, 4 * GRANULE));
            let taken = retry(GRANULE, || {
                // SAFETY: a reservation of the first granule at a known address.
                unsafe { VirtualAlloc(hole as *const _, GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
            }) as usize;
            assert_eq!(taken, hole);
            assert!(guards().contains(&(hole + GRANULE, 3 * GRANULE)));
            guards().retain(|&(b, _)| b != hole + GRANULE);
            // SAFETY: ours.
            unsafe {
                VirtualFree(taken as *mut _, 0, MEM_RELEASE);
                VirtualFree((hole + GRANULE) as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
