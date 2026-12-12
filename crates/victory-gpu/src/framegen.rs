//! AMD FidelityFX frame generation for frames the title upscales
//! (`VICTORY_FIDELITYFX_FRAMEGEN=1` beside `VICTORY_FIDELITYFX_DIR`). The
//! title asks for no frame generation; the inputs are its upscale's: at each
//! host upscale (`external::record` through the HLE FidelityFX module) the
//! depth and motion vectors and the frame's constants are kept, and those of
//! the last submitted list feed the next present.
//!
//! By default the presenter's swap chain is AMD's frame generation proxy
//! (`amd_fidelityfx_framegeneration_dx12.dll`), which inserts the generated
//! frames. With `VICTORY_FIDELITYFX_FRAMEGEN_DIRECT=1` ([`direct`]), frame
//! generation dispatches directly on our own command queue without a proxy
//! swap chain, compositing the UI plane over both real and generated frames.
//!
//! Mode 1 uses the analytical 3.x provider. Experimental mode 4 supplies the
//! title's world-space camera from its velocity pass when it matches the
//! current upscale.
//!
//! HUD-less colour on the proxy path (`VICTORY_FRAMEGEN_HUDLESS`, on by
//! default): copies the title's base scene plane (before two-plane UI
//! compositing and the F3 overlay) into a small ring of RGBA8 textures and
//! passes it to FSR's `Configure.hudless` so subtitles, HUD, and F3 stats are
//! extracted cleanly without interpolation ghosting.

use std::ffi::{CStr, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandQueue, ID3D12Device, ID3D12QueryHeap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::resource::HostTexture;

pub(crate) mod camera;
mod slot;
pub(crate) use slot::Trigger;

const DLL: &str = "amd_fidelityfx_framegeneration_dx12.dll";
const OK: u32 = 0;
const RUNTIME_ERROR: u32 = 3;

// FidelityFX SDK v2.4.0: ffx_api.h, ffx_framegeneration.h,
// ffx_api_dx12.h, and dx12/ffx_api_framegeneration_dx12.h.
const BACKEND_DX12: u64 = 2;
const GET_VERSIONS: u64 = 4;
const OVERRIDE_VERSION: u64 = 5;
const PROVIDER_VERSION: u64 = 6;
const CREATE: u64 = 0x20001;
const CONFIGURE: u64 = 0x20002;
const DISPATCH: u64 = 0x20003;
const PREPARE: u64 = 0x2000c;
const VERSION: u64 = 0x2000e;
const SWAPCHAIN_CREATE: u64 = 0x30006;
const SWAPCHAIN_WAIT: u64 = 0x30007;
const SWAPCHAIN_VERSION: u64 = 0x3000b;
const TEXTURE_2D: u32 = 2;
const RGBA8_UNORM: u32 = 10;
/// Display-resolution motion vectors, motion-vector jitter cancellation,
/// inverted depth, and infinite depth. The upscale HDR flag is separate.
const MOTION_DEPTH_FLAGS: u32 = 0b11110;
const NO_SWAPCHAIN_CONTEXT_NOTIFY: u32 = 1 << 3;
const DEBUG_PACING_LINES: u32 = 1 << 4;
/// Tear lines, reset indicators, debug view and pacing lines.
const DEBUG_FLAGS: u32 = 0b111 | DEBUG_PACING_LINES;
const FFX_USAGE_UAV: u32 = 1 << 1;
/// The FidelityFX resource state of compute/pixel reads, and the host's.
const FFX_COMPUTE_READ: u32 = 1 << 2;
const FFX_PIXEL_READ: u32 = 1 << 3;
const HOST_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

#[repr(C)]
struct Header {
    kind: u64,
    next: *mut Header,
}

fn header(kind: u64) -> Header {
    Header { kind, next: null_mut() }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}

#[repr(C)]
struct BackendDx12 {
    header: Header,
    device: *mut c_void,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
struct Versions {
    header: Header,
    effect: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const std::ffi::c_char,
}

#[repr(C)]
struct ProviderOverride {
    header: Header,
    id: u64,
}

#[repr(C)]
struct SwapchainDesc {
    header: Header,
    output: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen_desc: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

#[repr(C)]
struct Create {
    header: Header,
    flags: u32,
    display: [u32; 2],
    max_render: [u32; 2],
    format: u32,
}

type Callback = unsafe extern "C" fn(*mut Generate, *mut c_void) -> u32;

#[repr(C)]
struct Configure {
    header: Header,
    swapchain: *mut c_void,
    present_callback: *const c_void,
    present_user: *mut c_void,
    generate_callback: Option<Callback>,
    generate_user: *mut c_void,
    enabled: bool,
    allow_async: bool,
    hudless: Resource,
    flags: u32,
    only_generated: bool,
    rect: [i32; 4],
    id: u64,
}

#[repr(C)]
struct Prepare {
    header: Header,
    id: u64,
    flags: u32,
    list: *mut c_void,
    render: [u32; 2],
    jitter: [f32; 2],
    scale: [f32; 2],
    time_ms: f32,
    reset: bool,
    camera: [f32; 4],
    depth: Resource,
    motion: Resource,
    camera_position: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_forward: [f32; 3],
}

#[repr(C)]
struct Generate {
    header: Header,
    list: *mut c_void,
    color: Resource,
    output: [Resource; 4],
    count: u32,
    reset: bool,
    transfer: u32,
    luminance: [f32; 2],
    rect: [i32; 4],
    id: u64,
}

#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const std::ffi::c_char,
}

const _: () = {
    use std::mem::offset_of;

    // These x64 offsets catch reordered fields even when the size is unchanged.
    assert!(size_of::<Resource>() == 48);
    assert!(offset_of!(Resource, description) == 8);
    assert!(offset_of!(Resource, state) == 40);
    assert!(size_of::<Versions>() == 56);
    assert!(offset_of!(Versions, count) == 32);
    assert!(offset_of!(Versions, ids) == 40);
    assert!(offset_of!(Versions, names) == 48);
    assert!(size_of::<ProviderOverride>() == 24);
    assert!(offset_of!(ProviderOverride, id) == 16);
    assert!(size_of::<SwapchainDesc>() == 64);
    assert!(offset_of!(SwapchainDesc, output) == 16);
    assert!(offset_of!(SwapchainDesc, desc) == 32);
    assert!(offset_of!(SwapchainDesc, queue) == 56);
    assert!(size_of::<Create>() == 40);
    assert!(offset_of!(Create, display) == 20);
    assert!(offset_of!(Create, max_render) == 28);
    assert!(size_of::<Configure>() == 144);
    assert!(offset_of!(Configure, generate_callback) == 40);
    assert!(offset_of!(Configure, generate_user) == 48);
    assert!(offset_of!(Configure, enabled) == 56);
    assert!(offset_of!(Configure, id) == 136);
    assert!(size_of::<Prepare>() == 232);
    assert!(offset_of!(Prepare, render) == 40);
    assert!(offset_of!(Prepare, jitter) == 48);
    assert!(offset_of!(Prepare, scale) == 56);
    assert!(offset_of!(Prepare, depth) == 88);
    assert!(offset_of!(Prepare, motion) == 136);
    assert!(offset_of!(Generate, color) == 24);
    assert!(offset_of!(Generate, output) == 72);
    assert!(offset_of!(Generate, count) == 264);
    assert!(offset_of!(Generate, reset) == 268);
    assert!(offset_of!(Generate, transfer) == 272);
    assert!(offset_of!(Generate, luminance) == 276);
    assert!(offset_of!(Generate, rect) == 284);
    assert!(offset_of!(Generate, id) == 304);
    assert!(size_of::<Generate>() == 312);
};

type CreateFn = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
type DestroyFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
type CallFn = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;

struct Api {
    create: CreateFn,
    destroy: DestroyFn,
    configure: CallFn,
    query: CallFn,
    dispatch: CallFn,
    legacy_providers: Option<Providers>,
}

#[derive(Clone, Copy)]
struct Providers {
    generator: u64,
    swapchain: u64,
}

static API: OnceLock<Api> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether frame generation is actively doubling frames on the presenter right now.
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Frames generated in all, for the F3 overlay.
static TOTAL_GENERATED: AtomicU64 = AtomicU64::new(0);

/// For the F3 overlay: (frame generation version while it is doubling frames, 0 when not;
/// frames generated in all).
pub(crate) fn hud_status() -> (u8, u64) {
    let version = if ml_enabled() { 4 } else { 3 };
    (if active() { version } else { 0 }, TOTAL_GENERATED.load(Ordering::Relaxed))
}

/// For the F3 overlay: the frame generation loaded (3 analytical, 4 ML), 0
/// when none is.
pub(crate) fn loaded_version() -> u8 {
    match api() {
        Some(api) if api.legacy_providers.is_none() => 4,
        Some(_) => 3,
        None => 0,
    }
}

/// 是否开启无代理交换链直出帧生成（仅精确匹配 `"1"` 时生效）。
fn direct_switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_FIDELITYFX_FRAMEGEN_DIRECT").is_some_and(|v| v == "1")
    })
}

/// 直出帧生成当前是否启用（DLL 已加载且显式开启直出开关）。
pub(crate) fn direct() -> bool {
    API.get().is_some() && direct_switch()
}

/// A provider for an effect. A null device enumerates the SDK's built-in
/// providers. The actual DX12 device also exposes its driver providers.
fn find_provider(query: CallFn, effect: u64, device: *mut c_void, version: &[u8]) -> Option<u64> {
    let mut count = 0;
    let mut versions = Versions {
        header: header(GET_VERSIONS),
        effect,
        device,
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a null context requests version enumeration. The descriptor
    // and its count remain live for both calls.
    if unsafe { query(null_mut(), &mut versions.header) } != OK || !(1..=64).contains(&count) {
        return None;
    }
    let mut ids = vec![0; count as usize];
    let mut names = vec![null(); count as usize];
    versions.ids = ids.as_mut_ptr();
    versions.names = names.as_mut_ptr();
    // SAFETY: both arrays have the capacity in the count slot.
    if unsafe { query(null_mut(), &mut versions.header) } != OK {
        return None;
    }
    ids.into_iter().zip(names).take(count as usize).find_map(|(id, name)| {
        if id == 0 || name.is_null() {
            return None;
        }
        // SAFETY: the API returns static NUL-terminated version names.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        let matches = if version.ends_with(b".") { name.starts_with(version) } else { name == version };
        matches.then_some(id)
    })
}

/// Loads AMD's frame generation from `dir` (the FidelityFX SDK's
/// `signedbin`, as for the upscaler); its presence turns frame generation
/// on. The DLL's version, or why it did not load.
pub(crate) fn load(dir: &Path, ml: bool) -> Result<String, String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let path = std::path::absolute(dir.join(DLL)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {DLL} there"));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a NUL-terminated path; its own folder and System32 only.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{DLL} did not load ({})", std::io::Error::last_os_error()));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{DLL} has no {}", name.to_string_lossy()))
    };
    // SAFETY: the API's query export, with its signature.
    let query = unsafe { std::mem::transmute::<*const c_void, CallFn>(find(c"ffxQuery")?) };
    let legacy_providers = if ml {
        // ML frame generation is the driver's, for some GPUs only (RX 9000): the DLL loads on
        // any, and without this check an RX 7000 found out only when the swap chain was made,
        // then ran with frame generation waiting for good. Refused here, the caller falls back
        // to Frame Generation 3.
        let device = crate::host::host().map(|h| h.device.as_raw()).unwrap_or(null_mut());
        let needs_proxy = !direct_switch();
        if device.is_null()
            || find_provider(query, CREATE, device, b"4.0.2").is_none()
            || (needs_proxy && find_provider(query, SWAPCHAIN_CREATE, device, b"4.0.0").is_none())
        {
            return Err("the GPU's driver does not offer ML frame generation (4.0.2 generator, 4.0.0 proxy)".into());
        }
        None
    } else {
        Some(Providers {
            generator: find_provider(query, CREATE, null_mut(), b"3.")
                .ok_or("no built-in Frame Generation 3 provider")?,
            swapchain: find_provider(query, SWAPCHAIN_CREATE, null_mut(), b"3.")
                .ok_or("no built-in Frame Generation 3 swap chain provider")?,
        })
    };
    // SAFETY: the API's exports, with their signatures.
    let api = unsafe {
        Api {
            create: std::mem::transmute::<*const c_void, CreateFn>(find(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, DestroyFn>(find(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const c_void, CallFn>(find(c"ffxConfigure")?),
            query,
            dispatch: std::mem::transmute::<*const c_void, CallFn>(find(c"ffxDispatch")?),
            legacy_providers,
        }
    };
    let _ = API.set(api);
    Ok(path.display().to_string())
}

fn api() -> Option<&'static Api> {
    API.get()
}

/// Whether frame generation is on (its DLL loaded).
pub(crate) fn enabled() -> bool {
    API.get().is_some()
}

pub(crate) fn ml_enabled() -> bool {
    api().is_some_and(|api| api.legacy_providers.is_none())
}

static DIRECT_WARNED: AtomicBool = AtomicBool::new(false);
static DIRECT_CONFIGURED: AtomicBool = AtomicBool::new(false);
static DIRECT_REFUSED: AtomicBool = AtomicBool::new(false);

const REAL: usize = 0;
const GEN: usize = 1;
const PRESENT_US: usize = 2;
const PRESENT_MAX_US: usize = 3;
const PLAIN: usize = 4;
const RESETS: usize = 5;
const TIMED: usize = 6;
const MARK_US: usize = 7;
const MARKS: usize = 5;
static DIRECT_STATS: [AtomicU64; MARK_US + MARKS - 1] =
    [const { AtomicU64::new(0) }; MARK_US + MARKS - 1];

/// A present of the direct path: `generated` or real, `us` inside `Present`.
pub(crate) fn direct_presented(generated: bool, us: u64) {
    DIRECT_STATS[if generated { GEN } else { REAL }].fetch_add(1, Ordering::Relaxed);
    DIRECT_STATS[PRESENT_US].fetch_add(us, Ordering::Relaxed);
    DIRECT_STATS[PRESENT_MAX_US].fetch_max(us, Ordering::Relaxed);
}

/// A real frame the direct path showed without generating one before it.
pub(crate) fn direct_plain() {
    DIRECT_STATS[PLAIN].fetch_add(1, Ordering::Relaxed);
    direct_broken();
}

pub(crate) fn direct_broken() {
    slotting().broken();
}

/// Lists the title's submissions were made of so far.
static UNITS: AtomicU64 = AtomicU64::new(0);
/// The unit count at which the deferred real present is due.
static DUE: AtomicU64 = AtomicU64::new(u64::MAX);
/// The lowest submission number whose landing the slot waits for.
static WATCH: AtomicU64 = AtomicU64::new(u64::MAX);
/// 挂起真帧的无锁超期截止时刻（相对进程单调基准的毫秒数，`u64::MAX` 表示无挂起）。
static OVERDUE_MS: AtomicU64 = AtomicU64::new(u64::MAX);
/// 挂起真帧的目标半周期截止时刻（相对进程单调基准的毫秒数，`u64::MAX` 表示无挂起），
/// 供 `queue/behind` 合批截断无锁读取。
static HALF_DUE_MS: AtomicU64 = AtomicU64::new(u64::MAX);
static DEFERRED: AtomicBool = AtomicBool::new(false);

/// 合批截断提前量（毫秒）：距目标半周期释放点不超过该窗口时不再吞并后续提交，避免跨周期阻塞放行。
const JOIN_CUTOFF_LEAD_MS: u64 = 4;

fn mono_ms(at: Instant) -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    at.saturating_duration_since(origin).as_millis() as u64
}

fn sync_overdue(slot: &slot::Slot) {
    let deadline = slot.overdue_deadline().map_or(u64::MAX, mono_ms);
    OVERDUE_MS.store(deadline, Ordering::Relaxed);
    let half = slot.half_deadline().map_or(u64::MAX, mono_ms);
    HALF_DUE_MS.store(half, Ordering::Relaxed);
}

#[inline]
fn join_cutoff_reached(
    units_done: u64,
    due_units: u64,
    current_units: usize,
    now_ms: u64,
    half_due_ms: u64,
) -> bool {
    if due_units != u64::MAX && units_done.saturating_add(current_units as u64) >= due_units {
        return true;
    }
    half_due_ms != u64::MAX && now_ms.saturating_add(JOIN_CUTOFF_LEAD_MS) >= half_due_ms
}

#[inline]
fn join_step_overshoots(
    units_done: u64,
    due_units: u64,
    current_units: usize,
    next_units: usize,
    now_ms: u64,
    half_due_ms: u64,
) -> bool {
    if join_cutoff_reached(units_done, due_units, current_units, now_ms, half_due_ms) {
        return true;
    }
    if due_units != u64::MAX {
        let remaining = due_units.saturating_sub(units_done);
        let cur = current_units as u64;
        let merged = cur.saturating_add(next_units as u64);
        if merged > remaining {
            let cur_err = remaining.saturating_sub(cur);
            let overshoot = merged - remaining;
            if overshoot > cur_err {
                return true;
            }
        }
    }
    false
}

/// 无锁判定当前挂起真实帧是否已临近半周期释放点或 `current_units` 已覆盖 `DUE` 门槛，
/// 若为真则由 `queue/behind` 提前结束 `take_along` 合批。
pub(crate) fn join_budget_exhausted(current_units: usize) -> bool {
    if !DEFERRED.load(Ordering::Acquire) {
        return false;
    }
    let due_units = DUE.load(Ordering::Relaxed);
    let units_done = UNITS.load(Ordering::Relaxed);
    let half_due_ms = HALF_DUE_MS.load(Ordering::Relaxed);
    let now_ms = if half_due_ms != u64::MAX {
        mono_ms(Instant::now())
    } else {
        0
    };
    join_cutoff_reached(units_done, due_units, current_units, now_ms, half_due_ms)
}

/// 无锁判定继续合并 `next_units` 张列表是否会明显跨过 `DUE` 门槛或半周期截止线。
pub(crate) fn join_would_overshoot(current_units: usize, next_units: usize) -> bool {
    if !DEFERRED.load(Ordering::Acquire) {
        return false;
    }
    let due_units = DUE.load(Ordering::Relaxed);
    let units_done = UNITS.load(Ordering::Relaxed);
    let half_due_ms = HALF_DUE_MS.load(Ordering::Relaxed);
    let now_ms = if half_due_ms != u64::MAX {
        mono_ms(Instant::now())
    } else {
        0
    };
    join_step_overshoots(
        units_done,
        due_units,
        current_units,
        next_units,
        now_ms,
        half_due_ms,
    )
}

fn slotting() -> std::sync::MutexGuard<'static, slot::Slot> {
    static SLOT: Mutex<slot::Slot> = Mutex::new(slot::Slot::new());
    SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn after_submit(units: usize) {
    let n = UNITS.fetch_add(units as u64, Ordering::Relaxed) + units as u64;
    if n >= DUE.load(Ordering::Relaxed) {
        if let Some(host) = crate::host::host() {
            host.present_deferred(Trigger::Units);
        }
        return;
    }
    if DEFERRED.load(Ordering::Acquire) {
        let due_ms = OVERDUE_MS.load(Ordering::Relaxed);
        if due_ms != u64::MAX {
            let now = Instant::now();
            if mono_ms(now) >= due_ms {
                let (started, finished) = crate::host::submissions();
                if slotting().idle_due(now, finished >= started)
                    && let Some(host) = crate::host::host()
                {
                    host.present_deferred(Trigger::Idle);
                }
            }
        }
    }
}

/// Whether a real frame is still deferred.
pub(crate) fn idle() -> bool {
    if !DEFERRED.load(Ordering::Relaxed) {
        return false;
    }
    let (started, finished) = crate::host::submissions();
    let due = slotting().idle_due(Instant::now(), finished >= started);
    if due && let Some(host) = crate::host::host() {
        host.present_deferred(Trigger::Idle);
    }
    DEFERRED.load(Ordering::Relaxed)
}

/// Submissions up to `number` landed at `at`; called after `FINISHED` holds it.
pub(crate) fn landed(number: u64, at: Instant) {
    // Pairs with the fence in `watch`: either we see its WATCH or it sees our FINISHED.
    std::sync::atomic::fence(Ordering::SeqCst);
    if number < WATCH.load(Ordering::Relaxed) {
        return;
    }
    let mut slot = slotting();
    slot.landed(number, at);
    WATCH.store(slot.watching(), Ordering::Relaxed);
    sync_overdue(&slot);
}

fn watch(slot: &mut slot::Slot, now: Instant) {
    WATCH.store(slot.watching(), Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::SeqCst);
    let (_, finished) = crate::host::submissions();
    if finished >= slot.watching() {
        slot.landed(finished, now);
        WATCH.store(slot.watching(), Ordering::Relaxed);
    }
}

/// The present list `fg` was sent, its generated frame presented and its real frame deferred.
pub(crate) fn deferred(fg: u64) {
    let mut slot = slotting();
    let now = Instant::now();
    let due = slot.sent(fg, UNITS.load(Ordering::Relaxed), now);
    watch(&mut slot, now);
    sync_overdue(&slot);
    DUE.store(due, Ordering::Relaxed);
    DEFERRED.store(true, Ordering::Release);
}

/// The deferred real frame was presented by `trigger`.
pub(crate) fn deferred_presented(trigger: Trigger) {
    DUE.store(u64::MAX, Ordering::Relaxed);
    OVERDUE_MS.store(u64::MAX, Ordering::Relaxed);
    HALF_DUE_MS.store(u64::MAX, Ordering::Relaxed);
    DEFERRED.store(false, Ordering::Release);
    let (started, finished) = crate::host::submissions();
    let mut slot = slotting();
    let now = Instant::now();
    slot.presented(trigger, now, started, finished);
    watch(&mut slot, now);
    sync_overdue(&slot);
}

/// Drops the upscale's inputs no present will take, so the next ones do not count as replacing them.
pub(crate) fn discard_inputs() {
    drop(take_inputs());
}

fn two(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The `fg_direct` stats line over the last `seconds`.
pub(crate) fn direct_line(seconds: f64) {
    if !direct() || seconds <= 0.0 {
        return;
    }
    let take = |i: usize| DIRECT_STATS[i].swap(0, Ordering::Relaxed);
    let [
        real,
        generated,
        present_us,
        present_max_us,
        plain,
        resets,
        timed,
    ] = [REAL, GEN, PRESENT_US, PRESENT_MAX_US, PLAIN, RESETS, TIMED].map(take);
    let [prepare, inputs, interp, compose] =
        [0, 1, 2, 3].map(|i| take(MARK_US + i) as f64 / 1e3 / timed.max(1) as f64);
    let presents = (real + generated).max(1) as f64;
    let slotted = slotting().take_stats();
    let frames = slotted.frames.max(1) as f64;
    let gaps = slotted.gaps.max(1) as f64;
    let next_gaps = slotted.next_gaps.max(1) as f64;
    tracing::info!(
        target: "stats",
        real = two(real as f64 / seconds),
        gen = two(generated as f64 / seconds),
        without_gen = two(plain as f64 / seconds),
        resets,
        present_ms = two(present_us as f64 / 1e3 / presents),
        present_max_ms = two(present_max_us as f64 / 1e3),
        fg_prepare_ms = two(prepare),
        fg_inputs_ms = two(inputs),
        fg_interp_ms = two(interp),
        fg_compose_ms = two(compose),
        timed,
        slot_units = slotted.units,
        slot_title = slotted.title,
        slot_idle = slotted.idle,
        slot_flush = slotted.flush,
        f = two(slotted.f_sum / frames),
        w = two(slotted.w_sum as f64 / frames),
        gap_ms = two(slotted.gap_ms_sum / gaps),
        gap_max_ms = two(slotted.gap_max_ms),
        next_gap_ms = two(slotted.next_gap_ms_sum / next_gaps),
        next_gap_max_ms = two(slotted.next_gap_max_ms),
        half_ms = two(slotted.half_ms_sum / gaps),
        "fg_direct"
    );
}

/// What frame generation needs of an upscaled frame (see
/// `external::FrameInputs`), with the host copies of its depth and motion
/// vectors, which it holds.
#[derive(Clone)]
pub(crate) struct Inputs {
    pub(crate) depth: Arc<HostTexture>,
    pub(crate) motion: Arc<HostTexture>,
    pub(crate) frame: crate::external::FrameInputs,
    pub(crate) pose: Option<camera::Pose>,
}

// SAFETY: D3D12 resources are free-threaded; the rest is plain data.
unsafe impl Send for Inputs {}
// SAFETY: as above.
unsafe impl Sync for Inputs {}

static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);
static REPLACED: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_FIDELITYFX_FRAMEGEN_DEBUG`; NO_SWAPCHAIN_CONTEXT_NOTIFY is masked out
/// as it would break the proxy swap chain.
fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        std::env::var("VICTORY_FIDELITYFX_FRAMEGEN_DEBUG")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
            & DEBUG_FLAGS
    })
}

/// At an upscale recorded into `list`: its inputs feed the next present
/// once the list is submitted (the present runs after it on the queue).
pub(crate) fn record(list: &HostList, inputs: Inputs) {
    list.defer_host(move || {
        let mut submitted = inputs.clone();
        if ml_enabled() {
            submitted.pose = camera::take_matching(submitted.frame.render, submitted.frame.jitter);
        }
        let replaced = SUBMITTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(submitted)
            .is_some();
        if replaced {
            let n = REPLACED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(n, "FidelityFX frame generation: an upscale's inputs replaced before a present took them");
            }
        }
    });
}

fn take_inputs() -> Option<Inputs> {
    SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

struct Context {
    api: &'static Api,
    handle: *mut c_void,
}

// SAFETY: the presenter's mutex serializes every use, including the
// callbacks the proxy makes during Present.
unsafe impl Send for Context {}

impl Context {
    fn create(api: &'static Api, desc: &mut Header) -> Result<Self, u32> {
        let mut ctx = Self { api, handle: null_mut() };
        // SAFETY: the typed chain and the handle slot live through the call.
        let code = unsafe { (api.create)(&mut ctx.handle, desc, null()) };
        if code == OK && !ctx.handle.is_null() { Ok(ctx) } else { Err(code) }
    }

    fn configure(&self, desc: &mut Configure) -> u32 {
        // SAFETY: our context and the matching description.
        unsafe { (self.api.configure)(&mut { self.handle }, &mut desc.header) }
    }

    fn dispatch(&self, desc: &mut Header) -> u32 {
        // SAFETY: our context and the matching description.
        unsafe { (self.api.dispatch)(&mut { self.handle }, desc) }
    }

    fn provider(&self) -> String {
        let mut q = ProviderVersion { header: header(PROVIDER_VERSION), id: 0, name: null() };
        // SAFETY: a provider query on our context.
        let code = unsafe { (self.api.query)(&mut { self.handle }, &mut q.header) };
        if code != OK || q.name.is_null() {
            return String::new();
        }
        // SAFETY: a NUL-terminated name the DLL keeps.
        unsafe { CStr::from_ptr(q.name) }.to_string_lossy().into_owned()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: owned, and no present is in flight when it is released.
        unsafe { (self.api.destroy)(&mut self.handle, null()) };
    }
}

struct Generator {
    context: Context,
    generated: AtomicU64,
    error: AtomicU32,
}

impl Generator {
    fn fail(&self, code: u32) {
        let _ = self
            .error
            .compare_exchange(OK, code, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// The proxy's call during Present: generate the frames.
unsafe extern "C" fn generate(desc: *mut Generate, user: *mut c_void) -> u32 {
    // SAFETY: the configured callback gets our boxed generator and a live
    // dispatch description the SDK owns.
    let g = unsafe { &*user.cast::<Generator>() };
    let failed = g.error.load(Ordering::Acquire);
    if failed != OK {
        return failed;
    }
    // SAFETY: as above.
    let code = unsafe { (g.context.api.dispatch)(&mut { g.context.handle }, desc.cast()) };
    if code == OK {
        // SAFETY: the description is live for this call; the SDK may update
        // the generated-frame count in it.
        let count = unsafe { std::ptr::addr_of!((*desc).count).read() };
        g.generated.fetch_add(u64::from(count), Ordering::Relaxed);
        TOTAL_GENERATED.fetch_add(u64::from(count), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GeneratedFrames, u64::from(count));
    } else {
        g.fail(code);
    }
    code
}

/// Whether HUD-less scene capture is passed to FidelityFX Frame Generation
/// (`VICTORY_FRAMEGEN_HUDLESS=0` disables it for A/B comparison).
fn hudless_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRAMEGEN_HUDLESS").is_none_or(|v| v != "0"))
}

/// Number of dedicated HUD-less ring slots (covers triple-buffered in-flight presents).
const HUDLESS_SLOTS: usize = 3;

pub(crate) const DIRECT_BUFFERS: u32 = 3;

fn direct_failure(code: u32, what: &str) {
    if DIRECT_WARNED.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            code,
            what,
            "FidelityFX frame generation (direct): failed again"
        );
    } else {
        tracing::warn!(
            code,
            what,
            "FidelityFX frame generation (direct): failed; real frames only, a new generator every 2 s"
        );
    }
}

pub(crate) struct Direct {
    /// Set by a prepare until its dispatch takes it.
    pending: Option<(u64, bool)>,
    scene: Option<ID3D12Resource>,
    generated: Option<ID3D12Resource>,
    real: Option<ID3D12Resource>,
    cleared: Option<[u32; 4]>,
    marks: Vec<Option<Marks>>,
    us_per_tick: f64,
}

/// S (the real frame the generator reads), G (generated) and R (real frame with
/// the interface, copied to the back buffer at its present).
pub(crate) struct DirectTextures {
    pub(crate) scene: ID3D12Resource,
    pub(crate) generated: ID3D12Resource,
    pub(crate) real: ID3D12Resource,
}

/// R's state between lists: only copies read it.
pub(crate) const REAL_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;

fn display_texture(
    host: &crate::host::Host,
    display: [u32; 2],
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
    what: &str,
) -> Option<ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation on our device.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(display[0]),
                Height: display[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
            },
            state,
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, what, "FidelityFX frame generation: no texture");
        return None;
    }
    texture
}

struct Marks {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    resolved: bool,
}

/// Frame generation for one presenter: either the proxy swap chain's context or
/// the direct path's resources, plus the generator for the current sizes.
pub(crate) struct Presentation {
    api: &'static Api,
    generator_provider: u64,
    // `generator` 必须在 `proxy` 之前析构，避免销毁代理上下文时生成器仍持有引用。
    generator: Option<Box<Generator>>,
    /// `None` on the direct path.
    proxy: Option<Context>,
    direct: Option<Direct>,
    key: Option<([u32; 2], [u32; 2], u32)>,
    armed: bool,
    next_id: u64,
    continuous: u64,
    last_frame: u64,
    base_presents: u32,
    logged: bool,
    last_logged_gen: u64,
    first_gen_at: Option<Instant>,
    held: Option<Inputs>,
    ui_texture: Option<ID3D12Resource>,
    retry_after: Option<Instant>,
    missing_camera_warning: camera::MissingCameraWarning,
    hudless_ring: Vec<(ID3D12Resource, D3D12_RESOURCE_STATES)>,
    hudless_size: [u32; 2],
    hudless_slot: usize,
    hudless_disabled: bool,
}

impl Drop for Presentation {
    fn drop(&mut self) {
        // 先销毁生成器，再销毁代理上下文，最后延迟退休全部 GPU 资源防止飞行中销毁。
        self.generator = None;
        self.proxy = None;
        if let Some(d) = self.direct.take() {
            if let Some(tex) = d.scene {
                crate::host::retire_resource(tex);
            }
            if let Some(tex) = d.generated {
                crate::host::retire_resource(tex);
            }
            if let Some(tex) = d.real {
                crate::host::retire_resource(tex);
            }
            for slot in d.marks.into_iter().flatten() {
                crate::host::retire_resource(slot.buffer);
                crate::host::retire(slot.heap);
            }
        }
        if let Some(tex) = self.ui_texture.take() {
            crate::host::retire_resource(tex);
        }
        for (tex, _) in self.hudless_ring.drain(..) {
            crate::host::retire_resource(tex);
        }
    }
}

impl Presentation {
    /// The proxy swap chain for `hwnd` and its frame generation, in place
    /// of the plain one; `None` when off, for another format, or if the
    /// proxy is refused (the presenter makes a plain one).
    pub(crate) fn create(
        factory: &IDXGIFactory2,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        hwnd: HWND,
        desc: &DXGI_SWAP_CHAIN_DESC1,
    ) -> Option<(IDXGISwapChain3, Self)> {
        let api = api()?;
        if desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM {
            tracing::warn!(format = desc.Format.0, "FidelityFX frame generation: only an RGBA8 swap chain; presenting without it");
            return None;
        }
        let providers = if let Some(legacy) = api.legacy_providers {
            legacy
        } else {
            let (Some(generator), Some(swapchain)) = (
                find_provider(api.query, CREATE, device.as_raw(), b"4.0.2"),
                find_provider(api.query, SWAPCHAIN_CREATE, device.as_raw(), b"4.0.0"),
            ) else {
                tracing::warn!("FidelityFX frame generation: the GPU did not offer the 4.0.2 generator and 4.0.0 proxy; off");
                return None;
            };
            Providers { generator, swapchain }
        };
        let mut version = Version { header: header(SWAPCHAIN_VERSION), version: 4 << 22 };
        let mut provider = ProviderOverride {
            header: Header { kind: OVERRIDE_VERSION, next: &mut version.header },
            id: providers.swapchain,
        };
        let mut output = null_mut();
        let mut args = SwapchainDesc {
            header: Header { kind: SWAPCHAIN_CREATE, next: &mut provider.header },
            output: &mut output,
            hwnd,
            desc,
            fullscreen_desc: null(),
            factory: factory.as_raw(),
            queue: queue.as_raw(),
        };
        let proxy = Context::create(api, &mut args.header)
            .inspect_err(|code| tracing::warn!(code, "FidelityFX frame generation: no proxy swap chain; presenting without it"))
            .ok()?;
        if output.is_null() {
            return None;
        }
        // SAFETY: the SDK returned an owned IDXGISwapChain4 reference.
        let swap_chain = unsafe { IDXGISwapChain4::from_raw(output) }.cast().ok()?;
        let proxy_provider = proxy.provider();
        if api.legacy_providers.is_none() && proxy_provider != "4.0.0" {
            tracing::warn!(provider = proxy_provider, "FidelityFX frame generation: unexpected ML proxy provider; off");
            return None;
        }
        tracing::info!(provider = proxy_provider, "FidelityFX frame generation: proxy swap chain");
        Some((
            swap_chain,
            Self {
                api,
                generator_provider: providers.generator,
                generator: None,
                proxy: Some(proxy),
                direct: None,
                key: None,
                armed: false,
                next_id: 0,
                continuous: 0,
                last_frame: 0,
                base_presents: 0,
                logged: false,
                last_logged_gen: 0,
                first_gen_at: None,
                held: None,
                ui_texture: None,
                retry_after: None,
                missing_camera_warning: camera::MissingCameraWarning::default(),
                hudless_ring: Vec::new(),
                hudless_size: [0, 0],
                hudless_slot: 0,
                hudless_disabled: false,
            },
        ))
    }

    /// 直出帧生成实例（不创建 FidelityFX 代理交换链，由主队列直接调度插帧与呈现）。
    pub(crate) fn direct(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        desc: &DXGI_SWAP_CHAIN_DESC1,
    ) -> Option<Self> {
        if !direct() {
            if direct_switch() {
                tracing::warn!(
                    "VICTORY_FIDELITYFX_FRAMEGEN_DIRECT=1 needs frame generation (VICTORY_FIDELITYFX_FRAMEGEN=1)"
                );
            }
            return None;
        }
        let api = api()?;
        if desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM {
            tracing::warn!(
                format = desc.Format.0,
                "FidelityFX frame generation (direct): only an RGBA8 swap chain; presenting without it"
            );
            return None;
        }
        let generator_provider = if let Some(legacy) = api.legacy_providers {
            legacy.generator
        } else {
            let Some(generator) = find_provider(api.query, CREATE, device.as_raw(), b"4.0.2") else {
                tracing::warn!("FidelityFX frame generation (direct): the GPU did not offer the 4.0.2 generator; off");
                return None;
            };
            generator
        };
        // SAFETY: a live queue.
        let frequency = unsafe { queue.GetTimestampFrequency() }.unwrap_or(0);
        if debug_flags() & DEBUG_PACING_LINES != 0 {
            tracing::warn!(
                "VICTORY_FIDELITYFX_FRAMEGEN_DEBUG: pacing lines (16) are drawn by the proxy only"
            );
        }
        Some(Self {
            api,
            generator_provider,
            generator: None,
            proxy: None,
            direct: Some(Direct {
                pending: None,
                scene: None,
                generated: None,
                real: None,
                cleared: None,
                marks: Vec::new(),
                us_per_tick: if frequency > 0 {
                    1e6 / frequency as f64
                } else {
                    0.0
                },
            }),
            key: None,
            armed: false,
            next_id: 0,
            continuous: 0,
            last_frame: 0,
            base_presents: 0,
            logged: false,
            last_logged_gen: 0,
            first_gen_at: None,
            held: None,
            ui_texture: None,
            retry_after: None,
            missing_camera_warning: camera::MissingCameraWarning::default(),
            hudless_ring: Vec::new(),
            hudless_size: [0, 0],
            hudless_slot: 0,
            hudless_disabled: false,
        })
    }

    /// Copies the HUD-less base scene `source` (clean of two-plane UI overlay
    /// and F3 HUD) into a dedicated ring texture in `NON_PIXEL_SHADER_RESOURCE`
    /// state so FSR 3.1.6 can extract UI cleanly without warping subtitles/HUD.
    pub(crate) fn capture_hudless(
        &mut self,
        device: &ID3D12Device,
        copy: &HostList,
        source: &ID3D12Resource,
        source_state: D3D12_RESOURCE_STATES,
        display: [u32; 2],
    ) -> Option<ID3D12Resource> {
        if self.hudless_disabled || !hudless_enabled() || display[0] == 0 || display[1] == 0 {
            return None;
        }
        // SAFETY: live source texture.
        let src_desc = unsafe { source.GetDesc() };
        // Must match RGBA8 family (27..=32) and display dimensions for exact CopyResource.
        if !matches!(src_desc.Format.0, 27..=32)
            || src_desc.Width as u32 != display[0]
            || src_desc.Height != display[1]
        {
            return None;
        }
        if self.hudless_ring.is_empty() || self.hudless_size != display {
            for (old, _) in self.hudless_ring.drain(..) {
                crate::host::retire_resource(old);
            }
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(display[0]),
                Height: display[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut ring = Vec::with_capacity(HUDLESS_SLOTS);
            for _ in 0..HUDLESS_SLOTS {
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: plain committed RGBA8 texture on DEFAULT heap.
                let ok = unsafe {
                    device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &tex_desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut res,
                    )
                };
                match ok.ok().and(res) {
                    Some(tex) => ring.push((tex, D3D12_RESOURCE_STATE_COMMON)),
                    None => {
                        for (old, _) in ring {
                            crate::host::retire_resource(old);
                        }
                        let screen = display;
                        tracing::warn!(?screen, "FidelityFX frame generation: could not allocate HUD-less ring; continuing without HUD-less");
                        return None;
                    }
                }
            }
            self.hudless_ring = ring;
            self.hudless_size = display;
            self.hudless_slot = 0;
        }
        let slot = self.hudless_slot;
        self.hudless_slot = (self.hudless_slot + 1) % self.hudless_ring.len();
        let (dst, dst_state) = &mut self.hudless_ring[slot];
        let mut pre = Vec::with_capacity(2);
        if source_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            pre.push(crate::host::transition(source, source_state, D3D12_RESOURCE_STATE_COPY_SOURCE));
        }
        if *dst_state != D3D12_RESOURCE_STATE_COPY_DEST {
            pre.push(crate::host::transition(dst, *dst_state, D3D12_RESOURCE_STATE_COPY_DEST));
        }
        // SAFETY: open command list and live resources.
        unsafe {
            if !pre.is_empty() {
                copy.list.ResourceBarrier(&pre);
            }
            copy.list.CopyResource(&*dst, source);
            let mut post = Vec::with_capacity(2);
            if source_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                post.push(crate::host::transition(source, D3D12_RESOURCE_STATE_COPY_SOURCE, source_state));
            }
            post.push(crate::host::transition(
                dst,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            copy.list.ResourceBarrier(&post);
        }
        *dst_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        copy.keep(dst);
        Some(dst.clone())
    }

    /// Frame generation off for the coming presents (another size, or no
    /// upscaled frame): waits for the proxy's queued frames when using proxy.
    pub(crate) fn disable(&mut self, chain: &IDXGISwapChain3) {
        if !self.armed {
            return;
        }
        if let Some(g) = &self.generator {
            let empty = Resource { resource: null_mut(), description: [0; 8], state: 0 };
            let code = g.context.configure(&mut self.config(chain, false, [0; 4], empty));
            if code != OK && self.proxy.is_none() {
                g.fail(code);
                direct_failure(code, "configure (off)");
            } else if code != OK {
                tracing::warn!(code, "FidelityFX frame generation: not switched off");
            }
        }
        if let Some(proxy) = &self.proxy {
            let _ = proxy.dispatch(&mut header(SWAPCHAIN_WAIT));
        }
        if let Some(d) = &mut self.direct {
            d.pending = None;
        }
        self.armed = false;
        ACTIVE.store(false, Ordering::Relaxed);
    }

    fn config(&self, chain: &IDXGISwapChain3, armed: bool, rect: [u32; 4], hudless: Resource) -> Configure {
        let is_direct = self.proxy.is_none();
        let generator = self.generator.as_deref().filter(|_| armed && !is_direct);
        let notify = NO_SWAPCHAIN_CONTEXT_NOTIFY * u32::from(is_direct);
        Configure {
            header: header(CONFIGURE),
            swapchain: if is_direct { null_mut() } else { chain.as_raw() },
            present_callback: null(),
            present_user: null_mut(),
            generate_callback: generator.map(|_| generate as Callback),
            generate_user: generator.map_or(null_mut(), |g| std::ptr::from_ref(g).cast_mut().cast()),
            enabled: armed,
            allow_async: false,
            hudless,
            flags: debug_flags() | notify,
            only_generated: false,
            rect: rect.map(|v| v as i32),
            id: self.next_id,
        }
    }

    /// Before presenting frame `frame` at `display` size (with content in `rect`):
    /// the generator is configured and given the last submitted upscale's depth
    /// and motion (recorded into `list`, which runs before the present). True if
    /// frames will be generated for this present.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        chain: &IDXGISwapChain3,
        device: &ID3D12Device,
        list: &HostList,
        display: [u32; 2],
        rect: [u32; 4],
        frame: u64,
        hudless: Option<&ID3D12Resource>,
    ) -> bool {
        if ml_enabled() {
            camera::clear();
        }
        let Some(input) = take_inputs().filter(|i| {
            i.frame
                .render
                .into_iter()
                .zip([rect[2], rect[3]])
                .all(|(r, d)| r > 0 && r <= d)
        }) else {
            if self.armed {
                let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        n,
                        frame,
                        "FidelityFX frame generation: a present found no upscale's inputs"
                    );
                }
            }
            self.disable(chain);
            return false;
        };
        let pose = if ml_enabled() {
            if self.missing_camera_warning.observe(input.pose.is_some()) {
                tracing::warn!(
                    upscales = camera::WARNING_AFTER_UPSCALES,
                    "FidelityFX Frame Generation 4.0.2: no matching velocity-pass camera; presenting ordinary frames. The shader pair was verified on title 1.0.2.1. Set VICTORY_LOG=info,victory_gpu::framegen=debug for matching details"
                );
            }
            let Some(pose) = input.pose else {
                tracing::debug!(frame, "FidelityFX frame generation: no camera matching this upscale");
                self.disable(chain);
                return false;
            };
            pose
        } else {
            camera::Pose::LEGACY
        };
        let flags = input.frame.flags & MOTION_DEPTH_FLAGS;
        let key = (display, input.frame.render, flags);
        if self.direct.is_some() {
            if self.retry_after.is_some_and(|after| Instant::now() < after) {
                return false;
            }
            if DIRECT_REFUSED.load(Ordering::Relaxed) {
                return false;
            }
            if self.retry_after.is_some() {
                // 直出路径在冷却期结束后重建生成器重试。
                self.key = None;
            }
        }
        if self.key != Some(key) {
            self.renew(chain, device, key);
        }
        let Some(g) = &self.generator else { return false };
        if self.direct.is_some() && g.error.load(Ordering::Acquire) != OK {
            if self.retry_after.is_none() {
                self.failed(chain);
            }
            return false;
        }
        let empty = Resource { resource: null_mut(), description: [0; 8], state: 0 };
        let mut hudless_active = false;
        let hudless_res = match hudless.filter(|_| self.direct.is_none() && !self.hudless_disabled) {
            Some(tex) => {
                hudless_active = true;
                Resource {
                    resource: tex.as_raw(),
                    // [type=TEXTURE2D(2), format=RGBA8_UNORM(10), w, h, depth=1, mipCount=1, flags=0, usage=READ_ONLY(0)]
                    description: [TEXTURE_2D, RGBA8_UNORM, display[0], display[1], 1, 1, 0, 0],
                    state: FFX_COMPUTE_READ,
                }
            }
            None => empty,
        };
        let mut code = g.context.configure(&mut self.config(chain, true, rect, hudless_res));
        if self.direct.is_some() && !DIRECT_CONFIGURED.load(Ordering::Relaxed) {
            if code == OK {
                DIRECT_CONFIGURED.store(true, Ordering::Relaxed);
                tracing::info!(
                    buffers = DIRECT_BUFFERS,
                    "FidelityFX frame generation (direct): on, without the proxy swap chain; generated in the present's list, the real frame presented within the next frame's submissions"
                );
            } else if code == RUNTIME_ERROR {
                DIRECT_REFUSED.store(true, Ordering::Relaxed);
                tracing::warn!(
                    code,
                    "FidelityFX frame generation (direct): this DLL refuses to generate without a swap chain (NO_SWAPCHAIN_CONTEXT_NOTIFY); real frames only for this run while VICTORY_FIDELITYFX_FRAMEGEN_DIRECT=1"
                );
                return false;
            }
        }
        if code != OK && hudless_active {
            tracing::warn!(code, "FidelityFX frame generation: configure with HUD-less failed; retrying without HUD-less");
            self.hudless_disabled = true;
            hudless_active = false;
            code = g.context.configure(&mut self.config(chain, true, rect, empty));
        }
        if code != OK {
            if self.direct.is_some() {
                direct_failure(code, "configure");
                g.fail(code);
                self.armed = true;
                self.failed(chain);
            } else {
                tracing::warn!(code, "FidelityFX frame generation: configure failed");
                self.disable(chain);
            }
            return false;
        }
        // 直出路径若上次 prepare 未完成 dispatch 而提前退出，本次必须 reset。
        let orphaned = self.direct.as_ref().is_some_and(|d| d.pending.is_some());
        let reset = input.frame.reset || !self.armed || self.last_frame + 1 != frame || orphaned;
        let mut barriers = Vec::new();
        let depth = read(list, &input.depth, input.frame.depth_desc, &mut barriers);
        let motion = read(list, &input.motion, input.frame.motion_desc, &mut barriers);
        if !barriers.is_empty() {
            // SAFETY: an open list and textures the inputs hold.
            unsafe { list.list.ResourceBarrier(&barriers) };
        }
        list.keep(&input.depth.texture);
        list.keep(&input.motion.texture);
        let mut prepare = Prepare {
            header: header(PREPARE),
            id: self.next_id,
            flags: 0,
            list: list.list.as_raw(),
            render: input.frame.render,
            jitter: input.frame.jitter,
            scale: input.frame.motion_scale,
            time_ms: input.frame.frame_time_ms,
            reset,
            camera: input.frame.camera,
            depth,
            motion,
            camera_position: pose.position,
            camera_up: pose.up,
            camera_right: pose.right,
            camera_forward: pose.forward,
        };
        let code = g.context.dispatch(&mut prepare.header);
        self.held = Some(input);
        if code != OK {
            if self.direct.is_some() {
                direct_failure(code, "prepare");
                g.fail(code);
                self.armed = true;
                self.failed(chain);
            } else {
                tracing::warn!(code, "FidelityFX frame generation: prepare failed");
                self.armed = true;
                self.disable(chain);
            }
            return false;
        }
        self.armed = true;
        if let Some(d) = &mut self.direct {
            d.pending = Some((self.next_id, reset));
        }
        self.last_frame = frame;
        self.next_id += 1;
        self.continuous += u64::from(!reset);
        ACTIVE.store(true, Ordering::Relaxed);
        if self.next_id == 1 || self.next_id == 50 {
            let screen = display;
            let input_ref = self.held.as_ref().expect("just stored");
            tracing::info!(
                frame,
                next_id = self.next_id,
                render = ?input_ref.frame.render,
                ?screen,
                ?rect,
                direct = self.direct.is_some(),
                hudless = hudless_active,
                jitter = ?input_ref.frame.jitter,
                motion_scale = ?input_ref.frame.motion_scale,
                frame_time_ms = input_ref.frame.frame_time_ms,
                flags = format_args!("{flags:#x}"),
                camera_pose = ml_enabled(),
                "FidelityFX frame generation: inputs dispatched"
            );
        }
        true
    }

    /// The inputs the last [`Presentation::prepare`] recorded, for the
    /// caller to hold until that list has run.
    pub(crate) fn take_held(&mut self) -> Option<Inputs> {
        self.held.take()
    }

    /// A new generator for (display, render, flags).
    fn renew(&mut self, chain: &IDXGISwapChain3, device: &ID3D12Device, key: ([u32; 2], [u32; 2], u32)) {
        self.disable(chain);
        if self.generator.is_some() {
            // 原生 D3D12 下销毁旧 FFX 上下文前必须等待已发出的呈现命令列表落地。
            crate::host::settle_for_present();
        }
        self.generator = None;
        self.key = Some(key);
        self.retry_after = None;
        self.next_id = 0;
        self.continuous = 0;
        self.logged = false;
        self.last_logged_gen = 0;
        self.first_gen_at = None;
        if let Some(proxy) = &self.proxy {
            let _ = proxy.dispatch(&mut header(SWAPCHAIN_WAIT));
        }
        // SAFETY: the swap chain is live; the presenter serializes us.
        self.base_presents = unsafe { chain.GetLastPresentCount() }.unwrap_or(0);
        let (screen, render, flags) = key;
        let mut backend = BackendDx12 { header: header(BACKEND_DX12), device: device.as_raw() };
        let mut version = Version { header: Header { kind: VERSION, next: &mut backend.header }, version: (4 << 22) | 2 };
        let mut provider = ProviderOverride {
            header: Header { kind: OVERRIDE_VERSION, next: &mut version.header },
            id: self.generator_provider,
        };
        let mut args = Create { header: Header { kind: CREATE, next: &mut provider.header }, flags, display: screen, max_render: render, format: RGBA8_UNORM };
        match Context::create(self.api, &mut args.header) {
            Ok(context) => {
                let provider = context.provider();
                let expected = if ml_enabled() { provider == "4.0.2" } else { provider.starts_with("3.") };
                if expected {
                    tracing::info!(provider, ?screen, ?render, direct = self.direct.is_some(), "FidelityFX frame generation: generator for the upscaled frames");
                    self.generator = Some(Box::new(Generator { context, generated: AtomicU64::new(0), error: AtomicU32::new(0) }));
                } else {
                    tracing::warn!(provider, "FidelityFX frame generation: unexpected generator provider; off");
                }
            }
            Err(code) => {
                if self.direct.is_some() {
                    self.failed(chain);
                    direct_failure(code, "creating the generator");
                } else {
                    tracing::warn!(code, ?screen, ?render, "FidelityFX frame generation: no generator");
                }
            }
        }
    }

    /// After presenting frame `frame`: a failed generation switches it off;
    /// the first steady stretch is logged with the presents it made.
    pub(crate) fn presented(&mut self, chain: &IDXGISwapChain3, frame: u64) {
        let Some(g) = &self.generator else { return };
        let error = g.error.load(Ordering::Acquire);
        if error != OK {
            tracing::warn!(error, "FidelityFX frame generation: generating failed; off");
            if self.direct.is_some() {
                self.failed(chain);
            } else {
                self.disable(chain);
            }
        } else {
            let generated = g.generated.load(Ordering::Relaxed);
            if generated >= 1 && self.first_gen_at.is_none() {
                self.first_gen_at = Some(Instant::now());
            }
            if !self.logged && self.continuous >= 2 && generated >= 3 {
                let waited = self
                    .proxy
                    .as_ref()
                    .map_or(OK, |p| p.dispatch(&mut header(SWAPCHAIN_WAIT)));
                // SAFETY: a live swap chain with completed presents.
                let presents = unsafe { chain.GetLastPresentCount() }.unwrap_or(0).saturating_sub(self.base_presents);
                tracing::info!(
                    frame,
                    rendered = self.next_id,
                    continuous = self.continuous,
                    generated,
                    presents,
                    waited,
                    direct = self.direct.is_some(),
                    "FidelityFX frame generation: generated frames"
                );
                self.logged = true;
                self.last_logged_gen = generated;
            } else if self.logged && generated >= self.last_logged_gen + 100 {
                // SAFETY: a live swap chain with completed presents.
                let presents = unsafe { chain.GetLastPresentCount() }.unwrap_or(0).saturating_sub(self.base_presents);
                let elapsed_s = self.first_gen_at.map_or(0.0, |t| t.elapsed().as_secs_f64());
                let display_fps = if elapsed_s > 0.1 { presents as f64 / elapsed_s } else { 0.0 };
                let render_fps = if elapsed_s > 0.1 { self.next_id as f64 / elapsed_s } else { 0.0 };
                tracing::info!(
                    frame,
                    rendered = self.next_id,
                    generated,
                    presents,
                    direct = self.direct.is_some(),
                    render_fps = format_args!("{render_fps:.2}"),
                    display_fps = format_args!("{display_fps:.2}"),
                    "FidelityFX frame generation: periodic stats"
                );
                self.last_logged_gen = generated;
            }
        }
    }

    pub(crate) fn present_failed(&mut self, chain: &IDXGISwapChain3, code: u32) {
        if let Some(g) = &self.generator {
            g.fail(code);
        }
        if self.direct.is_some() {
            self.failed(chain);
        } else {
            self.disable(chain);
        }
    }

    fn failed(&mut self, chain: &IDXGISwapChain3) {
        self.retry_after = Some(Instant::now() + Duration::from_secs(2));
        self.disable(chain);
    }

    pub(crate) fn generated_count(&self) -> u64 {
        self.generator
            .as_ref()
            .map_or(0, |g| g.generated.load(Ordering::Relaxed))
    }

    pub(crate) fn real_texture(&self) -> Option<ID3D12Resource> {
        self.direct.as_ref()?.real.clone()
    }

    /// 分配或复用直出帧生成的三张全分辨率纹理（S / G / R），尺寸变化时安全延迟退休旧资源。
    pub(crate) fn direct_textures(
        &mut self,
        host: &crate::host::Host,
        list: &HostList,
        display: [u32; 2],
        rect: [u32; 4],
    ) -> Option<DirectTextures> {
        use windows::Win32::Graphics::Direct3D12::*;
        let d = self.direct.as_mut()?;
        let stale = |t: &Option<ID3D12Resource>| {
            t.as_ref().is_none_or(|t| {
                // SAFETY: a live resource.
                let have = unsafe { t.GetDesc() };
                [have.Width as u32, have.Height] != display
            })
        };
        if stale(&d.scene) || stale(&d.generated) || stale(&d.real) {
            if let Some(old) = d.scene.take() {
                crate::host::retire_resource(old);
            }
            if let Some(old) = d.generated.take() {
                crate::host::retire_resource(old);
            }
            if let Some(old) = d.real.take() {
                crate::host::retire_resource(old);
            }
            let read = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
            let target = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            d.scene = display_texture(host, display, target, read, "scene");
            d.generated = display_texture(
                host,
                display,
                target | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                read,
                "generated",
            );
            d.real = display_texture(host, display, target, REAL_STATE, "real");
            d.cleared = None;
        }
        let textures = DirectTextures {
            scene: d.scene.clone()?,
            generated: d.generated.clone()?,
            real: d.real.clone()?,
        };
        let generated = &textures.generated;
        list.keep(&textures.scene);
        list.keep(generated);
        list.keep(&textures.real);
        if d.cleared != Some(rect) {
            // 先获取 RTV 槽位再发 barrier，避免 OOM 时留下不匹配的 D3D12 资源状态。
            let rtv = host.rtv(Some(generated), None)?;
            let read = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
            let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
            // SAFETY: an open list; G and `rtv` live through the record calls.
            unsafe {
                list.list
                    .ResourceBarrier(&[crate::host::transition(generated, read, target)]);
                list.list
                    .ClearRenderTargetView(rtv.handle, &[0.0, 0.0, 0.0, 1.0], None);
                list.list
                    .ResourceBarrier(&[crate::host::transition(generated, target, read)]);
            }
            d.cleared = Some(rect);
        }
        Some(textures)
    }

    pub(crate) fn generate_into(
        &mut self,
        chain: &IDXGISwapChain3,
        list: &HostList,
        scene: &ID3D12Resource,
        output: &ID3D12Resource,
        display: [u32; 2],
        rect: [u32; 4],
    ) -> bool {
        let Some((id, reset)) = self.direct.as_mut().and_then(|d| d.pending.take()) else {
            return false;
        };
        let Some(g) = &self.generator else {
            return false;
        };
        let texture = |r: &ID3D12Resource, usage| Resource {
            resource: r.as_raw(),
            description: [
                TEXTURE_2D,
                RGBA8_UNORM,
                display[0],
                display[1],
                1,
                1,
                0,
                usage,
            ],
            state: FFX_COMPUTE_READ | FFX_PIXEL_READ,
        };
        let empty = Resource {
            resource: null_mut(),
            description: [0; 8],
            state: 0,
        };
        let mut desc = Generate {
            header: header(DISPATCH),
            list: list.list.as_raw(),
            color: texture(scene, 0),
            output: [texture(output, FFX_USAGE_UAV), empty, empty, empty],
            count: 1,
            reset,
            transfer: 0,
            luminance: [0.0, 0.0],
            rect: rect.map(|v| v as i32),
            id,
        };
        let code = g.context.dispatch(&mut desc.header);
        if code != OK {
            direct_failure(code, "dispatch");
            g.fail(code);
            self.failed(chain);
            return false;
        }
        g.generated.fetch_add(1, Ordering::Relaxed);
        TOTAL_GENERATED.fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GeneratedFrames, 1);
        if reset {
            DIRECT_STATS[RESETS].fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// Direct: adds the timestamps of `slot`'s last list, which has run.
    pub(crate) fn marks_landed(&mut self, slot: usize) {
        let Some(d) = &mut self.direct else {
            return;
        };
        let Some(Some(m)) = d.marks.get_mut(slot) else {
            return;
        };
        if !std::mem::take(&mut m.resolved) || d.us_per_tick == 0.0 {
            return;
        }
        let mut t = [0u64; MARKS];
        let size = size_of_val(&t);
        let mut data = null_mut();
        // SAFETY: a read-back buffer of `size` bytes no list writes now.
        unsafe {
            if m.buffer
                .Map(
                    0,
                    Some(&windows::Win32::Graphics::Direct3D12::D3D12_RANGE {
                        Begin: 0,
                        End: size,
                    }),
                    Some(&mut data),
                )
                .is_err()
            {
                return;
            }
            std::ptr::copy_nonoverlapping(data.cast::<u64>(), t.as_mut_ptr(), MARKS);
            m.buffer.Unmap(
                0,
                Some(&windows::Win32::Graphics::Direct3D12::D3D12_RANGE::default()),
            );
        }
        if t.windows(2).any(|w| w[1] < w[0]) {
            return;
        }
        for (i, w) in t.windows(2).enumerate() {
            let us = ((w[1] - w[0]) as f64 * d.us_per_tick) as u64;
            DIRECT_STATS[MARK_US + i].fetch_add(us, Ordering::Relaxed);
        }
        DIRECT_STATS[TIMED].fetch_add(1, Ordering::Relaxed);
        slotting().cost((t[MARKS - 1] - t[0]) as f64 * d.us_per_tick / 1e3);
    }

    pub(crate) fn mark(
        &mut self,
        host: &crate::host::Host,
        list: &HostList,
        slot: usize,
        n: usize,
    ) {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(d) = &mut self.direct else {
            return;
        };
        if d.marks.len() <= slot {
            d.marks.resize_with(slot + 1, || None);
        }
        if d.marks[slot].is_none() {
            let mut heap: Option<ID3D12QueryHeap> = None;
            // SAFETY: plain object creation.
            let made = unsafe {
                host.device.CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: MARKS as u32,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
            };
            let buffer = host.read_back_buffer((MARKS * 8) as u64);
            if let (Ok(()), Some(heap), Some(buffer)) = (made, heap, buffer) {
                d.marks[slot] = Some(Marks {
                    heap,
                    buffer,
                    resolved: false,
                });
            }
        }
        let Some(m) = &mut d.marks[slot] else {
            return;
        };
        list.keep(&m.heap);
        list.keep(&m.buffer);
        // SAFETY: an open list; the heap and buffer are kept alive by `list`.
        unsafe {
            list.list
                .EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, n as u32);
            if n + 1 == MARKS {
                list.list.ResolveQueryData(
                    &m.heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    MARKS as u32,
                    &m.buffer,
                    0,
                );
                m.resolved = true;
            }
        }
    }

    /// 将界面平面 `plane` 复制或重采样至全分辨率 `ui_texture`，保持在 `COPY_DEST`
    /// 状态以便后续叠加统计面板，最后由 [`UiPlane::finish`] 转为着色器可读。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ui_plane(
        &mut self,
        host: &crate::host::Host,
        composer: Option<&mut crate::compose::Composer>,
        slot: usize,
        list: &HostList,
        plane: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        display: [u32; 2],
        rect: [u32; 4],
        scene: DXGI_FORMAT,
    ) -> Option<UiPlane> {
        use windows::Win32::Graphics::Direct3D12::*;
        let rgba8 = |f: DXGI_FORMAT| {
            matches!(
                f,
                DXGI_FORMAT_R8G8B8A8_TYPELESS
                    | DXGI_FORMAT_R8G8B8A8_UNORM
                    | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            )
        };
        // SAFETY: a live resource.
        let desc = unsafe { plane.GetDesc() };
        let same_size = [desc.Width as u32, desc.Height] == display
            && rect == [0, 0, display[0], display[1]];
        let scaler = composer
            .filter(|_| !same_size)
            .zip(crate::compose::view(&desc));
        let fits = (same_size || scaler.is_some()) && rgba8(desc.Format) && rgba8(scene);
        if !fits {
            static ONCE: std::sync::Once = std::sync::Once::new();
            let screen = display;
            ONCE.call_once(|| {
                tracing::warn!(
                    plane = ?[desc.Width as u32, desc.Height],
                    plane_format = desc.Format.0,
                    ?screen,
                    scene = scene.0,
                    "FidelityFX frame generation: the interface plane is interpolated with the scene"
                );
            });
            return None;
        }
        let (own, fresh) = self.ui_texture_for(host, display)?;
        if fresh && !same_size {
            let screen = display;
            tracing::info!(
                plane = ?[desc.Width as u32, desc.Height],
                ?screen,
                ?rect,
                "FidelityFX frame generation: the interface plane is scaled to the frame"
            );
        }
        list.keep(&own);
        if let Some((composer, view)) = scaler {
            let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let mut before = vec![crate::host::transition(
                &own,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )];
            let mut after = vec![crate::host::transition(
                &own,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )];
            if state != read {
                before.push(crate::host::transition(plane, state, read));
                after.push(crate::host::transition(plane, read, state));
            }
            // SAFETY: an open list; both textures live through it.
            unsafe { list.list.ResourceBarrier(&before) };
            let drawn = composer.resample(
                host,
                slot,
                &list.list,
                (plane, view),
                &own,
                (display[0], display[1]),
                (rect[0], rect[1], rect[2], rect[3]),
            );
            // SAFETY: as above; the states return whether or not it was drawn.
            unsafe { list.list.ResourceBarrier(&after) };
            if let Err(e) = drawn {
                // SAFETY: as above; back to the state the next frame expects.
                unsafe {
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &own,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    )])
                };
                tracing::warn!(error = %e, "FidelityFX frame generation: the interface plane was not scaled");
                return None;
            }
        } else {
            let mut before = vec![crate::host::transition(
                &own,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )];
            let mut after = Vec::new();
            if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                before.push(crate::host::transition(
                    plane,
                    state,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ));
                after.push(crate::host::transition(
                    plane,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    state,
                ));
            }
            // SAFETY: an open list; both textures live through it.
            unsafe {
                list.list.ResourceBarrier(&before);
                list.list.CopyResource(&own, plane);
                if !after.is_empty() {
                    list.list.ResourceBarrier(&after);
                }
            }
        }
        Some(UiPlane { texture: own })
    }

    /// 无独立界面平面时清零 `ui_texture` 为透明，供统计面板叠加。
    pub(crate) fn clear_ui(
        &mut self,
        host: &crate::host::Host,
        list: &HostList,
        display: [u32; 2],
    ) -> Option<UiPlane> {
        use windows::Win32::Graphics::Direct3D12::*;
        let (own, _) = self.ui_texture_for(host, display)?;
        // 先获取 RTV 槽位再发 barrier，避免 OOM 时留下不匹配的 D3D12 资源状态。
        let rtv = host.rtv(Some(&own), None)?;
        list.keep(&own);
        // SAFETY: an open list; the texture and `rtv` live through the record calls.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &own,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            list.list.ClearRenderTargetView(rtv.handle, &[0.0; 4], None);
            list.list.ResourceBarrier(&[crate::host::transition(
                &own,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        Some(UiPlane { texture: own })
    }

    fn ui_texture_for(
        &mut self,
        host: &crate::host::Host,
        display: [u32; 2],
    ) -> Option<(ID3D12Resource, bool)> {
        use windows::Win32::Graphics::Direct3D12::*;
        let fresh = self.ui_texture.as_ref().is_none_or(|t| {
            // SAFETY: a live resource.
            let have = unsafe { t.GetDesc() };
            [have.Width as u32, have.Height] != display
        });
        if fresh {
            let made = display_texture(
                host,
                display,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                "interface plane",
            )?;
            if let Some(old) = self.ui_texture.replace(made) {
                crate::host::retire_resource(old);
            }
        }
        Some((self.ui_texture.clone()?, fresh))
    }
}

/// Timing of render-thread presents. DXGI timestamps refer to the displayed
/// present reported by the swap chain, when the platform exposes them.
#[derive(Default)]
pub(crate) struct PresentTiming {
    last: Option<Instant>,
    displayed: Option<(u32, i64)>,
    rendered: u64,
}

impl PresentTiming {
    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_PRESENT_TIMING"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        chain: &IDXGISwapChain3,
        frame: u64,
        start: Instant,
        status: windows::core::HRESULT,
        generated: u64,
        generation_armed: bool,
        kind: &'static str,
    ) {
        let done = Instant::now();
        let interval_us = self
            .last
            .map(|last| done.duration_since(last).as_micros() as u64);
        if status == windows::Win32::Foundation::S_OK {
            self.last = Some(done);
            self.rendered += 1;
        } else {
            self.last = None;
        }
        let mut stats = windows::Win32::Graphics::Dxgi::DXGI_FRAME_STATISTICS::default();
        // SAFETY: a live swap chain and a writable statistics structure.
        let have_stats = unsafe { chain.GetFrameStatistics(&mut stats) }.is_ok();
        let mut displayed = None;
        let mut display_interval_qpc = None;
        if have_stats {
            let now = (stats.PresentCount, stats.SyncQPCTime);
            if self.displayed != Some(now) {
                if let Some((count, qpc)) = self.displayed
                    && now.0 > count
                    && now.1 > qpc
                {
                    displayed = Some(now.0 - count);
                    display_interval_qpc = Some(now.1 - qpc);
                }
                self.displayed = Some(now);
            }
        } else {
            self.displayed = None;
        }
        tracing::info!(
            frame,
            rendered = self.rendered,
            status = status.0,
            blocked_us = done.duration_since(start).as_micros() as u64,
            ?interval_us,
            generated,
            generation_armed,
            kind,
            ?displayed,
            ?display_interval_qpc,
            "present timing"
        );
    }
}

/// An interface plane for direct frame generation: left in copy-destination
/// state for the panel to draw over until [`UiPlane::finish`].
pub(crate) struct UiPlane {
    texture: ID3D12Resource,
}

impl UiPlane {
    pub(crate) fn texture(&self) -> &ID3D12Resource {
        &self.texture
    }

    /// Readable by the composer from here on in `list`.
    pub(crate) fn finish(&self, list: &HostList) {
        use windows::Win32::Graphics::Direct3D12::*;
        // SAFETY: an open list; the texture lives through it.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &self.texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            )])
        };
    }
}

/// `copy` as frame generation reads it (compute read), moved there in
/// `list` (`barriers` gets the transition, if any).
fn read(list: &HostList, copy: &Arc<HostTexture>, description: [u32; 8], barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) -> Resource {
    barriers.extend(list.move_texture(copy, HOST_NON_PIXEL_SHADER_RESOURCE));
    Resource { resource: copy.texture.as_raw(), description, state: FFX_COMPUTE_READ }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_the_dll_frame_generation_stays_off() {
        let dir = std::env::temp_dir().join("victory-no-framegen");
        let _ = std::fs::create_dir_all(&dir);
        assert!(load(&dir, false).unwrap_err().contains(DLL));
    }

    #[test]
    fn selects_the_builtin_three_provider_for_each_effect() {
        unsafe extern "C" fn query(ctx: *mut *mut c_void, desc: *mut Header) -> u32 {
            // SAFETY: find_provider passes its live Versions descriptor.
            let versions = unsafe { &mut *desc.cast::<Versions>() };
            if !ctx.is_null() || versions.header.kind != GET_VERSIONS || !versions.device.is_null() {
                return 1;
            }
            let provider_id = match versions.effect {
                CREATE => 31,
                SWAPCHAIN_CREATE => 32,
                _ => return 1,
            };
            // SAFETY: count is live. On the second call both arrays have two entries.
            unsafe {
                if versions.ids.is_null() && versions.names.is_null() {
                    *versions.count = 2;
                } else if *versions.count == 2 && !versions.ids.is_null() && !versions.names.is_null() {
                    *versions.ids = 40;
                    *versions.ids.add(1) = provider_id;
                    *versions.names = c"4.0.2".as_ptr();
                    *versions.names.add(1) = c"3.1.6".as_ptr();
                } else {
                    return 1;
                }
            }
            OK
        }

        assert_eq!(find_provider(query, CREATE, null_mut(), b"3."), Some(31));
        assert_eq!(find_provider(query, SWAPCHAIN_CREATE, null_mut(), b"3."), Some(32));
    }

    #[test]
    fn callback_failure_stays_latched_until_the_generator_is_recreated() {
        unsafe extern "C" fn create(_: *mut *mut c_void, _: *mut Header, _: *const c_void) -> u32 {
            OK
        }
        unsafe extern "C" fn destroy(_: *mut *mut c_void, _: *const c_void) -> u32 {
            OK
        }
        unsafe extern "C" fn dispatch(_: *mut *mut c_void, desc: *mut Header) -> u32 {
            // SAFETY: this test calls generate with a live Generate.
            if unsafe { (*desc.cast::<Generate>()).count } == 0 {
                19
            } else {
                OK
            }
        }
        static SDK: Api = Api {
            create,
            destroy,
            configure: dispatch,
            query: dispatch,
            dispatch,
            legacy_providers: Some(Providers {
                generator: 0,
                swapchain: 0,
            }),
        };
        let make = || Generator {
            context: Context {
                api: &SDK,
                handle: null_mut(),
            },
            generated: AtomicU64::new(0),
            error: AtomicU32::new(OK),
        };
        let empty = Resource {
            resource: null_mut(),
            description: [0; 8],
            state: 0,
        };
        let mut desc = Generate {
            header: header(0),
            list: null_mut(),
            color: empty,
            output: [empty; 4],
            count: 0,
            reset: false,
            transfer: 0,
            luminance: [0.0; 2],
            rect: [0; 4],
            id: 0,
        };
        let mut first = make();
        let mut replacement = make();
        let call = |g: &mut Generator, d: &mut Generate| unsafe {
            generate(d, std::ptr::from_mut(g).cast())
        };
        assert_eq!(call(&mut first, &mut desc), 19);
        desc.count = 1;
        assert_eq!(call(&mut first, &mut desc), 19);
        assert_eq!(first.generated.load(Ordering::Relaxed), 0);
        assert_eq!(call(&mut replacement, &mut desc), OK);
        assert_eq!(replacement.generated.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn two_rounds_to_two_decimal_places() {
        assert_eq!(two(12.345), 12.35);
        assert_eq!(two(0.004), 0.0);
    }

    #[test]
    fn join_cutoff_respects_half_deadline_and_nearest_due_units() {
        // 尚未接近半周期截止线且未达 DUE 门槛时允许合批。
        assert!(!join_cutoff_reached(100, 120, 8, 50, 60));
        // 距半周期截止线 <= JOIN_CUTOFF_LEAD_MS (4 ms) 时截断合批。
        assert!(join_cutoff_reached(100, 120, 8, 56, 60));
        assert!(join_cutoff_reached(100, 120, 8, 62, 60));
        // 当前批次已覆盖 DUE 门槛时截断合批。
        assert!(join_cutoff_reached(100, 120, 20, 50, 80));
        // 合并下一批的最近邻 DUE 判定：18 + 20 越界 18 > 欠缺 2 -> 拒合；12 + 10 越界 2 <= 欠缺 8 -> 允合。
        assert!(join_step_overshoots(100, 120, 18, 20, 50, 80));
        assert!(!join_step_overshoots(100, 120, 12, 10, 50, 80));
        assert!(!join_step_overshoots(100, 120, 5, 5, 50, 80));
    }
}
