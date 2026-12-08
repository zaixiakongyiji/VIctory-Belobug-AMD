//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (first run after a fresh shader translation).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    /// First 16 bytes of the BLAKE3 key (avoids hex-decoding in `known::note`).
    key_bytes: [u8; 16],
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]).
    screen: bool,
    /// A compute pipeline (never graphics): once-only compute passes such as
    /// the character head blend-shape map (`61e54e90adccaf6a`) permanently lose
    /// their output for the session if dropped on first bind.
    compute: bool,
    /// Microseconds compute dispatches have waited for it, over all frames
    /// ([`compute_each`]).
    waited_us: AtomicU64,
    /// The last frame whose wait for it was counted into `waited_us`, plus
    /// one: the recording threads of a frame wait side by side.
    counted_frame: AtomicU64,
    /// 该非关键计算管线是否在累计等满首次编译保护上限后仍未编完（避免后续连续多帧各硬卡 400 ms）。
    timed_out: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

struct HashFmt<'a>(&'a mut blake3::Hasher);

impl std::fmt::Write for HashFmt<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut hasher = blake3::Hasher::new();
        for s in &shaders {
            hasher.update(s.stage.as_bytes());
            hasher.update(s.hash.as_bytes());
        }
        if let Some(g) = &graphics {
            g.write_description(&mut HashFmt(&mut hasher));
        }
        let digest = hasher.finalize();
        let mut key_bytes = [0u8; 16];
        key_bytes.copy_from_slice(&digest.as_bytes()[..16]);
        Pending {
            screen: graphics.as_ref().is_some_and(|g| g.screen_pass()),
            compute: graphics.is_none() && !shaders.is_empty(),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            key: digest.to_hex()[..32].to_owned(),
            key_bytes,
            used: AtomicBool::new(false),
            waited_us: AtomicU64::new(0),
            counted_frame: AtomicU64::new(0),
            timed_out: AtomicBool::new(false),
        }
    }

    pub(super) fn key_bytes(&self) -> [u8; 16] {
        self.key_bytes
    }

    /// Marks this pipeline as permanently unavailable without waking any worker.
    pub(super) fn mark_failed(&self) {
        self.queue_state.store(MAKING, Ordering::Relaxed);
        let _ = self.made.set(None);
    }

    fn make(&self) {
        // Not through `OnceLock::get_or_init`: a worker the driver's compiler
        // crashed under stays inside the call for good (see [`guard_start`]),
        // and anyone else asking would wait for it forever.
        if self.made.get().is_none() {
            let made = if is_bad_key(&self.key) {
                SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(key = self.key, shaders = ?self.shaders, "not made: the driver's compiler crashed on it before");
                None
            } else {
                let _building = crate::timeline::span("pipeline: build a host pipeline");
                let began = Instant::now();
                let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
                super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                made
            };
            let _ = self.made.set(made);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        if WAITERS.load(Ordering::Relaxed) > 0 {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
    }
}

/// Pipelines not made for being on the list of those the driver's compiler
/// crashes on.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed or hung on
/// (`warm-bad.txt` beside the pipeline library). Recorded entries use
/// `<key> fp=<fingerprint> ...` so older binaries still see the key in
/// column one while driver or translator changes retry them automatically;
/// bare `<key> ...` lines remain compatible and `#` begins a comment.
/// Loaded on first use; `VICTORY_WARM_BAD=0` leaves the file unread.
static BAD_KEYS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

fn bad_keys<R>(f: impl FnOnce(&mut std::collections::HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if super::known::bad_list_disabled() {
            return Default::default();
        }
        let listed = super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join(super::known::WARM_BAD_FILE)).ok())
            .unwrap_or_default();
        if listed.is_empty() {
            return Default::default();
        }
        super::known::parse_bad_keys(&listed, &super::known::fingerprint())
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Whether the driver's compiler crashes are caught
/// (`VICTORY_COMPILER_GUARD=0`: not).
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`) and the thread that deals with what it
/// left. The handler does the least there is: it notes where, signals, and
/// leaves the worker asleep for good. No allocation, no lock, no file: the
/// crash may have been under any of them. The watcher puts the pipeline on
/// the list of those left out (`warm-bad.txt`), says it is not made, gives
/// the worker's place in the counts back and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("victory-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (VICTORY_COMPILER_GUARD=0: not)");
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    const ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != ACCESS_VIOLATION || record.NumberParameters < 2 || record.ExceptionInformation[1] >= 0x10000 {
        return CONTINUE_SEARCH;
    }
    if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
        return CONTINUE_SEARCH;
    }
    let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|c| c.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as windows_sys::Win32::Foundation::HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some((p, screens_only)) = job else {
        return;
    };
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known && let Some(dir) = super::library::folder() {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(super::known::WARM_BAD_FILE));
        if let Ok(mut f) = file {
            let fingerprint = super::known::fingerprint();
            let reason = format!("ended the compiler in a run: {:?}", p.shaders);
            let _ = writeln!(f, "{}", super::known::format_bad_entry(&p.key, &fingerprint, &reason));
        }
    }
    let _ = p.made.set(None);
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE_ANY.notify_one();
    }
    std::sync::atomic::fence(Ordering::SeqCst);
    if WAITERS.load(Ordering::Relaxed) > 0 {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        drained();
    }
    if !spawn_worker(screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Number of threads currently waiting in [`wait`]; avoids taking `DONE`'s
/// mutex when early-started pipelines finish with nobody waiting.
static WAITERS: AtomicUsize = AtomicUsize::new(0);

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// As [`screen_budget`], for compute pipelines (`VICTORY_COMPUTE_WAIT_MS`,
/// 10 s; 0: like regular graphics). Prevents once-only compute passes such as
/// the character head blend-shape map (`61e54e90adccaf6a`) from being dropped
/// when graphics pipelines exhaust the shared frame budget on the first world
/// frame.
fn compute_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_COMPUTE_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// The most a compute pass's pipeline is waited for over all frames
/// (`VICTORY_COMPUTE_WAIT_EACH_MS`; 10 s, 0: no end). One that is never made
/// (a compiler that does not come back on it) would otherwise consume the full
/// per-frame wait budget on every frame for the rest of the run.
fn compute_each() -> Option<Duration> {
    static EACH: OnceLock<Option<Duration>> = OnceLock::new();
    *EACH.get_or_init(|| {
        let millis = std::env::var("VICTORY_COMPUTE_WAIT_EACH_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(10_000);
        (millis != 0).then(|| Duration::from_millis(millis))
    })
}

/// Time left of a pipeline's own wait limit `limit` after `waited` so far.
fn pipeline_left(limit: Option<Duration>, waited: Duration) -> Duration {
    limit.map_or(Duration::MAX, |each| each.saturating_sub(waited))
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero() || !compute_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Resolution state of a pending host pipeline, so callers can populate a
/// lock-free positive or negative cache once resolved.
pub(crate) enum ReadyState<'a> {
    Ready(&'a HostPipeline),
    Failed,
    Pending,
}

/// The host pipeline state if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready_state(p: &Arc<Pending>) -> ReadyState<'_> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    match p.made.get() {
        Some(Some(hp)) => ReadyState::Ready(hp),
        Some(None) => ReadyState::Failed,
        None => ReadyState::Pending,
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
#[cfg(test)]
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    match ready_state(p) {
        ReadyState::Ready(hp) => Some(hp),
        ReadyState::Failed | ReadyState::Pending => None,
    }
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Per-frame compute wait cap once world startup has completed
/// (`VICTORY_COMPUTE_LATE_WAIT_MS`, default 400 ms; 0 = use full `compute_budget`).
/// Startup frames (`frame < 180`) and the head blend-shape shader
/// (`61e54e90adccaf6a`) always keep the full `VICTORY_COMPUTE_WAIT_MS` budget.
fn compute_late_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_COMPUTE_LATE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(400);
        Duration::from_millis(millis)
    })
}

/// 首次遭遇尚未编完的晚到计算管线时的保底单次等待上限（毫秒），
/// 对齐常见 `VICTORY_COMPUTE_WAIT_MS=5000`，覆盖重型计算管线 3.2–4.8 s 首次编译，
/// 避免兄弟录制线程在跨帧或 2.5 s 处被提前截断丢派发。
const FIRST_COMPUTE_WAIT_MIN_MS: u64 = 5_000;

/// 计算管线等待策略决策。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ComputeWaitDecision {
    budget: Duration,
    shared: bool,
    /// 免扣同帧其他计算管线已消耗的 `SPENT[2]` 预算，避免无关管线等待提前削减首次/关键管线额度。
    ignore_frame_spent: bool,
}

/// 非关键计算管线首次遭遇时的放宽下限（仍受 `compute_budget` 封顶）。
fn compute_relaxed_floor(compute_budget: Duration, late_budget: Duration) -> Duration {
    let base_late = if late_budget.is_zero() {
        compute_budget
    } else {
        compute_budget.min(late_budget)
    };
    base_late
        .max(Duration::from_millis(FIRST_COMPUTE_WAIT_MIN_MS))
        .min(compute_budget)
}

/// 计算单次计算管线等待的本帧预算与跨线程共享策略：
/// - 关键计算管线（前 180 帧或头模着色器 `61e54e90adccaf6a`）：完整保留 `compute_budget`、独占且免扣 `SPENT[2]`；
/// - 已标记首轮超时（`timed_out_before == true`）：直接返回 0 交由后台异步完成，防止坏着色器连续多帧硬卡；
/// - 处于首次编译生命周期内（`!timed_out_before && waited_so_far < relaxed`）：允许跨 `F/F+1` 帧的兄弟线程
///   以剩余放宽额度独占且免扣 `SPENT[2]` 等完本次编译，消除兄弟线程被截断导致的 `made=false`；
/// - 其余退回常规 `late` 共享预算。
fn compute_wait_policy(
    critical_compute: bool,
    waited_so_far: Duration,
    timed_out_before: bool,
    compute_budget: Duration,
    late_budget: Duration,
    shared_on: bool,
) -> ComputeWaitDecision {
    if compute_budget.is_zero() {
        return ComputeWaitDecision {
            budget: Duration::ZERO,
            shared: false,
            ignore_frame_spent: false,
        };
    }
    if critical_compute {
        return ComputeWaitDecision {
            budget: compute_budget,
            shared: false,
            ignore_frame_spent: true,
        };
    }
    if timed_out_before {
        return ComputeWaitDecision {
            budget: Duration::ZERO,
            shared: false,
            ignore_frame_spent: false,
        };
    }
    let relaxed = compute_relaxed_floor(compute_budget, late_budget);
    if waited_so_far < relaxed {
        return ComputeWaitDecision {
            budget: relaxed.saturating_sub(waited_so_far),
            shared: false,
            ignore_frame_spent: true,
        };
    }
    let base_late = if late_budget.is_zero() {
        compute_budget
    } else {
        compute_budget.min(late_budget)
    };
    ComputeWaitDecision {
        budget: base_late,
        shared: shared_on,
        ignore_frame_spent: false,
    }
}

/// 当等待线程需要某条计算管线、且该任务仍在队列中尚未被任何后台 worker 领走时，
/// 由等待线程直接就地窃取并同步完成编译，消除排队在图形 PSO 之后干睡超时的饥饿。
fn try_steal_and_compile_with(
    queue_lock: &Mutex<Queue>,
    waiting: &AtomicU64,
    p: &Arc<Pending>,
    notify_drain: bool,
) -> bool {
    let stolen = {
        let mut queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        queue.steal(p)
    };
    if !stolen {
        return false;
    }
    let started = Instant::now();
    p.make();
    let elapsed = started.elapsed();
    if waiting.fetch_sub(1, Ordering::Relaxed) == 1 {
        if notify_drain {
            drained();
        }
    } else if notify_drain {
        super::library::save(false);
    }
    if elapsed > Duration::from_millis(50) {
        tracing::info!(
            ms = elapsed.as_millis() as u64,
            made = p.made.get().is_some_and(Option::is_some),
            stolen = true,
            shaders = ?p.shaders,
            "a compute dispatch compiled its host pipeline inline after stealing it from the queue"
        );
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        elapsed.as_micros() as u64,
    );
    true
}

fn try_steal_and_compile(p: &Arc<Pending>) -> bool {
    try_steal_and_compile_with(&QUEUE, &WAITING, p, true)
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Arc<Pending>, frame: u64) {
    let compute = p.compute && !compute_budget().is_zero();
    if compute && try_steal_and_compile(p) {
        return;
    }
    let screen = !compute && p.screen && !screen_budget().is_zero();
    // Critical once-only compute passes (startup world frames and the character
    // head blend-shape map `61e54e90adccaf6a`) always keep the full exclusive
    // compute wait budget (`VICTORY_COMPUTE_WAIT_MS`). Later gameplay compute
    // shaders get a one-time relaxed first-encounter budget when a worker is
    // already compiling them, then fall back to non-blocking background finish
    // if an extreme shader still exceeds that cap.
    let critical_compute = compute
        && (frame < 180
            || p.shaders
                .iter()
                .any(|s| s.hash == "61e54e90adccaf6a"));
    let (bucket, budget, shared, ignore_frame_spent, relaxed_floor) = if compute {
        let waited_so_far = Duration::from_micros(p.waited_us.load(Ordering::Relaxed));
        let timed_out_before = p.timed_out.load(Ordering::Acquire);
        let full = compute_budget();
        let late = compute_late_budget();
        let decision = compute_wait_policy(
            critical_compute,
            waited_so_far,
            timed_out_before,
            full,
            late,
            shared_budget(),
        );
        (
            2usize,
            decision.budget,
            decision.shared,
            decision.ignore_frame_spent,
            compute_relaxed_floor(full, late),
        )
    } else if screen {
        (1usize, screen_budget(), shared_budget(), false, Duration::ZERO)
    } else {
        (0usize, wait_budget(), shared_budget(), false, Duration::ZERO)
    };
    if budget.is_zero() {
        return;
    }
    let abort_on_timeout = compute && !critical_compute;
    wait_in_bucket(
        p,
        bucket,
        WaitSpec {
            frame,
            budget,
            shared,
            ignore_frame_spent,
            abort_on_timeout,
            compute,
            screen,
        },
    );
    if abort_on_timeout {
        mark_compute_timed_out_if_exhausted(p, relaxed_floor);
    }
}

/// 当非关键计算管线在累计等满 `relaxed_floor` 后仍未编译完成时置位 `timed_out`，
/// 并立即唤醒同在等待该管线的跨帧兄弟线程，防止坏着色器持续拖慢后续帧。
fn mark_compute_timed_out_if_exhausted(p: &Pending, relaxed_floor: Duration) {
    if p.made.get().is_some() {
        return;
    }
    let waited_us = p.waited_us.load(Ordering::Relaxed);
    if waited_us >= relaxed_floor.as_micros() as u64 && !p.timed_out.swap(true, Ordering::AcqRel) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if WAITERS.load(Ordering::Relaxed) > 0 {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
    }
}

#[derive(Clone, Copy)]
struct WaitSpec {
    frame: u64,
    budget: Duration,
    shared: bool,
    ignore_frame_spent: bool,
    abort_on_timeout: bool,
    compute: bool,
    screen: bool,
}

fn wait_in_bucket(p: &Pending, bucket: usize, spec: WaitSpec) {
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now): 0 graphics, 1 screen passes, 2 compute.
    static SPENT: [Mutex<(u64, Duration)>; 3] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 3];
    wait_in_bucket_on(p, &SPENT[bucket], spec);
}

fn wait_in_bucket_on(p: &Pending, spent_of: &Mutex<(u64, Duration)>, spec: WaitSpec) {
    let own_left = if spec.compute {
        let left = pipeline_left(
            compute_each(),
            Duration::from_micros(p.waited_us.load(Ordering::Relaxed)),
        );
        if left.is_zero() {
            return;
        }
        left
    } else {
        Duration::MAX
    };
    let left = if spec.ignore_frame_spent {
        spec.budget.min(own_left)
    } else {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != spec.frame {
            *spent = (spec.frame, Duration::ZERO);
        }
        let left = spec.budget.saturating_sub(spent.1).min(own_left);
        if spec.shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let waiting = crate::timeline::span("pipeline: first use waits for a host pipeline");
    let started = Instant::now();
    let (lock, done) = &DONE;
    WAITERS.fetch_add(1, Ordering::SeqCst);
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        if spec.abort_on_timeout && p.timed_out.load(Ordering::Acquire) {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    WAITERS.fetch_sub(1, Ordering::AcqRel);
    let waited = started.elapsed().min(left);
    waiting.end();
    // (Once a frame, not once a thread: they wait at the same time.)
    if spec.compute
        && p.counted_frame.swap(spec.frame.wrapping_add(1), Ordering::Relaxed)
            != spec.frame.wrapping_add(1)
    {
        p.waited_us.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    if spec.screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    } else if spec.compute && waited > Duration::from_millis(50) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a compute dispatch waited for its host pipeline (VICTORY_COMPUTE_WAIT_MS=0: off)"
        );
    }
    if !spec.ignore_frame_spent {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == spec.frame {
            if spec.shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get())) / 4).max(1)
        }
    })
}

struct Queue {
    /// Requested compute pipelines: highest priority so compute dispatches
    /// never stall behind graphics screen passes or early prewarm work.
    compute: VecDeque<Arc<Pending>>,
    /// Requested passes over the screen: before regular graphics, and taken by
    /// [`SCREEN_WORKERS`] alongside [`Queue::compute`].
    screen: VecDeque<Arc<Pending>>,
    /// Prewarmed non-slow compute pipelines: prioritized ahead of graphics early prewarm.
    early_compute: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            compute: VecDeque::new(),
            screen: VecDeque::new(),
            early_compute: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.compute {
            self.compute.push_back(p.clone());
        } else if priority == REQUESTED && p.screen && !screen_budget().is_zero() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else if p.compute {
            self.early_compute.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// 若 `target` 仍在队列中尚未被任何 worker 领走（`EARLY` 或 `REQUESTED`），
    /// 则置为 `MAKING` 并移出高优队列，返回 `true` 交由当前等待线程就地助编。
    fn steal(&mut self, target: &Arc<Pending>) -> bool {
        let state = target.queue_state.load(Ordering::Relaxed);
        if state == NOT_QUEUED || state >= MAKING || target.made.get().is_some() {
            return false;
        }
        target.queue_state.store(MAKING, Ordering::Relaxed);
        let not_target = |p: &Arc<Pending>| !Arc::ptr_eq(p, target);
        self.compute.retain(not_target);
        if state == REQUESTED {
            self.screen.retain(not_target);
            self.requested.retain(not_target);
        } else {
            self.early_compute.retain(not_target);
        }
        true
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // 已由等待线程窃取（`MAKING`）或已晋升的重复条目直接跳过，绝不重复编译或重复扣减 `WAITING`。
        let take_ready = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) < MAKING)
        };
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = take_ready(&mut self.compute).or_else(|| take_ready(&mut self.screen));
        if p.is_none() && !screens_only {
            p = take_ready(&mut self.requested)
                .or_else(|| unclaimed(&mut self.early_compute))
                .or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// Separate condvars for general workers vs screen/compute-only workers so
/// pushing a regular graphics pipeline never spuriously wakes `screens_only`
/// workers, and each push wakes only one worker instead of a thundering herd.
static AVAILABLE_ANY: Condvar = Condvar::new();
static AVAILABLE_SCREEN: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let is_screen = priority == REQUESTED
        && ((p.screen && !screen_budget().is_zero()) || p.compute);
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        if is_screen {
            AVAILABLE_SCREEN.notify_one();
            AVAILABLE_ANY.notify_one();
        } else {
            AVAILABLE_ANY.notify_one();
        }
    }
}

/// Workers that make requested compute and screen passes alone, besides the
/// general workers (idle at 0% CPU when the compute/screen queues are empty,
/// and parallelize bursts of new compute shaders immediately on arrival).
const SCREEN_WORKERS: usize = 4;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let cond = if screens_only { &AVAILABLE_SCREEN } else { &AVAILABLE_ANY };
    loop {
        if let Some(p) = queue.pop(screens_only, slow_limit()) {
            return p;
        }
        queue = cond.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count(
            std::env::var("VICTORY_PIPELINE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
        );
        tracing::info!(workers, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        guard_start();
        for i in 0..workers + screens {
            if spawn_worker(i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others.
fn spawn_worker(screens_only: bool) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{slot}"))
        .spawn(move || {
            WORKER_SLOT.set(slot);
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself
            // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
            let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                {
                    // (If the compiler crashes in here this thread never
                    // returns: `lost` does what follows for it.)
                    let _compile = Compile::begin(slot, &p, screens_only);
                    p.make();
                }
                if p.was_slow.load(Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now -= 1;
                    AVAILABLE_ANY.notify_one();
                }
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    super::library::save(false);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            slow_this_run = super::library::SLOW_NOW.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline the compiler crashed on is not made again: no compile.
    #[test]
    fn a_pipeline_on_the_bad_list_is_not_compiled() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        let before = SKIPPED_BAD.load(Ordering::Relaxed);
        p.make();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(SKIPPED_BAD.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    /// A compute pipeline that is never made is waited for until its own
    /// limit is spent, then no more, frame after frame; the threads of one
    /// frame that wait side by side count once.
    #[test]
    fn a_compute_pipeline_that_stays_being_made_is_not_waited_for_without_end() {
        let Some(each) = compute_each() else { return };
        let budget = Duration::from_millis(40);
        let mut p = Pending::new(Vec::new(), None);
        p.compute = true;
        // Never queued, so never made.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    wait_in_bucket(
                        &p,
                        2,
                        WaitSpec {
                            frame: u64::MAX - 200,
                            budget,
                            shared: false,
                            ignore_frame_spent: false,
                            abort_on_timeout: false,
                            compute: true,
                            screen: false,
                        },
                    )
                });
            }
        });
        let one = Duration::from_micros(p.waited_us.load(Ordering::Relaxed));
        assert!(
            one >= Duration::from_millis(20) && one < Duration::from_millis(100),
            "counted {one:?} for one frame of 40 ms"
        );
        // 20 ms of its limit left: that is all it gets.
        p.waited_us.store(
            each.saturating_sub(Duration::from_millis(20)).as_micros() as u64,
            Ordering::Relaxed,
        );
        let started = Instant::now();
        wait_in_bucket(
            &p,
            2,
            WaitSpec {
                frame: u64::MAX - 199,
                budget: Duration::from_millis(500),
                shared: false,
                ignore_frame_spent: false,
                abort_on_timeout: false,
                compute: true,
                screen: false,
            },
        );
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "past its own limit: {:?}",
            started.elapsed()
        );
        for frame in [u64::MAX - 198, u64::MAX - 197] {
            let started = Instant::now();
            wait_in_bucket(
                &p,
                2,
                WaitSpec {
                    frame,
                    budget: Duration::from_millis(500),
                    shared: false,
                    ignore_frame_spent: false,
                    abort_on_timeout: false,
                    compute: true,
                    screen: false,
                },
            );
            assert!(
                started.elapsed() < Duration::from_millis(10),
                "waited again in frame {frame}"
            );
        }
    }

    /// 请求态计算管线严格优先于全屏 Pass 与普通图形 PSO；预热态计算管线优先于图形预热。
    #[test]
    fn compute_pipelines_preempt_screen_and_graphics_in_queue() {
        let make_pending = |screen: bool, compute: bool| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            p.compute = compute;
            Arc::new(p)
        };
        let early_gfx = make_pending(false, false);
        let early_cs = make_pending(false, true);
        let req_gfx = make_pending(false, false);
        let req_screen = make_pending(true, false);
        let req_cs = make_pending(false, true);

        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&early_gfx, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&early_cs, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&req_gfx, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&req_screen, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&req_cs, REQUESTED, false), Some(true));

        // 严格顺序：`req_cs` > `req_screen` > `req_gfx` > `early_cs` > `early_gfx`。
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &req_cs));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &req_screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &req_gfx));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early_cs));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early_gfx));
        assert!(queue.pop(false, 1).is_none());
    }

    /// 等待线程就地窃取仍在队列中的计算管线：置 `MAKING`、防 worker 重复领走，且未入队项不可被窃取。
    #[test]
    fn queue_steal_claims_pending_compute_once_and_skips_worker_duplicate() {
        let make_compute = || {
            let mut p = Pending::new(Vec::new(), None);
            p.compute = true;
            Arc::new(p)
        };
        let not_queued = make_compute();
        let req_cs = make_compute();
        let promoted_cs = make_compute();
        let gfx = Arc::new(Pending::new(Vec::new(), None));

        let mut queue = Queue::new();
        assert!(!queue.steal(&not_queued));

        assert_eq!(queue.push_as(&promoted_cs, EARLY, true), Some(true));
        assert_eq!(queue.push_as(&promoted_cs, REQUESTED, true), Some(false));
        assert_eq!(queue.push_as(&req_cs, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&gfx, REQUESTED, false), Some(true));

        // 窃取 `req_cs` 与 `promoted_cs` 各成功一次，二次窃取返回 false。
        assert!(queue.steal(&req_cs));
        assert!(!queue.steal(&req_cs));
        assert_eq!(req_cs.queue_state.load(Ordering::Relaxed), MAKING);

        assert!(queue.steal(&promoted_cs));
        assert!(!queue.steal(&promoted_cs));
        assert_eq!(promoted_cs.queue_state.load(Ordering::Relaxed), MAKING);

        // worker 消费时跳过已被窃取的条目（包括 `slow` 中的旧引用），只拿到 `gfx`。
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &gfx));
        assert!(queue.pop(false, 1).is_none());
    }

    /// 等待线程调用 `try_steal_and_compile_with` 就地完成编译并精准归还 `waiting` 计数。
    #[test]
    fn try_steal_and_compile_runs_inline_and_restores_waiting() {
        let mut p = Pending::new(Vec::new(), None);
        p.compute = true;
        let p = Arc::new(p);

        let queue_lock = Mutex::new(Queue::new());
        let waiting = AtomicU64::new(0);
        {
            let mut queue = queue_lock.lock().unwrap();
            assert_eq!(queue.push_as(&p, REQUESTED, false), Some(true));
            waiting.fetch_add(1, Ordering::Relaxed);
        }
        assert!(try_steal_and_compile_with(&queue_lock, &waiting, &p, false));
        assert!(matches!(p.made.get(), Some(None)));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
        assert_eq!(waiting.load(Ordering::Relaxed), 0);
        // 二次尝试不再窃取，计数保持为 0。
        assert!(!try_steal_and_compile_with(&queue_lock, &waiting, &p, false));
        assert_eq!(waiting.load(Ordering::Relaxed), 0);
    }

    /// 首次遭遇晚到计算管线对齐 5000ms（受 `compute_budget` 封顶）、免扣同帧 `SPENT[2]`，
    /// 跨 `F/F+1` 帧仍共享未耗尽的首次放宽额度，超时后立即降 0ms 防连续硬卡；
    /// 关键计算管线（前 180 帧/头模）始终完整保留 `compute_budget` 且免扣 `SPENT[2]`。
    #[test]
    fn compute_wait_policy_relaxes_first_encounter_and_suppresses_repeat_stalls() {
        let full = Duration::from_millis(5_000);
        let full_10s = Duration::from_millis(10_000);
        let late = Duration::from_millis(400);

        // 关键计算管线（前 180 帧 / 头模）：始终满额、独占且免扣 `SPENT[2]`，不受 `timed_out_before` 影响。
        assert_eq!(
            compute_wait_policy(true, Duration::ZERO, false, full, late, true),
            ComputeWaitDecision {
                budget: full,
                shared: false,
                ignore_frame_spent: true,
            }
        );
        assert_eq!(
            compute_wait_policy(true, full, true, full, late, true),
            ComputeWaitDecision {
                budget: full,
                shared: false,
                ignore_frame_spent: true,
            }
        );

        // 首次遭遇晚到计算管线：对齐 5000ms（在 10s 配置下也为 5000ms），独占且免扣 `SPENT[2]`。
        assert_eq!(
            compute_wait_policy(false, Duration::ZERO, false, full, late, true),
            ComputeWaitDecision {
                budget: Duration::from_millis(FIRST_COMPUTE_WAIT_MIN_MS),
                shared: false,
                ignore_frame_spent: true,
            }
        );
        assert_eq!(
            compute_wait_policy(false, Duration::ZERO, false, full_10s, late, true),
            ComputeWaitDecision {
                budget: Duration::from_millis(FIRST_COMPUTE_WAIT_MIN_MS),
                shared: false,
                ignore_frame_spent: true,
            }
        );
        // 首次编译期间已累计部分等待（如跨 `F/F+1`），仍享有剩余 5000ms 放宽额度。
        assert_eq!(
            compute_wait_policy(false, Duration::from_millis(1_200), false, full, late, true),
            ComputeWaitDecision {
                budget: Duration::from_millis(3_800),
                shared: false,
                ignore_frame_spent: true,
            }
        );
        // 若 `compute_budget` 低于 5000ms，则按 `compute_budget` 封顶。
        assert_eq!(
            compute_wait_policy(false, Duration::ZERO, false, Duration::from_millis(1_200), late, true),
            ComputeWaitDecision {
                budget: Duration::from_millis(1_200),
                shared: false,
                ignore_frame_spent: true,
            }
        );

        // 未标记超时且已满放宽下限时回退常规 `late` 共享预算；一旦标记超时则直接 0ms。
        assert_eq!(
            compute_wait_policy(false, full, false, full, late, true),
            ComputeWaitDecision {
                budget: late,
                shared: true,
                ignore_frame_spent: false,
            }
        );
        assert_eq!(
            compute_wait_policy(false, Duration::ZERO, true, full, late, true),
            ComputeWaitDecision {
                budget: Duration::ZERO,
                shared: false,
                ignore_frame_spent: false,
            }
        );

        // 关闭计算等待时一律 0ms。
        assert_eq!(
            compute_wait_policy(false, Duration::ZERO, false, Duration::ZERO, late, true),
            ComputeWaitDecision {
                budget: Duration::ZERO,
                shared: false,
                ignore_frame_spent: false,
            }
        );
    }

    /// 跨 `F/F+1` 帧的兄弟录制线程等待处于 `MAKING` 的首次计算管线时，
    /// 即使 `SPENT[2]` 已被同帧其他管线耗尽，也不被提前截断且随编译完成同步唤醒。
    #[test]
    fn sibling_threads_across_frames_finish_first_compute_without_spent_deduction() {
        let mut p = Pending::new(Vec::new(), None);
        p.compute = true;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        let frame_f = 500u64;
        // 模拟同帧 `F` 已有无关计算管线先花掉 400ms 的 `SPENT[2]`。
        let spent_of = Mutex::new((frame_f, Duration::from_millis(400)));
        let spent_ref = &spent_of;
        let relaxed_floor = Duration::from_millis(250);

        std::thread::scope(|s| {
            let p_done = Arc::clone(&p);
            s.spawn(move || {
                // 编译耗时超过常规 `late` 阈值，但在 `relaxed_floor` 之内。
                std::thread::sleep(Duration::from_millis(80));
                p_done.make();
            });

            let p_f = Arc::clone(&p);
            let h_f = s.spawn(move || {
                let d = compute_wait_policy(
                    false,
                    Duration::from_micros(p_f.waited_us.load(Ordering::Relaxed)),
                    p_f.timed_out.load(Ordering::Acquire),
                    relaxed_floor,
                    Duration::from_millis(20),
                    true,
                );
                assert_eq!(d.budget, relaxed_floor);
                assert!(d.ignore_frame_spent);
                wait_in_bucket_on(
                    &p_f,
                    spent_ref,
                    WaitSpec {
                        frame: frame_f,
                        budget: d.budget,
                        shared: d.shared,
                        ignore_frame_spent: d.ignore_frame_spent,
                        abort_on_timeout: true,
                        compute: true,
                        screen: false,
                    },
                );
                p_f.made.get().is_some()
            });

            let p_f1 = Arc::clone(&p);
            let h_f1 = s.spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                let d = compute_wait_policy(
                    false,
                    Duration::from_micros(p_f1.waited_us.load(Ordering::Relaxed)),
                    p_f1.timed_out.load(Ordering::Acquire),
                    relaxed_floor,
                    Duration::from_millis(20),
                    true,
                );
                assert_eq!(d.budget, relaxed_floor);
                assert!(d.ignore_frame_spent);
                wait_in_bucket_on(
                    &p_f1,
                    spent_ref,
                    WaitSpec {
                        frame: frame_f + 1,
                        budget: d.budget,
                        shared: d.shared,
                        ignore_frame_spent: d.ignore_frame_spent,
                        abort_on_timeout: true,
                        compute: true,
                        screen: false,
                    },
                );
                p_f1.made.get().is_some()
            });

            assert!(h_f.join().unwrap(), "frame F thread should observe completed pipeline");
            assert!(h_f1.join().unwrap(), "frame F+1 sibling thread should observe completed pipeline");
        });
        assert!(!p.timed_out.load(Ordering::Acquire));
    }

    /// 永不完成的异常计算管线等满一次放宽上限后置 `timed_out`，
    /// 立刻唤醒跨帧兄弟线程，且后续帧直接返回 0ms 不再重复卡顿。
    #[test]
    fn hung_compute_marks_timed_out_wakes_sibling_and_skips_next_frames() {
        let mut p = Pending::new(Vec::new(), None);
        p.compute = true;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        let spent_of = Mutex::new((u64::MAX, Duration::ZERO));
        let spent_ref = &spent_of;
        let floor = Duration::from_millis(60);

        let sibling_elapsed = std::thread::scope(|s| {
            let p1 = Arc::clone(&p);
            let h1 = s.spawn(move || {
                wait_in_bucket_on(
                    &p1,
                    spent_ref,
                    WaitSpec {
                        frame: 700,
                        budget: floor,
                        shared: false,
                        ignore_frame_spent: true,
                        abort_on_timeout: true,
                        compute: true,
                        screen: false,
                    },
                );
                mark_compute_timed_out_if_exhausted(&p1, floor);
            });

            let p2 = Arc::clone(&p);
            let h2 = s.spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                let started = Instant::now();
                wait_in_bucket_on(
                    &p2,
                    spent_ref,
                    WaitSpec {
                        frame: 701,
                        budget: Duration::from_millis(500),
                        shared: false,
                        ignore_frame_spent: true,
                        abort_on_timeout: true,
                        compute: true,
                        screen: false,
                    },
                );
                started.elapsed()
            });

            h1.join().unwrap();
            h2.join().unwrap()
        });

        assert!(p.timed_out.load(Ordering::Acquire));
        assert!(
            sibling_elapsed < Duration::from_millis(250),
            "sibling should wake promptly on timed_out instead of waiting 500ms: {sibling_elapsed:?}"
        );
        let next = compute_wait_policy(
            false,
            Duration::from_micros(p.waited_us.load(Ordering::Relaxed)),
            p.timed_out.load(Ordering::Acquire),
            Duration::from_millis(5_000),
            Duration::from_millis(400),
            true,
        );
        assert_eq!(next.budget, Duration::ZERO);
    }
}
