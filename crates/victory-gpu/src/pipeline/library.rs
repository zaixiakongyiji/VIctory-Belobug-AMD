//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.
//!
//! A save holds the library alone while it asks the size of and writes out
//! all of it (1.3 to 1.5 GB), and a pipeline made meanwhile waited to be
//! stored before it was handed out: 270 to 660 s of a run had frames over
//! 200 ms, nearly all while pipelines were being made (`docs/findings.md`).
//! `VICTORY_LIBRARY_STORE_LATER=1` hands such a pipeline out at once and
//! stores it with the save ([`store_later`]); `VICTORY_LIBRARY=0` keeps no
//! library at all ([`library`]); `VICTORY_LIBRARY_SAVE_S` sets how often a
//! save may come ([`save_every`]). All three off or unset: as before.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder the library is kept in.
pub(super) fn folder() -> Option<PathBuf> {
    DIR.get().cloned()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every [`save_every`]).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

/// `Blob` 的磁盘来源，用于决定是否触发旧库无损迁移以及是否计入映射下文件替换。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlobSource {
    None,
    /// 当前翻译指纹对应的 `host-pipelines-<hash>.bin`。
    Hashed,
    /// 旧版未分指纹的 `host-pipelines.bin`。
    Legacy,
}

impl Blob {
    /// 读取或映射单个库文件路径；文件不存在或为空时返回 `Blob::None`。
    fn from_path(path: &std::path::Path) -> Blob {
        if mapped()
            && let Some(file) = Mapped::open(path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    /// 加载翻译指纹 `hash` 对应的库文件：
    /// 1. 先尝试将残留的 `host-pipelines-<hash>.next` 就位并读取 `host-pipelines-<hash>.bin`；
    /// 2. 若目标文件仍不存在或为空，则尝试合并旧版 `host-pipelines.next` 并回退读取 `host-pipelines.bin`。
    fn of_hash(dir: &std::path::Path, hash: &str) -> (Blob, BlobSource) {
        let hashed = library_path(dir, hash);
        let hashed_next = next_path(dir, hash);
        if hashed_next.exists() && std::fs::rename(&hashed_next, &hashed).is_err() {
            tracing::warn!(
                hash,
                "the host pipeline library saved last could not take the old one's place"
            );
        }
        let blob = Blob::from_path(&hashed);
        if !blob.is_empty() {
            return (blob, BlobSource::Hashed);
        }

        let legacy = dir.join(LEGACY_LIBRARY_FILE);
        let legacy_next = dir.join(LEGACY_NEXT_FILE);
        if legacy_next.exists() && std::fs::rename(&legacy_next, &legacy).is_err() {
            tracing::warn!("the legacy host pipeline library saved last could not take the old one's place");
        }
        let legacy_blob = Blob::from_path(&legacy);
        if !legacy_blob.is_empty() {
            return (legacy_blob, BlobSource::Legacy);
        }

        (Blob::None, BlobSource::None)
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }

    fn is_empty(&self) -> bool {
        self.bytes().is_empty()
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0 {
        text.push_str("; its file is not mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    // SAFETY: the view lives as long as the library, which is never dropped.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let work = move || {
        // SAFETY: the view lives as long as the library, which is never
        // dropped. Unlocking pages that are not locked fails, as expected,
        // and takes them out of the working set: the documented way to let
        // pages of a mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library.
    _blob: Blob,
    /// 当前进程着色器翻译指纹的前 16 位小写十六进制标识。
    hash: String,
    /// 本轮是否直接映射了 `host-pipelines-<hash>.bin`（仅此时就地保存才会替换映射下的底层文件）。
    replaces_mapped_file: bool,
    /// Pipelines stored since the last save.
    added: AtomicU64,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are an atomic and a lock.
unsafe impl Sync for Library {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

/// 旧版未按翻译指纹隔离的库文件名（只读兜底与无损迁移来源，永不主动删除）。
const LEGACY_LIBRARY_FILE: &str = "host-pipelines.bin";
const LEGACY_NEXT_FILE: &str = "host-pipelines.next";
/// 按着色器翻译指纹隔离的库文件名前缀与长度（`host-pipelines-<16位小写十六进制>.{bin,next,tmp}`）。
const LIBRARY_PREFIX: &str = "host-pipelines-";
const HASH_LEN: usize = 16;
/// 磁盘上保留的最近翻译指纹库文件数量上限。
const KEPT: usize = 3;
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 100_000;

/// 取 32 字节着色器翻译指纹的前 8 字节，格式化为 16 位小写十六进制字符串。
fn translation_hash_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(HASH_LEN);
    for &byte in &digest[..8] {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// 校验字符串是否为合法的 16 位小写十六进制翻译指纹。
fn is_valid_hash(hash: &str) -> bool {
    hash.len() == HASH_LEN && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn library_path(dir: &std::path::Path, hash: &str) -> PathBuf {
    dir.join(format!("{LIBRARY_PREFIX}{hash}.bin"))
}

fn next_path(dir: &std::path::Path, hash: &str) -> PathBuf {
    dir.join(format!("{LIBRARY_PREFIX}{hash}.next"))
}

fn tmp_path(dir: &std::path::Path, hash: &str) -> PathBuf {
    dir.join(format!("{LIBRARY_PREFIX}{hash}.tmp"))
}

/// 严格解析 `host-pipelines-<16位小写十六进制>.{bin,next,tmp}` 文件名。
/// 不符合该格式的共享缓存文件或旧版 `host-pipelines.bin` 一律返回 `None`。
fn parse_hashed_library_name(file_name: &str) -> Option<(&str, &str)> {
    let rest = file_name.strip_prefix(LIBRARY_PREFIX)?;
    let (hash, ext) = rest.split_once('.')?;
    if !is_valid_hash(hash) {
        return None;
    }
    match ext {
        "bin" | "next" | "tmp" => Some((hash, ext)),
        _ => None,
    }
}

/// 将已通过 `CreatePipelineLibrary` 校验的旧版 `host-pipelines.bin` 无损落盘为
/// `host-pipelines-<hash>.bin`，不修改、截断或删除正在被映射的旧文件 inode。
fn migrate_legacy_library(dir: &std::path::Path, hash: &str, fallback_bytes: &[u8]) -> std::io::Result<()> {
    let legacy = dir.join(LEGACY_LIBRARY_FILE);
    let target = library_path(dir, hash);

    // 若目标路径恰好为 0 字节空文件，先移除空占位文件以便 hard_link 成功。
    if std::fs::metadata(&target).is_ok_and(|m| m.len() == 0) {
        let _ = std::fs::remove_file(&target);
    }

    if std::fs::hard_link(&legacy, &target).is_ok() {
        return Ok(());
    }

    // 硬链接不可用时回退为复制到独立临时文件再原子重命名。
    migrate_via_temp_file(&legacy, &target, fallback_bytes)
}

fn migrate_via_temp_file(
    legacy: &std::path::Path,
    target: &std::path::Path,
    fallback_bytes: &[u8],
) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".migrate-{}-{n}.tmp", std::process::id()));
    let tmp = target.with_file_name(name);

    let copied = std::fs::copy(legacy, &tmp)
        .map(|_| ())
        .or_else(|_| std::fs::write(&tmp, fallback_bytes));
    let res = copied.and_then(|()| std::fs::rename(&tmp, target));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// 清理 `dir` 中超出 `kept` 上限的旧翻译指纹库文件及其残留 `.next`/`.tmp`。
/// 仅处理严格匹配 `host-pipelines-<16位小写十六进制>.{bin,next,tmp}` 的文件，
/// 始终保留 `current_hash`，绝不触碰旧版 `host-pipelines.bin` 及共享缓存文件。
fn prune_old_libraries(dir: &std::path::Path, current_hash: &str, kept: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut bins: Vec<(String, std::time::SystemTime)> = Vec::new();
    let mut sidecars: Vec<(String, PathBuf)> = Vec::new();

    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some((hash, ext)) = parse_hashed_library_name(name) else {
            continue;
        };
        match ext {
            "bin" => {
                let modified = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                bins.push((hash.to_owned(), modified));
            }
            "next" | "tmp" => sidecars.push((hash.to_owned(), entry.path())),
            _ => {}
        }
    }

    let has_current_bin = bins.iter().any(|(h, _)| h == current_hash);
    let mut others: Vec<_> = bins.into_iter().filter(|(h, _)| h != current_hash).collect();
    // 按最后修改时间降序保留最新文件，时间相同时按 hash 降序保证结果确定。
    others.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    let other_limit = if has_current_bin {
        kept.saturating_sub(1)
    } else {
        kept
    };

    let mut keep = HashSet::with_capacity(kept + 1);
    keep.insert(current_hash.to_owned());
    for (hash, _) in others.iter().take(other_limit) {
        keep.insert(hash.clone());
    }

    for (hash, _) in others.iter().skip(other_limit) {
        let path = library_path(dir, hash);
        if let Err(e) = std::fs::remove_file(&path) {
            tracing::debug!(path = %path.display(), error = %e, "could not remove old host pipeline library");
        }
    }
    for (hash, path) in sidecars {
        if !keep.contains(&hash) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// The host's pipeline library, made on first use.
///
/// `VICTORY_LIBRARY=0`: none, said once. Every pipeline is then made
/// ([`pipeline`]), nothing is saved, the early and slow lists included
/// ([`save`]), and there are no pages to let go ([`trim`]): for measuring
/// the run's memory and frames without the library.
fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            if std::env::var_os("VICTORY_LIBRARY").is_some_and(|v| v == "0") {
                tracing::info!("no host pipeline library (VICTORY_LIBRARY=0): pipelines not kept");
                return None;
            }
            let _opening = crate::timeline::span("pipeline: open the host pipeline library");
            let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
            let hash = translation_hash_hex(&crate::shader_cache::translation());
            let library = match DIR.get() {
                Some(dir) => open_in_dir(&device, dir, &hash),
                None => open(&device, Blob::None, BlobSource::None, None, hash),
            };
            if library.is_none() {
                tracing::warn!("no host pipeline library: pipelines are not kept");
            }
            library
        })
        .as_ref()
}

/// 从 `dir` 加载指定 `hash` 的库文件，并在校验与可能的旧库无损迁移完成后淘汰超额陈旧版本。
fn open_in_dir(device: &ID3D12Device1, dir: &std::path::Path, hash: &str) -> Option<Library> {
    let (blob, source) = Blob::of_hash(dir, hash);
    let library = open(device, blob, source, Some(dir), hash.to_owned())?;
    prune_old_libraries(dir, hash, KEPT);
    Some(library)
}

/// 校验并加载 `blob`：若来自旧版 `host-pipelines.bin` 且被 `make` 接受，立即无损落盘为
/// `host-pipelines-<hash>.bin`；若被拒绝则不迁移并释放 `blob`，回退创建空库。
/// 返回 `(library, held_blob, replaces_mapped_file)`。
fn load_and_migrate<L, E: std::fmt::Display>(
    blob: Blob,
    source: BlobSource,
    dir: Option<&std::path::Path>,
    hash: &str,
    make: impl Fn(&[u8]) -> Result<L, E>,
) -> Option<(L, Blob, bool)> {
    if !blob.is_empty() {
        match make(blob.bytes()) {
            Ok(library) => {
                let is_mapped = matches!(blob, Blob::Mapped(_));
                if source == BlobSource::Legacy
                    && let Some(dir) = dir
                {
                    match migrate_legacy_library(dir, hash, blob.bytes()) {
                        Ok(()) => tracing::info!(
                            hash,
                            bytes = blob.bytes().len(),
                            "migrated legacy host pipeline library"
                        ),
                        Err(e) => tracing::warn!(
                            hash,
                            error = %e,
                            "could not migrate legacy host pipeline library"
                        ),
                    }
                }
                // 仅当本轮直接映射目标 `host-pipelines-<hash>.bin` 时，就地保存才会替换映射下的文件。
                let replaces_mapped_file = is_mapped && source == BlobSource::Hashed;
                return Some((library, blob, replaces_mapped_file));
            }
            Err(e) => tracing::info!(error = %e, "host pipeline library rejected; starting an empty one"),
        }
    } else {
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    let library = make(&[]).ok()?;
    Some((library, Blob::None, false))
}

/// The library in `blob`, or an empty one if the host rejects the blob (an
/// adapter or driver change, damage).
fn open(
    device: &ID3D12Device1,
    blob: Blob,
    source: BlobSource,
    dir: Option<&std::path::Path>,
    hash: String,
) -> Option<Library> {
    let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
        // SAFETY: the bytes outlive the library (kept beside it).
        unsafe {
            device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast()
        }
    };
    let (library, blob, replaces_mapped_file) = load_and_migrate(blob, source, dir, &hash, make)?;
    if !blob.is_empty() {
        let bytes = blob.bytes().len();
        BLOB.store(bytes as u64, Ordering::Relaxed);
        tracing::info!(
            hash = %hash,
            bytes,
            mapped = matches!(blob, Blob::Mapped(_)),
            migrated = source == BlobSource::Legacy,
            "host pipeline library loaded"
        );
        if let Blob::Mapped(file) = &blob {
            VIEW[1].store(file.len, Ordering::Relaxed);
            VIEW[0].store(file.at.Value as usize, Ordering::Relaxed);
            LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        }
    }
    Some(Library {
        library,
        _blob: blob,
        hash,
        replaces_mapped_file,
        added: AtomicU64::new(0),
        saving: RwLock::new(()),
    })
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored.
pub(crate) fn pipeline(
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let create = || {
        let _creating = crate::timeline::span("pipeline: create a PSO in the driver");
        create()
    };
    let wide = HSTRING::from(name);
    let Some(library) = library() else {
        MADE.fetch_add(1, Ordering::Relaxed);
        return create();
    };
    let began = std::time::Instant::now();
    let loaded = {
        let mut loading = crate::timeline::span("pipeline: acquire library load guards");
        let _all = one_call();
        let _one = same_name(name);
        let _call = call("load", name);
        loading.next("pipeline: load a PSO from the driver library");
        load(&library.library, PCWSTR(wide.as_ptr()))
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        let _call = call("make", name);
        create()?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let mut storing = crate::timeline::span("pipeline: acquire library store guards");
    let _all = one_call();
    if stores_later() {
        let made = Later(wide, pso.clone());
        let stored = |Later(wide, pso)| store(library, &wide, &pso);
        store_or_defer(&library.saving, &LATER, made, stored);
        return Ok(pso);
    }
    let _stores = library.saving.read().unwrap_or_else(|e| e.into_inner());
    storing.next("pipeline: store a PSO in the driver library");
    store(library, &wide, &pso);
    Ok(pso)
}

/// Stores `pso` as `wide`; the caller holds [`one_call`] and a read of
/// `saving`, in that order.
fn store(library: &Library, wide: &HSTRING, pso: &ID3D12PipelineState) {
    let _call = call("store", &wide.to_string_lossy());
    // SAFETY: a live pipeline; a name already stored (a description that
    // differs, or one made twice at once) is refused, which leaves the
    // library as it was.
    if unsafe { library.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok() {
        library.added.fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether a pipeline made while a save holds the library is handed out at
/// once and stored by the save ([`store_later`]) instead of waiting for it.
/// Off by default; `VICTORY_LIBRARY_STORE_LATER=1` turns it on. With
/// `VICTORY_LIBRARY_LOCK=1` it changes nothing: a save holds [`one_call`]
/// throughout, and the store waits on that first.
fn stores_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_STORE_LATER").is_some_and(|v| v == "1"))
}

/// A pipeline made while a save held the library, with its name: stored by
/// the next save ([`store_later`]).
struct Later(HSTRING, ID3D12PipelineState);
// SAFETY: D3D12 objects are free-threaded; it is only moved into and out
// of `LATER`.
unsafe impl Send for Later {}

static LATER: Mutex<Vec<Later>> = Mutex::new(Vec::new());
static LATER_PENDING: AtomicBool = AtomicBool::new(false);

/// Stores `item` under a read of `saving`, or, while a save holds it alone,
/// puts it in `later` without waiting.
fn store_or_defer<T>(saving: &RwLock<()>, later: &Mutex<Vec<T>>, item: T, store: impl FnOnce(T)) {
    let _stores = match saving.try_read() {
        Ok(stores) => stores,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            later.lock().unwrap_or_else(|e| e.into_inner()).push(item);
            LATER_PENDING.store(true, Ordering::Release);
            return;
        }
    };
    store(item);
}

/// Takes everything in `later` and stores each under `locks` (nothing taken
/// when there is nothing to store). What a store refuses is dropped.
fn drain<T, G>(later: &Mutex<Vec<T>>, locks: impl FnOnce() -> G, mut store: impl FnMut(T)) {
    let items = std::mem::take(&mut *later.lock().unwrap_or_else(|e| e.into_inner()));
    if items.is_empty() {
        return;
    }
    let _locks = locks();
    for item in items {
        store(item);
    }
}

/// Stores the pipelines a save kept waiting ([`stores_later`]), under
/// [`one_call`] then a read of `saving`, as [`pipeline`] does. A name
/// stored meanwhile (made again by another thread) is refused, as there.
fn store_later(library: &Library) {
    if !LATER_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    let locks = || {
        let all = one_call();
        let stores = library.saving.read();
        (all, stores.unwrap_or_else(|e| e.into_inner()))
    };
    let stored = |Later(wide, pso)| store(library, &wide, &pso);
    drain(&LATER, locks, stored);
}

/// How often a save may come: `VICTORY_LIBRARY_SAVE_S` seconds, 20 by
/// default and at least 5 (each writes the whole library).
fn save_every() -> std::time::Duration {
    static EVERY: OnceLock<std::time::Duration> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let value = std::env::var("VICTORY_LIBRARY_SAVE_S").ok();
        std::time::Duration::from_secs(save_seconds(value.as_deref()))
    })
}

fn save_seconds(value: Option<&str>) -> u64 {
    let seconds = value.and_then(|v| v.trim().parse().ok());
    seconds.unwrap_or(20).max(5)
}

/// 判断本次就地保存是否替换了当前内存映射依赖的底层文件。
fn should_count_replaced(in_place: bool, replaces_mapped_file: bool, mapped_view_active: bool) -> bool {
    in_place && replaces_mapped_file && mapped_view_active
}

/// Writes the library and the early list if pipelines were added since the
/// last save and [`save_every`] has passed (or `now`). With no library
/// (`VICTORY_LIBRARY=0`) nothing is written, the early and slow lists
/// neither.
///
/// The pipelines kept waiting by a save ([`store_later`]) are stored first,
/// and again once the save lets the library go: one kept waiting by a save
/// that returns early is stored by the next. Not before the interval is
/// looked at: the workers call this after every pipeline, and would wait
/// there for a save that holds the library.
pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let (Some(dir), Some(library)) = (DIR.get(), library()) else { return };
    if !now {
        if !USED_CHANGED.load(Ordering::Relaxed)
            && library.added.load(Ordering::Relaxed) == 0
            && !LATER_PENDING.load(Ordering::Relaxed)
        {
            return;
        }
        let last_ms = LAST_MS.load(Ordering::Relaxed);
        let now_ms = crate::host::now_ms();
        if last_ms != 0 && now_ms.saturating_sub(last_ms) < save_every().as_millis() as u64 {
            return;
        }
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !now && last.is_some_and(|t| t.elapsed() < save_every()) {
            return;
        }
        *last = Some(std::time::Instant::now());
        LAST_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    }
    let _saving = crate::timeline::span("pipeline: save the library and early list");
    store_later(library);
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    let tmp = tmp_path(dir, &library.hash);
    // The bytes of the library written to `tmp`; 0 when no pipeline was
    // added: the library on disk is then what it was, and only the early
    // list is written (a title pipeline first drawn with wrote all 1,352 MB
    // of the library again: run 60's second save).
    let bytes = {
        let _all = one_call();
        // No store between asking the size and writing; loads go on.
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        let added = library.added.load(Ordering::Relaxed);
        if !USED_CHANGED.swap(false, Ordering::Relaxed) && added == 0 {
            return;
        }
        if added == 0 {
            0
        } else {
            // SAFETY: a plain query.
            let size = unsafe { library.library.GetSerializedSize() };
            let _call = call("serialise", "the whole library");
            let _writing = crate::timeline::span("pipeline: serialize the library to disk");
            if let Err(e) = serialise(&library.library, &tmp, size) {
                tracing::warn!(error = %e, "host pipeline library not serialised");
                let _ = std::fs::remove_file(&tmp);
                return;
            }
            library.added.store(0, Ordering::Relaxed);
            SAVED.store(size as u64, Ordering::Relaxed);
            size
        }
    };
    store_later(library);
    // Through `used`: a process that asked for none yet (`victory shaders`)
    // must not write the earlier runs' list over with nothing.
    let used: Vec<String> = used_lock().read().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
    let library_written = if bytes > 0 {
        replace_library_hash(dir, &library.hash, &tmp)
    } else {
        Ok(false)
    };
    if bytes > 0
        && let Ok(replaced_in_place) = library_written
    {
        // 仅当目标成功就地覆盖且无对应 `.next` 残留时，才视作就地替换。
        let in_place = replaced_in_place && !next_path(dir, &library.hash).exists();
        if should_count_replaced(in_place, library.replaces_mapped_file, VIEW[0].load(Ordering::Relaxed) != 0) {
            REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
            REPLACED[0].fetch_add(1, Ordering::Relaxed);
        }
        crate::host::trail(|| {
            format!(
                "pipeline library: saved {bytes} bytes, {}",
                if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
            )
        });
        prune_old_libraries(dir, &library.hash, KEPT);
    }
    let slow: Vec<String> = slow_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(key, ms)| format!("{key} {ms}"))
        .collect();
    let written = library_written
        .map(|_| ())
        .and_then(|()| write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes()))
        .and_then(|()| write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()));
    match written {
        Ok(()) => tracing::info!(
            hash = %library.hash,
            bytes,
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            slow_this_run = SLOW_NOW.load(Ordering::Relaxed),
            new_static_samplers = super::sampler_order::NEW.load(Ordering::Relaxed),
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    // Fallible: an infallible buffer of the library's whole size aborted
    // the process when the file could not be mapped (upstream `321a4bc1`,
    // about 1.7 GB of pipeline machine code). The pipelines stay counted
    // as added, and a later save tries again.
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    bytes.resize(size, 0);
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// 将已写入的临时库文件 `tmp` 替换到 `host-pipelines-<hash>.bin`；
/// 若系统拒绝覆盖正在映射的文件，则暂存为 `host-pipelines-<hash>.next` 供下次启动就位。
/// 返回 `Ok(true)` 表示已就地覆盖 `.bin`，`Ok(false)` 表示暂存为 `.next`。
fn replace_library_hash(dir: &std::path::Path, hash: &str, tmp: &std::path::Path) -> std::io::Result<bool> {
    let target = library_path(dir, hash);
    let next = next_path(dir, hash);
    match std::fs::rename(tmp, &target) {
        Ok(()) => {
            // 成功就地覆盖 `.bin` 后清理可能遗留的旧 `.next`，避免下次启动被旧文件反覆盖。
            if next.exists() {
                let _ = std::fs::remove_file(&next);
            }
            Ok(true)
        }
        Err(_) => std::fs::rename(tmp, &next).map(|()| false),
    }
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// How long each title pipeline that took long to make took, in ms (beside
/// the early list; a key may be there more than once).
const SLOW_FILE: &str = "slow-pipelines.txt";
/// A pipeline that takes this long is one ([`slow`]).
pub(crate) const SLOW_MS: u64 = 1000;
static SLOW: OnceLock<RwLock<std::collections::HashMap<String, u64>>> = OnceLock::new();
/// Title pipelines that took [`SLOW_MS`] or longer to make in this run (with
/// the driver's cache answering, a handful: `sampler_order`).
pub(crate) static SLOW_NOW: AtomicU64 = AtomicU64::new(0);

fn slow_lock() -> &'static RwLock<std::collections::HashMap<String, u64>> {
    SLOW.get_or_init(|| {
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(SLOW_FILE)).ok()).unwrap_or_default();
        RwLock::new(
            listed
                .lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(key, ms)| Some((key.to_owned(), ms.parse().ok()?)))
                .collect(),
        )
    })
}

/// Whether making the title pipeline with `key` took [`SLOW_MS`] in this or
/// an earlier run.
pub(crate) fn slow(key: &str) -> bool {
    slow_lock().read().unwrap_or_else(|e| e.into_inner()).contains_key(key)
}

/// The title pipeline with `key` took `ms` to make.
pub(crate) fn note_time(key: &str, ms: u64) {
    if ms < SLOW_MS {
        return;
    }
    SLOW_NOW.fetch_add(1, Ordering::Relaxed);
    let lock = slow_lock();
    if lock.read().unwrap_or_else(|e| e.into_inner()).get(key).is_some_and(|&known| ms <= known) {
        return;
    }
    let mut slow = lock.write().unwrap_or_else(|e| e.into_inner());
    let known = slow.entry(key.to_owned()).or_insert(0);
    if ms > *known {
        *known = ms;
        // With the next save of the early list.
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: OnceLock<RwLock<HashSet<String>>> = OnceLock::new();
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used_lock() -> &'static RwLock<HashSet<String>> {
    USED.get_or_init(|| {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        RwLock::new(set)
    })
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
///
/// `VICTORY_EARLY_ALL=1`: every title pipeline is started at creation,
/// requested before or not, so that the driver's own cache holds it for
/// later runs.
pub(crate) fn wanted_early(key: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_EARLY_ALL").is_some_and(|v| v == "1")) {
        return true;
    }
    used_lock().read().unwrap_or_else(|e| e.into_inner()).contains(key)
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let lock = used_lock();
    {
        let set = lock.read().unwrap_or_else(|e| e.into_inner());
        if set.len() >= EARLY_MAX || set.contains(key) {
            return;
        }
    }
    let mut set = lock.write().unwrap_or_else(|e| e.into_inner());
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH_A: &str = "0123456789abcdef";
    const HASH_B: &str = "fedcba9876543210";

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    #[test]
    fn translation_hash_and_file_name_parsing() {
        let mut digest = [0u8; 32];
        digest[..8].copy_from_slice(&[0x00, 0x0a, 0x1b, 0x2c, 0x3d, 0x4e, 0x5f, 0xff]);
        digest[8..].fill(0xaa);
        let hex = translation_hash_hex(&digest);
        assert_eq!(hex, "000a1b2c3d4e5fff");
        assert!(is_valid_hash(&hex));
        // 后 24 字节变化不影响前 8 字节截取结果。
        digest[8..].fill(0x55);
        assert_eq!(translation_hash_hex(&digest), hex);

        assert_eq!(
            parse_hashed_library_name("host-pipelines-0123456789abcdef.bin"),
            Some((HASH_A, "bin"))
        );
        assert_eq!(
            parse_hashed_library_name("host-pipelines-0123456789abcdef.next"),
            Some((HASH_A, "next"))
        );
        assert_eq!(
            parse_hashed_library_name("host-pipelines-0123456789abcdef.tmp"),
            Some((HASH_A, "tmp"))
        );

        for rejected in [
            "host-pipelines.bin",
            "host-pipelines.next",
            "host-pipelines-.bin",
            "host-pipelines-0123456789ABCDEF.bin",
            "host-pipelines-0123456789abcde.bin",
            "host-pipelines-0123456789abcdef0.bin",
            "host-pipelines-0123456789abcdeg.bin",
            "host-pipelines-0123456789abcdef.bin.bak",
            "host-pipelines-0123456789abcdef.txt",
            "known-shaders.bin",
            "known-pipelines.bin",
            "early-pipelines.txt",
            "slow-pipelines.txt",
            "warm-done.txt",
            "warm-bad.txt",
        ] {
            assert_eq!(parse_hashed_library_name(rejected), None, "should ignore {rejected}");
        }
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(
            &device,
            Blob::Held(b"not a pipeline library".repeat(16)),
            BlobSource::Hashed,
            None,
            HASH_A.to_owned(),
        )
        .expect("an empty library");
        // SAFETY: a plain query on a live library.
        assert!(unsafe { library.library.GetSerializedSize() } > 0);
        assert!(matches!(library._blob, Blob::None));
        assert!(!library.replaces_mapped_file);
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = library_path(dir.path(), HASH_A);
        let (empty_blob, empty_src) = Blob::of_hash(dir.path(), HASH_A);
        assert!(matches!(empty_blob, Blob::None), "no file yet");
        assert_eq!(empty_src, BlobSource::None);

        std::fs::write(&path, b"").unwrap();
        let (zero_blob, zero_src) = Blob::of_hash(dir.path(), HASH_A);
        assert!(matches!(zero_blob, Blob::None), "an empty file");
        assert_eq!(zero_src, BlobSource::None);

        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let (blob, source) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(source, BlobSource::Hashed);
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);

        // 预先放入一份陈旧 `.next`，验证就地替换成功时会将其一并清除。
        let stale_next = next_path(dir.path(), HASH_A);
        std::fs::write(&stale_next, b"stale next").unwrap();

        // A save while the old file is mapped.
        let tmp = tmp_path(dir.path(), HASH_A);
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        let in_place = replace_library_hash(dir.path(), HASH_A, &tmp).unwrap();
        assert!(!tmp.exists());
        assert_eq!(in_place, !stale_next.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        let (reloaded, reloaded_src) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(reloaded_src, BlobSource::Hashed);
        assert_eq!(reloaded.bytes(), &new[..]);
        assert!(!next_path(dir.path(), HASH_A).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = library_path(dir.path(), HASH_A);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = tmp_path(dir.path(), HASH_A);
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library_hash(dir.path(), HASH_A, &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn distinct_translation_hashes_are_isolated() {
        let dir = tempfile::tempdir().unwrap();
        let payload_a = vec![0x11u8; 16_384];
        let payload_b = vec![0x22u8; 24_576];
        let updated_a = vec![0x33u8; 20_480];

        let tmp_a = tmp_path(dir.path(), HASH_A);
        std::fs::write(&tmp_a, &payload_a).unwrap();
        assert!(replace_library_hash(dir.path(), HASH_A, &tmp_a).unwrap());

        let tmp_b = tmp_path(dir.path(), HASH_B);
        std::fs::write(&tmp_b, &payload_b).unwrap();
        assert!(replace_library_hash(dir.path(), HASH_B, &tmp_b).unwrap());

        let (blob_a, src_a) = Blob::of_hash(dir.path(), HASH_A);
        let (blob_b, src_b) = Blob::of_hash(dir.path(), HASH_B);
        assert_eq!(src_a, BlobSource::Hashed);
        assert_eq!(src_b, BlobSource::Hashed);
        assert_eq!(blob_a.bytes(), &payload_a[..]);
        assert_eq!(blob_b.bytes(), &payload_b[..]);
        drop(blob_a);
        drop(blob_b);

        // 仅更新 HASH_A，并在 HASH_B 旁放置待就位的 `.next`，验证彼此互不干扰。
        std::fs::write(next_path(dir.path(), HASH_B), b"next-for-b").unwrap();
        std::fs::write(&tmp_a, &updated_a).unwrap();
        assert!(replace_library_hash(dir.path(), HASH_A, &tmp_a).unwrap());

        let (reloaded_a, _) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(reloaded_a.bytes(), &updated_a[..]);
        assert!(next_path(dir.path(), HASH_B).exists(), "HASH_A load must not touch HASH_B.next");
        drop(reloaded_a);

        // 加载 HASH_B 时才会合并 HASH_B.next，且不影响 HASH_A。
        let (reloaded_b, _) = Blob::of_hash(dir.path(), HASH_B);
        assert_eq!(reloaded_b.bytes(), b"next-for-b");
        assert!(!next_path(dir.path(), HASH_B).exists());
        assert_eq!(std::fs::read(library_path(dir.path(), HASH_A)).unwrap(), updated_a);
    }

    #[test]
    fn legacy_library_migrates_losslessly_and_keeps_mapped_pages_intact() {
        let dir = tempfile::tempdir().unwrap();
        let legacy_bytes: Vec<u8> = (0..131_072u32).map(|i| (i.wrapping_mul(13) ^ 0x5a) as u8).collect();

        // 目标指纹文件为空壳，且旧版仅有 `.next` 待合并。
        std::fs::write(library_path(dir.path(), HASH_A), b"").unwrap();
        std::fs::write(dir.path().join(LEGACY_NEXT_FILE), &legacy_bytes).unwrap();

        let (blob, source) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(source, BlobSource::Legacy);
        assert!(dir.path().join(LEGACY_LIBRARY_FILE).exists());
        assert!(!dir.path().join(LEGACY_NEXT_FILE).exists());
        assert_eq!(blob.bytes(), &legacy_bytes[..]);

        // 校验通过后立即无损落盘 `host-pipelines-<hash>.bin`，且保留原 `host-pipelines.bin`。
        let (accepted_len, held_blob, replaces_mapped) = load_and_migrate(
            blob,
            source,
            Some(dir.path()),
            HASH_A,
            |bytes| Ok::<usize, &str>(bytes.len()),
        )
        .expect("library accepted");
        assert_eq!(accepted_len, legacy_bytes.len());
        assert!(!replaces_mapped, "legacy mapping should not be counted as replacing hashed target");
        assert!(!should_count_replaced(true, replaces_mapped, true));
        assert!(should_count_replaced(true, true, true));
        assert!(!should_count_replaced(false, true, true));

        let hashed_path = library_path(dir.path(), HASH_A);
        assert_eq!(std::fs::read(&hashed_path).unwrap(), legacy_bytes);
        assert_eq!(std::fs::read(dir.path().join(LEGACY_LIBRARY_FILE)).unwrap(), legacy_bytes);

        // 本轮持有旧 Mapped 视图期间覆盖保存 `host-pipelines-<hash>.bin`，旧映射与旧文件均不受影响。
        let new_bytes = vec![0x77u8; 65_536];
        let tmp = tmp_path(dir.path(), HASH_A);
        std::fs::write(&tmp, &new_bytes).unwrap();
        assert!(replace_library_hash(dir.path(), HASH_A, &tmp).unwrap());
        assert_eq!(held_blob.bytes(), &legacy_bytes[..]);
        assert_eq!(std::fs::read(dir.path().join(LEGACY_LIBRARY_FILE)).unwrap(), legacy_bytes);
        assert_eq!(std::fs::read(&hashed_path).unwrap(), new_bytes);
        drop(held_blob);

        // 独立验证回退路径（临时文件拷贝 + 原子 rename）无损落盘且不残留临时文件。
        let fallback_target = library_path(dir.path(), HASH_B);
        migrate_via_temp_file(&dir.path().join(LEGACY_LIBRARY_FILE), &fallback_target, &legacy_bytes).unwrap();
        assert_eq!(std::fs::read(&fallback_target).unwrap(), legacy_bytes);
        let leftover_tmp = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().contains(".migrate-"));
        assert!(!leftover_tmp);
    }

    #[test]
    fn legacy_mapped_migration_preserves_all_uncached_pages() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let legacy_path = dir.path().join(LEGACY_LIBRARY_FILE);
        if !write_uncached(&legacy_path, LEN) {
            return;
        }

        let (blob, source) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(source, BlobSource::Legacy);
        let (_, held_blob, replaces_mapped) = load_and_migrate(
            blob,
            source,
            Some(dir.path()),
            HASH_A,
            |bytes| Ok::<usize, &str>(bytes.len()),
        )
        .expect("legacy library accepted");
        assert!(!replaces_mapped);
        assert_eq!(std::fs::metadata(library_path(dir.path(), HASH_A)).unwrap().len(), LEN as u64);

        // 迁移后若同进程再次保存覆盖 `host-pipelines-<hash>.bin`，旧映射每一页仍必须完整可读。
        let tmp = tmp_path(dir.path(), HASH_A);
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library_hash(dir.path(), HASH_A, &tmp).unwrap();

        let mut expected = vec![0u8; 4096];
        for (page, bytes) in held_blob.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(
                bytes == &expected[..],
                "page {page} of the migrated legacy mapping no longer reads as the old file"
            );
        }
    }

    #[test]
    fn rejected_legacy_library_is_not_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let corrupt = b"corrupted legacy pipeline library payload".repeat(32);
        std::fs::write(dir.path().join(LEGACY_LIBRARY_FILE), &corrupt).unwrap();

        let (blob, source) = Blob::of_hash(dir.path(), HASH_A);
        assert_eq!(source, BlobSource::Legacy);

        let (loaded_len, held_blob, replaces_mapped) = load_and_migrate(
            blob,
            source,
            Some(dir.path()),
            HASH_A,
            |bytes| {
                if bytes.is_empty() {
                    Ok(0usize)
                } else {
                    Err("rejected by driver")
                }
            },
        )
        .expect("fallback to empty library");

        assert_eq!(loaded_len, 0);
        assert!(matches!(held_blob, Blob::None));
        assert!(!replaces_mapped);
        assert!(
            !library_path(dir.path(), HASH_A).exists(),
            "rejected legacy file must not pollute hashed library path"
        );
        assert_eq!(std::fs::read(dir.path().join(LEGACY_LIBRARY_FILE)).unwrap(), corrupt);
    }

    #[test]
    fn real_device_validates_and_migrates_legacy_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
            // SAFETY: 仅在测试作用域内有效，`held_blob` 晚于返回库释放。
            unsafe {
                device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast()
            }
        };

        // 1. 合法旧库：驱动接受并立即迁移为 `host-pipelines-<HASH_A>.bin`。
        let valid_dir = tempfile::tempdir().unwrap();
        let empty_lib = make(&[]).expect("empty D3D12 pipeline library");
        // SAFETY: a plain query on a live library.
        let size = unsafe { empty_lib.GetSerializedSize() };
        let legacy_valid = valid_dir.path().join(LEGACY_LIBRARY_FILE);
        serialise(&empty_lib, &legacy_valid, size).unwrap();
        drop(empty_lib);

        let (blob, source) = Blob::of_hash(valid_dir.path(), HASH_A);
        assert_eq!(source, BlobSource::Legacy);
        let (lib, held_blob, replaces_mapped) =
            load_and_migrate(blob, source, Some(valid_dir.path()), HASH_A, make).expect("valid legacy library");
        assert!(!held_blob.is_empty());
        assert!(!replaces_mapped);
        assert!(library_path(valid_dir.path(), HASH_A).exists());
        assert_eq!(
            std::fs::read(library_path(valid_dir.path(), HASH_A)).unwrap(),
            std::fs::read(&legacy_valid).unwrap()
        );
        drop(lib);
        drop(held_blob);

        // 2. 损坏旧库：驱动拒绝，回退空库且不生成 `host-pipelines-<HASH_B>.bin`。
        let bad_dir = tempfile::tempdir().unwrap();
        std::fs::write(bad_dir.path().join(LEGACY_LIBRARY_FILE), b"corrupt-d3d12-lib".repeat(16)).unwrap();
        let (blob, source) = Blob::of_hash(bad_dir.path(), HASH_B);
        assert_eq!(source, BlobSource::Legacy);
        let (lib, held_blob, _) =
            load_and_migrate(blob, source, Some(bad_dir.path()), HASH_B, make).expect("empty fallback");
        assert!(matches!(held_blob, Blob::None));
        assert!(!library_path(bad_dir.path(), HASH_B).exists());
        drop(lib);
    }

    #[test]
    fn prune_keeps_latest_three_plus_current_and_protects_shared_files() {
        let dir = tempfile::tempdir().unwrap();
        let base = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let write_with_mtime = |path: PathBuf, content: &[u8], offset_secs: u64| {
            std::fs::write(&path, content).unwrap();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(base + std::time::Duration::from_secs(offset_secs)).unwrap();
        };

        let h1 = "1111111111111111"; // 最旧，但作为 current_hash 必须保留
        let h2 = "2222222222222222"; // 应淘汰
        let h3 = "3333333333333333"; // 应淘汰
        let h4 = "4444444444444444"; // 次新，保留
        let h5 = "5555555555555555"; // 最新，保留
        let orphan = "aaaaaaaaaaaaaaaa";

        for (i, h) in [h1, h2, h3, h4, h5].into_iter().enumerate() {
            let secs = (i as u64 + 1) * 100;
            write_with_mtime(library_path(dir.path(), h), format!("bin-{h}").as_bytes(), secs);
            std::fs::write(next_path(dir.path(), h), format!("next-{h}")).unwrap();
            std::fs::write(tmp_path(dir.path(), h), format!("tmp-{h}")).unwrap();
        }
        std::fs::write(next_path(dir.path(), orphan), b"orphan-next").unwrap();
        std::fs::write(tmp_path(dir.path(), orphan), b"orphan-tmp").unwrap();

        // 所有根目录共享缓存文件、旧版兜底文件及非规范命名文件均必须 100% 保护。
        let protected = [
            (LEGACY_LIBRARY_FILE, b"legacy-bin".as_slice()),
            (LEGACY_NEXT_FILE, b"legacy-next".as_slice()),
            ("known-shaders.bin", b"known-shaders".as_slice()),
            ("known-pipelines.bin", b"known-pipelines".as_slice()),
            ("early-pipelines.txt", b"early".as_slice()),
            ("slow-pipelines.txt", b"slow".as_slice()),
            ("warm-done.txt", b"warm-done".as_slice()),
            ("warm-bad.txt", b"warm-bad".as_slice()),
            ("host-pipelines-0123456789ABCDEF.bin", b"uppercase-ignored".as_slice()),
            ("host-pipelines-short.bin", b"short-ignored".as_slice()),
            ("host-pipelines-0123456789abcdef.txt", b"wrong-ext-ignored".as_slice()),
        ];
        for (name, content) in protected {
            std::fs::write(dir.path().join(name), content).unwrap();
        }

        prune_old_libraries(dir.path(), h1, KEPT);

        // 保留集合：h1（当前活跃，尽管最旧）、h5（最新）、h4（次新），共 KEPT=3 个。
        for kept in [h1, h4, h5] {
            assert!(library_path(dir.path(), kept).exists(), "{kept}.bin should be kept");
            assert!(next_path(dir.path(), kept).exists(), "{kept}.next should be kept");
            assert!(tmp_path(dir.path(), kept).exists(), "{kept}.tmp should be kept");
        }
        // 超额旧版本与孤儿伴生文件应被清理。
        for evicted in [h2, h3] {
            assert!(!library_path(dir.path(), evicted).exists(), "{evicted}.bin should be pruned");
            assert!(!next_path(dir.path(), evicted).exists(), "{evicted}.next should be pruned");
            assert!(!tmp_path(dir.path(), evicted).exists(), "{evicted}.tmp should be pruned");
        }
        assert!(!next_path(dir.path(), orphan).exists(), "orphan .next should be pruned");
        assert!(!tmp_path(dir.path(), orphan).exists(), "orphan .tmp should be pruned");

        // 全部受保护文件 100% 完好无损。
        for (name, content) in protected {
            assert_eq!(
                std::fs::read(dir.path().join(name)).unwrap(),
                content,
                "protected file {name} must stay intact"
            );
        }

        // 场景二：当前活跃指纹尚无 `.bin`（仅有 `.next`），另有 4 个历史 `.bin`，保留最新 3 个且保护当前 `.next`。
        let dir2 = tempfile::tempdir().unwrap();
        let current_pending = "ffffffffffffffff";
        for (i, h) in [h1, h2, h3, h4].into_iter().enumerate() {
            write_with_mtime(library_path(dir2.path(), h), b"old", (i as u64 + 1) * 100);
        }
        std::fs::write(next_path(dir2.path(), current_pending), b"pending-next").unwrap();

        prune_old_libraries(dir2.path(), current_pending, KEPT);
        assert!(!library_path(dir2.path(), h1).exists(), "oldest of 4 should be pruned");
        for kept in [h2, h3, h4] {
            assert!(library_path(dir2.path(), kept).exists(), "{kept}.bin should stay");
        }
        assert!(
            next_path(dir2.path(), current_pending).exists(),
            "current hash pending .next must never be pruned"
        );
    }

    #[test]
    fn the_save_interval_is_read_with_a_floor() {
        assert_eq!(save_seconds(None), 20);
        assert_eq!(save_seconds(Some("60")), 60);
        assert_eq!(save_seconds(Some(" 30 ")), 30);
        assert_eq!(save_seconds(Some("5")), 5);
        assert_eq!(save_seconds(Some("1")), 5);
        assert_eq!(save_seconds(Some("0")), 5);
        assert_eq!(save_seconds(Some("")), 20);
        assert_eq!(save_seconds(Some("-3")), 20);
        assert_eq!(save_seconds(Some("ten")), 20);
    }

    /// `VICTORY_LIBRARY_STORE_LATER=1`, with a plain lock for the library's:
    /// a pipeline made during a save is kept, not waited for, and every one
    /// is stored once, by the save that ends it or (when that save returns
    /// early) the next.
    #[test]
    fn pipelines_made_during_a_save_are_stored_once() {
        let saving = RwLock::new(());
        let later: Mutex<Vec<&str>> = Mutex::new(Vec::new());
        let mut stored: Vec<&str> = Vec::new();
        // No save: stored at once.
        store_or_defer(&saving, &later, "a", |n| stored.push(n));
        // A save that returns early holds the library while two are made.
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "b", |n| stored.push(n));
            store_or_defer(&saving, &later, "c", |n| stored.push(n));
        }
        assert_eq!(stored, ["a"]);
        assert_eq!(later.lock().unwrap().len(), 2);
        store_or_defer(&saving, &later, "d", |n| stored.push(n));
        // The next save: first what the last one kept waiting.
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        {
            let _alone = saving.write().unwrap();
            store_or_defer(&saving, &later, "e", |n| stored.push(n));
        }
        drain(&later, || saving.read().unwrap(), |n| stored.push(n));
        // Nothing left: the drain takes no lock.
        let locked = std::cell::Cell::new(false);
        drain(&later, || locked.set(true), |n| stored.push(n));
        assert!(!locked.get());
        assert!(later.lock().unwrap().is_empty());
        stored.sort_unstable();
        assert_eq!(stored, ["a", "b", "c", "d", "e"]);
        // A poisoned lock still stores.
        let _ = std::panic::catch_unwind(|| {
            let _alone = saving.write().unwrap();
            panic!("a save that failed");
        });
        let mut after: Vec<&str> = Vec::new();
        store_or_defer(&saving, &later, "f", |n| after.push(n));
        assert_eq!(after, ["f"]);
    }

    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }
}
