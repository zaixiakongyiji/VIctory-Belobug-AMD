//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: never uploaded yet,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

enum State {
    Pending {
        on_ok: Vec<Box<dyn FnOnce() + Send>>,
        on_fail: Vec<Box<dyn FnOnce() + Send>>,
    },
    Done,
    Failed,
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// What to do when it has run.
    then: Mutex<State>,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has, never if it failed.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut state = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *state {
            State::Pending { on_ok, .. } => on_ok.push(Box::new(f)),
            State::Done => {
                drop(state);
                f();
            }
            State::Failed => {}
        }
    }

    /// Calls `f` if the upload fails or cannot detile a complete texture: now
    /// if it already failed, never if it succeeded. Used to re-queue slots
    /// that were placed on the neutral placeholder while waiting for this job.
    pub(crate) fn on_fail(&self, f: impl FnOnce() + Send + 'static) {
        let mut state = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *state {
            State::Pending { on_fail, .. } => on_fail.push(Box::new(f)),
            State::Done => {}
            State::Failed => {
                drop(state);
                f();
            }
        }
    }

    pub(crate) fn begun_before(&self) -> Option<u64> {
        crate::pool::begun_before(&self.copy.texture)
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]); `None` while
/// [`claim`] is still preparing its staging buffer.
static ON_THEIR_WAY: Mutex<Vec<(u64, Option<Arc<Job>>)>> = Mutex::new(Vec::new());
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists; failed/empty
/// jobs handed back to lists.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

struct Starting(Option<Arc<HostTexture>>);

impl Drop for Starting {
    fn drop(&mut self) {
        if let Some(copy) = self.0.take() {
            copy.ahead.store(LISTED, Release);
            let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            way.retain(|(serial, _)| *serial != copy.serial);
            LANDED.notify_all();
        }
    }
}

fn wait_known(copy: &HostTexture) -> Option<Taken> {
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match way.iter().find(|(serial, _)| *serial == copy.serial) {
            Some((_, Some(job))) => return Some(Taken::Known(job.clone())),
            Some((_, None)) => {
                way = LANDED.wait(way).unwrap_or_else(|e| e.into_inner());
            }
            None => return None,
        }
    }
}

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Acquire) == PENDING {
        return wait_known(&copy).or_else(turned_down);
    }
    // (`VICTORY_RESIDENCY=1`: bounded on 16-32 GiB RAM hosts, still gated by
    // `allow_staging_growth(false)` when commit is short.)
    let most = if crate::residency::limited_host_ram() { 64 << 20 } else { MOST };
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !copy.is_never_uploaded()
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return turned_down();
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        if copy.ahead.compare_exchange(NONE, PENDING, AcqRel, Acquire).is_err() {
            drop(way);
            return if copy.ahead.load(Acquire) == PENDING {
                wait_known(&copy).or_else(turned_down)
            } else {
                turned_down()
            };
        }
        way.push((copy.serial, None));
    }
    let mut starting = Starting(Some(copy.clone()));
    let prev = super::PICKING.replace(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(prev);
    let Some(staging) = staging.filter(|s| {
        !s.on_demand && s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        let expected = if there == u64::MAX {
            super::mapped_bytes(staging.memory, staging.read)
        } else {
            there
        };
        staging.expected.store(expected, Relaxed);
    }
    let job = Arc::new(Job {
        staging,
        copy,
        asked: std::time::Instant::now(),
        then: Mutex::new(State::Pending { on_ok: Vec::new(), on_fail: Vec::new() }),
    });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = way.iter_mut().find(|(serial, _)| *serial == job.copy.serial) {
            entry.1 = Some(job.clone());
        }
        LANDED.notify_all();
    }
    starting.0 = None;
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, AcqRel, Acquire) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.iter().any(|(serial, _)| *serial == copy.serial) {
        if started.elapsed().as_millis() >= 1000 {
            tracing::warn!(serial = copy.serial, "timed out waiting for upload ahead");
            break;
        }
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            for n in 0..2 {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new().name(format!("uploads ahead {n}")).spawn(move || worker.work()).ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker { queue, allocator, list, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })
        }
    }

    fn work(self) {
        let mut value = 0;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                while bytes < BATCH.0 && jobs.len() < BATCH.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            let failed: Vec<_> = jobs.extract_if(.., |job| {
                job.staging.refresh();
                let last = job.staging.last.lock().unwrap_or_else(|e| e.into_inner());
                // Treat an un-detiled staging buffer (`hash.is_none()`, e.g.
                // unlocked read missed remapped pages or read all zeros) as
                // failed so we never upload uninitialized/zero texels and mark
                // the texture done.
                last.incomplete || last.hash.is_none()
            }).collect();
            if !failed.is_empty() {
                finish(failed, false);
            }
            if !jobs.is_empty() {
                value += 1;
                let ok = match self.copy(&jobs, value) {
                    Ok(()) => true,
                    Err(e) => {
                        tracing::warn!(error = %e, "uploads ahead did not run");
                        false
                    }
                };
                finish(jobs, ok);
            }
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
            // (Without an event: this waits.)
            self.fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>, ok: bool) {
    for job in &jobs {
        if ok {
            {
                let staging = &job.staging;
                let _last = staging.last.lock().unwrap_or_else(|e| e.into_inner());
                // After `listed` gave up waiting (a second), a draw list may have kept this
                // staging buffer and refreshed it (`once` false, set before its refresh under
                // this lock): marking it clean now would drop that newer refresh, and the
                // texture would show what it held before. Only an upload that is still the
                // one-shot one is marked clean.
                if staging.once.load(Relaxed) {
                    staging.uploaded.store(true, Release);
                    staging.dirty.store(false, Release);
                    drop(_last);
                    staging.note_held();
                }
            }
            // 拷贝队列围栏等待（`SetEventOnCompletion`）已确认落地，此刻方标记首传就绪。
            job.copy.mark_uploaded_ready();
            job.copy.ahead.store(DONE, Release);
        } else {
            job.copy.ahead.store(LISTED, Release);
        }
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        LANDED.notify_all();
    }
    for job in &jobs {
        if !ok {
            STATS[6].fetch_add(1, Relaxed);
            let then = std::mem::replace(&mut *job.then.lock().unwrap_or_else(|e| e.into_inner()), State::Failed);
            if let State::Pending { on_fail, .. } = then {
                for f in on_fail {
                    f();
                }
            }
            continue;
        }
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists, {} failed/requeued",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed),
                STATS[6].load(Relaxed)
            );
        }
        let then = std::mem::replace(&mut *job.then.lock().unwrap_or_else(|e| e.into_inner()), State::Done);
        if let State::Pending { on_ok, .. } = then {
            for f in on_ok {
                f();
            }
        }
    }
    if ok {
        crate::descriptor::host::flip_now();
    }
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Acquire) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed_texture() -> Option<(This, Arc<HostTexture>, *mut u8, usize)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        crate::host::host()?;
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        Some((texture, copy, at, whole))
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        let Some(host) = crate::host::host() else { return };
        let Some((texture, copy, at, whole)) = placed_texture() else { return };
        assert!(copy.is_never_uploaded());
        assert!(!copy.is_uploaded_on_gpu());
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        assert!(copy.is_uploaded_on_gpu() && !copy.is_never_uploaded());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn listed_waits_while_claim_is_starting() {
        let Some((_, copy, _, _)) = placed_texture() else { return };
        {
            let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(copy.ahead.compare_exchange(NONE, PENDING, AcqRel, Acquire), Ok(NONE));
            way.push((copy.serial, None));
        }
        let starting = Starting(Some(copy.clone()));
        let (tx, rx) = std::sync::mpsc::channel();
        let copy_ref = copy.clone();
        let waiter = std::thread::spawn(move || {
            listed(&copy_ref);
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(50)).is_err());
        drop(starting);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(2)), Ok(()));
        waiter.join().unwrap();
        assert_eq!(copy.ahead.load(Acquire), LISTED);
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!way.iter().any(|(serial, _)| *serial == copy.serial));
    }

    #[test]
    fn failed_copy_leaves_texture_unuploaded_and_skips_callbacks() {
        use std::sync::atomic::AtomicBool;
        let Some((texture, copy, _, _)) = placed_texture() else { return };
        assert!(copy.is_never_uploaded());
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let failed_cb = Arc::new(AtomicBool::new(false));
        let ran_cb = ran.clone();
        let failed_cb_ref = failed_cb.clone();
        job.then(move || ran_cb.store(true, Relaxed));
        job.on_fail(move || failed_cb_ref.store(true, Relaxed));
        finish(vec![job.clone()], false);
        let ran_late = ran.clone();
        let failed_late = Arc::new(AtomicBool::new(false));
        let failed_late_ref = failed_late.clone();
        job.then(move || ran_late.store(true, Relaxed));
        job.on_fail(move || failed_late_ref.store(true, Relaxed));
        assert!(!ran.load(Relaxed));
        assert!(failed_cb.load(Relaxed));
        assert!(failed_late.load(Relaxed));
        assert!(!there(texture));
        assert!(copy.is_never_uploaded());
        assert!(!copy.is_uploaded_on_gpu());
        assert_eq!(copy.ahead.load(Acquire), LISTED);
        assert!(!job.staging.uploaded.load(Acquire));
        assert!(job.staging.dirty.load(Acquire));
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!way.iter().any(|(serial, _)| *serial == copy.serial));
    }

    #[test]
    fn stale_finish_does_not_clear_dirty_after_draw_list_refresh() {
        let Some((texture, copy, _, _)) = placed_texture() else { return };
        assert!(copy.is_never_uploaded());
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        // Simulate a draw list taking ownership and marking the staging buffer
        // for refresh after `listed` timed out while the early upload was in flight.
        {
            let _last = job.staging.last.lock().unwrap_or_else(|e| e.into_inner());
            job.staging.once.store(false, Relaxed);
            job.staging.dirty.store(true, Release);
        }
        finish(vec![job.clone()], true);
        assert_eq!(copy.ahead.load(Acquire), DONE);
        assert!(!job.staging.uploaded.load(Acquire));
        assert!(job.staging.dirty.load(Acquire));
    }
}