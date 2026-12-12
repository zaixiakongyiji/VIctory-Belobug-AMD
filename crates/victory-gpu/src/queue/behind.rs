//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    /// 轻量判空：是否存在待满足前置条件，避免为判空而克隆 `Recordings` `Arc` 切片或增加围栏引用计数。
    fn has_ask(&self) -> bool {
        self.ask().is_some()
    }
    fn met(ask: &Self::Ask) -> bool;
    /// Lock-free readiness check safe to run under `Lane`'s mutex.
    /// `None` defers to `ask()` + `met()` outside the lock.
    fn met_fast(&self) -> Option<bool> {
        None
    }
    /// Whether `take_along` can currently accept another item.
    fn can_take_along(&self) -> bool {
        true
    }
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7 (`crate::port_journal`, from renderer patch #4): a mark taken when an entry is
    /// put in the line (by the thread that puts it, before the line's lock):
    /// the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    fn units(&self) -> usize {
        0
    }
    /// Right after a submission, before anything else in the line goes.
    fn submitted(_units: usize) {}
    /// After each look at the line; true asks for another call within a millisecond.
    fn idle() -> bool {
        false
    }
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Threads currently waiting on `moved`.
    waiters: usize,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
    dirty: AtomicBool,
    sleeping: AtomicBool,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                waiters: 0,
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
            dirty: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds a single item to the end of the line without heap collection.
    pub(super) fn push_one(&self, queue: usize, what: W) {
        let mark = if what.runs() { W::mark_now() } else { 0 };
        let mut state = self.lock();
        Self::put(&mut state, queue, what, mark);
        let wake = state.asked == state.served;
        state.asked += 1;
        drop(state);
        if wake {
            self.work.notify_one();
        }
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        let wake = state.asked == state.served;
        state.asked += 1;
        drop(state);
        if wake {
            self.work.notify_one();
        }
    }

    /// 若 `queue` 在队列中或正在执行（或 `always` 为真），惰性构造 `what()` 并入队；
    /// 否则直接同步执行 `now()`（跳过无谓的围栏引用计数增减）。
    /// 仅在 `state.asked == state.served` 空转非空转换时调用 `notify_one()`，减少唤醒抖动且零丢唤醒。
    pub(super) fn push_behind_lazy(
        &self,
        queue: usize,
        always: bool,
        what: impl FnOnce() -> W,
        now: impl FnOnce(),
    ) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what(), 0);
        } else {
            now();
            if state.items.is_empty() {
                return;
            }
        }
        let wake = state.asked == state.served;
        state.asked += 1;
        drop(state);
        if wake {
            self.work.notify_one();
        }
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        self.push_behind_lazy(queue, always, || what, now);
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        self.dirty.store(true, std::sync::atomic::Ordering::SeqCst);
        if self.sleeping.load(std::sync::atomic::Ordering::SeqCst) {
            let mut state = self.lock();
            if state.items.is_empty() {
                return;
            }
            let wake = state.asked == state.served;
            state.asked += 1;
            drop(state);
            if wake {
                self.work.notify_one();
            }
        }
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        state.waiters += 1;
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        if state.presents <= most {
            return;
        }
        state.waiters += 1;
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        if !(state.runs > most && state.served < state.asked) {
            return;
        }
        state.waiters += 1;
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let mut heads = Vec::new();
        let mut idling = false;
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        break;
                    }
                    self.sleeping.store(true, std::sync::atomic::Ordering::SeqCst);
                    if self.dirty.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                        break;
                    }
                    if state.items.is_empty() && !idling {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                    } else {
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        self.sleeping.store(false, std::sync::atomic::Ordering::SeqCst);
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            while self.step(limit, &mut heads) {}
            let notify = {
                let mut state = self.lock();
                state.served = state.served.max(asked);
                state.waiters > 0
            };
            if notify {
                self.moved.notify_all();
            }
            idling = W::idle();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn look(&self, limit: u64) {
        let mut heads = Vec::new();
        while self.step(limit, &mut heads) {}
    }

    fn insert_parts(
        items: &mut VecDeque<Entry<W>>,
        at: usize,
        number: u64,
        queue: usize,
        mark: u64,
        parts: Vec<W>,
    ) {
        if at == 0 {
            for what in parts.into_iter().rev() {
                items.push_front(Entry { number, queue, what, mark });
            }
        } else if at >= items.len() {
            items.extend(parts.into_iter().map(|what| Entry { number, queue, what, mark }));
        } else {
            let mut tail = items.split_off(at);
            items.extend(parts.into_iter().map(|what| Entry { number, queue, what, mark }));
            items.append(&mut tail);
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64, heads: &mut Vec<(u64, usize, Option<W::Ask>, bool, Option<bool>)>) -> bool {
        heads.clear();
        let mut folded = false;
        let mut has_present = false;
        let mut fast_pick: Option<(Entry<W>, u64)> = None;
        let forces = super::forces();
        {
            let mut state = self.lock();
            let mut first_number = None;
            let mut fast_idx = None;
            for (idx, e) in state.items.iter().enumerate() {
                if e.number >= limit {
                    break;
                }
                has_present |= e.what.shows();
                if !heads.iter().any(|h| h.1 == e.queue) {
                    let first = *first_number.get_or_insert(e.number);
                    let shows = e.what.shows();
                    let mf = e.what.met_fast();
                    let ready_now = match mf {
                        Some(true) => !shows || e.number == first || !forces,
                        Some(false) => false,
                        None => false,
                    };
                    if ready_now && heads.iter().all(|h| h.4 == Some(false)) && fast_idx.is_none() {
                        fast_idx = Some(idx);
                        break;
                    }
                    let ask = if mf.is_none() { e.what.ask() } else { None };
                    heads.push((e.number, e.queue, ask, shows, mf));
                    folded |= e.what.folded();
                }
            }
            if let Some(idx) = fast_idx
                && let Some(entry) = state.items.remove(idx)
            {
                state.running = Some(entry.queue);
                let floor = state.floor(entry.queue);
                fast_pick = Some((entry, floor));
            }
        }
        let (mut entry, forced, mut floor) = if let Some((entry, floor)) = fast_pick {
            (entry, false, floor)
        } else {
            let Some(&(first, ..)) = heads.first() else {
                return false;
            };
            let ready = heads.iter().find(|(number, _, ask, shows, mf)| match mf {
                Some(true) => !shows || *number == first || !forces,
                Some(false) => false,
                None => match ask {
                    Some(ask) => W::met(ask),
                    None => !shows || *number == first || !forces,
                },
            });
            let (number, forced) = match ready {
                Some(head) => (head.0, false),
                None => {
                    if folded || !forces || !has_present {
                        return false;
                    }
                    (first, true)
                }
            };
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            let floor = state.floor(entry.queue);
            (entry, forced, floor)
        };
        if entry.what.folded() {
            let (number, queue, old_runs, mark) =
                (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
            let mut parts = entry.what.unfold();
            let new_runs = parts.iter().filter(|p| p.runs()).count();
            if parts.len() == 1 && !parts[0].folded() && !parts[0].has_ask() {
                let what = parts.pop().unwrap();
                let mut state = self.lock();
                state.runs = state.runs - old_runs + new_runs;
                floor = state.floor(queue);
                drop(state);
                entry = Entry { number, queue, what, mark };
            } else {
                let notify = {
                    let mut state = self.lock();
                    state.running = None;
                    state.runs = state.runs - old_runs + new_runs;
                    let at = state.items.iter().position(|e| e.number > number).unwrap_or(state.items.len());
                    Self::insert_parts(&mut state.items, at, number, queue, mark, parts);
                    state.waiters > 0
                };
                if notify {
                    self.moved.notify_all();
                }
                return true;
            }
        }
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        let mut units = 0;
        let mut mark = entry.mark;
        if entry.what.has_ask() && !entry.what.folded() && entry.what.raises() {
            let later = W::mark_later();
            if later != 0 {
                self.lock().raise(entry.queue, later);
                floor = floor.max(later);
            }
        }
        while runs > 0 && !forced && entry.what.can_take_along() {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                match at {
                    // Presents can never be taken along with a submission: avoid
                    // removing and re-inserting them in the deque.
                    Some(at) if state.items[at].what.shows() => None,
                    Some(at) => state.items.remove(at).map(|e| (at, e)),
                    None => None,
                }
            };
            let Some((at, next)) = next else {
                break;
            };
            if next.what.folded() {
                let free = match next.what.met_fast() {
                    Some(v) => v,
                    None => next.what.ask().is_none_or(|ask| W::met(&ask)),
                };
                if free {
                    let (number, queue, old_runs, nmark) =
                        (next.number, next.queue, usize::from(next.what.runs()), next.mark);
                    let parts = next.what.unfold();
                    let new_runs = parts.iter().filter(|p| p.runs()).count();
                    let mut state = self.lock();
                    state.runs = state.runs - old_runs + new_runs;
                    Self::insert_parts(&mut state.items, at, number, queue, nmark, parts);
                    continue;
                }
                self.lock().items.insert(at, next);
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.has_ask() && what.raises();
            match entry.what.take_along(what) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if waits {
                        let later = W::mark_later();
                        if later != 0 {
                            self.lock().raise(queue, later);
                            floor = floor.max(later);
                        }
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    break;
                }
            }
        }
        if runs > 0 {
            entry.what.marked(mark.max(floor));
            units = entry.what.units();
        }
        entry.what.go(forced);
        let notify = {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
            state.waiters > 0
        };
        if notify {
            self.moved.notify_all();
        }
        if runs > 0 {
            W::submitted(units);
        }
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// 线程局部复用的提交展开缓冲（参考上游 `SentObjects` 的惰性借出、重入安全与异常清理 RAII 模式），
/// 消除 `Job::Lists::unfold` 每批提交的 `Vec<This>` 重复堆分配。
struct UnfoldLists(Option<Vec<This>>);

const UNFOLD_LISTS_CAP_MAX: usize = 256;

thread_local! {
    static UNFOLD_LISTS: std::cell::RefCell<Vec<This>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl UnfoldLists {
    fn new() -> Self {
        Self(None)
    }

    fn fill_from(&mut self, recordings: &Recordings) -> &[This] {
        let buf = self.0.get_or_insert_with(|| {
            UNFOLD_LISTS.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
        });
        buf.clear();
        buf.extend(recordings.iter().map(|r| r.back()));
        buf.as_slice()
    }

    #[cfg(test)]
    fn fill_iter(&mut self, items: impl IntoIterator<Item = This>) -> &[This] {
        let buf = self.0.get_or_insert_with(|| {
            UNFOLD_LISTS.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
        });
        buf.clear();
        buf.extend(items);
        buf.as_slice()
    }
}

impl Drop for UnfoldLists {
    fn drop(&mut self) {
        if let Some(mut buf) = self.0.take() {
            if std::thread::panicking() || buf.capacity() > UNFOLD_LISTS_CAP_MAX {
                return;
            }
            buf.clear();
            UNFOLD_LISTS.with(|cell| {
                let mut slot = cell.borrow_mut();
                if buf.capacity() >= slot.capacity() {
                    *slot = buf;
                }
            });
        }
    }
}

/// What the title's queues put in the line.
enum Job {
    /// 队列等待围栏达到目标值（持 `FenceRef` 保活防提前释放 UAF）。
    Wait(crate::fence::FenceRef, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(crate::fence::FenceRef, u64)>),
    /// 队列围栏发信（持 `FenceRef` 保活防提前释放 UAF）。
    Signal(crate::fence::FenceRef, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(crate::fence::FenceRef, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            Job::Wait(fence, value) => Some(Ask::Wait(fence.clone(), *value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn has_ask(&self) -> bool {
        matches!(self, Job::Wait(..) | Job::Value(..) | Job::Lists(..))
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let mut lists = UnfoldLists::new();
        let jobs = jobs_of(queue as This, lists.fill_from(&recordings));
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the lane does what is before
        // the part behind the wait.)
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn units(&self) -> usize {
        match self {
            Job::Run(_, _, order) | Job::Joined(_, _, order, ..) => order.len(),
            _ => 0,
        }
    }

    fn submitted(units: usize) {
        if crate::framegen::direct() {
            crate::framegen::after_submit(units);
        }
    }

    fn idle() -> bool {
        crate::framegen::direct() && crate::framegen::idle()
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            Ask::Wait(fence, value) => fence.completed() >= *value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn met_fast(&self) -> Option<bool> {
        match self {
            Job::Wait(fence, value) => Some(fence.completed() >= *value),
            Job::Lists(_, recordings) => Some(recordings.iter().all(|r| r.done())),
            Job::Value(wait) => wait.met().then_some(true),
            _ => Some(true),
        }
    }

    fn can_take_along(&self) -> bool {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return false;
        }
        let current = match self {
            Job::Run(_, _, order) if order.len() < most_lists => order.len(),
            Job::Joined(_, _, order, parts, _) if 1 + parts.len() < most && order.len() < most_lists => {
                order.len()
            }
            _ => return false,
        };
        // 临近 Direct FG 挂起真实帧半周期截止线或当前批已覆盖 DUE 门槛时停止继续合批。
        !crate::framegen::join_budget_exhausted(current)
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || hosts().any(|list| crate::host::will_meet(list, wait))
                    || crate::host::late_met_known(wait) == Some(true);
                if !met {
                    return Err(next);
                }
            }
            Job::Wait(fence, value) => {
                if fence.completed() < *value && !signals.iter().any(|(f, v)| f == fence && *v >= *value) {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                if count >= most
                    || lists.1.len() + order.len() > most_lists
                    || crate::framegen::join_would_overshoot(lists.1.len(), order.len())
                {
                    return Err(next);
                }
                let joinable = if let Some(&first) = order.first() {
                    let mut runs = crate::draw::Few::<&crate::host::HostList, 16>::new_with(more[first].host());
                    for &i in order {
                        runs.push(more[i].host());
                    }
                    crate::host::joinable(hosts(), &runs)
                } else {
                    crate::host::joinable(hosts(), &[])
                };
                if !joinable {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        // 使用无副作用空 `Run` 占位替换，避免构造伪 `FenceRef`。
        let taken = std::mem::replace(self, Job::Run(0, Vec::new(), Vec::new()));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        let is_present = matches!(self, Job::Present(..));
        let is_run = matches!(self, Job::Run(..) | Job::Joined(..));
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if let Err(fence) = crate::host::late_signal_ref(fence, value) {
                        fence.set(value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if let Err(fence) = crate::host::late_signal_ref(fence, value) {
                    fence.set(value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::port_journal::set_mark(0);
        crate::phase2_prof::flush_tls();
        let us = began.elapsed().as_micros() as u64;
        STATS[BUSY].fetch_add(us, Relaxed);
        if is_run {
            crate::port_cbv::TRACE_US[2].fetch_add(us, Relaxed);
        } else if is_present {
            crate::port_cbv::TRACE_US[3].fetch_add(us, Relaxed);
            trace_present();
        }
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push_one(queue, Job::Lists(queue, recordings));
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    if fence.is_null() {
        return;
    }
    LANE.push_behind_lazy(
        this as usize,
        false,
        || {
            // SAFETY: 客体队列调用期间 `fence` 存活，入队时增加引用计数保活至发信完成。
            let kept = unsafe { crate::fence::FenceRef::retain(fence) }.expect("non-null fence");
            Job::Signal(kept, value)
        },
        || {
            if !crate::host::late_signal_borrowed(fence, value) {
                crate::fence::set(fence, value);
            }
        },
    );
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    if fence.is_null() {
        return;
    }
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind_lazy(
        this as usize,
        always,
        || {
            // SAFETY: 客体队列调用期间 `fence` 存活，入队时增加引用计数保活至等待满足。
            let kept = unsafe { crate::fence::FenceRef::retain(fence) }.expect("non-null fence");
            Job::Wait(kept, value)
        },
        || {},
    );
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push_one(this as usize, Job::Present(texture, overlay, shown));
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// 周期性遥测输出：每 5 秒在 Present 时按需输出 `SUBMIT_TRACE`（`VICTORY_SUBMIT_TRACE=1`）
/// 与 `PHASE2_*` 深度剖析（`VICTORY_PHASE2_PROFILE=1`），两开关相互独立；
/// 显示器休眠/遮挡（`DXGI_STATUS_OCCLUDED`）时仍可输出且不干扰 `Meter` 计数。
pub(super) fn trace_present() {
    static SUBMIT_TRACE: OnceLock<bool> = OnceLock::new();
    let submit_trace = *SUBMIT_TRACE.get_or_init(|| {
        std::env::var_os("VICTORY_SUBMIT_TRACE").is_some_and(|v| v == "1")
    });
    let phase2 = crate::phase2_prof::on();
    if !submit_trace && !phase2 {
        return;
    }
    struct Prev {
        at: Instant,
        frames: u32,
        busy: u64,
        runs: u64,
        joined: u64,
        drawn: u64,
        prep: [u64; 4],
        card: [u64; 4],
        upq: [u64; 4],
        cbv: [u64; 7],
        us: [u64; 4],
        heap_us: u64,
    }
    static STATE: Mutex<Option<Prev>> = Mutex::new(None);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    static PRESENTED_TOTAL: AtomicU64 = AtomicU64::new(0);
    let total_presented = PRESENTED_TOTAL.fetch_add(1, Relaxed) + 1;
    let now = Instant::now();
    let cur_prep = || std::array::from_fn(|i| crate::host::PREPARING[i].load(Relaxed));
    let cur_card = || std::array::from_fn(|i| crate::port_cbv::TRACE_CARD_STEPS[i].load(Relaxed));
    let cur_upq = || std::array::from_fn(|i| crate::port_cbv::TRACE_UPQ[i].load(Relaxed));
    let cur_us = || std::array::from_fn(|i| crate::port_cbv::TRACE_US[i].load(Relaxed));
    let mut need_prime = false;
    let prev = guard.get_or_insert_with(|| {
        need_prime = phase2;
        if submit_trace {
            Prev {
                at: now,
                frames: 0,
                busy: STATS[BUSY].load(Relaxed),
                runs: STATS[RUNS].load(Relaxed),
                joined: STATS[JOINED].load(Relaxed),
                drawn: crate::draw::drawn(),
                prep: cur_prep(),
                card: cur_card(),
                upq: cur_upq(),
                cbv: crate::port_cbv::trace_snapshot(),
                us: cur_us(),
                heap_us: crate::draw::HEAP_BUFFER_MICROS.load(Relaxed),
            }
        } else {
            Prev {
                at: now,
                frames: 0,
                busy: 0,
                runs: 0,
                joined: 0,
                drawn: 0,
                prep: [0; 4],
                card: [0; 4],
                upq: [0; 4],
                cbv: [0; 7],
                us: [0; 4],
                heap_us: 0,
            }
        }
    });
    prev.frames += 1;
    let elapsed = now.duration_since(prev.at);
    if elapsed < Duration::from_secs(5) {
        drop(guard);
        if need_prime {
            // 首次 Present 立即锁定时序基线，确保首个 5 秒窗口即可输出 PHASE2 统计。
            crate::phase2_prof::emit_breakdown(0);
        }
        return;
    }
    if submit_trace {
        let f = f64::from(prev.frames).max(1.0);
        let secs = elapsed.as_secs_f64();
        let fps = f / secs;
        let ms = secs * 1000.0 / f;
        let busy = STATS[BUSY].load(Relaxed);
        let runs = STATS[RUNS].load(Relaxed);
        let joined = STATS[JOINED].load(Relaxed);
        let drawn = crate::draw::drawn();
        let prep = cur_prep();
        let card = cur_card();
        let upq = cur_upq();
        let cbv = crate::port_cbv::trace_snapshot();
        let us = cur_us();
        let heap_us = crate::draw::HEAP_BUFFER_MICROS.load(Relaxed);
        let d_busy = busy.saturating_sub(prev.busy) as f64 / 1000.0 / f;
        let d_runs = runs.saturating_sub(prev.runs) as f64 / f;
        let d_joined = joined.saturating_sub(prev.joined) as f64 / f;
        let d_drawn = drawn.saturating_sub(prev.drawn) as f64 / f;
        let copy_ms = prep[0].saturating_sub(prev.prep[0]) as f64 / 1000.0 / f;
        let copy_mb = prep[1].saturating_sub(prev.prep[1]) as f64 / 1e6 / f;
        let tex_ms = prep[2].saturating_sub(prev.prep[2]) as f64 / 1000.0 / f;
        let tex_mb = prep[3].saturating_sub(prev.prep[3]) as f64 / 1e6 / f;
        let card_fills = card[0].saturating_sub(prev.card[0]) as f64 / f;
        let card_copies = card[1].saturating_sub(prev.card[1]) as f64 / f;
        let card_kb = card[2].saturating_sub(prev.card[2]) as f64 / 1024.0 / f;
        let card_ref = card[3].saturating_sub(prev.card[3]) as f64 / f;
        let upq_subs = upq[0].saturating_sub(prev.upq[0]) as f64 / f;
        let upq_mb = upq[1].saturating_sub(prev.upq[1]) as f64 / 1_048_576.0 / f;
        let cbv_place = cbv[0].saturating_sub(prev.cbv[0]) as f64 / f;
        let cbv_shadow = cbv[5].saturating_sub(prev.cbv[5]) as f64 / f;
        let cbv_shadow_kb = cbv[6].saturating_sub(prev.cbv[6]) as f64 / 1024.0 / f;
        let cbv_copy = cbv[2].saturating_sub(prev.cbv[2]) as f64 / f;
        let cbv_align = cbv[3].saturating_sub(prev.cbv[3]) as f64 / f;
        let card_ms = us[0].saturating_sub(prev.us[0]) as f64 / 1000.0 / f;
        let upq_ms = us[1].saturating_sub(prev.us[1]) as f64 / 1000.0 / f;
        let run_ms = us[2].saturating_sub(prev.us[2]) as f64 / 1000.0 / f;
        let pres_ms = us[3].saturating_sub(prev.us[3]) as f64 / 1000.0 / f;
        let d_heap_ms = heap_us.saturating_sub(prev.heap_us) as f64 / 1000.0 / f;
        tracing::info!(
            "SUBMIT_TRACE: {fps:.2} fps ({ms:.1} ms/f) | busy={d_busy:.1}ms(run={run_ms:.1} pres={pres_ms:.1} card={card_ms:.1} upq={upq_ms:.1}) \
             runs={d_runs:.1} joined={d_joined:.1} draws={d_drawn:.0} | \
             copies={copy_ms:.1}ms/{copy_mb:.1}MB tex={tex_ms:.1}ms/{tex_mb:.1}MB heap_buf={d_heap_ms:.1}ms | \
             card_steps={card_fills:.0}f/{card_copies:.1}c/{card_kb:.0}KB/ref={card_ref:.2} | upq={upq_subs:.1}s/{upq_mb:.1}MB | \
             port_cbv=place:{cbv_place:.0} shadow:{cbv_shadow:.0}({cbv_shadow_kb:.0}KB) copy:{cbv_copy:.0} unalign:{cbv_align:.0}"
        );
        *prev = Prev { at: now, frames: 0, busy, runs, joined, drawn, prep, card, upq, cbv, us, heap_us };
    } else {
        prev.at = now;
        prev.frames = 0;
    }
    drop(guard);
    if phase2 {
        crate::phase2_prof::emit_breakdown(total_presented);
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
        fn units(&self) -> usize {
            match self {
                T::Run(..) | T::Slow(..) => 1,
                T::Group(names, ..) => names.len(),
                _ => 0,
            }
        }
        fn submitted(units: usize) {
            HOOKED.with(|h| {
                if let Some(log) = &*h.borrow() {
                    log.lock().unwrap().push(format!("after {units}"));
                }
            });
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        /// Where [`Work::submitted`] is told, if anywhere.
        static HOOKED: std::cell::RefCell<Option<Log>> = const { std::cell::RefCell::new(None) };
    }

    #[test]
    fn the_hook_after_a_submission_comes_before_what_follows_it() {
        let lane = Lane::new();
        let log: Log = Default::default();
        HOOKED.set(Some(log.clone()));
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [run("a")]);
        lane.push(2, [T::Wait(f, 1), run("held")]);
        lane.push(1, [part("x"), T::Signal(f, 1, log.clone()), part("y")]);
        lane.push(1, [T::Present("present", log.clone()), run("next frame")]);
        look(&lane);
        HOOKED.set(None);
        assert_eq!(
            *log.lock().unwrap(),
            [
                "a",
                "after 1",
                "x+y",
                "after 2",
                "held",
                "after 1",
                "present",
                "next frame",
                "after 1"
            ]
        );
    }

    #[test]
    fn the_idle_hook_is_called_while_it_asks_to_be() {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        static WANTED: AtomicU64 = AtomicU64::new(0);
        struct I(Log);
        impl Work for I {
            type Ask = ();
            fn ask(&self) -> Option<()> {
                None
            }
            fn met(_: &()) -> bool {
                true
            }
            fn shows(&self) -> bool {
                false
            }
            fn runs(&self) -> bool {
                true
            }
            fn go(self, _: bool) {
                self.0.lock().unwrap().push("run".into());
            }
            fn idle() -> bool {
                CALLS.fetch_add(1, Relaxed);
                WANTED.load(Relaxed) > 0 && WANTED.fetch_sub(1, Relaxed) > 1
            }
        }
        let lane: &'static Lane<I> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        lane.push(1, [I(log.clone())]);
        lane.drain();
        while CALLS.load(Relaxed) == 0 {
            std::thread::yield_now();
        }
        assert_eq!(*log.lock().unwrap(), ["run"]);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(CALLS.load(Relaxed), 1, "not asked again: it sleeps");
        // Asked for 4 more calls after the look: they come by the timer alone.
        WANTED.store(5, Relaxed);
        lane.push(1, [I(log.clone())]);
        let began = std::time::Instant::now();
        while CALLS.load(Relaxed) < 6 {
            assert!(
                began.elapsed() < Duration::from_secs(5),
                "{}",
                CALLS.load(Relaxed)
            );
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(CALLS.load(Relaxed), 6);
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went (what is behind a wait may be written only
    /// before it is met); one taken along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    #[test]
    fn push_behind_lazy_skips_builder_when_running_inline_and_never_loses_wakeup() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();

        // 队列为空且 `always=false` 时直接走 `now()`，绝不调用惰性构造闭包。
        let mut inline_ran = false;
        lane.push_behind_lazy(
            1,
            false,
            || panic!("空队列内联路径不应构造入队项"),
            || {
                inline_ran = true;
            },
        );
        assert!(inline_ran);

        // 并发高频推入 + 惰性信号与等待，验证 `state.asked == state.served` 条件唤醒零丢唤醒。
        const ROUNDS: u64 = 128;
        for r in 1..=ROUNDS {
            lane.push_one(1, T::Run("r", log.clone()));
            let log_sig = log.clone();
            lane.push_behind_lazy(
                1,
                false,
                || T::Signal(f, r, log_sig),
                || crate::fence::set(f as This, r),
            );
            lane.push_behind_lazy(
                2,
                value(f) < r,
                || T::Wait(f, r),
                || {},
            );
            lane.push_one(2, T::Run("w", log.clone()));
        }
        lane.drain();
        let deadline = Instant::now() + Duration::from_secs(5);
        while value(f) < ROUNDS || log.lock().unwrap().len() < (ROUNDS as usize) * 2 {
            assert!(Instant::now() < deadline, "条件唤醒发生丢唤醒：fence={}", value(f));
            std::thread::yield_now();
        }
        assert_eq!(value(f), ROUNDS);
    }

    #[test]
    fn has_ask_avoids_cloning_ask_payload() {
        struct CountingAsk {
            waits: bool,
            ask_calls: Arc<AtomicU64>,
        }
        impl Work for CountingAsk {
            type Ask = ();
            fn ask(&self) -> Option<()> {
                self.ask_calls.fetch_add(1, Relaxed);
                self.waits.then_some(())
            }
            fn has_ask(&self) -> bool {
                self.waits
            }
            fn met(_: &()) -> bool {
                true
            }
            fn met_fast(&self) -> Option<bool> {
                Some(true)
            }
            fn shows(&self) -> bool {
                false
            }
            fn runs(&self) -> bool {
                !self.waits
            }
            fn go(self, _: bool) {}
        }
        let calls = Arc::new(AtomicU64::new(0));
        let lane: Lane<CountingAsk> = Lane::new();
        lane.push(
            1,
            [
                CountingAsk { waits: true, ask_calls: calls.clone() },
                CountingAsk { waits: false, ask_calls: calls.clone() },
            ],
        );
        let limit = lane.lock().next;
        lane.look(limit);
        assert_eq!(calls.load(Relaxed), 0, "met_fast + has_ask 应完全避免调用 ask()");
    }

    #[test]
    fn unfold_lists_tls_reuses_capacity_and_handles_reentrancy() {
        UNFOLD_LISTS.with(|cell| cell.borrow_mut().clear());
        let ptr_first = {
            let mut a = UnfoldLists::new();
            let slice = a.fill_iter((1..=8usize).map(|v| v as This));
            assert_eq!(slice.len(), 8);
            // 嵌套借用不得因 RefCell 重复 borrow 而 panic。
            let mut nested = UnfoldLists::new();
            let inner = nested.fill_iter((10..=12usize).map(|v| v as This));
            assert_eq!(inner.len(), 3);
            slice.as_ptr()
        };
        let ptr_second = {
            let mut b = UnfoldLists::new();
            let slice = b.fill_iter((1..=4usize).map(|v| v as This));
            assert_eq!(slice.len(), 4);
            slice.as_ptr()
        };
        assert_eq!(ptr_first, ptr_second, "TLS 展开缓冲应复用已归还的堆容量");

        // 超过容量上限的超大缓冲不应滞留在 TLS 中。
        {
            let mut huge = UnfoldLists::new();
            let slice = huge.fill_iter((1..=(UNFOLD_LISTS_CAP_MAX + 32)).map(|v| v as This));
            assert_eq!(slice.len(), UNFOLD_LISTS_CAP_MAX + 32);
        }
        let retained_cap = UNFOLD_LISTS.with(|cell| cell.borrow().capacity());
        assert!(retained_cap <= UNFOLD_LISTS_CAP_MAX);
    }

    #[test]
    fn can_take_along_cutoff_splits_batch_and_preserves_order() {
        thread_local! {
            static ALLOW_JOIN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
            static LOG_HOOK: std::cell::RefCell<Option<Log>> = const { std::cell::RefCell::new(None) };
        }
        struct CutGroup(Vec<&'static str>, Log);
        impl Work for CutGroup {
            type Ask = ();
            fn ask(&self) -> Option<()> {
                None
            }
            fn met(_: &()) -> bool {
                true
            }
            fn can_take_along(&self) -> bool {
                ALLOW_JOIN.get() && self.0.len() < 4
            }
            fn shows(&self) -> bool {
                false
            }
            fn runs(&self) -> bool {
                true
            }
            fn take_along(&mut self, next: Self) -> Result<bool, Self> {
                if !self.can_take_along() {
                    return Err(next);
                }
                self.0.extend(next.0);
                // 合并至 2 个批次后模拟到达半周期截断线，阻断继续合批。
                if self.0.len() >= 2 {
                    ALLOW_JOIN.set(false);
                }
                Ok(true)
            }
            fn go(self, _: bool) {
                self.1.lock().unwrap().push(self.0.join("+"));
            }
            fn units(&self) -> usize {
                self.0.len()
            }
            fn submitted(units: usize) {
                LOG_HOOK.with(|h| {
                    if let Some(log) = &*h.borrow() {
                        log.lock().unwrap().push(format!("after {units}"));
                    }
                });
                // 模拟放行挂起真帧后恢复后续合批许可。
                ALLOW_JOIN.set(true);
            }
        }
        let lane: Lane<CutGroup> = Lane::new();
        let log: Log = Default::default();
        ALLOW_JOIN.set(true);
        LOG_HOOK.set(Some(log.clone()));
        lane.push(
            1,
            [
                CutGroup(vec!["a"], log.clone()),
                CutGroup(vec!["b"], log.clone()),
                CutGroup(vec!["c"], log.clone()),
                CutGroup(vec!["d"], log.clone()),
            ],
        );
        let limit = lane.lock().next;
        lane.look(limit);
        LOG_HOOK.set(None);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b", "after 2", "c+d", "after 2"],
            "截断合批应在放行点及时触发 submitted(units) 并保持严格提交顺序"
        );
    }
}
