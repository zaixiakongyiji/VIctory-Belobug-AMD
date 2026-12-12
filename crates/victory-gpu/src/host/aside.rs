//! Work for a list that a thread of ours does while the title records on:
//! the pass over the heap's buffer views (`crate::draw`), which took 12 to 17
//! ms of one recording thread at the frame's first list that needs it, with
//! the submission of that list, and of those behind it, waiting.
//! `VICTORY_HEAP_PASS_ASIDE=0`: done where it is needed, as before.
//!
//! What it finds are refreshes of host copies, which are steps of the list
//! for its submission, and what it makes are descriptors, which the card
//! reads when the list runs: both are there when the list is closed
//! (`HostList::close` waits), and the refreshes stand at the place in the
//! list's steps where the pass was begun.

use super::*;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64};

/// A host copy, and the title memory of it (from, to).
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

type Work = Box<dyn FnOnce() -> Vec<Refresh> + Send>;
type TailWork = Box<dyn FnOnce() + Send>;

thread_local! {
    /// 旁路任务执行期间登记的后置收尾任务：在 `Coming` 发布结果唤醒 `HostList::close` 之后再异步执行。
    static PENDING_TAIL: RefCell<Option<TailWork>> = const { RefCell::new(None) };
    /// 当前线程是否正在执行 `Coming` 任务闭包（避免同步直跑路径丢失收尾工作）。
    static IN_COMING_WORK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// 在 `aside` 任务执行期间登记一个后置收尾闭包（如 `evict_dead_copies`、`watch::look_at_holes`）：
/// 仅在发布结果并唤醒 `HostList::close` 之后，由 `victory-aside` 尾段空闲期执行；
/// 若当前不在 `aside` 任务内（同步降级路径），则直接内联执行。
pub(crate) fn defer_after_publish(tail: impl FnOnce() + Send + 'static) {
    if IN_COMING_WORK.get() {
        let prev = PENDING_TAIL.with(|slot| slot.borrow_mut().replace(Box::new(tail)));
        if let Some(prev) = prev {
            // 极罕见同轮多次登记时合并为顺次执行。
            PENDING_TAIL.with(|slot| {
                if let Some(cur) = slot.borrow_mut().take() {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        prev();
                        cur();
                    }));
                }
            });
        }
    } else {
        tail();
    }
}

fn take_pending_tail() -> Option<TailWork> {
    PENDING_TAIL.with(|slot| slot.borrow_mut().take())
}

struct WorkScope;

impl WorkScope {
    fn enter() -> Self {
        PENDING_TAIL.with(|slot| {
            *slot.borrow_mut() = None;
        });
        IN_COMING_WORK.set(true);
        Self
    }
}

impl Drop for WorkScope {
    fn drop(&mut self) {
        IN_COMING_WORK.set(false);
    }
}

static ASIDE_QUEUE: OnceLock<Option<&'static Queue>> = OnceLock::new();

fn aside_queue() -> Option<&'static Queue> {
    *ASIDE_QUEUE.get_or_init(|| {
        let queue: &'static Queue = Box::leak(Box::new(Queue::new()));
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-aside");
                // 强制保底 `ABOVE_NORMAL`，防止 `VICTORY_HELPER_PRIORITY=0` 下被普通后台线程抢占造成关闭等待。
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    // SAFETY: 仅提升当前 `victory-aside` 工作线程优先级。
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                }
                queue.worker_loop();
            })
            .ok()
            .map(|_| queue)
    })
}

const STATE_PENDING: u8 = 0;
const STATE_RUNNING: u8 = 1;
const STATE_DONE: u8 = 2;

/// 等待正在后台收尾的任务时的有界微自旋次数（~1-2 µs），捕获即将完成的任务免去 OS 条件变量切换抖动。
const WAIT_SPIN_ITERS: usize = 32;

/// What is being found, until it is.
/// 支持在后台线程尚未领走任务时由等待方直接内联抢占执行（免二次加锁回取结果），消除线程唤醒与排队尾延迟。
pub(crate) struct Coming {
    state: AtomicU8,
    enqueued: std::time::Instant,
    work: Mutex<Option<Work>>,
    result: Mutex<Option<Vec<Refresh>>>,
    done: std::sync::Condvar,
}

/// Since the last frame line: microseconds lists waited at their close.
pub(crate) static WAITED: AtomicU64 = AtomicU64::new(0);

/// 旁路队列诊断统计：
/// `[0]` 提交总数、`[1]` `wait` 命中已完成快路径次数、`[2]` 等待方内联抢占次数、`[3]` 阻塞等待运行中任务次数、
/// `[4]` 内联抢占微秒数、`[5]` 阻塞等待微秒数、`[6]` 后台线程排队微秒数、`[7]` 后台线程执行微秒数。
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

impl Coming {
    fn new(work: Work) -> Self {
        Coming {
            state: AtomicU8::new(STATE_PENDING),
            enqueued: std::time::Instant::now(),
            work: Mutex::new(Some(work)),
            result: Mutex::new(None),
            done: std::sync::Condvar::new(),
        }
    }

    #[inline]
    fn is_pending(&self) -> bool {
        self.state.load(Ordering::Acquire) == STATE_PENDING
    }

    /// 供后台线程尝试抢占并发布结果；已被等待方抢占或已完成时零锁快速跳过。
    fn run_if_pending(&self) -> bool {
        if !self.is_pending() {
            return false;
        }
        if self
            .state
            .compare_exchange(STATE_PENDING, STATE_RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        let queue_us = self.enqueued.elapsed().as_micros() as u64;
        let run_began = std::time::Instant::now();
        let work = self.work.lock().unwrap_or_else(|e| e.into_inner()).take();
        // (However it ends, the list that waits goes on.)
        let found = match work {
            Some(work) => {
                let _aside = crate::timeline::span("beside: the heap's views");
                let _scope = WorkScope::enter();
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default()
            }
            None => Vec::new(),
        };
        let tail = take_pending_tail();
        let run_us = run_began.elapsed().as_micros() as u64;
        STATS[6].fetch_add(queue_us, Ordering::Relaxed);
        STATS[7].fetch_add(run_us, Ordering::Relaxed);
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(found);
        self.state.store(STATE_DONE, Ordering::Release);
        drop(slot);
        self.done.notify_all();
        // 先唤醒 `HostList::close`，再在 `victory-aside` 尾段执行非阻塞维护工作（`evict_dead_copies`/`look_at_holes`）。
        if let Some(tail) = tail {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(tail));
        }
        true
    }

    /// 供等待方在后台线程尚未领走任务时直接内联抢占执行，零中转直接返回结果。
    fn run_inline_steal(&self) -> Option<Vec<Refresh>> {
        if !self.is_pending() {
            return None;
        }
        if self
            .state
            .compare_exchange(STATE_PENDING, STATE_RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        let work = self.work.lock().unwrap_or_else(|e| e.into_inner()).take();
        let found = match work {
            Some(work) => {
                let _aside = crate::timeline::span("beside: the heap's views");
                let _scope = WorkScope::enter();
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default()
            }
            None => Vec::new(),
        };
        let tail = take_pending_tail();
        // 在 `result` 锁下发布 `STATE_DONE` 并唤醒任何其他等待者，保证严格无遗漏唤醒。
        let _guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        self.state.store(STATE_DONE, Ordering::Release);
        drop(_guard);
        self.done.notify_all();
        // 内联抢占来自录制/关闭热线程：将尾段维护投递给 `victory-aside` 后台异步消化，避免堵住关闭路径。
        if let Some(tail) = tail {
            if let Some(queue) = ASIDE_QUEUE.get().copied().flatten() {
                queue.push_tail(tail);
            } else {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(tail));
            }
        }
        Some(found)
    }

    /// What was found.
    pub(crate) fn wait(&self) -> Vec<Refresh> {
        // 已完成快路径：直接取走结果，不计入关闭等待耗时。
        if self.state.load(Ordering::Acquire) == STATE_DONE {
            STATS[1].fetch_add(1, Ordering::Relaxed);
            return self
                .result
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_default();
        }
        let began = std::time::Instant::now();
        let _waiting = crate::timeline::span("a list's close waits for the heap's views");
        // 若后台线程尚未启动该任务（仍在唤醒或忙于前序任务），直接在等待线程抢占执行并直返结果。
        if let Some(found) = self.run_inline_steal() {
            let us = began.elapsed().as_micros() as u64;
            WAITED.fetch_add(us, Ordering::Relaxed);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            STATS[4].fetch_add(us, Ordering::Relaxed);
            return found;
        }
        // 后台线程已开始执行：先做极短有界自旋捕获即将完成态，避免无谓内核睡眠抖动。
        for _ in 0..WAIT_SPIN_ITERS {
            if self.state.load(Ordering::Acquire) == STATE_DONE {
                let found = self
                    .result
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .unwrap_or_default();
                let us = began.elapsed().as_micros() as u64;
                WAITED.fetch_add(us, Ordering::Relaxed);
                STATS[3].fetch_add(1, Ordering::Relaxed);
                STATS[5].fetch_add(us, Ordering::Relaxed);
                return found;
            }
            std::hint::spin_loop();
        }
        let mut found = self.result.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = found.take() {
                let us = began.elapsed().as_micros() as u64;
                WAITED.fetch_add(us, Ordering::Relaxed);
                STATS[3].fetch_add(1, Ordering::Relaxed);
                STATS[5].fetch_add(us, Ordering::Relaxed);
                return found;
            }
            if self.state.load(Ordering::Acquire) == STATE_DONE {
                let us = began.elapsed().as_micros() as u64;
                WAITED.fetch_add(us, Ordering::Relaxed);
                STATS[3].fetch_add(1, Ordering::Relaxed);
                STATS[5].fetch_add(us, Ordering::Relaxed);
                return Vec::new();
            }
            found = self.done.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_PASS_ASIDE").is_none_or(|v| v != "0"))
}

struct QueueState {
    jobs: VecDeque<std::sync::Arc<Coming>>,
    tails: VecDeque<TailWork>,
    idle_workers: usize,
    stopped: bool,
}

enum NextItem {
    Job(std::sync::Arc<Coming>),
    Tail(TailWork),
}

struct Queue {
    state: Mutex<QueueState>,
    wake: std::sync::Condvar,
}

impl Queue {
    fn new() -> Self {
        Queue {
            state: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                tails: VecDeque::new(),
                idle_workers: 0,
                stopped: false,
            }),
            wake: std::sync::Condvar::new(),
        }
    }

    fn worker_loop(&self) {
        // 线程启动时已强制保底 `ABOVE_NORMAL`（此处不再按 `VICTORY_HELPER_PRIORITY` 降回 `NORMAL`）。
        loop {
            let next = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    // 队首跳过已被等待方内联抢占的任务，直接推进到真正待执行的 FIFO 队头。
                    while state.jobs.front().is_some_and(|t| !t.is_pending()) {
                        state.jobs.pop_front();
                    }
                    if let Some(task) = state.jobs.pop_front() {
                        break Some(NextItem::Job(task));
                    }
                    if let Some(tail) = state.tails.pop_front() {
                        break Some(NextItem::Tail(tail));
                    }
                    if state.stopped {
                        break None;
                    }
                    state.idle_workers += 1;
                    state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                    state.idle_workers -= 1;
                }
            };
            match next {
                Some(NextItem::Job(task)) => {
                    let _ = task.run_if_pending();
                }
                Some(NextItem::Tail(tail)) => {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(tail));
                }
                None => break,
            }
        }
    }

    fn push(&self, coming: std::sync::Arc<Coming>) {
        let should_wake = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.jobs.push_back(coming);
            state.idle_workers > 0
        };
        if should_wake {
            self.wake.notify_one();
        }
    }

    fn push_tail(&self, tail: TailWork) {
        let should_wake = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // 尾段维护有界上限 8 条，避免堆积拖慢真实 `jobs`。
            if state.tails.len() < 8 {
                state.tails.push_back(tail);
            }
            state.idle_workers > 0
        };
        if should_wake {
            self.wake.notify_one();
        }
    }

    #[cfg(test)]
    fn stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stopped = true;
        drop(state);
        self.wake.notify_all();
    }
}

/// `work` begins on the thread for it, one after another (FIFO); here and now
/// if there is no such thread.
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> std::sync::Arc<Coming> {
    let submitted = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let coming = std::sync::Arc::new(Coming::new(Box::new(work)));
    match aside_queue() {
        Some(queue) => queue.push(coming.clone()),
        None => {
            let _ = coming.run_if_pending();
        }
    }
    if submitted.is_multiple_of(300) {
        tracing::debug!(
            submitted,
            fast_hit = STATS[1].load(Ordering::Relaxed),
            stolen_inline = STATS[2].load(Ordering::Relaxed),
            waited_running = STATS[3].load(Ordering::Relaxed),
            steal_us = STATS[4].load(Ordering::Relaxed),
            block_us = STATS[5].load(Ordering::Relaxed),
            queue_wait_us = STATS[6].load(Ordering::Relaxed),
            worker_us = STATS[7].load(Ordering::Relaxed),
            "aside queue periodic stats"
        );
    }
    coming
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn what_is_found_is_waited_for_and_a_panic_lets_the_list_go_on() {
        let (started, started_rx) = std::sync::mpsc::channel::<()>();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let coming = begin(move || {
            let _ = started.send(());
            let _ = wait.recv();
            Vec::new()
        });
        // 等待后台线程真正开始执行，确认完成前结果为 None。
        started_rx.recv().unwrap();
        assert!(coming.result.lock().unwrap().is_none());
        go.send(()).unwrap();
        assert!(coming.wait().is_empty());
        assert!(begin(|| panic!("a panic of the work")).wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
    }

    #[test]
    fn queued_job_can_be_stolen_inline_while_worker_is_busy() {
        let (started, started_rx) = std::sync::mpsc::channel::<()>();
        let (release, release_rx) = std::sync::mpsc::channel::<()>();
        let blocker = begin(move || {
            let _ = started.send(());
            let _ = release_rx.recv();
            Vec::new()
        });
        started_rx.recv().unwrap();
        // 后台线程正被 blocker 占用，此时提交第二个任务并立即 wait：应直接内联抢占完成，不被 blocker 阻塞。
        let ran = std::sync::Arc::new(AtomicUsize::new(0));
        let ran_clone = ran.clone();
        let stolen = begin(move || {
            ran_clone.fetch_add(1, Ordering::AcqRel);
            Vec::new()
        });
        assert!(stolen.wait().is_empty());
        assert_eq!(ran.load(Ordering::Acquire), 1);
        // 释放 blocker 并确认其随后消费队列中的 stolen 句柄时不会重复执行。
        release.send(()).unwrap();
        assert!(blocker.wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
        assert_eq!(ran.load(Ordering::Acquire), 1);
    }

    #[test]
    fn fifo_order_preserved_when_middle_job_is_stolen_inline() {
        let queue = std::sync::Arc::new(Queue::new());
        let q_worker = queue.clone();
        let worker = std::thread::spawn(move || q_worker.worker_loop());

        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let order = std::sync::Arc::new(Mutex::new(Vec::<u32>::new()));

        let push_job = |q: &Queue, id: u32, log: std::sync::Arc<Mutex<Vec<u32>>>| {
            let c = std::sync::Arc::new(Coming::new(Box::new(move || {
                log.lock().unwrap().push(id);
                Vec::new()
            })));
            q.push(c.clone());
            c
        };

        // 任务 0 占住单 worker，排队任务 1、2、3。
        let order0 = order.clone();
        let job0 = std::sync::Arc::new(Coming::new(Box::new(move || {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
            order0.lock().unwrap().push(0);
            Vec::new()
        })));
        queue.push(job0.clone());
        started_rx.recv().unwrap();

        let job1 = push_job(&queue, 1, order.clone());
        let job2 = push_job(&queue, 2, order.clone());
        let job3 = push_job(&queue, 3, order.clone());

        // 抢占执行中间任务 2：必须在 job0 放行前完成，且不打乱剩余未抢占任务 1 -> 3 的 FIFO 顺序。
        assert!(job2.wait().is_empty());
        assert_eq!(*order.lock().unwrap(), vec![2]);

        release_tx.send(()).unwrap();
        assert!(job0.wait().is_empty());
        assert!(job1.wait().is_empty());
        assert!(job3.wait().is_empty());
        assert_eq!(*order.lock().unwrap(), vec![2, 0, 1, 3]);

        queue.stop();
        worker.join().unwrap();
    }

    #[test]
    fn concurrent_steal_vs_worker_runs_every_job_exactly_once_without_hang() {
        let queue = std::sync::Arc::new(Queue::new());
        let q_worker = queue.clone();
        let worker = std::thread::spawn(move || q_worker.worker_loop());

        const JOBS: usize = 256;
        let counts: std::sync::Arc<Vec<AtomicUsize>> =
            std::sync::Arc::new((0..JOBS).map(|_| AtomicUsize::new(0)).collect());
        let mut handles = Vec::with_capacity(JOBS);

        for i in 0..JOBS {
            let counts_ref = counts.clone();
            let c = std::sync::Arc::new(Coming::new(Box::new(move || {
                counts_ref[i].fetch_add(1, Ordering::AcqRel);
                if i % 17 == 0 {
                    panic!("simulated panic in job {i}");
                }
                Vec::new()
            })));
            queue.push(c.clone());
            // 一半立即等待（与 worker 并发抢占），另一半延后等待（覆盖已完成快路径与阻塞等待）。
            if i % 2 == 0 {
                assert!(c.wait().is_empty());
            } else {
                handles.push(c);
            }
        }
        for c in handles {
            assert!(c.wait().is_empty());
            // 重复 wait 应立即返回空，绝不死等。
            assert!(c.wait().is_empty());
        }
        for (i, hit) in counts.iter().enumerate() {
            assert_eq!(hit.load(Ordering::Acquire), 1, "job {i} must run exactly once");
        }

        queue.stop();
        worker.join().unwrap();
    }

    #[test]
    fn defer_after_publish_wakes_waiter_before_tail_finishes() {
        let queue = std::sync::Arc::new(Queue::new());
        let q_worker = queue.clone();
        let worker = std::thread::spawn(move || q_worker.worker_loop());

        let (work_started_tx, work_started_rx) = std::sync::mpsc::channel::<()>();
        let (work_go_tx, work_go_rx) = std::sync::mpsc::channel::<()>();
        let (tail_started_tx, tail_started_rx) = std::sync::mpsc::channel::<()>();
        let (tail_go_tx, tail_go_rx) = std::sync::mpsc::channel::<()>();
        let tail_done = std::sync::Arc::new(AtomicUsize::new(0));
        let tail_done_ref = tail_done.clone();

        let coming = std::sync::Arc::new(Coming::new(Box::new(move || {
            let _ = work_started_tx.send(());
            let _ = work_go_rx.recv();
            defer_after_publish(move || {
                let _ = tail_started_tx.send(());
                let _ = tail_go_rx.recv();
                tail_done_ref.fetch_add(1, Ordering::AcqRel);
            });
            Vec::new()
        })));
        queue.push(coming.clone());
        // 等待后台 worker 实际开始执行主任务（避免被当前线程内联抢占），再放行并调用 `wait()`。
        work_started_rx.recv().unwrap();
        work_go_tx.send(()).unwrap();
        // `wait()` 必须在尾段放行前即可返回，验证尾段已移出 `Coming` 阻塞边界。
        assert!(coming.wait().is_empty());
        tail_started_rx.recv().unwrap();
        assert_eq!(tail_done.load(Ordering::Acquire), 0);
        tail_go_tx.send(()).unwrap();
        // 放行后再派发一个由 worker 执行的同步点任务确保尾段已执行完毕。
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let barrier = std::sync::Arc::new(Coming::new(Box::new(move || {
            let _ = done_tx.send(());
            Vec::new()
        })));
        queue.push(barrier.clone());
        done_rx.recv().unwrap();
        assert!(barrier.wait().is_empty());
        assert_eq!(tail_done.load(Ordering::Acquire), 1);

        queue.stop();
        worker.join().unwrap();
    }
}
