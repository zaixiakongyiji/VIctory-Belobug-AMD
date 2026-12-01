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
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64};

/// A host copy, and the title memory of it (from, to).
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

type Work = Box<dyn FnOnce() -> Vec<Refresh> + Send>;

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
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default()
            }
            None => Vec::new(),
        };
        let run_us = run_began.elapsed().as_micros() as u64;
        STATS[6].fetch_add(queue_us, Ordering::Relaxed);
        STATS[7].fetch_add(run_us, Ordering::Relaxed);
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(found);
        self.state.store(STATE_DONE, Ordering::Release);
        drop(slot);
        self.done.notify_all();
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
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default()
            }
            None => Vec::new(),
        };
        // 在 `result` 锁下发布 `STATE_DONE` 并唤醒任何其他等待者，保证严格无遗漏唤醒。
        let _guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        self.state.store(STATE_DONE, Ordering::Release);
        drop(_guard);
        self.done.notify_all();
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
    idle_workers: usize,
    stopped: bool,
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
                idle_workers: 0,
                stopped: false,
            }),
            wake: std::sync::Condvar::new(),
        }
    }

    fn worker_loop(&self) {
        // (The submitting thread waits for its pass at the lists' close.)
        let mut priority = crate::cores::Priority::new();
        loop {
            let task = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    // 队首跳过已被等待方内联抢占的任务，直接推进到真正待执行的 FIFO 队头。
                    while state.jobs.front().is_some_and(|t| !t.is_pending()) {
                        state.jobs.pop_front();
                    }
                    if let Some(task) = state.jobs.pop_front() {
                        break Some(task);
                    }
                    if state.stopped {
                        break None;
                    }
                    state.idle_workers += 1;
                    state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                    state.idle_workers -= 1;
                }
            };
            let Some(task) = task else {
                break;
            };
            priority.keep();
            let _ = task.run_if_pending();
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
    static QUEUE: OnceLock<Option<&'static Queue>> = OnceLock::new();
    let submitted = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let coming = std::sync::Arc::new(Coming::new(Box::new(work)));
    let queue = QUEUE.get_or_init(|| {
        let queue: &'static Queue = Box::leak(Box::new(Queue::new()));
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-aside");
                queue.worker_loop();
            })
            .ok()
            .map(|_| queue)
    });
    match queue {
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
}
