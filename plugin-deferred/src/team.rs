//! Worker threads that share the tasks of a model's computation with the
//! thread that asks for it: [`Team::run`] hands out the tasks of one phase,
//! each thread takes the next task left, and the call returns once all are
//! done. A thread waits spinning for [`SPIN`], then asleep on a futex, so a
//! model's phases a few microseconds apart cost no wake-up, an idle stream costs
//! no CPU, and a real-time caller lets a preempted worker have its CPU and never
//! computes past `RLIMIT_RTTIME` waiting for one.

use crate::Realtime;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a thread spins for the next phase or the other threads' tasks
/// before it sleeps.
pub const SPIN: Duration = Duration::from_micros(50);

/// One phase: on the stack of [`Team::run`]'s caller until every worker that
/// took it has let go.
struct Job<'a> {
    task: &'a (dyn Fn(usize, usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
    failed: AtomicBool,
}

impl Job<'_> {
    /// Takes tasks until none is left, as thread `thread`.
    fn work(&self, thread: usize) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.tasks {
                return;
            }
            if !plugin_guard::no_unwind(false, || {
                (self.task)(i, thread);
                true
            }) {
                self.failed.store(true, Ordering::Release);
            }
        }
    }
}

struct Shared {
    /// The phase being run, null between phases.
    job: AtomicPtr<Job<'static>>,
    /// Counts phases, the word a waiting worker sleeps on.
    generation: AtomicU32,
    /// Workers between reading `job` and letting it go, the word the caller sleeps
    /// on.
    active: AtomicU32,
    caller_sleeps: AtomicBool,
    sleepers: AtomicUsize,
    stop: AtomicBool,
    /// Each worker's thread id, 0 until it runs.
    tids: Vec<AtomicI32>,
}

/// The calling thread and `workers` more.
pub struct Team {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// The caller's real-time priority the workers were last given, `None`
    /// before any.
    priority: Option<Option<u32>>,
    /// Each worker's claim on that priority.
    claims: Vec<Option<Realtime>>,
}

impl Team {
    /// Starts `workers` threads named `name`, which the scheduler places.
    ///
    /// # Panics
    /// If a thread cannot be started.
    #[must_use]
    pub fn new(workers: usize, name: &str) -> Self {
        Self::start(workers, name, &[])
    }

    /// Starts `workers` threads named `name`, each kept on its own CPU of
    /// `cpus`, in turn.
    ///
    /// # Panics
    /// If a thread cannot be started.
    #[must_use]
    pub fn pinned(workers: usize, name: &str, cpus: &[usize]) -> Self {
        Self::start(workers, name, cpus)
    }

    fn start(workers: usize, name: &str, cpus: &[usize]) -> Self {
        let shared = Arc::new(Shared {
            job: AtomicPtr::new(std::ptr::null_mut()),
            generation: AtomicU32::new(0),
            active: AtomicU32::new(0),
            caller_sleeps: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            tids: (0..workers).map(|_| AtomicI32::new(0)).collect(),
        });
        let threads = (1..=workers)
            .map(|thread| {
                let shared = Arc::clone(&shared);
                let pin = (!cpus.is_empty()).then(|| cpus[(thread - 1) % cpus.len()]);
                std::thread::Builder::new()
                    .name(name.into())
                    .spawn(move || {
                        if let Some(cpu) = pin {
                            ops::cpus::pin(cpu);
                        }
                        // Tasks run with denormals flushed, as the numeric
                        // callers run theirs: a decaying state would otherwise
                        // slow the worker that met it a hundredfold.
                        let _denormals = ops::DenormalGuard::new();
                        // SAFETY: no preconditions.
                        let tid = unsafe { libc::gettid() };
                        shared.tids[thread - 1].store(tid, Ordering::Release);
                        serve(&shared, thread);
                    })
                    .expect("start a team thread")
            })
            .collect();
        Self {
            shared,
            threads,
            priority: None,
            claims: (0..workers).map(|_| None).collect(),
        }
    }

    /// Gives the workers the calling thread's real-time priority, or takes
    /// theirs away when it has none, once it changes: set by the process where
    /// it may, else asked of RTKit when `may_block` (never on a host's audio
    /// thread, where asking allocates). A worker that has not run yet is
    /// followed on a later call.
    pub fn follow_caller(&mut self, may_block: bool) {
        let ready = self
            .shared
            .tids
            .iter()
            .all(|t| t.load(Ordering::Acquire) != 0);
        if !ready {
            return;
        }
        let priority = caller_priority();
        if self.priority != Some(priority) {
            for (tid, claim) in self.shared.tids.iter().zip(&mut self.claims) {
                share_priority(tid.load(Ordering::Acquire), priority, claim, may_block);
            }
            self.priority = Some(priority);
        }
    }

    /// Threads that take tasks: the caller and the workers.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs `task(index, thread)` for every `index < tasks`, the caller as
    /// thread 0 and each worker as its own number, and returns once all have
    /// returned. Tasks of a phase run in any order and at once.
    ///
    /// # Panics
    /// If a task panicked, once every task has returned.
    pub fn run(&mut self, tasks: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        let job = Job {
            task,
            tasks,
            next: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        };
        let shared = &*self.shared;
        if !self.threads.is_empty() && tasks > 1 {
            let pointer = std::ptr::from_ref(&job).cast_mut().cast::<Job<'static>>();
            shared.job.store(pointer, Ordering::SeqCst);
            shared.generation.fetch_add(1, Ordering::SeqCst);
            if shared.sleepers.load(Ordering::SeqCst) > 0 {
                futex_wake(&shared.generation);
            }
        }
        job.work(0);
        // Every task is taken. A worker that read the job before it is withdrawn
        // here holds it, and its tasks, until it decrements `active`; one that
        // reads after finds it null.
        shared.job.store(std::ptr::null_mut(), Ordering::SeqCst);
        let start = Instant::now();
        loop {
            let active = shared.active.load(Ordering::SeqCst);
            if active == 0 {
                break;
            }
            if start.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            shared.caller_sleeps.store(true, Ordering::SeqCst);
            futex_wait(&shared.active, active, None);
            shared.caller_sleeps.store(false, Ordering::SeqCst);
        }
        assert!(!job.failed.load(Ordering::Acquire), "a team task panicked");
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        // Ended while their threads live, so the broker asks nothing for an id that
        // another thread takes after them.
        self.claims.clear();
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        futex_wake(&self.shared.generation);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// A worker's loop: waits for the next phase, takes its tasks, until stopped.
/// It counts from the generation the team started with, so a phase or the stop
/// that came before the thread ran is not missed.
fn serve(shared: &Shared, thread: usize) {
    let mut seen = 0;
    loop {
        let start = Instant::now();
        loop {
            let now = shared.generation.load(Ordering::SeqCst);
            if now != seen {
                seen = now;
                break;
            }
            if start.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            if shared.generation.load(Ordering::SeqCst) == seen {
                futex_wait(&shared.generation, seen, None);
            }
            shared.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
        if shared.stop.load(Ordering::SeqCst) {
            return;
        }
        shared.active.fetch_add(1, Ordering::SeqCst);
        let job = shared.job.load(Ordering::SeqCst);
        if !job.is_null() {
            // SAFETY: `run` keeps the job alive until `active` returns to zero,
            // and withdraws it before it waits for that.
            unsafe { &*job }.work(thread);
        }
        // Any change of `active` keeps the caller from falling asleep; one asleep
        // is woken by the last to let go.
        if shared.active.fetch_sub(1, Ordering::SeqCst) == 1
            && shared.caller_sleeps.load(Ordering::SeqCst)
        {
            futex_wake(&shared.active);
        }
    }
}

/// The calling thread's real-time priority as the kernel has it, `None`
/// at any other policy: RTKit raises a thread behind glibc's cached policy.
pub fn caller_priority() -> Option<u32> {
    // SAFETY: plain value types; zero is a valid `sched_param`.
    let mut param: libc::sched_param = unsafe { std::mem::zeroed() };
    // SAFETY: 0 is the calling thread and the out-parameter is valid.
    let (policy, read) = unsafe {
        (
            libc::sched_getscheduler(0),
            libc::sched_getparam(0, &mut param),
        )
    };
    let realtime = policy >= 0
        && read == 0
        && matches!(
            policy & !libc::SCHED_RESET_ON_FORK,
            libc::SCHED_FIFO | libc::SCHED_RR
        )
        && param.sched_priority > 0;
    realtime.then(|| param.sched_priority.unsigned_abs())
}

/// A worker, thread `tid`, at `priority`, the caller's: set by the process
/// where it may, else asked of RTKit's broker when `may_block` (never on a
/// host's audio thread, where asking allocates). `None` leaves real time;
/// the claim stays, so the broker still undoes a grant on its way.
pub fn share_priority(
    tid: libc::pid_t,
    priority: Option<u32>,
    claim: &mut Option<Realtime>,
    may_block: bool,
) {
    let Some(priority) = priority else {
        if let Some(claim) = claim {
            // One still real-time can only be one the process could not
            // lower, which the next call does not change either.
            claim.leave();
        }
        return;
    };
    *claim = Realtime::set(tid, priority)
        .or_else(|| may_block.then(|| Realtime::request(tid, priority)));
}

/// Sleeps while `word` holds `seen`, until [`futex_wake`] or for `limit`; it may
/// return sooner for no reason. Without a limit, whoever changes `word` must wake it.
pub fn futex_wait(word: &AtomicU32, seen: u32, limit: Option<Duration>) {
    let timeout = limit.map(|limit| libc::timespec {
        tv_sec: limit.as_secs().cast_signed(),
        tv_nsec: limit.subsec_nanos().into(),
    });
    let timeout = timeout
        .as_ref()
        .map_or(std::ptr::null(), std::ptr::from_ref);
    // SAFETY: `word` is a live, aligned u32 and `timeout` null or a valid timespec; the
    // kernel only reads them. Any return sends the caller back to its checks.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            seen,
            timeout,
        );
    }
}

/// Wakes every thread of this process in [`futex_wait`] on `word`.
pub fn futex_wake(word: &AtomicU32) {
    // SAFETY: `word` is a live, aligned u32.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            i32::MAX,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_task_once() {
        let mut team = Team::new(3, "team-test");
        for tasks in [0, 1, 2, 7, 64] {
            let counts: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            team.run(tasks, &|i, thread| {
                assert!(thread < 4);
                counts[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                counts.iter().all(|c| c.load(Ordering::Relaxed) == 1),
                "{tasks} tasks"
            );
        }
    }

    /// A worker that starts after the team is dropped still sees the stop.
    #[test]
    fn drops_before_workers_start() {
        for _ in 0..50 {
            drop(Team::new(4, "team-test"));
        }
    }

    /// Guards: idle cost: an idle worker makes no timed wake, and the next phase
    /// wakes it.
    #[test]
    fn idle_worker_sleeps_until_a_phase() {
        let reached = |what: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !what() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            what()
        };
        let mut team = Team::new(1, "team-test");
        assert!(reached(&|| {
            team.shared.tids[0].load(Ordering::Acquire) != 0
                && team.shared.sleepers.load(Ordering::SeqCst) == 1
        }));
        let sleeps = || {
            let tid = team.shared.tids[0].load(Ordering::Acquire);
            let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).unwrap();
            let count = status
                .lines()
                .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"));
            count.unwrap().trim().parse::<u64>().unwrap()
        };
        let before = sleeps();
        std::thread::sleep(Duration::from_millis(300));
        let wakes = sleeps() - before;
        assert!(wakes < 10, "{wakes} wakes of an idle worker");

        let arrived = AtomicBool::new(false);
        team.run(2, &|_, thread| {
            if thread == 1 {
                arrived.store(true, Ordering::SeqCst);
            } else {
                reached(&|| arrived.load(Ordering::SeqCst));
            }
        });
        assert!(arrived.into_inner(), "the phase left the worker asleep");
    }

    /// Guards: the host's life: a real-time caller that computed while it waits would
    /// meet `RLIMIT_RTTIME`, and the kernel kills the process then.
    #[test]
    fn caller_sleeps_through_late_worker() {
        let mut team = Team::new(1, "team-test");
        let arrived = AtomicBool::new(false);
        let mut computed = Duration::ZERO;
        while !arrived.load(Ordering::SeqCst) {
            let before = crate::realtime::thread_cpu_time();
            team.run(2, &|_, thread| {
                if thread == 1 {
                    arrived.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(300));
                } else {
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            computed = crate::realtime::thread_cpu_time().saturating_sub(before);
        }
        assert!(computed < Duration::from_millis(50), "{computed:?}");
    }

    #[test]
    fn panic_reaches_caller_after_all_tasks() {
        let mut team = Team::new(2, "team-test");
        let done = AtomicUsize::new(0);
        let caught = plugin_guard::no_unwind(true, || {
            team.run(8, &|i, _| {
                if i == 3 {
                    panic!("task 3");
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
            false
        });
        assert!(caught);
        assert_eq!(done.load(Ordering::Relaxed), 7);
        // The team still runs phases after a failed one.
        let after = AtomicUsize::new(0);
        team.run(4, &|_, _| {
            after.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(after.load(Ordering::Relaxed), 4);
    }
}
