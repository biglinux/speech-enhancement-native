//! Where the separator's worker thread runs, and at what priority, beside the
//! thread that calls the separator: off the caller's core, and as urgent as the
//! caller.

use std::thread::JoinHandle;

/// Where the worker may run while the caller is on each CPU: the CPUs this
/// process may use, less the caller's core and its SMT siblings, which share
/// the multiplier the products wait on.
pub(crate) struct Placement {
    /// By CPU; `None` where no other core is left.
    away: Vec<Option<libc::cpu_set_t>>,
    /// The caller's CPU the worker's affinity was last set for.
    last: Option<usize>,
}

impl Placement {
    pub(crate) fn new() -> Self {
        // SAFETY: zero is an empty `cpu_set_t`, and the call fills `allowed`.
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::cpu_set_t>();
        // SAFETY: `allowed` is a valid, writable `cpu_set_t` of `size` bytes.
        if unsafe { libc::sched_getaffinity(0, size, &mut allowed) } != 0 {
            return Self {
                away: Vec::new(),
                last: None,
            };
        }
        let cpus = 8 * size;
        let away = (0..cpus)
            .map(|cpu| {
                // SAFETY: `cpu` is below the set's `cpus` bits.
                if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
                    return None;
                }
                let mut set = allowed;
                for s in siblings(cpu).into_iter().filter(|&s| s < cpus) {
                    // SAFETY: `s` is below the set's `cpus` bits.
                    unsafe { libc::CPU_CLR(s, &mut set) };
                }
                // SAFETY: `set` is a valid `cpu_set_t`.
                (unsafe { libc::CPU_COUNT(&set) } > 0).then_some(set)
            })
            .collect();
        Self { away, last: None }
    }

    /// Keeps the worker off the caller's core; false when no other core is left,
    /// or the worker could not be moved off it, and the caller runs the call
    /// alone.
    pub(crate) fn place(&mut self, worker: &JoinHandle<()>) -> bool {
        use std::os::unix::thread::JoinHandleExt;
        // SAFETY: no preconditions; it reads the CPU from the vDSO.
        let Ok(cpu) = usize::try_from(unsafe { libc::sched_getcpu() }) else {
            return true;
        };
        let Some(Some(set)) = self.away.get(cpu) else {
            return self.away.is_empty();
        };
        if self.last != Some(cpu) {
            // SAFETY: the worker's handle is live while its `JoinHandle` exists,
            // and `set` is a valid `cpu_set_t` of the size passed.
            let placed = unsafe {
                libc::pthread_setaffinity_np(
                    worker.as_pthread_t(),
                    std::mem::size_of::<libc::cpu_set_t>(),
                    set,
                )
            };
            // A refusal is tried again on the next call; under a cpuset that
            // no longer holds these cores it lasts, and the caller runs alone.
            if placed != 0 {
                return false;
            }
            self.last = Some(cpu);
        }
        true
    }
}

/// `cpu` and its SMT siblings, from sysfs; `cpu` alone if that is unreadable.
fn siblings(cpu: usize) -> Vec<usize> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    let list = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = Vec::new();
    for part in list.trim().split(',') {
        let mut ends = part.splitn(2, '-').map(|v| v.parse::<usize>());
        match (ends.next(), ends.next()) {
            (Some(Ok(a)), None) => out.push(a),
            (Some(Ok(a)), Some(Ok(b))) if a <= b => out.extend(a..=b),
            _ => {}
        }
    }
    if !out.contains(&cpu) {
        out.push(cpu);
    }
    out
}

/// The calling thread's real-time priority as the kernel has it, `None`
/// at any other policy: RTKit raises a thread behind glibc's cached policy.
pub(crate) fn caller_priority() -> Option<u32> {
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
pub(crate) fn share_priority(
    tid: libc::pid_t,
    priority: Option<u32>,
    claim: &mut Option<plugin_deferred::Realtime>,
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
    *claim = plugin_deferred::Realtime::set(tid, priority)
        .or_else(|| may_block.then(|| plugin_deferred::Realtime::request(tid, priority)));
}
