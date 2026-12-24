//! Where the separator's worker thread runs beside the thread that calls the
//! separator: off the caller's core, and its SMT siblings.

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

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's own core list is the oracle. On a machine without SMT, only the
    /// caller's CPU is left out.
    #[test]
    fn worker_avoids_callers_core() {
        let cores: Vec<String> = (0..libc::CPU_SETSIZE)
            .map(|cpu| {
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_cpus_list");
                std::fs::read_to_string(path).unwrap_or_else(|_| cpu.to_string())
            })
            .collect();
        // SAFETY: zero is an empty `cpu_set_t`, which the call fills.
        let allowed: Vec<usize> = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, size_of_val(&set), &mut set);
            (0..cores.len())
                .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
                .collect()
        };
        let placement = Placement::new();
        for &caller in &allowed {
            for &cpu in &allowed {
                // SAFETY: `cpu` is below the set's bits.
                let may =
                    placement.away[caller].is_some_and(|set| unsafe { libc::CPU_ISSET(cpu, &set) });
                assert_eq!(may, cores[cpu] != cores[caller], "{cpu} from {caller}");
            }
        }
    }

    /// The kernel refuses a set without a CPU the thread may use, as one a cpuset
    /// has taken away since.
    #[test]
    fn refused_move_reported() {
        // SAFETY: zero is an empty `cpu_set_t`.
        let empty: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let mut placement = Placement {
            away: vec![Some(empty); libc::CPU_SETSIZE as usize],
            last: None,
        };
        let worker = std::thread::spawn(std::thread::park);
        let placed = [placement.place(&worker), placement.place(&worker)];
        worker.thread().unpark();
        worker.join().unwrap();
        assert_eq!(placed, [false, false]);
    }
}
