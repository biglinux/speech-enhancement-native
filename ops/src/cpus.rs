//! Which CPUs compute threads run on.

use std::collections::BTreeMap;

/// CPUs for compute threads, best first: one per physical core, fastest cores
/// first, then the other hardware threads; and how many cores run within 10% of
/// the top frequency, which also counts cores that firmware rates a step apart
/// (favoured or preferred cores). Two threads on the hyperthreads of one core run
/// the SIMD kernels at about half speed, and the scheduler, waking a thread near
/// the thread that woke it, puts them there; so compute threads are kept to these.
pub fn by_speed() -> (Vec<usize>, usize) {
    let mut cores: BTreeMap<String, (u64, Vec<usize>)> = BTreeMap::new();
    for cpu in allowed_cpus() {
        let dir = format!("/sys/devices/system/cpu/cpu{cpu}");
        let Ok(core) = std::fs::read_to_string(format!("{dir}/topology/core_cpus_list")) else {
            continue;
        };
        let freq = std::fs::read_to_string(format!("{dir}/cpufreq/cpuinfo_max_freq"))
            .ok()
            .and_then(|f| f.trim().parse().ok())
            .unwrap_or(0);
        cores.entry(core).or_insert((freq, Vec::new())).1.push(cpu);
    }
    let mut cores: Vec<(u64, Vec<usize>)> = cores.into_values().collect();
    cores.sort_by_key(|(freq, cpus)| (std::cmp::Reverse(*freq), cpus[0]));
    let top = cores.first().map_or(0, |c| c.0);
    let fast = cores
        .iter()
        .filter(|c| c.0.saturating_mul(10) >= top.saturating_mul(9))
        .count();
    let mut order: Vec<usize> = cores.iter().map(|c| c.1[0]).collect();
    order.extend(cores.iter().flat_map(|c| c.1[1..].iter().copied()));
    (order, fast)
}

/// CPUs the calling thread may run on.
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: cpu_set_t is a plain bit array, all zeroes is the empty set, the
    // kernel writes at most the size passed, and every index is below CPU_SETSIZE.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect()
    }
}

/// The calling thread kept on some CPUs until this is dropped, which gives it back
/// the CPUs it had, so that threads it spawns later do not inherit the pin. Not
/// `Send`: dropped on another thread, it would move that one.
#[must_use]
pub struct Pinned {
    before: Option<libc::cpu_set_t>,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Pinned {
    /// On failure the thread stays where it was.
    pub fn new(cpus: &[usize]) -> Self {
        // SAFETY: as in `allowed_cpus`; the kernel writes at most the size passed.
        let mut old: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `old` is a valid, writable `cpu_set_t` of the size passed.
        let ok = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut old) == 0
        };
        pin(cpus);
        Self {
            before: ok.then_some(old),
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if let Some(old) = &self.before {
            // SAFETY: `old` is the valid set read in `new`, for the same thread.
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), old) };
        }
    }
}

/// Keeps the calling thread on `cpus`, of [`by_speed`]; on failure, as with none, it
/// stays where it was.
pub fn pin(cpus: &[usize]) {
    // SAFETY: as in `allowed_cpus`; each CPU came from the allowed set.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
