//! Real-time priority for worker threads. The process sets it where it may;
//! elsewhere a broker thread asks RTKit for it.
//!
//! The broker, not the thread that wants the priority, waits on the system
//! bus, which can take seconds at boot: the thread works at ordinary priority
//! meanwhile. Each plugin library that links this crate has one broker, and
//! pins itself in memory for it, so a plugin unloaded while the bus is slow
//! never leaves the broker running unmapped code.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, OnceLock};

/// A claim's states: the priority is wanted, given up for good, or the claim
/// ended: dropped as its thread ends or as a newer claim replaces it.
const WANTED: u8 = 0;
const LEFT: u8 = 1;
const ENDED: u8 = 2;

/// A thread's claim on real-time priority, ended when dropped.
pub struct Realtime {
    tid: libc::pid_t,
    /// Shared with the broker while RTKit is asked; `None` for a priority the
    /// process set itself, so setting one allocates nothing.
    state: Option<Arc<AtomicU8>>,
}

struct Request {
    tid: libc::pid_t,
    priority: u32,
    state: Arc<AtomicU8>,
}

impl Realtime {
    /// Real-time `priority` for thread `tid` of this process: `SCHED_FIFO` set
    /// at once where the process may, else asked of RTKit by the broker, which
    /// the call does not wait for. Without either the thread stays ordinary.
    #[must_use]
    pub fn request(tid: libc::pid_t, priority: u32) -> Self {
        // Miri runs no scheduler calls; the tests then check the queues alone.
        if cfg!(miri) || set_own(tid, priority) {
            return Self { tid, state: None };
        }
        let state = Arc::new(AtomicU8::new(WANTED));
        if let Some(broker) = broker() {
            let _ = broker.send(Request {
                tid,
                priority,
                state: state.clone(),
            });
        }
        Self {
            tid,
            state: Some(state),
        }
    }

    /// As [`Self::request`] where the process may set the priority itself,
    /// `None` elsewhere: it queues nothing, so a host's audio thread may call it.
    #[must_use]
    pub fn set(tid: libc::pid_t, priority: u32) -> Option<Self> {
        (!cfg!(miri) && set_own(tid, priority)).then_some(Self { tid, state: None })
    }

    /// The thread back at ordinary priority for good; a grant still on its
    /// way is undone when it arrives.
    pub fn leave(&self) {
        if let Some(state) = &self.state {
            state.store(LEFT, Ordering::Release);
        }
        let _ = ordinary(self.tid);
    }
}

impl Drop for Realtime {
    fn drop(&mut self) {
        // The broker sends no request for an ended claim, nor undoes a grant
        // on it, as another thread may take its id once its own ends. The
        // grant of a request already in RTKit's hands still lands.
        if let Some(state) = &self.state {
            state.store(ENDED, Ordering::Release);
        }
    }
}

/// `SCHED_FIFO` at `priority` for thread `tid`, by the process itself;
/// whether it may.
fn set_own(tid: libc::pid_t, priority: u32) -> bool {
    let Ok(sched_priority) = c_int::try_from(priority) else {
        return false;
    };
    let param = libc::sched_param { sched_priority };
    // SAFETY: plain values; on Linux `tid` names one thread.
    let own = unsafe {
        libc::sched_setscheduler(tid, libc::SCHED_FIFO | libc::SCHED_RESET_ON_FORK, &param)
    };
    own == 0
}

/// Thread `tid` at ordinary priority. `SCHED_RESET_ON_FORK` stays: clearing
/// it takes a privilege RTKit's threads lack, and the change would then fail.
fn ordinary(tid: libc::pid_t) -> bool {
    if cfg!(miri) {
        return true;
    }
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: plain values; on Linux `tid` names one thread.
    unsafe {
        libc::sched_setscheduler(tid, libc::SCHED_OTHER | libc::SCHED_RESET_ON_FORK, &param) == 0
    }
}

/// The broker's queue, started on first use; `None` where the library cannot
/// be pinned, so no thread of it could outlive the code it runs.
fn broker() -> Option<&'static Sender<Request>> {
    static BROKER: OnceLock<Option<Sender<Request>>> = OnceLock::new();
    BROKER
        .get_or_init(|| {
            if !pin_library() {
                return None;
            }
            let (requests, received) = channel::<Request>();
            std::thread::Builder::new()
                .name("rtkit-broker".into())
                .spawn(move || {
                    for request in received {
                        serve(&request, rtkit_realtime, ordinary);
                    }
                })
                .ok()
                .map(|_| requests)
        })
        .as_ref()
}

/// One request: `ask` RTKit while the claim is wanted, then `demote` the
/// thread if the claim was given up by then, or before. The broker is
/// serial, so a demotion follows any earlier grant for the same thread; an
/// ended claim's thread is left alone, as another may hold its id.
fn serve(request: &Request, ask: impl Fn(libc::pid_t, u32), demote: impl Fn(libc::pid_t) -> bool) {
    if request.state.load(Ordering::Acquire) == WANTED {
        // The call waits for RTKit's answer, so a grant it made is in place
        // before the claim is read again.
        ask(request.tid, request.priority);
    }
    if request.state.load(Ordering::Acquire) == LEFT {
        let _ = demote(request.tid);
    }
}

/// Keeps the library holding this code loaded for the process's life, so a
/// plugin unloaded and loaded again in one host process runs the code first
/// loaded: an upgrade takes effect when the host restarts.
fn pin_library() -> bool {
    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    // SAFETY: any address inside this library, and a valid out-pointer.
    if unsafe { libc::dladdr(pin_library as *const c_void, info.as_mut_ptr()) } == 0 {
        return false;
    }
    // SAFETY: `dladdr` filled `info`, as it returned non-zero.
    let name = unsafe { info.assume_init() }.dli_fname;
    if name.is_null() {
        return false;
    }
    // SAFETY: the name `dladdr` gave, of a library already loaded.
    let handle = unsafe {
        libc::dlopen(
            name,
            libc::RTLD_NOW | libc::RTLD_NOLOAD | libc::RTLD_NODELETE,
        )
    };
    !handle.is_null()
}

/// Ask RTKit for real-time `priority` for thread `tid` of this process, over
/// the libdbus PipeWire's real-time module loads. Blocks on the system bus
/// until RTKit answers, however long that takes.
fn rtkit_realtime(tid: libc::pid_t, priority: u32) {
    type BusGet = unsafe extern "C" fn(c_int, *mut c_void) -> *mut c_void;
    type NewCall = unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
    ) -> *mut c_void;
    type AppendArgs = unsafe extern "C" fn(*mut c_void, c_int, ...) -> u32;
    type SendBlock =
        unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, *mut c_void) -> *mut c_void;
    type Unref = unsafe extern "C" fn(*mut c_void);
    type SetExit = unsafe extern "C" fn(*mut c_void, u32);
    const BUS_SYSTEM: c_int = 1;
    const TYPE_UINT64: c_int = b't' as c_int;
    const TYPE_UINT32: c_int = b'u' as c_int;
    // `DBUS_TIMEOUT_INFINITE`: the broker exists to wait, as a reply cut
    // short could still be a grant it would then not undo. A hung RTKit holds
    // the requests after it, whose threads work at ordinary priority.
    const RTKIT_TIMEOUT_MS: c_int = c_int::MAX;
    // SAFETY: a terminated name; the library stays loaded for the process.
    let lib = unsafe {
        libc::dlopen(
            c"libdbus-1.so.3".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_NOLOAD,
        )
    };
    if lib.is_null() {
        return;
    }
    let symbol = |name: &CStr| {
        // SAFETY: as above.
        let found = unsafe { libc::dlsym(lib, name.as_ptr()) };
        (!found.is_null()).then_some(found)
    };
    let (
        Some(error_init),
        Some(error_free),
        Some(bus_get),
        Some(set_exit),
        Some(new_call),
        Some(append),
        Some(send),
        Some(unref_message),
        Some(close),
        Some(unref_connection),
    ) = (
        symbol(c"dbus_error_init"),
        symbol(c"dbus_error_free"),
        symbol(c"dbus_bus_get_private"),
        symbol(c"dbus_connection_set_exit_on_disconnect"),
        symbol(c"dbus_message_new_method_call"),
        symbol(c"dbus_message_append_args"),
        symbol(c"dbus_connection_send_with_reply_and_block"),
        symbol(c"dbus_message_unref"),
        symbol(c"dbus_connection_close"),
        symbol(c"dbus_connection_unref"),
    )
    else {
        return;
    };
    // SAFETY: libdbus's documented signatures.
    let (
        error_init,
        error_free,
        bus_get,
        set_exit,
        new_call,
        append,
        send,
        unref_message,
        close,
        unref_connection,
    ): (
        Unref,
        Unref,
        BusGet,
        SetExit,
        NewCall,
        AppendArgs,
        SendBlock,
        Unref,
        Unref,
        Unref,
    ) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Unref>(error_init),
            std::mem::transmute::<*mut c_void, Unref>(error_free),
            std::mem::transmute::<*mut c_void, BusGet>(bus_get),
            std::mem::transmute::<*mut c_void, SetExit>(set_exit),
            std::mem::transmute::<*mut c_void, NewCall>(new_call),
            std::mem::transmute::<*mut c_void, AppendArgs>(append),
            std::mem::transmute::<*mut c_void, SendBlock>(send),
            std::mem::transmute::<*mut c_void, Unref>(unref_message),
            std::mem::transmute::<*mut c_void, Unref>(close),
            std::mem::transmute::<*mut c_void, Unref>(unref_connection),
        )
    };
    // Room for a DBusError: a few pointers and flags.
    let mut error = [0u64; 8];
    let pid = u64::from(std::process::id());
    let tid = tid as u64;
    // SAFETY: every pointer comes from libdbus and goes back to it once; the
    // argument list ends with DBUS_TYPE_INVALID.
    unsafe {
        error_init(error.as_mut_ptr().cast());
        let connection = bus_get(BUS_SYSTEM, error.as_mut_ptr().cast());
        if connection.is_null() {
            error_free(error.as_mut_ptr().cast());
            return;
        }
        set_exit(connection, 0);
        let call = new_call(
            c"org.freedesktop.RealtimeKit1".as_ptr(),
            c"/org/freedesktop/RealtimeKit1".as_ptr(),
            c"org.freedesktop.RealtimeKit1".as_ptr(),
            c"MakeThreadRealtimeWithPID".as_ptr(),
        );
        let reply = if call.is_null()
            || append(
                call,
                TYPE_UINT64,
                &raw const pid,
                TYPE_UINT64,
                &raw const tid,
                TYPE_UINT32,
                &raw const priority,
                0,
            ) == 0
        {
            std::ptr::null_mut()
        } else {
            send(
                connection,
                call,
                RTKIT_TIMEOUT_MS,
                error.as_mut_ptr().cast(),
            )
        };
        if !call.is_null() {
            unref_message(call);
        }
        if !reply.is_null() {
            unref_message(reply);
        }
        close(connection);
        unref_connection(connection);
        error_free(error.as_mut_ptr().cast());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served(before: u8, during: Option<u8>) -> (bool, bool) {
        let request = Request {
            tid: 7,
            priority: 1,
            state: Arc::new(AtomicU8::new(before)),
        };
        let (asked, demoted) = (std::cell::Cell::new(false), std::cell::Cell::new(false));
        serve(
            &request,
            |_, _| {
                asked.set(true);
                if let Some(state) = during {
                    request.state.store(state, Ordering::Release);
                }
            },
            |_| {
                demoted.set(true);
                true
            },
        );
        (asked.get(), demoted.get())
    }

    /// RTKit is asked only for a wanted claim; a claim left before or during
    /// the ask has its thread demoted after it; an ended one is left alone.
    #[test]
    fn broker_asks_and_undoes_by_claim() {
        assert_eq!(served(WANTED, None), (true, false));
        assert_eq!(served(WANTED, Some(LEFT)), (true, true));
        assert_eq!(served(LEFT, None), (false, true));
        assert_eq!(served(WANTED, Some(ENDED)), (true, false));
        assert_eq!(served(ENDED, None), (false, false));
    }

    /// A claim given up marks itself left, which the broker reads after
    /// RTKit's answer to undo a grant; dropped, it ends.
    #[test]
    #[cfg_attr(miri, ignore = "sets the thread's scheduling policy")]
    fn left_claim_then_ended() {
        // SAFETY: no preconditions.
        let tid = unsafe { libc::gettid() };
        let state = Arc::new(AtomicU8::new(WANTED));
        let claim = Realtime {
            tid,
            state: Some(state.clone()),
        };
        claim.leave();
        assert_eq!(state.load(Ordering::Acquire), LEFT);
        drop(claim);
        assert_eq!(state.load(Ordering::Acquire), ENDED);
    }
}
