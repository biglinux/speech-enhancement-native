//! Where a plugin instance gets the voice it isolates, and where it keeps one it
//! learns: a voice file, 3 to 30 s of the speaker as raw f32 little-endian 16 kHz
//! mono, or the first speech the instance hears, enrolled on a worker thread and
//! then saved to the default file or kept for the process.

use crate::{Model, SAMPLE_RATE, VOICE_LEN, Voice};
use plugin_guard::no_unwind;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Speech the automatic enrollment collects; `Model::enroll` keeps its loudest 3 s.
pub(crate) const ENROLL_LEN: usize = 2 * VOICE_LEN;
/// A voice file holds at most this many samples.
const VOICE_LIMIT: usize = 30 * SAMPLE_RATE;

pub(crate) const COLLECTING: u8 = 0;
pub(crate) const FULL: u8 = 1;
pub(crate) const DONE: u8 = 2;

/// The voice, and the speech the automatic enrollment hands to its worker.
///
/// `state` says who owns `speech`: run() fills it while `COLLECTING` and stores
/// `FULL` with Release; the worker reads it after an Acquire load of `FULL` and
/// gives it back by storing `COLLECTING`, or sets `voice` and stores `DONE`.
pub(crate) struct Enrollment {
    pub(crate) voice: OnceLock<Voice>,
    pub(crate) state: AtomicU8,
    pub(crate) stop: AtomicBool,
    pub(crate) speech: Box<[AtomicU32]>,
    /// Where the worker keeps the voice it enrolled.
    pub(crate) keep: Keep,
}

impl Enrollment {
    pub(crate) fn worker(&self, model: &Model) {
        let mut told = false;
        loop {
            while self.state.load(Ordering::Acquire) != FULL {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                std::thread::park();
            }
            let speech: Vec<f32> = self
                .speech
                .iter()
                .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
                .collect();
            let sample = crate::loud_sample(&speech, 30);
            match no_unwind(Err("it panicked".into()), || model.enroll(sample)) {
                Ok(voice) => {
                    let _ = self.voice.set(voice);
                    self.state.store(DONE, Ordering::Release);
                    match &self.keep {
                        Keep::Nowhere => {}
                        // A failed save leaves the next stream the voice another
                        // instance saved, or none to enroll again.
                        Keep::File(path) => {
                            if let Err(e) = save_voice(path, sample)
                                && !path.exists()
                            {
                                let path = path.display();
                                log(&format!("cannot save the voice to {path}: {e}"));
                            }
                        }
                        Keep::Process => {
                            *LEARNED.lock().unwrap_or_else(PoisonError::into_inner) =
                                Some(sample.to_vec());
                        }
                    }
                    return;
                }
                Err(e) => {
                    if !told {
                        log(&format!(
                            "cannot enroll the voice yet, trying again with more speech: {e}"
                        ));
                        told = true;
                    }
                    self.state.store(COLLECTING, Ordering::Release);
                }
            }
        }
    }
}

fn log(message: &str) {
    plugin_guard::log(c"voxlock_native", message);
}

/// Where a voice the plugin enrolls from what it hears is kept.
pub(crate) enum Keep {
    Nowhere,
    /// Saved to this file, for the next stream.
    File(PathBuf),
    /// In [`LEARNED`], for the next instance in this process.
    Process,
}

/// The voice sample `voxlock_native_media` last learned in this process: an
/// instance the host makes again, as mpv does on each seek, starts with it.
pub(crate) static LEARNED: Mutex<Option<Vec<f32>>> = Mutex::new(None);

/// Where the voice comes from.
pub(crate) enum VoiceSource {
    /// A file's sample.
    File(Vec<f32>),
    /// The first speech heard, kept as said.
    Heard(Keep),
}

/// The voice, given the values of `VOXLOCK_NATIVE_VOICE`, `XDG_DATA_HOME` and
/// `HOME`.
pub(crate) fn voice_source(
    voice: Option<OsString>,
    data_home: Option<OsString>,
    home: Option<OsString>,
) -> Result<VoiceSource, String> {
    if let Some(path) = voice {
        return read_voice(Path::new(&path)).map(VoiceSource::File);
    }
    let data_home = data_home
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| home.map(|h| Path::new(&h).join(".local/share")))
        .filter(|p| p.is_absolute());
    let Some(data_home) = data_home else {
        return Ok(VoiceSource::Heard(Keep::Nowhere));
    };
    let path = data_home.join("voxlock-native/voice.f32");
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Ok(VoiceSource::Heard(Keep::File(path)))
        }
        _ => read_voice(&path).map(VoiceSource::File),
    }
}

/// Publishes `sample` at `path`, readable by its owner only (a recording of a
/// voice), unless a file is already there: two instances that enroll at once
/// leave the first voice saved for the next stream.
pub(crate) fn save_voice(path: &Path, sample: &[f32]) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    static SAVES: AtomicU32 = AtomicU32::new(0);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let n = SAVES.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_added_extension(format!("{}-{n}.tmp", std::process::id()));
    let bytes: Vec<u8> = sample.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    // A link can reach the disk before the bytes: after a power cut the voice would
    // be an empty file, which every later stream refuses.
    let written = file
        .write_all(&bytes)
        .and_then(|()| file.sync_data())
        .and_then(|()| std::fs::hard_link(&tmp, path));
    let _ = std::fs::remove_file(&tmp);
    written?;
    // Until then a power cut can take the voice and leave its temporary copy.
    path.parent()
        .map_or(Ok(()), |dir| std::fs::File::open(dir)?.sync_all())
}

/// A voice file's samples, at most 30 s.
///
/// # Errors
/// If the file cannot be read, holds more, or ends inside a sample.
pub fn read_voice(path: &Path) -> Result<Vec<f32>, String> {
    std::fs::File::open(path)
        .map_err(|e| e.to_string())
        .and_then(|file| crate::read_f32le(file, VOICE_LIMIT))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::private_dir;

    // The voice is the file `VOXLOCK_NATIVE_VOICE` names; else the one under the
    // data home; else the first speech heard, saved there. A file that is there
    // and cannot be read is an error, never a reason to enroll over it.
    #[test]
    fn voice_source_follows_its_settings() {
        let dir = private_dir("voice-source");
        let set = |path: &Path| Some(path.as_os_str().to_owned());
        let (named, home) = (dir.join("named.f32"), dir.join("home"));
        let saved = dir.join("voxlock-native/voice.f32");
        save_voice(&named, &[0.5; 4]).unwrap();
        assert!(matches!(
            voice_source(set(&named), set(&dir), set(&home)),
            Ok(VoiceSource::File(sample)) if sample == [0.5; 4]
        ));
        assert!(voice_source(set(&dir.join("none.f32")), set(&dir), None).is_err());
        assert!(matches!(
            voice_source(None, set(&dir), set(&home)),
            Ok(VoiceSource::Heard(Keep::File(path))) if path == saved
        ));
        assert!(matches!(
            voice_source(None, Some("relative".into()), set(&home)),
            Ok(VoiceSource::Heard(Keep::File(path)))
                if path == home.join(".local/share/voxlock-native/voice.f32")
        ));
        for home in [None, Some("".into()), Some("relative".into())] {
            assert!(matches!(
                voice_source(None, None, home),
                Ok(VoiceSource::Heard(Keep::Nowhere))
            ));
        }
        save_voice(&saved, &[0.25; 8]).unwrap();
        assert!(matches!(
            voice_source(None, set(&dir), None),
            Ok(VoiceSource::File(sample)) if sample == [0.25; 8]
        ));
        std::fs::write(&saved, [0; 7]).unwrap();
        assert!(voice_source(None, set(&dir), None).is_err());
        // The data home is a file: nothing says there is no voice in it.
        assert!(voice_source(None, set(&saved), None).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Two instances that enroll at once: the first voice saved stays.
    #[test]
    fn saved_voice_never_replaced() {
        let dir = private_dir("voice-first");
        let path = dir.join("voice.f32");
        save_voice(&path, &[0.5; 4]).unwrap();
        let second = save_voice(&path, &[0.25; 4]).unwrap_err();
        assert_eq!(second.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(read_voice(&path).unwrap(), [0.5; 4]);
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "a temporary file stayed"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // A voice file is read no further than its limit: whoever writes an endless
    // one into a FIFO is cut off there, and the file refused.
    #[test]
    fn voice_read_stops_at_limit() {
        let dir = private_dir("voice-limit");
        let fifo = dir.join("voice.f32");
        let name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `name` is a NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let limit = 4 * VOICE_LIMIT;
        let writer = std::thread::spawn({
            let fifo = fifo.clone();
            move || {
                let mut file = std::fs::OpenOptions::new().write(true).open(fifo).unwrap();
                let chunk = [0u8; 1 << 16];
                let chunks = (0..4 * limit / chunk.len())
                    .take_while(|_| file.write_all(&chunk).is_ok())
                    .count();
                chunks * chunk.len()
            }
        });
        let refused = read_voice(&fifo);
        let written = writer.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(refused.is_err());
        // Past the limit the writer only filled the pipe, 64 KiB unless raised.
        assert!(written <= limit + (1 << 20), "{written} bytes written");
    }
}
