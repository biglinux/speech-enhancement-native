//! The model file a plugin's instances share.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// The model a plugin's live instances share: loaded once per path, and freed with
/// the last instance that holds it.
pub struct SharedModel<M>(Mutex<Option<(PathBuf, Weak<M>)>>);

impl<M> SharedModel<M> {
    #[expect(clippy::new_without_default, reason = "a static, which needs const")]
    #[must_use]
    pub const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// The model of the file `path`: the one an instance still holds, else what
    /// `load` reads. A second caller waits for the first one's `load`.
    ///
    /// # Errors
    /// What `load` returns; the next call loads again.
    pub fn get<E>(
        &self,
        path: PathBuf,
        load: impl FnOnce(&Path) -> Result<Arc<M>, E>,
    ) -> Result<Arc<M>, E> {
        let mut shared = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((held, model)) = &*shared
            && *held == path
            && let Some(model) = model.upgrade()
        {
            return Ok(model);
        }
        let model = load(&path)?;
        *shared = Some((path, Arc::downgrade(&model)));
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_once_while_held() {
        let shared = SharedModel::new();
        let loads = std::cell::Cell::new(0);
        let get = |path: &str| {
            shared.get(path.into(), |_| {
                loads.set(loads.get() + 1);
                if path == "bad" {
                    Err("bad")
                } else {
                    Ok(Arc::new(loads.get()))
                }
            })
        };
        let first = get("a").unwrap();
        assert_eq!((*get("a").unwrap(), loads.get()), (1, 1));
        drop(first);
        assert_eq!(*get("a").unwrap(), 2);
        assert_eq!(get("bad"), Err("bad"));
        assert_eq!(*get("b").unwrap(), 4);
    }
}
