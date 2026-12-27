//! The thread pool of the factorizations.
//!
//! fast-spsolve runs on its own rayon pool rather than on the global one, for two
//! reasons: the number of threads can be changed at runtime, and the pool can
//! be replaced after a `fork` (Python's `multiprocessing` on Linux), where the
//! worker threads of the parent do not exist and a job would wait forever.

/// Threads available to the code that is running now: those of the enclosing
/// rayon pool, or 1 outside of any pool. Never starts rayon's global pool.
#[inline]
pub fn threads() -> usize {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if rayon::current_thread_index().is_some() {
        return rayon::current_num_threads();
    }
    1
}

/// `f` of every item, on several threads if there are any.
pub fn map<I: Send, R: Send>(items: Vec<I>, f: impl Fn(I) -> R + Sync) -> Vec<R> {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if items.len() > 1 && threads() > 1 {
        use rayon::prelude::*;
        return items.into_par_iter().map(&f).collect();
    }
    items.into_iter().map(f).collect()
}

#[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
mod imp {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// requested number of threads, 0: rayon's default
    static WANTED: AtomicUsize = AtomicUsize::new(0);
    /// (process id, requested number of threads, pool)
    static POOL: Mutex<Option<(u32, usize, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

    fn pool() -> Option<Arc<rayon::ThreadPool>> {
        let (pid, wanted) = (std::process::id(), WANTED.load(Ordering::Relaxed));
        let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((p, w, pool)) = &*g {
            if (*p, *w) == (pid, wanted) {
                return Some(pool.clone());
            }
        }
        let new = rayon::ThreadPoolBuilder::new()
            .num_threads(wanted)
            .thread_name(|i| format!("fast_spsolve-{i}"))
            .build()
            .ok()?;
        let new = Arc::new(new);
        if let Some((p, _, old)) = g.replace((pid, wanted, new.clone())) {
            if p != pid {
                // a pool inherited through fork has no threads: do not touch it
                std::mem::forget(old);
            }
        }
        Some(new)
    }

    pub fn run<R: Send>(large: bool, f: impl FnOnce() -> R + Send) -> R {
        if !large || rayon::current_thread_index().is_some() {
            return f();
        }
        match pool() {
            Some(p) if p.current_num_threads() > 1 => p.install(f),
            _ => f(), // one thread, or no thread could be started
        }
    }

    pub fn set_num_threads(n: usize) {
        WANTED.store(n, Ordering::Relaxed);
    }

    pub fn num_threads() -> usize {
        pool().map_or(1, |p| p.current_num_threads())
    }
}

#[cfg(not(all(feature = "parallel", not(target_os = "emscripten"))))]
mod imp {
    pub fn run<R: Send>(_large: bool, f: impl FnOnce() -> R + Send) -> R {
        f()
    }
    pub fn set_num_threads(_n: usize) {}
    pub fn num_threads() -> usize {
        1
    }
}

/// Run `f` on the pool of this crate if the problem is `large`, else (or if the caller
/// is already inside a rayon pool) right here.
pub(crate) use imp::run;
/// Set the number of threads of later factorizations; 0 restores the default
/// (`RAYON_NUM_THREADS` or the number of cores). The results do not depend on it.
pub use imp::set_num_threads;
/// The number of threads that large factorizations use.
pub use imp::num_threads;
