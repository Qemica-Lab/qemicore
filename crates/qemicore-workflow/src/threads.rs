//! The size of the thread pool every calculation in this process runs on.
//!
//! The numerics are parallel over one process-wide rayon pool. Left alone it
//! has one thread per CPU the process may use — the cores a scheduler's
//! cgroup or affinity mask leaves it, where there is one — or
//! `RAYON_NUM_THREADS` of them. [`limit`] fixes the count from inside the
//! process, for a caller that cannot set an environment variable or wants the
//! count on a command line (`qemicore --threads`).
//!
//! The count changes when a result arrives and how much working memory a
//! plan prices (several kernels hold one buffer per thread), never a number
//! in the result: every reduction is folded in a fixed order.

use qemicore_common::{QError, Result};

/// Run this process's calculations on `count` threads.
///
/// Call it before the first calculation: the pool is built once, on first
/// use, and cannot be resized.
///
/// # Errors
/// [`QError::InvalidInput`] for zero, and when the pool already exists.
pub fn limit(count: usize) -> Result<()> {
    if count == 0 {
        return Err(QError::InvalidInput {
            field: "--threads".into(),
            message: "at least one thread".into(),
        });
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(count)
        .build_global()
        .map_err(|e| QError::InvalidInput {
            field: "--threads".into(),
            message: format!("the thread pool was already started ({e})"),
        })
}
