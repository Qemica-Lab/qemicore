//! Compute backends. The pure-Rust path is always the source of truth;
//! accelerated paths must agree with it in CI.

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
