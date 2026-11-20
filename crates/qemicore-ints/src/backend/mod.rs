//! Integral backends behind `IntegralEngine`.
#[cfg(feature = "libcint")]
pub mod libcint;
pub mod native;
