//! Raw FFI to libcint (Apache-2.0).
//!
//! One of only two crates in the workspace permitted to contain `unsafe` — the
//! workspace sets `unsafe_code = "forbid"` and this crate opts out locally.
//! Nothing scientific lives here: only `extern` declarations and the build glue.
//! The trait that makes this backend swappable is `qemicore_ints::IntegralEngine`.
//!
//! TODO(phase-0): vendor libcint under the `bundled` feature; declare the
//! `cint1e_*` / `cint2e_*` entry points actually used.
