//! Foundation types shared by every Qemicore crate.
//!
//! This crate is the bottom of the dependency DAG and
//! deliberately contains no chemistry and no numerics. What it does contain are
//! the cross-cutting decisions that are rewrite-class if deferred:
//!
//! - [`ctx::Ctx`] — cancellation, progress, provenance, memory budget, seeds.
//!   Threaded through every long-running entry point from commit 1.
//! - [`error::QError`] — a serializable public contract with stable string codes
//!   consumed by the Qemica GUI's remediation layer.
//! - [`schema::error_term::ErrorTerm`] — the typed error every approximation
//!   emits.
//! - [`units`] — atomic units internally, newtypes only at the boundary.
//! - [`hash`] — canonical serialization and content hashing, the identity behind
//!   the result store, campaign dedup, and replay.

pub mod ctx;
pub mod error;
pub mod hash;
pub mod provenance;
pub mod report;
pub mod schema;
pub mod units;

pub use error::{QError, Result};
