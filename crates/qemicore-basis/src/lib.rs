//! Basis sets: shells, contractions, the vendored library, and the canonical
//! AO ordering.
//!
//! [`ordering`] is the most dangerous module in this crate — read its docs
//! before touching anything that indexes basis functions.

pub mod auto;
pub mod contraction;
pub mod ecp;
pub mod ecp_format;
pub mod ecp_library;
pub mod format;
pub mod library;
pub mod loader;
pub mod ordering;
pub mod shell;
pub mod view;

pub use library::BasisSet;
pub use shell::Shell;
pub use shell::double_factorial_odd;
