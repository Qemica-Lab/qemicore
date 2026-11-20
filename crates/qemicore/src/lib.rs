//! Qemicore — the umbrella facade.
//!
//! One dependency for library users; [`prelude`] carries the common imports.
//! Re-exports, and one table: [`providers`], the registry that resolves the
//! provider names a job gives (`task.providers`) to the learned providers of
//! [`ai`] — the one place that sees both the workflow and the crate above
//! it. Nothing else lives here, so the facade cannot drift from the crates
//! it fronts.

pub mod prelude;
pub mod providers;

pub use qemicore_ai as ai;
pub use qemicore_basis as basis;
pub use qemicore_common as common;
pub use qemicore_corr as corr;
pub use qemicore_dft as dft;
pub use qemicore_estim as estim;
pub use qemicore_gbloch as gbloch;
pub use qemicore_interop as interop;
pub use qemicore_ints as ints;
pub use qemicore_mol as mol;
pub use qemicore_ops as ops;
pub use qemicore_pw as pw;
pub use qemicore_qir as qir;
pub use qemicore_scf as scf;
pub use qemicore_sim as sim;
pub use qemicore_solv as solv;
pub use qemicore_stateprep as stateprep;
pub use qemicore_tensor as tensor;
pub use qemicore_wannier as wannier;
pub use qemicore_workflow as workflow;
