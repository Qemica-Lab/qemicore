//! Method-agnostic SCF driver: RHF/UHF/ROHF, DIIS, stability analysis, guesses.
//!
//! DFT-specific machinery (grids, functionals, VV10, dispersion) lives in
//! `qemicore-dft`, which implements [`fock::FockContribution`] — the split that
//! keeps the libxc FFI out of the driver crate.

pub mod basis_adapt;
pub mod broken_symmetry;
pub mod certify;
pub mod cphf;
pub mod cpks;
pub mod diis;
pub mod driver;
pub mod finite_basis;
pub mod fock;
pub mod grad;
pub mod guess;
pub mod incremental;
pub mod levelshift;
pub mod model;
pub mod provider;
pub mod rhf;
pub mod rohf;
pub mod smearing;
pub mod soscf;
pub mod stability;
pub mod uhf;
mod warmup;
pub mod x2c;

pub use driver::ScfSettings;
