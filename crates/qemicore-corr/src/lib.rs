//! Correlated electronic structure.
//!
//! MP2 is the first method here, and the AO-to-MO transformation in [`ao2mo`] is
//! the reason this is a crate rather than a module: density fitting, Cholesky
//! decomposition, tensor hypercontraction and active-space selection all begin
//! with the same change of basis, and every one of them wants it
//! written once.
//!
//! # Where this sits
//!
//! Above `qemicore-dft`, not beside `qemicore-scf`. A correlated method consumes
//! *converged orbitals* and should be able to take them from a Hartree–Fock or a
//! Kohn–Sham reference; putting this below `dft` would rule out the second
//! before anyone had a reason to.

pub mod active;
pub mod ao2mo;
pub mod basis_natural;
pub mod bse;
pub mod casci;
pub mod casscf;
pub mod cc;
pub mod dbbsc;
pub mod dyall;
pub mod fno;
pub mod gw;
pub mod mp2;
pub mod mp2_f12;
pub mod mrpt;
pub mod rpa;
pub mod sci;

pub use cc::{CcsdResult, CcsdSettings, TriplesResult};
pub use mp2::{Fitting, Mp2Result, Mp2Settings, Mp2Variant, Reference, RiInfo, SpinComponents};
