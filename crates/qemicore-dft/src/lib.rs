//! Density-functional theory.
//!
//! DFT lives outside `qemicore-scf` on purpose: the SCF driver owns iteration,
//! convergence and stability, and knows nothing about grids or functionals. This
//! crate implements [`qemicore_scf::fock::FockContribution`], so adding a
//! functional never touches the driver.

pub mod basis_eval;
pub mod contribution;
pub mod cosx;
pub mod density_corrected;
pub mod dispersion;
pub mod ecp;
pub mod functional;
pub mod grid;
pub mod mcpdft;
pub mod molecular;
pub mod nonlocal;
pub mod nonlocal_xc;
pub mod range_separated;
pub mod tddft;
pub mod x2c;
pub mod xc;
