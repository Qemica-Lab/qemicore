//! One density-based continuum for both engines: the SCCS dielectric of
//! Andreussi, Dabo and Marzari (2012) as a pointwise function of the
//! electron density ([`dielectric`]), shared by the plane-wave continuum
//! (`qemicore_pw::solvation`) and, through a free-space generalised Poisson
//! solve on a uniform box ([`free_space`]), by the Gaussian-basis molecular
//! engine ([`molecular`]).
//!
//! # Placement
//!
//! The switch knows nothing of grids, bases or cells, so it lives in the
//! lowest crate both engines can read. `qemicore-solv` (rank 9) sits below
//! `qemicore-pw` (rank 10) and holds the molecular continua already; the
//! plane-wave crate re-exports [`dielectric`] under its old path, so its API
//! is unchanged. The periodic solver of the plane-wave engine stays there:
//! it is written for mean-free periodic fields and a uniform background,
//! which a molecule in free space does not have (see [`free_space`]).

pub mod dielectric;
pub mod free_space;
pub mod molecular;
mod orbitals;
