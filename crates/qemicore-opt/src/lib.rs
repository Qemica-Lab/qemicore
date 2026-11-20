//! Geometry optimization: find the nuclear arrangement where the gradient vanishes.
//!
//! This is the half of "analytic gradients and geometry
//! optimization" that turns a gradient from a number on a result into a
//! capability — a gradient nothing consumes answers no question a chemist asks,
//! and optimization is where the engine's own claim about learned starting
//! structures and surrogate Hessians has to land.
//!
//! # It takes a closure, and that is the architecture
//!
//! [`rfo::run`] is given `Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>`
//! and knows nothing about basis sets, functionals, or whether the gradient it
//! receives was assembled analytically or differenced. Three consequences, and
//! the first two are the same ones [`qemicore_scf::grad::numerical`] records:
//!
//! - **Everything geometry-dependent is rebuilt by the caller.** The basis
//!   travels with the nuclei; a DFT integration grid is atom-centred. An
//!   optimizer that cached either would walk a different energy surface than
//!   the one it reports converging on.
//! - **The DFT case can exist.** `qemicore-dft` sits above `qemicore-scf`, so a
//!   driver that must call either lives above both — here, or in
//!   `qemicore-workflow` which supplies the closure.
//! - **The optimizer is indifferent to the gradient's provenance**, which is
//!   what lets `uses_analytic_gradient` pick per job without this crate
//!   growing a branch for it. The cost differs by a factor of `6N`; the
//!   algorithm does not change at all.
//!
//! [`qemicore_scf::grad::numerical`]: https://docs.rs/qemicore-scf
//!
//! # Cartesian coordinates, and the honest trade
//!
//! Steps are taken in Cartesian displacements, not in redundant internal
//! coordinates (bonds, angles, dihedrals). Internals are what a mature
//! optimizer uses and they converge in fewer cycles, because the energy is
//! nearly separable in them while in Cartesians a single bond stretch is spread
//! across six strongly coupled variables.
//!
//! Cartesians were chosen first anyway, for a reason that is about correctness
//! rather than effort: internal coordinates need a coordinate *generator*
//! (connectivity perception, ring handling, a fallback when the primitive set
//! is deficient), a Wilson B-matrix, and an iterative back-transformation from
//! an internal displacement to a Cartesian one that can fail to converge. Every
//! one of those is a place to be silently wrong in a way that still produces a
//! smooth, plausible, converging optimization — to a slightly wrong structure.
//! Cartesians have no such machinery and therefore no such failure modes: the
//! step is the displacement, and a converged geometry is one where the gradient
//! this crate was handed is small.
//!
//! What recovers most of the internals' advantage without any of that machinery
//! is a **model Hessian** ([`model`]) that already knows bonds are stiff, so the
//! optimizer does not have to learn it from scratch through BFGS updates.
//! Measured in [`rfo`]'s tests, that is the difference between roughly a dozen
//! cycles and half of them.
//!
//! [`internal`] now supplies a separate bounded primitive generator, analytic
//! Wilson matrix, rank-aware transformations and iterative back-transformation.
//! [`internal::optimizer`] adds opt-in RFO/BFGS in a fixed independent internal
//! chart. It does not replace the Cartesian job driver. Complete linear/fragment
//! coordinate sets, constrained internal optimization and workflow dispatch
//! remain open.

#![doc(html_root_url = "https://docs.rs/qemicore-opt/0.1.0")]

pub mod align;
pub mod anharmonic;
pub mod answers;
pub mod cell;
pub mod cluster_continuum;
pub mod constraints;
pub mod hessian;
pub mod internal;
pub mod irc;
pub mod isotope_species;
pub mod isotope_spectra;
pub mod md;
pub mod model;
pub mod neb;
pub mod phonons;
pub mod project;
pub mod proper_symmetry;
pub mod raman;
pub mod rfo;
pub mod saddle;
pub mod thermo;
pub mod vibrations;

pub use constraints::{Constraint, Constraints};
pub use rfo::{Cycle, Optimized, Settings, run, run_constrained, run_from_constrained};
