//! Environment models: implicit solvation and electrostatic embedding.
//!
//! A molecule in vacuum is a model of very little chemistry. This crate adds
//! the two cheapest honest descriptions of an environment, both as
//! [`qemicore_scf::fock::FockContribution`]s so that they enter the existing
//! SCF drivers without structural change:
//!
//! | Module | What it is |
//! |---|---|
//! | [`cavity`] | The solute cavity: scaled van der Waals spheres, discretised smoothly |
//! | [`cosmosac`] | COSMO-SAC activity coefficients, `γ∞` and `log P` from conductor surfaces |
//! | [`cpcm`] | Conductor-like continuum solvation, C-PCM and COSMO |
//! | [`embedding`] | Electrostatic embedding in external point or Gaussian charges (the QM side of QM/MM) |
//! | [`gradient`] | Analytic nuclear gradients of Hartree–Fock in either environment |
//! | [`ief`] | The isotropic IEF-PCM response on the same cavity |
//! | [`krylov`] | Matrix-free iterative surface solvers (CG, GMRES) beyond the dense ceilings |
//! | [`nonequilibrium`] | The optical and static responses of a density change, for vertical excitations |
//! | [`sasa`] | Per-atom solvent-accessible surface areas of a union of spheres |
//! | [`smd`] | The SMD model: IEF-PCM electrostatics on intrinsic Coulomb radii plus the CDS term |
//! | [`solvents`] | Named solvents: the Minnesota Solvent Descriptor Database, by name or alias |
//! | [`sphere`] | The icosahedral quadrature rule the cavity is built from |
//! | [`sum`] | Several Fock contributions presented to the SCF driver as one |
//!
//! After an SCF: [`sensitivity`] (cavity-radius and dielectric derivatives
//! and the first-order solvation certificate), [`radii`] (per-atom radius
//! provenance and SMD's opt-in element fallback), [`conductor`] and
//! [`cosmo_file`] (the ideal-conductor surface, its σ-profile and the `.cosmo`
//! export), [`outlying`] (an opt-in outlying-charge correction),
//! [`residual_features`] (the SMD energy split, cavity and σ moments a learned
//! residual correction reads), and [`surface`], the post-SCF solver they share.
//!
//! # What is not here
//!
//! - **SMD beyond its tables' elements.** [`smd`] covers the ten elements of
//!   SMD's Table 3, H, C, N, O, F, Si, P, S, Cl and Br (bromine since
//!   2026-10-20), plus iodine under the opt-in SMD18 radius table; every
//!   other element is refused by name unless [`radii`]'s fallback is chosen.
//! - **IEF-PCM as a model of its own.** [`ief`] is the solver SMD uses; it is
//!   not offered by [`cpcm::model_from_name`].
//! - **The exchange-correlation gradient.** A Kohn–Sham gradient in an
//!   environment is assembled by [`gradient`], but the functional's own
//!   derivative lives above this crate and is handed in by the caller.
//! - **A molecular-mechanics engine.** [`embedding`] defines the data that
//!   crosses the boundary to one and implements only the quantum side.
//!
//! # Layering
//!
//! Depends on the SCF layer and below; never on `qemicore-dft`,
//! `qemicore-corr`, `qemicore-props` or `qemicore-workflow`. A Kohn–Sham
//! calculation in solvent combines this crate's contribution with the
//! exchange-correlation one above this layer.

pub mod cavity;
pub mod conductor;
pub mod cosmo_file;
pub mod cosmosac;
pub mod cpcm;
pub mod embedding;
pub mod gradient;
pub mod ief;
pub mod krylov;
pub mod nonequilibrium;
pub mod outlying;
pub mod radii;
pub mod residual_features;
pub mod sasa;
pub mod sccs;
pub mod sensitivity;
pub mod smd;
pub mod solvents;
pub mod sphere;
pub mod sum;
pub mod surface;

mod linear;
mod potential;

pub use potential::PotentialStorage;
