//! Versioned result schemas.
//!
//! Stability policy: readers ignore unknown fields — never
//! `deny_unknown_fields` on result types, or every additive change becomes
//! breaking. Additive-only within a major version. Every emitted file carries
//! its schema version string.
//!
//! The serialized surface under `result/0.x` is deliberately small,
//! with no compatibility promise until 1.0, while the internal
//! types here are complete from the start.

pub mod active_bound;
pub mod active_correction;
pub mod allocation;
pub mod anharmonic;
pub mod automatic_symmetry;
pub mod bader;
pub mod bader_convergence;
pub mod basis_correction;
pub mod bond_order;
pub mod cache;
pub mod cell;
pub mod cell_fit;
pub mod codes;
pub mod costing;
pub mod counterpoise;
pub mod df_allocation;
pub mod df_rotation;
pub mod distributed;
pub mod ecp;
pub mod error_term;
pub mod f12;
pub mod factory_optimization;
pub mod frequency;
pub mod graph;
pub mod gw;
pub mod hessian;
pub mod heterogeneous_factory;
pub mod heterogeneous_optimization;
pub mod hirshfeld_i;
pub mod interaction;
pub mod interaction_family;
pub mod interaction_frequency;
pub mod interaction_nuclear;
pub mod interaction_optimization;
pub mod isotope;
pub mod job;
pub mod joint_allocation;
pub mod lattice_model;
pub mod logical_counts;
pub mod materials;
pub mod md;
pub mod parallel_factory;
pub mod periodic_bader;
pub mod phonon_fit;
pub mod plan;
pub mod providers;
pub mod quantum_solvers;
pub mod raman;
pub mod remediation;
pub mod result;
pub mod rotor;
pub mod rpa;
pub mod space_group;
pub mod sparsity;
pub mod spectral;
pub mod spectroscopy;
pub mod symmetry_shift;
pub mod thc_allocation;
pub mod thc_precision;
pub mod thc_preparation_bound;
pub mod thermo_extended;
pub mod uniform_bound;
pub mod uniform_preparation;
pub mod version;
pub mod x2c;
