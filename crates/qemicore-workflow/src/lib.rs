//! Running one job, end to end.
//!
//! [`execute()`] takes a [`JobSpec`](qemicore_common::schema::job::JobSpec) and
//! returns a [`CalcResult`](qemicore_common::schema::result::CalcResult). It
//! resolves engine settings against the compiled defaults, hashes the resolved
//! document for identity, dispatches to the right driver, and assembles the
//! result — including the failure path, where a scientific failure comes back as
//! a `fail` result carrying diagnostics rather than as an `Err`.
//!
//! # Why this is a crate and not part of the CLI
//!
//! It used to be part of the CLI, and that quietly falsified one of the
//! project's headline claims. Qemicore is offered as an **embeddable library**; the
//! Python bindings and any third-party Rust caller need to run a job. But
//! `execute` lived in the binary, so the only way to compute anything was to
//! spawn a process and exchange JSON files with it. Every capability guard,
//! every settings default, and the resolve-then-hash discipline that gives a run
//! its identity were all inside a crate nothing could depend on.
//!
//! Moving it here is what makes the library claim true. The CLI is now a shell
//! around this crate: argument parsing, atomic file writes, signal handling and
//! the progress stream — the parts that are genuinely about being a program.
//!
//! # The two disciplines this crate owns
//!
//! **Resolve, then hash.** [`settings::resolve`] fills every engine setting from
//! the compiled defaults and writes it back into the spec *before*
//! [`execute()`] takes the content hash. So a sparse request and a fully
//! spelled-out one that mean the same calculation share a run id, and changing a
//! default changes every id — which is correct, because it changes every answer.
//!
//! **No error escapes without the id.** Everything after the id exists is
//! wrapped, so a failure in the integrals or a cancellation still produces a
//! result a caller can correlate with the job that produced it. Only failures
//! *before* resolution propagate as bare errors, because before resolution there
//! is genuinely no canonical spec to name.
//!
//! [`model`] is a separate experimental Rust-only geometry adapter for explicit
//! bounded ECP models. It does not enter `JobSpec` resolution, cache/store or
//! serialized-result dispatch, and returns native results/errors without a run
//! id. It does not register physical ECP coverage in the job capabilities.
//! [`model_document`] wraps that adapter in separate, self-contained model-only
//! JSON schemas with resolved identities, exposed by the CLI's `model-run`.
//! Neither interface enters physical `JobSpec` execution or its result store.
//! [`model_store`] supplies an optional, separately identified local model cache.
//! [`quantum`] is the same kind of door for the quantum stack: self-contained
//! JSON requests that compile a circuit from a Hamiltonian, simulate one,
//! convert between interchange formats, prepare an initial state, estimate
//! its reduced density matrices, or solve for its energy with an
//! early-fault-tolerant algorithm, exposed by the CLI's `circuit`,
//! `simulate`, `convert`, `prepare`, `estimate` and `solve`. It does not
//! enter `JobSpec` execution either.
//! [`molecular_response`] is a separate experimental Rust-only native RHF/UHF
//! dipole-derivative adapter, without JobSpec dispatch or a serialized run id.
//! [`replay`] runs a recorded calculation again and compares it with the
//! record bit for bit — the time capsule — and names the build
//! that did so: the release identity, the replay record, the archive of
//! records by release, and the build's software bill of materials.

pub mod anharmonic;
pub mod answers;
mod auto_auxiliary;
pub mod bader;
pub(crate) mod basis_adapt;
pub(crate) mod basis_auto;
pub mod basis_correction;
pub mod becke;
mod bond_orders;
pub mod capabilities;
pub mod certify;
pub mod container;
pub mod contract;
pub mod cosmosac;
pub mod counterpoise;
pub mod coupled_cluster;
pub mod cubes;
pub mod density_corrected;
pub mod dispersion;
pub mod distributed;
pub mod double_hybrid;
mod ecp;
pub mod environment;
pub mod eri_kernel;
mod esp;
pub mod excitations;
pub mod execute;
pub mod explain;
pub mod f12;
mod fchk_export;
mod field_dipole;
pub mod focal_point;
pub mod force_cost;
pub mod fragmentation;
mod frequency_response;
pub mod graph;
pub mod grid_scheme;
pub mod guardrails;
pub mod gw;
pub mod hessian_controls;
pub mod hirshfeld;
pub mod hirshfeld_i;
mod infrared_response;
mod interaction;
mod internal_optimization;
pub mod irreps;
mod isotope_spectrum;
mod isotopes;
mod ks_response;
pub mod lattice_model;
pub mod learned_rung;
mod localization;
pub mod manual;
pub mod mcpdft;
pub mod md;
pub mod mean_field;
pub mod model;
pub mod model_document;
pub mod model_store;
pub mod molecular_response;
pub mod mp2_variants;
mod multipoles;
pub mod multireference;
pub mod network;
mod numerical_derivatives;
mod open_response;
pub mod periodic;
pub mod plan;
pub mod planner;
mod post_reference;
pub mod providers;
pub mod quantum;
pub mod query;
mod raman_intensity;
mod reference;
pub mod remediation;
pub mod replay;
mod resource_active_bound;
mod resource_active_correction;
mod resource_allocation;
mod resource_counts;
mod resource_df_allocation;
mod resource_factory;
mod resource_factory_optimization;
mod resource_joint;
mod resource_precision;
mod resource_rotation;
mod resource_scheme;
mod resource_sparsity;
mod resource_spectral;
mod resource_symmetry_shift;
mod resource_thc;
mod resource_uniform;
mod resp;
mod rohf_gradient;
mod roks;
mod rotor_jobs;
pub mod rpa;
pub mod scheduler;
pub mod settings;
pub mod solvation_correction;
mod solver_choice;
pub mod spectroscopy;
mod split_calibration;
pub mod stationary;
pub mod store;
pub mod surface;
pub mod thermo_extended;
pub mod threads;
pub mod vibronic;
mod x2c;

pub use capabilities::{CAPABILITIES_SCHEMA, capabilities_document};
pub use execute::{
    Exports, PROPERTIES, code_catalogue, code_catalogue_document, execute, execute_exports_with,
    execute_with, execute_with_exports, run_info,
};
pub use plan::{PLAN_SCHEMA, PlanDocument, plan, plan_with_ctx};
pub use providers::{Providers, Registry};
pub use query::{Explained, Query, QueryRow};
pub use settings::{Resolved, resolve};
