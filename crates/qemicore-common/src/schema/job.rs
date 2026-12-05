//! `JobSpec` — the canonical input type.
//!
//! TOML, JSON, and SQLite are three *views* of this struct, never three parsers.
//!
//! Field names align deliberately with Qemica's `JobSpec` — `calc_type`,
//! `method`, `functional`, `basis`, `charge`, `multiplicity`, `solvent`,
//! `params`, `rng_seed` — so translation is a rename-free mapping.
//! The contract-first fields (`prop`, `target`) are additive: a GUI that does
//! not know about them still runs jobs correctly, and one that does gains the
//! accuracy-contract interface for free.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use super::bader::BaderSpec;
pub use super::df_allocation::DfAllocationSpec;
pub use super::sparsity::SparsitySpec;
pub use super::spectral::SpectralSpec;
use crate::hash::{ContentHash, content_hash};
use crate::schema::error_term::ErrorTerm;
use crate::schema::version::JOB_SCHEMA;

/// Geometry as supplied by the caller.
///
/// Kept as text rather than parsed coordinates so the job file round-trips
/// byte-for-byte and the content hash covers exactly what the user wrote.
// `deny_unknown_fields` on this and the other nested blocks, though the
// top-level `JobSpec` stays tolerant. The two policies differ for the same
// reason `EngineSpec`'s do: an unknown *top-level* field is a document from a
// future schema and must not break an old binary, but an unknown key inside a
// block the caller clearly meant to fill is a request they believe was
// honoured. Before this, `{"mol": {"multiplicity": 3}}` — Qemica's own field
// name, which the module header advertises — parsed cleanly and ran a singlet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MoleculeSpec {
    /// The structure, in the format named by [`MoleculeSpec::format`].
    ///
    /// Coordinates are in Angstrom in every format that carries them; the
    /// Z-matrix reader takes Angstrom and degrees.
    pub geom: String,
    /// Total charge.
    #[serde(default)]
    pub charge: i32,
    /// Spin multiplicity `2S + 1`. Accepts Qemica's spelling as an alias, so
    /// the header's promise of a rename-free mapping actually holds.
    #[serde(default = "one", alias = "multiplicity")]
    pub mult: u32,
    /// Structure format: `xyz`, `zmat`, `pdb`, `sdf`/`mol`, or `mol2`.
    ///
    /// Absent means "work it out from the text", which
    /// `qemicore_mol::io::Format::classify` does by structural signature and
    /// refuses to do when more than one format matches. A present value is
    /// authoritative and no signature is consulted, which is the escape hatch
    /// for the case where the classifier is wrong.
    ///
    /// # Why `Option` and why it must stay one
    ///
    /// The run id is a content hash over the *resolved* job document, and the
    /// hash covers every key present in the object. A field that always
    /// serializes — the shape [`MoleculeSpec::charge`] and
    /// [`MoleculeSpec::mult`] use — would add a key to `mol` and therefore
    /// change the id of every job ever recorded, for a field that changes
    /// nothing about what was computed. `skip_serializing_if` is what keeps an
    /// unset format out of the document and out of the hash.
    ///
    /// The same reasoning forbids resolving this field back into the canonical
    /// spec the way engine settings are resolved (see
    /// `qemicore_workflow::settings`): writing the classified format back would
    /// re-add the key and fork every id anyway. The format is a statement about
    /// how to *read* the geometry, not about what to compute with it — two
    /// documents whose geometries parse to the same molecule are the same
    /// calculation and must share an id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

const fn one() -> u32 {
    1
}

/// What to compute.
// `Eq` is gone since `step` arrived: a float has no total equality, and
// deriving it would be a claim `f64` cannot make. Nothing needed it.
// Four independent opt-ins — orbital labels, bond orders and two file
// exports — each its own key in the document; they share no state to encode.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent opt-in flags of one document block, not a state machine"
)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TaskSpec {
    /// Explicit self-contained held-out model for the method-energy term.
    /// Supplied class labels do not establish job coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_calibration: Option<SplitCalibrationSpec>,
    /// Property requested, e.g. `energy`.
    #[serde(default = "energy")]
    pub prop: String,
    /// Fixed-geometry Boys–Bernardi interaction energies for explicit fragments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterpoise: Option<super::counterpoise::CounterpoiseSpec>,
    /// Target uncertainty, e.g. `"1 kcal/mol"`. Absent means "use the pinned
    /// method"; present means the accuracy contract selects one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Compute ceiling for the accuracy contract, e.g. `"60 s"` or `"10 min"`
    /// — the budget half of `(property, target, budget)`.
    /// Needs a `target`: the contract picks the cheapest level that meets the
    /// target *and* is predicted to finish within the budget, by a stated cost
    /// model, and refuses with both numbers when none does. Like the target it
    /// is provenance, cleared from the identity once the level is chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<String>,
    /// The level the accuracy contract reports on, named instead of chosen:
    /// a rung of the contract's ladder by its key (`MP2/cc-pVTZ`,
    /// `PBE0/6-31G*`, `MP2/cc-pV[DT]Z`; `CCSD(T)/cc-pVDZ` is the
    /// coupled-cluster composite). Needs a `target`. The contract then
    /// selects nothing: it runs that level, reports its claim on a relative
    /// energy against the target, and never climbs to another one — a run
    /// whose claim with its own terms is over the target is delivered marked
    /// `met = false`. It is how every species of one relative energy is run
    /// at one level, which is what the claim is a claim about: a target
    /// alone can land two molecules on two levels. Refused for a level that
    /// is not a rung, one with no error model for the job's spin class, one
    /// the job is not eligible for, and beside `task.learned`. Like the
    /// target it is provenance: cleared from the identity once the level is
    /// written, so the job has the run id of that level pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// A learned Δ-rung the accuracy contract may choose: a
    /// `learned-rung/1` model, inline or by `model_file` beside the job file,
    /// that corrects a cheap ladder level towards a dearer one. Needs a
    /// `target`. The contract chooses the cheap level plus
    /// the correction only when the job's geometry is inside the model's
    /// envelope and the calibrated half-width leaves the target met, and
    /// climbs the ordinary ladder otherwise. Absent on every job that does
    /// not name one, so no other run id moves; cleared from the identity
    /// when the rung is not chosen, so a dropped rung's job is the plain
    /// target job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned: Option<LearnedRungSpec>,
    /// Finite-difference displacement in Bohr, for `prop = "gradient"`.
    ///
    /// Absent means the compiled default. Like the integration grid, this is
    /// resolved into the canonical document **only for the jobs it applies to**:
    /// a step in every single-point energy's identity would be a number that
    /// changed nothing, and resolving it unconditionally would fork the run id
    /// of every job ever recorded.
    ///
    /// It is inside the identity of a gradient job, because it sets the answer:
    /// the truncation error of a central difference is `O(h²)`, so two gradients
    /// at different steps are different numbers and must not share an id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Target phase-estimation precision in Hartree, for `prop = "resource"`.
    ///
    /// Materialized into the canonical document **only for resource jobs**, for
    /// the same reason as [`TaskSpec::step`] and the integration grid: a
    /// precision in every single-point energy's identity would be a number that
    /// changed nothing, and would fork the run id of every job ever recorded.
    ///
    /// It is inside the identity of a resource job because it sets the answer —
    /// the query count is `π·λ/(2ε)`, so two estimates at different precisions
    /// are different numbers and must not share an id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<f64>,
    /// Register widths and optional THC fit. Requires `prop = "resource"`
    /// and `engine.cholesky_threshold`. Both defaults are resolved into the
    /// identity of factorized resource jobs; these are cost controls, not an
    /// accuracy certificate for the finite-precision circuit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<EncodingSpec>,
    /// Opt-in native fixed-normal-ordered-h spectral diagnostic on a factorized
    /// resource job. This does not replace the classical energy or certify QPE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral: Option<SpectralSpec>,
    /// Opt-in ordered coefficient sparsity analysis on a resource job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparsity: Option<SparsitySpec>,
    /// Opt-in symmetry shift of a resource estimate: `"particle_number"`
    /// subtracts an operator that vanishes on the electron-number sector of
    /// the Hamiltonian before it is costed, which lowers the one-norm and
    /// moves no eigenvalue of that sector except by a reported constant.
    /// `"off"` and the member left out are one job. Refused by name with
    /// tensor hypercontraction, on cell and retained-interaction (Bloch and
    /// lattice-model) Hamiltonians, and with every allocation search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_shift: Option<String>,
    /// Real-time evolution request, for `prop = "dynamics"`.
    ///
    /// Materialized into the canonical document **only for dynamics jobs**,
    /// like [`TaskSpec::precision`]: the time and the error set the answer —
    /// the step count is a function of both — so two requests differing in
    /// either are different calculations and must not share an id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamics: Option<DynamicsSpec>,
    /// Why this job is being run, in the caller's words — an agent's reason,
    /// a person's note. Recorded under `run` in the result and never hashed:
    /// two jobs that differ only in their intent are one calculation, and
    /// the intent is provenance, not identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    /// The experiment or campaign this job belongs to, for the audit trail.
    /// Recorded under `run`, never hashed, like `intent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// Localise the occupied orbitals after the SCF and report them under
    /// `props.localized`: `"boys"` (Foster–Boys, minimal spread) or
    /// `"pipek-mezey"` (maximal Mulliken locality). A restricted closed-shell
    /// reference only, in this build. Part of the identity, because it adds
    /// to the answer; the energy is untouched by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localize: Option<String>,
    /// Label every orbital by the irreducible representation of the
    /// molecule's abelian point group it carries. Part of the identity for
    /// the same reason `localize` is: it adds to the answer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub irreps: bool,
    /// Native Mayer and Löwdin-Wiberg indices of the SCF reference density.
    /// Opt-in; changes result identity but not the Hamiltonian or SCF energy.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bond_orders: bool,
    /// Fit atom-centred charges to the electrostatic potential and report them
    /// under `props.esp`: `"chelpg"` (Breneman–Wiberg's cubic grid),
    /// `"mk"` (Merz–Kollman's Connolly shells) or `"resp"` (those shells with
    /// the hyperbolic restraint, stage one).
    /// `"hirshfeld"` and `"cm5"` partition against free atoms under
    /// `props.hirshfeld`; `"becke"` uses fuzzy cells under `props.becke`.
    /// `"hirshfeld-i"` iterates native ionic references under `props.hirshfeld_i`.
    /// `"bader"` uses native finite-box basins under `props.bader`, with
    /// independent grid and geometric association controls in `task.bader`.
    ///
    /// Part of the identity, like `task.localize`: it adds an answer to the
    /// result, and the three schemes give three different sets of charges. Not
    /// on by default, because the fit samples the potential at thousands of
    /// points and a job that never asked should not pay for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charges: Option<String>,
    /// Explicit native two-stage constraints; requires `charges = "resp-two-stage"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resp: Option<RespSpec>,
    /// Automatic connectivity-only RESP assignment from explicit bonds;
    /// requires `resp-two-stage` and excludes manual `resp` constraints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resp_topology: Option<RespTopologySpec>,
    /// Import explicit SDF/MOL2 topology from mol.geom for two-stage RESP.
    /// Excludes manual resp and resp_topology; canonicalizes to resp_topology.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resp_import: Option<RespImportSpec>,
    /// Joint shared-charge fit to the primary and explicitly supplied geometries.
    /// Requires resp-two-stage and one of its constraint requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resp_ensemble: Option<RespEnsembleSpec>,
    /// Independent population grid; requires `charges = "becke"` or `"hirshfeld-i"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge_grid: Option<GridSpec>,
    /// Independent finite-box Bader controls; requires `charges = "bader"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader: Option<BaderSpec>,
    /// Explicit independent box/spacing convergence; requires Bader charges.
    /// Omitted means the unchanged fixed-grid calculation, not implicit refinement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader_convergence: Option<super::bader_convergence::BaderConvergenceSpec>,
    /// Native iterative stockholder controls; requires charges = hirshfeld-i.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hirshfeld_i: Option<super::hirshfeld_i::HirshfeldISpec>,
    /// Native compact multipoles of the SCF reference density, on request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multipoles: Option<MultipoleSpec>,
    /// Volumetric fields to render as cube files: any of `"density"`, `"spin-density"`,
    /// `"esp"`, `"homo"`, `"lumo"` and `"mo:<n>"` (one-based, ascending
    /// energy). Spin density means alpha-minus-beta electron-number density,
    /// not magnetization; restricted closed shells export zero.
    ///
    /// The plain orbital names belong to a closed-shell restricted reference.
    /// An unrestricted one has two sets and is asked by spin: `"alpha-homo"`,
    /// `"alpha-lumo"`, `"beta-homo"`, `"beta-lumo"`, `"alpha:<n>"` and
    /// `"beta:<n>"`, numbered within that spin's own set. ROHF has one shared
    /// spatial set, so an index stays `"mo:<n>"` and only the four frontier
    /// names are spin-labelled. A spelling that belongs to another reference
    /// is refused before the SCF; no spin is chosen by default.
    ///
    /// Part of the identity, like `task.localize` and `task.charges`: a job
    /// asking for cubes produces artifacts a job without them does not, and a
    /// cached document cannot supply a file that was never written. That is
    /// also why a cube job is not served from the result store — see
    /// `workflow::store`.
    ///
    /// Where the files go is *not* here. A path is a property of the
    /// invocation rather than of the calculation, and putting one inside the
    /// hashed document would make the same job run under two identities
    /// because someone chose a different directory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cubes: Vec<String>,
    /// Write the converged orbitals — basis, coefficients, energies and
    /// occupations — as a molden file, the form every orbital viewer reads.
    ///
    /// On a CASSCF, NEVPT2 or CASPT2 energy the orbitals are the
    /// job's own: the optimised core and external orbitals and the natural
    /// orbitals of the active space with their occupations; the energies are
    /// Fock expectation values, not eigenvalues.
    ///
    /// Part of the identity for the same reason `cubes` is: a job that
    /// produces the file is not the job that does not. The path is given as
    /// `--molden` on the command line, which also sets this field, so a caller
    /// need not say it twice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub molden: bool,
    /// Write the active-space Hamiltonian the job used as an FCIDUMP: the
    /// file the quantum verbs (`circuit`, `prepare`, `estimate`, `solve`)
    /// read. `NORB`, `NELEC` and `MS2` are the active orbitals, the active
    /// electrons and `N_α − N_β` of the sector, and the core-energy record
    /// is the folded core's electronic energy plus the nuclear repulsion, so
    /// the lowest eigenvalue of the dump in that sector is the job's total
    /// energy in its active space.
    ///
    /// Offered where a job has such a Hamiltonian — a `CASSCF`, `NEVPT2`,
    /// `CASPT2` or `SCI` energy, and a dense closed-shell `prop = "resource"`
    /// estimate with `active_space` — and refused by name everywhere else.
    /// Part of the identity for the same reason `molden` is, and placed the
    /// same way: the path is `--fcidump` on the command line, which also
    /// sets this field.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fcidump: bool,
    /// Write property operators over the active orbitals the job used, as
    /// the document `qemicore.active-operators/1` that `estimate
    /// --properties` reads: each property as one observable of the active
    /// space, with the frozen core folded into its constant.
    ///
    /// Offered on the jobs that can write an FCIDUMP and refused by name
    /// everywhere else. The file records the hash of the orbitals it is
    /// written in and the hash of the FCIDUMP text of the same job, which is
    /// what lets a reader holding both refuse a pair that does not belong
    /// together. Part of the identity for the same reason `fcidump` is, and
    /// placed the same way: the path is `--operators` on the command line,
    /// which sets this block to the default families when the document has
    /// none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operators: Option<OperatorsSpec>,
    /// Write the converged orbitals of a Hartree–Fock or Kohn–Sham job as a
    /// Gaussian formatted checkpoint file: atoms, basis, energies, orbital
    /// energies and coefficients, and the total density.
    ///
    /// Part of the identity for the same reason `molden` is, and placed the
    /// same way: the path is `--fchk` on the command line, which also sets
    /// this field.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fchk: bool,
    /// An active space: `electrons` in `orbitals`, chosen by `selection` —
    /// `"window"` (the canonical orbitals nearest the Fermi level, the
    /// default), `"natural"` (MP2 natural orbitals, the occupied ones
    /// correlation empties most and the virtual ones it fills most),
    /// `"avas"`, `"entropy"` or `"uno"` (the fractionally occupied natural
    /// orbitals of a symmetry-broken UHF determinant; a closed-shell
    /// `CASSCF` energy only).
    ///
    /// Two kinds of job read it, and it enters the identity of both. A
    /// quantum estimate (`prop = "resource"` or `"dynamics"`) is made for the
    /// Hamiltonian of the space. A multireference energy
    /// (`method.method = "CASSCF"`, `"NEVPT2"`, `"CASPT2"` or `"SCI"` with
    /// `prop = "energy"`) is computed in it: the first three require it, and
    /// selected CI without one takes every orbital above the frozen core.
    /// Refused on every other job rather than ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<ActiveSpaceSpec>,
    /// Controls of an excited-state job, `prop = "excitations"`.
    ///
    /// The level of theory is `method`: Hartree–Fock gives CIS or TDHF, a
    /// functional TDA or TDDFT, and `CCSD` EOM-CCSD. Additive and optional:
    /// refused on every other property, and absent from every document that
    /// does not ask for excitations, whose identity is therefore what it was
    /// before the block existed. On an excitation job every member the level
    /// reads is resolved against the methods' own defaults and written back,
    /// so the run id records the roots, the spin and the approximation that
    /// ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excitations: Option<ExcitationsSpec>,
    /// The quantum-force cost model, on a `prop = "resource"` job with an
    /// active space: how many state preparations a
    /// Hellmann–Feynman force over that space needs. Additive and optional:
    /// refused on every other job, absent from every document that does not
    /// ask for it, and resolved against its defaults and written back on one
    /// that does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_cost: Option<ForceCostSpec>,
    /// Controls of `task.prop = "nmr"`: gauge, coupling and atoms. Additive
    /// and optional like `excitations`: refused on every other property,
    /// resolved and written back on an NMR job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nmr: Option<Box<super::spectroscopy::NmrSpec>>,
    /// Controls of `task.prop = "hyperfine"`: the nuclei and isotopes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperfine: Option<Box<super::spectroscopy::HyperfineSpec>>,
    /// Controls of `task.prop = "gshift"`: the gauge and the spin–orbit term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gshift: Option<Box<super::spectroscopy::GShiftSpec>>,
    /// Controls of `task.prop = "soc"`: the states, their counts, the
    /// operator and the temperature of the phosphorescence average.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soc: Option<Box<super::spectroscopy::SocSpec>>,
    /// Controls of a molecular `task.prop = "gw"` (research track): the
    /// frequency treatment, the orbitals, the interaction and the optional
    /// Bethe–Salpeter excitations. Additive and optional like `nmr`:
    /// refused on every other property and on a cell (whose controls are
    /// `cell.gw`), resolved and written back on a G0W0 job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gw: Option<Box<super::gw::GwSpec>>,
    /// Controls of `task.prop = "md"`: Born–Oppenheimer molecular dynamics
    /// as a sampling tool (steps, time step, ensemble, temperature, seed,
    /// stride). Additive and optional: refused on every other property,
    /// resolved and written back on an MD job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md: Option<Box<super::md::MdSpec>>,
    /// Who decides the job's adaptive steps — the SCF's starting density,
    /// the active space, the level — when not the deterministic defaults
    ///: `"default"`, `"learned:<version>"` or an injected
    /// `"external:<id>@<version>"` per site. In the identity; `"default"`
    /// spelled out is written back as absence. Each decision taken is
    /// recorded in the result's `decisions` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub providers: Option<super::providers::ProvidersSpec>,
}

/// Controls of the quantum-force cost model. Every member is optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ForceCostSpec {
    /// `ε_F`: the largest acceptable error of any force component, in
    /// Hartree per Bohr. `1e-4` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// `δ`: the probability that some component misses by more than `ε_F`.
    /// `0.05` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_probability: Option<f64>,
    /// How the reduced density matrices would be measured:
    /// `fermionic_shadows` (the default), `pauli_shadows`, `grouped_pauli`
    /// or `number_conserving_shadows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<String>,
    /// What the count rests on: `bound` (the default) or `estimate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<String>,
    /// Geometry steps of the optimisation the count is multiplied out to.
    /// `30` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization_steps: Option<u32>,
}

/// Controls of an excited-state job. Every member is optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ExcitationsSpec {
    /// Lowest states wanted of each spin asked for; the methods' own default
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<u32>,
    /// `"singlet"` (the default), `"triplet"` or `"both"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<String>,
    /// For a Hartree–Fock or Kohn–Sham reference: `"tda"` (the default) — CIS
    /// on Hartree–Fock, the Tamm–Dancoff approximation with a functional —
    /// or `"full"`, TDHF and TDDFT. Refused on an EOM-CCSD job, which has no
    /// such choice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximation: Option<String>,
    /// Largest residual norm of a converged state, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Eigensolver iterations allowed, per spin, before the job fails as
    /// unconverged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// A broadened absorption spectrum of the singlet states, when wanted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<SpectrumSpec>,
    /// The solvent kernel of an excitation job in a C-PCM or COSMO
    /// continuum: `"nonequilibrium"` (the default: the optical response in
    /// the linear-response kernel), `"equilibrium"` (the static one) or
    /// `"none"` (zeroth order and the state-specific terms only). Written
    /// back resolved on a solvated excitation job; refused on every other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_kernel: Option<String>,
}

/// How the stick spectrum of an excitation job is broadened and sampled.
///
/// Every member is required: the width is a display parameter standing in
/// for broadening this engine does not compute, and the range and the
/// sampling are the caller's, so none has a default to fall back on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpectrumSpec {
    /// `"gaussian"` or `"lorentzian"`; each line has unit area.
    pub shape: String,
    /// Full width at half maximum, in electronvolts.
    pub fwhm_ev: f64,
    /// First sampled energy, in electronvolts.
    pub start_ev: f64,
    /// Last sampled energy, in electronvolts.
    pub end_ev: f64,
    /// Equally spaced samples, both ends included.
    pub points: u32,
}

/// Which property operators a job writes over its active orbitals
/// (`task.operators`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OperatorsSpec {
    /// The property families, any of `"electrons"`, `"spin_z"`, `"dipole"`,
    /// `"quadrupole"`, `"mulliken"` and `"lowdin"`: the electron number,
    /// `S_z`, the three dipole components, the six components of the
    /// traceless quadrupole, and per atom the population, the charge and the
    /// spin population of the scheme named. Required, non-empty and without
    /// repeats; the file holds them in the fixed order of this list whatever
    /// order they are named in.
    pub families: Vec<String>,
    /// The point the moments are taken about, in bohr. Absent means the
    /// centre of nuclear charge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f64; 3]>,
    /// The units of the moments: `"atomic"` (`e·a₀` and `e·a₀²`) or
    /// `"debye"` (Debye and Debye·ångström). Always written, so the default
    /// left out and the default spelled out are one identity.
    #[serde(default = "atomic_units")]
    pub units: String,
}

fn atomic_units() -> String {
    "atomic".to_string()
}

/// An active space by size and selection rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ActiveSpaceSpec {
    /// Omitted/`"legacy"` preserves the existing operator. Explicit
    /// `"enclosed-hermitian"` constructs a symmetry-orbit operator from enclosed
    /// core folding; requires `diagnostic="enclosed"` and enters job identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construction: Option<String>,
    /// `"mp2"` (legacy default), `"nevpt2"` or `"enclosed"` finite-model bound.
    /// Opt-ins require pinned restricted HF/RHF/MP2 resource jobs; enclosed also
    /// requires exactly symmetric actual operators. Native X2C-RHF/RKS also
    /// accepts the `"nevpt2"` diagnostic, but not enclosed construction.
    /// Cholesky inputs additionally
    /// require explicit `construction="enclosed-hermitian"`; their final
    /// recompressed factors, not a dense proxy, define the compared operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    /// Electrons in the active orbitals; even, for a closed-shell reference.
    /// Absent (zero) only for `"avas"`, `"entropy"` and `"uno"`, which
    /// decide the count themselves, and for `"picked"`, whose list does.
    #[serde(default)]
    pub electrons: u32,
    /// Active orbital count. Absent (zero) only for `"avas"`, `"entropy"`,
    /// `"uno"` and `"picked"`.
    #[serde(default)]
    pub orbitals: u32,
    /// `"window"`, `"natural"`, `"avas"`, `"entropy"`, `"uno"` or `"picked"`;
    /// `"window"` when absent. `"picked"` takes the canonical orbitals named
    /// in `picked_orbitals` and is read by an all-electron closed-shell
    /// `CASSCF`, `NEVPT2`, `CASPT2` or `SCI` energy on the dense integrals
    /// only.
    /// `"uno"` is read by an all-electron closed-shell `CASSCF`
    /// energy on the dense integrals only and refused everywhere else: it
    /// converges a UHF determinant with the job's SCF settings, following
    /// its instabilities, and takes the natural orbitals of its charge
    /// density whose occupation lies in `[threshold, 2 − threshold]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<String>,
    /// For `"avas"`: the atomic orbitals to project on, each `"<atom> <l>"` —
    /// an element symbol (every atom of it) or a 1-based atom number, and a
    /// shell letter `s`, `p`, `d`, `f` — e.g. `["O p"]` or `["1 d", "2 d"]`.
    /// A bare letter names every such shell of the working basis; a letter
    /// with its principal number (`["N 2p"]`, `["Fe 3d"]`) names that shell of
    /// the STO-3G minimal set, so the space does not grow with the basis. A
    /// job takes one kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atomic_orbitals: Option<Vec<String>>,
    /// For `"avas"`: the overlap with the chosen span above which an orbital
    /// is active, in `(0, 1)`; `0.2` when absent. For `"entropy"`: the
    /// fraction of the largest single-orbital entropy an orbital must reach,
    /// in `(0, 1)`; `0.1` when absent. For `"uno"`: the distance of a
    /// natural occupation from 0 or 2 at or above which an orbital is
    /// active, in `(0, 1)`; `0.02` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// For `"picked"`: the active orbitals, as 1-based numbers of the
    /// reference's canonical orbitals in energy order (the numbering of a
    /// `mo:<n>` cube), in any order, e.g. `[4, 6]`. They need not be
    /// adjacent. Every occupied orbital not listed is core, so the active
    /// electrons are two for each listed orbital that is occupied; `electrons`
    /// and `orbitals` may be left out, and are refused when they disagree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picked_orbitals: Option<Vec<u32>>,
}

/// Caller-supplied chemical choices for native two-stage RESP, zero-based.
/// These lists assert equivalence; they do not infer chemical connectivity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespSpec {
    /// Disjoint same-element equivalence classes in stage one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stage_one_equivalences: Vec<Vec<usize>>,
    /// Nonempty atoms refitted in stage two; all others stay fixed.
    pub stage_two_free: Vec<usize>,
    /// Disjoint same-element classes of free atoms in stage two.
    /// Stage-one classes are not implicitly inherited.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stage_two_equivalences: Vec<Vec<usize>>,
}

/// Explicit topology for native graph-based RESP constraint assignment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespTopologySpec {
    /// Undirected `[atom, atom, order]` edges, zero-based; orders 1/2/3/4
    /// mean single/double/triple/aromatic. No bond perception is performed.
    pub bonds: Vec<[usize; 3]>,
    /// Per-atom formal charges; omission means all zero. Sum must match charge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub formal_charges: Vec<i8>,
    /// Per-atom mass numbers; omitted/zero means unspecified, not a mass lookup.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub isotopes: Vec<u16>,
    /// Exact graph-search work ceiling; exhaustion is a refusal, not approximation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_search_nodes: Option<u64>,
}

/// Native topology import from the job's SDF/MOL2 geometry text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespImportSpec {
    /// Assertions against SDF labels; caller-supplied labels for MOL2.
    /// Empty means use file labels for SDF, zero labels for MOL2.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub formal_charges: Vec<i8>,
    /// Absolute isotope mass-number labels, with zero meaning unspecified.
    /// As for formal charges, SDF assertions and MOL2 caller labels differ.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub isotopes: Vec<u16>,
    /// Exact graph-search ceiling; same default/domain as resp_topology.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_search_nodes: Option<u64>,
}

fn energy() -> String {
    "energy".to_string()
}

impl Default for TaskSpec {
    fn default() -> Self {
        Self {
            split_calibration: None,
            counterpoise: None,
            prop: energy(),
            target: None,
            budget: None,
            level: None,
            learned: None,
            step: None,
            precision: None,
            encoding: None,
            spectral: None,
            sparsity: None,
            symmetry_shift: None,
            dynamics: None,
            intent: None,
            experiment: None,
            localize: None,
            charges: None,
            resp: None,
            resp_topology: None,
            resp_import: None,
            resp_ensemble: None,
            charge_grid: None,
            bader: None,
            bader_convergence: None,
            hirshfeld_i: None,
            multipoles: None,
            cubes: Vec::new(),
            molden: false,
            fcidump: false,
            operators: None,
            fchk: false,
            irreps: false,
            bond_orders: false,
            active_space: None,
            excitations: None,
            force_cost: None,
            nmr: None,
            hyperfine: None,
            gshift: None,
            soc: None,
            gw: None,
            md: None,
            providers: None,
        }
    }
}

/// Self-contained versioned model input, not an external runtime provider.
/// Its canonical JSON content participates in job identity; interpretation lives
/// in the workflow to avoid a schema-layer dependency on numerical UQ code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SplitCalibrationSpec {
    /// Inline native split-calibration/1 object, including source, plan and
    /// evidence. The workflow replays the complete versioned schema before
    /// consuming it; this is not an external path or a dynamically loaded model.
    pub artifact: serde_json::Value,
}

/// A learned Δ-rung named by a job (`task.learned`).
///
/// The engine consults a model only inline, like [`SplitCalibrationSpec`],
/// and for the same reason: a model read from a path or a provider at run
/// time would make the job's identity depend on a file that is not part of
/// it. A job *file* may name the model by path instead (`model_file`); the
/// reader of that file — [`JobSpec::from_container`], which `qemicore run`
/// and `plan` use — reads it relative to the job file and puts its content
/// in `rung` before anything else sees the job, so the identity is the
/// model's content either way and a changed file is a changed job. A job
/// that arrives without a file (the served interface, a library caller) has
/// no directory to resolve against, and an unresolved `model_file` is
/// refused by the engine. The workflow parses, re-hashes and replays the
/// model before consulting it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LearnedRungSpec {
    /// The `learned-rung/1` file as written by `qemicore_uq::learned`:
    /// `{schema, hash, model}`. Never a path. Absent when `model_file` names
    /// the model instead.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub rung: serde_json::Value,
    /// Path of a `learned-rung/1` JSON file, relative to the job file's
    /// directory unless absolute. Read into `rung` by the job file's reader;
    /// never both beside `rung`. At most [`LearnedRungSpec::MAX_FILE_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file: Option<String>,
    /// The descriptor the geometry is read as, which must be the one the
    /// rung was trained on. Absent, the reference descriptor
    /// (`coulomb-eigenvalues`, the Coulomb-matrix spectrum); otherwise
    /// `pair-power-means:<composition>`, the composition written as the rung's
    /// descriptor contract writes it, atomic number `x` count in ascending
    /// atomic number (`pair-power-means:1x2,8x1` for water), and equal to the
    /// molecule's. Written into the canonical document only when given, so a
    /// job without it keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptor: Option<String>,
}

impl LearnedRungSpec {
    /// Largest model file a job may name, bytes: the ceiling of a
    /// `learned-rung/1` document (`qemicore_uq::learned::rung::MAX_JSON_BYTES`),
    /// restated because the schema layer does not depend on the numerical
    /// one. The workflow bounds what was read again before parsing it.
    pub const MAX_FILE_BYTES: u64 = 96 << 20;
}

/// Explicit conformers in addition to mol.geom (conformer zero).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespEnsembleSpec {
    /// Up to 63 additional geometries, with correspondence asserted by atom row.
    pub conformers: Vec<RespConformerSpec>,
    /// Positive relative weights, including the primary geometry first.
    /// Canonical requests divide by the maximum; fits normalize their sum to one.
    pub weights: Vec<f64>,
    /// Explicit per-conformer variables; omission preserves the shared-charge fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variables: Option<RespVariablesSpec>,
}

/// Zero-based charge occurrence; conformer zero is the primary geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespSite {
    /// Index in the primary-first conformer sequence.
    pub conformer: usize,
    /// Atom index within the asserted common atom order.
    pub atom: usize,
}

/// Caller-declared independent/shared variables, without inferred chemistry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespVariablesSpec {
    /// Disjoint same-element classes; unlisted sites start independent.
    pub stage_one_equivalences: Vec<Vec<RespSite>>,
    /// Sites refitted in stage two; others retain their own first-stage bits.
    pub stage_two_free: Vec<RespSite>,
    /// Disjoint classes of free sites; first-stage ties are not inherited.
    pub stage_two_equivalences: Vec<Vec<RespSite>>,
}

/// One additional RESP geometry; shares the primary charge, spin and method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RespConformerSpec {
    /// Embedded geometry text, in the named native input format.
    pub geom: String,
    /// Omission uses native content classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Opt-in Cartesian multipoles; no electronic response or correlated density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MultipoleSpec {
    /// Nonempty unique ranks in 1–12, canonicalized into ascending order.
    pub ranks: Vec<u8>,
    /// Explicit origin in bohr. Omission means the centre of nuclear charge
    /// at the geometry evaluated by the job (the final geometry for optimization).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_bohr: Option<[f64; 3]>,
}

/// Optional bit widths for the implemented factorized block-encoding costs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodingSpec {
    /// Complete heterogeneous physical search over each final encoding workload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heterogeneous_optimization: Option<super::heterogeneous_optimization::Spec>,
    /// Exhaustive physical factory scenario over final encoding counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_optimization: Option<super::factory_optimization::Spec>,
    /// Compare all explicitly requested preparation-aware allocation families
    /// under the same target. Omission/false preserves independent estimates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_allocation: Option<bool>,
    /// THC-only algorithmic rank/width/QPE allocation; absence preserves defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_allocation: Option<super::thc_allocation::Spec>,
    /// Opt-in finite uniform-preparation errors and matching native logical costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::Spec>,
    /// Additional independent-retry factory scenario; preserves serial results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_factory: Option<super::parallel_factory::Spec>,
    /// Opt-in exact logical counts per final encoding row: ancilla split,
    /// T-count, labelled T-depth figures and an Azure-named export. No circuit
    /// is compiled. Omission/false preserve every existing result and identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_counts: Option<bool>,
    /// Opt-in native DF angle-replacement budget at the selected register widths.
    /// Does not automatically allocate rotation width or certify gate synthesis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_rotation_precision: Option<bool>,
    /// Opt-in native THC orbital-angle bound; applies only to present THC rows.
    /// Omission/false retain coefficient-only accounting, without a width search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_rotation_precision: Option<bool>,
    /// Opt-in flagged THC preparation width, 3..64; implies orbital accounting.
    /// Distinct from SF/DF uniform preparation; absent preserves legacy costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc_preparation_bits: Option<u32>,
    /// Opt-in DF threshold, coefficient-width and QPE allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub df_allocation: Option<DfAllocationSpec>,
    /// Opt-in joint SF prefix-rank, coefficient-width and QPE allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sf_allocation: Option<SfAllocationSpec>,
    /// Keep-probability register width, `ℵ`, for SF, DF and THC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_bits: Option<u32>,
    /// Givens-angle width, `β`, for DF and THC; not the automatically selected
    /// equal-superposition preparation width `b_r`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_bits: Option<u32>,
    /// Opt-in native THC fit with a selected objective and logical resource estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<ThcSpec>,
}

/// Algorithmic allowance for SF only, not a complete chemical/circuit target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SfAllocationSpec {
    /// Positive allowance for bounded inherited factorization, prefix discard,
    /// fixed-T-prime shift, finite coefficients and QPE, in Hartree. Does not
    /// allocate active-space error on legacy point routes. Enclosed routes include
    /// their authenticated original-source active/factor prior. Physical-model
    /// and synthesis errors remain excluded. Uniform preparation is included
    /// only when its explicit search window below is present.
    pub algorithm_target_ha: crate::units::Energy,
    /// Inclusive lower retained-prefix rank, default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rank: Option<usize>,
    /// Inclusive rank ceiling, clipped to the actual factor count. Omission
    /// searches through that count, which is not known before the calculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rank: Option<usize>,
    /// Inclusive lower coefficient width, default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_bits: Option<u32>,
    /// Inclusive upper coefficient width, default 64. Does not change DF/THC widths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bits: Option<u32>,
    /// Optional SF-specific root/conditional preparation search, with no implicit
    /// width defaults. Absence preserves the original coefficient-only allocator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::Window>,
}

/// Native THC least-squares objective; neither variant is an energy tolerance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ThcObjective {
    /// Relative Frobenius residual of the Cholesky factors (legacy default).
    #[default]
    Factors,
    /// Relative Frobenius residual of the full reconstructed ERI tensor.
    Integrals,
}

/// Native THC controls. An optional allowance enables explicit rank search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ThcSpec {
    /// Omission and explicit factors preserve the legacy canonical identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<ThcObjective>,
    /// Leaf count, or maximum searched rank when replacement_target_ha is set.
    /// In the final full/active spatial basis: n <= rank <= n(n+1)/2.
    pub rank: usize,
    /// Positive finite THC-only replacement allowance in Hartree. When set,
    /// search every rank from n through rank; not a total chemical-error target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_target_ha: Option<crate::units::Energy>,
    /// Accepted nonlinear steps, zero through 10000; default 500.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// Relative selected-objective residual target; default 1e-8, not Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_target: Option<f64>,
    /// Tangent-gradient stopping threshold; default 1e-8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_tolerance: Option<f64>,
    /// Product-metric eigenvalue-ratio cutoff; default 1e-10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_cutoff: Option<f64>,
}

/// Level of theory, when pinned rather than contracted.
// No `Eq`: the mixing coefficients are floats. `PartialEq` is what the code
// actually uses, and the content hash — not `==` — is what decides whether two
// jobs are the same.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MethodSpec {
    /// Resolved embedded pair identity for explicit native ECP-HF/KS jobs only.
    /// Omission is materialized by the ECP resolver; other methods refuse it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecp: Option<super::ecp::EcpSpec>,
    /// Explicit nuclear charge model for native X2C energy jobs only.
    /// Omission means point nuclei; Gaussian RMS radii are in Bohr, atom order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclei: Option<NucleiSpec>,
    /// `HF`, `RHF`, `MP2`, `X2C-RHF`, `X2C-UHF`, `X2C-ROHF`, `X2C-RKS`, `X2C-UKS`, ...
    /// Aligned with Qemica's `JobSpec.method`.
    #[serde(default = "hf")]
    pub method: String,
    /// The determinant a correlated method runs on, when it is not the one
    /// the multiplicity selects: `"uhf"`, on an `MP2`, `CCSD` or `CCSD(T)`
    /// job of a closed shell (`mol.mult = 1`), runs unrestricted MP2, UCCSD
    /// or UCCSD(T) on the UHF determinant in place of the closed-shell method
    /// on RHF. With `engine.stability.mode = "follow"` that determinant is
    /// the broken-symmetry one where the restricted solution is unstable; on
    /// a stable closed shell it is the RHF determinant and the energies are
    /// the closed-shell method's. A single-point energy only. Refused on
    /// every other method — a self-consistent-field job names its reference
    /// as `method.method` — and on an open shell, which already runs on UHF.
    /// Written back in lower case; absent from every document that does not
    /// name it, whose identity is therefore unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// DFT functional; empty for non-DFT. Aligned with `JobSpec.functional`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub functional: String,
    /// Basis set name. Accepts Qemica's `basis_set` as an alias — the doc
    /// claimed alignment while serde accepted only `basis`, which silently ran
    /// every aligned request on the default basis.
    #[serde(default = "sto3g", alias = "basis_set")]
    pub basis: String,
    /// Implicit-solvation *model*: `cpcm`, `cosmo` or `smd`; empty for gas
    /// phase.
    ///
    /// The name of the model, not of the solvent: for C-PCM and COSMO the
    /// solvent enters through [`MethodSpec::dielectric`] and through nothing
    /// else; for SMD through [`MethodSpec::smd_solvent`] or
    /// [`MethodSpec::smd`]. Resolved to the lower-case model name, so
    /// `"C-PCM"` and `"cpcm"` are one job.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub solvent: String,
    /// Static dielectric constant of the implicit solvent, dimensionless.
    ///
    /// Required whenever [`MethodSpec::solvent`] names a model, and refused
    /// without one. A number rather than a solvent's name by design: the
    /// tabulated constant of even water differs between programs in the third
    /// figure, and a name would hide which was used. `1` is vacuum.
    ///
    /// Part of the identity, because it sets the answer. Absent from every
    /// gas-phase document, whose identity is therefore what it was before
    /// the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dielectric: Option<f64>,
    /// How the solute cavity of an implicit-solvent job is built.
    ///
    /// Refused without a solvent model. On a solvated job both members are
    /// resolved against the compiled defaults and written back, so the run id
    /// records the cavity that was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cavity: Option<CavitySpec>,
    /// The solvent of an SMD job (`solvent = "smd"`) by name: `"water"`, the
    /// one solvent SMD's tables describe completely, at its dielectric
    /// constant 78.36 unless [`MethodSpec::dielectric`] overrides it. Refused
    /// on every other job; absent from every document that does not name it,
    /// whose identity is therefore unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smd_solvent: Option<String>,
    /// The solvent of an SMD job by its macroscopic descriptors, for a
    /// solvent other than water. Exclusive with [`MethodSpec::smd_solvent`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smd: Option<SmdSolventSpec>,
    /// The bulk-electrostatic solver of an SMD job: `"iefpcm"`, the model's
    /// own and the default, or `"cpcm"`. Written into the canonical document
    /// of an SMD job; refused on every other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smd_electrostatics: Option<String>,
    /// The solvent of a C-PCM or COSMO job by name or alias, from the
    /// Minnesota Solvent Descriptor Database (`qemicore_solv::solvents`):
    /// [`MethodSpec::dielectric`] then defaults to the table's static
    /// dielectric constant (water at SMD's 78.36), and an excitation job's
    /// [`MethodSpec::optical_dielectric`] to its `n²`. Written back as the
    /// table's name, with the dielectric constant it gave; a dielectric
    /// constant other than the table's beside a name is refused. Refused on
    /// every other job; absent from every document that does not name one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_name: Option<String>,
    /// The intrinsic Coulomb radii of an SMD job: `"smd"` (Marenich et al.
    /// 2009 Table 3, the default) or `"smd18"` (Engelage et al. 2018: bromine
    /// and iodine refitted, everything else SMD's). Written back only when
    /// not the default, so `"smd"` and absence are one job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smd_radii: Option<String>,
    /// The optical (high-frequency) dielectric constant `ε∞ = n²` of the
    /// solvent of a C-PCM or COSMO excitation job: the fast polarisation a
    /// vertical excitation sees. Required on such a job unless the solvent is
    /// named ([`MethodSpec::solvent_name`], whose table gives `n²`) or is
    /// SMD's water; written back resolved; refused on every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optical_dielectric: Option<f64>,
    /// Opt-in controls of an implicit-solvent job: the surface solver, the
    /// IEF-PCM diagonal, SMD's element policy, the outlying-charge
    /// correction, the solvation certificate and the conductor-limit
    /// surface. Refused without a solvent model. Every member that is its
    /// default is dropped from the canonical document and a block of
    /// defaults is dropped whole, so a job without the block keeps its
    /// identity; a requested certificate or conductor surface is written
    /// back fully resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuum: Option<ContinuumSpec>,
    /// An empirical dispersion correction added to a Hartree–Fock or
    /// Kohn–Sham energy, gradient and Hessian: `"d3bj"`, `"d3bj-atm"` (with
    /// the three-body term) or `"d4"`, with the vendored row of
    /// `functional` (PBE, PBE0, B3LYP, BLYP, SCAN) or of Hartree–Fock when
    /// none is named. In an environment it is added to the solvated energy.
    /// Absent from every document that does not name one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<String>,
    /// Explicit Becke–Johnson damping parameters for `dispersion`, in place
    /// of the functional's vendored row or laid over it.
    ///
    /// With `s6`, `s8`, `a1` and `a2` all given the override is complete: no
    /// row is read, so a functional without one (or a composed `xc`) can be
    /// corrected, and the result's row label is `custom`. With fewer, the
    /// given values replace those of the functional's row, which must exist,
    /// and the label is `<row>+override`. Reaches the energy, the gradient
    /// and the Hessian alike. Additive and optional: refused without
    /// `dispersion`, and absent from every document that does not set it,
    /// whose identity is therefore what it was before the block existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion_parameters: Option<DispersionParametersSpec>,
    /// The strength of a regularised second-order method: `kappa` for
    /// `method = "kappa-MP2"`, `sigma` for `method = "sigma2-MP2"`.
    ///
    /// Additive and optional: refused on every other method, and absent from
    /// every document that names neither, whose identity is therefore what
    /// it was before the block existed. On a regularised job the strength
    /// that ran is written back, so the published default and the same
    /// number spelled out are one job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp2: Option<Mp2Spec>,
    /// The density `method.functional` is evaluated on: `"self-consistent"`
    /// (the default: the functional's own Kohn–Sham density) or `"hf"`, the
    /// converged Hartree–Fock density — density-corrected DFT (HF-DFT). With
    /// `"hf"` the job converges Hartree–Fock, evaluates the functional's
    /// energy expression once on that density and adds any dispersion
    /// correction; the result is not variational, so only
    /// `task.prop = "energy"` is offered.
    ///
    /// Additive and optional: absent from every document that does not name
    /// `"hf"` — `"self-consistent"` spelled out is the member left out —
    /// whose identity is therefore what it was before the member existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density: Option<String>,
    /// With `density = "hf"`: also converge SVWN and report the density
    /// sensitivity `|E[n_LDA] − E[n_HF]|` of the functional's energy against
    /// the published 2 kcal/mol cutoff. One extra LDA self-consistent field.
    /// Default `false`, written into the canonical document only when
    /// `true`; refused without `density = "hf"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_sensitivity: Option<bool>,
    /// A hand-composed exchange-correlation functional.
    ///
    /// Overrides [`MethodSpec::functional`] when present. This is how a hybrid's
    /// mixing coefficients become an input rather than a compiled-in constant:
    ///
    /// ```json
    /// "xc": { "exact": 0.20,
    ///         "terms": [[0.80, "slater"], [0.72, "b88-gradient"],
    ///                   [0.19, "vwn5"],   [0.81, "lyp"]] }
    /// ```
    ///
    /// which is B3LYP. Additive, so a caller that does not know about it is
    /// unaffected, and it round-trips through the content hash like everything
    /// else — two runs with different coefficients are different jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xc: Option<XcSpec>,
    /// Occupied orbitals excluded from a correlated method's treatment:
    /// `"none"` (the default, matching PySCF and psi4), `"conventional"` (1s
    /// for Li–Ne, 1s2s2p for Na–Ar, summed over the atoms), or a count.
    ///
    /// Part of the identity, because it changes the answer by millihartree per
    /// frozen orbital. Resolved to the count that runs and written back only
    /// when non-zero, so an all-electron job's identity is what it was before
    /// the field existed. Refused on a job with no correlated method, because a
    /// setting accepted and discarded is the failure the engine block's rule
    /// exists to prevent. On a multireference job the frozen orbitals are the
    /// lowest canonical ones: never rotated by CASSCF, never excited from by
    /// NEVPT2 or CASPT2, and folded into the core of a selected CI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<FrozenCoreSpec>,
    /// Frozen natural orbitals for a correlated method: the occupation of
    /// the unrelaxed MP2 density's virtual naturals below which a virtual is
    /// dropped, e.g. `1e-4`. Part of the identity, because it changes the
    /// answer.
    ///
    /// With `MP2` the correlation energy is computed in the truncated space
    /// and reported with the exact correction to the full one, which enters
    /// the error budget as a bound; closed shell only. With `CCSD` and
    /// `CCSD(T)` the amplitude equations and `(T)` run in the truncated,
    /// semicanonical virtual space and the same second-order difference is
    /// added to the energy as an estimate — exact for MP2, not for coupled
    /// cluster, and nothing corrects `(T)` — itemised in
    /// `coupled_cluster.frozen_natural` with a heuristic error term; on a
    /// closed shell over the dense, density-fitted or Cholesky integrals,
    /// and on an open shell (UHF) over the dense ones. Refused on every
    /// other method and combination, by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fno_threshold: Option<f64>,
    /// Natural auxiliary functions for a density-fitted `CCSD` or `CCSD(T)`
    /// job in frozen natural orbitals: the eigenvalue, in Hartree, of
    /// `W_PQ = Σ_{p≥q} B^P_pq B^Q_pq` over the correlated orbitals below
    /// which a fitting function is dropped, e.g. `5e-2`. Opt-in and part of
    /// the identity. Read only together with `fno_threshold` on
    /// `engine.fock = "df"`, closed shell; refused everywhere else, by
    /// name. The second-order correction covers this truncation too, and
    /// the result itemises its part with its own heuristic error term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub naf_threshold: Option<f64>,
    /// A focal-point composite on a `CCSD` or `CCSD(T)` job: Hartree–Fock
    /// and MP2 in the larger basis set or ladder named here, plus the
    /// coupled-cluster-minus-MP2 correlation increment in `method.basis`.
    ///
    /// Additive and optional: absent from every document that does not ask,
    /// whose identity is therefore what it was before the member existed.
    /// The composite is a heuristic and is labelled one; see
    /// [`FocalPointSpec`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_point: Option<FocalPointSpec>,
    /// Controls of the multireference methods — `CASSCF`, `NEVPT2`, `CASPT2`
    /// and `SCI` — in one block.
    ///
    /// Additive and optional: refused on every other method, and absent from
    /// every document that names none of the four, whose identity is
    /// therefore what it was before the block existed. On a multireference
    /// job the members that method reads are resolved against the methods'
    /// own defaults and written back, so the run id records what ran; a
    /// member the method does not read is refused by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multireference: Option<MultireferenceSpec>,
    /// Controls of the pair-natural-orbital local coupled-cluster methods,
    /// `PNO-CCSD` and `PNO-CCSD(T)`.
    ///
    /// Additive and optional: refused on every other method, and absent from
    /// every document that names neither, whose identity is therefore what
    /// it was before the block existed. On a PNO job the thresholds that ran
    /// are written back as numbers — a preset and the values it stands for
    /// are one job — with the localisation and the triples mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pno: Option<PnoSpec>,
    /// The parameters of a range-separated hybrid functional
    /// (`method.functional = "wB97M-V"`, `"wB97X-V"` or `"wB97X-D4"`), and
    /// the grid its nonlocal term, when it has one, is integrated on.
    ///
    /// Additive and optional: refused on every other job, and absent from
    /// every document that names no such functional, whose identity is
    /// therefore what it was before the block existed. On such a job the
    /// functional's own constants are written back, so the run id records
    /// the numbers that ran; a value that differs from the functional's is
    /// refused, since it would be another functional under this one's name.
    /// `wB97X-D4` has no nonlocal correlation: its VV10 members and
    /// `nonlocal_grid` are refused and none is written back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_separated: Option<RangeSeparatedSpec>,
    /// The VV10 parameters of a functional with nonlocal correlation and no
    /// range separation (`method.functional = "B97M-V"`), and the grid its
    /// nonlocal term is integrated on.
    ///
    /// Additive and optional: refused on every other job, and absent from
    /// every document that does not name such a functional, whose identity
    /// is therefore what it was before the block existed. On such a job the
    /// functional's own constants and the resolved grid are written back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlocal_correlation: Option<NonlocalCorrelationSpec>,
    /// Controls of `method.method = "MP2-F12"` (research track): the
    /// geminal exponent, the RI basis and the CABS threshold.
    ///
    /// Additive and optional: refused on every other method, and absent
    /// from every document that does not name MP2-F12, whose identity is
    /// therefore what it was before the block existed. On an MP2-F12 job
    /// every member is resolved and written back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f12: Option<Box<super::f12::F12Spec>>,
    /// Controls of `method.method = "RPA"`: the direct random-phase
    /// approximation on the job's Hartree–Fock or Kohn–Sham reference, or a
    /// σ-functional for the job's functional.
    ///
    /// Additive and optional like `f12`: refused on every other method,
    /// absent from every document that does not name RPA, and resolved and
    /// written back on an RPA job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpa: Option<Box<super::rpa::RpaSpec>>,
    /// The density-based basis-set correction added to a closed-shell MP2,
    /// CCSD or CCSD(T) energy on dense integrals.
    ///
    /// Additive and optional: refused on every other job, absent from every
    /// document that does not ask for it, whose identity is therefore what
    /// it was before the block existed, and resolved and written back on a
    /// job that does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_correction: Option<Box<super::basis_correction::BasisCorrectionSpec>>,
    /// Re-contract `basis` for this molecule before the job runs: the same
    /// primitives and the same number of functions, with contraction
    /// coefficients that minimise the molecule's closed-shell Hartree–Fock
    /// energy. Closed-shell molecular jobs on a vendored set only; refused
    /// with a basis ladder, an accuracy target or `basis_definition`.
    ///
    /// Additive and optional: absent from every document that does not name
    /// it, whose identity is what it was before the member existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_adapt: Option<BasisAdaptSpec>,
    /// Controls of `basis = "auto"`: with a `tolerance`, the engine climbs
    /// the basis sets until its estimate of the basis-set error of the energy
    /// is within it. Read only with `basis = "auto"`, and refused without it.
    ///
    /// Additive and optional, as above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_auto: Option<BasisAutoSpec>,
    /// A basis set by its text: a `.qbas` document that is not vendored —
    /// an adapted set written by an earlier job. `basis` must then be the
    /// name the document's content determines (`adapted-` and the first
    /// sixteen hex digits of its content hash), so a name never stands for
    /// two sets; the document is verified as a vendored file is.
    ///
    /// Additive and optional, as above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_definition: Option<String>,
}

/// Explicit damping parameters of a dispersion correction
/// ([`MethodSpec::dispersion_parameters`]). Every member is optional; a
/// member left out is the functional's vendored one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DispersionParametersSpec {
    /// `C₆` scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s6: Option<f64>,
    /// `C₈` scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s8: Option<f64>,
    /// Rational damping `a1` (dimensionless).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a1: Option<f64>,
    /// Rational damping `a2`, in Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a2: Option<f64>,
    /// Three-body scale; zero switches the three-body term off. Left out,
    /// it is the row's, or for a complete override the model's default
    /// (`0` for `d3bj`, the upstream value for `d3bj-atm`, `1` for `d4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s9: Option<f64>,
}

/// The strength of a regularised second-order method
/// ([`MethodSpec::mp2`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Mp2Spec {
    /// `κ` of κ-MP2, in inverse Hartree: every pair term is multiplied by
    /// `(1 − e^{−κΔ})²`. Default 1.1, the published recommendation. Read by
    /// `method = "kappa-MP2"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// `σ` of σ²-MP2, in inverse Hartree squared: every pair term is
    /// multiplied by `1 − e^{−σΔ²}`. Default 0.4, the published
    /// recommendation. Read by `method = "sigma2-MP2"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

/// The parameters a range-separated hybrid ran with
/// ([`MethodSpec::range_separated`]). Only `nonlocal_grid` is a control; the
/// rest are the functional's definition, recorded.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RangeSeparatedSpec {
    /// The range-separation parameter `ω`, in inverse Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<f64>,
    /// Fraction of exact exchange at short range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_range_exchange: Option<f64>,
    /// Fraction of exact exchange at long range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_range_exchange: Option<f64>,
    /// The VV10 parameter `b`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vv10_b: Option<f64>,
    /// The VV10 parameter `C`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vv10_c: Option<f64>,
    /// The grid of the nonlocal correlation double sum. Absent, the
    /// library's own; resolved and written back. `engine.grid` is the grid
    /// of the semilocal part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlocal_grid: Option<GridSpec>,
}

/// The nonlocal correlation a functional without range separation ran with
/// ([`MethodSpec::nonlocal_correlation`]). Only `grid` is a control; the
/// two parameters are the functional's definition, recorded.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NonlocalCorrelationSpec {
    /// The VV10 parameter `b`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vv10_b: Option<f64>,
    /// The VV10 parameter `C`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vv10_c: Option<f64>,
    /// The grid of the nonlocal correlation double sum. Absent, the
    /// library's own (`range_separated::NONLOCAL_GRID`); resolved and
    /// written back. `engine.grid` is the grid of the semilocal part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridSpec>,
}

/// Controls of a PNO local coupled-cluster job. Every member is optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PnoSpec {
    /// A named threshold set: `"loose"`, `"normal"` (the default) or
    /// `"tight"`, also spelled `"LoosePNO"`, `"NormalPNO"` and `"TightPNO"`.
    /// Resolved into `cut_pno`, `cut_pairs` and, under the
    /// differential-overlap domain criterion, `domains.cut_differential_overlap`;
    /// an explicit threshold overrides the set's, and the name is not kept in
    /// the canonical document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// `T_CutPNO`: smallest occupation of a pair natural orbital that is
    /// kept. Zero keeps the whole virtual space for every pair. Overrides the
    /// preset's value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_pno: Option<f64>,
    /// `T_CutPairs`: smallest magnitude, in Hartree, of a pair's
    /// semicanonical MP2 energy for it to be treated by coupled cluster.
    /// Overrides the preset's value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_pairs: Option<f64>,
    /// `T_CutTNO`: smallest occupation of a triple natural orbital that is
    /// kept. Read only with `triples = "t0"` and refused otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_tno: Option<f64>,
    /// How the correlated occupied orbitals are localised: `"boys"` (the
    /// default), `"pipek-mezey"` or `"none"`, which keeps the canonical
    /// orbitals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localization: Option<String>,
    /// For `PNO-CCSD(T)`: `"canonical"` (the default), the canonical `(T)`
    /// expression on the back-rotated amplitudes, or `"t0"`, the
    /// semicanonical approximation in triple natural orbitals. Refused on
    /// `PNO-CCSD`, which computes no triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples: Option<String>,
    /// Projected-atomic-orbital domains, dipole pair screening and sparse
    /// maps (`qemicore_corr::cc::pno::domain`): the model every PNO job
    /// runs, on the factorised routes only (`engine.fock = "df"` or
    /// `engine.cholesky_threshold`). Absent, the method's defaults apply;
    /// the thresholds that ran are written back either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domains: Option<PnoDomainsSpec>,
    /// Two-point extrapolation to the complete pair natural orbital space:
    /// the calculation is run at `cut_pno_loose` and `cut_pno_tight` and the
    /// correlation energy continued past the tighter one,
    /// `E = E_loose + factor · (E_tight − E_loose)`. The block's presence
    /// enables it; its three members are written back. With it `cut_pno` is
    /// not read and is refused when given. On the small
    /// molecules measured the published factor overshoots and the tighter
    /// calculation alone is the better number; the cost is about two tight
    /// calculations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolation: Option<PnoExtrapolationSpec>,
}

/// A focal-point composite (`method.focal_point`).
///
/// The job itself is the coupled-cluster calculation, in `method.basis` —
/// the small basis set. A second calculation, MP2 in the basis set or
/// correlation-consistent ladder named here, supplies the Hartree–Fock
/// energy and the second-order correlation energy, and the energy reported
/// is
///
/// ```text
/// E ≈ E_HF(large) + E_MP2corr(large or CBS)
///       + [E_CCcorr(small) − E_MP2corr(small)]
/// ```
///
/// with every piece itemised in the result's `coupled_cluster.focal_point`
/// block. The
/// assumption is that the coupled-cluster-minus-MP2 increment converges
/// with the basis set faster than either correlation energy; what that
/// assumption leaves — the basis-set incompleteness of the increment — is
/// not estimated and is named as such in the error budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FocalPointSpec {
    /// The basis set, or correlation-consistent ladder such as
    /// `cc-pV[DT]Z`, the Hartree–Fock and MP2 parts are computed in. With a
    /// ladder the MP2 correlation energy is extrapolated by the `X⁻³`
    /// two-point form and the Hartree–Fock energy is the largest rung's, as
    /// for an MP2 ladder job.
    pub basis: String,
}

/// The two points and the factor of a PNO extrapolation
/// (`method.pno.extrapolation`). Every member is optional; the defaults are
/// the published pair `1e-6`/`1e-7` and factor `1.5`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PnoExtrapolationSpec {
    /// `T_CutPNO` of the looser calculation, in `(0, 1)`. Default `1e-6`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_pno_loose: Option<f64>,
    /// `T_CutPNO` of the tighter calculation, below `cut_pno_loose`.
    /// Default `1e-7`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_pno_tight: Option<f64>,
    /// The extrapolation factor `F`, in `[0, 2]`. Default `1.5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor: Option<f64>,
}

/// Controls of the domain-based PNO model, `method.pno.domains`. Every member
/// is optional; each absent threshold is the method's default, and every
/// threshold that ran is written back as a number.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PnoDomainsSpec {
    /// How each localised orbital's domain is chosen: `"mulliken"` (the
    /// default), the atoms on which its Mulliken population reaches
    /// `cut_mulliken`, or `"differential_overlap"`, the atoms carrying a
    /// projected atomic orbital whose differential overlap with it,
    /// integrated on the molecular DFT grid, reaches
    /// `cut_differential_overlap`. Written into the canonical document only
    /// for the differential-overlap criterion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<String>,
    /// `T_CutMKN`: smallest Mulliken population of a localised orbital on an
    /// atom for the atom to be in the orbital's domain, in `[0, 1)`. Zero
    /// puts every atom in every domain. Read by the Mulliken criterion only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_mulliken: Option<f64>,
    /// `T_CutDO`: smallest differential overlap of a localised orbital with a
    /// normalised projected atomic orbital on an atom for the atom to be in
    /// the orbital's domain; finite and not negative, zero putting every atom
    /// in every domain. The default is the named set's (`2e-2`, `1e-2`,
    /// `5e-3` for loose, normal, tight). Read by the differential-overlap
    /// criterion only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_differential_overlap: Option<f64>,
    /// `T_CutOrth`: eigenvalues of a domain's normalised PAO metric at or
    /// below it are dropped, in `(0, 1e-2]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_orthogonal: Option<f64>,
    /// `T_CutDistant`, in Hartree, in `[0, cut_pairs]`: a pair whose orbital
    /// domains share no atom and whose dipole estimate is smaller in
    /// magnitude enters with the estimate alone. Zero screens no pair. The
    /// default is `1e-6`, or `cut_pairs` where that is smaller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_distant: Option<f64>,
    /// Measure the domain error against the whole virtual space (`O(N·v²)`
    /// per pair) instead of by the local probe. Default `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_full_space: Option<bool>,
    /// `"global"` (the default): the route's own three-index factors.
    /// `"local"`: every residual, pair construction and triple fitted over
    /// the auxiliary functions on its own fitting domain, from raw
    /// three-centre integrals over the correlation auxiliary basis
    /// (`engine.auxiliary_correlation`); the fitted route only, with `(T0)`
    /// triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<String>,
}

/// Controls of the multireference methods. Every member is optional; each
/// belongs to the methods named on it and is refused on the others.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MultireferenceSpec {
    /// `CASSCF`, `NEVPT2`, `CASPT2`: largest change of the CASSCF energy in
    /// the last macro-iteration at convergence, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_tolerance: Option<f64>,
    /// `CASSCF`, `NEVPT2`, `CASPT2`: largest norm of the CASSCF orbital
    /// gradient at convergence, in Hartree per radian.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_tolerance: Option<f64>,
    /// `CASSCF`, `NEVPT2`, `CASPT2`: CASSCF macro-iterations allowed before
    /// the job fails as unconverged. `SCI`: selection iterations allowed
    /// before the space is declared not to have closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// `NEVPT2`: which contraction of the first-order space `energy.total`
    /// reports — `"sc"` (strongly contracted, the default), `"pc"`
    /// (partially contracted) or `"uc"` (uncontracted). The strongly
    /// contracted energy is evaluated in every case and listed beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contraction: Option<String>,
    /// `CASPT2`: a level shift of the whole coupled zeroth-order
    /// Hamiltonian, real or imaginary, the energy corrected back to first
    /// order. Absent means none. Not combined with `regularizer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<LevelShiftSpec>,
    /// `CASPT2` (and `ECP-CASPT2`): the IPEA shift of the zeroth-order
    /// Hamiltonian, in Hartree, zero or positive. Absent, or zero, is the
    /// unmodified Hamiltonian; there is no named default (the published
    /// value is `0.25`). Written into the canonical document only when not
    /// zero, so a job that names none keeps its identity. The convention
    /// follows OpenMolcas as read from its source and has been checked
    /// against an independent implementation in this workspace only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipea_shift: Option<f64>,
    /// `CASPT2` (and `ECP-CASPT2`): a regulariser of the diagonal
    /// denominators — the imaginary shift in the form block-diagonalising
    /// programs apply it, or the σ¹/σ² regularisation. Absent means none.
    /// Refused together with `shift`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularizer: Option<RegularizerSpec>,
    /// `SCI`: `ε₁`, the selection threshold, in Hartree. Zero selects every
    /// connected determinant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon1: Option<f64>,
    /// `SCI`: `ε₂`, the screen on individual terms of the perturbative sum,
    /// in Hartree. Zero keeps every term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon2: Option<f64>,
    /// `SCI`: the selection rule — `"heat-bath"` (the default) or
    /// `"perturbative"` (the CIPSI ranking).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<String>,
    /// `SCI`: largest selected space; selection that would pass it is
    /// refused, never truncated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_determinants: Option<u64>,
    /// `SCI`: most external determinants the perturbative stage holds at
    /// once; reaching more is refused, never sampled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_external: Option<u64>,
    /// `SCI`: evaluate the perturbative stage in batches of at most this
    /// many external determinants, one expansion of the selected space per
    /// batch, so that its memory is bounded by this number and not by
    /// `max_external`, which then does not limit that stage. The energy is
    /// the unbatched one to the bit. Absent, every external determinant is
    /// held at once. Refused on a factorised route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2_batch: Option<u64>,
    /// `SCI`: make the perturbative stage semistochastic — its sum
    /// evaluated deterministically at a looser screen and the remainder down
    /// to `epsilon2` estimated from seeded samples, with a standard error.
    /// Never done unless asked for. Refused with `extrapolate` and on a
    /// factorised route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2_tail: Option<SciTailSpec>,
    /// `SCI`: close the selected space under spin flips — with every
    /// determinant that enters, every determinant of its spatial
    /// configuration — so that the state is a spin eigenfunction to the
    /// accuracy of the diagonalisation. The space is larger than the
    /// criterion alone makes it and all of it counts towards
    /// `max_determinants`. Written back only when `true`. Refused on a
    /// factorised route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_closure: Option<bool>,
    /// `SCI`: a ladder of selection thresholds `ε₁`, in Hartree, two to 64
    /// of them. Beside the job's own calculation, one calculation is run at
    /// each and `E_var + E_PT2` is fitted linearly in `E_PT2` and read at
    /// `E_PT2 = 0`. The extrapolated energy, the rungs and the residuals
    /// are reported in the result's selected-CI block; `energy.total` stays
    /// the job's own `E_var + E_PT2`. A fit, not a bound, and weak on small
    /// sectors. Refused with `pt2_tail` and on a factorised route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolate: Option<Vec<f64>>,
    /// `NEVPT2`, `CASPT2`: how the second-order energy is evaluated —
    /// `"factored"` (determinant algebra in the active space only, bounded
    /// by memory; what runs when the member is absent) or `"frame"`
    /// (explicit vectors over determinants of every orbital, the reference
    /// implementation, at most 32 orbitals in all). The two evaluate one
    /// theory. Written into the canonical document only when given, so a
    /// job that names none keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<String>,
    /// `CASSCF` (and `ECP-CASSCF`): optimise the orbitals for the weighted
    /// average of this many states — the lowest states of the active sector
    /// with the job's multiplicity (`mol.mult`), not the `M_S` components of
    /// higher multiplicities between them. Absent: the lowest state of the
    /// sector, whatever its spin, as before. `1` is the lowest state *of the
    /// job's multiplicity*.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<u32>,
    /// `CASSCF` with `states`: the relative weight of each state, lowest
    /// first, positive; one per state. Absent: equal weights. The canonical
    /// document carries them divided by their sum, so `[1, 1]` and
    /// `[0.5, 0.5]` are one job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
    /// With `states`: the state, counted from 0 (the lowest of the job's
    /// multiplicity), whose energy `energy.total` reports and a derivative
    /// job differentiates — its CASSCF energy in the averaged orbitals, or
    /// its own NEVPT2/CASPT2 total. Absent: `energy.total` is the weighted
    /// average, and no derivative is taken.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<u32>,
    /// `NEVPT2` (and `ECP-NEVPT2`) with `states`: `"qd"` couples the states
    /// of the average by quasi-degenerate strongly contracted NEVPT2 (the
    /// Van Vleck effective Hamiltonian over the averaged states, diagonalised).
    /// `energy.total` is then the target state's QD-NEVPT2 energy, or their
    /// weighted average. With `contraction = "pc"` the states are coupled
    /// through their partially contracted first-order functions instead.
    /// `CASPT2` (and `ECP-CASPT2`) with `states`: `"ms"`, `"xms"` or `"xdw"`
    /// couples them by multi-state, extended multi-state or extended
    /// dynamically weighted CASPT2 — the effective Hamiltonian over the
    /// averaged states (for `xms` and `xdw`, over their rotation that
    /// diagonalises the state-averaged Fock operator), symmetrised and
    /// diagonalised, in the determinant frame. `energy.total` is then the
    /// target state's multi-state energy, or their weighted average.
    /// Absent: every state is corrected on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multistate: Option<String>,
    /// `CASPT2` with `multistate = "xdw"`: the exponent `ζ` of the dynamical
    /// weights, in `Eh⁻²`, zero or positive and finite. Absent: `50`, the
    /// published choice; the value that ran is written back. Zero is
    /// XMS-CASPT2. Refused on every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multistate_exponent: Option<f64>,
    /// `NEVPT2`, strongly contracted, factored evaluation on the dense
    /// integrals: how the two largest families of active-space functions
    /// (the classes `V(−1)` and `V(+1)`) are held — `"explicit"` (as
    /// vectors, like every other family; what runs when the member is
    /// absent) or `"contracted"` (as their overlap and Hamiltonian matrices
    /// contracted from the reference's own sector). Written into the
    /// canonical document only when it names `"contracted"`, so a job that
    /// names none, or `"explicit"`, keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intermediates: Option<String>,
    /// `CASSCF`, `NEVPT2`, `CASPT2` (and their `ECP-` forms): the
    /// configuration solver inside CASSCF — `"dense"` (the sector matrix,
    /// diagonalised completely; at most 4096 determinants), `"direct"`
    /// (Davidson iteration on string-driven products of the Hamiltonian with
    /// vectors, bounded by the memory budget) or `"auto"`: dense up to 4096
    /// determinants, direct above, which is what runs when the member is
    /// absent. The two solve one problem and agree to the direct solver's
    /// convergence. Written into the canonical document only when it names
    /// `"dense"` or `"direct"`, so a job that names none, or `"auto"`, keeps
    /// its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci_solver: Option<String>,
    /// `CASSCF`, `NEVPT2`, `CASPT2`, `MC-PDFT` (and the `ECP-` forms): how
    /// CASSCF chooses its orbital step — `"default"` (the Newton step on the
    /// orbital Hessian at fixed densities: linear convergence, what runs
    /// when the member is absent), `"quasi-newton"` (that Hessian plus a
    /// secant estimate of the orbital–configuration coupling learnt from
    /// the exact gradients of the steps taken) or `"second-order"` (the
    /// coupling itself, applied to vectors: the Hessian of the energy with
    /// the states re-solved). All three minimise one energy with one exact
    /// gradient and one acceptance test and agree at convergence to the
    /// tolerances; they differ in the number of macro-iterations and in the
    /// last digits. Written into the canonical document only when it names
    /// `"quasi-newton"` or `"second-order"`, so a job that names none, or
    /// `"default"`, keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<String>,
    /// `CASSCF`: optimise the orbitals for the variational state of a
    /// selected configuration interaction in the active space (heat-bath
    /// CASSCF) instead of the complete active space's. The block's presence
    /// is the request; an empty block runs the defaults, and every member
    /// that ran is written back. `energy.total` is the variational energy
    /// `E_var`, the quantity minimised; the second-order correction on the
    /// converged orbitals is reported beside it and is not part of it.
    ///
    /// Energies on the dense integrals only. Refused with `states`, with
    /// `optimizer = "second-order"`, with a selection rule other than the
    /// window, on a factorised route, with an ECP or X2C Hamiltonian, and on
    /// every method but `CASSCF`. Validated up to four electrons in four
    /// orbitals only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<SelectedCasscfSpec>,
    /// `MC-PDFT`: the on-top functional — `"tPBE"`, `"tBLYP"`, `"tSVWN"`,
    /// their fully translated forms `"ftPBE"`, `"ftBLYP"`, `"ftSVWN"`, or
    /// the hybrid `"tPBE0"` (a quarter of the CASSCF energy mixed in).
    /// Required by `method.method = "MC-PDFT"` and refused on every other
    /// method. `"tLDA"` is refused as ambiguous between programs; this
    /// build's local functional is `"tSVWN"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_top: Option<String>,
    /// `MC-PDFT`: `λ` of the hybrid `λ E_CASSCF + (1 − λ) E_PDFT`, in
    /// `[0, 1]`. Absent: zero, or `0.25` for a functional name ending in
    /// `0`. The value that ran is written back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdft_lambda: Option<f64>,
}

/// The determinant selection of a CASSCF on a selected wavefunction
/// (`method.multireference.selected`). The members are those of an `SCI`
/// job under the same names, nested here because on this route they
/// describe the space the orbitals are optimised for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SelectedCasscfSpec {
    /// `ε₁`, the selection threshold, in Hartree. Zero selects every
    /// determinant of the sector, which is the complete active space. The
    /// selected-CI default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon1: Option<f64>,
    /// `ε₂`, the screen of the second-order sum evaluated once on the
    /// converged orbitals, in Hartree. The selected-CI default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon2: Option<f64>,
    /// The selection rule — `"heat-bath"` (the default) or
    /// `"perturbative"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<String>,
    /// Largest selected space; selection that would pass it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_determinants: Option<u64>,
    /// Most external determinants the second-order stage may hold at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_external: Option<u64>,
    /// Determinant spaces the orbitals may be optimised on, the first
    /// included, before the space is declared not to have settled; 20 when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_selections: Option<u32>,
    /// Close every selected space under spin flips, so that the state the
    /// orbitals are optimised for is a spin eigenfunction. `true` when
    /// absent — this route's default, not an `SCI` job's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_closure: Option<bool>,
    /// Evaluate the Epstein–Nesbet second-order correction of the final
    /// state on the converged orbitals; `true` when absent. It never enters
    /// the energy minimised, and the orbitals are the same bits either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perturbative: Option<bool>,
}

/// The sampled tail of a selected-CI second-order energy
/// (`method.multireference.pt2_tail`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SciTailSpec {
    /// `ε_d`, in Hartree: the screen of the deterministic part. Not below
    /// `epsilon2`, the screen of the whole sum; equal to it, the tail is
    /// exactly zero.
    pub epsilon_deterministic: f64,
    /// Selected determinants drawn, with replacement, per sample; at least
    /// two.
    pub draws: u64,
    /// Samples the tail is averaged over; at least two, for an error.
    pub samples: u64,
    /// The seed of the samples. Absent, the job's `rng_seed`; the seed that
    /// ran is written into the canonical document, so the run id pins it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// A regulariser of the CASPT2 diagonal denominators
/// (`method.multireference.regularizer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RegularizerSpec {
    /// `"imaginary_diagonal"` — each diagonal denominator `Δ` becomes
    /// `Δ + ε²/Δ` — `"sigma1"`, `Δ / (1 − exp(−|Δ|/ε))`, or `"sigma2"`,
    /// `Δ / (1 − exp(−Δ²/ε²))`.
    pub kind: String,
    /// The parameter `ε`, in Hartree; positive and finite.
    pub value: f64,
}

/// A level shift of the CASPT2 zeroth-order Hamiltonian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LevelShiftSpec {
    /// `"real"` — the shift is added to every denominator and the energy
    /// back-corrected to first order — or `"imaginary"`.
    pub kind: String,
    /// The shift, in Hartree; positive and finite.
    pub value: f64,
}

/// The solute cavity of an implicit-solvent job: scaled van der Waals spheres
/// carrying an icosahedral quadrature rule.
///
/// The cavity *is* the model — two cavities give two solvation energies — so
/// both members are inside the identity of a solvated job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CavitySpec {
    /// Factor applied to every atom's van der Waals radius. Absent means the
    /// compiled default, the conventional 1.2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_scale: Option<f64>,
    /// Subdivision frequency `ν` of the icosahedral rule on each sphere,
    /// `10ν² + 2` points before the smooth switching. Absent means the
    /// compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency: Option<u32>,
}

/// A non-aqueous SMD solvent, by the descriptors of Marenich, Cramer and
/// Truhlar (2009), section 2. None has a default: SMD's tables give no
/// solvent's full set, so each is a number the caller states.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SmdSolventSpec {
    /// Static dielectric constant `ε`, at least 1.
    pub dielectric: f64,
    /// Refractive index `n` at room temperature, at least 1.
    pub refractive_index: f64,
    /// Abraham's hydrogen-bond acidity `α`, non-negative.
    pub acidity: f64,
    /// Abraham's hydrogen-bond basicity `β`, non-negative.
    pub basicity: f64,
    /// Macroscopic surface tension `γ` at 298.15 K, in cal mol⁻¹ Å⁻²
    /// (1 dyn/cm = 1.43932 cal mol⁻¹ Å⁻²), non-negative.
    pub surface_tension: f64,
    /// `φ`: the fraction of the solvent's atoms that are aromatic carbon.
    pub aromatic_carbon_fraction: f64,
    /// `ψ`: the fraction of the solvent's atoms that are F, Cl or Br.
    pub halogen_fraction: f64,
}

/// Opt-in controls of an implicit-solvent job ([`MethodSpec::continuum`]).
/// Every member is optional and its absence is the behaviour the job had
/// before the block existed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ContinuumSpec {
    /// The surface solver: `"dense"` (the default, the factorised path),
    /// `"automatic"` (dense up to the dense ceilings, iterative above, where
    /// the dense path refused) or `"krylov"` (iterative at every size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// The iterative solver's settings; read with `automatic` or `krylov`
    /// only, and written back resolved with them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub krylov: Option<KrylovSpec>,
    /// Whether the potential integrals of the surface elements are kept:
    /// `"stored"` (the default; one table of `K·n(n+1)/2` numbers for `K`
    /// elements and `n` functions) or `"direct"` (no table; each SCF
    /// iteration evaluates them twice). Energies only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub potentials: Option<String>,
    /// The diagonal of the IEF-PCM double layer of an SMD job with IEF-PCM
    /// electrostatics: `"row_sum"` (the default) or `"self_field"` (Lange
    /// and Herbert 2010, eq 3.8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ief_diagonal: Option<String>,
    /// What an SMD job does with an element outside its radius table:
    /// `"refuse"` (the default) or `"fallback"` (scaled van der Waals radii,
    /// no surface tension, and a widened certificate uncertainty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<String>,
    /// The outlying-charge correction, reported beside the uncorrected
    /// energy: `"none"` (the default) or `"renormalise"` (separate nuclear
    /// and electronic renormalisation to Gauss's law).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlying: Option<String>,
    /// The first-order solvation certificate: radius and dielectric
    /// sensitivities on the converged density and the uncertainty they
    /// imply. Present (even empty) asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate: Option<SolvationCertificateSpec>,
    /// The conductor-limit surface (ε → ∞) of the solute: a further field
    /// converged in the conductor, its σ-profile and, on request, a `.cosmo`
    /// file. Present (even empty) asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductor: Option<ConductorSpec>,
    /// The learned residual correction of an SMD hydration free energy
    /// against experiment (`qemicore_uq::learned::residual` on the features
    /// of `qemicore_solv::residual_features`), reported beside SMD's own
    /// value in `solvation.corrected`, never in the energy. A trained model
    /// is valid only at the stamp it was trained at, so the job must be
    /// that stamp: an RHF/6-31G* energy of a neutral closed-shell solute in
    /// SMD water (ε = 78.36, IEF-PCM, SMD's radii, cavity frequency 4, the
    /// default area slices) with `solver = "automatic"` and the default
    /// iterative settings, the row-sum diagonal, a dense or direct Fock
    /// build, and this engine version. Anything else is refused by name.
    /// Present (even empty) asks for it; written back resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction: Option<SolvationCorrectionSpec>,
    /// The self-consistent continuum (SCCS) of the plane-wave engine as a
    /// molecular continuum (`qemicore_solv::sccs::molecular`): a dielectric
    /// switched by the molecule's own electron density on a uniform box,
    /// with its quantum-surface and quantum-volume terms. An alternative to
    /// `method.solvent`, which it is refused beside, and to every other
    /// member of this block. HF and Kohn–Sham energies only (no gradient).
    /// Present (even empty) asks for it; written back fully resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sccs: Option<SccsContinuumSpec>,
}

/// The molecular SCCS continuum ([`ContinuumSpec::sccs`]). Every member is
/// optional; the written-back block spells every one out.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SccsContinuumSpec {
    /// The parameter set the five model parameters start from: `"water"`
    /// (the `fitg03+β` set of Andreussi, Dabo and Marzari 2012 with
    /// `ε₀ = 78.3`, the default) or `"electrostatic"` (its dielectric
    /// without cavitation or pressure terms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Bulk static permittivity `ε₀`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permittivity: Option<f64>,
    /// Density at and below which the medium is bulk solvent, electrons/Bohr³.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_min: Option<f64>,
    /// Density at and above which the medium is vacuum, electrons/Bohr³.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_max: Option<f64>,
    /// `γ` (the paper's `α + γ`), multiplying the quantum surface, dyn/cm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_tension_dyn_cm: Option<f64>,
    /// `β`, multiplying the quantum volume, GPa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_gpa: Option<f64>,
    /// The uniform box the continuum is evaluated on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<SccsGridSpec>,
    /// Tolerance of each generalised Poisson solve, Hartree; default 1e-13.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

/// The box of a molecular SCCS continuum ([`SccsContinuumSpec::grid`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SccsGridSpec {
    /// Grid spacing, Bohr; default 0.25.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spacing_bohr: Option<f64>,
    /// Margin between the outermost nucleus and the faces, Bohr; default 7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_bohr: Option<f64>,
}

/// The learned residual correction of an SMD job
/// ([`ContinuumSpec::correction`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SolvationCorrectionSpec {
    /// The trained model by identifier: `"freesolv-smd-rhf-631gs-water/1"`
    /// (FreeSolv hydration free energies, SMD water, RHF/6-31G*; the only
    /// one this build vendors, and the default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// The iterative surface solver's settings ([`ContinuumSpec::krylov`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KrylovSpec {
    /// Relative residual at which a solve stops; default `1e-10`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Iterations allowed per solve; default 2000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// GMRES restart length; default 60.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<u32>,
}

/// The stated uncertainty model of a solvation certificate
/// ([`ContinuumSpec::certificate`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SolvationCertificateSpec {
    /// Relative standard uncertainty of a tabulated cavity radius; default
    /// 0.05.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_sigma: Option<f64>,
    /// Relative standard uncertainty of a fallback Coulomb radius; default
    /// 0.16.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_relative_sigma: Option<f64>,
    /// `"per_element"` (the default: one parameter per element of each
    /// radius table, shared between species) or `"per_atom"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grouping: Option<String>,
    /// Also evaluate each radius parameter's secant at fixed density;
    /// default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secant_check: Option<bool>,
}

/// The conductor-limit surface of a C-PCM or COSMO job
/// ([`ContinuumSpec::conductor`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConductorSpec {
    /// Klamt's averaging radius of the σ-profile, Å; default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub averaging_radius: Option<f64>,
    /// Write the surface as a TURBOMOLE-layout `.cosmo` file beside the
    /// result (an export, like a molden file); default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_cosmo: Option<bool>,
    /// COSMO-SAC on the surface (`qemicore_solv::cosmosac`): activity
    /// coefficients of the solute in a liquid mixture, its octanol–water
    /// `log P`, and with an experimental vapour pressure its solvation free
    /// energy. Every other component's surface is converged at the job's own
    /// level and cavity. Neutral solutes only. Present asks for it; written
    /// back resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cosmosac: Option<CosmoSacSpec>,
}

/// COSMO-SAC on a job's conductor surface ([`ConductorSpec::cosmosac`]).
/// At least one of `log_p` and `mixture` is asked for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CosmoSacSpec {
    /// `"sac2010"` (Hsieh, Sandler and Lin 2010; the default) or
    /// `"sac2002"` (Lin and Sandler 2002).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// `"published"` (the default: the constants as published, fitted to
    /// DMol3 surfaces) or `"refit_rhf_631g"` (σ-scale and `a_eff` refitted to
    /// a `log P` set on RHF/6-31G surfaces; COSMO-SAC 2010 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<String>,
    /// Temperature, K; default 298.15.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// The relative level-transfer uncertainty `δ` of every averaged σ, in
    /// `[0, 1)`; default 0.1; 0 switches the estimate off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_scale_relative: Option<f64>,
    /// Factor on the covalent-radius sum below which two atoms are bonded
    /// (the hydrogen-bond classes); default 1.2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bond_tolerance: Option<f64>,
    /// Segments smaller than this, Å², are dropped; default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_segment_area: Option<f64>,
    /// The solute's 1-octanol/water partition coefficient, against water
    /// and 1-octanol surfaces converged at the job's level from the vendored
    /// PubChem conformers (`data/solvation/cosmosac/logp-set.xyz`); default
    /// false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_p: Option<bool>,
    /// A liquid mixture of the solute with other components.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<CosmoSacMixtureSpec>,
    /// The pure solute's **experimental** vapour pressure at `temperature`,
    /// Pa: with it, the solvation free energy (1 M gas to 1 M solution) into
    /// the mixture (the solute at mole fraction 0) or, without a mixture,
    /// into water (with `log_p`). COSMO-SAC cannot predict it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vapour_pressure: Option<f64>,
    /// The solvent's molar volume, cm³/mol, for that free energy: required
    /// with a mixture; water's 18.07 by default into water.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_molar_volume: Option<f64>,
}

/// A liquid mixture of a COSMO-SAC job ([`CosmoSacSpec::mixture`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CosmoSacMixtureSpec {
    /// The components besides the solute.
    pub components: Vec<CosmoSacComponentSpec>,
    /// Mole fractions: the solute's first, then the components' in order;
    /// they sum to one, and a zero gives that component's infinite-dilution
    /// value.
    pub x: Vec<f64>,
}

/// One component of a COSMO-SAC mixture: a neutral closed-shell molecule
/// whose conductor surface is converged at the job's level and cavity.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CosmoSacComponentSpec {
    /// Its name. Without `geom`, one of the vendored conformers of
    /// `data/solvation/cosmosac/logp-set.xyz` (`water`, `1-octanol`,
    /// `methanol`, `ethanol`, `acetone`, `benzene`, …).
    pub name: String,
    /// Its structure, as `mol.geom` is read (Ångström for xyz).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom: Option<String>,
    /// The format of `geom`, as `mol.format`; classified when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// An explicit first solvation shell of water around a computed species of
/// a `pka` or `redox` answer, inside the job's continuum: the
/// cluster–continuum scheme (`qemicore_opt::cluster_continuum`). Every
/// member is optional and written back resolved.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ExplicitShellSpec {
    /// Largest number of explicit waters `N`; default 2, at most 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_waters: Option<u32>,
    /// Placed arrangements optimised per `n`; default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates: Option<u32>,
    /// Seed of the placement's tie-breaking; default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Which cycle is reported: `"midpoint"` (the default), `"monomer"` or
    /// `"cluster"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle: Option<String>,
    /// The plateau rule in `n`: `"last_increment"` (the default) or
    /// `"geometric"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrapolation: Option<String>,
    /// How arrangements of one cluster combine: `"lowest"` (the default) or
    /// `"boltzmann"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<String>,
    /// The solvent's molarity, mol/L; default 55.34 (water at 298.15 K).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvent_molarity: Option<f64>,
}

/// A quantum embedding: part of the molecule treated at a high level, the
/// rest kept as the closed-shell mean field it was (`qemicore_embed`).
///
/// Atoms are numbered from one, in the order of `mol.geom`. The low level is
/// the job's own reference: `method.method = "HF"` or `"RHF"`, with
/// `method.functional` or `method.xc` for a Kohn–Sham low level (projection
/// embedding only). The high level is `solver`, never `method.method`.
///
/// - `task.prop = "energy"`, `scheme = "dmet"`: one-shot DMET over
///   `fragments`, which must partition the molecule.
/// - `task.prop = "energy"`, `scheme = "projection"`: the subsystem `atoms`
///   by `solver` in the projection-embedding potential of the rest.
/// - `task.prop = "resource"`: the region of `atoms` (or the last atom set
///   of the nested `sequence`), optionally cut to a `window`, is the
///   Hamiltonian the estimate is made for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FragmentationSpec {
    /// `"dmet"` or `"projection"`.
    pub scheme: String,
    /// A DMET energy's fragments: lists of atom numbers that together hold
    /// every atom exactly once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragments: Option<Vec<Vec<u32>>>,
    /// The one embedded region: the projection subsystem, or the region a
    /// resource estimate is made for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atoms: Option<Vec<u32>>,
    /// A resource estimate's enlargement sequence: atom sets, each strictly
    /// containing the last; the last is the region handed on, and the energy
    /// change between the last two is the heuristic embedding error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<Vec<Vec<u32>>>,
    /// The high-level treatment: `"mean-field"`, `"mp2"`, `"casci"`,
    /// `"ccsd"` or `"ccsd(t)"`; each scheme accepts the ones its method does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// DMET: singular values of the fragment–environment density block at or
    /// below this get no bath orbital, in `(0, 0.1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_threshold: Option<f64>,
    /// Projection: the level shift of the environment's occupied orbitals,
    /// in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_shift: Option<f64>,
    /// A resource estimate's further cut of the region to the electrons and
    /// orbitals nearest its own Fermi level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<FragmentWindowSpec>,
    /// DMET energy: fit a correlation potential until the low-level
    /// determinant reproduces the clusters' densities (self-consistent DMET)
    /// instead of one shot. Default `false`. Written into the canonical
    /// document only when `true`, so a one-shot job keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_consistent: Option<bool>,
    /// Self-consistent DMET: which elements of each fragment's block of the
    /// correlation potential are fitted, `"full"` (the default) or
    /// `"diagonal"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_potential: Option<String>,
    /// Self-consistent DMET: which density elements the potential is fitted
    /// to, `"fragment"` (the job default) or `"fragment+bath"` (the
    /// library's default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub potential_fit: Option<String>,
    /// Self-consistent DMET: largest change of a potential element between
    /// two solves at convergence, in Hartree; default `1e-6`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub potential_convergence: Option<f64>,
    /// Self-consistent DMET: cluster solves allowed before the loop is
    /// refused; default 40.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// DMET energy: bath orbitals whose singular value is above
    /// `bath_threshold` but at or below this are discarded, in `[0, 0.1]`;
    /// default `0`, nothing discarded. Written into the canonical document
    /// only when not zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_truncation: Option<f64>,
    /// DMET energy: the local orbitals fragments are made of, `"lowdin"`
    /// (the default) or `"iao"` (intrinsic atomic orbitals against STO-3G).
    /// Written into the canonical document only when `"iao"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_orbitals: Option<String>,
    /// Projection energy: hand the correlated solver the subsystem's
    /// occupied orbitals and only the first `virtual_shells` shells of a
    /// concentric localisation of its virtual orbitals (Claudino and
    /// Mayhall), counted from the zeroth: `1` is the projection shell alone,
    /// `2` adds one Fock-coupled shell. At least one. Absent, every virtual
    /// orbital is kept and the job is the one it was before the member
    /// existed; written into the canonical document only when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_shells: Option<u32>,
    /// Concentric localisation: singular values at or below this are the
    /// kernel, in `(0, 1e-2]`; default `1e-10`. Read with `virtual_shells`
    /// only, and written back with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_shell_threshold: Option<f64>,
    /// One-shot closed-shell DMET energy: grow each fragment's bath with
    /// the environment's MP2 bath natural orbitals whose spin-summed
    /// occupation (virtual) or depletion from two (occupied) exceeds this
    /// threshold, in `[0, 1]` — the systematically improvable embedding of
    /// Nusspickel and Booth, with the `mp2`, `ccsd` (default) or `ccsd(t)`
    /// solver. Zero keeps the whole environment: the solver's own energy on
    /// the molecule. Absent, the job is one-shot DMET as before; written
    /// into the canonical document only when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bath_natural_orbital_threshold: Option<f64>,
}

/// A window inside an embedded region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FragmentWindowSpec {
    /// Active electrons; even.
    pub electrons: u32,
    /// Active orbitals.
    pub orbitals: u32,
}

/// External point charges a molecule is embedded in: the quantum side of an
/// electrostatic QM/MM calculation.
///
/// With `unit = "bohr"` and the `unit` key removed, this block is the
/// `qemicore.embedding/1` request of `qemicore_solv::embedding` field for
/// field. The unit is carried here, and is **required**, because the two
/// conventions that meet in a job document disagree: `mol.geom` is in
/// Ångström and the embedding contract is in Bohr, and a default either way
/// would run a plausible calculation on charges 1.9 times too near or too
/// far.
///
/// The charges polarise the molecule and are not polarised by it; their
/// Coulomb energy with one another is in no number a job reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EmbeddingSpec {
    /// The contract identifier, `qemicore.embedding/1`. Absent on input means
    /// the current one, which the resolver writes back; any other value is
    /// refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// Unit of every `position`: `"angstrom"`, as `mol.geom`, or `"bohr"`, as
    /// the embedding contract. Required; resolved to lower case.
    pub unit: String,
    /// The charges, in the caller's order, which the result's per-charge
    /// arrays keep.
    pub charges: Vec<PointChargeSpec>,
}

/// One external point charge of an [`EmbeddingSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PointChargeSpec {
    /// Cartesian position, in the block's `unit`.
    pub position: [f64; 3],
    /// Charge, in elementary charges.
    pub charge: f64,
    /// Exponent `ζ` of a Gaussian charge `q (ζ/π)^{3/2} exp(−ζ|r − r₀|²)`,
    /// in inverse square Bohr whatever the block's unit. Absent, a point
    /// charge. Either every charge of a block has one or none has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponent: Option<f64>,
}

/// Nuclear charge distribution, without isotope defaults or external data.
/// Numerical and atom-count validation belongs to the native job planner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "model", rename_all = "lowercase", deny_unknown_fields)]
pub enum NucleiSpec {
    /// Canonicalizes to the omitted point-nucleus default on X2C jobs.
    // An empty struct variant, not a unit variant: Serde's internally tagged
    // unit variant otherwise discards extra fields despite deny_unknown_fields.
    Point {},
    /// Explicit positive RMS charge radii, in Bohr and molecule atom order.
    /// No nuclear self energies are included in the molecular energy.
    Gaussian {
        /// One radius per atom; native numerical bounds are 1e-8..=1e3 Bohr.
        rms_radii_bohr: Vec<crate::units::Length>,
    },
}

/// How many core orbitals a correlated method freezes: by name or by count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum FrozenCoreSpec {
    /// A count of spatial orbitals, from the lowest.
    Count(u32),
    /// `"none"` or `"conventional"`.
    Named(String),
}

/// A user-composed exchange-correlation functional.
// A typo inside this block is worse than elsewhere: `{"exact": 0.2, "trems":
// [...]}` used to parse as 20% exact exchange with no semilocal terms at all —
// a physically meaningless functional that converges to a plausible number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct XcSpec {
    /// Fraction of exact (Hartree–Fock) exchange to retain, in `[0, 1]`.
    #[serde(default)]
    pub exact: f64,
    /// `[coefficient, component]` pairs. Component names are validated by the
    /// DFT layer, which owns the registry.
    #[serde(default)]
    pub terms: Vec<(f64, String)>,
    /// Optional label recorded in provenance. Defaults to `custom`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
}

fn hf() -> String {
    "HF".to_string()
}

fn sto3g() -> String {
    "STO-3G".to_string()
}

impl Default for MethodSpec {
    fn default() -> Self {
        Self {
            ecp: None,
            nuclei: None,
            method: hf(),
            reference: None,
            functional: String::new(),
            basis: sto3g(),
            solvent: String::new(),
            dielectric: None,
            cavity: None,
            smd_solvent: None,
            smd: None,
            smd_electrostatics: None,
            solvent_name: None,
            smd_radii: None,
            optical_dielectric: None,
            continuum: None,
            dispersion: None,
            dispersion_parameters: None,
            mp2: None,
            density: None,
            density_sensitivity: None,
            xc: None,
            frozen_core: None,
            fno_threshold: None,
            naf_threshold: None,
            focal_point: None,
            multireference: None,
            pno: None,
            range_separated: None,
            nonlocal_correlation: None,
            f12: None,
            rpa: None,
            basis_correction: None,
            basis_adapt: None,
            basis_auto: None,
            basis_definition: None,
        }
    }
}

/// Controls of `method.basis = "auto"` ([`MethodSpec::basis_auto`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BasisAutoSpec {
    /// The basis-set error of the energy the job accepts, as a number and a
    /// unit (`"1 mHa"`, `"0.5 kcal/mol"`; also kJ/mol, eV, Ha). The engine
    /// runs the job in successively larger treatments and stops at the first
    /// whose estimated basis-set error is within it, or at the largest the
    /// machine holds, saying which. Energy jobs only. Absent: the fixed
    /// policy chooses one treatment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<String>,
}

/// Re-contract the job's basis set for its molecule before the job runs
/// (`qemicore_scf::basis_adapt`): the primitives and the number of functions
/// stay those of `method.basis`, and the contraction coefficients are moved
/// to minimise the closed-shell Hartree–Fock energy of this molecule.
///
/// The job then runs in the adapted set, whose text is written into the
/// result's echoed job as `method.basis_definition`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BasisAdaptSpec {
    /// Energy change, in Hartree, below which the minimisation stops.
    /// Absent takes the method's default (`1e-6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Most accepted steps of the minimisation. Absent takes the method's
    /// default (`100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Also move the exponents of the primitives down the energy, the
    /// coefficients re-optimised after every move. Absent or `false` keeps
    /// the published exponents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponents: Option<bool>,
    /// Most accepted moves of the exponents; read with `exponents`. Absent
    /// takes the method's default (`100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_exponent_iterations: Option<u32>,
    /// What the set is adapted to. Absent is `hartree_fock`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<BasisAdaptObjective>,
    /// Other molecules to adapt the set for together with the job's own: one
    /// set, minimising the sum of the Hartree–Fock energies of all of them.
    /// The job runs on its own molecule in that set; a job on another of the
    /// species names the set by `method.basis` and gives its text as
    /// `method.basis_definition`, both from this job's result. Use it for the
    /// species of a reaction, whose basis-set errors then cancel as in one
    /// published set. Closed shells; the Hartree–Fock objective.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_with: Vec<MoleculeSpec>,
}

/// What `method.basis_adapt` adapts the set to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BasisAdaptObjective {
    /// The closed-shell Hartree–Fock energy, minimised over the contraction
    /// coefficients (and the exponents, when asked).
    #[default]
    HartreeFock,
    /// The MP2 total energy: the set is contracted to the molecule's MP2
    /// natural functions (`qemicore_corr::basis_natural`), and the lowest in
    /// MP2 total energy of that, the Hartree–Fock-adapted and the published
    /// contraction is kept. The exponents are not moved.
    Mp2,
}

/// The integration grid a density functional is evaluated on.
///
/// Unlike a memory limit, this changes the number: a coarse grid and a fine one
/// give different energies for the same molecule and functional, so it is part
/// of what the run id identifies.
///
/// A grid may be named or spelled out. Both reach the same canonical form — the
/// CLI resolves `preset` into the three values it stands for and hashes those —
/// so `{"preset": "fine"}` and the radial/angular/prune triple it expands to are
/// one job with one id, not two.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GridSpec {
    /// A named grid: `coarse`, `medium` or `fine`. Fields set beside it win.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Radial shells per atom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial: Option<u32>,
    /// Largest spherical-harmonic degree integrated exactly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_degree: Option<u32>,
    /// Whether to reduce the angular degree on shells that do not need it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune: Option<bool>,
}

/// Controls of the RI-J + COSX route ([`EngineSpec::cosx`]).
///
/// The grid levels are the native exchange grid levels of
/// `engine.exchange_grid`, from 1 (coarsest). A schedule may be named or
/// spelled out; both reach the same canonical form, the two levels.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CosxSpec {
    /// `"batched"` (the default: batches of grid points, function lists and
    /// matrix products) or `"per_point"` (row loops, the arithmetic of the
    /// existing seminumerical build). The two agree to rounding, not bit
    /// for bit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// A named schedule: `"2-4"` (the default when neither level is given)
    /// or `"1-3"`: iterations on the first level, the reported energy on
    /// the second. Resolved into `iterations` and `final` and not written
    /// back; refused beside either.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// The exchange grid level the SCF iterates on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
    /// The finer exchange grid level the exchange energy of the converged
    /// density is evaluated on for the reported energy. With `iterations`
    /// given and this absent, the energy is the iteration grid's and no
    /// final step is taken.
    #[serde(default, rename = "final", skip_serializing_if = "Option::is_none")]
    pub final_level: Option<u32>,
}

/// Engine options that change the number.
///
/// Separate from [`JobSpec::params`], which is a free-form bag, because these
/// are hashed and therefore part of a job's identity. Every field is `Option`
/// so a request can be sparse; the CLI resolves each one against the compiled
/// default and writes the *resolved* value back before hashing, so the run id
/// names the calculation that ran rather than the request that was typed.
///
/// Plain strings and numbers only, never the engine's own enums: this crate
/// sits at the bottom of the layering and cannot name
/// `StabilityMode` or `ScfSettings`. The mapping from these strings to those
/// types belongs to the CLI, which sits above both.
///
/// Unknown fields are refused here even though [`JobSpec`] tolerates them. The
/// two policies are deliberately different: a field from a future schema at the
/// top level should not break an old binary, but a *misspelled knob* is a
/// request the caller believes was honoured and was not, which is the failure
/// this whole struct exists to prevent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EngineSpec {
    /// Complete isotope-resolved harmonic IR on a native analytic-frequency job.
    /// Distinct from primary thermochemistry, numerical/named mass overrides and Raman.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope_spectrum: Option<super::isotope::spectrum::IsotopeSpectrumSpec>,
    /// Opt-in retained spectral/THC interaction shared by HF and MP2 energy jobs.
    /// Does not change legacy Fock paths when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<super::interaction::InteractionSpec>,
    /// X2C or retained-interaction ROHF diagonal convention: `roothaan` (default) or
    /// `davidson`. Changes the convention-dependent orbital spectrum and the
    /// calculation identity. Refused on other job methods. `roothaan` puts
    /// `½(F_α + F_β)` on all three diagonal blocks; `davidson` puts the
    /// average on the closed block and `F_α` on the open and virtual ones,
    /// the set published under Davidson's name (until 2026-11-30 it put
    /// `F_β`, the average and `F_α` there, which is no published set; the
    /// energy is the same either way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rohf_convention: Option<String>,
    /// Convergence threshold on the DIIS error norm, in atomic units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<f64>,
    /// Iteration ceiling.
    ///
    /// Not merely a budget, and this is worth knowing before setting it: the
    /// DIIS-to-Newton handover projects whether the run will finish *within this
    /// number*, so raising or lowering it changes when the second-order path
    /// engages, and hence which stationary point the run reaches. It belongs in
    /// the hash for that reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Overlap eigenvalue below which a basis direction is dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_dependency_threshold: Option<f64>,
    /// Most (Fock, error) pairs the DIIS accumulator retains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diis_space: Option<u32>,
    /// Initial guess: `core`, `gwh` or `sad`.
    ///
    /// Selects *which* SCF solution is found, not merely how fast one is
    /// reached, so two runs differing only here are different calculations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guess: Option<String>,
    /// Constant raise applied to the virtual block, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_shift: Option<f64>,
    /// Second-order (Newton) rescue settings.
    /// How the two-electron part of the Fock matrix is built: `dense` (the
    /// exact `n⁴` array, the default), `df` (density fitting over
    /// `auxiliary`), or `direct` (the exact integrals re-evaluated on every
    /// build and never stored — the path past the dense array's memory
    /// ceiling; a correlated method after it builds the array it needs).
    ///
    /// Inside the identity for the reason the Cholesky threshold below is:
    /// fitted and exact integrals are two Hamiltonians, not two precisions of
    /// one. A fitted run reports the fit on `result.fitting` and budgets its
    /// error as a heuristic `factorization` term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fock: Option<String>,
    /// Auxiliary basis for `fock = "df"`, by any of its vendored spellings;
    /// `def2-universal-JKFIT` when absent. Refused when `fock` is not `df`,
    /// because a setting accepted and discarded is the failure this block
    /// exists to prevent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// Auxiliary basis for the correlation integrals of a density-fitted
    /// correlated calculation (`fock = "df"` with `method = "MP2"`), by any
    /// vendored spelling. Absent, the RI set matched to the orbital basis is
    /// used (`cc-pVDZ` → `cc-pVDZ-RIFIT`), and a job whose basis has no
    /// vendored RI set is refused by name. Refused when given on a job with no
    /// fitted correlation to use it. Enters the identity only on jobs it
    /// applies to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_correlation: Option<String>,
    /// Pivoted-Cholesky threshold for the two-electron integrals, in Hartree.
    ///
    /// Absent means no factorization: the SCF uses the exact array. Present
    /// means factorize to that accuracy and report the rank, with the threshold
    /// as a **rigorous** bound on every integral.
    ///
    /// Inside the identity, like every other engine setting — but for a reason
    /// worth separating from the rest. Most engine settings change *how well*
    /// the same quantity is computed; this one changes the Hamiltonian the
    /// calculation is done with. Two runs at different thresholds are solving
    /// different problems, not solving one problem to different precision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cholesky_threshold: Option<f64>,

    /// When and how the driver hands over to a trust-region Newton step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order: Option<SecondOrderSpec>,
    /// Post-convergence stability analysis settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<StabilitySpec>,
    /// Opt-in certify mode for an unrestricted (UHF or UKS) single point:
    /// after the ordinary solve, analyse the real orbital Hessian, follow a
    /// saddle downhill, and restart from seeded random rotations of every
    /// orbital when the softest mode is soft (or always), keeping the lowest
    /// solution. Reported as `diag.mean_field.certify`, with the linearized
    /// SCF error added to the budget. An empty object takes the defaults;
    /// absence is the ordinary run and keeps its identity. It is the
    /// stability analysis and its follow on real rotations: it reads
    /// `engine.stability`'s threshold, Davidson limits and follow controls
    /// and supersedes its mode and classes. Refused on every job but a plain
    /// molecular UHF/UKS energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certify: Option<CertifySpec>,
    /// Integration grid for density-functional calculations.
    ///
    /// Meaningless without a functional, and refused rather than ignored when
    /// one is absent — a setting accepted and discarded is the failure this
    /// whole block exists to prevent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridSpec>,
    /// Which rules the molecular quadrature of `grid` is built from:
    /// `"product"` (the default: Gauss product spheres on Gauss–Legendre
    /// Mura–Knowles shells, the grid of every recorded number) or
    /// `"lebedev"` (Lebedev spheres of the product rule's size on uniform
    /// Mura–Knowles shells, five sixths of them on hydrogen and helium).
    /// The Lebedev scheme is more accurate at a named level and takes 1 to
    /// 27 per cent more points: it is not cheaper, and it is not the
    /// default.
    ///
    /// Offered for Hartree–Fock-reference Kohn–Sham single-point energies
    /// of an isolated molecule with a functional validated on the scheme
    /// (local, gradient-corrected and global-hybrid functionals on any
    /// grid; the r²SCAN family and B97M-D4 at the scheme's own floors), and
    /// refused elsewhere by name. Written into the canonical document only
    /// when it names `"lebedev"`; `"product"` is written as absent, so
    /// every other job keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_scheme: Option<String>,
    /// Geometry-optimization convergence and step control.
    ///
    /// Meaningless without `task.prop = "optimize"`, and refused rather than
    /// ignored when the task is something else — the same rule the grid follows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opt: Option<OptSpec>,
    /// Displacement for the finite-difference Hessian, in Bohr.
    ///
    /// Applies to frequencies, saddle searches, IRC and opt-in NEB endpoint
    /// verification (and to def2 ECP frequencies and verified def2 ECP
    /// optimizations, which difference analytic gradients, in
    /// 1e-4..=0.05 Bohr), and enters the job's identity because the truncation of a
    /// central difference is `O(h²)`, so two Hessians at different steps are
    /// different matrices and give different frequencies.
    ///
    /// Separate from [`TaskSpec::step`] rather than shared with it, and the
    /// distinction is load-bearing: `task.step` differences the *energy* to get
    /// a gradient, this differences the *gradient* to get a Hessian, and a
    /// frequency job that uses a finite-difference gradient uses both at once
    /// with different optimal values. One field serving both would silently
    /// couple them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_step: Option<f64>,
    /// Nuclear Hessian route for frequency jobs. `analytic` selects the bounded
    /// native unscreened RHF/UHF/ROHF/RKS/UKS reference and emits `freq_analytic`, without a
    /// displacement. `finite-difference` is the existing default and
    /// canonicalizes to omission. Analytic reference controls are fixed and
    /// explicitly materialized; conflicting controls are refused. ECP jobs
    /// materialize their route's Hessian: `analytic` on the LANL2DZ pairs,
    /// `finite-difference` (with `hessian_step`) on def2-SVP/TZVP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_response: Option<String>,
    /// Opt in to harmonic infrared intensities for frequency jobs. Positive
    /// displacement in bohr along Euclidean-unit normal modes, in 1e-5..=0.05.
    /// Costs two additional native SCF/dipole evaluations per real mode.
    /// Independent of the Hessian step; omission performs no IR calculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_step: Option<f64>,
    /// IR route: `"analytic"` opts in to native all-electron HF/KS nuclear response.
    /// without a dipole displacement; mutually exclusive with `ir_step`.
    /// `"finite-difference"` requires `ir_step` and canonicalizes to omission.
    /// Analytic supports the full-rank 32-AO s/p/d proof domain, dense HF/KS only.
    /// The nuclear Hessian is numerical unless `hessian_response` is analytic.
    /// On def2 ECP frequency jobs `"finite-difference"` takes no `ir_step`: it
    /// differences the dipoles of the Hessian's own displaced references.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_response: Option<String>,
    /// Opt in to static harmonic Raman activities. Native RHF/UHF/ROHF or RKS/UKS
    /// frequency jobs. Displacement along a unit Cartesian mode in bohr,
    /// 1e-5..=0.05. Two native SCF plus CPHF/CPKS calculations per positive mode.
    /// No laser frequency, resonance or absolute scattering intensity implied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman_step: Option<f64>,
    /// Opt in to native finite-field Raman response instead of CPHF/CPKS.
    /// Requires `raman_step`; finite field in 1e-5..=0.01 atomic units.
    /// Supports native mean-field references including DFT and open shells.
    /// Six SCFs per displaced polarizability, twelve per positive mode.
    /// Independent of `engine.field`, which remains a standalone property setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman_field: Option<f64>,
    /// Explicit off-resonant cross-section conditions, requiring `raman_step`.
    /// Omission retains static activities only and preserves legacy identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raman_intensity: Option<super::raman::RamanIntensitySpec>,
    /// Strength of the applied electric field, in atomic units
    /// (`E_h / (e·a₀)`).
    ///
    /// Applies to `task.prop = "polarizability"` or `"hyperpolarizability"`, and
    /// enters that job's identity because it sets the answer: a central
    /// difference truncates at `O(F²)`, so two polarizabilities taken at
    /// different fields are different numbers.
    ///
    /// A third displacement field rather than a reuse of either existing one,
    /// for the reason [`EngineSpec::hessian_step`] gives about itself: this one
    /// displaces the *Hamiltonian*, not the geometry, its units are not even
    /// the same, and one field serving both would couple two unrelated
    /// truncations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<f64>,
    /// How a polarizability is obtained: `"finite-field"` (the default) or
    /// `"analytic"`, the native RHF/UHF/ROHF or RKS/UKS coupled-perturbed solve.
    /// Native named/composed XC kernels are supported. First hyperpolarizability
    /// supports only `"finite-field"`. Part of the identity,
    /// since the two are different calculations of the same quantity — one
    /// carries a finite-difference truncation and the other does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
    /// Conditions the thermochemical correction is evaluated at.
    ///
    /// Applies to `task.prop = "frequencies"` and to nothing else, and enters
    /// that job's identity: a free energy is a function of temperature and
    /// pressure, so two jobs differing here produce different numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermo: Option<ThermoSpec>,
    /// Reaction-path step control.
    ///
    /// Applies to `task.prop = "irc"` and to nothing else, and enters that job's
    /// identity: the arclength sets where the path goes, not merely how fast it
    /// gets there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irc: Option<IrcSpec>,
    /// Elastic-band settings.
    ///
    /// Applies to `task.prop = "neb"` and to nothing else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neb: Option<NebSpec>,
    /// Controls of the anharmonic vibrational analysis.
    ///
    /// Applies to `task.prop = "anharmonic"` and to nothing else, and enters
    /// that job's identity: the displacement sets the force constants, the
    /// level count and the configuration limits set the variational energies.
    /// Resolved and written back for an anharmonic job; absent, key and all,
    /// from every other document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anharmonic: Option<AnharmonicSpec>,
    /// Opt-in controls of the nuclear Hessian behind harmonic frequencies
    /// and the optimizer's verification: the finite-difference route and
    /// its refinements, the analytic route's block response solve, IR from
    /// atomic polar tensors, and per-mode frequency error bars.
    ///
    /// Applies to a molecular `frequencies` job (finite-difference or
    /// analytic Hessian) and to the verification of a converged `optimize`
    /// or `saddle` job; refused by name elsewhere and per member where a
    /// member does not apply to the route. Absent, every Hessian is the one
    /// it always was and the run id is unchanged; present, it is written
    /// back with every member the route reads, so an empty block and its
    /// defaults spelled out are one run id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<Box<HessianSpec>>,
    /// How the exact-exchange matrix is built: `"seminumerical"` for the
    /// chain-of-spheres build on a grid, beside whatever `fock` builds the
    /// Coulomb matrix with (`"df"` is the RIJCOSX combination). Absent, the
    /// Fock build's own exchange.
    ///
    /// Offered for RHF, UHF and hybrid RKS/UKS single-point energies, and
    /// refused elsewhere. Enters the identity only on jobs that set it: the
    /// four exchange controls are resolved and written back there, and are
    /// absent, key and all, from every other document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<String>,
    /// The native exchange grid level of a seminumerical build, from 1
    /// (coarsest). Refused without `exchange`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_grid: Option<u32>,
    /// `"overlap"` for the overlap-fitted collocation or `"none"` for plain
    /// quadrature. Refused without `exchange`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_fitting: Option<String>,
    /// The grid level the converged exchange energy is re-evaluated at for
    /// the measured grid term of the error budget; absent, the neighbour of
    /// the working level. Refused without `exchange`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_grid_check: Option<u32>,
    /// The RI-J + COSX route of `exchange = "seminumerical"`: the
    /// seminumerical exchange of `qemicore_ints::seminumerical_k` beside a
    /// fitted Coulomb matrix, with a choice of kernel and a grid schedule
    /// (iterations on one exchange grid level, the reported energy on a
    /// finer one). An empty block takes the batched kernel and the schedule
    /// 2→4. Absent, `exchange = "seminumerical"` is the job it always was.
    ///
    /// Offered for closed-shell and unrestricted Hartree–Fock and
    /// global-hybrid Kohn–Sham single-point energies with
    /// `fock = "df"`, and refused elsewhere by name. Enters the identity
    /// only on jobs that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cosx: Option<CosxSpec>,
    /// `"split"` for the fitted Coulomb matrix built from three-centre
    /// integrals contracted as they are evaluated (Split-RI-J), in place of
    /// the stored three-index tensor of `fock = "df"`: a factor of the
    /// metric is held and nothing of size `N_aux · N²`. The same fitted
    /// Hamiltonian up to the order of the sums, far less memory and many
    /// times slower per build: a memory route, not a speed route. Absent,
    /// the stored tensor.
    ///
    /// Offered for closed-shell Kohn–Sham single-point energies with a
    /// functional without exact exchange and `fock = "df"`, on DIIS alone
    /// (`second_order.mode` resolves to `"off"`), and refused elsewhere.
    /// Enters the identity only on jobs that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coulomb: Option<String>,
    /// The kernel the four-centre Coulomb integrals are evaluated with:
    /// `"scalar"` (the default: one primitive quartet at a time, every
    /// integral this build produced before the member existed, to the bit)
    /// or `"matrix"` (the matrix-form McMurchie–Davidson kernel: the same
    /// integrals to rounding, about `2e-15` apart, summed in another order
    /// and faster on contracted s and p shells). With `"matrix"` the stored
    /// exact integrals and the integral-direct Fock build come from that
    /// kernel; derivative, fitting, attenuated and every other integral stay
    /// on the default one.
    ///
    /// Offered for single-point energies of an isolated molecule:
    /// Hartree–Fock and Kohn–Sham without a range-separated functional on
    /// the stored (`fock` absent or `"dense"`) or direct build, and MP2,
    /// CCSD, CCSD(T) and CASSCF on the stored integrals. Refused where no
    /// four-centre integral is evaluated (`fock = "df"`), where the kernel
    /// does not reach, and on every other property. `"scalar"` is written
    /// as absent, so only a job that names `"matrix"` has it in its
    /// identity; such a job's `run.engine` is `native-md-matrix`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eri_kernel: Option<String>,
    /// `"density"` for density-weighted Schwarz screening of an
    /// integral-direct Fock build, with a recorded bound on what it
    /// neglected. Absent, the direct build's own screening.
    ///
    /// Offered for RHF, UHF, RKS and UKS single-point energies with
    /// `fock = "direct"`. Enters the identity only on jobs that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening: Option<String>,
    /// The threshold of that screening, in Hartree. Refused without
    /// `screening`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening_threshold: Option<f64>,
    /// Worker processes (`qemicore worker --listen ADDR`) the integral-direct
    /// Fock build of a closed-shell Hartree–Fock energy is spread over, as
    /// `"host:port"`. The session token is read from `QEMICORE_DIST_TOKEN`.
    /// Offered for `method.method = "RHF"` (or `"HF"` on a closed shell) with
    /// `engine.fock = "direct"` and `task.prop = "energy"`, and refused by
    /// name everywhere else.
    ///
    /// Never in the identity: at one task per tile the result is the
    /// in-process build's to the bit for any number of workers, so the
    /// canonical document drops the list and the run id is the job's
    /// without it. Who computed what is recorded under `run.distributed`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workers: Vec<String>,
    /// Consecutive direct-build tasks per distributed tile; 1 when absent.
    /// One is bitwise the in-process build and is written back as absence;
    /// a longer tile reassociates the sums (the same bits for any worker
    /// count, not the in-process ones), so it enters the identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_tasks: Option<u32>,
    /// Connect, heartbeat and silence limits of a distributed build; the
    /// coordinator's defaults when absent. Never in the identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_timeouts: Option<Box<super::distributed::WorkerTimeoutsSpec>>,
}

/// Opt-in nuclear-Hessian controls ([`EngineSpec::hessian`]).
///
/// Members split by route. A finite-difference frequency job reads
/// `method`, `symmetry`, `richardson`, `grid_recheck`, `seeded` and
/// `uncertainty`; an analytic one (`hessian_response = "analytic"`) reads
/// `solver`, `polar_tensor` and `uncertainty`; an optimizer's verification
/// reads `method`, `symmetry`, `seeded` and `lowest_modes`. A member set on
/// a route that does not read it is refused by name.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HessianSpec {
    /// Finite-difference route: `"central"` (the default, `6N` gradients
    /// differenced at `engine.hessian_step`) or `"o1numhess"` (the
    /// seminumerical O1NumHess reconstruction from O(1) gradients along
    /// local and global directions; worthwhile above about 20 atoms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Carry the reference geometry's point-group operations (detected once,
    /// verified to 1e-6 bohr) and displace one atom per symmetry orbit,
    /// reconstructing the other rows by symmetry. Default false. A reference
    /// not symmetric to that tolerance falls back to C1 with a warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<bool>,
    /// Richardson extrapolation of the columns behind the soft modes only,
    /// at two more gradients per refined column. Absent: no refinement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub richardson: Option<HessianRichardsonSpec>,
    /// Recompute the Hessian with the molecule rotated against the DFT
    /// integration grid when a mode is softer than the threshold, and
    /// report the shift of the soft modes (merged into the per-mode error
    /// bars when `uncertainty` is on). Needs a functional. Absent: no recheck.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_recheck: Option<HessianGridRecheckSpec>,
    /// Start every displaced SCF from the reference orbitals carried to the
    /// displaced overlap, `C' = C (Cᵀ S' C)^(-1/2)`, instead of the
    /// configured guess: the Hessian's displaced gradients, and the dipole
    /// SCFs of finite-difference IR intensities (`engine.ir_step`) after
    /// them. A seeded Kohn-Sham SCF iterates the functional itself, without
    /// the coarse-grid warm-up. Analytic-gradient RHF/UHF/RKS/UKS only.
    /// Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeded: Option<bool>,
    /// Verify an optimized structure from its lowest modes only, by a
    /// Jacobi–Davidson iteration on finite-difference Hessian-vector products,
    /// instead of a full Hessian. Requires `engine.opt.verify`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_modes: Option<LowestModesSpec>,
    /// Solve all `3N` analytic response equations in one shared block
    /// subspace instead of one Krylov solve per coordinate. Analytic Hessian
    /// only. Absent: the per-coordinate solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<HessianSolverSpec>,
    /// Analytic IR intensities from atomic polar tensors instead of one
    /// dipole response per mode: `"density"` contracts the block solve's
    /// retained nuclear density derivatives (no further solve; needs
    /// `solver`), `"field"` solves three field responses (RHF only).
    /// Requires `hessian_response = "analytic"` and `ir_response = "analytic"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polar_tensor: Option<String>,
    /// Per-mode frequency error bars from the Hessian's error model
    /// (finite-difference asymmetry, or the block solve's residual estimate),
    /// propagated to the thermochemistry. Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<bool>,
}

/// Richardson refinement of the soft columns ([`HessianSpec::richardson`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HessianRichardsonSpec {
    /// Modes at or below this wavenumber (cm⁻¹, imaginary included) count
    /// as soft. Default 200.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_below: Option<f64>,
    /// Fraction of the soft modes' weight the refined columns cover, in
    /// (0, 1]. Default 0.99.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<f64>,
    /// Most columns refined. Default every column the coverage needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_columns: Option<u32>,
}

/// Rotated-grid recheck of soft modes ([`HessianSpec::grid_recheck`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HessianGridRecheckSpec {
    /// Modes with `|ν|` below this (cm⁻¹) are rechecked. Default 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
}

/// Lowest-modes verification ([`HessianSpec::lowest_modes`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LowestModesSpec {
    /// Lowest vibrational modes wanted, at least 1. Default 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<u32>,
    /// Residual norm at which a root counts as converged, cm⁻². Default 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_tolerance: Option<f64>,
    /// Hessian-vector product budget (two gradients each). Default 60.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_products: Option<u32>,
}

/// Block response solve of the analytic Hessian ([`HessianSpec::solver`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HessianSolverSpec {
    /// Relative residual at which every column is converged. Default 1e-9.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Expansion rounds before the solve is declared stalled. Default 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rounds: Option<u32>,
    /// `"residual"` (the default: every column below `tolerance`) or
    /// `"frequency"` (stop once the predicted largest harmonic-frequency
    /// error is below `frequency_tolerance`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping: Option<String>,
    /// Largest admitted predicted `|δω|`, cm⁻¹, of the frequency rule.
    /// Default 0.1; refused with residual stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_tolerance: Option<f64>,
    /// Subtract the residual's first-order Hessian error (the Hylleraas
    /// stationary form), leaving an error second order in the residuals.
    /// Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correct: Option<bool>,
}

/// Controls of `task.prop = "anharmonic"`. Every member is optional and
/// resolves to the library's own default, which is written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicSpec {
    /// Displacement of the finite-difference force field, in dimensionless
    /// normal coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// Harmonic-oscillator levels retained in every mode by the variational
    /// methods and by the qubit counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u32>,
    /// Limits of the vibrational configuration interaction. Refused beside
    /// `selected_vci`, which replaces the dense VCI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vci: Option<AnharmonicVciSpec>,
    /// Smallest two-level error, in cm⁻¹, at which second-order perturbation
    /// theory reports a Fermi resonance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resonance_threshold: Option<f64>,
    /// Which qubit encodings of the vibrational Hamiltonian are costed:
    /// `unary`, `binary` or `both`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
    /// Also determine the quartic constants with four distinct indices,
    /// from `8·C(M,3)` further gradients. Written only when true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub four_mode_quartic: Option<bool>,
    /// Second-order perturbation theory with its Fermi resonances treated,
    /// reported beside plain VPT2. Absent, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gvpt2: Option<AnharmonicGvpt2Spec>,
    /// Also solve the truncated Watson Hamiltonian by bosonic Hamiltonian
    /// simulation on the statevector simulator, beside VCI in the same
    /// space, with its fault-tolerant step and T counts (research track).
    /// Written only when true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<bool>,
    /// Propagate a nuclear wavepacket along one normal mode of the force
    /// field. Absent, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wavepacket: Option<super::quantum_solvers::AnharmonicWavepacketSpec>,
    /// Anharmonic infrared intensities, from the SCF dipole at every
    /// displaced geometry of the force field. Absent, no dipole is computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensities: Option<super::anharmonic::AnharmonicIntensitySpec>,
    /// The full resonance treatment (Fermi coefficient test,
    /// Darling–Dennison, second-order couplings), reported beside VPT2.
    /// Absent, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resonances: Option<super::anharmonic::AnharmonicResonanceSpec>,
    /// Threshold-free DCPT2/HDCPT2 levels and zero-point energy. Absent, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold_free: Option<super::anharmonic::ThresholdFreeSpec>,
    /// Heat-bath selected VCI with a second-order error per state, in place
    /// of the dense VCI (which then neither runs nor is admitted against its
    /// configuration ceiling). Absent, not run, and the dense VCI runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_vci: Option<super::anharmonic::SelectedVciSpec>,
    /// The resonance-threshold ensemble with escalation of unstable bands.
    /// Absent, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<super::anharmonic::ResonanceEnsembleSpec>,
    /// Cubic and quartic constants from a second, lower level. Absent, every
    /// constant is the job's own level's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<super::anharmonic::HybridLevelSpec>,
    /// Primary/auxiliary/spectator modes: only the geometries they need are
    /// evaluated. Absent, the full stencil.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<super::anharmonic::ModePartitionSpec>,
}

/// Controls of the resonance-treated perturbation theory of an anharmonic
/// job; each resolves to the library's default and is written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicGvpt2Spec {
    /// `flag`, `deperturbed` or `variational`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub treatment: Option<String>,
    /// Largest `|ω_i + ω_j − ω_k|`, cm⁻¹, of a resonance candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_detuning: Option<f64>,
    /// Smallest two-level error `|W⁴/Δ³|`, cm⁻¹, of a treated candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub two_level_threshold: Option<f64>,
}

/// Limits of the vibrational configuration interaction of an anharmonic job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicVciSpec {
    /// Largest total number of quanta in a configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_quanta: Option<u32>,
    /// Largest number of simultaneously excited modes in a configuration;
    /// absent imposes no restriction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_excited_modes: Option<u32>,
    /// How many of the lowest states are reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<u32>,
}

/// The thermochemistry an answer job (`task.prop = "rate"`, `"equilibrium"`,
/// `"pka"` or `"redox"`) is evaluated from, and the relation's own controls.
///
/// Every record is plain data: an answer job runs no electronic structure
/// and reads no store, so its run id is a hash of the numbers the answer was
/// computed from. `qemicore answer-species` fills a record from a stored
/// frequency result.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerSpec {
    /// The species of the relation, each once.
    #[serde(default)]
    pub species: Vec<AnswerSpeciesSpec>,
    /// `rate`: the molecularity intended, 1 or 2. It must equal the number
    /// of reactant records, so a missing record is a refusal and not a
    /// unimolecular rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub molecularity: Option<u32>,
    /// `rate`: the tunnelling correction, `none`, `wigner` or `eckart`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tunnelling: Option<String>,
    /// `rate`: a reaction-path degeneracy that multiplies the rate, with
    /// every record's rotational symmetry number divided out first. Absent,
    /// symmetry is counted through the records' own symmetry numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_degeneracy: Option<f64>,
    /// `pka`, direct cycle: the proton.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proton: Option<AnswerProtonSpec>,
    /// `pka`, relative cycle: the reference acid's pKa and its error terms,
    /// in pKa units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_pka: Option<AnswerValueSpec>,
    /// `redox`: electrons transferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrons: Option<u32>,
    /// `redox`: how the electron's free energy is counted, `ion`,
    /// `boltzmann` or `fermi-dirac`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electron_convention: Option<String>,
    /// `redox`: the reference electrode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_electrode: Option<AnswerElectrodeSpec>,
    /// The rule combining distinct error sources: `linear` (the default),
    /// `quadrature` or `worst_case`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combination: Option<String>,
    /// Error-term kinds (`method`, `basis`, …) that are one source across
    /// every species: terms of a listed kind without an explicit `id` share
    /// one, and so cancel or add coherently through the relation. Whether
    /// two species really share a source is the caller's statement.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub error_sharing: Vec<String>,
    /// `pka`, direct cycle: a named, cited proton reference in place of
    /// `proton` — the proton's solvation free energy with the literature's
    /// own uncertainty as an error term. Expanded into `proton` in the
    /// canonical document, so the name and the numbers it stands for are one
    /// job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proton_reference: Option<String>,
    /// `redox`: a named, cited absolute potential of the standard hydrogen
    /// electrode in place of `reference_electrode`, with its literature range
    /// as an error term. Expanded into `reference_electrode` in the canonical
    /// document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrode_reference: Option<String>,
    /// `pka`, `redox` and `equilibrium`: species given as structures. Each
    /// is optimised and its frequencies computed at the optimised structure;
    /// on a `pka` or `redox` job its solvation free energy is taken from a
    /// continuum single point there; on an `equilibrium` job it is a
    /// gas-phase species. All run as ordinary jobs, and the record those
    /// jobs give is then evaluated like a supplied one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub computed: Vec<AnswerComputedSpeciesSpec>,
    /// The continuum model every computed species is solvated in. Required
    /// with `computed` on a `pka` or `redox` job, refused on an
    /// `equilibrium` job (whose computed species are gas-phase) and without
    /// `computed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation_model: Option<AnswerSolvationModelSpec>,
    /// Climb the accuracy contract to `task.target`: after the first
    /// evaluation, when the target is not met under the contract, every
    /// computed species' energy is re-run as a single point with
    /// `task.target` set to its share of the tolerance and the relation is
    /// evaluated again. Requires `task.target` and computed species only.
    /// Absent or false, nothing is re-run and the run id is what it was.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub climb: bool,
}

/// A species of a `pka`, `redox` or `equilibrium` answer given as a
/// structure and a level of theory rather than as numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerComputedSpeciesSpec {
    /// Name, unique within the job across `species` and `computed`.
    pub label: String,
    /// Its role in the relation, as for a supplied record. Not read by an
    /// `equilibrium`, whose species carry `coefficient` instead.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    /// `equilibrium`: the stoichiometric coefficient, negative for a
    /// reactant and positive for a product.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient: Option<i32>,
    /// The starting structure, its charge and multiplicity.
    pub mol: MoleculeSpec,
    /// The level the optimisation, the frequencies and (for a solvated
    /// species) the continuum single point run at.
    #[serde(default)]
    pub method: MethodSpec,
    /// Engine settings for those jobs.
    #[serde(default, skip_serializing_if = "EngineSpec::is_empty")]
    pub engine: EngineSpec,
    /// Temperature of the thermochemistry, Kelvin. Absent means 298.15;
    /// resolved into the canonical document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Pressure of the gas-phase standard state, Pascals. Absent means one
    /// atmosphere, `101325`, the gas standard state of the solvation
    /// literature; resolved into the canonical document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// An explicit shell of water around this species inside the job's
    /// continuum (`pka` and `redox` only): its solvation free energy then
    /// comes from the cluster–continuum cycles instead of the continuum
    /// alone. Absent, the species runs as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_shell: Option<ExplicitShellSpec>,
}

/// The continuum model of an answer job's computed species.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerSolvationModelSpec {
    /// `cpcm` or `cosmo`, as `method.solvent` takes it.
    pub solvent: String,
    /// The solvent's static dielectric constant.
    pub dielectric: f64,
    /// The cavity, as `method.cavity` takes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cavity: Option<CavitySpec>,
    /// The continuum controls, as `method.continuum` takes them, for every
    /// species' continuum single point. With a certificate, each species'
    /// radius parameters enter its solvation free energy as signed error
    /// sources shared by id, so a radius common to acid and base cancels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuum: Option<ContinuumSpec>,
}

/// One species of an answer job: its free energy at stated conditions, as
/// the thermochemistry of a frequency job reports it, with the error terms
/// on that free energy.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerSpeciesSpec {
    /// Name, unique within the job.
    pub label: String,
    /// What the species is in the relation. `rate`: `reactant`, `saddle`,
    /// `product`. `pka`: `acid`, `base`, `reference_acid`, `reference_base`.
    /// `redox`: `oxidized`, `reduced`. Not read by `equilibrium`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// `equilibrium`: the stoichiometric coefficient, negative for a
    /// reactant and positive for a product.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient: Option<i32>,
    /// The run id of the stored result the record was filled from.
    /// Provenance only: nothing is looked up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Temperature the corrections hold at, in Kelvin.
    pub temperature: f64,
    /// Pressure of the ideal-gas standard state, in Pascals. Exactly one of
    /// this and `molarity` is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// Concentration of the standard state, in moles per litre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub molarity: Option<f64>,
    /// Electronic energy, in Hartree.
    pub electronic_energy: f64,
    /// Zero-point vibrational energy, in Hartree.
    pub zero_point_energy: f64,
    /// `H − E_elec`, in Hartree.
    pub enthalpy_correction: f64,
    /// `G − E_elec`, in Hartree.
    pub gibbs_correction: f64,
    /// Total entropy, in Hartree per Kelvin.
    pub entropy: f64,
    /// The rotational symmetry number already divided into the entropy;
    /// absent means one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_number: Option<u32>,
    /// `rate`, on the saddle: its imaginary wavenumber in cm⁻¹, negative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imaginary_wavenumber: Option<f64>,
    /// `rate`, on the saddle: error terms on the imaginary wavenumber, in
    /// cm⁻¹. With a tunnelling correction they are carried into the
    /// transmission coefficient and so into the rate's interval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imaginary_wavenumber_terms: Vec<AnswerTermSpec>,
    /// Error terms on the Gibbs free energy, in Hartree.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<AnswerTermSpec>,
    /// Known contributions to that error nobody estimated. Non-empty means
    /// the answer has no interval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
    /// `pka` and `redox`: the species' solvation free energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<AnswerSolvationSpec>,
}

/// One error term of an answer job's input, with the identity that decides
/// what it is coherent with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerTermSpec {
    /// Identity of the source. Terms that carry one id, on whatever species,
    /// are displaced by the same deviation. Absent, the term is the species'
    /// own unless its kind is listed in `answer.error_sharing`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The term, in the units of the quantity it is attached to.
    pub term: ErrorTerm,
    /// The signed deviation of the quantity when the source sits at its
    /// upper extreme (the lower is its negative), for a term whose
    /// orientation matters — a solvation certificate's radius parameter,
    /// whose effect on acid and base may have opposite signs. Its magnitude
    /// must equal the term's `plus` and `minus`. Absent, the term displaces
    /// the quantity by `+plus` and `−minus`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<f64>,
}

/// A free energy of solvation and what it is a transfer between.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerSolvationSpec {
    /// The free energy of transfer, in Hartree.
    pub free_energy: f64,
    /// `fixed_concentration` (gas and solution at one concentration) or
    /// `gas_to_solution` (an ideal gas at `pressure` to a solution at
    /// `molarity`).
    pub convention: String,
    /// Gas-side pressure of `gas_to_solution`, in Pascals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// Solution-side concentration of `gas_to_solution`, in moles per litre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub molarity: Option<f64>,
    /// Error terms on the solvation free energy, in Hartree.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<AnswerTermSpec>,
    /// Known contributions to that error nobody estimated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
}

/// The proton of a direct pKa cycle: an ideal gas at a stated pressure and
/// the temperature of the acid, with its solvation free energy.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerProtonSpec {
    /// Pressure of the gas-phase proton's standard state, in Pascals.
    pub pressure: f64,
    /// The proton's solvation free energy, with its convention and error
    /// terms.
    pub solvation: AnswerSolvationSpec,
}

/// A supplied number with its own error terms, in its own units.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerValueSpec {
    /// The value.
    pub value: f64,
    /// Error terms on it, in the value's units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<AnswerTermSpec>,
    /// Known contributions to that error nobody estimated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
}

/// The reference electrode of a redox job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnswerElectrodeSpec {
    /// Its name and the source of its value.
    pub label: String,
    /// Its absolute potential, in volts, with error terms in volts.
    pub absolute_potential: AnswerValueSpec,
    /// The electron convention that value was derived under: `ion`,
    /// `boltzmann` or `fermi-dirac`.
    pub convention: String,
}

impl EngineSpec {
    /// Whether nothing has been set, so the field can elide from the document.
    ///
    /// Elision is what keeps a sparse request and an explicit-but-empty
    /// `"engine": {}` hashing alike: the hash walks the re-serialized value,
    /// not the request bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Elastic-band settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NebSpec {
    /// Opt-in midpoint insertion. Image cap and geometric spacing are required;
    /// omission keeps the fixed-size band and its existing identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<NebAdaptiveSpec>,
    /// Opt-in native unconstrained RFO optimization of both endpoints before
    /// alignment/interpolation. Empty object enables defaults; absence disables.
    /// Cycle-limited endpoints are retained and warned about, not verified minima.
    /// `verify = true` checks fresh Hessian character only at converged endpoints,
    /// using `engine.hessian_step`. Constraints and saddle-only controls are refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_opt: Option<OptSpec>,
    /// `linear` (the default) or `idpp`: how the initial path is drawn.
    /// The image-dependent pair potential interpolates pairwise distances
    /// rather than Cartesians, which is what keeps a rotating group from
    /// passing through its neighbours on the way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpolation: Option<String>,
    /// Interior images, excluding the two fixed endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<u32>,
    /// Spring constant, Hartree per Bohr².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spring: Option<f64>,
    /// Iteration ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Largest perpendicular force component that counts as converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_force: Option<f64>,
    /// Whether to engage a climbing image once the band settles.
    ///
    /// On by default. Without it the band *brackets* the saddle and its highest
    /// image is a lower bound on the barrier rather than an estimate of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climbing: Option<bool>,
    /// Largest displacement of any image in one step, Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_step: Option<f64>,
}

/// Deterministic NEB sampling refinement; no path-energy error bound is implied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NebAdaptiveSpec {
    /// Optional crowded-image removal; omission preserves insertion-only behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune: Option<NebPruneSpec>,
    /// Maximum interior images, at least engine.neb.images; endpoints excluded.
    pub max_images: u32,
    /// Positive finite full-3N adjacent-image Cartesian distance, Bohr.
    pub max_spacing: f64,
    /// Positive finite adjacent-image absolute energy gap in Hartree. When
    /// violated, the largest energy gap takes priority over geometric spacing.
    /// Omission preserves geometric-only refinement and its existing identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_energy_gap: Option<f64>,
}

/// Conservative native NEB image-removal controls; both fields are required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NebPruneSpec {
    /// Minimum interior count, between one and engine.neb.images inclusive.
    pub min_images: u32,
    /// Positive finite adjacent distance in Bohr, strictly below half max_spacing.
    pub min_spacing: f64,
}

/// A real-time evolution request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DynamicsSpec {
    /// Evolution time with a unit: `"10 fs"`, `"500 as"`, `"41.3 au"`.
    /// Required — there is no meaningful default duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<String>,
    /// Operator-norm error the step count must guarantee. Absent means the
    /// compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<f64>,
    /// Product-formula order, `"first"` or `"second"`. Absent means the
    /// compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<String>,
}

/// Gonzalez–Schlegel corrector iterations of a reaction-path step.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IrcCorrectorSpec {
    /// Corrector solves allowed per path step, at one gradient each when
    /// taken. Absent means the compiled default; 0 takes the predictor step
    /// alone, with no corrector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// A corrector displacement shorter than this fraction of the arclength
    /// ends a step's iterations; in `(0, 1)`. Absent means the compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

/// Reaction-path step control.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IrcSpec {
    /// Gonzalez–Schlegel corrector, on by default: after each step's
    /// constrained minimum on the local quadratic model, the solve is repeated
    /// about the point reached, with its own gradient, until it stops moving,
    /// so the true gradient lies along the radius from the step's pivot.
    /// Absent or empty takes the default budget and tolerance;
    /// `{"max_iterations": 0}` takes the predictor step alone, the default
    /// before 2026-11-30. Each iteration taken costs one gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrector: Option<IrcCorrectorSpec>,
    /// Opt-in separate unconstrained endpoint refinement. An empty object enables
    /// default RFO settings; absence disables it. Cycle/force/displacement/trust
    /// controls apply; verify enables a fresh Hessian at converged refinements.
    /// Constraints, follow and Hessian refresh controls remain unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_opt: Option<OptSpec>,
    /// Fill all missing trajectory Hessians after propagation, including endpoints.
    /// Uses `engine.hessian_step`, implies retention, and adds 6N gradients per
    /// missing point without changing either path. Absent/false disables this pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete_hessians: Option<bool>,
    /// Retain actual Cartesian Hessians at the saddle and scheduled rebuilds.
    /// True adds no gradient evaluations by itself. Complete coverage implies true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retain_hessians: Option<bool>,
    /// Rebuild the Hessian after every N path steps per branch, when continuing.
    /// Uses `engine.hessian_step`. Absent keeps Bofill-only propagation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recompute_hessian: Option<u32>,
    /// Steps allowed per direction. Absent means the compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Arclength per step, in `√mₑ·a₀`. Absent means the compiled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arclength: Option<f64>,
    /// Mass-weighted gradient norm at which a direction stops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_threshold: Option<f64>,
}

/// Conditions a thermochemical correction is evaluated at.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ThermoSpec {
    /// Opt-in complete joint counting for equivariant fresh scan-built models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotor_counting: Option<super::rotor::scan::counting::RotorCountingSpec>,
    /// Opt-in automatic mode matching for explicit fresh rotor-scan axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotor_matching: Option<super::rotor::scan::matching::RotorMatchingSpec>,
    /// Explicit fresh rigid-model scans on native analytic frequency jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotor_scans: Option<Vec<super::rotor::scan::RotorScanSpec>>,
    /// Explicit supplied-potential rotor replacements for ordinary frequency jobs.
    /// Empty canonicalizes to omission; no model or tolerance is inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotors: Option<Vec<super::rotor::RotorSpec>>,
    /// Explicit masses in u, one per input atom, for frequencies and all
    /// thermochemical mass terms. Omitted means tabulated masses. No isotope
    /// lookup is performed unless `isotopes` is supplied; the numerical domain
    /// is 1e-6..=1e6 u. With names, supplied values must agree bit-for-bit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masses_u: Option<Vec<f64>>,
    /// User-supplied positive frequency multiplier for thermochemical terms
    /// only. Absent means one. Inherited by ZPE, thermal populations and entropy
    /// unless their component scales override it; raw results are never scaled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_scale: Option<f64>,
    /// Independent positive finite multiplier for thermochemical ZPE, applied
    /// to raw positive frequencies. Absent inherits `frequency_scale` (or one).
    /// Not multiplied by the thermal scale; no factor is chosen or calibrated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zpe_scale: Option<f64>,
    /// Independent positive finite frequency multiplier for thermal vibrational
    /// energy above ZPE. Applied to raw positive modes, not to the energy itself.
    /// Absent inherits `frequency_scale` (or one); does not change ZPE or entropy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_scale: Option<f64>,
    /// Independent positive finite frequency multiplier for vibrational entropy,
    /// including quasi-RRHO damping and low-frequency diagnostics. Applied to raw
    /// positive modes; absent inherits `frequency_scale` (or one). Does not change
    /// ZPE or internal energy. No scale is selected or calibrated automatically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_scale: Option<f64>,
    /// Temperature in Kelvin. Absent means 298.15.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Pressure in Pascals. Absent means one bar, `100000`.
    ///
    /// One bar and not one atmosphere: that is the IUPAC standard state and
    /// what CODATA and NIST-JANAF tabulate against. Several quantum chemistry
    /// programs default to one atmosphere instead, and the difference is
    /// `R ln(101325/100000)` = `0.109 J/(mol K)` in every entropy — set this to
    /// `101325` to compare against such a program.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// How a soft mode's vibrational entropy is treated: `harmonic` or
    /// `quasi-rrho`. Absent means `harmonic`.
    ///
    /// Inside the job's identity, not a display option: quasi-RRHO's damping
    /// weight is `0.9999` even at 1000 cm⁻¹, so the two models give different
    /// entropies for every molecule, not only floppy ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy: Option<String>,
    /// Opt-in named neutral-atom masses, one label per input atom. Resolution
    /// retains the source request and materializes `masses_u`; omitted names
    /// leave existing numerical/default behavior and identities unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotopes: Option<super::isotope::IsotopeSpec>,
    /// How a soft mode's vibrational energy (and so the enthalpy) is treated:
    /// `harmonic` (the default), `head-gordon` (Li et al. 2015 eq 4, the
    /// zero-point level damped too) or `head-gordon-undamped-zpe` (eq 14).
    /// Written back only when not harmonic, so existing jobs keep their id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enthalpy: Option<String>,
    /// Automatic hindered-rotor selection feeding the fresh rotor scans.
    /// Absent, only explicit scans run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torsions: Option<Box<super::thermo_extended::TorsionDetectionSpec>>,
    /// Garza's solvation entropy beside the gas-phase thermochemistry.
    /// Absent, not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solvation: Option<super::thermo_extended::SolvationEntropySpec>,
    /// A published frequency scale factor by level of theory, with its
    /// uncertainty propagated. Absent, unscaled (or the explicit scales).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_table: Option<super::thermo_extended::ScaleTableSpec>,
}

/// Geometry-optimization convergence criteria and step control.
///
/// Every field is inside the identity of an optimization job, and none is
/// inside anything else's. That is not a general rule about settings, it is the
/// specific one these fields earn: a looser force threshold stops the optimizer
/// at a different structure, so two runs differing in it produce different
/// coordinates and must not share a run id. Materializing them for a
/// single-point energy would put numbers that change nothing into every id ever
/// recorded — the same trap `task.step` and `task.precision` are kept out of.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OptSpec {
    /// Coordinate driver: `cartesian` (default) or opt-in `internal`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinates: Option<String>,
    /// Explicit undirected, 1-based bond graph for internal coordinates.
    /// No bonds are inferred; the generated coordinates must span all non-rigid motion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bonds: Option<Vec<[u32; 2]>>,
    /// Opt-in numerical links between disconnected fragments: `distance`.
    /// Omitted/`none` keeps the explicit graph; links are not chemical bonds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_completion: Option<String>,
    /// Opt-in fixed-frame near-linear bends: `framed`; omitted/`none` keeps scalar angles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_bends: Option<String>,
    /// Opt-in accepted-cycle interval for chart rebuilding and frame reselection.
    /// Requires internal coordinates; omitted retains the fixed-chart driver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_interval: Option<u32>,
    /// Compute the Hessian at the converged structure and report its
    /// character: the count of imaginary modes, which a minimum has none of
    /// and a transition state exactly one. Off by default; `6N` gradient
    /// evaluations. Part of the identity when set, since it changes what
    /// the result carries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<bool>,
    /// How the SCF of each evaluation starts: `guess` (the default: the
    /// job's configured guess at every geometry) or opt-in `previous` (the
    /// occupied orbitals the geometry evaluated before converged to, carried
    /// to this geometry's overlap). The analytic RHF/UHF/RKS/UKS gradients
    /// of an ordinary molecular job, in the gas phase or in an environment;
    /// refused by name elsewhere. Part of the identity when `previous`: the
    /// converged state at each geometry is the same to the SCF threshold,
    /// the path to it and the last bits are not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scf_start: Option<String>,
    /// Coordinates held during a geometry optimization: bonds, angles and
    /// dihedrals, each at a value or at whatever the starting geometry has.
    /// Part of the identity, since a held coordinate changes the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<Vec<ConstraintSpec>>,
    /// Cycle ceiling. Reaching it is a failure, not a quiet truncation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cycles: Option<u32>,
    /// Largest gradient component that counts as converged, Hartree per Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_force: Option<f64>,
    /// Root-mean-square gradient that counts as converged, Hartree per Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_force: Option<f64>,
    /// Largest Cartesian displacement that counts as converged, Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_displacement: Option<f64>,
    /// Root-mean-square displacement that counts as converged, Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_displacement: Option<f64>,
    /// Initial trust radius, Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_radius: Option<f64>,
    /// Ceiling the trust radius may grow to, Bohr.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_trust: Option<f64>,
    /// Recompute the finite-difference Hessian every this many cycles of a
    /// saddle search, at the structure reached, rather than carrying the
    /// Bofill update alone. Absent means never. Applies to `task.prop =
    /// "saddle"` only, and is part of its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recompute_hessian: Option<u32>,
    /// Which mode a saddle search follows uphill, counting non-rigid modes from
    /// lowest curvature. Absent means the lowest.
    ///
    /// Applies to `task.prop = "saddle"` only. The lowest mode is the reaction
    /// coordinate when the starting structure is a good guess, and is not when
    /// it is a poor one — this is the escape hatch for a caller who knows which
    /// coordinate they meant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<u32>,
}

/// One held coordinate of a geometry optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConstraintSpec {
    /// `bond`, `angle` or `dihedral`.
    pub kind: String,
    /// The atoms, 1-based in input order: two for a bond, three for an
    /// angle (the angle at the middle one), four for a dihedral (about the
    /// middle bond).
    pub atoms: Vec<u32>,
    /// The value to hold: Ångström for a bond, degrees for an angle or a
    /// dihedral. Absent means the starting geometry's own value, which the
    /// resolver writes into the canonical document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// When and how the driver hands over to a trust-region Newton step.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SecondOrderSpec {
    /// `off`, `on-stall` or `always`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Iterations without meaningful improvement that count as a stall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_iterations: Option<u32>,
    /// Fractional residual improvement that counts as progress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_improvement: Option<f64>,
    /// Conjugate-gradient iterations, hence Fock builds, per Newton step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_micro: Option<u32>,
    /// Initial trust radius, in rotation-norm units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_trust: Option<f64>,
    /// Largest trust radius the region may grow to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_trust: Option<f64>,
    /// Residual history used to project whether the run will finish in budget.
    /// Zero disables the projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection_window: Option<u32>,
}

/// Post-convergence curvature analysis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StabilitySpec {
    /// `off`, `check` or `follow`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// How negative an eigenvalue must be to count as an instability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Davidson iterations allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Davidson residual tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// Which rotation classes to examine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<ClassesSpec>,
    /// How many times an instability may be followed before giving up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_follows: Option<u32>,
    /// Step length along an instability eigenvector, in rotation-norm units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_step: Option<f64>,
}

/// Certify-mode controls ([`EngineSpec::certify`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CertifySpec {
    /// When the perturbed restarts run: `never`, `when-soft` (the default:
    /// when the softest Hessian eigenvalue is below `soft_threshold`) or
    /// `always`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_start: Option<String>,
    /// Perturbed restarts, 1 to 64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starts: Option<u32>,
    /// Largest element of each restart's random antisymmetric rotation over
    /// all orbitals, radians, in (0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perturbation: Option<f64>,
    /// Seed of the deterministic restart stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Softest eigenvalue below which `when-soft` restarts, Hartree per
    /// squared radian; positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_threshold: Option<f64>,
}

/// Which rotation classes the stability analysis examines.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ClassesSpec {
    /// Real orbital rotations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real: Option<bool>,
    /// Complex rotations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complex: Option<bool>,
    /// Spin-flip (generalized) rotations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_flip: Option<bool>,
}

/// A complete job.
///
/// `params` is a `BTreeMap`, not a `HashMap` — hashed structures must have a
/// deterministic serialization order or the content hash becomes unstable
///.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct JobSpec {
    /// Schema version of this document.
    #[serde(default = "job_schema")]
    pub schema: String,
    /// The molecule.
    pub mol: MoleculeSpec,
    /// Explicit periodic input controls. Molecular engines refuse this block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<super::cell::CellSpec>,
    /// The other endpoint, for a reaction path between two structures.
    ///
    /// Required by `task.prop = "neb"` and refused for anything else. It must
    /// list the same atoms in the same order as [`JobSpec::mol`], with the same
    /// charge and multiplicity: a band interpolates between atom `i` and atom
    /// `i`, so without that correspondence there is no path to build.
    ///
    /// It is superposed onto `mol` before interpolation — a band between
    /// misaligned structures passes through geometries where atoms overlap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<MoleculeSpec>,
    /// External point charges the molecule is embedded in.
    ///
    /// Additive and optional: absent from every document that does not embed,
    /// whose identity is therefore what it was before the block existed.
    /// Inside the identity of a job that carries it, since the charges set
    /// the answer. Refused, by name, on every route and property the
    /// embedding is not implemented for — a top-level block is one an older
    /// reader would otherwise ignore.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingSpec>,
    /// Quantum embedding of part of the molecule in the rest: density-matrix
    /// embedding or projection-based wavefunction-in-DFT, and the
    /// fragment-to-quantum-region hand-off of a resource estimate.
    ///
    /// Not [`JobSpec::embedding`], which is electrostatic: external point
    /// charges. Additive and optional in the same way: absent from every
    /// document that does not fragment, whose identity is therefore what it
    /// was before the block existed; inside the identity of a job that
    /// carries it; refused by name on every route and property it is not
    /// implemented for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragmentation: Option<FragmentationSpec>,
    /// The thermochemistry of an answer job (`task.prop = "rate"`,
    /// `"equilibrium"`, `"pka"` or `"redox"`).
    ///
    /// Additive and optional in the same way as the embedding: absent from
    /// every other document, inside the identity of a job that carries it,
    /// and refused by name on every other property.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<AnswerSpec>,
    /// The one-band Hubbard model of a model-Hamiltonian job
    /// (`task.prop = "crossover"` or `"dmft"`), which has no structure.
    ///
    /// Additive and optional in the same way as the answer block: absent
    /// from every other document, inside the identity of a job that carries
    /// it, and refused by name on every other property.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<super::lattice_model::ModelSpec>,
    /// The error-correcting code and the magic-state source a
    /// `task.prop = "resource"` estimate is costed under.
    ///
    /// Additive and optional in the same way as the model block: absent from
    /// every other document, whose identity is therefore what it was before
    /// the block existed. A member spelling its default is dropped from the
    /// canonical document. Refused by name on every other job, and with a
    /// code that has no logical operations (the bivariate bicycle memories)
    /// on every estimate, since each one charges logical operations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<super::costing::CostingSpec>,
    /// What to compute.
    #[serde(default)]
    pub task: TaskSpec,
    /// Level of theory.
    #[serde(default)]
    pub method: MethodSpec,
    /// Engine options that change the number, and are hashed.
    #[serde(default, skip_serializing_if = "EngineSpec::is_empty")]
    pub engine: EngineSpec,
    /// Free-form engine options, read by nothing and therefore refused.
    ///
    /// A consumer that does not exist is worse than a field that does not: a
    /// request placed here used to be hashed into the run id and then silently
    /// discarded, so a caller asking for a cube file or an active space got a
    /// plain single-point energy back with no sign it was answering a different
    /// question. The CLI now refuses any non-empty `params` outright.
    ///
    /// Kept in the schema rather than deleted, and that is the point: [`JobSpec`]
    /// tolerates unknown fields by design, so removing the field would make
    /// exactly these documents parse quietly and ignore the request. The field
    /// existing is what makes the refusal possible.
    ///
    /// Settings that change the number belong in [`JobSpec::engine`], which is
    /// typed, resolved and hashed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Seed for stochastic methods; pinned so runs are replayable.
    #[serde(default)]
    pub rng_seed: u64,
}

fn job_schema() -> String {
    JOB_SCHEMA.to_string()
}

impl JobSpec {
    /// Content hash — the identity used by the result store and campaign
    /// deduplication.
    ///
    /// Identity is only as good as what reaches this function. Settings that
    /// change the number must arrive through typed engine/cell controls; a value passed
    /// beside the spec is invisible here, and two calculations that differ only
    /// in such a value would share an id. That is not hypothetical — the
    /// `--stability` flag did exactly this, and three runs of H₂ that differed
    /// by 0.277 hartree all reported `29cd9821`.
    ///
    /// The converse hole — a field that forks the id while changing no physics —
    /// was [`JobSpec::params`], hashed and read by nothing. It is closed by
    /// refusing a non-empty `params` rather than by dropping it from the hash:
    /// the problem was never the hash, it was that the request went unanswered.
    /// The automatic-symmetry workspace quota is the opposite case: a resource
    /// capacity re-admitted on every execution/cache lookup. Only that quota is
    /// excluded; every physical bound and search/fitting/selection ceiling stays
    /// in identity. Normal request serialization continues to retain the quota.
    ///
    /// # Errors
    /// Returns [`crate::QError::Internal`] if serialization fails.
    pub fn content_hash(&self) -> crate::Result<ContentHash> {
        if self
            .cell
            .as_ref()
            .is_none_or(|cell| cell.automatic_symmetry.is_none())
        {
            // Preserve all legacy identities byte-for-byte when no automatic
            // resource quota exists. Normal request serialization is unchanged.
            return content_hash(self, JOB_SCHEMA);
        }
        let mut identity = serde_json::to_value(self).map_err(|e| crate::QError::Internal {
            location: "JobSpec::content_hash".into(),
            message: e.to_string(),
        })?;
        let controls = identity
            .pointer_mut("/cell/automatic_symmetry")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or_else(|| crate::QError::Internal {
                location: "JobSpec::content_hash".into(),
                message: "automatic symmetry identity projection is missing its controls".into(),
            })?;
        // Resource capacity is re-admitted independently on every cache lookup.
        // Every physical bound and scientific search/fitting/selection ceiling
        // remains in identity. Never elide quota from ordinary request documents.
        controls.remove("workspace_bytes");
        content_hash(&identity, JOB_SCHEMA)
    }

    /// Parse from JSON — the sidecar request format.
    ///
    /// # Errors
    /// Returns [`crate::QError::InvalidInput`] on malformed JSON.
    pub fn from_json(text: &str) -> crate::Result<Self> {
        serde_json::from_str(text).map_err(|e| crate::QError::InvalidInput {
            field: "request".into(),
            message: format!("malformed job JSON: {e}"),
        })
    }

    /// Render as JSON.
    ///
    /// # Errors
    /// Returns [`crate::QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> crate::Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| crate::QError::Internal {
            location: "JobSpec::to_json".into(),
            message: e.to_string(),
        })
    }

    /// Parse from TOML — the hand-authoring container.
    ///
    /// # Why this needs no separate parser
    ///
    /// The struct is canonical and every container is a view.
    /// `JobSpec` derives `Deserialize`, and TOML's `[mol]` / `[task]` /
    /// `[method]` tables are the same sections the JSON object has, so this is
    /// one line. That is the principle paying off rather than a coincidence —
    /// had the containers been three hand-written parsers, `mult` would accept
    /// its alias in two of them and the third would be found by a user.
    ///
    /// It is the container a human meets first: the three-line
    /// contract-first form is the shortest path in.
    ///
    /// # Errors
    /// Returns [`crate::QError::InvalidInput`] on malformed TOML.
    pub fn from_toml(text: &str) -> crate::Result<Self> {
        toml::from_str(text).map_err(|e| crate::QError::InvalidInput {
            field: "request".into(),
            message: format!("malformed job TOML: {e}"),
        })
    }

    /// Render as TOML.
    ///
    /// # Errors
    /// Returns [`crate::QError::Internal`] if serialization fails.
    pub fn to_toml(&self) -> crate::Result<String> {
        toml::to_string_pretty(self).map_err(|e| crate::QError::Internal {
            location: "JobSpec::to_toml".into(),
            message: e.to_string(),
        })
    }

    /// Parse a request whose container is identified by `path`, then content.
    ///
    /// The extension decides when it says something (`.toml` / `.json`); a file
    /// with any other name is classified by its first non-whitespace byte,
    /// since a JSON document begins with `{` and a TOML one never does.
    ///
    /// It **refuses ambiguity rather than guessing**, matching the rule
    /// `qemicore_mol::io` already applies to structure formats: a file that
    /// parses as neither reports both failures, because "malformed JSON" alone
    /// is misleading advice for a file that was meant to be TOML.
    ///
    /// The text is the job file at `path`, so a model the job names by file
    /// (`task.learned.model_file`) is read here, relative to that file's
    /// directory, by [`JobSpec::resolve_model_file`], and so is a
    /// tight-binding model (`model.tight_binding_file`), by
    /// [`JobSpec::resolve_tight_binding_file`].
    ///
    /// # Errors
    /// Returns [`crate::QError::InvalidInput`] when the text parses as neither,
    /// and as [`JobSpec::resolve_model_file`] and
    /// [`JobSpec::resolve_tight_binding_file`].
    pub fn from_container(path: &std::path::Path, text: &str) -> crate::Result<Self> {
        let mut spec = Self::parse_container(path, text)?;
        let base = path.parent().unwrap_or_else(|| std::path::Path::new(""));
        spec.resolve_model_file(base)?;
        spec.resolve_tight_binding_file(base)?;
        Ok(spec)
    }

    /// Read the tight-binding model a model-Hamiltonian job names by file
    /// into the job: the JSON at `model.tight_binding_file`, joined to `base`
    /// unless absolute, becomes `model.tight_binding`, and the path is
    /// cleared. A job that names no such file is left as it is.
    ///
    /// As for [`JobSpec::resolve_model_file`], only the content is kept, so
    /// the identity is the model's and not the path's. The workflow checks
    /// the document — schema, one orbital, its own invariants — when it
    /// builds the band; this reads it.
    ///
    /// # Errors
    /// [`crate::QError::InvalidInput`] under `model.tight_binding_file` when
    /// the job also gives the model inline, the path is empty or not a file,
    /// or the file is not a JSON object; [`crate::QError::Io`] when it cannot
    /// be read; [`crate::QError::Unsupported`] above
    /// [`super::lattice_model::MAX_TIGHT_BINDING_FILE_BYTES`].
    pub fn resolve_tight_binding_file(&mut self, base: &std::path::Path) -> crate::Result<()> {
        use std::io::Read as _;
        let Some(model) = self.model.as_mut() else {
            return Ok(());
        };
        let Some(file) = model.tight_binding_file.clone() else {
            return Ok(());
        };
        let invalid = |message: String| crate::QError::InvalidInput {
            field: "model.tight_binding_file".into(),
            message,
        };
        if model.tight_binding.is_some() {
            return Err(invalid(
                "the job gives its tight-binding model both inline (tight_binding) and by file \
                 (tight_binding_file); give one"
                    .into(),
            ));
        }
        if file.trim().is_empty() {
            return Err(invalid("the tight-binding file path is empty".into()));
        }
        let path = base.join(&file);
        let shown = path.display().to_string();
        let metadata = std::fs::metadata(&path).map_err(|e| crate::QError::io(&shown, &e))?;
        if !metadata.is_file() {
            return Err(invalid(format!("{shown} is not a file")));
        }
        let ceiling = super::lattice_model::MAX_TIGHT_BINDING_FILE_BYTES;
        let mut text = String::new();
        std::fs::File::open(&path)
            .and_then(|handle| handle.take(ceiling + 1).read_to_string(&mut text))
            .map_err(|e| crate::QError::io(&shown, &e))?;
        if text.len() as u64 > ceiling {
            return Err(crate::QError::Unsupported {
                what: format!("a tight-binding file over {ceiling} bytes ({shown})"),
                hint: None,
            });
        }
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| invalid(format!("{shown} is not JSON: {e}")))?;
        if !value.is_object() {
            return Err(invalid(format!(
                "{shown} is not a qemicore.tight-binding/1 object"
            )));
        }
        model.tight_binding = Some(value);
        model.tight_binding_file = None;
        Ok(())
    }

    /// Read the model a job names by file into the job: the JSON at
    /// `task.learned.model_file`, joined to `base` unless absolute, becomes
    /// `task.learned.rung`, and `model_file` is cleared. A job that names no
    /// model file is left as it is.
    ///
    /// Only the content is kept, so the job's identity is the model's and not
    /// the path's: the same file under another name is the same job, and a
    /// changed file is a different one. The workflow checks the content —
    /// schema, hash, calibration — when it consults the rung; this reads it.
    ///
    /// # Errors
    /// [`crate::QError::InvalidInput`] under `task.learned.model_file` when
    /// the job also names the model inline, the path is empty or not a file,
    /// or the file is not a JSON object; [`crate::QError::Io`] when it cannot
    /// be read; [`crate::QError::Unsupported`] above
    /// [`LearnedRungSpec::MAX_FILE_BYTES`].
    pub fn resolve_model_file(&mut self, base: &std::path::Path) -> crate::Result<()> {
        use std::io::Read as _;
        let Some(learned) = self.task.learned.as_mut() else {
            return Ok(());
        };
        let Some(file) = learned.model_file.clone() else {
            return Ok(());
        };
        let invalid = |message: String| crate::QError::InvalidInput {
            field: "task.learned.model_file".into(),
            message,
        };
        if !learned.rung.is_null() {
            return Err(invalid(
                "the job names its learned rung both inline (rung) and by file (model_file); \
                 give one"
                    .into(),
            ));
        }
        if file.trim().is_empty() {
            return Err(invalid("the model file path is empty".into()));
        }
        let path = base.join(&file);
        let shown = path.display().to_string();
        let metadata = std::fs::metadata(&path).map_err(|e| crate::QError::io(&shown, &e))?;
        if !metadata.is_file() {
            return Err(invalid(format!("{shown} is not a file")));
        }
        let ceiling = LearnedRungSpec::MAX_FILE_BYTES;
        let mut text = String::new();
        std::fs::File::open(&path)
            .and_then(|handle| handle.take(ceiling + 1).read_to_string(&mut text))
            .map_err(|e| crate::QError::io(&shown, &e))?;
        if text.len() as u64 > ceiling {
            return Err(crate::QError::Unsupported {
                what: format!("a learned-rung model file over {ceiling} bytes ({shown})"),
                hint: None,
            });
        }
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| invalid(format!("{shown} is not JSON: {e}")))?;
        if !value.is_object() {
            return Err(invalid(format!("{shown} is not a learned-rung/1 object")));
        }
        learned.rung = value;
        learned.model_file = None;
        Ok(())
    }

    /// [`JobSpec::from_container`] without reading any file the job names.
    fn parse_container(path: &std::path::Path, text: &str) -> crate::Result<Self> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("toml") => return Self::from_toml(text),
            Some("json") => return Self::from_json(text),
            _ => {}
        }

        let looks_like_json = text.trim_start().starts_with('{');
        if looks_like_json {
            return Self::from_json(text);
        }
        // Try TOML, and if that fails report both attempts. A caller who named
        // their file `input.dat` deserves to know which container it nearly was.
        Self::from_toml(text).map_err(|toml_error| {
            let json_error = Self::from_json(text)
                .err()
                .map_or_else(|| "—".to_string(), |e| e.to_string());
            crate::QError::InvalidInput {
                field: "request".into(),
                message: format!(
                    "{} parses as neither container.\n  as TOML: {toml_error}\n  \
                     as JSON: {json_error}\nName the file .toml or .json to get \
                     one error instead of two.",
                    path.display()
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> JobSpec {
        JobSpec {
            schema: job_schema(),
            cell: None,
            mol: MoleculeSpec {
                geom: "H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n".into(),
                charge: 0,
                mult: 1,
                format: None,
            },
            product: None,
            embedding: None,
            fragmentation: None,
            answer: None,
            model: None,
            resource: None,
            task: TaskSpec::default(),
            method: MethodSpec::default(),
            engine: EngineSpec::default(),
            params: BTreeMap::new(),
            rng_seed: 0,
        }
    }

    /// **The environment fields are additive.** A document that names no
    /// solvent and embeds in no charges serialises without any of the new
    /// keys, so its content hash — the run id — is the bytes it was before
    /// they existed; a document that sets one differs in exactly that key.
    #[test]
    fn unset_environment_fields_stay_out_of_the_document_and_the_hash() {
        let plain = spec();
        let json = serde_json::to_string(&plain).expect("json");
        for key in ["dielectric", "cavity", "embedding", "solvent"] {
            assert!(!json.contains(key), "{key} written when unset: {json}");
        }
        // Literal run ids of documents from before these fields are pinned in
        // the workspace tests (`tests/tests/solvation_jobs.rs` among them);
        // here the document itself is shown to carry no new key.
        let before = plain.content_hash().expect("hash");
        let reread = JobSpec::from_json(&json).expect("read");
        assert_eq!(reread, plain);
        assert_eq!(reread.content_hash().expect("hash"), before);

        let mut solvated = spec();
        solvated.method.solvent = "cpcm".into();
        solvated.method.dielectric = Some(78.39);
        solvated.method.cavity = Some(CavitySpec {
            radius_scale: Some(1.2),
            frequency: None,
        });
        let json = serde_json::to_string(&solvated).expect("json");
        assert!(json.contains(r#""dielectric":78.39"#));
        assert!(json.contains(r#""cavity":{"radius_scale":1.2}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), solvated);
        assert_ne!(solvated.content_hash().expect("hash"), before);
        let mut other = solvated.clone();
        other.method.dielectric = Some(78.4);
        assert_ne!(
            other.content_hash().expect("hash"),
            solvated.content_hash().expect("hash")
        );

        let mut embedded = spec();
        embedded.embedding = Some(EmbeddingSpec {
            schema: None,
            unit: "bohr".into(),
            charges: vec![PointChargeSpec {
                position: [0.0, 0.0, 10.0],
                charge: -0.5,
                exponent: None,
            }],
        });
        let json = serde_json::to_string(&embedded).expect("json");
        assert!(json.contains(
            r#""embedding":{"unit":"bohr","charges":[{"position":[0.0,0.0,10.0],"charge":-0.5}]}"#
        ));
        assert_eq!(JobSpec::from_json(&json).expect("read"), embedded);
        assert_ne!(embedded.content_hash().expect("hash"), before);
        // The same block survives the TOML container.
        let toml = embedded.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), embedded);
        let toml = solvated.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), solvated);
    }

    /// **The multireference controls and the FCIDUMP request are additive.**
    /// Unset, neither writes a key, so every document from before them has
    /// the identity it had; set, each is in the document and in the hash, and
    /// a misspelt member of the block is refused.
    #[test]
    fn unset_multireference_fields_stay_out_of_the_document_and_the_hash() {
        let plain = spec();
        let json = serde_json::to_string(&plain).expect("json");
        for key in [
            "multireference",
            "fcidump",
            "contraction",
            "epsilon1",
            "operators",
            "fchk",
        ] {
            assert!(!json.contains(key), "{key} written when unset: {json}");
        }
        let before = plain.content_hash().expect("hash");

        let mut partial = spec();
        partial.method.method = "NEVPT2".into();
        partial.method.multireference = Some(MultireferenceSpec {
            contraction: Some("pc".into()),
            ..MultireferenceSpec::default()
        });
        let json = serde_json::to_string(&partial).expect("json");
        assert!(json.contains(r#""multireference":{"contraction":"pc"}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), partial);
        let mut strong = partial.clone();
        strong.method.multireference = Some(MultireferenceSpec {
            contraction: Some("sc".into()),
            ..MultireferenceSpec::default()
        });
        assert_ne!(
            strong.content_hash().expect("hash"),
            partial.content_hash().expect("hash")
        );

        let mut shifted = spec();
        shifted.method.multireference = Some(MultireferenceSpec {
            shift: Some(LevelShiftSpec {
                kind: "imaginary".into(),
                value: 0.2,
            }),
            epsilon1: Some(1e-5),
            max_determinants: Some(4096),
            ..MultireferenceSpec::default()
        });
        let json = serde_json::to_string(&shifted).expect("json");
        assert!(json.contains(r#""shift":{"kind":"imaginary","value":0.2}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), shifted);
        let toml = shifted.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), shifted);

        let mut exported = spec();
        exported.task.fcidump = true;
        let json = serde_json::to_string(&exported).expect("json");
        assert!(json.contains(r#""fcidump":true"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), exported);
        assert_ne!(exported.content_hash().expect("hash"), before);

        // The two later exports follow the same rule, and the units of an
        // operator request are one identity whether spelled out or not.
        let mut checkpoint = spec();
        checkpoint.task.fchk = true;
        let json = serde_json::to_string(&checkpoint).expect("json");
        assert!(json.contains(r#""fchk":true"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), checkpoint);
        assert_ne!(checkpoint.content_hash().expect("hash"), before);
        let short: JobSpec = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"operators":{"families":["dipole"]}}}"#,
        )
        .expect("read");
        let long: JobSpec = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"operators":{"families":["dipole"],"units":"atomic"}}}"#,
        )
        .expect("read");
        assert_eq!(short, long);
        let json = serde_json::to_string(&short).expect("json");
        assert!(json.contains(r#""operators":{"families":["dipole"],"units":"atomic"}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), short);
        let toml = short.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), short);
        let mut about = short.clone();
        about.task.operators.as_mut().expect("block").origin = Some([0.0, 0.0, 1.0]);
        assert_ne!(
            about.content_hash().expect("hash"),
            short.content_hash().expect("hash")
        );
        let error = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"operators":{"families":["dipole"],"unit":"debye"}}}"#,
        )
        .expect_err("an unknown member");
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");

        for misspelt in [
            r#"{"mol":{"geom":"H 0 0 0"},"method":{"multireference":{"contracton":"pc"}}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"method":{"multireference":{"shift":{"kind":"real","value":0.1,"ipea":0.25}}}}"#,
        ] {
            let error = JobSpec::from_json(misspelt).expect_err("an unknown member");
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        }
    }

    /// **The excitation and PNO controls are additive.** Unset, neither
    /// writes a key, so every document from before them has the identity it
    /// had; set, each member is in the document and in the hash, and a
    /// misspelt or missing member is refused.
    #[test]
    fn unset_excitation_and_pno_blocks_stay_out_of_the_document_and_the_hash() {
        let plain = spec();
        let json = serde_json::to_string(&plain).expect("json");
        for key in ["excitations", "pno", "roots", "spectrum", "cut_pno"] {
            assert!(!json.contains(key), "{key} written when unset: {json}");
        }

        let mut excited = spec();
        excited.task.prop = "excitations".into();
        excited.task.excitations = Some(ExcitationsSpec {
            roots: Some(2),
            spin: Some("both".into()),
            ..ExcitationsSpec::default()
        });
        let json = serde_json::to_string(&excited).expect("json");
        assert!(json.contains(r#""excitations":{"roots":2,"spin":"both"}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), excited);
        let mut more = excited.clone();
        more.task.excitations.as_mut().expect("block").roots = Some(3);
        assert_ne!(
            more.content_hash().expect("hash"),
            excited.content_hash().expect("hash")
        );
        let mut drawn = excited.clone();
        drawn.task.excitations.as_mut().expect("block").spectrum = Some(SpectrumSpec {
            shape: "gaussian".into(),
            fwhm_ev: 0.4,
            start_ev: 4.0,
            end_ev: 12.0,
            points: 81,
        });
        let json = serde_json::to_string(&drawn).expect("json");
        assert_eq!(JobSpec::from_json(&json).expect("read"), drawn);
        let toml = drawn.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), drawn);
        assert_ne!(
            drawn.content_hash().expect("hash"),
            excited.content_hash().expect("hash")
        );

        let mut local = spec();
        local.method.method = "PNO-CCSD(T)".into();
        local.method.pno = Some(PnoSpec {
            cut_pno: Some(1e-7),
            localization: Some("boys".into()),
            ..PnoSpec::default()
        });
        let json = serde_json::to_string(&local).expect("json");
        assert!(json.contains(r#""pno":{"cut_pno":1e-7,"localization":"boys"}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), local);
        // The convergence series was removed with the dense-integral model
        // (2026-11-18): the member is an unknown field of the block.
        let series = json.replace(r#""localization":"boys""#, r#""convergence":[1e-8,1e-9]"#);
        assert!(JobSpec::from_json(&series).is_err());
        let toml = local.to_toml().expect("toml");
        assert_eq!(JobSpec::from_toml(&toml).expect("read"), local);
        let mut tighter = local.clone();
        tighter.method.pno.as_mut().expect("block").cut_pno = Some(1e-8);
        assert_ne!(
            tighter.content_hash().expect("hash"),
            local.content_hash().expect("hash")
        );
        // The domain block is written only when set, and is in the hash.
        let mut domains = local.clone();
        domains.method.pno.as_mut().expect("block").domains = Some(PnoDomainsSpec {
            cut_mulliken: Some(1e-3),
            fit: Some("local".into()),
            ..PnoDomainsSpec::default()
        });
        let json = serde_json::to_string(&domains).expect("json");
        assert!(json.contains(r#""domains":{"cut_mulliken":0.001,"fit":"local"}"#));
        assert_eq!(JobSpec::from_json(&json).expect("read"), domains);
        assert_ne!(
            domains.content_hash().expect("hash"),
            local.content_hash().expect("hash")
        );

        for refused in [
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"excitations":{"root":2}}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"excitations":{"spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":1,"end_ev":2}}}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"task":{"excitations":{"spectrum":{"shape":"gaussian","fwhm":0.4,"start_ev":1,"end_ev":2,"points":3}}}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"method":{"pno":{"cut_pnos":1e-7}}}"#,
        ] {
            let error = JobSpec::from_json(refused).expect_err("an unknown or missing member");
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        }
    }

    /// A misspelt key inside either new block is refused, not ignored.
    #[test]
    fn unknown_keys_in_the_environment_blocks_are_refused() {
        for json in [
            r#"{"mol":{"geom":"H 0 0 0"},"method":{"solvent":"cpcm","dielectric":80,"cavity":{"radius":1.2}}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"method":{"solvent":"cpcm","epsilon":80}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"embedding":{"unit":"bohr","charges":[],"width":0.1}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"embedding":{"unit":"bohr","charges":[{"position":[0,0,1],"charge":1,"sigma":0.2}]}}"#,
            r#"{"mol":{"geom":"H 0 0 0"},"embedding":{"charges":[]}}"#,
        ] {
            assert_eq!(
                JobSpec::from_json(json).expect_err(json).code(),
                "INVALID_INPUT"
            );
        }
    }

    /// **An unset `mol.format` must not reach the document, and therefore must
    /// not reach the hash.**
    ///
    /// The run id is a content hash over every key of the resolved document. A
    /// field that always serializes adds a key to `mol`, and adding a key to
    /// `mol` changes the id of every job spec ever recorded — for a field that
    /// says how to *read* a geometry, not what to compute from it.
    ///
    /// This test is what makes `skip_serializing_if` load-bearing rather than
    /// tidy. Deleting that attribute compiles, round-trips, and silently forks
    /// every identity in every stored result.
    #[test]
    fn an_unset_format_is_absent_from_the_document() {
        let spec = spec();
        assert_eq!(spec.mol.format, None);
        let value = serde_json::to_value(&spec).expect("serialize");
        let mol = value
            .get("mol")
            .and_then(serde_json::Value::as_object)
            .expect("mol");
        assert!(
            !mol.contains_key("format"),
            "an unset format serialized into the document as {:?}; it would be \
             hashed, and every recorded run id would change",
            mol.get("format")
        );
        assert_eq!(
            mol.keys().collect::<Vec<_>>(),
            vec!["charge", "geom", "mult"],
            "the mol object gained or lost a key"
        );
    }

    /// A *set* format does change the identity, and should.
    ///
    /// Two documents whose geometries parse to the same molecule are the same
    /// calculation — but a document that names a format is asserting something
    /// the other does not, and naming the wrong one produces a different
    /// molecule. Recording that assertion in the identity is correct; the pair
    /// below is exactly the case where it matters, since the same text reads as
    /// two different molecules under the two formats.
    #[test]
    fn a_named_format_is_part_of_the_identity() {
        let bare = spec();
        let mut named = spec();
        named.mol.format = Some("xyz".into());
        assert_ne!(
            bare.content_hash().expect("hash"),
            named.content_hash().expect("hash"),
            "naming a format must change the document's identity"
        );
    }

    /// An empty `engine` block must elide, so a sparse request and an
    /// explicit-but-empty one are the same document.
    ///
    /// The hash walks the re-serialized value rather than the request bytes, so
    /// elision is what makes those two hash alike. Without it, a GUI that always
    /// writes `"engine": {}` would fork every run id.
    #[test]
    fn an_empty_engine_block_elides_and_hashes_alike() {
        let sparse = spec();
        let explicit = JobSpec::from_json(
            &sparse
                .to_json()
                .expect("json")
                .replace("\"rng_seed\"", "\"engine\":{},\"rng_seed\""),
        )
        .expect("explicit");

        assert!(sparse.engine.is_empty());
        assert_eq!(
            sparse.content_hash().expect("a"),
            explicit.content_hash().expect("b"),
            "an explicit empty engine block forked the content hash"
        );
    }

    /// A set field must reach the hash, or the block is decoration.
    #[test]
    fn an_engine_setting_changes_the_content_hash() {
        let plain = spec();
        let mut set = spec();
        set.engine.stability = Some(StabilitySpec {
            mode: Some("off".into()),
            ..StabilitySpec::default()
        });
        assert_ne!(
            plain.content_hash().expect("a"),
            set.content_hash().expect("b"),
            "engine.stability does not reach the content hash"
        );
    }

    /// A misspelled or foreign key inside a nested block is refused, not
    /// dropped.
    ///
    /// The regression test for the audit's worst finding: before the nested
    /// blocks carried `deny_unknown_fields`, every input below parsed cleanly
    /// and ran a *different* calculation — a triplet request ran as a singlet,
    /// a def2-TZVP request ran STO-3G, a functional typo ran plain Hartree–Fock
    /// — silently, hashed under a run id the caller trusted.
    #[test]
    fn an_unknown_key_inside_a_nested_block_is_refused() {
        for (label, json) in [
            (
                "a misspelled mol key",
                r#"{"mol":{"geom":"H 0 0 0\n","charg":1}}"#,
            ),
            (
                "a misspelled method key",
                r#"{"mol":{"geom":"H 0 0 0\n"},"method":{"functionl":"PBE"}}"#,
            ),
            (
                "a misspelled task key",
                r#"{"mol":{"geom":"H 0 0 0\n"},"task":{"porp":"energy"}}"#,
            ),
            (
                "a misspelled xc key",
                r#"{"mol":{"geom":"H 0 0 0\n"},
                    "method":{"xc":{"exact":0.2,"trems":[[0.8,"slater"]]}}}"#,
            ),
        ] {
            let error = JobSpec::from_json(json)
                .err()
                .unwrap_or_else(|| panic!("{label}: must be refused"));
            assert_eq!(error.code(), "INVALID_INPUT", "{label}");
        }
    }

    /// Qemica's own field names are accepted as aliases.
    ///
    /// The module header promises a rename-free mapping and names
    /// `multiplicity`; the field doc on `basis` claims alignment with
    /// `basis_set`. Both promises were false until these aliases existed, and
    /// the failure mode was the silent one above.
    #[test]
    fn qemica_field_names_are_accepted_as_aliases() {
        let j = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\n","multiplicity":3},
                "method":{"basis_set":"STO-3G"}}"#,
        )
        .expect("aliases must parse");
        assert_eq!(j.mol.mult, 3, "multiplicity did not reach mult");
        assert_eq!(j.method.basis, "STO-3G");

        // And an aliased document hashes identically to the canonical one,
        // because aliases exist only at deserialization.
        let canonical = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\n","mult":3},
                "method":{"basis":"STO-3G"}}"#,
        )
        .expect("canonical");
        assert_eq!(
            j.content_hash().expect("a"),
            canonical.content_hash().expect("b"),
            "the alias spelling forked the run id"
        );
    }

    #[test]
    fn json_round_trips() {
        let a = spec();
        let b = JobSpec::from_json(&a.to_json().expect("to_json")).expect("from_json");
        assert_eq!(a, b);
    }

    /// A GUI writes the minimum; every other field defaults. Defaults are part
    /// of the contract, so this pins them.
    #[test]
    fn minimal_json_gets_documented_defaults() {
        let j: JobSpec =
            serde_json::from_str(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"}}"#).expect("parse");
        assert_eq!(j.mol.charge, 0);
        assert_eq!(j.mol.mult, 1);
        assert_eq!(j.task.prop, "energy");
        assert_eq!(j.method.method, "HF");
        assert_eq!(j.method.basis, "STO-3G");
        assert!(j.task.target.is_none());
    }

    /// Additive schema evolution: an older reader must ignore fields it does not
    /// know rather than reject the document.
    #[test]
    fn unknown_fields_are_ignored() {
        let j: JobSpec =
            serde_json::from_str(r#"{"mol":{"geom":"H 0 0 0\n"},"future_field":{"nested":true}}"#)
                .expect("unknown fields must not break parsing");
        assert_eq!(j.mol.charge, 0);
    }

    #[test]
    fn identical_specs_hash_identically() {
        assert_eq!(
            spec().content_hash().expect("a"),
            spec().content_hash().expect("b")
        );
    }

    #[test]
    fn changing_the_basis_changes_the_hash() {
        let mut other = spec();
        other.method.basis = "def2-SVP".into();
        assert_ne!(
            spec().content_hash().expect("a"),
            other.content_hash().expect("b")
        );
    }
}
