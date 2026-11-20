//! Quantum embedding as a job: the `fragmentation` block.
//!
//! The methods are those of `qemicore_embed`, each a method module with its
//! own card: [`qemicore_embed::dmet`] (one-shot density-matrix embedding),
//! [`qemicore_embed::projection`] (projection-based wavefunction-in-DFT or
//! wavefunction-in-HF) and [`qemicore_embed::pipeline`] (fragment → active
//! space → quantum region). This file runs the low-level self-consistent
//! field they start from, hands its determinant and dense integrals to one
//! of them, and writes down what it returned. Nothing here computes an
//! embedding.
//!
//! The block is not `embedding`, which is electrostatic (external point
//! charges, `crate::environment`): this is quantum embedding, a part of the
//! molecule treated at a higher level inside the mean field of the rest.
//!
//! # Routes
//!
//! * `task.prop = "energy"`, `scheme = "dmet"`: [`dmet::run_with`] over
//!   `fragments`, which partition the molecule. `energy.total` is the DMET
//!   energy. With `self_consistent = true` it is [`sc_dmet::run_with`]
//!   instead (casci or mean-field solver; the density fit defaults to
//!   fragment elements, as the library's does); `bath_truncation` discards weak bath orbitals; `local_orbitals =
//!   "iao"` builds the fragments from intrinsic atomic orbitals against
//!   [`MinimalBasis::sto3g`], and says so in a warning. None of the three
//!   reaches the resource pipeline, which takes none of them, or projection
//!   embedding: there each is refused by name.
//!   With `bath_natural_orbital_threshold` a closed-shell one-shot job is
//!   instead the systematically improvable embedding of [`sie::run_with`]
//!   (`mp2`, `ccsd` or `ccsd(t)` solver, Löwdin orbitals): the bath grown
//!   by MP2 bath natural orbitals above the threshold ([`SIE_STATEMENT`]
//!   says what that does not establish).
//! * `task.prop = "energy"`, `scheme = "projection"`: [`projection::run`] on
//!   the subsystem `atoms`. `energy.total` is the energy at the level shift
//!   used; the first-order infinite-shift estimate is reported beside it.
//!   With `virtual_shells` it is [`projection::run_concentric`]: the
//!   correlated solver sees the subsystem's occupied orbitals and the first
//!   shells of a concentric localisation of its virtuals, and the result's
//!   `virtual_truncation` says what was retained.
//! * `task.prop = "resource"`: [`pipeline::run`] over `atoms` (one step) or
//!   the nested `sequence`, optionally cut to a `window`. The last step's
//!   region is the Hamiltonian the resource estimate is made for, by the
//!   same dense-`λ` qubitization model an ordinary `task.active_space`
//!   resource job uses, and the FCIDUMP `task.fcidump` writes. The heuristic
//!   `ε_embedding` of the pipeline, when there is one, is a term of the
//!   resource budget; when there is none the budget names it as omitted.
//!
//! # The reference
//!
//! The job's own low level: a closed-shell restricted Hartree–Fock
//! determinant (`method.method = "HF"` or `"RHF"`), or for projection
//! embedding a restricted Kohn–Sham one (`method.functional` or
//! `method.xc`), converged by `qemicore_scf::rhf::run_with` with the job's
//! resolved SCF settings and the integrals kept. Projection embedding is
//! handed the same exchange-correlation object, grid included, that the SCF
//! converged with, which is what its exactness rests on. DMET reads a
//! Hartree–Fock determinant only: its mean-field identity holds for no other.
//!
//! # Refusals
//!
//! A job that carries the block is refused, by name, for everything the
//! embedding does not implement: a cell, external charges, a solvent model,
//! an effective core potential, an X2C Hamiltonian, an open shell, a
//! basis-set ladder, a contract target, every property but the energy and
//! the resource estimate, every export but the resource job's FCIDUMP, and
//! every task, method or engine control it would otherwise drop. The check
//! is a list of what is allowed, not of what is not, so a control added to
//! the schema later is refused here until it is wired.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::job::{FragmentWindowSpec, FragmentationSpec, JobSpec};
use qemicore_common::schema::plan::{
    BasisNeed, CostEstimate, MemoryNeed, PLAN_SCHEMA, PlanDocument,
};
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{
    CalcResult, DmetFragmentInfo, DmetSpinInfo, FragmentDmetInfo, FragmentProjectionInfo,
    FragmentRegionInfo, FragmentSieInfo, FragmentStepInfo, FragmentVirtualTruncationInfo,
    FragmentWindowInfo, FragmentationInfo, PlanInfo, ResourceInfo, ScDmetInfo, ScDmetIterationInfo,
    SieFragmentInfo, Status,
};
use qemicore_common::{QError, Result};
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::CcsdSettings;
use qemicore_dft::contribution::XcContribution;
use qemicore_embed::dmet::{self, DmetSettings, Partitioning};
use qemicore_embed::fragment::{LocalOrbitals, MinimalBasis, ShellPartition};
use qemicore_embed::pipeline::{self, Embedding, PipelineSettings, QuantumRegion, Window};
use qemicore_embed::projection::{self, ConcentricSettings, HighLevel, ProjectionSettings};
use qemicore_embed::sc_dmet::{self, Fit, Potential, ScDmetSettings};
use qemicore_embed::sie::{self, SieSettings};
use qemicore_embed::udmet;
use qemicore_embed::{Reference, Solver, UnrestrictedReference, fragment};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_resource::budget::{ActiveSpaceComposition, BasisComposition, Projected};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::{rhf, uhf};
use serde_json::Value;

use crate::execute::{Exports, Flavour};

/// Raised when the job has no embedding-error term: what it rests on, or
/// why there is none, is in `fragmentation.embedding_error_basis`.
pub const WARNING: &str = "EMBEDDING_ERROR_UNESTIMATED";

/// The schemes, as the block spells them.
pub const SCHEMES: [&str; 2] = ["dmet", "projection"];

/// The solvers, as the block spells them, and the library's.
const SOLVERS: [(&str, Solver); 5] = [
    ("mean-field", Solver::MeanField),
    ("mp2", Solver::Mp2),
    ("casci", Solver::Casci),
    ("ccsd", Solver::Ccsd),
    ("ccsd(t)", Solver::CcsdT),
];

/// Raised when a DMET job's fragment orbitals are intrinsic atomic orbitals:
/// they are built against STO-3G, and above a minimal basis completed by
/// this code's own construction.
pub const IAO_WARNING: &str = "DMET_INTRINSIC_ORBITALS_STO3G";

/// Raised when a DMET job's fragment orbitals are meta-Löwdin orbitals: the
/// published construction's atomic-natural-orbital pre-orthogonalisation is
/// omitted (no ANO basis is vendored), and the core/valence/outer split is
/// read from the vendored STO-3G's shell counts.
pub const META_LOWDIN_WARNING: &str = "DMET_META_LOWDIN_NO_ANO";

/// The default bath threshold, [`DmetSettings::default`]'s.
const DEFAULT_BATH_THRESHOLD: f64 = 1e-6;

/// The largest bath truncation threshold [`dmet::run_with`] accepts.
const MAX_BATH_TRUNCATION: f64 = 0.1;

/// The default kernel threshold of a concentric localisation,
/// [`ConcentricSettings::default`]'s.
const DEFAULT_SHELL_THRESHOLD: f64 = 1e-10;

/// The largest kernel threshold [`projection::run_concentric`] accepts.
const MAX_SHELL_THRESHOLD: f64 = 1e-2;

/// What a systematically improvable embedding does not establish, as its
/// result and the capabilities document state it.
pub const SIE_STATEMENT: &str = "the partition of the (T) energy over fragments is this code's \
    own convention and was not verified against the published SIE+CCSD(T) work; no independent \
    SIE reference energy was reproduced — only the full-system limit (threshold 0) is held, \
    where the result is the solver's own on the molecule; the CCSD error is not monotone in \
    the threshold, so one threshold does not bound its own error; validated on tiny molecules \
    only";

/// What was measured of the two embedding options, as the capabilities
/// document states it.
pub const EMBEDDING_FINDINGS: &str = "concentric virtuals: one H2 of four with CCSD(T), 2.2e-4 \
    Eh from the untruncated embedding with one shell and 7e-7 Eh with two. Systematically \
    improvable embedding: H8/6-31G with CCSD, 6.9e-2 Eh from the full-system energy with the \
    DMET bath alone, 2.7e-3 Eh at threshold 1e-4, -4.6e-5 Eh at 1e-6 (the error changes \
    sign), 1e-14 Eh at 0";

/// The start of the refusal of a member the systematically improvable
/// embedding does not combine with.
const SIE_REFUSAL: &str =
    "the systematically improvable embedding (fragmentation.bath_natural_orbital_threshold) with";

/// The default potential convergence of self-consistent DMET,
/// [`ScDmetSettings::default`]'s, in Hartree.
const DEFAULT_POTENTIAL_CONVERGENCE: f64 = 1e-6;

/// The loosest potential convergence a job accepts, in Hartree: a looser
/// one would stop the loop on a potential that is still moving.
const MAX_POTENTIAL_CONVERGENCE: f64 = 1e-3;

/// The default number of cluster solves, [`ScDmetSettings::default`]'s.
const DEFAULT_SC_ITERATIONS: u32 = 40;

/// The most cluster solves a job may allow.
const MAX_SC_ITERATIONS: u32 = 1000;

/// The job's default density fit: fragment elements only, which measured
/// best of the two, as the library's own default now is.
const DEFAULT_FIT: Fit = Fit::Fragment;

/// The members only self-consistent DMET reads.
const SC_MEMBERS: [&str; 4] = [
    "correlation_potential",
    "potential_fit",
    "potential_convergence",
    "max_iterations",
];

/// The default level shift, [`ProjectionSettings::default`]'s, in Hartree.
const DEFAULT_LEVEL_SHIFT: f64 = 1e6;

/// The range [`projection::run`] accepts for the level shift, in Hartree.
const LEVEL_SHIFT_RANGE: (f64, f64) = (1e2, 1e8);

/// What the resource budget says about active-space truncation when the
/// region is handed on whole.
const REGION_COMPLETE: &str = "active-space truncation — none inside the embedded region: every \
     orbital of the region is active. What the region leaves out of the molecule is the \
     embedding error, which this budget carries as its own term or names as omitted";

/// What the resource budget says about the basis set of an embedded region.
const BASIS_OMITTED: &str = "basis-set incompleteness — not estimated: the embedded region is \
     built in one basis set, and a basis-set ladder is refused with fragmentation";

/// What the resource budget says when the pipeline has no embedding term.
const EMBEDDING_OMITTED: &str = "embedding — not estimated for this region; \
     fragmentation.embedding_error_basis says why, and an enlargement sequence \
     (fragmentation.sequence) in a Hartree-Fock environment with a correlated solver measures \
     a heuristic term";

/// Task controls a fragmentation job reads, beside `prop`.
const TASK_ALLOWED: [&str; 3] = ["prop", "intent", "experiment"];

/// Method controls a fragmentation job reads.
const METHOD_ALLOWED: [&str; 4] = ["method", "basis", "functional", "xc"];

/// Engine controls a fragmentation job reads: the low-level SCF's and its
/// grid's. `fock` is admitted for `"dense"` only.
const ENGINE_ALLOWED: [&str; 10] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "second_order",
    "stability",
    "grid",
    "fock",
];

/// Whether the job carries the block.
#[must_use]
pub fn requested(spec: &JobSpec) -> bool {
    spec.fragmentation.is_some()
}

/// The two embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scheme {
    Dmet,
    Projection,
}

impl Scheme {
    fn name(self) -> &'static str {
        match self {
            Self::Dmet => "dmet",
            Self::Projection => "projection",
        }
    }
}

/// What the atoms of the block say, zero-based and sorted.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Region {
    /// A DMET energy's partition.
    Partition(Vec<Vec<usize>>),
    /// A projection energy's subsystem.
    Subsystem(Vec<usize>),
    /// A resource estimate's enlargement sequence; one step for `atoms`.
    Sequence {
        steps: Vec<Vec<usize>>,
        from_atoms: bool,
    },
}

/// The fragment orbitals of a DMET energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Orbitals {
    Lowdin,
    Intrinsic,
    MetaLowdin,
}

impl Orbitals {
    /// The block's spelling, `None` for the default.
    fn canonical(self) -> Option<&'static str> {
        match self {
            Self::Lowdin => None,
            Self::Intrinsic => Some("iao"),
            Self::MetaLowdin => Some("meta_lowdin"),
        }
    }
}

/// The self-consistency of a DMET energy, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SelfConsistency {
    potential: Potential,
    fit: Fit,
    convergence: f64,
    max_iterations: u32,
}

fn potential_name(potential: Potential) -> &'static str {
    match potential {
        Potential::Full => "full",
        Potential::Diagonal => "diagonal",
    }
}

fn fit_name(fit: Fit) -> &'static str {
    match fit {
        Fit::Fragment => "fragment",
        Fit::FragmentAndBath => "fragment+bath",
    }
}

/// The block, resolved.
#[derive(Debug, Clone, PartialEq)]
struct Request {
    scheme: Scheme,
    solver: Solver,
    region: Region,
    bath_threshold: f64,
    level_shift: f64,
    window: Option<Window>,
    atoms: usize,
    bath_truncation: f64,
    orbitals: Orbitals,
    self_consistent: Option<SelfConsistency>,
    /// The concentric localisation of a projection energy's virtuals.
    concentric: Option<ConcentricSettings>,
    /// The bath natural orbital threshold of a systematically improvable
    /// embedding.
    sie: Option<f64>,
}

impl Request {
    /// The block as the canonical document carries it: every default the
    /// scheme reads spelled out, every atom set sorted, numbered from one.
    ///
    /// The members added with self-consistent DMET, bath truncation and
    /// intrinsic orbitals are the exception, because the defaults above are
    /// written in and a one-shot job named its identity before they existed:
    /// `bath_truncation` is written only when it is not zero,
    /// `local_orbitals` only when it is not `"lowdin"`, and `self_consistent` with
    /// its four settings (all spelled out) only when it is `true`. Likewise
    /// `virtual_shells` with its threshold and
    /// `bath_natural_orbital_threshold`: each only when the job gave it.
    fn canonical_block(&self) -> FragmentationSpec {
        let one_based = |set: &[usize]| -> Vec<u32> {
            set.iter()
                .map(|&a| u32::try_from(a + 1).unwrap_or(u32::MAX))
                .collect()
        };
        let (fragments, atoms, sequence) = match &self.region {
            Region::Partition(sets) => (
                Some(sets.iter().map(|s| one_based(s)).collect()),
                None,
                None,
            ),
            Region::Subsystem(set) => (None, Some(one_based(set)), None),
            Region::Sequence { steps, from_atoms } => {
                if *from_atoms {
                    (None, Some(one_based(&steps[0])), None)
                } else {
                    (
                        None,
                        None,
                        Some(steps.iter().map(|s| one_based(s)).collect()),
                    )
                }
            }
        };
        FragmentationSpec {
            scheme: self.scheme.name().to_owned(),
            fragments,
            atoms,
            sequence,
            solver: Some(solver_name(self.solver).to_owned()),
            bath_threshold: (self.scheme == Scheme::Dmet).then_some(self.bath_threshold),
            level_shift: (self.scheme == Scheme::Projection).then_some(self.level_shift),
            window: self.window.map(|w| FragmentWindowSpec {
                electrons: u32::try_from(w.electrons).unwrap_or(u32::MAX),
                orbitals: u32::try_from(w.orbitals).unwrap_or(u32::MAX),
            }),
            self_consistent: self.self_consistent.map(|_| true),
            correlation_potential: self
                .self_consistent
                .map(|sc| potential_name(sc.potential).to_owned()),
            potential_fit: self.self_consistent.map(|sc| fit_name(sc.fit).to_owned()),
            potential_convergence: self.self_consistent.map(|sc| sc.convergence),
            max_iterations: self.self_consistent.map(|sc| sc.max_iterations),
            bath_truncation: (self.bath_truncation != 0.0).then_some(self.bath_truncation),
            local_orbitals: self.orbitals.canonical().map(str::to_owned),
            virtual_shells: self
                .concentric
                .map(|c| u32::try_from(c.shells).unwrap_or(u32::MAX)),
            virtual_shell_threshold: self.concentric.map(|c| c.threshold),
            bath_natural_orbital_threshold: self.sie,
        }
    }

    fn resource(&self) -> bool {
        matches!(self.region, Region::Sequence { .. })
    }
}

fn solver_name(solver: Solver) -> &'static str {
    SOLVERS
        .iter()
        .find(|(_, s)| *s == solver)
        .map_or("casci", |(name, _)| name)
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("fragmentation.{field}"),
        message,
    }
}

// ───────────────────────────── the door ─────────────────────────────

/// How a door refusal is undone.
#[derive(Debug, Clone)]
enum Fix {
    /// Remove the member at this pointer.
    Remove(Vec<String>),
    /// Replace the member at this pointer.
    Replace(&'static str, &'static str),
    /// No patch: a choice the engine has no number to make.
    Alternative(&'static str, &'static str),
}

/// A door refusal and its way through.
struct Refusal {
    error: QError,
    fix: Fix,
}

fn refusal(what: String, hint: &str, fix: Fix) -> Refusal {
    Refusal {
        error: QError::Unsupported {
            what,
            hint: Some(hint.to_owned()),
        },
        fix,
    }
}

/// A member a document carries: not null, false, empty or zero-length.
fn present(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        _ => true,
    }
}

/// What a top-level member is, in a refusal.
fn top_level_reason(key: &str) -> (&'static str, &'static str) {
    match key {
        "cell" => (
            "a periodic cell",
            "the embeddings take a molecule's closed-shell determinant and dense integrals; \
             periodic DMET of a lattice model is the `embed` verb",
        ),
        "embedding" => (
            "external point charges (the electrostatic `embedding` block)",
            "a quantum embedding in a point-charge environment is not implemented: the \
             low-level Hamiltonian the embeddings read is the molecule's own",
        ),
        "answer" => (
            "an answer job's thermochemistry",
            "an answer job reads supplied numbers and runs no molecule",
        ),
        "product" => (
            "a reaction-path product",
            "a reaction path is task.prop = \"neb\", which has no embedded energy",
        ),
        _ => (
            "free-form engine parameters",
            "nothing reads `params`; settings that change the number go in `engine`",
        ),
    }
}

/// What a task member is, in a refusal, and why it is not offered.
fn task_reason(key: &str) -> &'static str {
    match key {
        "active_space" => {
            "the embedded region is the active space; cut it further with \
             fragmentation.window on a resource job"
        }
        "target" | "budget" => {
            "the accuracy contract selects a level of theory, and an embedded energy is not \
             one of its rungs"
        }
        "cubes" | "molden" | "fchk" | "operators" => {
            "the only export of an embedded job is the FCIDUMP of a resource job's region \
             (task.fcidump)"
        }
        "fcidump" => {
            "an FCIDUMP of the embedded region is written by task.prop = \"resource\"; an \
             energy job's DMET clusters are several Hamiltonians, not one"
        }
        "precision" => "a phase-estimation precision belongs to task.prop = \"resource\"",
        "counterpoise" => "a counterpoise correction of an embedded energy is not implemented",
        _ => {
            "an embedded job computes its energy or its region's resource estimate and nothing else"
        }
    }
}

/// What a method member is, in a refusal.
fn method_reason(key: &str) -> (&'static str, &'static str) {
    match key {
        "ecp" => (
            "an effective core potential",
            "the embeddings read an all-electron Hamiltonian",
        ),
        "nuclei" => (
            "an explicit nuclear model (the X2C route)",
            "the embeddings read the non-relativistic point-nucleus Hamiltonian",
        ),
        "solvent" | "dielectric" | "cavity" => (
            "a solvent model",
            "a quantum embedding in a continuum is not implemented: the low-level \
             Hamiltonian the embeddings read is the molecule's own",
        ),
        _ => (
            "a method control the embeddings do not read",
            "the high level of an embedded job is fragmentation.solver; method names the low \
             level only, by method.method, method.basis and method.functional or method.xc",
        ),
    }
}

/// What a method name is, in a refusal.
fn method_name_reason(spec: &JobSpec) -> (String, &'static str) {
    let name = spec.method.method.to_ascii_uppercase();
    if crate::x2c::requested(spec) {
        (
            format!("{name:?}, an X2C Hamiltonian"),
            "the embeddings read the non-relativistic all-electron Hamiltonian",
        )
    } else if crate::ecp::requested(spec) {
        (
            format!("{name:?}, an effective-core-potential Hamiltonian"),
            "the embeddings read an all-electron Hamiltonian",
        )
    } else if matches!(name.as_str(), "UHF" | "ROHF") && spec.mol.mult == 1 {
        (
            format!("{name:?}, an open-shell reference for a closed shell"),
            "a closed shell is embedded from its restricted determinant: method.method = \
             \"HF\" or \"RHF\"",
        )
    } else if matches!(name.as_str(), "RHF" | "ROHF") {
        (
            format!(
                "{name:?} for an open shell (multiplicity {})",
                spec.mol.mult
            ),
            "unrestricted DMET embeds the UHF determinant, whose α and β baths are built \
             separately: method.method = \"HF\" or \"UHF\"; ROHF is not embedded",
        )
    } else {
        (
            format!("{name:?}"),
            "method.method names the low level, \"HF\" or \"RHF\"; the high level is \
             fragmentation.solver",
        )
    }
}

/// The members of one block of the document that it carries and `allowed`
/// does not admit, in document order.
fn outside(block: &Value, allowed: impl Fn(&str, &Value) -> bool) -> Vec<String> {
    block
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, value)| present(value) && !allowed(key, value))
        .map(|(key, _)| key.clone())
        .collect()
}

/// JSON pointers to `keys` of the block `name`.
fn pointers(name: &str, keys: &[String]) -> Vec<String> {
    keys.iter().map(|key| format!("/{name}/{key}")).collect()
}

/// The first refusal of the request's shape, outside the block's own
/// members, or `None`.
#[allow(
    clippy::too_many_lines,
    reason = "one allow-list per block of the document, in the order it is read"
)]
fn door(spec: &JobSpec) -> Result<Option<Refusal>> {
    let document = serde_json::to_value(spec).map_err(|e| QError::Internal {
        location: "fragmentation::door".into(),
        message: e.to_string(),
    })?;
    for key in ["cell", "embedding", "answer", "product", "params"] {
        if present(&document[key]) {
            let (what, hint) = top_level_reason(key);
            return Ok(Some(refusal(
                format!("fragmentation with {what} ({key})"),
                hint,
                Fix::Remove(vec![format!("/{key}")]),
            )));
        }
    }
    let open_dmet_energy = spec
        .fragmentation
        .as_ref()
        .is_some_and(|block| block.scheme.eq_ignore_ascii_case("dmet"))
        && spec.task.prop == "energy";
    if spec.mol.mult != 1 && !open_dmet_energy {
        return Ok(Some(refusal(
            format!(
                "fragmentation of an open shell (multiplicity {}) outside a one-shot DMET energy",
                spec.mol.mult
            ),
            "an open shell is embedded by one-shot unrestricted DMET only (task.prop = \
             \"energy\", scheme = \"dmet\"); spin-resolved projection embedding and the \
             resource pipeline's region are not implemented",
            Fix::Alternative(
                "a one-shot DMET energy, a closed-shell molecule, or the job without \
                 fragmentation",
                "projection embedding and the resource pipeline take a closed-shell restricted \
                 determinant; an open shell runs there as an ordinary UHF, ROHF or open-shell \
                 coupled-cluster job",
            ),
        )));
    }
    let name = spec.method.method.to_ascii_uppercase();
    let admitted = if spec.mol.mult == 1 {
        matches!(name.as_str(), "HF" | "RHF")
    } else {
        matches!(name.as_str(), "HF" | "UHF")
    };
    if !admitted {
        let (what, hint) = method_name_reason(spec);
        return Ok(Some(refusal(
            format!("fragmentation with method.method = {what}"),
            hint,
            Fix::Replace("/method/method", "RHF"),
        )));
    }
    let offenders = outside(&document["method"], |key, _| METHOD_ALLOWED.contains(&key));
    if let Some(key) = offenders.first() {
        let (what, hint) = method_reason(key);
        return Ok(Some(refusal(
            format!("fragmentation with {what} (method.{key})"),
            hint,
            Fix::Remove(pointers("method", &offenders)),
        )));
    }
    if qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some() {
        return Ok(Some(refusal(
            format!(
                "fragmentation with a basis-set ladder (method.basis = {:?})",
                spec.method.basis
            ),
            "an embedding runs in one basis set; extrapolating embedded energies over a \
             ladder is not implemented",
            Fix::Alternative(
                "one basis set in method.basis",
                "the embedded energy or region in that basis; run one job per basis set to \
                 compare them",
            ),
        )));
    }
    let prop = spec.task.prop.as_str();
    if !matches!(prop, "energy" | "resource") {
        return Ok(Some(refusal(
            format!("fragmentation with task.prop = {prop:?}"),
            "an embedded job computes an energy or a resource estimate; gradients, \
             geometry optimizations, frequencies, response properties and excited states of \
             an embedded energy are not implemented",
            Fix::Replace("/task/prop", "energy"),
        )));
    }
    let resource = prop == "resource";
    let offenders = outside(&document["task"], |key, _| {
        TASK_ALLOWED.contains(&key) || (resource && matches!(key, "precision" | "fcidump"))
    });
    if let Some(key) = offenders.first() {
        return Ok(Some(refusal(
            format!("fragmentation with task.{key}"),
            task_reason(key),
            Fix::Remove(pointers("task", &offenders)),
        )));
    }
    let offenders = outside(&document["engine"], |key, value| {
        ENGINE_ALLOWED.contains(&key)
            && (key != "fock"
                || value
                    .as_str()
                    .is_some_and(|f| f.eq_ignore_ascii_case("dense")))
    });
    if let Some(key) = offenders.first() {
        return Ok(Some(refusal(
            format!("fragmentation with engine.{key}"),
            "the embeddings read the dense four-index integrals of one closed-shell SCF; \
             only that SCF's convergence, guess, stability and grid controls, and \
             engine.fock = \"dense\", are read",
            Fix::Remove(pointers("engine", &offenders)),
        )));
    }
    Ok(None)
}

/// Atom numbers from one, as zero-based indices, sorted, each set refused
/// if empty, repeated or out of range.
fn atom_set(field: &str, set: &[u32], atoms: usize) -> Result<Vec<usize>> {
    if set.is_empty() {
        return Err(invalid(field, "an atom set is empty".into()));
    }
    let mut out = Vec::with_capacity(set.len());
    for &number in set {
        let index = usize::try_from(number).unwrap_or(usize::MAX);
        if index == 0 {
            return Err(invalid(field, "atoms are numbered from one".into()));
        }
        if index > atoms {
            return Err(invalid(
                field,
                format!("atom {number} does not exist: the molecule has {atoms}"),
            ));
        }
        if out.contains(&(index - 1)) {
            return Err(invalid(field, format!("atom {number} is named twice")));
        }
        out.push(index - 1);
    }
    out.sort_unstable();
    Ok(out)
}

fn parse_solver(block: &FragmentationSpec, default: Solver) -> Result<Solver> {
    let Some(name) = block.solver.as_deref() else {
        return Ok(default);
    };
    SOLVERS
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
        .map(|(_, solver)| *solver)
        .ok_or_else(|| {
            let hint = if name.eq_ignore_ascii_case("fci") {
                "; exact diagonalisation in the embedded space is named casci"
            } else {
                ""
            };
            invalid(
                "solver",
                format!(
                    "expected one of {}; got {name:?}{hint}",
                    SOLVERS.map(|(s, _)| s).join(", ")
                ),
            )
        })
}

/// A member the route does not read, refused by name.
fn refuse_member(present: bool, member: &str, route: &str) -> Result<()> {
    if present {
        return Err(invalid(
            member,
            format!("{route} does not read fragmentation.{member}; drop it"),
        ));
    }
    Ok(())
}

/// Resolve the block against a molecule of `atoms` atoms.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per member and route, in the order the block is read"
)]
fn request(spec: &JobSpec, atoms: usize) -> Result<Request> {
    let block = spec
        .fragmentation
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "fragmentation::request".into(),
            message: "a request without the block".into(),
        })?;
    let scheme = match block.scheme.to_ascii_lowercase().as_str() {
        "dmet" => Scheme::Dmet,
        "projection" => Scheme::Projection,
        other => {
            return Err(invalid(
                "scheme",
                format!("expected \"dmet\" or \"projection\"; got {other:?}"),
            ));
        }
    };
    let kohn_sham = !spec.method.functional.is_empty() || spec.method.xc.is_some();
    if scheme == Scheme::Dmet && kohn_sham {
        return Err(QError::Unsupported {
            what: "DMET on a Kohn-Sham reference (method.functional or method.xc)".into(),
            hint: Some(
                "the bath and the interacting cluster Hamiltonian are built from a \
                 Hartree-Fock determinant, whose energy the mean-field solver must reproduce; \
                 a Kohn-Sham low level is offered for scheme = \"projection\""
                    .into(),
            ),
        });
    }
    let resource = spec.task.prop == "resource";
    refuse_member(
        scheme != Scheme::Dmet && block.bath_threshold.is_some(),
        "bath_threshold",
        "projection embedding",
    )?;
    refuse_member(
        scheme != Scheme::Projection && block.level_shift.is_some(),
        "level_shift",
        "DMET",
    )?;
    let bath_threshold = block.bath_threshold.unwrap_or(DEFAULT_BATH_THRESHOLD);
    if !(bath_threshold.is_finite() && bath_threshold > 0.0 && bath_threshold <= 0.1) {
        return Err(invalid(
            "bath_threshold",
            format!("the bath threshold must lie in (0, 0.1]; got {bath_threshold:e}"),
        ));
    }
    let level_shift = block.level_shift.unwrap_or(DEFAULT_LEVEL_SHIFT);
    let (low, high) = LEVEL_SHIFT_RANGE;
    if !(level_shift.is_finite() && (low..=high).contains(&level_shift)) {
        return Err(invalid(
            "level_shift",
            format!("the level shift must lie in [{low:e}, {high:e}] Eh; got {level_shift:e}"),
        ));
    }
    let extensions = dmet_extensions(block, scheme, resource)?;
    let concentric = concentric_controls(block, scheme, resource)?;
    let sie = sie_threshold(spec, block, scheme, resource, &extensions)?;
    let (region, solver, window) = if resource {
        refuse_member(
            block.fragments.is_some(),
            "fragments",
            "a resource estimate (one region: atoms, or the nested sequence)",
        )?;
        let steps = match (&block.atoms, &block.sequence) {
            (Some(set), None) => vec![atom_set("atoms", set, atoms)?],
            (None, Some(sets)) => {
                if sets.is_empty() {
                    return Err(invalid("sequence", "no atom set was given".into()));
                }
                let mut steps: Vec<Vec<usize>> = Vec::with_capacity(sets.len());
                for (index, set) in sets.iter().enumerate() {
                    let step = atom_set(&format!("sequence[{index}]"), set, atoms)?;
                    if let Some(previous) = steps.last()
                        && !(previous.len() < step.len()
                            && previous.iter().all(|a| step.contains(a)))
                    {
                        return Err(invalid(
                            "sequence",
                            format!(
                                "step {index} does not enlarge step {}: each atom set must \
                                 strictly contain the last",
                                index - 1
                            ),
                        ));
                    }
                    steps.push(step);
                }
                steps
            }
            (Some(_), Some(_)) => {
                return Err(invalid(
                    "atoms",
                    "give the region as atoms or as the last step of sequence, not both".into(),
                ));
            }
            (None, None) => {
                return Err(invalid(
                    "atoms",
                    "a resource estimate needs its region: atoms, or a nested sequence".into(),
                ));
            }
        };
        let window = match block.window {
            None => None,
            Some(w) => {
                let (electrons, orbitals) = (w.electrons as usize, w.orbitals as usize);
                if electrons == 0 || electrons % 2 != 0 || orbitals == 0 || electrons > 2 * orbitals
                {
                    return Err(invalid(
                        "window",
                        format!(
                            "a window holds an even, positive number of electrons in at least \
                             half as many orbitals; got {electrons} in {orbitals}"
                        ),
                    ));
                }
                Some(Window {
                    electrons,
                    orbitals,
                })
            }
        };
        let from_atoms = block.atoms.is_some();
        (
            Region::Sequence { steps, from_atoms },
            parse_solver(block, Solver::Mp2)?,
            window,
        )
    } else {
        refuse_member(block.sequence.is_some(), "sequence", "an energy job")?;
        refuse_member(block.window.is_some(), "window", "an energy job")?;
        match scheme {
            Scheme::Dmet => {
                refuse_member(
                    block.atoms.is_some(),
                    "atoms",
                    "a DMET energy (a partition of the molecule: fragments)",
                )?;
                let sets = block.fragments.as_ref().ok_or_else(|| {
                    invalid(
                        "fragments",
                        "a DMET energy needs fragments that partition the molecule".into(),
                    )
                })?;
                if sets.is_empty() {
                    return Err(invalid("fragments", "no fragment was given".into()));
                }
                let mut seen = vec![false; atoms];
                let mut partition = Vec::with_capacity(sets.len());
                for (index, set) in sets.iter().enumerate() {
                    let fragment = atom_set(&format!("fragments[{index}]"), set, atoms)?;
                    for &a in &fragment {
                        if seen[a] {
                            return Err(invalid(
                                "fragments",
                                format!("atom {} is in more than one fragment", a + 1),
                            ));
                        }
                        seen[a] = true;
                    }
                    partition.push(fragment);
                }
                let missing: Vec<usize> = (0..atoms).filter(|&a| !seen[a]).map(|a| a + 1).collect();
                if !missing.is_empty() {
                    return Err(invalid(
                        "fragments",
                        format!(
                            "the fragments do not partition the molecule: atoms {missing:?} are \
                             in none, and the DMET energy is a sum over a complete partition. \
                             For one region in its environment, use task.prop = \"resource\""
                        ),
                    ));
                }
                // The systematically improvable embedding assembles its
                // energy from MP2 or coupled-cluster amplitudes: its own
                // solvers, with the library's default.
                if sie.is_some() {
                    let solver = parse_solver(block, Solver::Ccsd)?;
                    if matches!(solver, Solver::MeanField | Solver::Casci) {
                        return Err(QError::Unsupported {
                            what: format!("{SIE_REFUSAL} the {} solver", solver.name()),
                            hint: Some(
                                "its energy is assembled from MP2 or coupled-cluster \
                                 amplitudes with one occupied index projected onto the \
                                 fragment: the solvers are mp2, ccsd (the default) and \
                                 ccsd(t). The mean-field and casci solvers are those of \
                                 one-shot DMET: drop \
                                 fragmentation.bath_natural_orbital_threshold"
                                    .into(),
                            ),
                        });
                    }
                    return Ok(Request {
                        scheme,
                        solver,
                        region: Region::Partition(partition),
                        bath_threshold,
                        level_shift,
                        window: None,
                        atoms,
                        bath_truncation: extensions.bath_truncation,
                        orbitals: extensions.orbitals,
                        self_consistent: None,
                        concentric: None,
                        sie,
                    });
                }
                let solver = parse_solver(block, Solver::Casci)?;
                if extensions.self_consistent.is_some()
                    && matches!(solver, Solver::Ccsd | Solver::CcsdT | Solver::Mp2)
                {
                    return Err(QError::Unsupported {
                        what: format!("{SC_SOLVER_REFUSAL} {} solver", solver.name()),
                        hint: Some(
                            "the correlation potential is fitted to the clusters' one-particle \
                             densities: coupled cluster without the lambda equations has none, \
                             and MP2 and (T) are not DMET solvers; use casci or mean-field, or \
                             one-shot DMET with ccsd"
                                .into(),
                        ),
                    });
                }
                if matches!(solver, Solver::Mp2 | Solver::CcsdT) {
                    return Err(QError::Unsupported {
                        what: format!("DMET with the {} solver", solver.name()),
                        hint: Some(
                            "the (T) energy is not available per occupied orbital, and MP2 on \
                             a cluster is not a DMET solver the library validates; use \
                             mean-field, casci or ccsd"
                                .into(),
                        ),
                    });
                }
                (Region::Partition(partition), solver, None)
            }
            Scheme::Projection => {
                refuse_member(
                    block.fragments.is_some(),
                    "fragments",
                    "projection embedding (one subsystem: atoms)",
                )?;
                let set = block.atoms.as_ref().ok_or_else(|| {
                    invalid(
                        "atoms",
                        "projection embedding needs its subsystem's atoms".into(),
                    )
                })?;
                let solver = parse_solver(block, Solver::CcsdT)?;
                if concentric.is_some() && solver == Solver::MeanField {
                    return Err(QError::Unsupported {
                        what: "a truncated virtual space (fragmentation.virtual_shells) with \
                               the mean-field solver"
                            .into(),
                        hint: Some(
                            "the concentric localisation chooses the virtual orbitals a \
                             correlated solver sees, and a mean-field high level uses none: \
                             name mp2, casci, ccsd or ccsd(t), or drop \
                             fragmentation.virtual_shells"
                                .into(),
                        ),
                    });
                }
                (
                    Region::Subsystem(atom_set("atoms", set, atoms)?),
                    solver,
                    None,
                )
            }
        }
    };
    if spec.mol.mult != 1 {
        open_shell_refusals(&extensions, solver)?;
    }
    Ok(Request {
        scheme,
        solver,
        region,
        bath_threshold,
        level_shift,
        window,
        atoms,
        bath_truncation: extensions.bath_truncation,
        orbitals: extensions.orbitals,
        self_consistent: extensions.self_consistent,
        concentric,
        sie: None,
    })
}

/// The concentric localisation a projection energy asks for, resolved
/// against the library's default threshold; `None` without
/// `virtual_shells`. Refused by name on every other route.
fn concentric_controls(
    block: &FragmentationSpec,
    scheme: Scheme,
    resource: bool,
) -> Result<Option<ConcentricSettings>> {
    let route = if resource {
        Some(
            "a resource estimate (the pipeline builds its region from every virtual orbital \
             and cuts it with fragmentation.window)",
        )
    } else if scheme == Scheme::Dmet {
        Some("DMET (a cluster is its fragment and bath orbitals: there is no virtual space to cut)")
    } else {
        None
    };
    if let Some(route) = route {
        refuse_member(block.virtual_shells.is_some(), "virtual_shells", route)?;
        refuse_member(
            block.virtual_shell_threshold.is_some(),
            "virtual_shell_threshold",
            route,
        )?;
        return Ok(None);
    }
    let Some(shells) = block.virtual_shells else {
        refuse_member(
            block.virtual_shell_threshold.is_some(),
            "virtual_shell_threshold",
            "projection embedding without fragmentation.virtual_shells (the full virtual space)",
        )?;
        return Ok(None);
    };
    if shells == 0 {
        return Err(invalid(
            "virtual_shells",
            "at least one shell is kept: 1 is the projection shell alone, 2 adds one \
             Fock-coupled shell; drop the member for the full virtual space"
                .into(),
        ));
    }
    let threshold = block
        .virtual_shell_threshold
        .unwrap_or(DEFAULT_SHELL_THRESHOLD);
    if !(threshold.is_finite() && threshold > 0.0 && threshold <= MAX_SHELL_THRESHOLD) {
        return Err(invalid(
            "virtual_shell_threshold",
            format!(
                "the kernel threshold of the concentric localisation must lie in (0, \
                 {MAX_SHELL_THRESHOLD:e}]; got {threshold:e}"
            ),
        ));
    }
    Ok(Some(ConcentricSettings {
        shells: shells as usize,
        threshold,
    }))
}

/// The bath natural orbital threshold of a systematically improvable
/// embedding, when the job asks for one: the positive list of what it runs
/// with — a closed-shell one-shot DMET energy with an untruncated bath in
/// Löwdin orbitals.
fn sie_threshold(
    spec: &JobSpec,
    block: &FragmentationSpec,
    scheme: Scheme,
    resource: bool,
    extensions: &Extensions,
) -> Result<Option<f64>> {
    const HINT: &str = "it is offered for a closed-shell one-shot DMET energy (task.prop = \
        \"energy\", scheme = \"dmet\", fragments) with an untruncated Schmidt bath in Löwdin \
        orbitals and the mp2, ccsd or ccsd(t) solver, which is what its validation covers. \
        Drop fragmentation.bath_natural_orbital_threshold, or the member it is refused with";
    let Some(given) = block.bath_natural_orbital_threshold else {
        return Ok(None);
    };
    let refused = if resource {
        Some("a resource estimate (task.prop = \"resource\")".to_owned())
    } else if scheme == Scheme::Projection {
        Some("projection embedding (scheme = \"projection\")".to_owned())
    } else if extensions.self_consistent.is_some() {
        Some("self-consistent DMET (fragmentation.self_consistent = true)".to_owned())
    } else if extensions.bath_truncation != 0.0 {
        Some("bath truncation (fragmentation.bath_truncation)".to_owned())
    } else if extensions.orbitals != Orbitals::Lowdin {
        Some(format!(
            "fragmentation.local_orbitals = {:?}",
            extensions.orbitals.canonical().unwrap_or("lowdin")
        ))
    } else if spec.mol.mult != 1 {
        Some(format!(
            "an open shell (multiplicity {}: unrestricted DMET)",
            spec.mol.mult
        ))
    } else {
        None
    };
    if let Some(member) = refused {
        return Err(QError::Unsupported {
            what: format!("{SIE_REFUSAL} {member}"),
            hint: Some(HINT.into()),
        });
    }
    if !(given.is_finite() && (0.0..=1.0).contains(&given)) {
        return Err(invalid(
            "bath_natural_orbital_threshold",
            format!(
                "the bath natural orbital threshold is a spin-summed occupation in [0, 1] (0 \
                 keeps the whole environment); got {given:e}"
            ),
        ));
    }
    // −0 is zero: one job, one identity.
    Ok(Some(given.abs()))
}

/// The start of the refusal of a member an unrestricted DMET energy does not
/// read.
const OPEN_SHELL_REFUSAL: &str = "unrestricted DMET of an open shell with";

/// Refuse, by name, what one-shot unrestricted DMET does not implement:
/// self-consistency, bath truncation, intrinsic orbitals and the
/// perturbative solvers.
fn open_shell_refusals(extensions: &Extensions, solver: Solver) -> Result<()> {
    let refused = if extensions.self_consistent.is_some() {
        Some("fragmentation.self_consistent = true")
    } else if extensions.bath_truncation != 0.0 {
        Some("fragmentation.bath_truncation")
    } else if extensions.orbitals == Orbitals::Intrinsic {
        Some("fragmentation.local_orbitals = \"iao\"")
    } else if !matches!(solver, Solver::MeanField | Solver::Casci | Solver::Ccsd) {
        Some("a solver other than mean-field, casci or ccsd")
    } else {
        None
    };
    match refused {
        Some(member) => Err(QError::Unsupported {
            what: format!("{OPEN_SHELL_REFUSAL} {member}"),
            hint: Some(
                "an open shell is embedded by one-shot unrestricted DMET with a separate \
                 Schmidt bath per spin, in Löwdin or meta-Löwdin orbitals, with the \
                 mean-field, casci or ccsd solver; correlation-potential fitting, bath \
                 truncation and intrinsic orbitals are implemented for closed shells only"
                    .into(),
            ),
        }),
        None => Ok(()),
    }
}

/// The start of the refusal of a self-consistent DMET solver.
const SC_SOLVER_REFUSAL: &str = "self-consistent DMET (fragmentation.self_consistent) with the";

/// The start of the refusal of self-consistency outside a DMET energy.
const SC_ROUTE_REFUSAL: &str = "fragmentation.self_consistent on";

/// The start of the refusal of a DMET-energy member on a resource job.
const RESOURCE_MEMBER_REFUSAL: &str = "the resource pipeline's DMET region with";

/// What a DMET energy reads beyond one-shot DMET in Löwdin orbitals.
struct Extensions {
    bath_truncation: f64,
    orbitals: Orbitals,
    self_consistent: Option<SelfConsistency>,
}

/// Resolve the self-consistency, the bath truncation and the fragment
/// orbitals, refusing each by name where the route does not read it.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per member and route, in the order the block is read"
)]
fn dmet_extensions(
    block: &FragmentationSpec,
    scheme: Scheme,
    resource: bool,
) -> Result<Extensions> {
    let sc = block.self_consistent.unwrap_or(false);
    let sc_members = [
        block.correlation_potential.is_some(),
        block.potential_fit.is_some(),
        block.potential_convergence.is_some(),
        block.max_iterations.is_some(),
    ];
    if sc && (scheme == Scheme::Projection || resource) {
        let route = if resource {
            "a resource estimate (task.prop = \"resource\")"
        } else {
            "projection embedding (scheme = \"projection\")"
        };
        return Err(QError::Unsupported {
            what: format!("{SC_ROUTE_REFUSAL} {route}"),
            hint: Some(
                "self-consistent DMET is implemented for a DMET energy only: \
                 task.prop = \"energy\" with scheme = \"dmet\" and fragments; the resource \
                 pipeline builds its region from the one-shot bath"
                    .into(),
            ),
        });
    }
    if !sc {
        let route = if scheme == Scheme::Projection {
            "projection embedding"
        } else if resource {
            "a resource estimate"
        } else {
            "one-shot DMET (fragmentation.self_consistent absent or false)"
        };
        for (member, given) in SC_MEMBERS.iter().zip(sc_members) {
            refuse_member(given, member, route)?;
        }
    }
    let local = block.local_orbitals.is_some();
    let truncation = block.bath_truncation.is_some();
    refuse_member(
        scheme == Scheme::Projection && truncation,
        "bath_truncation",
        "projection embedding",
    )?;
    refuse_member(
        scheme == Scheme::Projection && local,
        "local_orbitals",
        "projection embedding",
    )?;
    if resource && (truncation || local) {
        let member = if truncation {
            "fragmentation.bath_truncation"
        } else {
            "fragmentation.local_orbitals"
        };
        return Err(QError::Unsupported {
            what: format!("{RESOURCE_MEMBER_REFUSAL} {member}"),
            hint: Some(
                "the pipeline builds its DMET bath untruncated, in Löwdin orbitals; bath \
                 truncation and intrinsic atomic orbitals are offered for a DMET energy \
                 (task.prop = \"energy\")"
                    .into(),
            ),
        });
    }
    let given = block.bath_truncation.unwrap_or(0.0);
    if !(given.is_finite() && (0.0..=MAX_BATH_TRUNCATION).contains(&given)) {
        return Err(invalid(
            "bath_truncation",
            format!(
                "the bath truncation threshold must lie in [0, {MAX_BATH_TRUNCATION}]; got \
                 {given:e}"
            ),
        ));
    }
    // −0 is zero: one job, one identity.
    let bath_truncation = given.abs();
    let orbitals = match block.local_orbitals.as_deref().map(str::to_ascii_lowercase) {
        None => Orbitals::Lowdin,
        Some(name) if name == "lowdin" => Orbitals::Lowdin,
        Some(name) if name == "iao" => Orbitals::Intrinsic,
        Some(name) if name == "meta_lowdin" => Orbitals::MetaLowdin,
        Some(name) => {
            return Err(invalid(
                "local_orbitals",
                format!("expected \"lowdin\", \"iao\" or \"meta_lowdin\"; got {name:?}"),
            ));
        }
    };
    if !sc {
        return Ok(Extensions {
            bath_truncation,
            orbitals,
            self_consistent: None,
        });
    }
    let potential = match block
        .correlation_potential
        .as_deref()
        .map(str::to_ascii_lowercase)
    {
        None => Potential::Full,
        Some(name) if name == "full" => Potential::Full,
        Some(name) if name == "diagonal" => Potential::Diagonal,
        Some(name) => {
            return Err(invalid(
                "correlation_potential",
                format!("expected \"full\" or \"diagonal\"; got {name:?}"),
            ));
        }
    };
    let fit = match block.potential_fit.as_deref().map(str::to_ascii_lowercase) {
        None => DEFAULT_FIT,
        Some(name) if name == "fragment" => Fit::Fragment,
        Some(name) if name == "fragment+bath" => Fit::FragmentAndBath,
        Some(name) => {
            return Err(invalid(
                "potential_fit",
                format!("expected \"fragment\" or \"fragment+bath\"; got {name:?}"),
            ));
        }
    };
    let convergence = block
        .potential_convergence
        .unwrap_or(DEFAULT_POTENTIAL_CONVERGENCE);
    if !(convergence.is_finite() && convergence > 0.0 && convergence <= MAX_POTENTIAL_CONVERGENCE) {
        return Err(invalid(
            "potential_convergence",
            format!(
                "the potential convergence must lie in (0, {MAX_POTENTIAL_CONVERGENCE:e}] Eh; a \
                 looser one stops on a potential that is still moving; got {convergence:e}"
            ),
        ));
    }
    let max_iterations = block.max_iterations.unwrap_or(DEFAULT_SC_ITERATIONS);
    if !(1..=MAX_SC_ITERATIONS).contains(&max_iterations) {
        return Err(invalid(
            "max_iterations",
            format!(
                "the self-consistency allows between 1 and {MAX_SC_ITERATIONS} cluster solves; \
                 got {max_iterations}"
            ),
        ));
    }
    Ok(Extensions {
        bath_truncation,
        orbitals,
        self_consistent: Some(SelfConsistency {
            potential,
            fit,
            convergence,
            max_iterations,
        }),
    })
}

/// Refuse, by name, everything a job with the block cannot run.
///
/// # Errors
/// [`QError::Unsupported`] for a part of the request the embeddings do not
/// implement; [`QError::InvalidInput`] naming the member for a block that is
/// malformed; and whatever parsing the molecule raises.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if let Some(refusal) = door(spec)? {
        return Err(refusal.error);
    }
    let mol = crate::settings::molecule_of(spec)?;
    request(spec, mol.len()).map(|_| ())
}

/// The request settled: the resolver's settings with the canonical block.
fn resolve(spec: &JobSpec) -> Result<(crate::settings::Resolved, Request)> {
    validate_request(spec)?;
    let mol = crate::settings::molecule_of(spec)?;
    let request = request(spec, mol.len())?;
    // The resolver's own FCIDUMP door admits a dump only over
    // `task.active_space`; the region's dump is this route's, admitted by
    // `door`, so the resolver settles the rest without it and it is put back.
    let mut settled = spec.clone();
    settled.task.fcidump = false;
    let mut resolved = crate::settings::resolve(&settled)?;
    resolved.spec.task.fcidump = spec.task.fcidump;
    resolved.fcidump = spec.task.fcidump;
    resolved.spec.fragmentation = Some(request.canonical_block());
    Ok((resolved, request))
}

/// The canonical document a job with the block runs, and is identified, as.
///
/// # Errors
/// As [`validate_request`], and whatever settings resolution refuses.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|(resolved, _)| resolved.spec)
}

/// The way through a refusal of a job with the block, or `None` for a job
/// without it and for a refusal this module did not give.
#[must_use]
pub(crate) fn remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    if !requested(spec) {
        return None;
    }
    let trigger = error.code();
    if let Ok(Some(refusal)) = door(spec)
        && refusal.error == *error
    {
        const CLOSES: &str = "success, or the code the job has on its own";
        return Some(vec![match refusal.fix {
            Fix::Remove(pointers) => Remediation::patch(
                trigger,
                pointers.iter().map(|p| PatchOp::remove(p)).collect(),
                "the embedded job without the members of that block it cannot honour",
            )
            .closing_with(CLOSES),
            Fix::Replace(pointer, value) => Remediation::patch(
                trigger,
                vec![PatchOp::replace(pointer, value)],
                "the embedded job on what the embeddings implement: a closed-shell \
                 restricted low level, and an energy or a resource estimate",
            )
            .closing_with(CLOSES),
            Fix::Alternative(name, effect) => Remediation::alternative(trigger, name, effect),
        }]);
    }
    if let Some(remediations) = extension_remediation(error, spec) {
        return Some(remediations);
    }
    match error {
        QError::InvalidInput { field, message } if field.starts_with("fragmentation") => {
            Some(vec![Remediation::alternative(
                trigger,
                field,
                &format!("correct the block as the refusal says: {message}"),
            )])
        }
        QError::Unsupported { what, .. } if what.starts_with("DMET") => {
            Some(vec![Remediation::alternative(
                trigger,
                "fragmentation.scheme = projection, or a DMET solver of mean-field, casci or ccsd \
                 on a Hartree-Fock reference",
                "what one-shot DMET implements; projection embedding takes a Kohn-Sham low \
                 level and every solver",
            )])
        }
        _ => None,
    }
}

/// The way through a refusal of self-consistent DMET, bath truncation or
/// intrinsic orbitals, and through a self-consistency that did not converge.
fn extension_remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    let block = spec.fragmentation.as_ref()?;
    let trigger = error.code();
    let given = |member: &str| -> bool {
        match member {
            "self_consistent" => block.self_consistent.is_some(),
            "correlation_potential" => block.correlation_potential.is_some(),
            "potential_fit" => block.potential_fit.is_some(),
            "potential_convergence" => block.potential_convergence.is_some(),
            "max_iterations" => block.max_iterations.is_some(),
            "bath_truncation" => block.bath_truncation.is_some(),
            "local_orbitals" => block.local_orbitals.is_some(),
            _ => false,
        }
    };
    let remove = |members: &[&str]| -> Vec<PatchOp> {
        members
            .iter()
            .filter(|m| given(m))
            .map(|m| PatchOp::remove(&format!("/fragmentation/{m}")))
            .collect()
    };
    match error {
        QError::Unsupported { what, .. } if what.starts_with(SC_SOLVER_REFUSAL) => {
            // The solver is given: its default, casci, is not refused.
            Some(vec![
                Remediation::patch(
                    trigger,
                    vec![PatchOp::replace("/fragmentation/solver", "casci")],
                    "self-consistent DMET with exact diagonalisation in every cluster, which \
                     has the one-particle density the potential is fitted to",
                )
                .closing_with("success, or the code the job has on its own"),
            ])
        }
        QError::Unsupported { what, .. } if what.starts_with(SC_ROUTE_REFUSAL) => {
            // Every DMET-energy member goes: left behind, bath truncation or
            // intrinsic orbitals on a resource job would be refused with the
            // same code.
            let mut members = vec!["self_consistent", "bath_truncation", "local_orbitals"];
            members.extend(SC_MEMBERS);
            Some(vec![
                Remediation::patch(
                    trigger,
                    remove(&members),
                    "the job without the self-consistency, bath truncation and intrinsic \
                     orbitals, which only a DMET energy reads",
                )
                .closing_with("success, or the code the job has on its own"),
            ])
        }
        QError::Unsupported { what, .. } if what.starts_with(RESOURCE_MEMBER_REFUSAL) => {
            Some(vec![
                Remediation::patch(
                    trigger,
                    remove(&["bath_truncation", "local_orbitals"]),
                    "the resource region from the pipeline's untruncated bath in Löwdin \
                     orbitals",
                )
                .closing_with("success, or the code the job has on its own"),
            ])
        }
        QError::ScfNoConvergence {
            iterations,
            threshold,
            ..
        } if block.self_consistent == Some(true)
            && *iterations == block.max_iterations.unwrap_or(DEFAULT_SC_ITERATIONS)
            && threshold.to_bits()
                == block
                    .potential_convergence
                    .unwrap_or(DEFAULT_POTENTIAL_CONVERGENCE)
                    .to_bits() =>
        {
            Some(vec![Remediation::alternative(
                trigger,
                "fragmentation.correlation_potential = diagonal, a larger \
                 fragmentation.max_iterations, or one-shot DMET (self_consistent removed)",
                "fewer potential parameters, or more solves, may let the correlation potential \
                 settle; one-shot DMET has no potential to converge. No setting is promised to \
                 converge: the loop is refused, never returned unconverged",
            )])
        }
        _ => None,
    }
}

/// The way through [`WARNING`].
#[must_use]
pub(crate) fn warning_remediation() -> Vec<Remediation> {
    vec![Remediation::alternative(
        WARNING,
        "task.prop = resource with fragmentation.sequence, or a fragment that is the whole \
         molecule",
        "an enlargement sequence in a Hartree-Fock environment with a correlated solver gives \
         the energy change between its last two sizes as a heuristic embedding term; the whole \
         molecule as the region makes the embedding the identity and the term zero, as a bound",
    )]
}

// ───────────────────────────── memory and plan ─────────────────────────────

fn bytes(elements: Option<u128>) -> Result<u64> {
    elements
        .and_then(|e| e.checked_mul(8))
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "fragmentation workspace overflow".into(),
        })
}

/// Peak storage a fragmentation job is admitted for: the dense integrals
/// the SCF keeps and the embedding reads (`8 n⁴`), the SCF's own workspace,
/// three `n × n` matrices, the scheme's workspace by its own function, and
/// for a resource job one more `n⁴` for the region's Hamiltonian handed
/// back, an upper bound.
fn required_bytes(
    resolved: &crate::settings::Resolved,
    request: &Request,
    mol: &qemicore_mol::Molecule,
    function_atoms: &[usize],
    kohn_sham: bool,
) -> Result<u64> {
    let n = function_atoms.len();
    let square = (n as u128).checked_mul(n as u128);
    let dense = bytes(square.and_then(|s| s.checked_mul(s)))?;
    let flavour = if mol.multiplicity == 1 {
        Flavour::Rhf
    } else {
        Flavour::Uhf
    };
    let scf =
        crate::plan::scf_workspace(resolved, flavour, mol.occupation()?, n, kohn_sham, dense)?;
    let matrices = bytes(square.and_then(|s| s.checked_mul(3)))?;
    let method = match &request.region {
        Region::Partition(sets) => {
            let sizes: Vec<usize> = sets
                .iter()
                .map(|set| function_atoms.iter().filter(|a| set.contains(a)).count())
                .collect();
            let scheme = match request.self_consistent {
                Some(sc) => sc_dmet::workspace_bytes(n, &sizes, sc.potential)?,
                None if mol.multiplicity != 1 => udmet::workspace_bytes(n, &sizes)?,
                None if request.sie.is_some() => {
                    let occupied = mol.n_occupied_closed_shell()?;
                    sie::workspace_bytes(n, occupied, n.saturating_sub(occupied))?
                }
                None => dmet::workspace_bytes(n, &sizes)?,
            };
            let orbitals = match request.orbitals {
                Orbitals::Lowdin => 0,
                Orbitals::Intrinsic => fragment::intrinsic_workspace_bytes(n)?,
                Orbitals::MetaLowdin => fragment::workspace_bytes(n)?,
            };
            scheme.saturating_add(orbitals)
        }
        Region::Subsystem(_) => {
            let truncation = match request.concentric {
                Some(_) => projection::concentric_workspace_bytes(n)?,
                None => 0,
            };
            projection::workspace_bytes(n)?.saturating_add(truncation)
        }
        Region::Sequence { .. } => pipeline::workspace_bytes(n)?.saturating_add(dense),
    };
    Ok(scf.saturating_add(matrices).saturating_add(method))
}

fn plan_level(request: &Request, low_level: &str, basis: &str) -> String {
    let scheme = match (request.scheme, request.self_consistent) {
        (Scheme::Dmet, None) if request.sie.is_some() => "SIE",
        (Scheme::Dmet, None) => "DMET",
        (Scheme::Dmet, Some(_)) => "SC-DMET",
        (Scheme::Projection, _) => "projection",
    };
    format!("{scheme}[{}-in-{low_level}]/{basis}", request.solver.name())
}

fn plan_rationale(request: &Request) -> String {
    let route = if request.resource() {
        "the region's Hamiltonian is handed to the resource estimate"
    } else {
        "the embedded energy is energy.total"
    };
    let scheme = if request.self_consistent.is_some() {
        "self-consistent dmet"
    } else if request.sie.is_some() {
        "systematically improvable (dmet bath and bath natural orbitals)"
    } else if request.concentric.is_some() {
        "projection (concentric virtual shells)"
    } else {
        request.scheme.name()
    };
    format!(
        "fragmentation requested: {scheme} embedding with the {} solver on the job's \
         closed-shell low level; {route}",
        request.solver.name()
    )
}

/// The low level's name and, for Kohn–Sham, the functional's label.
fn low_level_label(spec: &JobSpec) -> Result<String> {
    Ok(crate::execute::select_functional(spec, &mut Vec::new())?
        .map_or_else(|| "HF".to_owned(), |(label, _)| label))
}

/// What a fragmentation job would run, before it runs.
///
/// # Errors
/// Every refusal the run would give at its door.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec, memory_limit: u64) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let (resolved, request) = resolve(spec)?;
    let canonical = &resolved.spec;
    let mol = crate::settings::molecule_of(canonical)?;
    let basis = BasisSet::build(&canonical.method.basis, &mol)?;
    let function_atoms = fragment::function_atoms(&basis);
    let n = function_atoms.len();
    let low = low_level_label(canonical)?;
    let required = required_bytes(&resolved, &request, &mol, &function_atoms, low != "HF")?;
    let dense_bytes = (n as u64).saturating_pow(4).saturating_mul(8);
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        calibration: Vec::new(),
        schema: PLAN_SCHEMA.to_string(),
        run_id: canonical.content_hash()?.short(),
        formula: mol.formula(),
        spec: canonical.clone(),
        plan: PlanInfo {
            level: plan_level(&request, &low, &basis.name),
            rationale: plan_rationale(&request),
            contract: None,
        },
        basis: BasisNeed {
            name: basis.name.clone(),
            functions: n,
            auxiliary_functions: None,
        },
        memory: MemoryNeed {
            fock: "dense".into(),
            dense_bytes,
            fitted_bytes: None,
            required_bytes: required,
            ceiling_bytes: memory_limit,
            fits: required <= memory_limit,
            dense_fits: dense_bytes <= memory_limit,
        },
        cost: CostEstimate::NotYet {
            not_yet: format!(
                "no timing model covers a fragmentation job: beside one self-consistent field \
                 over {n} basis functions it builds the dense four-index integrals, a {} \
                 problem for each fragment or step, and the {} solver in each; no constant has \
                 been measured on the reference machine",
                if request.scheme == Scheme::Dmet {
                    "Schmidt-bath cluster"
                } else {
                    "localised, level-shifted subsystem"
                },
                request.solver.name()
            ),
        },
    })
}

// ───────────────────────────── the run ─────────────────────────────

/// Run a job that carries the block, with the FCIDUMP of a resource job's
/// region when `task.fcidump` asks for it.
///
/// A refusal at the door is an error; a failure after the run id exists is
/// a failed result carrying it, as on every other route.
///
/// # Errors
/// As [`validate_request`], and whatever settings resolution refuses.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let (resolved, request) = resolve(spec)?;
    let id = resolved.spec.content_hash()?.short();
    let mut exports = Exports::default();
    let mut result = match run(ctx, &resolved, &request, &id, &mut exports) {
        Ok(result) => result,
        Err(error) => {
            exports = Exports::default();
            let formula = crate::settings::molecule_of(&resolved.spec)
                .map(|mol| mol.formula())
                .unwrap_or_default();
            CalcResult::failed(crate::run_info(ctx, &id, 0.0), formula, error)
        }
    };
    if resolved.fcidump && result.error.is_none() && exports.fcidump.is_none() {
        return Err(QError::Internal {
            location: "fragmentation::fcidump".into(),
            message: "the job asked for an FCIDUMP and the route wrote none".into(),
        });
    }
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    result.remediation = crate::remediation::suggest(&result, spec);
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    Ok((result, exports))
}

/// The low-level determinant and the Hamiltonian it was converged in.
struct Low {
    scf: rhf::RhfResult,
    core: qemicore_tensor::dense::Matrix<f64>,
    overlap: qemicore_tensor::dense::Matrix<f64>,
    eri: Vec<f64>,
    function_atoms: Vec<usize>,
    atoms: usize,
}

impl Low {
    fn reference(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
            nuclear_repulsion: self.scf.energy_nuclear,
        }
    }
}

/// The SCF stability verdict as a warning, worded as the ordinary route's.
fn stability_warning(scf: &rhf::RhfResult, threshold: f64, warnings: &mut Vec<Warning>) {
    let Some(report) = scf.stability.as_ref() else {
        return;
    };
    if report.is_unstable(threshold) {
        let (class, lowest) = report.worst();
        warnings.push(Warning {
            code: "SCF_UNSTABLE".into(),
            severity: Severity::Warning,
            stage: "scf".into(),
            message: format!(
                "the converged low-level solution is a saddle point, not a minimum: the lowest \
                 {class} Hessian eigenvalue is {lowest:.4e}; the embedding was made from it all \
                 the same — rerun with engine.stability.mode = follow to descend to the lower \
                 restricted solution"
            ),
        });
    }
}

fn one_based(set: &[usize]) -> Vec<usize> {
    set.iter().map(|a| a + 1).collect()
}

/// The ε_embedding of an energy job: a term where a theorem fixes it, else
/// the reason there is none.
fn identity_term(source: &str) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Embedding, 0.0, ConfidenceBasis::Bound);
    term.source = Some(source.to_owned());
    term
}

#[allow(
    clippy::too_many_lines,
    reason = "the SCF, the scheme and the result, in the order a reader checks them"
)]
fn run(
    ctx: &Ctx,
    resolved: &crate::settings::Resolved,
    request: &Request,
    id: &str,
    exports: &mut Exports,
) -> Result<CalcResult> {
    let canonical = &resolved.spec;
    let mol = crate::settings::molecule_of(canonical)?;
    let formula = mol.formula();
    let basis = BasisSet::build(&canonical.method.basis, &mol)?;
    let function_atoms = fragment::function_atoms(&basis);
    let mut warnings = qemicore_mol::validate::warnings(
        &mol,
        &qemicore_mol::radii::cordero(),
        &qemicore_mol::validate::Policy::default(),
        "molecule",
    );
    let functional = crate::execute::select_functional(canonical, &mut warnings)?;
    let kohn_sham = functional.is_some();
    ctx.memory().check(required_bytes(
        resolved,
        request,
        &mol,
        &function_atoms,
        kohn_sham,
    )?)?;
    ctx.check_cancelled()?;
    if mol.multiplicity != 1 {
        return run_open_shell(ctx, resolved, request, id, &mol, &basis, warnings);
    }
    let (low_label, xc) = match functional {
        Some((label, f)) => (
            label,
            Some(XcContribution::new(
                ctx,
                &mol,
                &basis,
                f,
                resolved.grid.unwrap_or_default(),
            )?),
        ),
        None => ("HF".to_owned(), None),
    };
    let term = xc.as_ref().map(|c| c as &dyn FockContribution);
    let engine = MdEngine::new();
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    let mut scf = rhf::run_with(ctx, &mol, &basis, &engine, settings, term)?;
    stability_warning(&scf, settings.stability.threshold, &mut warnings);
    let eri = match scf.eri.take() {
        Some(eri) => eri.into_vec(),
        None => engine.eri_dense(
            ctx,
            &basis,
            qemicore_ints::Screening::default(),
            qemicore_ints::Derivative::Value,
        )?,
    };
    let core = crate::execute::core_hamiltonian(ctx, engine, &basis, &mol)?;
    let overlap = engine.one_electron(
        ctx,
        &mol,
        &basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let low = Low {
        scf,
        core,
        overlap,
        eri,
        function_atoms,
        atoms: mol.len(),
    };
    ctx.check_cancelled()?;

    let mut result = CalcResult::failed(
        crate::run_info(ctx, id, 0.0),
        formula,
        invalid("execution", "fragmentation job not completed".into()),
    );
    result.run.engine = "native-md/fragmentation".into();
    result.plan = PlanInfo {
        level: plan_level(request, &low_label, &basis.name),
        rationale: plan_rationale(request),
        contract: None,
    };
    let scf = &low.scf;
    let nocc = scf.n_occupied;
    result.energy.scf = scf.energy_total;
    result.energy.nuclear = scf.energy_nuclear;
    result.diag.converged = true;
    result.diag.iterations = scf.iterations;
    result.diag.residual = scf.residual;
    result.diag.homo = nocc
        .checked_sub(1)
        .and_then(|k| scf.orbital_energies.get(k).copied());
    result.diag.lumo = scf.orbital_energies.get(nocc).copied();
    result.unc = scf.budget.clone();

    let reference = low.reference();
    let low_level = xc
        .as_ref()
        .map_or("hartree-fock", |c| FockContribution::name(c))
        .to_owned();
    let mut info = FragmentationInfo {
        scheme: request.scheme.name().to_owned(),
        solver: request.solver.name().to_owned(),
        low_level,
        reference_energy: scf.energy_total,
        dmet: None,
        projection: None,
        region: None,
        sie: None,
        embedding_error_basis: String::new(),
    };
    let embedding_term: Option<ErrorTerm>;
    match &request.region {
        Region::Partition(fragments) if request.sie.is_some() => {
            let threshold = request.sie.unwrap_or_default();
            let out = sie::run_with(
                ctx,
                &reference,
                fragments,
                LocalOrbitals::Lowdin,
                SieSettings {
                    solver: request.solver,
                    bath_threshold: request.bath_threshold,
                    bno_threshold: threshold,
                    ..SieSettings::default()
                },
            )?;
            result.energy.total = out.energy_total;
            result.energy.correlation = Some(out.energy_total - scf.energy_total);
            info.embedding_error_basis = out.embedding_error.as_ref().map_or_else(
                || {
                    format!(
                        "one bath natural orbital threshold does not measure its own error: a \
                         sequence of thresholds does, and the error is not monotone in the \
                         threshold ({SIE_STATEMENT})"
                    )
                },
                |term| term.source.clone().unwrap_or_default(),
            );
            embedding_term = out.embedding_error.clone();
            info.sie = Some(sie_info(&out));
        }
        Region::Partition(fragments) => {
            let partition = match request.orbitals {
                Orbitals::MetaLowdin => {
                    warnings.push(meta_lowdin_warning());
                    Some(ShellPartition::sto3g(&mol, &basis)?)
                }
                _ => None,
            };
            let minimal = match request.orbitals {
                Orbitals::Lowdin | Orbitals::MetaLowdin => None,
                Orbitals::Intrinsic => {
                    warnings.push(Warning {
                        code: IAO_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "fragmentation".into(),
                        message: "the fragment orbitals are intrinsic atomic orbitals built \
                                  against the vendored STO-3G minimal basis, not the MINAO \
                                  table of the original construction, so they compare with \
                                  intrinsic orbitals elsewhere only as far as the two minimal \
                                  bases agree; in a basis larger than minimal, each atom's \
                                  space beyond its intrinsic orbitals is completed by this \
                                  code's own construction, not a published one"
                            .into(),
                    });
                    Some(MinimalBasis::sto3g(ctx, &mol, &basis)?)
                }
            };
            let orbitals = match (&minimal, &partition) {
                (Some(minimal), _) => LocalOrbitals::Intrinsic(minimal),
                (None, Some(partition)) => LocalOrbitals::MetaLowdin(partition),
                (None, None) => LocalOrbitals::Lowdin,
            };
            let settings = DmetSettings {
                solver: request.solver,
                bath_threshold: request.bath_threshold,
                bath_truncation: request.bath_truncation,
                ..DmetSettings::default()
            };
            let (out, sc_info) = match request.self_consistent {
                None => (
                    dmet::run_with(ctx, &reference, fragments, orbitals, settings)?,
                    None,
                ),
                Some(sc) => {
                    let out = sc_dmet::run_with(
                        ctx,
                        &reference,
                        fragments,
                        orbitals,
                        ScDmetSettings {
                            dmet: settings,
                            potential: sc.potential,
                            fit: sc.fit,
                            potential_convergence: sc.convergence,
                            max_iterations: sc.max_iterations,
                            ..ScDmetSettings::default()
                        },
                    )?;
                    let info = sc_dmet_info(&out, sc);
                    (out.dmet, Some(info))
                }
            };
            result.energy.total = out.energy_total;
            result.energy.correlation = Some(out.energy_total - scf.energy_total);
            info.embedding_error_basis = out.embedding_error.as_ref().map_or_else(
                || {
                    "one partition does not measure its own embedding error: DMET energies \
                     are not monotonic in fragment size, and the pipeline measures the change \
                     across fragment sizes (task.prop = \"resource\" with \
                     fragmentation.sequence)"
                        .to_owned()
                },
                |term| term.source.clone().unwrap_or_default(),
            );
            embedding_term = out.embedding_error.clone();
            let mut dmet = dmet_info(&out, request.bath_truncation != 0.0);
            dmet.self_consistent = sc_info;
            info.dmet = Some(dmet);
        }
        Region::Subsystem(atoms) => {
            let settings = ProjectionSettings {
                high_level: HighLevel::Wavefunction(request.solver),
                level_shift: request.level_shift,
                ..ProjectionSettings::default()
            };
            // Without the member, the call the job always made: its bits
            // and its run id are what they were.
            let out = match request.concentric {
                None => projection::run(ctx, &reference, term, atoms, settings)?,
                Some(concentric) => {
                    projection::run_concentric(ctx, &reference, term, atoms, settings, concentric)?
                }
            };
            result.energy.total = out.energy_total;
            result.energy.correlation = Some(out.energy_total - scf.energy_total);
            if atoms.len() == request.atoms {
                let source = "the subsystem is the whole molecule: the environment is empty and \
                              the embedding is the identity";
                embedding_term = Some(identity_term(source));
                source.clone_into(&mut info.embedding_error_basis);
            } else {
                embedding_term = None;
                info.embedding_error_basis = if kohn_sham {
                    "projection embedding in a density functional has no embedding error from \
                     one total energy: moving atoms between subsystem and environment replaces \
                     the functional's energy for them by the wavefunction method's; its error \
                     belongs to an energy difference between two molecules or geometries"
                        .to_owned()
                } else {
                    "one subsystem size measures nothing about its own boundary; an enlargement \
                     sequence (task.prop = \"resource\" with fragmentation.sequence) measures a \
                     heuristic term"
                        .to_owned()
                };
            }
            info.projection = Some(projection_info(atoms, &out));
        }
        Region::Sequence { steps, .. } => {
            let embedding = match request.scheme {
                Scheme::Dmet => Embedding::Dmet {
                    bath_threshold: request.bath_threshold,
                },
                Scheme::Projection => Embedding::Projection {
                    low_level: term,
                    level_shift: request.level_shift,
                },
            };
            let out = pipeline::run(
                ctx,
                &reference,
                steps,
                PipelineSettings {
                    embedding,
                    window: request.window,
                    solver: request.solver,
                    scf: qemicore_embed::ScfSettings::default(),
                    ccsd: CcsdSettings::default(),
                },
            )?;
            let last = out.steps.last().ok_or_else(|| QError::Internal {
                location: "fragmentation::resource".into(),
                message: "the pipeline returned no step".into(),
            })?;
            let region = &last.region;
            result.energy.total = scf.energy_total;
            let precision = resolved.precision.ok_or_else(|| QError::Internal {
                location: "fragmentation::resource".into(),
                message: "a resource job resolved without a precision".into(),
            })?;
            result.resource = Some(region_resource(
                ctx,
                region,
                out.embedding_error.as_ref(),
                precision,
            )?);
            if resolved.fcidump {
                exports.fcidump = Some(crate::multireference::fcidump(
                    ctx,
                    &region.hamiltonian.one_body,
                    &region.hamiltonian.two_body,
                    region.hamiltonian.core_energy,
                    region.classical_energy,
                    Sector {
                        alpha: region.alpha,
                        beta: region.beta,
                    },
                )?);
            }
            info.region = Some(region_info(&out.steps, region));
            info.embedding_error_basis
                .clone_from(&out.embedding_error_basis);
            // The term belongs to the quantum energy's budget, where it is;
            // the classical result's budget is the reference's.
            embedding_term = None;
            if out.embedding_error.is_none() {
                warnings.push(unestimated(&out.embedding_error_basis));
            }
        }
    }
    if !request.resource() {
        if let Some(term) = embedding_term {
            result.unc.push(term);
        } else {
            result.unc.omitted.push(format!(
                "embedding — not estimated: {}",
                info.embedding_error_basis
            ));
            warnings.push(unestimated(&info.embedding_error_basis));
        }
        result.unc.omitted.push(format!(
            "high-level method — the {} solver's own error in the embedded problem is not \
             estimated",
            request.solver.name()
        ));
    }
    if !result.energy.total.is_finite() {
        return Err(QError::Numeric {
            operation: "fragmentation".into(),
            message: "the embedded energy is not finite".into(),
        });
    }
    result.fragmentation = Some(info);
    result.status = if warnings.iter().any(|w| w.severity != Severity::Info) {
        Status::Warn
    } else {
        Status::Ok
    };
    result.warnings = warnings;
    result.error = None;
    ctx.check_cancelled()?;
    Ok(result)
}

fn meta_lowdin_warning() -> Warning {
    Warning {
        code: META_LOWDIN_WARNING.into(),
        severity: Severity::Warning,
        stage: "fragmentation".into(),
        message: "the fragment orbitals are meta-Löwdin orbitals without the published \
                  construction's atomic-natural-orbital pre-orthogonalisation (no ANO basis is \
                  vendored): core, valence and outer functions are orthogonalised in three \
                  stages, the split read from the vendored STO-3G's shell counts, so they \
                  compare with meta-Löwdin orbitals elsewhere only approximately"
            .into(),
    }
}

/// A one-shot unrestricted DMET energy of an open shell: the UHF determinant,
/// a Schmidt bath per spin, one chemical potential.
#[allow(
    clippy::too_many_lines,
    reason = "the SCF, the scheme and the result, in the order a reader checks them"
)]
fn run_open_shell(
    ctx: &Ctx,
    resolved: &crate::settings::Resolved,
    request: &Request,
    id: &str,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    mut warnings: Vec<Warning>,
) -> Result<CalcResult> {
    let Region::Partition(fragments) = &request.region else {
        return Err(QError::Internal {
            location: "fragmentation::open_shell".into(),
            message: "an open shell reached the run outside a DMET energy".into(),
        });
    };
    let function_atoms = fragment::function_atoms(basis);
    let engine = MdEngine::new();
    let settings = resolved.scf;
    let scf = uhf::run_with(ctx, mol, basis, &engine, settings, None)?;
    if let Some(report) = scf.stability.as_ref()
        && report.is_unstable(settings.stability.threshold)
    {
        let (class, lowest) = report.worst();
        warnings.push(Warning {
            code: "SCF_UNSTABLE".into(),
            severity: Severity::Warning,
            stage: "scf".into(),
            message: format!(
                "the converged low-level solution is a saddle point, not a minimum: the lowest \
                 {class} Hessian eigenvalue is {lowest:.4e}; the embedding was made from it all \
                 the same — rerun with engine.stability.mode = follow to descend to the lower \
                 unrestricted solution"
            ),
        });
    }
    let eri = engine.eri_dense(
        ctx,
        basis,
        qemicore_ints::Screening::default(),
        qemicore_ints::Derivative::Value,
    )?;
    let core = crate::execute::core_hamiltonian(ctx, engine, basis, mol)?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    ctx.check_cancelled()?;
    let reference = UnrestrictedReference {
        core_hamiltonian: &core,
        overlap: &overlap,
        eri: &eri,
        alpha_coefficients: &scf.alpha.coefficients,
        beta_coefficients: &scf.beta.coefficients,
        alpha: scf.alpha.n_occupied,
        beta: scf.beta.n_occupied,
        function_atoms: &function_atoms,
        atoms: mol.len(),
        nuclear_repulsion: scf.energy_nuclear,
    };
    let partition = match request.orbitals {
        Orbitals::MetaLowdin => {
            warnings.push(meta_lowdin_warning());
            Some(ShellPartition::sto3g(mol, basis)?)
        }
        Orbitals::Lowdin | Orbitals::Intrinsic => None,
    };
    let orbitals = partition
        .as_ref()
        .map_or(LocalOrbitals::Lowdin, LocalOrbitals::MetaLowdin);
    let out = udmet::run_with(
        ctx,
        &reference,
        fragments,
        orbitals,
        DmetSettings {
            solver: request.solver,
            bath_threshold: request.bath_threshold,
            ..DmetSettings::default()
        },
    )?;

    let mut result = CalcResult::failed(
        crate::run_info(ctx, id, 0.0),
        mol.formula(),
        invalid("execution", "fragmentation job not completed".into()),
    );
    result.run.engine = "native-md/fragmentation".into();
    result.plan = PlanInfo {
        level: plan_level(request, "UHF", &basis.name),
        rationale: plan_rationale(request),
        contract: None,
    };
    result.energy.scf = scf.energy_total;
    result.energy.nuclear = scf.energy_nuclear;
    result.energy.total = out.energy_total;
    result.energy.correlation = Some(out.energy_total - scf.energy_total);
    result.diag.converged = true;
    result.diag.iterations = scf.iterations;
    result.diag.residual = scf.residual;
    result.diag.homo = scf.homo();
    result.diag.lumo = scf.lumo();
    result.unc = scf.budget.clone();
    let embedding_error_basis = out.embedding_error.as_ref().map_or_else(
        || {
            "one partition does not measure its own embedding error: DMET energies are not \
             monotonic in fragment size, and no enlargement sequence is offered for an open \
             shell"
                .to_owned()
        },
        |term| term.source.clone().unwrap_or_default(),
    );
    if let Some(term) = out.embedding_error.clone() {
        result.unc.push(term);
    } else {
        result.unc.omitted.push(format!(
            "embedding — not estimated: {embedding_error_basis}"
        ));
        warnings.push(unestimated(&embedding_error_basis));
    }
    result.unc.omitted.push(format!(
        "high-level method — the {} solver's own error in the embedded problem is not \
         estimated",
        request.solver.name()
    ));
    if !result.energy.total.is_finite() {
        return Err(QError::Numeric {
            operation: "fragmentation".into(),
            message: "the embedded energy is not finite".into(),
        });
    }
    result.fragmentation = Some(FragmentationInfo {
        scheme: request.scheme.name().to_owned(),
        solver: request.solver.name().to_owned(),
        low_level: "unrestricted-hartree-fock".to_owned(),
        reference_energy: scf.energy_total,
        dmet: Some(udmet_info(&out)),
        projection: None,
        region: None,
        sie: None,
        embedding_error_basis,
    });
    result.status = if warnings.iter().any(|w| w.severity != Severity::Info) {
        Status::Warn
    } else {
        Status::Ok
    };
    result.warnings = warnings;
    result.error = None;
    ctx.check_cancelled()?;
    Ok(result)
}

/// The DMET block of an unrestricted result: per-fragment counts summed over
/// the spins, with each spin's own in `per_spin`.
fn udmet_info(out: &udmet::UnrestrictedDmetResult) -> FragmentDmetInfo {
    FragmentDmetInfo {
        local_orbitals: (out.local_orbitals != LocalOrbitals::Lowdin.name())
            .then(|| out.local_orbitals.to_owned()),
        self_consistent: None,
        reference: Some("uhf".to_owned()),
        energy_total: out.energy_total,
        energy_electronic: out.energy_electronic,
        reference_electronic_energy: out.reference_energy,
        chemical_potential: out.chemical_potential,
        electron_error: out.electron_error,
        potential_evaluations: out.potential_evaluations,
        partitioning: match out.partitioning {
            Partitioning::Democratic => "democratic",
            Partitioning::ProjectedAmplitudes => "projected-amplitudes",
        }
        .to_owned(),
        fragments: out
            .fragments
            .iter()
            .map(|f| DmetFragmentInfo {
                atoms: one_based(&f.atoms),
                orbitals: f.orbitals,
                bath_orbitals: f.bath_orbitals[0] + f.bath_orbitals[1],
                cluster_electrons: f.cluster_electrons[0] + f.cluster_electrons[1],
                core_orbitals: 0,
                singular_values: Vec::new(),
                dropped_singular_values: Vec::new(),
                mean_field_electrons: f.mean_field_electrons[0] + f.mean_field_electrons[1],
                electrons: f.electrons[0] + f.electrons[1],
                energy: f.energy,
                t1_diagnostic: f.t1_diagnostic,
                truncated_singular_values: None,
                discarded_weight: None,
                per_spin: Some(DmetSpinInfo {
                    bath_orbitals: f.bath_orbitals,
                    cluster_electrons: f.cluster_electrons,
                    core_electrons: f.core_electrons,
                    singular_values: f.singular_values.clone(),
                    dropped_singular_values: f.dropped_singular_values.clone(),
                    mean_field_electrons: f.mean_field_electrons,
                    electrons: f.electrons,
                }),
            })
            .collect(),
    }
}

fn unestimated(basis: &str) -> Warning {
    Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: "fragmentation".into(),
        message: format!("the embedding error is not estimated: {basis}"),
    }
}

fn sc_dmet_info(out: &sc_dmet::ScDmetResult, sc: SelfConsistency) -> ScDmetInfo {
    ScDmetInfo {
        correlation_potential: potential_name(out.potential).to_owned(),
        potential_fit: fit_name(out.fit).to_owned(),
        potential_convergence: sc.convergence,
        max_iterations: sc.max_iterations,
        one_shot_energy: out.one_shot_energy,
        fit_residual: out.fit_residual,
        potential_change: out.potential_change,
        history: out
            .history
            .iter()
            .map(|step| ScDmetIterationInfo {
                energy_total: step.energy_total,
                chemical_potential: step.chemical_potential,
                electron_error: step.electron_error,
                gap: step.gap,
                fit_residual: step.fit_residual,
                fit_steps: step.fit_steps,
                potential_change: step.potential_change,
            })
            .collect(),
    }
}

/// The DMET block of the result; the truncation fields are written when the
/// job asked for truncation, so a job that did not keeps its bytes.
fn dmet_info(out: &dmet::DmetResult, truncation: bool) -> FragmentDmetInfo {
    FragmentDmetInfo {
        local_orbitals: (out.local_orbitals != LocalOrbitals::Lowdin.name())
            .then(|| out.local_orbitals.to_owned()),
        self_consistent: None,
        reference: None,
        energy_total: out.energy_total,
        energy_electronic: out.energy_electronic,
        reference_electronic_energy: out.reference_energy,
        chemical_potential: out.chemical_potential,
        electron_error: out.electron_error,
        potential_evaluations: out.potential_evaluations,
        partitioning: match out.partitioning {
            Partitioning::Democratic => "democratic",
            Partitioning::ProjectedAmplitudes => "projected-amplitudes",
        }
        .to_owned(),
        fragments: out
            .fragments
            .iter()
            .map(|f| DmetFragmentInfo {
                atoms: one_based(&f.atoms),
                orbitals: f.orbitals,
                bath_orbitals: f.bath_orbitals,
                cluster_electrons: f.cluster_electrons,
                core_orbitals: f.core_orbitals,
                singular_values: f.singular_values.clone(),
                dropped_singular_values: f.dropped_singular_values.clone(),
                mean_field_electrons: f.mean_field_electrons,
                electrons: f.electrons,
                energy: f.energy,
                t1_diagnostic: f.t1_diagnostic,
                truncated_singular_values: truncation.then(|| f.truncated_singular_values.clone()),
                discarded_weight: truncation.then_some(f.discarded_weight),
                per_spin: None,
            })
            .collect(),
    }
}

fn projection_info(atoms: &[usize], out: &projection::ProjectionResult) -> FragmentProjectionInfo {
    FragmentProjectionInfo {
        atoms: one_based(atoms),
        energy_total: out.energy_total,
        energy_shift_corrected: out.energy_shift_corrected,
        level_shift_correction: out.level_shift_correction,
        low_level_energy: out.low_level_energy,
        low_level_subsystem_energy: out.low_level_subsystem_energy,
        embedded_mean_field_energy: out.embedded_mean_field_energy,
        correlation_energy: out.correlation_energy,
        triples_energy: out.triples_energy,
        t1_diagnostic: out.t1_diagnostic,
        density_correction: out.density_correction,
        polarization_energy: out.polarization_energy,
        subsystem_orbitals: out.subsystem_orbitals,
        environment_orbitals: out.environment_orbitals,
        subsystem_populations: out.subsystem_populations.clone(),
        localization_sweeps: out.localization_sweeps,
        scf_iterations: out.scf_iterations,
        scf_residual: out.scf_residual,
        exact_exchange: out.exact_exchange,
        level_shift: out.level_shift,
        virtual_truncation: out.virtual_truncation.as_ref().map(|kept| {
            FragmentVirtualTruncationInfo {
                shells_requested: kept.shells_requested,
                shell_sizes: kept.shell_sizes.clone(),
                retained: kept.retained,
                total: kept.total,
                environment_orbitals_removed: kept.environment_orbitals_removed,
                decoupled_remainder: kept.decoupled_remainder,
                threshold: kept.threshold,
                complete: kept.is_complete(),
            }
        }),
    }
}

/// The block a systematically improvable embedding's result carries.
fn sie_info(out: &sie::SieResult) -> FragmentSieInfo {
    FragmentSieInfo {
        bath_natural_orbital_threshold: out.bno_threshold,
        energy_total: out.energy_total,
        reference_electronic_energy: out.reference_energy,
        correlation_energy: out.correlation_energy,
        triples_energy: out.triples_energy,
        local_orbitals: out.local_orbitals.to_owned(),
        brillouin_violation: out.brillouin_violation,
        complete: out
            .fragments
            .iter()
            .all(|f| f.frozen_occupied == 0 && f.discarded_virtual == 0),
        fragments: out
            .fragments
            .iter()
            .map(|f| SieFragmentInfo {
                atoms: one_based(&f.atoms),
                orbitals: f.orbitals,
                dmet_bath_orbitals: f.dmet_bath_orbitals,
                occupied_bath_natural_orbitals: f.occupied_bath_natural_orbitals,
                virtual_bath_natural_orbitals: f.virtual_bath_natural_orbitals,
                cluster_occupied: f.cluster_occupied,
                cluster_virtual: f.cluster_virtual,
                frozen_occupied: f.frozen_occupied,
                discarded_virtual: f.discarded_virtual,
                largest_discarded_depletion: f.largest_discarded_depletion,
                largest_discarded_occupation: f.largest_discarded_occupation,
                correlation_energy: f.correlation_energy,
                triples_energy: f.triples_energy,
                cluster_correlation_energy: f.cluster_correlation_energy,
                t1_diagnostic: f.t1_diagnostic,
            })
            .collect(),
        statement: SIE_STATEMENT.to_owned(),
    }
}

fn region_info(steps: &[pipeline::Step], region: &QuantumRegion) -> FragmentRegionInfo {
    FragmentRegionInfo {
        steps: steps
            .iter()
            .map(|step| FragmentStepInfo {
                atoms: one_based(&step.atoms),
                energy: step.energy,
                change: step.change,
                orbitals: step.region.hamiltonian.one_body.rows(),
                electrons: step.region.alpha + step.region.beta,
            })
            .collect(),
        orbitals: region.hamiltonian.one_body.rows(),
        electrons: region.alpha + region.beta,
        frozen_orbitals: region.frozen_orbitals,
        core_energy: region.hamiltonian.core_energy,
        classical_energy: region.classical_energy,
        mean_field_energy: region.mean_field_energy,
        window: region.window.as_ref().map(|w| FragmentWindowInfo {
            frozen_occupied: w.frozen_occupied,
            discarded_virtuals: w.discarded_virtuals,
            mp2_outside: w.mp2_outside,
        }),
    }
}

/// The fault-tolerant resource estimate for an embedded region: the dense
/// qubitization model of an ordinary `task.active_space` resource job,
/// over the region's one- and two-body terms.
///
/// The active-space term is the window's MP2 heuristic when the region was
/// cut to one, and named as absent when it was not; `embedding_error`, the
/// pipeline's `ε_embedding`, is a term of the budget beside it, or named as
/// omitted. No factorization and no encodings: `engine.cholesky_threshold`
/// and `task.encoding` are refused with fragmentation.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-positive precision, and whatever the
/// one-norm refuses.
pub fn region_resource(
    ctx: &Ctx,
    region: &QuantumRegion,
    embedding_error: Option<&ErrorTerm>,
    precision: f64,
) -> Result<ResourceInfo> {
    ctx.check_cancelled()?;
    let h = &region.hamiltonian;
    let lambda = qemicore_resource::hamiltonian::lambda(&h.one_body, &h.two_body)?;
    let active = match &region.window {
        Some(window) => ActiveSpaceComposition::Term(Box::new(window.error.clone())),
        None => ActiveSpaceComposition::Omitted(REGION_COMPLETE),
    };
    let mut estimate = qemicore_resource::estimate_stated(
        lambda,
        precision,
        None,
        active,
        BasisComposition::Omitted(BASIS_OMITTED),
    )?;
    add_embedding(&mut estimate.budget, embedding_error);
    let physical = estimate.physical(
        &qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        crate::execute::DEFAULT_TARGET_FAILURE,
    );
    let budget_omits = crate::execute::resource_omissions(&estimate.budget, false);
    Ok(ResourceInfo {
        symmetry_shift: None,
        joint_allocation: None,
        df_allocation: None,
        df_enclosed_allocation: None,
        sparsity: None,
        spectral: None,
        orbitals: lambda.orbitals,
        system_qubits: estimate.system_qubits,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        precision,
        queries: estimate.queries,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!("{}\n{}", estimate.model, physical.model),
        precision_is_dominant: estimate.budget.precision_is_dominant(),
        encodings: Vec::new(),
        active_space: None,
        budget: Some(crate::execute::resource_budget(
            estimate.budget.budget,
            &budget_omits,
        )),
        budget_omits,
        basis: None,
        force_cost: None,
        layout: None,
        refinement: None,
    })
}

/// The embedding term in a projected budget, or its omission: the layer
/// that owns the approximation composes it (`qemicore_resource::budget`).
fn add_embedding(projected: &mut Projected, term: Option<&ErrorTerm>) {
    match term {
        Some(term) => projected.budget.push(term.clone()),
        None => projected.missing.push(EMBEDDING_OMITTED),
    }
}

/// The capabilities entry.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "one capability document, read top to bottom"
)]
pub(crate) fn capabilities() -> Value {
    serde_json::json!({
        "request": "fragmentation = {scheme, fragments | atoms | sequence, solver, \
                    bath_threshold, level_shift, window, self_consistent, \
                    correlation_potential, potential_fit, potential_convergence, \
                    max_iterations, bath_truncation, local_orbitals, virtual_shells, \
                    virtual_shell_threshold, bath_natural_orbital_threshold}; atoms numbered \
                    from one",
        "not_embedding": "the `embedding` block is external point charges; `fragmentation` \
                          is quantum embedding",
        "schemes": SCHEMES,
        "library": "qemicore_embed::{dmet, projection, pipeline}",
        "routes": {
            "energy_dmet": "task.prop = energy, scheme = dmet, fragments partitioning the \
                            molecule; solvers mean-field, casci (default), ccsd",
            "energy_dmet_open_shell": "mol.mult other than 1 with method.method = HF or UHF: \
                                       one-shot unrestricted DMET \
                                       (qemicore_embed::udmet::run_with) on the UHF \
                                       determinant, a separate Schmidt bath per spin from \
                                       each spin's density and one chemical potential; \
                                       solvers mean-field, casci (default), ccsd; Löwdin or \
                                       meta-Löwdin orbitals; fragmentation.dmet.reference = \
                                       uhf and per_spin counts on every fragment",
            "energy_projection": "task.prop = energy, scheme = projection, atoms; solvers \
                                  mean-field, mp2, casci, ccsd, ccsd(t) (default)",
            "resource": "task.prop = resource, either scheme, atoms or a nested sequence, \
                         optional window; solvers as projection, mp2 the default; the last \
                         region's Hamiltonian is the estimate's, by the dense-lambda \
                         qubitization model, and task.fcidump (--fcidump) writes it"
        },
        "low_level": "method.method = HF or RHF (HF or UHF for an open shell); \
                      method.functional or method.xc for a Kohn-Sham low level with scheme = \
                      projection only",
        "defaults": {
            "bath_threshold": DEFAULT_BATH_THRESHOLD,
            "level_shift_hartree": DEFAULT_LEVEL_SHIFT,
            "level_shift_range_hartree": [LEVEL_SHIFT_RANGE.0, LEVEL_SHIFT_RANGE.1],
            "bath_truncation": 0.0,
            "bath_truncation_range": [0.0, MAX_BATH_TRUNCATION],
            "local_orbitals": "lowdin",
        },
        "self_consistent": {
            "route": "task.prop = energy, scheme = dmet, self_consistent = true: \
                      qemicore_embed::sc_dmet::run_with, a correlation potential fitted until \
                      the low-level determinant reproduces the clusters' densities; solvers \
                      casci (default) and mean-field",
            "correlation_potential": ["full", "diagonal"],
            "potential_fit": ["fragment", "fragment+bath"],
            "defaults": {
                "correlation_potential": "full",
                "potential_fit": fit_name(DEFAULT_FIT),
                "potential_convergence_hartree": DEFAULT_POTENTIAL_CONVERGENCE,
                "max_iterations": DEFAULT_SC_ITERATIONS,
            },
            "potential_fit_default_note": "the default is fragment, which measured best; \
                                           fragment+bath is available on request",
            "ranges": {
                "potential_convergence_hartree": [0.0, MAX_POTENTIAL_CONVERGENCE],
                "max_iterations": [1, MAX_SC_ITERATIONS],
            },
            "not_converged": "refused with SCF_NO_CONV after max_iterations solves; nothing \
                              is returned unconverged",
            "result": "fragmentation.dmet.self_consistent: history, fit_residual, \
                       potential_change, one_shot_energy"
        },
        "virtual_shells": {
            "route": "task.prop = energy, scheme = projection, virtual_shells = n (at least \
                      1): qemicore_embed::projection::run_concentric — the correlated solver \
                      (mp2, casci, ccsd, ccsd(t)) sees the subsystem's occupied orbitals and \
                      the first n shells of a concentric localisation of its virtual \
                      orbitals (Claudino and Mayhall), counted from the zeroth; absent, \
                      projection::run with every virtual orbital, bit for bit the job it was",
            "threshold": {
                "field": "virtual_shell_threshold",
                "default": DEFAULT_SHELL_THRESHOLD,
                "range": "(0, 1e-2]",
                "written_back": "with virtual_shells, and only then"
            },
            "result": "fragmentation.projection.virtual_truncation: shells_requested, \
                       shell_sizes, retained, total, environment_orbitals_removed, \
                       decoupled_remainder, threshold, complete",
            "limit": "the environment's level-shifted orbitals are removed from the \
                      correlated space, so with every shell kept the energy differs from the \
                      untruncated job's by their contribution, of order 1/level_shift; \
                      enough shells always return the whole virtual space",
            "unverified": "the coupling of each new shell to the last shell only, and the \
                           treatment of a decoupled kernel, follow the Q-Chem manual's \
                           account; the JCTC article was not read",
            "plan": "memory adds projection::concentric_workspace_bytes",
            "refused": "scheme = dmet, task.prop = resource, the mean-field solver, \
                        virtual_shells = 0, a threshold outside (0, 1e-2], and \
                        virtual_shell_threshold without virtual_shells"
        },
        "systematically_improvable": {
            "route": "task.prop = energy, scheme = dmet, fragments, \
                      bath_natural_orbital_threshold in [0, 1]: \
                      qemicore_embed::sie::run_with (Nusspickel and Booth) on a closed-shell \
                      Hartree-Fock reference in Löwdin orbitals — each fragment's Schmidt \
                      bath grown by the environment's MP2 bath natural orbitals above the \
                      threshold; 0 keeps the whole environment",
            "solvers": ["mp2", "ccsd", "ccsd(t)"],
            "default_solver": "ccsd",
            "level": "SIE[solver-in-HF]/basis",
            "result": "fragmentation.sie: the threshold, the correlation and (T) energies, \
                       complete, and per fragment the DMET bath, the bath natural orbitals \
                       added, the cluster's occupied and virtual counts, what was frozen and \
                       discarded with the largest occupation left outside, and its share of \
                       the energy",
            "statement": SIE_STATEMENT,
            "embedding_error": "a zero bound when every cluster is the whole molecule; \
                                otherwise omitted and warned as EMBEDDING_ERROR_UNESTIMATED",
            "plan": "memory is sie::workspace_bytes in place of the DMET workspace",
            "refused": "self_consistent = true, bath_truncation, local_orbitals other than \
                        lowdin, an open shell (unrestricted DMET), the mean-field and casci \
                        solvers, scheme = projection, task.prop = resource (the pipeline), a \
                        threshold outside [0, 1]; periodic DMET and QDET are other routes \
                        and do not read the member"
        },
        "measured": EMBEDDING_FINDINGS,
        "bath_truncation": "DMET energy: bath orbitals with singular values in \
                            (bath_threshold, bath_truncation] discarded and the environment \
                            rounded; fragments report truncated_singular_values and \
                            discarded_weight",
        "local_orbitals": {
            "values": ["lowdin", "iao", "meta_lowdin"],
            "iao": "DMET energy: intrinsic atomic orbitals against the vendored STO-3G (no \
                    MINAO table is vendored); above a minimal basis the completion of each \
                    atom's space is this code's own construction; warned as \
                    DMET_INTRINSIC_ORBITALS_STO3G",
            "meta_lowdin": "DMET energy, closed or open shell: core, valence and outer \
                            functions orthogonalised in three stages, the split from the \
                            vendored STO-3G's shell counts, H to Ar; the published \
                            atomic-natural-orbital pre-orthogonalisation is omitted (no ANO \
                            basis is vendored); warned as DMET_META_LOWDIN_NO_ANO"
        },
        "canonical_identity": "bath_truncation is written into the canonical document only \
                               when not zero, local_orbitals only when not lowdin, \
                               self_consistent with its settings only when true, and \
                               virtual_shells (with its threshold) and \
                               bath_natural_orbital_threshold only when given: a job without \
                               them keeps its run id",
        "result": "fragmentation (dmet | projection | region); resource for task.prop = \
                   resource",
        "embedding_error": "a zero bound when the region is the whole molecule (or DMET with \
                            the mean-field solver); the pipeline's heuristic energy change \
                            between the last two steps of a sequence in a Hartree-Fock \
                            environment with a correlated solver; otherwise omitted and \
                            warned as EMBEDDING_ERROR_UNESTIMATED",
        "warning_codes": [WARNING, IAO_WARNING, META_LOWDIN_WARNING],
        "plan": {
            "memory": "8 n^4 dense integrals, the SCF workspace and the scheme's own \
                       workspace function; one more n^4 for a resource job's region",
            "cost": "explicit unknown"
        },
        "unsupported": [
            "open shells outside a one-shot DMET energy (projection, the resource pipeline), \
             ROHF, and for open shells self_consistent, bath_truncation, iao and the mp2 and \
             ccsd(t) solvers",
            "method.ecp and ECP methods", "method.nuclei and X2C methods", "cell",
            "external point charges (embedding)", "solvent models",
            "basis-set ladders", "task.target and task.budget",
            "every task.prop but energy and resource",
            "every export but a resource job's task.fcidump",
            "task.active_space (use fragmentation.window)",
            "engine.cholesky_threshold, density fitting, task.encoding",
            "DMET on a Kohn-Sham reference", "DMET with mp2 or ccsd(t)",
            "self-consistent DMET with ccsd, ccsd(t) or mp2",
            "self_consistent with scheme = projection or task.prop = resource",
            "bath_truncation and local_orbitals with scheme = projection or task.prop = \
             resource (the pipeline takes neither)"
        ],
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}
