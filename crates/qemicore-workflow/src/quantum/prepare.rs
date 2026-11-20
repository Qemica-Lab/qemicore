//! The prepare verb: a fermionic Hamiltonian and a state specification become
//! an initial state for phase estimation.
//!
//! # What a state specification is
//!
//! A [`StateSpec`] names a state of the Hamiltonian's own particle sector by
//! how it is obtained: the determinant that fills the lowest orbitals
//! (`hf`), the first-order state built on it (`mp2`), the leading
//! determinants of a classical CI vector (`ci`), the matrix-product state of
//! a native DMRG run (`mps`), or a list the caller supplies
//! (`determinants`). The state is a function of the Hamiltonian and the
//! specification alone — the DMRG seed is a field of the specification — so
//! the same specification names the same state to every verb that takes one.
//! [`build_state`] is that one code path: the estimate and solve verbs and
//! the compile verb's initial state call it and nothing else.
//!
//! # What this module does and does not compute
//!
//! Every state is made by its own crate: `qemicore_corr::casci` and
//! `qemicore_corr::sci` for the CI vectors, `qemicore_stateprep::dmrg` for
//! the matrix-product state, `qemicore_stateprep::expansion` for the
//! truncation, `sum_of_slaters` and `mps_prep` for the circuits, `overlap`
//! and `entropy` for the analyses. Two things are formed here because no
//! crate below forms them from a dump: the closed-shell Fock matrix of the
//! aufbau determinant, `F_pq = h_pq + Σ_i [2(pq|ii) − (pi|iq)]`, which decides
//! whether the dump is in canonical Hartree–Fock orbitals; and, when it is,
//! the first-order amplitudes `T_ij^ab = (ia|jb)/(ε_i + ε_j − ε_a − ε_b)` in
//! the layout `qemicore_stateprep::expansion::closed_shell_doubles` documents.
//!
//! # Energies
//!
//! [`StateDoc::energy`] is `⟨ψ|H|ψ⟩` of the state that is returned — after
//! truncation, with the core energy when the request includes it. For a
//! determinant expansion it is evaluated by `qemicore_stateprep::overlap` from
//! the action of the Hamiltonian on the determinants; for a matrix-product
//! state it is the energy the DMRG contracts after its last sweep. The energy
//! a classical solver reported for the state *before* truncation is in
//! [`StateDoc::source`], beside it and never in place of it.
//!
//! # Conventions
//!
//! Spin orbital `2p` is the α and `2p + 1` the β spin of spatial orbital `p`,
//! and spin orbital `j` is qubit `j`. A determinant is written as a string
//! of `0` and `1` in which character `j` is spin orbital `j`, the way the
//! compile verb writes a basis state, and as the integer `Σ_j bit_j·2^j`.
//! The circuit of a matrix-product state prepares the register of the
//! state's *site order*; with an `ordering` other than the identity that is
//! not the register the Hamiltonian is mapped on, and the result says so.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::{casci, sci};
use qemicore_interop::fcidump;
use qemicore_ops::Complex;
use qemicore_qir::Circuit;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_stateprep::expansion::{Truncated, closed_shell_doubles, mp2_inspired};
use qemicore_stateprep::overlap::{self, Kind, Trial};
use qemicore_stateprep::{
    Expansion, GateCounts, Mps, System, dmrg, entropy, exact, mps_prep, sum_of_slaters, system,
};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use serde::{Deserialize, Serialize};

use super::compile::{ExportsDoc, RegisterDoc, exported};
use super::{
    CircuitFormat, DumpHeader, FCIDUMP_MAPPING, LoadedOperator, OperatorFormat, OperatorSource,
    dump_operator, invalid, resolve_operator,
};

/// Largest off-diagonal element of the closed-shell Fock matrix, in Hartree,
/// a dump in canonical Hartree–Fock orbitals may carry.
///
/// An occupied–virtual element `F_ia` this size contributes singles of
/// amplitude `F_ia/(ε_i − ε_a)` that the first-order state leaves out, and an
/// element inside either block mixes orbitals whose energies the amplitudes
/// are divided by; at `1e-6` both effects are below `1e-11` in weight for a
/// gap of a tenth of a Hartree. A dump written with fewer digits than that
/// is refused, not accepted on a looser reading.
pub const CANONICAL_TOLERANCE: f64 = 1e-6;

// ───────────────────────────── the request ─────────────────────────────

fn default_max_determinants() -> usize {
    sum_of_slaters::MAX_DETERMINANTS
}

fn default_max_bond() -> usize {
    dmrg::DEFAULT_MAX_BOND
}

fn default_cutoff() -> f64 {
    dmrg::Options::default().cutoff
}

fn default_sweeps() -> usize {
    dmrg::DEFAULT_MAX_SWEEPS
}

fn default_energy_tolerance() -> f64 {
    dmrg::DEFAULT_ENERGY_TOLERANCE
}

fn default_epsilon2() -> f64 {
    sci::Settings::default().epsilon_perturbative
}

/// The classical solver a `ci` state is cut from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CiSource {
    /// The ground vector of the whole sector, by `qemicore_corr::casci`.
    Casci {},
    /// The variational vector of a selected CI, by `qemicore_corr::sci` with
    /// the heat-bath criterion from the aufbau determinant.
    Sci {
        /// `ε₁`, in Hartree: the selection threshold.
        epsilon1: f64,
        /// `ε₂`, in Hartree: the screen of the perturbative stage; the
        /// default of `qemicore_corr::sci`.
        #[serde(default = "default_epsilon2")]
        epsilon2: f64,
    },
}

/// One determinant of a caller-supplied state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeterminantTerm {
    /// The occupation: one `0` or `1` per spin orbital, character `j` for
    /// spin orbital `j`.
    pub bits: String,
    /// Its amplitude.
    pub coefficient: f64,
}

/// A state, named by how it is obtained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateSpec {
    /// The determinant that fills the lowest α and β orbitals in the dump's
    /// order: the Hartree–Fock state when the dump is in canonical,
    /// energy-ordered orbitals, which the result reports and does not assume.
    Hf {},
    /// The first-order state on the aufbau determinant, cut to its leading
    /// determinants. Refused unless the dump is a closed shell in canonical
    /// Hartree–Fock orbitals to [`CANONICAL_TOLERANCE`].
    Mp2 {
        /// Most determinants kept; resolved to the ceiling of
        /// `qemicore_stateprep::sum_of_slaters`.
        #[serde(default = "default_max_determinants")]
        max_determinants: usize,
    },
    /// The leading determinants of a classical CI vector.
    Ci {
        /// The solver that produces the vector.
        source: CiSource,
        /// Most determinants kept; resolved to the ceiling of
        /// `qemicore_stateprep::sum_of_slaters`.
        #[serde(default = "default_max_determinants")]
        max_determinants: usize,
    },
    /// The matrix-product state of a native two-site DMRG run.
    Mps {
        /// Most states kept on a bond; the default of
        /// `qemicore_stateprep::dmrg`.
        #[serde(default = "default_max_bond")]
        max_bond: usize,
        /// Fraction of the squared norm below which a singular value is
        /// discarded as well.
        #[serde(default = "default_cutoff")]
        cutoff: f64,
        /// Sweeps after which the run stops, converged or not.
        #[serde(default = "default_sweeps")]
        sweeps: usize,
        /// Change in the sweep energy below which the run is converged.
        #[serde(default = "default_energy_tolerance")]
        energy_tolerance: f64,
        /// The orbital each site holds; `null` is the dump's order, and an
        /// explicit identity is resolved to `null`.
        #[serde(default)]
        ordering: Option<Vec<usize>>,
        /// Seed of the random starting state.
        #[serde(default)]
        seed: u64,
    },
    /// A determinant expansion the caller supplies, taken as given: it must
    /// lie in the dump's sector and be normalised, and is never rescaled.
    Determinants {
        /// The determinants and their amplitudes.
        terms: Vec<DeterminantTerm>,
    },
}

impl StateSpec {
    /// The name the result and the capability document spell it by.
    pub(super) const fn name(&self) -> &'static str {
        match self {
            Self::Hf {} => "hf",
            Self::Mp2 { .. } => "mp2",
            Self::Ci { .. } => "ci",
            Self::Mps { .. } => "mps",
            Self::Determinants { .. } => "determinants",
        }
    }

    /// Whether the state is a matrix-product state whose sites are not in
    /// the dump's orbital order.
    pub(super) const fn reordered(&self) -> bool {
        matches!(
            self,
            Self::Mps {
                ordering: Some(_),
                ..
            }
        )
    }
}

/// How the overlap of the state with the ground state is analysed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OverlapSpec {
    /// Confidence of the repetition count, in `(0, 1)`.
    pub confidence: f64,
    /// Diagonalise the sector when it is within the ceiling of
    /// `qemicore_stateprep::exact`.
    pub exact: bool,
    /// A lower bound on the ground energy of the sector, core included.
    pub ground_lower_bound: Option<f64>,
    /// A lower bound on the first excited level of the sector.
    pub excited_lower_bound: Option<f64>,
    /// An estimate of the ground energy.
    pub ground_estimate: Option<f64>,
    /// An estimate of the gap to the first excited level.
    pub gap_estimate: Option<f64>,
    /// Who analyses the overlap when not `qemicore_stateprep::overlap`
    /// itself: `"learned:v1"` or an injected
    /// `"external:<id>@<version>"`, through the `OverlapEstimator` boundary,
    /// which holds every figure but the estimate to the deterministic
    /// analysis. In the identity; `"default"` is resolved to absence. The
    /// decision is recorded in the result's `decisions`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

impl Default for OverlapSpec {
    fn default() -> Self {
        let options = overlap::Options::default();
        Self {
            confidence: options.confidence,
            exact: options.exact,
            ground_lower_bound: None,
            excited_lower_bound: None,
            ground_estimate: None,
            gap_estimate: None,
            provider: None,
        }
    }
}

/// The prepare verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepare {
    /// The fermionic Hamiltonian: an FCIDUMP.
    pub hamiltonian: OperatorSource,
    /// The state to prepare.
    pub state: StateSpec,
    /// Whether the state is lowered to a preparation circuit.
    #[serde(default)]
    pub circuit: bool,
    /// The formats to write the circuit in; resolved to sorted order without
    /// repeats, and refused without `circuit`.
    #[serde(default)]
    pub export: Vec<CircuitFormat>,
    /// The QIR version of a `qir` export, as on the compile verb: `1` or
    /// `2`, resolved to `1` when `qir` is exported and refused when it is
    /// not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
    /// The overlap analysis; `null` reports the energy and variance alone.
    #[serde(default)]
    pub overlap: Option<OverlapSpec>,
    /// Orbital entropies, mutual information and natural occupations; for a
    /// matrix-product state only.
    #[serde(default)]
    pub entropies: bool,
}

// ───────────────────────────── resolution ─────────────────────────────

/// Resolve the Hamiltonian of a verb that needs fermion modes.
pub(super) fn resolve_fermion(source: &mut OperatorSource, field: &str, why: &str) -> Result<()> {
    if source.format != OperatorFormat::Fcidump {
        return Err(invalid(
            field,
            format!(
                "{why} needs orbitals, electrons and a spin sector, which an FCIDUMP states and \
                 an operator text does not; give `format: fcidump`"
            ),
        ));
    }
    resolve_operator(source, field)
}

/// Check a state specification and write its one data-independent default in.
pub(super) fn resolve_state_spec(spec: &mut StateSpec, field: &str) -> Result<()> {
    let ceiling = sum_of_slaters::MAX_DETERMINANTS;
    match spec {
        StateSpec::Hf {} => {}
        StateSpec::Mp2 { max_determinants }
        | StateSpec::Ci {
            max_determinants, ..
        } => {
            if *max_determinants == 0 || *max_determinants > ceiling {
                return Err(invalid(
                    &format!("{field}.max_determinants"),
                    format!(
                        "{max_determinants} is not between 1 and {ceiling}, the most determinants \
                         qemicore_stateprep::sum_of_slaters prepares"
                    ),
                ));
            }
        }
        StateSpec::Mps { ordering, .. } => {
            if ordering
                .as_ref()
                .is_some_and(|order| order.iter().enumerate().all(|(site, &p)| site == p))
            {
                *ordering = None;
            }
        }
        StateSpec::Determinants { terms } => {
            if terms.is_empty() || terms.len() > ceiling {
                return Err(invalid(
                    &format!("{field}.terms"),
                    format!(
                        "{} determinants are not between 1 and {ceiling}, the most \
                         qemicore_stateprep::sum_of_slaters prepares",
                        terms.len()
                    ),
                ));
            }
            if let Some(term) = terms.iter().find(|term| {
                term.bits.is_empty()
                    || term.bits.len() > 2 * system::MAX_ORBITALS
                    || !term.bits.bytes().all(|b| b == b'0' || b == b'1')
            }) {
                return Err(invalid(
                    &format!("{field}.terms"),
                    format!(
                        "{:?} is not a string of 0 and 1, one per spin orbital and at most {}",
                        term.bits,
                        2 * system::MAX_ORBITALS
                    ),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn resolve_prepare(prepare: &mut Prepare) -> Result<()> {
    resolve_fermion(
        &mut prepare.hamiltonian,
        "prepare.hamiltonian",
        "a state specification",
    )?;
    resolve_state_spec(&mut prepare.state, "prepare.state")?;
    if !prepare.circuit && !prepare.export.is_empty() {
        return Err(invalid(
            "prepare.export",
            "formats were named for a circuit that was not asked for; set `circuit: true`",
        ));
    }
    if prepare.entropies && !matches!(prepare.state, StateSpec::Mps { .. }) {
        return Err(invalid(
            "prepare.entropies",
            format!(
                "orbital entropies are read from a matrix-product state; the state is `{}` — ask \
                 for `kind: mps`",
                prepare.state.name()
            ),
        ));
    }
    if let Some(spec) = prepare.overlap.as_mut()
        && let Some(name) = spec.provider.as_deref()
    {
        use qemicore_common::schema::providers::{DEFAULT_PROVIDER, well_formed};
        if !well_formed(name) {
            return Err(invalid(
                "prepare.overlap.provider",
                format!(
                    "{name:?} is not a provider name: \"default\", \"learned:<version>\" or \
                     \"external:<id>@<version>\""
                ),
            ));
        }
        if name == DEFAULT_PROVIDER {
            spec.provider = None;
        }
    }
    prepare.export.sort_unstable();
    prepare.export.dedup();
    super::resolve_qir_version(
        &mut prepare.qir_version,
        prepare.export.contains(&CircuitFormat::Qir),
        "prepare.qir_version",
    )
}

// ───────────────────────────── the result ─────────────────────────────

/// What the FCIDUMP held.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FermionDoc {
    /// The format it was read from.
    pub format: OperatorFormat,
    /// `NORB`.
    pub orbitals: usize,
    /// `NELEC`.
    pub electrons: usize,
    /// `MS2`.
    pub ms2: i32,
    /// Number of α electrons, `(NELEC + MS2)/2`.
    pub alpha: usize,
    /// Number of β electrons.
    pub beta: usize,
    /// The core energy of the file.
    pub core_energy: f64,
    /// Whether that energy is in every energy of the result.
    pub core_energy_included: bool,
    /// Width of the Jordan–Wigner register, `2·NORB`.
    pub qubits: usize,
    /// Number of determinants in the `(N_α, N_β)` sector.
    pub sector_dimension: u64,
    /// How spin orbitals become qubits.
    pub mapping: &'static str,
}

/// A determinant, spelled both ways.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeterminantRef {
    /// Character `j` is spin orbital `j`.
    pub bits: String,
    /// `Σ_j bit_j·2^j`.
    pub index: u64,
}

/// A determinant of a state and its amplitude.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeterminantDoc {
    /// Character `j` is spin orbital `j`.
    pub bits: String,
    /// `Σ_j bit_j·2^j`.
    pub index: u64,
    /// The amplitude of that Jordan–Wigner basis state.
    pub coefficient: f64,
}

/// The closed-shell Fock matrix of the aufbau determinant, read for whether
/// the dump is in canonical Hartree–Fock orbitals.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FockDoc {
    /// The diagonal `F_pp`: the orbital energies if the dump is canonical.
    pub orbital_energies: Vec<f64>,
    /// Largest `|F_pq|`, `p ≠ q`.
    pub max_off_diagonal: f64,
    /// [`CANONICAL_TOLERANCE`], which it is held to.
    pub tolerance: f64,
    /// Whether every occupied orbital lies below every virtual one.
    pub aufbau: bool,
    /// Whether both hold: the determinant is then the Hartree–Fock state.
    pub canonical: bool,
}

/// The reference determinant of an `hf` or `mp2` state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReferenceDoc {
    /// The determinant that fills the lowest α and β orbitals.
    pub determinant: DeterminantRef,
    /// The Fock check, for a closed shell; `null` for an open shell, where
    /// it is not made.
    pub fock: Option<FockDoc>,
}

/// What cutting an expansion to its leading determinants cost.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CutDoc {
    /// The most determinants the specification allows.
    pub max_determinants: usize,
    /// Determinants of the vector before the cut.
    pub source_determinants: usize,
    /// Determinants kept.
    pub kept_determinants: usize,
    /// Squared norm of the vector before the cut.
    pub source_norm_squared: f64,
    /// Fraction of it the kept determinants carry.
    pub kept_weight: f64,
    /// Fraction discarded; the kept determinants are then normalised to one.
    pub dropped_weight: f64,
}

/// One sweep of a DMRG run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepDoc {
    /// Local eigenvalue at the last pair of sites, before that pair was
    /// truncated; not variational.
    pub energy: f64,
    /// Largest fraction of the squared norm discarded at any one bond.
    pub discarded_weight: f64,
    /// Sum of the discarded fractions over every split of the sweep.
    pub total_discarded_weight: f64,
    /// Largest bond dimension after the sweep.
    pub max_bond: usize,
    /// Largest residual norm a local eigenproblem was left with.
    pub worst_residual: f64,
    /// Whether every local eigenproblem converged.
    pub local_converged: bool,
}

/// What the classical solver behind a state reported.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "solver", rename_all = "snake_case")]
pub enum SourceDoc {
    /// First-order amplitudes on a canonical closed shell.
    Mp2 {
        /// Spin-orbital double excitations with a non-zero amplitude.
        doubles: usize,
        /// Smallest `ε_a + ε_b − ε_i − ε_j`, in Hartree; `null` when there
        /// is no double excitation.
        smallest_denominator: Option<f64>,
    },
    /// `qemicore_corr::casci`.
    Casci {
        /// Determinants in the sector.
        dimension: usize,
        /// The ground energy of the sector, core included as the request
        /// asks: the energy of the vector before any cut.
        energy: f64,
        /// Measured eigen-residual norm.
        residual_norm: f64,
    },
    /// `qemicore_corr::sci`.
    Sci {
        /// Determinants selected.
        dimension: usize,
        /// Determinants in the sector.
        sector_dimension: u64,
        /// Whether every determinant of the sector was selected.
        complete: bool,
        /// Variational energy of the selected space: the energy of the
        /// vector before any cut.
        energy_variational: f64,
        /// The Epstein–Nesbet second-order correction.
        energy_pt2: f64,
        /// Their sum. It is not the energy of any state that is prepared.
        energy_total: f64,
        /// Selection iterations.
        iterations: usize,
        /// `⟨S²⟩` of the variational state.
        spin_squared: f64,
        /// Residual norm of the final diagonalisation.
        residual_norm: f64,
    },
    /// `qemicore_stateprep::dmrg`.
    Dmrg {
        /// Whether the sweep energy settled with every local eigenproblem
        /// converged. Not a certificate of the ground state.
        converged: bool,
        /// Largest bond dimension of the Hamiltonian's operator.
        operator_bond: usize,
        /// The bond dimensions of the state, left to right.
        bond_dimensions: Vec<usize>,
        /// The orbital each site holds.
        ordering: Vec<usize>,
        /// One record per sweep, in order.
        sweeps: Vec<SweepDoc>,
    },
}

/// A figure of the overlap analysis and what kind of statement it is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FigureDoc {
    /// The figure.
    pub value: f64,
    /// `exact`, `lower_bound` or `estimate`.
    pub kind: &'static str,
}

/// The exact spectrum of the sector and the state's place in it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExactDoc {
    /// The ground energy of the sector.
    pub ground_energy: f64,
    /// The next level of the sector; `null` for a sector of one state.
    pub excited_energy: Option<f64>,
    /// Whether the two lowest levels coincide.
    pub degenerate: bool,
    /// `|⟨ψ₀|ψ⟩|²`; for a degenerate level, the weight in the two lowest
    /// states found.
    pub overlap: FigureDoc,
}

/// The repetitions phase estimation needs, from the best overlap figure.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RepetitionsDoc {
    /// The overlap the counts were computed from.
    pub success_probability: f64,
    /// What kind of figure that is; a lower bound on the overlap gives upper
    /// bounds on the counts.
    pub kind: &'static str,
    /// `1/p`: runs per success on average.
    pub expected_repetitions: f64,
    /// The confidence the next count is for.
    pub confidence: f64,
    /// Runs for at least one success with that confidence.
    pub repetitions_for_confidence: f64,
}

/// The report of `qemicore_stateprep::overlap`, field for field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OverlapDoc {
    /// Determinants the state was analysed as.
    pub determinants: usize,
    /// `⟨ψ|ψ⟩`.
    pub norm_squared: FigureDoc,
    /// `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`.
    pub energy: FigureDoc,
    /// `⟨ψ|H²|ψ⟩/⟨ψ|ψ⟩ − E²`.
    pub variance: FigureDoc,
    /// The exact spectrum and overlap, when the sector was diagonalised.
    pub exact: Option<ExactDoc>,
    /// The Eckart bound, when both spectral bounds were supplied and the
    /// energy lies below the excited one. A negative value says nothing.
    pub eckart_bound: Option<FigureDoc>,
    /// The variance bound, when the excited bound was supplied.
    pub variance_bound: Option<FigureDoc>,
    /// The Eckart expression with the estimated ground energy and gap, or
    /// an overlap provider's estimate.
    pub estimate: Option<FigureDoc>,
    /// The interval an overlap provider states around its estimate: a
    /// coverage statement over its calibration, never a bound. Absent when
    /// none was stated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimate_interval: Option<[f64; 2]>,
    /// The repetition counts; `null` when no figure is positive.
    pub qpe: Option<RepetitionsDoc>,
    /// What the bounds rest on.
    pub note: &'static str,
    /// The Hamiltonian's invariants a learned overlap estimate reads beside
    /// the exact overlap it is retrained on (`qemicore_ai::flywheel`).
    /// Additive: present only when the sector was diagonalised for a state
    /// of one determinant, so every other document is the bytes it was
    /// before the member existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub descriptors: Option<DescriptorsDoc>,
}

/// Invariants of the Hamiltonian a trial state was analysed in
/// ([`OverlapDoc::descriptors`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DescriptorsDoc {
    /// Eigenvalues of the one-body matrix `h_pq`, ascending.
    pub one_body_levels: Vec<f64>,
    /// `‖(pq|rs)‖_F` over all `n⁴` elements, which no orbital rotation
    /// changes.
    pub two_body_norm: f64,
}

/// A state, as every verb that takes a specification reports it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StateDoc {
    /// The kind of the specification.
    pub kind: &'static str,
    /// Spatial orbitals.
    pub orbitals: usize,
    /// α electrons.
    pub alpha: usize,
    /// β electrons.
    pub beta: usize,
    /// `⟨ψ|H|ψ⟩` of the state as returned, core energy as the request asks.
    pub energy: f64,
    /// `⟨ψ|H²|ψ⟩ − E²`, where it was evaluated: for a determinant expansion
    /// always, for a matrix-product state with the overlap analysis.
    pub variance: Option<f64>,
    /// The reference determinant, for `hf` and `mp2`.
    pub reference: Option<ReferenceDoc>,
    /// What the classical solver behind the state reported.
    pub source: Option<SourceDoc>,
    /// What the cut to the leading determinants cost, for `mp2` and `ci`.
    pub cut: Option<CutDoc>,
    /// The determinants of an expansion, heaviest first and ties in
    /// ascending order of the integer; `null` for a matrix-product state.
    pub determinants: Option<Vec<DeterminantDoc>>,
    /// The overlap analysis, when it was asked for.
    pub overlap: Option<OverlapDoc>,
}

/// Orbital entropies of a matrix-product state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EntropiesDoc {
    /// Number of orbitals `n`; every array is in the dump's orbital labels.
    pub orbitals: usize,
    /// For each orbital, the probabilities of empty, α, β, doubly occupied.
    pub occupations: Vec<[f64; 4]>,
    /// `s(1)_p`, natural logarithm.
    pub one_orbital: Vec<f64>,
    /// `s(2)_pq`, flat at `p·n + q`; the diagonal holds `s(1)_p`.
    pub two_orbital: Vec<f64>,
    /// `I_pq = ½(s(1)_p + s(1)_q − s(2)_pq)`, flat at `p·n + q`.
    pub mutual_information: Vec<f64>,
    /// `Σ_p s(1)_p`.
    pub total: f64,
    /// Eigenvalues of the spin-summed one-particle density, descending.
    pub natural_occupations: Vec<f64>,
}

/// Gate counts of a preparation circuit as emitted, before any optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PreparationGatesDoc {
    /// Every instruction.
    pub total: usize,
    /// Arbitrary-angle rotations.
    pub rotations: usize,
    /// One-qubit gates that are not rotations.
    pub one_qubit: usize,
    /// Two-qubit gates.
    pub two_qubit: usize,
    /// Toffoli-class three-qubit gates.
    pub toffoli: usize,
    /// Circuit depth.
    pub depth: usize,
}

impl From<GateCounts> for PreparationGatesDoc {
    fn from(counts: GateCounts) -> Self {
        Self {
            total: counts.total,
            rotations: counts.rotations,
            one_qubit: counts.one_qubit,
            two_qubit: counts.two_qubit,
            toffoli: counts.toffoli,
            depth: counts.depth,
        }
    }
}

/// The preparation circuit of a state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PreparationCircuitDoc {
    /// `sum_of_slaters` or `mps_prep`: the module that lowered it.
    pub construction: &'static str,
    /// Number of qubits, ancillas included.
    pub qubits: usize,
    /// The registers, in qubit order: `system`, then `index`, `flag` and
    /// `scratch` for a sum of determinants, or `bond` and `scratch` for a
    /// matrix-product state. Every register but `system` returns to `|0⟩`.
    pub registers: Vec<RegisterDoc>,
    /// Gate counts of the circuit as emitted.
    pub gates: PreparationGatesDoc,
    /// The determinant each index value carries, in the order written.
    pub order: Option<Vec<DeterminantRef>>,
    /// The system qubits that tell a determinant from the others.
    pub discriminating_qubits: Option<Vec<usize>>,
    /// The bond dimensions of the state that was prepared.
    pub bond_dimensions: Option<Vec<usize>>,
    /// The orbital each pair of system qubits holds: site `k` is qubits `2k`
    /// and `2k + 1`. Anything but `0, 1, 2, …` is not the register of the
    /// Hamiltonian's Jordan–Wigner mapping.
    pub ordering: Option<Vec<usize>>,
    /// Householder reflections emitted.
    pub reflections: Option<usize>,
    /// The circuit as text.
    pub exports: ExportsDoc,
}

/// What a prepare produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PrepareData {
    /// What the FCIDUMP held.
    pub hamiltonian: FermionDoc,
    /// The state.
    pub state: StateDoc,
    /// Orbital entropies, when asked for.
    pub entropies: Option<EntropiesDoc>,
    /// The preparation circuit, when asked for.
    pub circuit: Option<PreparationCircuitDoc>,
}

// ───────────────────────────── the Hamiltonian ─────────────────────────────

/// A dump as the state-preparation layer reads it.
pub(super) struct Fermion {
    /// The Hamiltonian and its sector, core energy as the request asks.
    pub(super) system: System,
    /// What the dump held.
    pub(super) doc: FermionDoc,
}

/// Read a resolved FCIDUMP source into a [`System`].
pub(super) fn load_fermion(ctx: &Ctx, source: &OperatorSource) -> Result<Fermion> {
    let dump = fcidump::run(ctx, &source.text)?;
    let orbitals = dump.orbitals;
    if orbitals > system::MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("a state on the {orbitals} orbitals of this FCIDUMP"),
            hint: Some(format!(
                "qemicore_stateprep::system::MAX_ORBITALS is {}: a determinant is one 64-bit \
                 word of interleaved occupation bits",
                system::MAX_ORBITALS
            )),
        });
    }
    let included = source.core_energy.unwrap_or(true);
    let (alpha, beta) = (dump.alpha(), dump.beta());
    let doc = FermionDoc {
        format: OperatorFormat::Fcidump,
        orbitals,
        electrons: dump.electrons,
        ms2: dump.ms2,
        alpha,
        beta,
        core_energy: dump.core_energy,
        core_energy_included: included,
        qubits: 2 * orbitals,
        sector_dimension: u64::try_from(exact::sector_dimension(orbitals, alpha, beta))
            .unwrap_or(u64::MAX),
        mapping: FCIDUMP_MAPPING,
    };
    let system = System {
        one_body: dump.one_body,
        two_body: dump.two_body,
        core_energy: if included { dump.core_energy } else { 0.0 },
        alpha,
        beta,
    };
    system.validate(ctx)?;
    Ok(Fermion { system, doc })
}

/// The Jordan–Wigner operator of a dump that was read by [`load_fermion`].
pub(super) fn qubit_operator(fermion: &Fermion) -> Result<LoadedOperator> {
    dump_operator(
        &fermion.system.one_body,
        &fermion.system.two_body,
        &DumpHeader {
            orbitals: fermion.doc.orbitals,
            electrons: fermion.doc.electrons,
            ms2: fermion.doc.ms2,
            core_energy: fermion.doc.core_energy,
            included: fermion.doc.core_energy_included,
        },
    )
}

// ───────────────────────────── the state ─────────────────────────────

/// A state as the layers below hold it.
pub(super) enum Held {
    /// A determinant expansion, normalised.
    Expansion(Expansion),
    /// A matrix-product state.
    Mps(Mps),
}

/// A state and what the result says about it.
pub(super) struct Built {
    pub(super) held: Held,
    pub(super) doc: StateDoc,
}

/// A determinant as the string of its spin orbitals.
fn spell(bits: u64, spin_orbitals: usize) -> String {
    (0..spin_orbitals)
        .map(|j| if bits >> j & 1 == 1 { '1' } else { '0' })
        .collect()
}

fn determinant_ref(bits: u64, spin_orbitals: usize) -> DeterminantRef {
    DeterminantRef {
        bits: spell(bits, spin_orbitals),
        index: bits,
    }
}

const fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Exact => "exact",
        Kind::LowerBound => "lower_bound",
        Kind::Estimate => "estimate",
    }
}

/// The closed-shell Fock matrix of the determinant that fills the lowest
/// `occupied` orbitals, and what it says about the dump.
fn fock(system: &System, occupied: usize) -> FockDoc {
    let n = system.orbitals();
    let g = |p: usize, q: usize, r: usize, s: usize| system.two_body[((p * n + q) * n + r) * n + s];
    let element = |p: usize, q: usize| {
        (0..occupied).fold(system.one_body.get(p, q), |acc, i| {
            acc + 2.0f64.mul_add(g(p, q, i, i), -g(p, i, i, q))
        })
    };
    let orbital_energies: Vec<f64> = (0..n).map(|p| element(p, p)).collect();
    let mut max_off_diagonal: f64 = 0.0;
    for p in 0..n {
        for q in (0..n).filter(|&q| q != p) {
            max_off_diagonal = max_off_diagonal.max(element(p, q).abs());
        }
    }
    let highest_occupied = orbital_energies[..occupied]
        .iter()
        .fold(f64::NEG_INFINITY, |acc, e| acc.max(*e));
    let lowest_virtual = orbital_energies[occupied..]
        .iter()
        .fold(f64::INFINITY, |acc, e| acc.min(*e));
    let aufbau = highest_occupied < lowest_virtual;
    FockDoc {
        orbital_energies,
        max_off_diagonal,
        tolerance: CANONICAL_TOLERANCE,
        aufbau,
        canonical: aufbau && max_off_diagonal <= CANONICAL_TOLERANCE,
    }
}

fn reference(system: &System) -> Result<(Expansion, ReferenceDoc)> {
    let n = system.orbitals();
    let state = Expansion::hartree_fock(n, system.alpha, system.beta)?;
    let doc = ReferenceDoc {
        determinant: determinant_ref(state.determinants()[0], 2 * n),
        fock: (system.alpha == system.beta).then(|| fock(system, system.alpha)),
    };
    Ok((state, doc))
}

fn cut_doc(cut: &Truncated, source_determinants: usize, max_determinants: usize) -> CutDoc {
    CutDoc {
        max_determinants,
        source_determinants,
        kept_determinants: cut.expansion.len(),
        source_norm_squared: cut.source_norm_squared,
        kept_weight: cut.kept_weight,
        dropped_weight: cut.dropped_weight,
    }
}

/// The first-order state of a canonical closed shell, cut to its leading
/// determinants.
fn mp2_state(
    ctx: &Ctx,
    system: &System,
    max_determinants: usize,
) -> Result<(Truncated, ReferenceDoc, SourceDoc, usize)> {
    let refuse = |why: String| QError::Unsupported {
        what: "an MP2-inspired state from this FCIDUMP".into(),
        hint: Some(why),
    };
    let (state, doc) = reference(system)?;
    let Some(fock) = &doc.fock else {
        return Err(refuse(format!(
            "the dump holds {} alpha and {} beta electrons; the first-order amplitudes are \
             formed for a closed shell",
            system.alpha, system.beta
        )));
    };
    if fock.max_off_diagonal > CANONICAL_TOLERANCE {
        return Err(refuse(format!(
            "the Fock matrix of the aufbau determinant has an off-diagonal element of {:e} \
             Hartree, above the {CANONICAL_TOLERANCE:e} a dump in canonical Hartree-Fock orbitals \
             may carry; first-order amplitudes divide by orbital energies the dump does not have",
            fock.max_off_diagonal
        )));
    }
    if !fock.aufbau {
        return Err(refuse(format!(
            "the orbital energies {:?} do not place the {} occupied orbitals below the virtual \
             ones, so the determinant that fills the lowest orbitals of the dump is not the \
             Hartree-Fock reference",
            fock.orbital_energies, system.alpha
        )));
    }
    let n = system.orbitals();
    let (o, v) = (system.alpha, n - system.alpha);
    let amplitudes = o * o * v * v;
    // The spatial amplitudes, and one spin-orbital double of five words for
    // each of at most four spin cases of every one of them.
    ctx.memory().check(
        u64::try_from(amplitudes)
            .unwrap_or(u64::MAX)
            .saturating_mul(8 + 4 * 40),
    )?;
    let energy = &fock.orbital_energies;
    let g = |p: usize, q: usize, r: usize, s: usize| system.two_body[((p * n + q) * n + r) * n + s];
    let mut t = vec![0.0; amplitudes];
    let mut smallest: Option<f64> = None;
    for i in 0..o {
        ctx.check_cancelled()?;
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let gap = energy[o + a] + energy[o + b] - energy[i] - energy[j];
                    smallest = Some(smallest.map_or(gap, |s| s.min(gap)));
                    t[((i * o + j) * v + a) * v + b] = -g(i, o + a, j, o + b) / gap;
                }
            }
        }
    }
    let doubles = closed_shell_doubles(o, v, &t)?;
    let source = SourceDoc::Mp2 {
        doubles: doubles.len(),
        smallest_denominator: smallest,
    };
    let cut = mp2_inspired(n, state.determinants()[0], &doubles, max_determinants)?;
    // The first-order state reaches the reference and one determinant for
    // each distinct double excitation of it.
    let reached = 1 + doubles.len();
    Ok((cut, doc, source, reached))
}

fn active(system: &System) -> ActiveHamiltonian {
    ActiveHamiltonian {
        one_body: system.one_body.clone(),
        two_body: system.two_body.clone(),
        core_energy: system.core_energy,
    }
}

/// The CI vector of `source` as an expansion, and what its solver reported.
fn ci_vector(ctx: &Ctx, fermion: &Fermion, source: CiSource) -> Result<(Expansion, SourceDoc)> {
    let system = &fermion.system;
    let n = system.orbitals();
    let sector = casci::Sector {
        alpha: system.alpha,
        beta: system.beta,
    };
    match source {
        CiSource::Casci {} => {
            let dimension = exact::sector_dimension(n, system.alpha, system.beta);
            if dimension > casci::MAX_DETERMINANTS as u128 {
                return Err(QError::Unsupported {
                    what: format!("a ci state from casci on a sector of {dimension} determinants"),
                    hint: Some(format!(
                        "qemicore_corr::casci::MAX_DETERMINANTS is {}: the dense solver holds \
                         the whole sector; `source: sci` selects its determinants, and `kind: \
                         mps` needs none",
                        casci::MAX_DETERMINANTS
                    )),
                });
            }
            let found = casci::run(ctx, &active(system), sector)?;
            let doc = SourceDoc::Casci {
                dimension: found.determinants.len(),
                energy: found.energy,
                residual_norm: found.residual_norm,
            };
            let terms = found
                .determinants
                .iter()
                .copied()
                .zip(found.coefficients.iter().copied())
                .collect();
            Ok((Expansion::new(n, terms)?, doc))
        }
        CiSource::Sci { epsilon1, epsilon2 } => {
            let settings = sci::Settings {
                epsilon_variational: epsilon1,
                epsilon_perturbative: epsilon2,
                ..sci::Settings::default()
            };
            let found = sci::run(ctx, &active(system), sector, &[], &settings)?;
            let doc = SourceDoc::Sci {
                dimension: found.determinants.len(),
                sector_dimension: u64::try_from(found.sector_dimension).unwrap_or(u64::MAX),
                complete: found.complete,
                energy_variational: found.energy_variational,
                energy_pt2: found.energy_pt2,
                energy_total: found.energy_total,
                iterations: found.history.len(),
                spin_squared: found.spin_squared,
                residual_norm: found.residual_norm,
            };
            let terms = found
                .determinants
                .iter()
                .copied()
                .zip(found.coefficients.iter().copied())
                .collect();
            Ok((Expansion::new(n, terms)?, doc))
        }
    }
}

/// The determinants a caller listed, as an expansion on the dump's register.
fn listed(system: &System, terms: &[DeterminantTerm]) -> Result<Expansion> {
    let width = 2 * system.orbitals();
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        if term.bits.len() != width {
            return Err(invalid(
                "state.terms",
                format!(
                    "{:?} has {} characters and the dump has {width} spin orbitals",
                    term.bits,
                    term.bits.len()
                ),
            ));
        }
        let bits = term
            .bits
            .bytes()
            .enumerate()
            .filter(|&(_, b)| b == b'1')
            .fold(0_u64, |acc, (j, _)| acc | (1 << j));
        out.push((bits, term.coefficient));
    }
    Expansion::new(system.orbitals(), out)
}

fn figure(value: f64, kind: Kind) -> FigureDoc {
    FigureDoc {
        value,
        kind: kind_name(kind),
    }
}

/// The descriptors of `system` when `report` is a label: an exact overlap
/// of a single determinant.
fn descriptors(
    ctx: &Ctx,
    system: &System,
    report: &overlap::Report,
) -> Result<Option<DescriptorsDoc>> {
    if report.exact.is_none() || report.determinants != 1 {
        return Ok(None);
    }
    let (levels, _) = linalg::eigh(ctx, &system.one_body)?;
    Ok(Some(DescriptorsDoc {
        one_body_levels: levels,
        two_body_norm: system.two_body.iter().map(|v| v * v).sum::<f64>().sqrt(),
    }))
}

fn overlap_doc(report: &overlap::Report, descriptors: Option<DescriptorsDoc>) -> OverlapDoc {
    OverlapDoc {
        determinants: report.determinants,
        norm_squared: figure(report.norm_squared, Kind::Exact),
        energy: figure(report.energy, Kind::Exact),
        variance: figure(report.variance, Kind::Exact),
        exact: report.exact.as_ref().map(|exact| ExactDoc {
            ground_energy: exact.ground_energy,
            excited_energy: exact.excited_energy,
            degenerate: exact.degenerate,
            overlap: figure(exact.overlap, Kind::Exact),
        }),
        eckart_bound: report.eckart_bound.map(|b| figure(b, Kind::LowerBound)),
        variance_bound: report.variance_bound.map(|b| figure(b, Kind::LowerBound)),
        estimate: report.estimate.map(|e| figure(e, Kind::Estimate)),
        estimate_interval: report.estimate_interval,
        qpe: report.qpe.map(|qpe| RepetitionsDoc {
            success_probability: qpe.success_probability,
            kind: kind_name(qpe.kind),
            expected_repetitions: qpe.expected_repetitions,
            confidence: qpe.confidence,
            repetitions_for_confidence: qpe.repetitions_for_confidence,
        }),
        note: "a lower bound is a theorem given that the spectral inputs the request supplied \
               are themselves lower bounds, which is not checked; an estimate carries no \
               guarantee in either direction; the repetition counts are for ideal phase \
               estimation and do not model leakage from a finite phase register",
        descriptors,
    }
}

/// The analysis of `trial`: always the energy and variance, and the overlap
/// figures when the request asks for them.
fn analyse(
    ctx: &Ctx,
    system: &System,
    trial: &Trial<'_>,
    asked: Option<&OverlapSpec>,
) -> Result<overlap::Report> {
    let options = asked.map_or(
        overlap::Options {
            exact: false,
            ..overlap::Options::default()
        },
        |spec| overlap::Options {
            confidence: spec.confidence,
            exact: spec.exact,
            ground_lower_bound: spec.ground_lower_bound,
            excited_lower_bound: spec.excited_lower_bound,
            ground_estimate: spec.ground_estimate,
            gap_estimate: spec.gap_estimate,
        },
    );
    let Some(name) = asked.and_then(|spec| spec.provider.as_deref()) else {
        return overlap::run(ctx, system, trial, &options);
    };
    // A named estimator, through the never-worse boundary; installed by the
    // entry point under that name or refused (crate::providers).
    let estimator = crate::providers::overlap(name).ok_or_else(|| QError::Unsupported {
        what: format!("prepare.overlap.provider = {name:?}: no such provider at this entry point"),
        hint: Some(
            "the served `quantum` tool and the `qemicore` facade resolve \"learned:v1\"; a \
             library caller injects an OverlapEstimator with \
             qemicore_workflow::quantum::execute_with"
                .into(),
        ),
    })?;
    let (report, decision) =
        overlap::estimator::recorded(ctx, &*estimator, system, trial, &options)?.into_parts();
    crate::providers::record(decision);
    Ok(report)
}

fn listing(expansion: &Expansion) -> Vec<DeterminantDoc> {
    let width = 2 * expansion.orbitals();
    let mut out: Vec<DeterminantDoc> = expansion
        .determinants()
        .iter()
        .zip(expansion.coefficients())
        .map(|(&bits, &coefficient)| DeterminantDoc {
            bits: spell(bits, width),
            index: bits,
            coefficient,
        })
        .collect();
    // Stable, so ties keep the ascending order the expansion holds them in.
    out.sort_by(|x, y| y.coefficient.abs().total_cmp(&x.coefficient.abs()));
    out
}

fn dmrg_state(
    ctx: &Ctx,
    fermion: &Fermion,
    spec: &StateSpec,
    asked: Option<&OverlapSpec>,
) -> Result<Built> {
    let StateSpec::Mps {
        max_bond,
        cutoff,
        sweeps,
        energy_tolerance,
        ordering,
        seed,
    } = spec
    else {
        return Err(QError::Internal {
            location: "quantum::prepare".into(),
            message: "a state that is not a matrix-product state reached the DMRG".into(),
        });
    };
    let system = &fermion.system;
    let options = dmrg::Options {
        max_bond: *max_bond,
        cutoff: *cutoff,
        max_sweeps: *sweeps,
        energy_tolerance: *energy_tolerance,
        ordering: ordering.clone(),
        seed: Some(*seed),
    };
    let outcome = dmrg::run(ctx, system, &options)?;
    let report = asked
        .map(|spec| analyse(ctx, system, &Trial::Mps(&outcome.mps), Some(spec)))
        .transpose()?;
    let source = SourceDoc::Dmrg {
        converged: outcome.converged,
        operator_bond: outcome.operator_bond,
        bond_dimensions: outcome.mps.bond_dimensions(),
        ordering: outcome.mps.ordering().to_vec(),
        sweeps: outcome
            .sweeps
            .iter()
            .map(|sweep| SweepDoc {
                energy: sweep.energy,
                discarded_weight: sweep.discarded_weight,
                total_discarded_weight: sweep.total_discarded_weight,
                max_bond: sweep.max_bond,
                worst_residual: sweep.worst_residual,
                local_converged: sweep.local_converged,
            })
            .collect(),
    };
    Ok(Built {
        doc: StateDoc {
            kind: spec.name(),
            orbitals: system.orbitals(),
            alpha: system.alpha,
            beta: system.beta,
            energy: outcome.energy,
            variance: report.as_ref().map(|r| r.variance),
            reference: None,
            source: Some(source),
            cut: None,
            determinants: None,
            overlap: report.as_ref().map(|r| overlap_doc(r, None)),
        },
        held: Held::Mps(outcome.mps),
    })
}

/// Build the state `spec` names for the Hamiltonian of `fermion`.
///
/// This is the one place a specification becomes a state. `asked` adds the
/// overlap analysis to the state's document; without it the document holds
/// the energy and, for an expansion, the variance.
pub(super) fn build_state(
    ctx: &Ctx,
    fermion: &Fermion,
    spec: &StateSpec,
    asked: Option<&OverlapSpec>,
) -> Result<Built> {
    ctx.check_cancelled()?;
    let system = &fermion.system;
    let (expansion, reference_doc, source, cut) = match spec {
        StateSpec::Mps { .. } => return dmrg_state(ctx, fermion, spec, asked),
        StateSpec::Hf {} => {
            let (state, doc) = reference(system)?;
            (state, Some(doc), None, None)
        }
        StateSpec::Mp2 { max_determinants } => {
            let (cut, doc, source, reached) = mp2_state(ctx, system, *max_determinants)?;
            let cut_doc = cut_doc(&cut, reached, *max_determinants);
            (cut.expansion, Some(doc), Some(source), Some(cut_doc))
        }
        StateSpec::Ci {
            source,
            max_determinants,
        } => {
            let (vector, source) = ci_vector(ctx, fermion, *source)?;
            let cut = vector.truncated(*max_determinants)?;
            let cut_doc = cut_doc(&cut, vector.len(), *max_determinants);
            (cut.expansion, None, Some(source), Some(cut_doc))
        }
        StateSpec::Determinants { terms } => (listed(system, terms)?, None, None, None),
    };
    let report = analyse(ctx, system, &Trial::Determinants(&expansion), asked)?;
    let overlap = match asked {
        Some(_) => Some(overlap_doc(&report, descriptors(ctx, system, &report)?)),
        None => None,
    };
    Ok(Built {
        doc: StateDoc {
            kind: spec.name(),
            orbitals: system.orbitals(),
            alpha: system.alpha,
            beta: system.beta,
            energy: report.energy,
            variance: Some(report.variance),
            reference: reference_doc,
            source,
            cut,
            determinants: Some(listing(&expansion)),
            overlap,
        },
        held: Held::Expansion(expansion),
    })
}

impl Built {
    /// The state on the `2n` Jordan–Wigner qubits the Hamiltonian is mapped
    /// on: amplitude `c_D` on the basis state whose bits are `D`, in the
    /// dump's orbital labels whatever order a matrix-product state's sites
    /// are in.
    pub(super) fn statevector(&self, ctx: &Ctx) -> Result<Statevector> {
        let qubits = 2 * self.doc.orbitals;
        if qubits > statevector::MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("the statevector of a state on {qubits} qubits"),
                hint: Some(format!(
                    "qemicore_sim::statevector::MAX_QUBITS is {}",
                    statevector::MAX_QUBITS
                )),
            });
        }
        ctx.memory()
            .check((size_of::<Complex>() as u64) << qubits)?;
        let enumerated;
        let expansion = match &self.held {
            Held::Expansion(expansion) => expansion,
            Held::Mps(mps) => {
                enumerated = mps.expansion(ctx)?;
                &enumerated
            }
        };
        let mut amplitudes = vec![Complex::ZERO; 1 << qubits];
        for (&bits, &coefficient) in expansion
            .determinants()
            .iter()
            .zip(expansion.coefficients())
        {
            let index = usize::try_from(bits).map_err(|_| QError::Internal {
                location: "quantum::prepare".into(),
                message: "a determinant lies outside the register of its own state".into(),
            })?;
            amplitudes[index] = Complex::real(coefficient);
        }
        Statevector::from_amplitudes(qubits, amplitudes)
    }
}

// ───────────────────────────── the circuit ─────────────────────────────

/// A lowered preparation and what the result says about it, without its
/// exports.
pub(super) struct Lowering {
    /// The circuit, to be run from `|0…0⟩`; its first `2n` qubits are the
    /// system register.
    pub(super) circuit: Circuit,
    pub(super) doc: PreparationCircuitDoc,
}

fn register(role: &'static str, range: &std::ops::Range<usize>) -> Option<RegisterDoc> {
    (!range.is_empty()).then(|| RegisterDoc {
        role,
        start: range.start,
        len: range.len(),
    })
}

fn no_exports() -> ExportsDoc {
    ExportsDoc {
        circuit: "lowered",
        qasm3: None,
        qir: None,
        qir_refusal: None,
    }
}

/// Lower the preparation of a state through the module that prepares its
/// kind.
pub(super) fn lower(ctx: &Ctx, held: &Held) -> Result<Lowering> {
    match held {
        Held::Expansion(expansion) => {
            let prepared = sum_of_slaters::run(ctx, expansion)?;
            let width = prepared.registers.system.len();
            let flag = prepared.registers.flag.map(|q| q..q + 1);
            let registers = [
                register("system", &prepared.registers.system),
                register("index", &prepared.registers.index),
                flag.as_ref().and_then(|range| register("flag", range)),
                register("scratch", &prepared.registers.scratch),
            ];
            Ok(Lowering {
                doc: PreparationCircuitDoc {
                    construction: "sum_of_slaters",
                    qubits: prepared.circuit.qubits(),
                    registers: registers.into_iter().flatten().collect(),
                    gates: prepared.counts.into(),
                    order: Some(
                        prepared
                            .order
                            .iter()
                            .map(|&bits| determinant_ref(bits, width))
                            .collect(),
                    ),
                    discriminating_qubits: Some(prepared.discriminating_qubits),
                    bond_dimensions: None,
                    ordering: None,
                    reflections: None,
                    exports: no_exports(),
                },
                circuit: prepared.circuit,
            })
        }
        Held::Mps(mps) => {
            let prepared = mps_prep::run(ctx, mps)?;
            let registers = [
                register("system", &prepared.registers.system),
                register("bond", &prepared.registers.bond),
                register("scratch", &prepared.registers.scratch),
            ];
            Ok(Lowering {
                doc: PreparationCircuitDoc {
                    construction: "mps_prep",
                    qubits: prepared.circuit.qubits(),
                    registers: registers.into_iter().flatten().collect(),
                    gates: prepared.counts.into(),
                    order: None,
                    discriminating_qubits: None,
                    bond_dimensions: Some(prepared.bond_dimensions),
                    ordering: Some(prepared.ordering),
                    reflections: Some(prepared.reflections),
                    exports: no_exports(),
                },
                circuit: prepared.circuit,
            })
        }
    }
}

fn entropies(ctx: &Ctx, mps: &Mps) -> Result<EntropiesDoc> {
    let found = entropy::run(ctx, mps)?;
    let n = found.orbitals;
    let density = mps.one_particle_density(ctx)?;
    let mut summed = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            // Both triangles are averaged: they are equal to rounding, and
            // the eigensolver wants them equal exactly.
            let upper = density.alpha[p * n + q] + density.beta[p * n + q];
            let lower = density.alpha[q * n + p] + density.beta[q * n + p];
            summed.set(p, q, 0.5 * (upper + lower));
        }
    }
    let (mut natural_occupations, _) = linalg::eigh(ctx, &summed)?;
    natural_occupations.reverse();
    Ok(EntropiesDoc {
        orbitals: n,
        occupations: found.occupations,
        one_orbital: found.one_orbital,
        two_orbital: found.two_orbital,
        mutual_information: found.mutual_information,
        total: found.total,
        natural_occupations,
    })
}

/// Run a resolved prepare request.
///
/// The second value is the refusal of an export that was asked for: the data
/// is complete without it, and the request has still failed.
pub(super) fn prepare(ctx: &Ctx, request: &Prepare) -> Result<(PrepareData, Option<QError>)> {
    ctx.check_cancelled()?;
    let fermion = load_fermion(ctx, &request.hamiltonian)?;
    let built = build_state(ctx, &fermion, &request.state, request.overlap.as_ref())?;
    let entropies = match (&built.held, request.entropies) {
        (Held::Mps(mps), true) => Some(entropies(ctx, mps)?),
        _ => None,
    };
    let mut failure = None;
    let circuit = if request.circuit {
        let mut lowering = lower(ctx, &built.held)?;
        lowering.doc.exports = exported(
            ctx,
            &lowering.circuit,
            &request.export,
            super::qir_version(request.qir_version),
            "lowered",
        )?;
        failure.clone_from(&lowering.doc.exports.qir_refusal);
        Some(lowering.doc)
    } else {
        None
    };
    Ok((
        PrepareData {
            hamiltonian: fermion.doc,
            state: built.doc,
            entropies,
            circuit,
        },
        failure,
    ))
}

/// The state specifications, for the capability document: what every verb
/// that takes one accepts.
pub(super) fn state_capabilities() -> serde_json::Value {
    serde_json::json!({
        "hamiltonian_formats": ["fcidump"],
        "max_orbitals": system::MAX_ORBITALS,
        "determinant_spelling": "a string of 0 and 1, character j for spin orbital j; spin \
                                 orbital 2p is alpha of orbital p and 2p+1 its beta",
        "kinds": {
            "hf": {"state": "the determinant filling the lowest alpha and beta orbitals of \
                             the dump's order",
                   "reports": "the closed-shell Fock check that says whether it is the \
                               Hartree-Fock state"},
            "mp2": {"parameters": ["max_determinants"],
                    "requires": "a closed shell in canonical Hartree-Fock orbitals",
                    "canonical_tolerance": CANONICAL_TOLERANCE,
                    "max_determinants": sum_of_slaters::MAX_DETERMINANTS},
            "ci": {"parameters": ["source", "max_determinants"],
                   "sources": {
                       "casci": {"max_sector_determinants": casci::MAX_DETERMINANTS},
                       "sci": {"parameters": ["epsilon1", "epsilon2"],
                               "default_epsilon2": default_epsilon2(),
                               "criterion": "heat-bath, from the aufbau determinant",
                               "max_selected": sci::Settings::default().max_determinants},
                   },
                   "max_determinants": sum_of_slaters::MAX_DETERMINANTS,
                   "truncation": "the leading determinants, normalised, with the dropped \
                                  weight reported"},
            "mps": {"parameters": ["max_bond", "cutoff", "sweeps", "energy_tolerance",
                                   "ordering", "seed"],
                    "max_orbitals": dmrg::MAX_ORBITALS,
                    "max_bond": dmrg::MAX_BOND,
                    "default_max_bond": dmrg::DEFAULT_MAX_BOND,
                    "default_sweeps": dmrg::DEFAULT_MAX_SWEEPS,
                    "default_energy_tolerance": dmrg::DEFAULT_ENERGY_TOLERANCE,
                    "symmetry": "both particle numbers conserved; total spin not imposed",
                    "converged_is_a_ground_state_certificate": false},
            "determinants": {"parameters": ["terms"],
                             "max_determinants": sum_of_slaters::MAX_DETERMINANTS,
                             "normalisation": "the caller's; refused, never rescaled"},
        },
        "statevector": {"used_by": ["estimate", "solve"],
                        "max_enumerated_determinants": qemicore_stateprep::mps::MAX_ENUMERATED},
    })
}

/// What the prepare verb offers, for the capability document.
pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "hamiltonian_formats": ["fcidump"],
        "state": "a state specification; see `states`",
        "energy": "<psi|H|psi> of the state as returned, after truncation",
        "circuit": {
            "sum_of_slaters": {"states": ["hf", "mp2", "ci", "determinants"],
                               "max_determinants": sum_of_slaters::MAX_DETERMINANTS,
                               "norm_tolerance": sum_of_slaters::NORM_TOLERANCE,
                               "registers": ["system", "index", "flag", "scratch"]},
            "mps_prep": {"states": ["mps"],
                         "max_bond": mps_prep::MAX_BOND,
                         "norm_tolerance": mps_prep::NORM_TOLERANCE,
                         "registers": ["system", "bond", "scratch"],
                         "register_order": "the site order of the state; with an ordering \
                                            other than the identity it is not the register \
                                            of the Hamiltonian's mapping"},
            "ancillas": "returned to |0>",
            "gates": "counted as emitted, before any optimization",
            "max_gates": qemicore_qir::program::MAX_GATES,
            "export": ["qasm3", "qir"],
            "export_failure": "a format that was asked for and cannot hold the circuit fails \
                               the request, with the data kept beside the refusal",
        },
        "overlap": {
            "parameters": ["confidence", "exact", "ground_lower_bound", "excited_lower_bound",
                           "ground_estimate", "gap_estimate"],
            "default_confidence": overlap::DEFAULT_CONFIDENCE,
            "kinds": ["exact", "lower_bound", "estimate"],
            "exact_max_sector_determinants": exact::MAX_DETERMINANTS,
            "max_trial_determinants": overlap::MAX_TRIAL_DETERMINANTS,
            "norm_tolerance": overlap::NORM_TOLERANCE,
            "repetitions": "for ideal phase estimation; leakage from a finite phase register \
                            is not modelled",
        },
        "entropies": {"states": ["mps"],
                      "reports": ["occupations", "one_orbital", "two_orbital",
                                  "mutual_information", "natural_occupations"],
                      "logarithm": "natural"},
    })
}
