//! The estimate verb: the reduced density matrices and properties of a
//! prepared state, exactly or from simulated shots.
//!
//! # What is estimated, and how its error bar is made
//!
//! The state is a state specification of the prepare verb, resolved by that
//! verb's own code and held as the statevector on the `2·NORB` Jordan–Wigner
//! qubits. Every reported figure is the expectation value of one observable
//! of `qemicore_estim`:
//!
//! - each independent element of the one-particle matrix, and with
//!   `two_body` each independent element of the **spin-summed spatial**
//!   two-particle matrix, the latter as a single observable so that its
//!   error bar carries the covariance of its four spin components;
//! - the particle number, `S_z`, `S²` and the energy — the Jordan–Wigner
//!   Hamiltonian of the dump, core energy as the request asks — **each as an
//!   observable of its own**. A property contracted from estimated matrix
//!   elements would have no error bar, because the elements share shots and
//!   their covariance is not kept; none is reported for a sampled estimator.
//!   The exact estimator, whose matrices carry no error, also reports the
//!   energy contracted from them, as a check on the layout.
//!
//! With the `exact` estimator the values are exact expectation values and
//! every standard error is zero. With a sampled estimator every observable is
//! estimated from the same simulated shots and carries the standard error
//! its estimator reports.
//!
//! # Layouts
//!
//! The matrices are in the layouts `qemicore_estim::readout` defines, which
//! are those of the classical stack: `alpha[p·m + q] = ⟨a†_qα a_pα⟩` (note the
//! transposition), and `two[((p·m + q)·m + r)·m + s] = Σ_στ ⟨a†_pσ a†_rτ a_sτ
//! a_qσ⟩`, so that `E = Σ h_pq (alpha + beta)[q·m + p] + ½ Σ (pq|rs)
//! two[pqrs]`.
//!
//! # Size rule
//!
//! The register is at most `qemicore_estim::rdm::MAX_SPIN_ORBITALS` qubits:
//! eight spatial orbitals. The two-particle matrix is then at most `8⁴ =
//! 4096` values and as many standard errors, and is reported whole whenever
//! `two_body` is set; there is no second threshold.
//!
//! # The sample-complexity account
//!
//! With a `target`, the result says how many state preparations make *every*
//! reported figure — each matrix element and each of the four scalars —
//! accurate to `epsilon` at once with probability `1 − delta`, under the
//! estimator that was run. Each count is labelled a bound (a finite-sample
//! inequality that holds for any state) or an estimate (the central limit
//! theorem with the variances this run measured), and the two are never
//! merged.
//!
//! # Property readout
//!
//! With `properties`, the request also carries an operator file — the
//! document `qemicore.active-operators/1` a job writes with `task.operators`
//! — and each property in it is estimated on the same state as one
//! observable by `qemicore_estim::property`: a dipole component, an atomic
//! charge, a spin population, each with its own standard error, the constant
//! of its frozen core and nuclei reported beside it, and on request the
//! covariance of every pair and what a precision in the property's own units
//! costs. Before anything is measured the file is held against the
//! request's FCIDUMP — orbital count, sector, and the hash of the dump's
//! text the file recorded when the same job wrote both — and refused on any
//! mismatch: operators written in other orbitals give a plausible wrong
//! number. The readout is a measurement run of its own, seeded with the
//! request's seed; its state preparations are counted apart from those of
//! the matrices. The Pauli-basis shadow estimator is refused for it by name:
//! `qemicore_estim::property` has no such estimator.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_estim::force_cost::{self, Derivative};
use qemicore_estim::observable::{Estimate as Estimated, Observable};
use qemicore_estim::property;
use qemicore_estim::stats::Confidence;
use qemicore_estim::{fermionic_shadows, grouping, pauli_estimation, rdm, readout, shadows};
use qemicore_estim::{measure, snapshot};
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use super::prepare::{self, Fermion, StateDoc, StateSpec};
use super::{OperatorSource, OperatorSummary, invalid};

/// The layout of the one-particle blocks.
const ONE_LAYOUT: &str = "alpha[p*m + q] = <a+_q,alpha a_p,alpha>, beta likewise, m = orbitals";
/// The layout of the two-particle array.
const TWO_LAYOUT: &str = "values[((p*m + q)*m + r)*m + s] = sum over spins s,t of \
                          <a+_p,s a+_r,t a_s,t a_q,s>, m = orbitals";

// ───────────────────────────── the request ─────────────────────────────

/// Which Pauli strings may share a measurement setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Commutation {
    /// Qubit-wise commuting: single-qubit basis changes only.
    #[default]
    Qwc,
    /// Fully commuting: an entangling Clifford basis change.
    Commuting,
}

impl From<Commutation> for grouping::Commutation {
    fn from(commutation: Commutation) -> Self {
        match commutation {
            Commutation::Qwc => Self::QubitWise,
            Commutation::Commuting => Self::General,
        }
    }
}

/// How a shot budget is divided among the measurement settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    /// The same number of shots for every setting.
    Uniform,
    /// In proportion to the largest coefficient weight a setting carries.
    #[default]
    WeightProportional,
    /// Explicit fractions, one per setting, positive and summing to one.
    Fractions(Vec<f64>),
}

impl From<&Allocation> for pauli_estimation::Allocation {
    fn from(allocation: &Allocation) -> Self {
        match allocation {
            Allocation::Uniform => Self::Uniform,
            Allocation::WeightProportional => Self::WeightProportional,
            Allocation::Fractions(fractions) => Self::Fractions(fractions.clone()),
        }
    }
}

const fn one() -> usize {
    1
}

/// How the observables are estimated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Estimator {
    /// Exact expectation values: the limit of infinitely many shots.
    Exact {},
    /// Grouped Pauli measurement, `qemicore_estim::pauli_estimation`.
    GroupedPauli {
        /// Which strings share a setting.
        #[serde(default)]
        commutation: Commutation,
        /// How the shots are divided among the settings.
        #[serde(default)]
        allocation: Allocation,
        /// Total shots: state preparations.
        shots: usize,
    },
    /// Random Pauli-basis classical shadows, `qemicore_estim::shadows`.
    PauliShadows {
        /// Snapshots: state preparations.
        snapshots: usize,
        /// Batches of the median-of-means estimate.
        #[serde(default = "one")]
        batches: usize,
    },
    /// Random Majorana-pairing classical shadows,
    /// `qemicore_estim::fermionic_shadows`.
    FermionicShadows {
        /// Snapshots: state preparations.
        snapshots: usize,
        /// Batches of the median-of-means estimate.
        #[serde(default = "one")]
        batches: usize,
    },
}

impl Estimator {
    const fn name(&self) -> &'static str {
        match self {
            Self::Exact {} => "exact",
            Self::GroupedPauli { .. } => "grouped_pauli",
            Self::PauliShadows { .. } => "pauli_shadows",
            Self::FermionicShadows { .. } => "fermionic_shadows",
        }
    }
}

/// A precision target for every reported figure at once.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// Largest acceptable error of any figure.
    pub epsilon: f64,
    /// Probability that some figure misses by more than `epsilon`.
    pub delta: f64,
}

/// The measurement scheme a force cost is counted for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ForceEstimator {
    /// Grouped Pauli measurement.
    GroupedPauli {
        /// Which strings share a setting.
        #[serde(default)]
        commutation: Commutation,
        /// How the shots are divided among the settings.
        #[serde(default)]
        allocation: Allocation,
    },
    /// Random Pauli-basis classical shadows.
    PauliShadows {},
    /// Random Majorana-pairing classical shadows.
    FermionicShadows {},
    /// A number-conserving shadow scheme. Named so that it can be refused in
    /// the words of `qemicore_estim::force_cost`: no constant is held for it.
    NumberConservingShadows {},
}

/// What a reported count is asked to rest on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// A finite-sample inequality.
    #[default]
    Bound,
    /// The central limit theorem with the variances of the state.
    Estimate,
}

/// The derivative of the Hamiltonian with respect to one nuclear coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DerivativeSpec {
    /// `∂h_pq/∂x`, row `p` then column `q`, over the dump's orbitals.
    pub one_body: Vec<Vec<f64>>,
    /// `∂(pq|rs)/∂x`, chemists' notation, flat at `((p·m + q)·m + r)·m + s`.
    pub two_body: Vec<f64>,
}

/// The force-cost sub-task: state preparations for a Hellmann–Feynman force.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForceCost {
    /// One derivative Hamiltonian per force component.
    pub components: Vec<DerivativeSpec>,
    /// `ε_F`: largest acceptable error of any force component.
    pub epsilon: f64,
    /// `δ`: probability that some component misses by more.
    pub delta: f64,
    /// The measurement scheme.
    pub estimator: ForceEstimator,
    /// Whether the count is to be a bound or an estimate.
    #[serde(default)]
    pub basis: Basis,
}

/// A precision asked of one property, in that property's own units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropertyTarget {
    /// The property's name, as the operator file spells it.
    pub name: String,
    /// Largest acceptable error, in the property's units.
    pub epsilon: f64,
}

/// The property readout of the estimate verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Properties {
    /// The operator file, `qemicore.active-operators/1`: what a job writes
    /// with `task.operators` beside the FCIDUMP that is this request's
    /// Hamiltonian.
    pub text: String,
    /// The properties to estimate, in this order; `null` is every operator
    /// of the file in the file's order.
    #[serde(default)]
    pub select: Option<Vec<String>>,
    /// Whether the covariance of every pair of properties is estimated, by
    /// measuring their sum and difference from the same shots. Without
    /// effect on the `exact` estimator, which has no error to correlate.
    #[serde(default)]
    pub covariance: bool,
    /// Precisions to cost, at most one per property.
    #[serde(default)]
    pub targets: Vec<PropertyTarget>,
    /// `δ`: the probability with which a costed estimate may miss its
    /// target. Resolved to the default of `qemicore_estim::property`.
    #[serde(default)]
    pub delta: Option<f64>,
    /// The orbital hash the caller holds for the Hamiltonian, when it holds
    /// one; the file must then record the same.
    #[serde(default)]
    pub orbital_hash: Option<String>,
}

/// The estimate verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    /// The fermionic Hamiltonian: an FCIDUMP.
    pub hamiltonian: OperatorSource,
    /// The state, as the prepare verb specifies one.
    pub state: StateSpec,
    /// How the observables are estimated.
    pub estimator: Estimator,
    /// Seed of the measurement streams.
    #[serde(default)]
    pub seed: u64,
    /// Whether the spin-summed spatial two-particle matrix is estimated too.
    #[serde(default)]
    pub two_body: bool,
    /// A precision target to cost; refused with the `exact` estimator.
    #[serde(default)]
    pub target: Option<Target>,
    /// The force-cost sub-task.
    #[serde(default)]
    pub force_cost: Option<ForceCost>,
    /// The property readout: an operator file to estimate on the same state.
    /// Left out of a request that has none, so such a request has the
    /// identity it had before the readout existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub properties: Option<Properties>,
    /// The energy readout: the energy from a measurement run of its own, by
    /// coefficient splitting, basis-rotation fragments or a purified
    /// two-particle matrix, with an optional bootstrap interval. Left out of
    /// a request that has none, so such a request has the identity it had
    /// before the readout existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<super::energy_readout::EnergyReadout>,
}

/// The default `δ` of a property account.
fn default_property_delta() -> f64 {
    property::Options::new(property::Estimator::Exact).failure_probability
}

pub(super) fn resolve_estimate(estimate: &mut Estimate) -> Result<()> {
    prepare::resolve_fermion(
        &mut estimate.hamiltonian,
        "estimate.hamiltonian",
        "a reduced density matrix",
    )?;
    prepare::resolve_state_spec(&mut estimate.state, "estimate.state")?;
    if estimate.target.is_some() && matches!(estimate.estimator, Estimator::Exact {}) {
        return Err(invalid(
            "estimate.target",
            "a sample-complexity account is of a sampling scheme, and the `exact` estimator \
             samples nothing; name grouped_pauli, pauli_shadows or fermionic_shadows",
        ));
    }
    if let Some(properties) = &mut estimate.properties {
        if matches!(estimate.estimator, Estimator::PauliShadows { .. }) {
            return Err(QError::Unsupported {
                what: "a property readout with the pauli_shadows estimator".into(),
                hint: Some(
                    "qemicore_estim::property estimates a property with exact, grouped_pauli \
                     or fermionic_shadows; a one-body fermionic operator has Pauli weight up \
                     to the whole register, where random single-qubit bases have no useful \
                     variance bound. Name one of those three, or drop `properties`"
                        .into(),
                ),
            });
        }
        properties.delta.get_or_insert_with(default_property_delta);
    }
    if let Some(readout) = &mut estimate.energy {
        super::energy_readout::resolve(readout)?;
    }
    Ok(())
}

// ───────────────────────────── the result ─────────────────────────────

/// A figure with the standard error of its estimator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ScalarDoc {
    /// The estimate; the exact value with the `exact` estimator.
    pub value: f64,
    /// One standard deviation of the estimator; zero for an exact value.
    pub standard_error: f64,
    /// The median of the batch means, for a shadow estimator.
    pub median_of_means: Option<f64>,
}

/// What the real, spin-blocked layout of the one-particle matrix left out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DroppedDoc {
    /// Largest imaginary part among the same-spin entries.
    pub max_imaginary: f64,
    /// Largest magnitude among the α–β entries.
    pub max_spin_mixing: f64,
    /// Largest standard error among the dropped components.
    pub max_standard_error: f64,
}

/// The one-particle matrix per spin over spatial orbitals.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OneRdmDoc {
    /// Number of spatial orbitals `m`.
    pub orbitals: usize,
    /// How the arrays are laid out.
    pub layout: &'static str,
    /// The α block.
    pub alpha: Vec<f64>,
    /// The β block.
    pub beta: Vec<f64>,
    /// Standard error of each α entry.
    pub alpha_error: Vec<f64>,
    /// Standard error of each β entry.
    pub beta_error: Vec<f64>,
    /// What the layout could not hold: for an estimate, noise around zero
    /// to compare with its standard error.
    pub dropped: DroppedDoc,
}

/// The spin-summed two-particle matrix over spatial orbitals.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TwoRdmDoc {
    /// Number of spatial orbitals `m`.
    pub orbitals: usize,
    /// How the array is laid out.
    pub layout: &'static str,
    /// The elements.
    pub values: Vec<f64>,
    /// Standard error of each element.
    pub errors: Vec<f64>,
}

/// The necessary conditions on the two-particle matrix, evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TwoChecksDoc {
    /// `Σ Γ[i,i,k,k]`, which is `N(N − 1)` for a state of `N` particles.
    pub trace: f64,
    /// Largest deviation from Hermiticity.
    pub hermiticity: f64,
    /// Largest deviation from antisymmetry.
    pub antisymmetry: f64,
    /// Largest deviation of the partial trace from `(N − 1)·D`.
    pub partial_trace: f64,
    /// `⟨N²⟩ − ⟨N⟩²`.
    pub number_variance: f64,
    /// Smallest eigenvalue of the pair matrix.
    pub min_pair_occupation: f64,
}

/// The necessary N-representability conditions of the exact matrices.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ChecksDoc {
    /// The trace of the one-particle matrix.
    pub trace: f64,
    /// Its largest deviation from Hermiticity.
    pub hermiticity: f64,
    /// Its smallest natural occupation.
    pub min_occupation: f64,
    /// Its largest natural occupation.
    pub max_occupation: f64,
    /// The conditions on the two-particle matrix, when it was built.
    pub two: Option<TwoChecksDoc>,
}

/// What only the exact estimator reports.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExactRdmDoc {
    /// Distinct Pauli strings whose expectation values were needed.
    pub strings: usize,
    /// The energy contracted from the exact matrices in the layouts above,
    /// core energy as the request asks; with `two_body` only.
    pub contracted_energy: Option<f64>,
    /// The necessary conditions, evaluated.
    pub checks: ChecksDoc,
}

/// What a sampled estimator spent.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SamplingDoc {
    /// Observables estimated: matrix elements and the four scalars.
    pub observables: usize,
    /// Distinct measurement settings: the groups of a grouped estimator, the
    /// distinct random bases among the snapshots of a shadow estimator.
    pub settings: usize,
    /// State preparations used.
    pub shots: usize,
    /// Shots spent on each group, for a grouped estimator.
    pub shots_per_setting: Option<Vec<usize>>,
    /// Batches of the median of means, for a shadow estimator.
    pub batches: Option<usize>,
}

/// A number of state preparations and what it rests on.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CountBasisDoc {
    /// The rule that produced it.
    pub rule: &'static str,
    /// `bound` or `estimate`.
    pub basis: &'static str,
    /// State preparations.
    pub state_preparations: u64,
}

/// The a-priori cost of a precision target under the estimator that was run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AccountDoc {
    /// The target's `epsilon`.
    pub epsilon: f64,
    /// The target's `delta`.
    pub delta: f64,
    /// Observables the union bound runs over.
    pub observables: usize,
    /// Measurement settings, for a grouped estimator.
    pub settings: Option<usize>,
    /// The counts, bounds first.
    pub counts: Vec<CountBasisDoc>,
    /// For a grouped estimator: the worst-case variance of one shot of the
    /// whole budget, `max_o Σ_g λ_og²/f_g`.
    pub worst_case_factor: Option<f64>,
    /// For a shadow estimator: the largest single-snapshot variance bound.
    pub variance_bound: Option<f64>,
    /// The variance the estimate used: for a grouped estimator
    /// `max_o Σ_g σ_og²/f_g`, for a shadow estimator the largest
    /// single-snapshot variance.
    pub measured_variance: Option<f64>,
    /// Where that variance came from.
    pub variances: &'static str,
}

/// One force component as a measurement problem.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ForceComponentDoc {
    /// Non-zero derivative two-electron integrals.
    pub rdm_terms: usize,
    /// `Σ |∂(pq|rs)/∂x|` over them.
    pub rdm_weight: f64,
    /// Non-identity Pauli strings of the qubit operator.
    pub pauli_terms: usize,
    /// `Σ |c_k|` over them.
    pub one_norm: f64,
}

/// The report of `qemicore_estim::force_cost`, field for field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ForceReportDoc {
    /// Each component, in request order.
    pub components: Vec<ForceComponentDoc>,
    /// Distinct Pauli strings across all components.
    pub distinct_strings: usize,
    /// Distinct measurement settings, for a grouped estimator.
    pub settings: Option<usize>,
    /// State preparations for every component to be within `ε_F` with
    /// probability `1 − δ`.
    pub state_preparations: u64,
    /// `bound` or `estimate`: what that count rests on.
    pub basis: &'static str,
    /// The inequality or approximation that produced it.
    pub rule: &'static str,
    /// What the count leaves out.
    pub excluded: &'static str,
}

/// The force-cost sub-task's outcome: a report, or the refusal of the module
/// that would have made it, verbatim.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ForceCostDoc {
    /// The count and what it rests on.
    pub report: Option<ForceReportDoc>,
    /// Why there is none. A refusal fails the request.
    pub refusal: Option<QError>,
}

/// A number of state preparations for a property target, under one
/// estimator, and what it rests on.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PropertyCountDoc {
    /// `grouped_pauli` or `fermionic_shadows`.
    pub estimator: &'static str,
    /// The inequality or approximation that produced the count.
    pub rule: &'static str,
    /// `bound` or `estimate`.
    pub basis: &'static str,
    /// State preparations.
    pub state_preparations: u64,
}

/// The account of `qemicore_estim::property`, field for field: the a-priori
/// cost of precision targets on properties.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PropertyAccountDoc {
    /// The properties costed: one for a property's own account, every
    /// targeted property for the joint one.
    pub properties: Vec<String>,
    /// The precision asked of each, in its own units.
    pub epsilons: Vec<f64>,
    /// `δ`: the probability that some property of the account misses.
    pub failure_probability: f64,
    /// Measurement settings of the grouped plan the counts are for.
    pub grouped_settings: usize,
    /// The largest single-snapshot variance bound of the fermionic-shadow
    /// estimator among the properties, each in units of its own `ε²`.
    pub shadow_variance_bound: f64,
    /// The counts, bounds before estimates within each estimator; empty
    /// when every property of the account is a constant.
    pub counts: Vec<PropertyCountDoc>,
    /// Where the variances behind the estimates came from.
    pub variances: &'static str,
}

/// One property, estimated: the report of `qemicore_estim::property` for
/// it, field for field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PropertyDoc {
    /// The property's name.
    pub name: String,
    /// The units of every number below.
    pub units: String,
    /// The estimate: `constant + measured`.
    pub value: f64,
    /// One standard deviation of the estimator; zero for the exact one.
    pub standard_error: f64,
    /// The state-independent term: the frozen core's expectation plus the
    /// nuclear term, from the operator file.
    pub constant: f64,
    /// The frozen core's share of `constant`.
    pub frozen_core: f64,
    /// What the active electrons contribute: `value − constant`.
    pub measured: f64,
    /// The median of the batch means, for a shadow estimator.
    pub median_of_means: Option<f64>,
    /// The estimator, by name.
    pub estimator: &'static str,
    /// State preparations the estimate was read from, shared with every
    /// other property of the readout; zero for the exact estimator.
    pub shots: usize,
    /// Non-identity Pauli strings of the observable.
    pub pauli_terms: usize,
    /// `Σ |c_k|` over them.
    pub one_norm: f64,
    /// Weight of the matrix elements too small to be measured.
    pub pruned_weight: f64,
    /// The state-independent bound on the variance of one fermionic-shadow
    /// snapshot of this property, in its units squared.
    pub shadow_variance_bound: f64,
    /// The cost of this property's target, when it has one.
    pub account: Option<PropertyAccountDoc>,
}

/// The active electrons an operator file was written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PropertySectorDoc {
    /// α electrons in the active orbitals.
    pub alpha: usize,
    /// β electrons in the active orbitals.
    pub beta: usize,
}

/// What a property readout produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PropertiesDoc {
    /// The schema of the operator file that was read.
    pub schema: &'static str,
    /// Active orbitals of the file: those of the FCIDUMP.
    pub orbitals: usize,
    /// Frozen core orbitals folded into the constants.
    pub core_orbitals: usize,
    /// The active electrons the file was written for.
    pub sector: PropertySectorDoc,
    /// The hash of the orbitals the operators are written in, as the file
    /// records it.
    pub orbital_hash: String,
    /// The hash of the FCIDUMP text the file was written beside, which was
    /// checked against the request's Hamiltonian.
    pub fcidump_hash: Option<String>,
    /// What the file was held against before anything was measured.
    pub checked: &'static str,
    /// The estimator, by name.
    pub estimator: &'static str,
    /// Width of the register.
    pub qubits: usize,
    /// State preparations of the readout; zero for the exact estimator.
    pub shots: usize,
    /// Distinct measurement settings: groups, or distinct pairings drawn.
    pub settings: usize,
    /// The properties, in the order they were selected.
    pub properties: Vec<PropertyDoc>,
    /// `covariance[a][b]`: the estimated covariance of the estimates of
    /// properties `a` and `b`; asked for, and of a sampled estimator only.
    pub covariance: Option<Vec<Vec<f64>>>,
    /// The cost of every target at once, when there is more than one.
    pub joint_account: Option<PropertyAccountDoc>,
    /// What the error bars do and do not cover.
    pub note: &'static str,
}

/// What an estimation produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EstimateData {
    /// What the Hamiltonian source held, as the qubit operator whose
    /// expectation value is the energy.
    pub hamiltonian: OperatorSummary,
    /// The state, as the prepare verb reports it.
    pub state: StateDoc,
    /// The estimator, by name.
    pub estimator: &'static str,
    /// Width of the register.
    pub qubits: usize,
    /// The seed of the measurement streams.
    pub seed: u64,
    /// The one-particle matrix.
    pub one_rdm: OneRdmDoc,
    /// The two-particle matrix, when asked for.
    pub two_rdm: Option<TwoRdmDoc>,
    /// `⟨N⟩`.
    pub particles: ScalarDoc,
    /// `⟨S_z⟩`.
    pub sz: ScalarDoc,
    /// `⟨S²⟩`.
    pub s_squared: ScalarDoc,
    /// `⟨H⟩`, estimated as one observable.
    pub energy: ScalarDoc,
    /// Whether imaginary parts were taken to vanish instead of measured. A
    /// sampled estimator takes them to: the states of this verb have real
    /// amplitudes, for which they do. The exact estimator computes them and
    /// refuses a matrix that has any.
    pub assumed_real: bool,
    /// What only the exact estimator reports.
    pub exact: Option<ExactRdmDoc>,
    /// What a sampled estimator spent.
    pub sampling: Option<SamplingDoc>,
    /// The cost of the target, when one was given.
    pub account: Option<AccountDoc>,
    /// The force-cost sub-task, when asked for.
    pub force_cost: Option<ForceCostDoc>,
    /// The property readout, when asked for; absent from a result whose
    /// request had none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub properties: Option<PropertiesDoc>,
    /// The energy readout, when asked for; absent from a result whose
    /// request had none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_readout: Option<super::energy_readout::EnergyReadoutDoc>,
    /// What the error bars do and do not cover.
    pub note: &'static str,
}

// ───────────────────────────── execution ─────────────────────────────

const fn confidence_name(confidence: Confidence) -> &'static str {
    match confidence {
        Confidence::Bound => "bound",
        Confidence::Estimate => "estimate",
    }
}

fn scalar(estimate: Estimated, median_of_means: Option<f64>) -> ScalarDoc {
    ScalarDoc {
        value: estimate.value,
        standard_error: estimate.standard_error,
        median_of_means,
    }
}

fn one_doc(one: readout::SpatialOneRdm) -> OneRdmDoc {
    OneRdmDoc {
        orbitals: one.orbitals,
        layout: ONE_LAYOUT,
        alpha: one.alpha,
        beta: one.beta,
        alpha_error: one.alpha_error,
        beta_error: one.beta_error,
        dropped: DroppedDoc {
            max_imaginary: one.dropped.max_imaginary,
            max_spin_mixing: one.dropped.max_spin_mixing,
            max_standard_error: one.dropped.max_standard_error,
        },
    }
}

fn two_doc(two: readout::SpatialTwoRdm) -> TwoRdmDoc {
    TwoRdmDoc {
        orbitals: two.orbitals,
        layout: TWO_LAYOUT,
        values: two.values,
        errors: two.errors,
    }
}

fn checks_doc(checks: &rdm::Checks) -> ChecksDoc {
    ChecksDoc {
        trace: checks.trace,
        hermiticity: checks.hermiticity,
        min_occupation: checks.min_occupation,
        max_occupation: checks.max_occupation,
        two: checks.two.map(|two| TwoChecksDoc {
            trace: two.trace,
            hermiticity: two.hermiticity,
            antisymmetry: two.antisymmetry,
            partial_trace: two.partial_trace,
            number_variance: two.number_variance,
            min_pair_occupation: two.min_pair_occupation,
        }),
    }
}

/// What every estimator fills in.
struct Figures {
    one_rdm: OneRdmDoc,
    two_rdm: Option<TwoRdmDoc>,
    /// `N`, `S_z`, `S²` and the energy, in that order.
    scalars: [ScalarDoc; 4],
    exact: Option<ExactRdmDoc>,
    sampling: Option<SamplingDoc>,
    account: Option<AccountDoc>,
}

/// `N`, `S_z`, `S²` and the Hamiltonian, each as one observable.
fn scalar_observables(qubits: usize, hamiltonian: &Observable) -> Result<[Observable; 4]> {
    Ok([
        rdm::number_observable(qubits)?,
        rdm::sz_observable(qubits)?,
        rdm::spin_squared_observable(qubits)?,
        hamiltonian.clone(),
    ])
}

fn exactly(
    ctx: &Ctx,
    fermion: &Fermion,
    state: &Statevector,
    scalars: &[Observable; 4],
    two_body: bool,
) -> Result<Figures> {
    let out = rdm::run(ctx, state, &rdm::Options { two_body })?;
    let contracted_energy = out
        .two
        .as_ref()
        .map(|two| {
            rdm::energy(
                &out.one,
                two,
                &fermion.system.one_body,
                &fermion.system.two_body,
            )
            .map(|active| active + fermion.system.core_energy)
        })
        .transpose()?;
    let exact_value = |observable: &Observable| -> Result<ScalarDoc> {
        Ok(ScalarDoc {
            value: observable.exact(state)?,
            standard_error: 0.0,
            median_of_means: None,
        })
    };
    Ok(Figures {
        one_rdm: one_doc(readout::spatial_one(&out.one, None)?),
        two_rdm: out
            .two
            .as_ref()
            .map(readout::spatial_two)
            .transpose()?
            .map(two_doc),
        scalars: [
            exact_value(&scalars[0])?,
            exact_value(&scalars[1])?,
            exact_value(&scalars[2])?,
            exact_value(&scalars[3])?,
        ],
        exact: Some(ExactRdmDoc {
            strings: out.strings,
            contracted_energy,
            checks: checks_doc(&out.checks),
        }),
        sampling: None,
        account: None,
    })
}

/// What a sampled run returned, whichever estimator it was.
struct Sampled {
    estimates: Vec<Estimated>,
    median_of_means: Option<Vec<f64>>,
    sampling: SamplingDoc,
    account: Option<AccountDoc>,
}

const MEASURED: &str = "measured in this run: the sample variances of the shots the estimates \
                        were made from";

fn snapshot_account(target: Target, account: &snapshot::Account) -> AccountDoc {
    let mut counts = vec![
        CountBasisDoc {
            rule: "median of means: ceil(4V/eps^2) per batch times ceil(8 ln(L/delta)) batches",
            basis: confidence_name(Confidence::Bound),
            state_preparations: account.median_of_means_snapshots,
        },
        CountBasisDoc {
            rule: "Bernstein for the empirical mean with a union bound over the L observables",
            basis: confidence_name(Confidence::Bound),
            state_preparations: account.bernstein_snapshots,
        },
    ];
    if let Some(count) = account.clt_snapshots {
        counts.push(CountBasisDoc {
            rule: "central limit theorem, Bonferroni over the L observables",
            basis: confidence_name(Confidence::Estimate),
            state_preparations: count,
        });
    }
    AccountDoc {
        epsilon: target.epsilon,
        delta: target.delta,
        observables: account.observables,
        settings: None,
        counts,
        worst_case_factor: None,
        variance_bound: Some(account.variance_bound),
        measured_variance: account.variance,
        variances: MEASURED,
    }
}

fn shadow_report(
    observables: usize,
    report: snapshot::Report,
    account: Option<AccountDoc>,
) -> Sampled {
    Sampled {
        sampling: SamplingDoc {
            observables,
            settings: report.settings,
            shots: report.snapshots,
            shots_per_setting: None,
            batches: Some(report.batches),
        },
        estimates: report.estimates,
        median_of_means: Some(report.median_of_means),
        account,
    }
}

/// The cost of `target` under a grouped estimator, with the variances the
/// run measured.
fn grouped_account(
    plan: &pauli_estimation::Plan,
    sample: &pauli_estimation::Sample,
    allocation: &Allocation,
    target: Target,
) -> Result<AccountDoc> {
    let account = pauli_estimation::sample_complexity(
        plan,
        &pauli_estimation::Target {
            epsilon: target.epsilon,
            failure_probability: target.delta,
            allocation: allocation.into(),
        },
        Some(&sample.variances),
    )?;
    let mut counts = vec![CountBasisDoc {
        rule: "Hoeffding with a union bound over the L observables",
        basis: confidence_name(account.hoeffding.basis),
        state_preparations: account.hoeffding.total,
    }];
    if let Some(clt) = &account.clt {
        counts.push(CountBasisDoc {
            rule: "central limit theorem, Bonferroni over the L observables",
            basis: confidence_name(clt.basis),
            state_preparations: clt.total,
        });
    }
    Ok(AccountDoc {
        epsilon: target.epsilon,
        delta: target.delta,
        observables: account.observables,
        settings: Some(account.groups),
        counts,
        worst_case_factor: Some(account.worst_case_factor),
        variance_bound: None,
        measured_variance: account.variance_factor,
        variances: MEASURED,
    })
}

fn sample(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
    request: &Estimate,
) -> Result<Sampled> {
    let seed = Some(request.seed);
    match &request.estimator {
        Estimator::Exact {} => Err(QError::Internal {
            location: "quantum::estimate".into(),
            message: "the exact estimator was dispatched to the samplers".into(),
        }),
        Estimator::GroupedPauli {
            commutation,
            allocation,
            shots,
        } => {
            let grouping = grouping::Options {
                commutation: (*commutation).into(),
            };
            let plan = pauli_estimation::plan(ctx, observables, &grouping)?;
            let options = pauli_estimation::Options {
                shots: *shots,
                allocation: allocation.into(),
                seed,
                grouping,
            };
            let sample = pauli_estimation::estimate(ctx, state, &plan, &options)?;
            let account = request
                .target
                .map(|target| grouped_account(&plan, &sample, allocation, target))
                .transpose()?;
            Ok(Sampled {
                sampling: SamplingDoc {
                    observables: observables.len(),
                    settings: plan.groups(),
                    shots: sample.total_shots,
                    shots_per_setting: Some(sample.shots),
                    batches: None,
                },
                estimates: sample.estimates,
                median_of_means: None,
                account,
            })
        }
        Estimator::PauliShadows { snapshots, batches } => {
            let options = snapshot::Options {
                snapshots: *snapshots,
                batches: *batches,
                seed,
            };
            let report = shadows::run(ctx, state, observables, &options)?;
            let account = request
                .target
                .map(|target| {
                    shadows::sample_complexity(
                        observables,
                        target.epsilon,
                        target.delta,
                        Some(&report.variances),
                    )
                    .map(|account| snapshot_account(target, &account))
                })
                .transpose()?;
            Ok(shadow_report(observables.len(), report, account))
        }
        Estimator::FermionicShadows { snapshots, batches } => {
            let options = snapshot::Options {
                snapshots: *snapshots,
                batches: *batches,
                seed,
            };
            let report = fermionic_shadows::run(ctx, state, observables, &options)?;
            let account = request
                .target
                .map(|target| {
                    fermionic_shadows::sample_complexity(
                        observables,
                        target.epsilon,
                        target.delta,
                        Some(&report.variances),
                    )
                    .map(|account| snapshot_account(target, &account))
                })
                .transpose()?;
            Ok(shadow_report(observables.len(), report, account))
        }
    }
}

fn sampled(
    ctx: &Ctx,
    state: &Statevector,
    scalars: [Observable; 4],
    request: &Estimate,
) -> Result<Figures> {
    let qubits = state.qubits();
    let set = rdm::ObservableSet::new(
        qubits,
        &rdm::Request {
            two_body: false,
            spatial_two_body: request.two_body,
            // Every state of this verb is a real combination of occupation
            // basis states, for which the imaginary parts vanish.
            imaginary_parts: false,
        },
    )?;
    let elements = set.observables().len();
    let mut observables = set.observables().to_vec();
    observables.extend(scalars);
    let found = sample(ctx, state, &observables, request)?;
    let (matrix, rest) = found.estimates.split_at(elements);
    let assembled = set.assemble(matrix)?;
    let median = |k: usize| found.median_of_means.as_ref().map(|m| m[elements + k]);
    let figure = |k: usize| -> Result<ScalarDoc> {
        let estimate = rest.get(k).ok_or_else(|| QError::Internal {
            location: "quantum::estimate".into(),
            message: "an estimator returned fewer estimates than observables".into(),
        })?;
        Ok(scalar(*estimate, median(k)))
    };
    Ok(Figures {
        one_rdm: one_doc(readout::spatial_one(
            &assembled.one,
            Some(&assembled.one_error),
        )?),
        two_rdm: assembled.spatial_two.map(two_doc),
        scalars: [figure(0)?, figure(1)?, figure(2)?, figure(3)?],
        exact: None,
        sampling: Some(found.sampling),
        account: found.account,
    })
}

fn derivative(spec: &DerivativeSpec, orbitals: usize, index: usize) -> Result<Derivative> {
    if spec.one_body.len() != orbitals || spec.one_body.iter().any(|row| row.len() != orbitals) {
        return Err(invalid(
            "estimate.force_cost.components",
            format!(
                "the one-body derivative of component {index} is not {orbitals} rows of \
                 {orbitals}, the orbitals of the dump"
            ),
        ));
    }
    let mut one_body = Matrix::zeros(orbitals, orbitals);
    for (p, row) in spec.one_body.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            one_body.set(p, q, *value);
        }
    }
    Ok(Derivative {
        one_body,
        two_body: spec.two_body.clone(),
    })
}

fn force_cost(
    ctx: &Ctx,
    spec: &ForceCost,
    orbitals: usize,
    state: &Statevector,
) -> Result<force_cost::Report> {
    let components = spec
        .components
        .iter()
        .enumerate()
        .map(|(index, component)| derivative(component, orbitals, index))
        .collect::<Result<Vec<_>>>()?;
    let estimator = match &spec.estimator {
        ForceEstimator::GroupedPauli {
            commutation,
            allocation,
        } => force_cost::Estimator::GroupedPauli {
            commutation: (*commutation).into(),
            allocation: allocation.into(),
        },
        ForceEstimator::PauliShadows {} => force_cost::Estimator::PauliShadows,
        ForceEstimator::FermionicShadows {} => force_cost::Estimator::FermionicShadows,
        ForceEstimator::NumberConservingShadows {} => {
            force_cost::Estimator::NumberConservingShadows
        }
    };
    let options = force_cost::Options {
        epsilon: spec.epsilon,
        failure_probability: spec.delta,
        estimator,
        basis: match spec.basis {
            Basis::Bound => Confidence::Bound,
            Basis::Estimate => Confidence::Estimate,
        },
    };
    force_cost::run(ctx, &components, Some(state), &options)
}

/// What an operator file is held against before a readout.
const PROPERTY_CHECK: &str = "the file's orbital count and sector against NORB, NELEC and MS2 of \
                              the request's FCIDUMP, and its recorded FCIDUMP hash against the \
                              hash of that text; the orbital hash too when the request gave one";

fn property_account(account: property::Account) -> PropertyAccountDoc {
    PropertyAccountDoc {
        properties: account.properties,
        epsilons: account.epsilons,
        failure_probability: account.failure_probability,
        grouped_settings: account.grouped_settings,
        shadow_variance_bound: account.shadow_variance_bound,
        counts: account
            .counts
            .into_iter()
            .map(|count| PropertyCountDoc {
                estimator: count.estimator,
                rule: count.rule,
                basis: confidence_name(count.basis),
                state_preparations: count.state_preparations,
            })
            .collect(),
        variances: account.variances,
    }
}

/// The estimator of a property readout: the request's, with the request's
/// seed.
fn property_estimator(request: &Estimate) -> Result<property::Estimator> {
    let seed = Some(request.seed);
    match &request.estimator {
        Estimator::Exact {} => Ok(property::Estimator::Exact),
        Estimator::GroupedPauli {
            commutation,
            allocation,
            shots,
        } => Ok(property::Estimator::GroupedPauli(
            pauli_estimation::Options {
                shots: *shots,
                allocation: allocation.into(),
                seed,
                grouping: grouping::Options {
                    commutation: (*commutation).into(),
                },
            },
        )),
        Estimator::FermionicShadows { snapshots, batches } => {
            Ok(property::Estimator::FermionicShadows(snapshot::Options {
                snapshots: *snapshots,
                batches: *batches,
                seed,
            }))
        }
        Estimator::PauliShadows { .. } => Err(QError::Internal {
            location: "quantum::estimate".into(),
            message: "a property readout was dispatched with the pauli_shadows estimator, \
                      which the resolver refuses"
                .into(),
        }),
    }
}

/// Read the operator file of a request, hold it against the request's
/// Hamiltonian, and estimate its properties on `state`.
fn read_properties(
    ctx: &Ctx,
    request: &Estimate,
    spec: &Properties,
    fermion: &Fermion,
    state: &Statevector,
) -> Result<PropertiesDoc> {
    ctx.check_cancelled()?;
    let file = property::read(&spec.text)?;
    file.check(&property::Expected {
        orbitals: Some(fermion.doc.orbitals),
        sector: Some(property::Sector {
            alpha: fermion.doc.alpha,
            beta: fermion.doc.beta,
        }),
        orbital_hash: spec.orbital_hash.as_deref(),
        fcidump: Some(&request.hamiltonian.text),
    })?;
    let selected = match &spec.select {
        None => file,
        Some(names) => {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            file.select(&names)?
        }
    };
    let options = property::Options {
        estimator: property_estimator(request)?,
        covariance: spec.covariance,
        targets: spec
            .targets
            .iter()
            .map(|target| property::Target {
                name: target.name.clone(),
                epsilon: target.epsilon,
            })
            .collect(),
        failure_probability: spec.delta.unwrap_or_else(default_property_delta),
    };
    let report = property::run(ctx, state, &selected, &options)?;
    Ok(PropertiesDoc {
        schema: property::SCHEMA,
        orbitals: selected.orbitals,
        core_orbitals: selected.core_orbitals,
        sector: PropertySectorDoc {
            alpha: selected.sector.alpha,
            beta: selected.sector.beta,
        },
        orbital_hash: selected.orbital_hash,
        fcidump_hash: selected.fcidump_hash,
        checked: PROPERTY_CHECK,
        estimator: report.estimator,
        qubits: report.qubits,
        shots: report.shots,
        settings: report.settings,
        properties: report
            .properties
            .into_iter()
            .map(|p| PropertyDoc {
                name: p.name,
                units: p.units,
                value: p.value,
                standard_error: p.standard_error,
                constant: p.constant,
                frozen_core: p.frozen_core,
                measured: p.measured,
                median_of_means: p.median_of_means,
                estimator: p.estimator,
                shots: p.shots,
                pauli_terms: p.pauli_terms,
                one_norm: p.one_norm,
                pruned_weight: p.pruned_weight,
                shadow_variance_bound: p.shadow_variance_bound,
                account: p.account.map(property_account),
            })
            .collect(),
        covariance: report.covariance,
        joint_account: report.joint_account.map(property_account),
        note: report.note,
    })
}

/// Run a resolved estimate request.
///
/// The second value is the refusal of a force cost that was asked for: the
/// data is complete without it, and the request has still failed.
pub(super) fn estimate(ctx: &Ctx, request: &Estimate) -> Result<(EstimateData, Option<QError>)> {
    ctx.check_cancelled()?;
    let fermion = prepare::load_fermion(ctx, &request.hamiltonian)?;
    let qubits = fermion.doc.qubits;
    let ceiling = rdm::MAX_SPIN_ORBITALS.min(measure::MAX_QUBITS);
    if qubits > ceiling {
        return Err(QError::Unsupported {
            what: format!("reduced density matrices on the {qubits} spin orbitals of this FCIDUMP"),
            hint: Some(format!(
                "qemicore_estim::rdm::MAX_SPIN_ORBITALS is {ceiling}: {} spatial orbitals, where \
                 the dense two-particle matrix and its Pauli decomposition are still held",
                ceiling / 2
            )),
        });
    }
    let operator = prepare::qubit_operator(&fermion)?;
    let built = prepare::build_state(ctx, &fermion, &request.state, None)?;
    let state = built.statevector(ctx)?;
    ctx.check_cancelled()?;

    let hamiltonian = Observable::from_pauli_sum(&operator.sum)?;
    let energy_readout = request
        .energy
        .as_ref()
        .map(|readout| {
            super::energy_readout::run(ctx, readout, request.seed, &fermion, &hamiltonian, &state)
        })
        .transpose()?;
    let scalars = scalar_observables(qubits, &hamiltonian)?;
    let figures = if matches!(request.estimator, Estimator::Exact {}) {
        exactly(ctx, &fermion, &state, &scalars, request.two_body)?
    } else {
        sampled(ctx, &state, scalars, request)?
    };

    let mut failure = None;
    let force = request.force_cost.as_ref().map(|spec| {
        match force_cost(ctx, spec, fermion.doc.orbitals, &state) {
            Ok(report) => ForceCostDoc {
                report: Some(ForceReportDoc {
                    components: report
                        .components
                        .iter()
                        .map(|c| ForceComponentDoc {
                            rdm_terms: c.rdm_terms,
                            rdm_weight: c.rdm_weight,
                            pauli_terms: c.pauli_terms,
                            one_norm: c.one_norm,
                        })
                        .collect(),
                    distinct_strings: report.distinct_strings,
                    settings: report.settings,
                    state_preparations: report.state_preparations,
                    basis: confidence_name(report.basis),
                    rule: report.rule,
                    excluded: report.excluded,
                }),
                refusal: None,
            },
            Err(refusal) => {
                failure = Some(refusal.clone());
                ForceCostDoc {
                    report: None,
                    refusal: Some(refusal),
                }
            }
        }
    });

    let properties = request
        .properties
        .as_ref()
        .map(|spec| read_properties(ctx, request, spec, &fermion, &state))
        .transpose()?;

    let [particles, sz, s_squared, energy] = figures.scalars;
    Ok((
        EstimateData {
            hamiltonian: operator.summary,
            state: built.doc,
            estimator: request.estimator.name(),
            qubits,
            seed: request.seed,
            one_rdm: figures.one_rdm,
            two_rdm: figures.two_rdm,
            particles,
            sz,
            s_squared,
            energy,
            assumed_real: figures.exact.is_none(),
            exact: figures.exact,
            sampling: figures.sampling,
            account: figures.account,
            force_cost: force,
            properties,
            energy_readout,
            note: "the particle number, S_z, S^2 and the energy are each estimated as one \
                   observable and carry that observable's standard error; a property contracted \
                   from estimated matrix elements would carry none and is not reported. The \
                   matrices of a shadow estimator hold the empirical means; the median of the \
                   batch means is given for the four scalars",
        },
        failure,
    ))
}

/// What the estimate verb offers, for the capability document.
pub(super) fn capabilities() -> serde_json::Value {
    use qemicore_estim::stats;
    serde_json::json!({
        "hamiltonian_formats": ["fcidump"],
        "state": "a state specification; see `states`",
        "max_qubits": rdm::MAX_SPIN_ORBITALS.min(measure::MAX_QUBITS),
        "max_spatial_orbitals": rdm::MAX_SPIN_ORBITALS.min(measure::MAX_QUBITS) / 2,
        "estimators": {
            "exact": {"error": "none: exact expectation values of the simulated state",
                      "also_reports": "N-representability checks, and with two_body the \
                                       energy contracted from the matrices"},
            "grouped_pauli": {"parameters": ["commutation", "allocation", "shots"],
                              "commutation": ["qwc", "commuting"],
                              "allocation": ["uniform", "weight_proportional",
                                             {"fractions": "one per setting"}],
                              "min_shots_per_setting": pauli_estimation::MIN_GROUP_SHOTS,
                              "max_strings": {"qwc": grouping::MAX_TERMS,
                                              "commuting": grouping::MAX_GENERAL_TERMS}},
            "pauli_shadows": {"parameters": ["snapshots", "batches"],
                              "ensemble": "random single-qubit Pauli bases",
                              "max_strings": grouping::MAX_TERMS},
            "fermionic_shadows": {"parameters": ["snapshots", "batches"],
                                  "ensemble": "random Majorana pairings",
                                  "number_conserving_variant": false},
        },
        "max_shots": measure::MAX_SHOTS,
        "figures": ["one_rdm", "two_rdm", "particles", "sz", "s_squared", "energy"],
        "layouts": {"one_rdm": ONE_LAYOUT, "two_rdm": TWO_LAYOUT},
        "two_body": {"what": "the spin-summed spatial two-particle matrix, each element one \
                              observable",
                     "size_rule": "reported whole whenever asked for: the register ceiling \
                                   bounds it at 8^4 values and as many standard errors"},
        "error_bars": "every figure is one observable with its estimator's standard error; \
                       nothing is contracted from estimated matrix elements",
        "target": {"parameters": ["epsilon", "delta"],
                   "applies_to": "every reported figure at once, by a union bound",
                   "labels": ["bound", "estimate"],
                   "estimate_uses": "the variances measured in the same run",
                   "min_delta": stats::MIN_FAILURE_PROBABILITY,
                   "refused_with": "exact"},
        "force_cost": {"input": "derivative integrals inline, one component each; epsilon, \
                                 delta, estimator, basis",
                       "estimators": ["grouped_pauli", "pauli_shadows", "fermionic_shadows",
                                      "number_conserving_shadows"],
                       "basis": ["bound", "estimate"],
                       "max_components": force_cost::MAX_COMPONENTS,
                       "refused": ["number_conserving_shadows: no constant is held for its \
                                    bound",
                                   "estimate with fermionic_shadows: its exact single-snapshot \
                                    variance is not implemented"],
                       "refusal": "kept in the result verbatim, and fails the request",
                       "excluded": force_cost::EXCLUDED},
        "properties": {
            "input": "an operator file as text, the document a job writes with \
                      task.operators (run --operators) beside the FCIDUMP",
            "schema": property::SCHEMA,
            "parameters": ["text", "select", "covariance", "targets", "delta", "orbital_hash"],
            "estimators": ["exact", "grouped_pauli", "fermionic_shadows"],
            "refused_with": "pauli_shadows",
            "checked_against_the_hamiltonian": PROPERTY_CHECK,
            "per_property": ["name", "units", "value", "standard_error", "constant",
                             "frozen_core", "measured", "estimator", "shots", "account"],
            "covariance": "by polarisation, from the same shots; sampled estimators only",
            "targets": "a precision per property in its own units; the joint account \
                        when there is more than one",
            "default_delta": default_property_delta(),
            "max_properties": property::MAX_PROPERTIES,
            "max_covariance_properties": property::MAX_COVARIANCE_PROPERTIES,
            "max_file_orbitals": property::MAX_FILE_ORBITALS,
            "seed": "the request's seed; the readout is a run of its own and its state \
                     preparations are counted apart from those of the matrices",
            "forces": "costed by force_cost, never read out",
        },
        "energy_readout": super::energy_readout::capabilities(),
        "executes_on": "the simulated statevector; no hardware backend",
    })
}
