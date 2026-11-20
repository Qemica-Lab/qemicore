//! What one quantum force costs in state preparations.
//!
//! A Hellmann–Feynman force component is the expectation value of a
//! derivative Hamiltonian,
//!
//! ```text
//! F_x = −⟨∂H/∂x⟩ = −( Σ_pq ∂h_pq/∂x Σ_σ ⟨a†_pσ a_qσ⟩ + ½ Σ_pqrs ∂(pq|rs)/∂x Γ_pqrs ),
//! ```
//!
//! a contraction of the one- and two-particle reduced density matrices with
//! derivative integrals that are computed classically. On a quantum computer
//! the density matrices are measured, every shot is one preparation of the
//! state — for a phase-estimated eigenstate, one run of phase estimation —
//! and the question this module answers is how many preparations make every
//! force component accurate to `ε_F` with probability `1 − δ`.
//!
//! # How the count is made
//!
//! Each component's derivative Hamiltonian is mapped to qubits with
//! `jordan_wigner::hamiltonian` and treated as one observable, so the count
//! is for the force itself and not for the max-norm of the density matrix:
//! errors of matrix elements that enter a component with small derivative
//! integrals matter less, and that is in the coefficients. All components
//! are read from the same shots, with a union bound over them.
//!
//! | estimator | rule for [`Confidence::Bound`] | needs for [`Confidence::Estimate`] |
//! |---|---|---|
//! | grouped Pauli | Hoeffding, [`crate::pauli_estimation::sample_complexity`] | the state |
//! | Pauli shadows | the smaller of median-of-means and Bernstein, [`crate::shadows::sample_complexity`] | the state |
//! | fermionic shadows | the same two, [`crate::fermionic_shadows::sample_complexity`] | refused |
//!
//! # Refusals
//!
//! The rule that keeps a Toffoli count refused when its constant is unknown
//! applies here. A count is refused, and never estimated from a guess,
//!
//! - for [`Estimator::NumberConservingShadows`]: shadow schemes whose
//!   variance scales with the electron number are published with `O(·)`
//!   bounds, and this crate holds no constant for them;
//! - for [`Confidence::Estimate`] without the state: a central-limit count
//!   needs variances, and none is assumed;
//! - for [`Confidence::Estimate`] with fermionic shadows: the exact
//!   single-snapshot variance of that ensemble is not implemented.
//!
//! # What the number leaves out
//!
//! It is the sampling cost of the Hellmann–Feynman term alone. It does not
//! include the Pulay and orbital-response terms of a finite basis, the
//! classical nuclear-repulsion derivative, the gates of one state
//! preparation (that is `qemicore_resource`), or the bias from a state that
//! is not an exact eigenstate. [`EXCLUDED`] travels with every report.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::jordan_wigner;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;

use crate::fermionic_shadows;
use crate::grouping::{self, Commutation};
use crate::observable::{Observable, TermIndex};
use crate::pauli_estimation::{self, Allocation, Target};
use crate::shadows;
use crate::stats::{self, Confidence};

/// Most force components one report covers.
pub const MAX_COMPONENTS: usize = 4096;

/// What a reported count does not include.
pub const EXCLUDED: &str = "Sampling cost of the Hellmann-Feynman term only: Pulay and \
    orbital-response terms, the nuclear-repulsion derivative, the gate cost of one state \
    preparation and the bias of an inexact eigenstate are NOT included";

/// The derivative of the electronic Hamiltonian with respect to one nuclear
/// coordinate, over spatial orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct Derivative {
    /// `∂h_pq/∂x`.
    pub one_body: Matrix<f64>,
    /// `∂(pq|rs)/∂x`, flat at `((p·m + q)·m + r)·m + s`, chemists' notation.
    pub two_body: Vec<f64>,
}

/// How the reduced density matrices would be measured.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimator {
    /// Grouped Pauli measurement.
    GroupedPauli {
        /// Which strings share a setting.
        commutation: Commutation,
        /// How shots are divided among settings.
        allocation: Allocation,
    },
    /// Random Pauli-basis classical shadows.
    PauliShadows,
    /// Random Majorana-pairing classical shadows.
    FermionicShadows,
    /// A particle-number-conserving shadow scheme with electron-number
    /// scaling. Always refused: no constant is available for its bound.
    NumberConservingShadows,
}

/// The target and the estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// `ε_F`: largest acceptable error of any force component, in Hartree
    /// per Bohr when the derivative integrals are.
    pub epsilon: f64,
    /// `δ`: probability that some component misses by more than `ε_F`.
    pub failure_probability: f64,
    /// The measurement scheme.
    pub estimator: Estimator,
    /// Whether to report a rigorous bound or a central-limit estimate.
    pub basis: Confidence,
}

/// One force component as a measurement problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Component {
    /// Non-zero derivative integrals `∂(pq|rs)/∂x`: the two-particle matrix
    /// elements this component reads.
    pub rdm_terms: usize,
    /// `Σ |∂(pq|rs)/∂x|` over them.
    pub rdm_weight: f64,
    /// Non-identity Pauli strings of the qubit operator.
    pub pauli_terms: usize,
    /// `λ = Σ |c_k|` over them.
    pub one_norm: f64,
}

/// The cost of one force.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Each component, in input order.
    pub components: Vec<Component>,
    /// Distinct Pauli strings across all components.
    pub distinct_strings: usize,
    /// Distinct measurement settings, for a grouped estimator.
    pub settings: Option<usize>,
    /// State preparations for every component to be within `ε_F` with
    /// probability `1 − δ`.
    pub state_preparations: u64,
    /// What that count rests on.
    pub basis: Confidence,
    /// The inequality or approximation that produced it.
    pub rule: &'static str,
    /// What the count leaves out: [`EXCLUDED`].
    pub excluded: &'static str,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "force_cost".into(),
        message,
    }
}

fn refuse(what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

fn observables(components: &[Derivative]) -> Result<(Vec<Observable>, Vec<Component>)> {
    let Some(first) = components.first() else {
        return Err(invalid("a force has at least one component".into()));
    };
    if components.len() > MAX_COMPONENTS {
        return Err(refuse(
            &format!("{} force components in one report", components.len()),
            "one report covers at most 4096 components",
        ));
    }
    let m = first.one_body.rows();
    let mut out = Vec::with_capacity(components.len());
    let mut summary = Vec::with_capacity(components.len());
    for (x, component) in components.iter().enumerate() {
        if component.one_body.rows() != m || component.one_body.cols() != m {
            return Err(invalid(format!(
                "component {x} has a {}x{} one-body derivative; the first is over {m} orbitals",
                component.one_body.rows(),
                component.one_body.cols()
            )));
        }
        // The mapping checks the two-body length and finiteness itself.
        let operator = jordan_wigner::hamiltonian(&component.one_body, &component.two_body)
            .map_err(|error| match error {
                QError::Numeric { message, .. } => invalid(format!("component {x}: {message}")),
                other => other,
            })?;
        let observable = Observable::from_pauli_sum(&operator).map_err(|_| {
            invalid(format!(
                "component {x}: the derivative integrals do not define a Hermitian operator"
            ))
        })?;
        summary.push(Component {
            rdm_terms: component.two_body.iter().filter(|v| **v != 0.0).count(),
            rdm_weight: component.two_body.iter().fold(0.0, |acc, v| acc + v.abs()),
            pauli_terms: observable.terms().len(),
            one_norm: observable.one_norm(),
        });
        out.push(observable);
    }
    Ok((out, summary))
}

fn state_for_estimate(state: Option<&Statevector>) -> Result<&Statevector> {
    state.ok_or_else(|| {
        refuse(
            "a central-limit estimate of the force cost without the state",
            "the estimate needs the variances of the derivative Hamiltonians in the state, \
             and none is assumed; supply the state or ask for Confidence::Bound",
        )
    })
}

/// A count and how it was reached.
struct Counted {
    state_preparations: u64,
    rule: &'static str,
    settings: Option<usize>,
    distinct_strings: usize,
}

const RULE_HOEFFDING: &str = "Hoeffding with a union bound over components";
const RULE_SHADOW_BOUND: &str =
    "the smaller of median-of-means and Bernstein, union bound over components";
const RULE_CLT: &str = "central limit theorem with exact variances, Bonferroni over components";

fn missing_estimate() -> QError {
    QError::Internal {
        location: "qemicore_estim::force_cost".into(),
        message: "variances were supplied and no estimate came back".into(),
    }
}

fn distinct_strings(observables: &[Observable]) -> Result<usize> {
    Ok(TermIndex::new(observables, grouping::MAX_TERMS)?
        .strings
        .len())
}

fn grouped_pauli(
    ctx: &Ctx,
    observables: &[Observable],
    state: Option<&Statevector>,
    options: &Options,
    commutation: Commutation,
    allocation: &Allocation,
) -> Result<Counted> {
    let plan = pauli_estimation::plan(ctx, observables, &grouping::Options { commutation })?;
    let target = Target {
        epsilon: options.epsilon,
        failure_probability: options.failure_probability,
        allocation: allocation.clone(),
    };
    let (state_preparations, rule) = match options.basis {
        Confidence::Bound => {
            let account = pauli_estimation::sample_complexity(&plan, &target, None)?;
            (account.hoeffding.total, RULE_HOEFFDING)
        }
        Confidence::Estimate => {
            let state = state_for_estimate(state)?;
            let variances = pauli_estimation::exact_variances(ctx, state, &plan)?;
            let account = pauli_estimation::sample_complexity(&plan, &target, Some(&variances))?;
            (account.clt.ok_or_else(missing_estimate)?.total, RULE_CLT)
        }
    };
    Ok(Counted {
        state_preparations,
        rule,
        settings: Some(plan.groups()),
        distinct_strings: plan.grouping.coverage.requested,
    })
}

fn pauli_shadows(
    ctx: &Ctx,
    observables: &[Observable],
    state: Option<&Statevector>,
    options: &Options,
) -> Result<Counted> {
    let (epsilon, delta) = (options.epsilon, options.failure_probability);
    let (state_preparations, rule) = match options.basis {
        Confidence::Bound => {
            let account = shadows::sample_complexity(observables, epsilon, delta, None)?;
            (account.bound().0, RULE_SHADOW_BOUND)
        }
        Confidence::Estimate => {
            let state = state_for_estimate(state)?;
            let variances = shadows::exact_variances(ctx, state, observables)?;
            let account =
                shadows::sample_complexity(observables, epsilon, delta, Some(&variances))?;
            (
                account.clt_snapshots.ok_or_else(missing_estimate)?,
                RULE_CLT,
            )
        }
    };
    Ok(Counted {
        state_preparations,
        rule,
        settings: None,
        distinct_strings: distinct_strings(observables)?,
    })
}

fn fermionic(observables: &[Observable], options: &Options) -> Result<Counted> {
    if options.basis == Confidence::Estimate {
        return Err(refuse(
            "a central-limit estimate of the force cost under fermionic shadows",
            "the exact single-snapshot variance of the Majorana-pairing ensemble is not \
             implemented; ask for Confidence::Bound",
        ));
    }
    let account = fermionic_shadows::sample_complexity(
        observables,
        options.epsilon,
        options.failure_probability,
        None,
    )?;
    Ok(Counted {
        state_preparations: account.bound().0,
        rule: RULE_SHADOW_BOUND,
        settings: None,
        distinct_strings: distinct_strings(observables)?,
    })
}

fn number_conserving() -> QError {
    refuse(
        "a force cost under number-conserving shadows",
        "their sample bounds are published as O(·) statements in the electron number; this \
         crate holds no constant for them and does not implement the estimator",
    )
}

/// The number of state preparations for every Hellmann–Feynman force
/// component to be within `options.epsilon` with probability
/// `1 − options.failure_probability`.
///
/// `state` is read only for [`Confidence::Estimate`], which needs the
/// variances of the derivative Hamiltonians in it.
///
/// # Errors
/// [`QError::Unsupported`] for the refusals listed in the module
/// documentation, for more than [`MAX_COMPONENTS`] components, and for more
/// distinct Pauli strings than the estimators hold;
/// [`QError::InvalidInput`] for no components, mismatched or non-finite
/// derivative integrals, integrals that do not define a Hermitian operator,
/// or a malformed target; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    components: &[Derivative],
    state: Option<&Statevector>,
    options: &Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    stats::check_target(
        options.epsilon,
        options.failure_probability,
        components.len().max(1),
    )?;
    if options.estimator == Estimator::NumberConservingShadows {
        return Err(number_conserving());
    }
    let (observables, summary) = observables(components)?;
    let counted = match &options.estimator {
        Estimator::GroupedPauli {
            commutation,
            allocation,
        } => grouped_pauli(ctx, &observables, state, options, *commutation, allocation)?,
        Estimator::PauliShadows => pauli_shadows(ctx, &observables, state, options)?,
        Estimator::FermionicShadows => fermionic(&observables, options)?,
        Estimator::NumberConservingShadows => return Err(number_conserving()),
    };
    Ok(Report {
        components: summary,
        distinct_strings: counted.distinct_strings,
        settings: counted.settings,
        state_preparations: counted.state_preparations,
        basis: options.basis,
        rule: counted.rule,
        excluded: EXCLUDED,
    })
}
