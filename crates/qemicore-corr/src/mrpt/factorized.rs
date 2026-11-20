//! NEVPT2 and CASPT2 from three-index integral factors: no `nbf⁴` array, no
//! `nmo⁴` array, and no four-index array over the orbitals at all.
//!
//! The dense entry points ([`super::nevpt2::run`], [`super::caspt2::run`])
//! take the all-orbital integrals of
//! [`crate::casscf::CasscfResult::orbital_hamiltonian`], `nmo⁴` numbers, and
//! copy the `(m+v)²(c+m)²` of them that carry a core or an external label.
//! Here the integrals arrive as factors,
//!
//! ```text
//! (μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ
//! ```
//!
//! and the theories are the factored evaluation of this crate, unchanged:
//! the same active-space vectors, the same eight classes, the same
//! equations, run by the same code. What differs is the reference problem
//! they are handed (`mrpt/factored/factors.rs`): the Fock matrices and the
//! active Hamiltonian are built from the factors as Coulomb and exchange
//! matrices, and the labelled integrals of `H|0⟩` — every one of which has
//! the form `(pq|rs)` with `p, r` active or external and `q, s` correlated
//! core or active — are read as `Σ_Q B^Q_pq B^Q_rs`, one dot product when a
//! label set is loaded.
//!
//! # Which integrals each class reads
//!
//! With `i, j` correlated core, `t, u, v` active and `a, b` external:
//!
//! | class        | two-electron integrals         | Fock elements |
//! |--------------|--------------------------------|---------------|
//! | `V(0)_ij,ab` | `(ai\|bj)`                     | —             |
//! | `V(−1)_i,ab` | `(ai\|bu)`                     | —             |
//! | `V(+1)_ij,a` | `(ai\|tj)`                     | —             |
//! | `V(−2)_ab`   | `(au\|bv)`                     | —             |
//! | `V(+2)_ij`   | `(ti\|uj)`                     | —             |
//! | `V(0)_i,a`   | `(ai\|tu)`, `(au\|ti)`         | `F^c_ai`      |
//! | `V(−1)_a`    | `(au\|tv)`                     | `F^c_au`      |
//! | `V(+1)_i`    | `(ti\|uv)`                     | `F^c_ti`      |
//!
//! No class has an integral with more than two external indices, and none
//! has two indices of one electron both external: `B^Q_ab` is never needed.
//!
//! # Two sets of factors
//!
//! A reference names the factors its mean field is built from and,
//! optionally, a second set for the labelled integrals. The first defines
//! the reference: the core energy, both Fock matrices, the active
//! Hamiltonian and with it the state; for a CASSCF reference it must be the
//! set the orbitals were optimised with, or the state found here is not the
//! CASSCF state and [`run`] refuses. The second enters `H|0⟩` only. With
//! density fitting that is the conventional division — a `JKFIT` set for
//! the first, a correlation-fitting (`RIFIT`) set for the second; with
//! Cholesky vectors one set serves both, and with one fitted set for both
//! the set is being used for one of two things it was not made for. The
//! tests measure all three.
//!
//! # Storage and cost
//!
//! Kept: `N·(m+v)·(c+m)` numbers, the correlation factors over
//! particle–hole pairs in the semicanonical frame, and what the factored
//! evaluation keeps of its own (active-space vectors and, for CASPT2, ten
//! vectors of the `O(c²v²)` unknowns). Transient: the mean-field factors
//! over orbital-by-occupied pairs, `N·n·(c+m)`. Time beyond the dense
//! route's: `O(N·nbf²·n)` for the transformations, and `N` multiplications
//! for each integral read, `O(N·(m+v)²(c+m)²)` in all — the cost of
//! assembling the array the dense route copies, paid without storing it.
//!
//! # Error
//!
//! With factors exact to rounding every number is the dense one (tested to
//! `1e-9` Eh). With coarser factors it is the perturbation theory of the
//! factorised Hamiltonian; the budget carries one factorisation term per
//! set of factors, the heuristic of [`crate::cc::factorized`] under its
//! label. A second-order energy is not variational in the integrals, so no
//! bound is offered.

use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

use super::caspt2::{self, Report, Solve};
use super::factored::factors::{Sizes, Source};
use super::frame::{invalid, numeric};
use super::nevpt2::{self, Nevpt2Result};
use super::{Baseline, CASSCF_ENERGY_TOLERANCE, Entry, Settings, factored, method_term};
use crate::active::ActiveSpace;
use crate::casci::{self, Sector};
use crate::casscf::ORTHONORMALITY_TOLERANCE;
use crate::casscf::factorized::{self as casscf, FactorizedCasscf, factors};
use crate::cc::factorized::{Factorization, Factors};

/// What a factorised multireference perturbation theory is evaluated on.
///
/// The counterpart of [`super::Reference`] with the all-orbital integrals
/// replaced by the orbitals and the factors they would be transformed from.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian over the basis functions, `nbf × nbf`.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`.
    pub overlap: &'a Matrix<f64>,
    /// Orbitals, `nbf × nmo`, in columns, in the order `space` names them.
    pub coefficients: &'a Matrix<f64>,
    /// The factors every mean-field quantity and the active Hamiltonian are
    /// built from: for a CASSCF reference, the set it was optimised with.
    pub factors: Factors<'a>,
    /// The factors the labelled integrals of `H|0⟩` are read from, or `None`
    /// to read them from `factors` too.
    pub correlation: Option<Factors<'a>>,
    /// The core/active partition of the orbitals; the rest are external.
    pub space: &'a ActiveSpace,
    /// Active electrons by spin.
    pub sector: Sector,
    /// The constant carried into the energies; zero for a molecule whose
    /// nuclear repulsion is added by the caller.
    pub constant: f64,
}

impl<'a> Reference<'a> {
    /// The reference a converged factorised CASSCF defines, in the
    /// Hamiltonian it was converged in, with one set of factors for
    /// everything. Set [`Self::correlation`] on the result to read the
    /// labelled integrals from another set.
    #[must_use]
    pub fn from_casscf(result: &'a FactorizedCasscf, hamiltonian: &casscf::Reference<'a>) -> Self {
        Self {
            core_hamiltonian: hamiltonian.core_hamiltonian,
            overlap: hamiltonian.overlap,
            coefficients: &result.coefficients,
            factors: hamiltonian.factors,
            correlation: None,
            space: &result.space,
            sector: result.sector,
            constant: 0.0,
        }
    }
}

/// What the factors of an evaluation say about themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct Factorizations {
    /// The factors the mean field and the reference were built from.
    pub mean_field: Factorization,
    /// The second set, when the labelled integrals were read from one.
    pub correlation: Option<Factorization>,
}

impl Factorizations {
    /// The budget terms of the factors: one per set, heuristics both.
    fn push_to(&self, budget: &mut Budget) {
        budget.push(self.mean_field.error_term());
        if let Some(correlation) = &self.correlation {
            budget.push(correlation.error_term());
        }
    }
}

/// A NEVPT2 result from factors.
#[derive(Debug, Clone)]
pub struct FactorizedNevpt2 {
    /// The result, in the dense module's own type; its budget carries the
    /// factorisation terms beside the method term.
    pub nevpt2: Nevpt2Result,
    /// The factors' own error measures.
    pub factorizations: Factorizations,
    /// The storage the evaluation was admitted for.
    pub workspace_bytes: u64,
}

/// A CASPT2 result from factors.
#[derive(Debug, Clone)]
pub struct FactorizedCaspt2 {
    /// The result and what its iterations did, in the dense module's own
    /// type; the result's budget carries the factorisation terms beside the
    /// method term.
    pub report: Report,
    /// The factors' own error measures.
    pub factorizations: Factorizations,
    /// The storage the evaluation was admitted for.
    pub workspace_bytes: u64,
}

/// The multireference baseline of one factorised CASSCF state.
#[derive(Debug, Clone)]
pub struct FactorizedBaseline {
    /// CASSCF and each evaluated theory, as [`super::run`] lays them out.
    /// Every entry's budget carries the factorisation terms.
    pub baseline: Baseline,
    /// The factors' own error measures.
    pub factorizations: Factorizations,
    /// What the CASPT2 iterations did, when CASPT2 was evaluated.
    pub solve: Option<Solve>,
}

/// The sizes the storage of a factorised evaluation is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Atomic-orbital basis functions.
    pub basis_functions: usize,
    /// Molecular orbitals.
    pub orbitals: usize,
    /// Vectors of the factors the mean field is built from.
    pub mean_field_vectors: usize,
    /// Vectors of the factors the labelled integrals are read from: the
    /// same number when one set serves both.
    pub correlation_vectors: usize,
}

impl Dimensions {
    fn sizes(self) -> Sizes {
        Sizes {
            orbitals: self.orbitals,
            basis_functions: self.basis_functions,
            mean_field: self.mean_field_vectors,
            correlation: self.correlation_vectors,
        }
    }
}

/// Peak memory admission of [`evaluate_nevpt2`], in bytes, before anything
/// is computed: what the factored NEVPT2 keeps and builds, with the
/// `8(m+v)²(c+m)²` array of the dense route replaced by `8·N·(m+v)·(c+m)`
/// for the correlation factors over particle–hole pairs, plus the transient
/// mean-field factors, `8·N·n·(c+m)`. The figure depends on the size of the
/// thread pool it is called in; the caller's factors are additional.
///
/// # Errors
/// The refusals of [`evaluate_nevpt2`] that depend on the shape alone.
pub fn nevpt2_workspace_bytes(
    dimensions: Dimensions,
    space: &ActiveSpace,
    sector: Sector,
    settings: &nevpt2::Settings,
) -> Result<u64> {
    nevpt2::check_settings(settings)?;
    if settings.evaluation != nevpt2::Evaluation::Factored {
        return Err(refuse_frame("NEVPT2"));
    }
    factored::workspace_bytes_factors(&dimensions.sizes(), space, sector, settings)
}

/// Peak memory admission of [`evaluate_caspt2`], in bytes, before anything
/// is computed: as [`nevpt2_workspace_bytes`], with what the factored CASPT2
/// keeps of its own — ten vectors of the `O(c²v²)` unknowns among it.
///
/// # Errors
/// The refusals of [`evaluate_caspt2`] that depend on the shape alone.
pub fn caspt2_workspace_bytes(
    dimensions: Dimensions,
    space: &ActiveSpace,
    sector: Sector,
    settings: &caspt2::Settings,
) -> Result<u64> {
    if settings.evaluation != caspt2::Evaluation::Factored {
        return Err(refuse_frame("CASPT2"));
    }
    caspt2::check_settings(settings)?;
    factored::caspt2::workspace_bytes_factors(&dimensions.sizes(), space, sector, settings)
}

/// A reference checked and written as the builder reads it, with what its
/// factors say about themselves.
struct Prepared<'a> {
    source: Source<'a>,
    factorizations: Factorizations,
}

/// Check the matrices, the orbitals and the factors of a reference.
fn prepare<'a>(ctx: &Ctx, reference: &Reference<'a>, root: casci::Root) -> Result<Prepared<'a>> {
    let c = reference.coefficients;
    let (nbf, nmo) = (c.rows(), c.cols());
    let field = "corr.mrpt.reference";
    let square = |m: &Matrix<f64>| m.rows() == nbf && m.cols() == nbf;
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            field,
            format!("{nmo} orbitals over {nbf} basis functions is not an orbital set"),
        ));
    }
    if !square(reference.core_hamiltonian) || !square(reference.overlap) {
        return Err(invalid(
            field,
            format!("the one-electron matrices are not {nbf}x{nbf}"),
        ));
    }
    if !(reference.core_hamiltonian.all_finite()
        && reference.overlap.all_finite()
        && c.all_finite()
        && reference.constant.is_finite())
    {
        return Err(invalid(
            field,
            "a matrix or the constant is not finite".into(),
        ));
    }
    let symmetric = |m: &Matrix<f64>| m.is_symmetric(1e-10 * m.max_abs().max(1.0));
    if !symmetric(reference.core_hamiltonian) || !symmetric(reference.overlap) {
        return Err(invalid(
            field,
            "the core Hamiltonian or the overlap is not symmetric".into(),
        ));
    }
    let metric = c.transpose().matmul(reference.overlap)?.matmul(c)?;
    let mut deviation = 0.0_f64;
    for p in 0..nmo {
        for q in 0..nmo {
            let target = if p == q { 1.0 } else { 0.0 };
            deviation = deviation.max((metric.get(p, q) - target).abs());
        }
    }
    if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            field,
            format!(
                "the orbitals are not orthonormal in the supplied overlap: max |CᵀSC − 1| = \
                 {deviation:e}, above {ORTHONORMALITY_TOLERANCE:e}"
            ),
        ));
    }
    factors::check(ctx, &reference.factors, nbf)?;
    if let Some(correlation) = &reference.correlation {
        factors::check(ctx, correlation, nbf)?;
    }
    // The estimates count the orbitals that hold electrons: all of them for
    // the mean field, the correlated ones for the labelled integrals.
    let occupied = reference.space.core.len() + reference.space.active.len();
    let factorizations = Factorizations {
        mean_field: factors::measure(&reference.factors, c, occupied),
        correlation: reference
            .correlation
            .as_ref()
            .map(|correlation| factors::measure(correlation, c, occupied)),
    };
    Ok(Prepared {
        source: Source {
            core_hamiltonian: reference.core_hamiltonian,
            coefficients: c,
            mean_field: reference.factors,
            correlation: reference.correlation.unwrap_or(reference.factors),
            space: reference.space,
            sector: reference.sector,
            constant: reference.constant,
            root,
        },
        factorizations,
    })
}

/// The determinant frame reads the all-orbital array and has no factorised
/// form.
fn refuse_frame(theory: &str) -> QError {
    QError::Unsupported {
        what: format!("{theory} in the determinant frame from factorised integrals"),
        hint: Some(
            "the frame applies the Hamiltonian over determinants of all orbitals and reads \
             the n^4 array; use the factored evaluation, or the dense entry point"
                .into(),
        ),
    }
}

/// NEVPT2 energies of a reference from three-index factors.
///
/// As [`super::nevpt2::run`] with [`nevpt2::Evaluation::Factored`]: the
/// strongly contracted energy always, the partially contracted and
/// uncontracted ones on request.
///
/// # Errors
/// [`QError::InvalidInput`] for matrices that disagree in shape or are not
/// finite or symmetric, orbitals that are not orthonormal, factors that are
/// not finite, not symmetric, or do not match the basis or their stated
/// origin, a malformed partition or sector, more frozen orbitals than core
/// orbitals and an overlap threshold outside `(0, 1)`;
/// [`QError::Unsupported`] for [`nevpt2::Evaluation::Frame`], for factors
/// that are linearly dependent by count, and above the determinant ceiling
/// of [`crate::casci`] for the reference or any sector with up to two
/// electrons added or removed; [`QError::MemoryExceeded`] when the workspace
/// does not fit the budget; [`QError::Numeric`] when the reference fails
/// [`super::REFERENCE_TOLERANCE`] or a perturber the perturbation couples to
/// does not lie above the reference; and [`QError::Cancelled`] on
/// cancellation.
pub fn evaluate_nevpt2(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &nevpt2::Settings,
) -> Result<FactorizedNevpt2> {
    evaluate_nevpt2_root(ctx, reference, casci::Root::Lowest, settings)
}

/// [`evaluate_nevpt2`] on the state `root` names instead of the lowest
/// state of the sector, as [`super::nevpt2::run_root`].
///
/// # Errors
/// As [`evaluate_nevpt2`], and the refusals of [`casci::solve`] for `root`.
pub fn evaluate_nevpt2_root(
    ctx: &Ctx,
    reference: &Reference<'_>,
    root: casci::Root,
    settings: &nevpt2::Settings,
) -> Result<FactorizedNevpt2> {
    let ctx = ctx.child("corr/mrpt/nevpt2/factorized");
    ctx.check_cancelled()?;
    nevpt2::check_settings(settings)?;
    if settings.evaluation != nevpt2::Evaluation::Factored {
        return Err(refuse_frame("NEVPT2"));
    }
    let Prepared {
        source,
        factorizations,
    } = prepare(&ctx, reference, root)?;
    let workspace_bytes =
        factored::workspace_bytes_factors(&source.sizes(), source.space, source.sector, settings)?;
    let mut nevpt2 = factored::evaluate_factors(&ctx, &source, settings)?;
    factorizations.push_to(&mut nevpt2.budget);
    Ok(FactorizedNevpt2 {
        nevpt2,
        factorizations,
        workspace_bytes,
    })
}

/// CASPT2 second-order energy of a reference from three-index factors, with
/// what its iterations did.
///
/// As [`super::caspt2::run_report`] with
/// [`caspt2::Evaluation::Factored`].
///
/// # Errors
/// As [`evaluate_nevpt2`] for the reference, the factors and the memory;
/// [`QError::InvalidInput`] for a shift, an IPEA shift or a regulariser
/// [`caspt2::run`] refuses, a tolerance outside `(0, 1)` or no iteration
/// allowed;
/// [`QError::Unsupported`] for [`caspt2::Evaluation::Frame`];
/// [`QError::Numeric`] when — without an imaginary shift — a state the
/// perturbation couples to has a denominator that is not positive after the
/// real shift, when the first-order equations do not reach the tolerance in
/// the iterations allowed, with the residual history in the message, and
/// when the search for the smallest denominator does not converge.
pub fn evaluate_caspt2(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &caspt2::Settings,
) -> Result<FactorizedCaspt2> {
    evaluate_caspt2_root(ctx, reference, casci::Root::Lowest, settings)
}

/// [`evaluate_caspt2`] on the state `root` names instead of the lowest
/// state of the sector, as [`super::caspt2::run_report_root`].
///
/// # Errors
/// As [`evaluate_caspt2`], and the refusals of [`casci::solve`] for `root`.
pub fn evaluate_caspt2_root(
    ctx: &Ctx,
    reference: &Reference<'_>,
    root: casci::Root,
    settings: &caspt2::Settings,
) -> Result<FactorizedCaspt2> {
    let ctx = ctx.child("corr/mrpt/caspt2/factorized");
    ctx.check_cancelled()?;
    if settings.evaluation != caspt2::Evaluation::Factored {
        return Err(refuse_frame("CASPT2"));
    }
    caspt2::check_settings(settings)?;
    let Prepared {
        source,
        factorizations,
    } = prepare(&ctx, reference, root)?;
    let workspace_bytes = factored::caspt2::workspace_bytes_factors(
        &source.sizes(),
        source.space,
        source.sector,
        settings,
    )?;
    let (mut result, solve) = factored::caspt2::evaluate_factors(&ctx, &source, settings, true)?;
    factorizations.push_to(&mut result.budget);
    Ok(FactorizedCaspt2 {
        report: Report {
            result,
            evaluation: caspt2::Evaluation::Factored,
            solve: Some(solve),
        },
        factorizations,
        workspace_bytes,
    })
}

/// Evaluate the requested multireference perturbation theories on a
/// converged factorised CASSCF state and return them beside its energy.
///
/// The counterpart of [`super::run`]. `reference` is the Hamiltonian and
/// the orbitals — [`Reference::from_casscf`], with a second set of factors
/// for the labelled integrals if wanted — and `casscf` the state it must
/// reproduce: each theory re-solves the reference from the factors, and the
/// energy it finds must be the CASSCF energy to
/// [`CASSCF_ENERGY_TOLERANCE`]. The entries are in the dense order — CASSCF,
/// SC-NEVPT2, PC-NEVPT2, uncontracted NEVPT2, CASPT2 — and each carries its
/// method term, the factorisation term of a second set of factors when
/// there is one, and the CASSCF budget, which holds the convergence term
/// and the factorisation term of the first set. Heuristics only; no entry
/// is a bound.
///
/// # Errors
/// Everything [`evaluate_nevpt2`] and [`evaluate_caspt2`] return, and
/// [`QError::Numeric`] when a theory's reference is not the CASSCF state.
pub fn run(
    ctx: &Ctx,
    casscf: &FactorizedCasscf,
    reference: &Reference<'_>,
    settings: &Settings,
) -> Result<FactorizedBaseline> {
    let ctx = ctx.child("corr/mrpt/factorized");
    ctx.check_cancelled()?;
    if casscf.state_average.is_some() {
        return Err(QError::Unsupported {
            what: "one multireference baseline of a state-averaged factorised CASSCF: the \
                   energy of the average is a weighted sum of states, and each state is \
                   corrected on its own"
                .into(),
            hint: Some(
                "evaluate each state of the average with mrpt::factorized::run_states".into(),
            ),
        });
    }
    baseline(
        &ctx,
        casscf,
        reference,
        settings,
        casci::Root::Lowest,
        casscf.energy_total,
        casscf.energy_electronic,
    )
}

/// Evaluate the requested theories on each state of a state-averaged
/// factorised CASSCF, in the averaged orbitals: the counterpart of
/// [`super::run_states`], one [`FactorizedBaseline`] per state in the order
/// of [`FactorizedCasscf::state_average`], each state re-solved from the
/// factors as state `k` of the `N` lowest of the sector's spin and held to
/// its CASSCF energy.
///
/// # Errors
/// As [`run`], with [`QError::InvalidInput`] for a CASSCF that is not
/// state-averaged.
pub fn run_states(
    ctx: &Ctx,
    casscf: &FactorizedCasscf,
    reference: &Reference<'_>,
    settings: &Settings,
) -> Result<Vec<FactorizedBaseline>> {
    let ctx = ctx.child("corr/mrpt/factorized");
    ctx.check_cancelled()?;
    let Some(states) = casscf.state_average.as_ref() else {
        return Err(QError::InvalidInput {
            field: "casscf.state_average".into(),
            message: "a state-specific CASSCF has one state: evaluate it with \
                      mrpt::factorized::run"
                .into(),
        });
    };
    let count = states.len();
    states
        .iter()
        .enumerate()
        .map(|(index, state)| {
            baseline(
                &ctx,
                casscf,
                reference,
                settings,
                casci::Root::OfSpin { index, count },
                state.energy_total,
                state.energy_total - casscf.energy_nuclear,
            )
        })
        .collect()
}

/// The baseline of the state `root` names, whose CASSCF energies are
/// `energy_total` and `electronic`.
fn baseline(
    ctx: &Ctx,
    casscf: &FactorizedCasscf,
    reference: &Reference<'_>,
    settings: &Settings,
    root: casci::Root,
    energy_total: f64,
    electronic: f64,
) -> Result<FactorizedBaseline> {
    // The constant of the reference is part of its electronic energy.
    let same_state = |energy: f64| -> Result<()> {
        let scale = electronic.abs().max(1.0);
        if (energy - electronic).abs() > CASSCF_ENERGY_TOLERANCE * scale {
            return Err(numeric(
                "corr/mrpt",
                format!(
                    "the reference state re-solved in the supplied orbitals and factors has \
                     energy {energy}, not the CASSCF energy {electronic}"
                ),
            ));
        }
        Ok(())
    };
    // `theory` names the method term, as the dense baseline names it.
    let entry = |theory: &str,
                 method: String,
                 electronic: f64,
                 correction: f64,
                 factorizations: &Factorizations| {
        let mut budget = Budget::new();
        budget.push(method_term(theory, correction));
        if let Some(correlation) = &factorizations.correlation {
            budget.push(correlation.error_term());
        }
        budget.terms.extend(casscf.budget.terms.iter().cloned());
        Entry {
            method,
            energy_total: electronic + casscf.energy_nuclear,
            correction,
            budget,
        }
    };
    let mut entries = vec![Entry {
        method: "CASSCF".into(),
        energy_total,
        correction: 0.0,
        budget: casscf.budget.clone(),
    }];
    let mut factorizations = None;
    let nevpt2 = match &settings.nevpt2 {
        Some(own) => {
            let found = evaluate_nevpt2_root(ctx, reference, root, own)?;
            same_state(found.nevpt2.reference_energy)?;
            let result = found.nevpt2;
            let variants = [
                ("SC-NEVPT2", Some(&result.strongly_contracted)),
                ("PC-NEVPT2", result.partially_contracted.as_ref()),
                ("uncontracted NEVPT2", result.uncontracted.as_ref()),
            ];
            for (name, variant) in variants {
                if let Some(variant) = variant {
                    entries.push(entry(
                        name,
                        name.into(),
                        variant.total,
                        variant.correction,
                        &found.factorizations,
                    ));
                }
            }
            factorizations = Some(found.factorizations);
            Some(result)
        }
        None => None,
    };
    let mut solve = None;
    let caspt2 = match &settings.caspt2 {
        Some(own) => {
            let found = evaluate_caspt2_root(ctx, reference, root, own)?;
            let result = found.report.result;
            same_state(result.reference_energy)?;
            entries.push(entry(
                "CASPT2",
                result.label(),
                result.total,
                result.correction,
                &found.factorizations,
            ));
            solve = found.report.solve;
            factorizations = Some(found.factorizations);
            Some(result)
        }
        None => None,
    };
    let factorizations = match factorizations {
        Some(found) => found,
        // No theory was requested: the factors are still checked and
        // described, so the result says what it was given.
        None => prepare(ctx, reference, root)?.factorizations,
    };
    Ok(FactorizedBaseline {
        baseline: Baseline {
            energy_nuclear: casscf.energy_nuclear,
            entries,
            nevpt2,
            caspt2,
        },
        factorizations,
        solve,
    })
}
