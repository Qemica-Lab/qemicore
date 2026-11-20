//! Joint SF prefix-rank, coefficient-width and QPE allowance allocation.
//!
//! Exhaustively cost the declared rank/width family, not just its first feasible
//! member. At each rank, T-prime stays fixed. Dropped factors contribute
//! `2 sum_discarded ||W||_1^2`; the changed normal-ordered one-body operator adds
//! `2 ||T-prime - (h + A(retained))||_1`. The nested coefficient model adds its
//! measured replacement bound. A caller-supplied fixed error allowance is kept
//! separate; QPE receives the positive remainder of the requested total.
//!
//! This combines the existing triangle/Weyl bounds and SF cost model (Lee et al.,
//! Appendix B, <https://arxiv.org/html/2011.03494v3#A2>). It is optimal only over
//! the supplied ordered-prefix family, width window and existing logical-count
//! model. Uniform preparation, synthesis, physical-model errors and floating-point
//! enclosure are not supplied by this search. A feasible allocation is therefore
//! not a complete chemical-accuracy or circuit-accuracy certificate.
//! As in the nested coefficient model, tiny accepted antisymmetric residues are
//! projected out: the reference uses Hermitian parts of h and every factor, and
//! the encoded one-body term is the Hermitian part of the supplied T-prime.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

use super::{BlockEncoding, Inputs, SingleFactorization, sf_precision};

pub mod uniform;

/// Version of the exhaustive, fixed-T-prime prefix-family search.
pub const METHOD: &str = "native-sf-joint-allocation/1";

/// Explicit finite search domain. Both rank and width endpoints are inclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Total allowance for the explicitly modeled terms, in Hartree.
    pub target: Energy,
    /// Inherited error floor, not including any terms computed by this module.
    pub fixed_bound: Energy,
    /// Smallest retained prefix; must be positive.
    pub min_rank: usize,
    /// Largest retained prefix; cannot exceed the supplied factor count.
    pub max_rank: usize,
    /// Smallest coefficient keep-register width, 1 through 64.
    pub min_bits: u32,
    /// Largest coefficient keep-register width, 1 through 64.
    pub max_bits: u32,
}

/// Compact logical counts, without repeating the cost-model text in every row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    /// Toffolis per walk step.
    pub toffolis_per_step: u64,
    /// QPE walk steps.
    pub steps: u64,
    /// Total modeled Toffolis.
    pub toffolis: u64,
    /// Logical qubits including the phase register and ancillas.
    pub logical_qubits: u64,
    /// Root preparation width, chosen by the legacy model or explicitly searched
    /// by the preparation-aware variant.
    pub preparation_rotation_bits: u32,
}

/// Outcome for one explicitly evaluated rank/width pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Non-QPE terms leave no positive phase allowance.
    AllowanceExhausted,
    /// Positive phase allowance exists, but the logical count model cannot
    /// represent its counts. This candidate is not silently clamped or selected.
    CostUnavailable,
    /// Counts exist and all named terms fit the requested allowance.
    Feasible(Counts),
}

/// One rank-major, then width-major candidate record. All energies are Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Retained prefix length.
    pub rank: usize,
    /// Shared root/conditional coefficient width.
    pub coefficient_bits: u32,
    /// SF normalization of this actual retained operator.
    pub lambda: Energy,
    /// Bound from discarding the factor suffix at fixed normal-ordered h.
    pub discarded_bound: Energy,
    /// Additional fixed-T-prime normal-ordering shift.
    pub one_body_bound: Energy,
    /// Nested finite-coefficient replacement bound at fixed ideal restoration.
    pub coefficient_bound: Energy,
    /// Fixed, discarded, one-body and coefficient terms, added in that order.
    pub non_qpe_bound: Energy,
    /// Largest admitted positive phase allowance; absent if exhausted.
    pub qpe_precision: Option<Energy>,
    /// Feasibility and actual logical counts, if representable.
    pub outcome: Outcome,
}

/// Complete search history. No feasible member is an explicit outcome, not an error.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Exact controls used for the search.
    pub settings: Settings,
    /// Every requested pair, in deterministic rank-major/width-major order.
    pub candidates: Vec<Candidate>,
    /// Index minimizing (Toffolis, logical qubits, steps, rank, coefficient bits).
    /// None means no member of this family has a representable feasible cost.
    pub selected: Option<usize>,
    _storage: Reservation<'a>,
}

/// Conservative peak bytes, including retained history but not caller matrices.
///
/// # Errors
/// Refuses invalid dimensions/search controls and checked size overflow.
pub fn workspace_bytes(n: usize, factors: usize, settings: Settings) -> Result<u64> {
    validate_settings(n, factors, settings)?;
    let history = history_bytes(settings)?;
    sf_precision::workspace_bytes(n, factors)?
        .checked_add(scratch_bytes(n, factors)?)
        .and_then(|v| v.checked_add(history))
        .ok_or_else(|| invalid("allocation workspace overflow"))
}

/// Jointly select rank, coefficient bits and phase precision for one SF family.
///
/// Inputs share an orthonormal spatial basis. Factors are prefix-selected in
/// caller order; no reorder or refit is hidden in the search. h, T-prime and
/// nuclear/core constants are fixed. Each candidate's ideal scalar restoration
/// must be computed from its retained prefix (e.g. with super::energy_offsets);
/// the coefficient error compares finite and ideal operators at that same offset.
///
/// # Errors
/// Refuses invalid controls, dimensions, nonfinite/asymmetric matrices,
/// unrepresentable bound arithmetic, exhausted memory and cancellation. A
/// numerical count overflow is recorded per candidate; other cost errors propagate.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    let bytes = workspace_bytes(n, vectors.len(), settings)?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, history_bytes(settings)?)?;
    let _scratch = Reservation::new(ctx, scratch_bytes(n, vectors.len())?)?;
    let norms = validate_matrices(ctx, one_body, corrected, vectors)?;
    let mut reconstructed = hermitian(ctx, one_body)?;
    let used = hermitian(ctx, corrected)?;
    let count = usize::try_from(history_bytes(settings)? / 256)
        .map_err(|_| invalid("candidate count exceeds address space"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    let nested = ctx.child("sf-allocation-coefficients");
    for rank in 1..=settings.max_rank {
        ctx.check_cancelled()?;
        let factor = hermitian(ctx, &vectors[rank - 1])?;
        reconstructed = super::corrected_one_body_from_vectors_with_ctx(
            ctx,
            &reconstructed,
            std::slice::from_ref(&factor),
        )?;
        if rank < settings.min_rank {
            continue;
        }
        let discarded = reduce::sum(&norms[rank..]);
        let one_body_bound = shift(ctx, &used, &reconstructed)?;
        for bits in settings.min_bits..=settings.max_bits {
            ctx.check_cancelled()?;
            let analysis = sf_precision::analyze(&nested, corrected, &vectors[..rank], bits)?;
            let candidate = evaluate(
                settings,
                n,
                rank,
                bits,
                discarded,
                one_body_bound,
                &analysis,
            )?;
            if let Some(key) = cost_key(&candidate)
                && selected
                    .is_none_or(|index| cost_key(&candidates[index]).is_none_or(|old| key < old))
            {
                selected = Some(candidates.len());
            }
            candidates.push(candidate);
            ctx.progress(
                None,
                Some(candidate.non_qpe_bound.as_hartree()),
                Some(candidates.len() as f64 / count as f64),
            );
            ctx.check_cancelled()?;
        }
    }
    Ok(Selection {
        settings,
        candidates,
        selected,
        _storage: storage,
    })
}

fn evaluate(
    settings: Settings,
    n: usize,
    rank: usize,
    bits: u32,
    discarded: f64,
    one_body: f64,
    analysis: &sf_precision::Analysis<'_>,
) -> Result<Candidate> {
    let non_qpe =
        ((settings.fixed_bound.as_hartree() + discarded) + one_body) + analysis.bound.as_hartree();
    if !non_qpe.is_finite() {
        return Err(invalid("allocation bound overflow"));
    }
    let target = settings.target.as_hartree();
    let mut remaining = target - non_qpe;
    // Prevent subtraction/addition roundoff from recording a modeled sum above
    // its allowance. This is not an outward enclosure of the physical errors.
    if remaining > 0.0 && non_qpe + remaining > target {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    let qpe = (remaining > 0.0 && non_qpe + remaining <= target).then_some(remaining);
    let outcome = if let Some(precision) = qpe {
        match (SingleFactorization { rank }).cost(&Inputs {
            spin_orbitals: 2 * n,
            lambda: analysis.lambda.as_hartree(),
            precision,
            coefficient_bits: bits,
        }) {
            Ok(cost) => Outcome::Feasible(Counts {
                toffolis_per_step: cost.toffolis_per_step,
                steps: cost.steps,
                toffolis: cost.toffolis,
                logical_qubits: cost.logical_qubits,
                preparation_rotation_bits: cost.rotation_bits,
            }),
            Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
                Outcome::CostUnavailable
            }
            Err(error) => return Err(error),
        }
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(Candidate {
        rank,
        coefficient_bits: bits,
        lambda: analysis.lambda,
        discarded_bound: Energy::hartree(discarded),
        one_body_bound: Energy::hartree(one_body),
        coefficient_bound: analysis.bound,
        non_qpe_bound: Energy::hartree(non_qpe),
        qpe_precision: qpe.map(Energy::hartree),
        outcome,
    })
}

fn cost_key(c: &Candidate) -> Option<(u64, u64, u64, usize, u32)> {
    match c.outcome {
        Outcome::Feasible(cost) => Some((
            cost.toffolis,
            cost.logical_qubits,
            cost.steps,
            c.rank,
            c.coefficient_bits,
        )),
        _ => None,
    }
}

fn validate_settings(n: usize, factors: usize, settings: Settings) -> Result<()> {
    if n < 2
        || !settings.target.as_hartree().is_finite()
        || settings.target.as_hartree() <= 0.0
        || !settings.fixed_bound.as_hartree().is_finite()
        || settings.fixed_bound.as_hartree() < 0.0
        || settings.min_rank == 0
        || settings.min_rank > settings.max_rank
        || settings.max_rank > factors
        || settings.min_bits == 0
        || settings.min_bits > settings.max_bits
        || settings.max_bits > 64
    {
        return Err(invalid(
            "require n>=2, positive finite target, nonnegative finite fixed bound, inclusive 1..=factor-count rank and 1..=64 bit windows",
        ));
    }
    Ok(())
}

fn history_bytes(settings: Settings) -> Result<u64> {
    let ranks = u64::try_from(settings.max_rank - settings.min_rank + 1)
        .map_err(|_| invalid("rank count overflow"))?;
    ranks
        .checked_mul(u64::from(settings.max_bits - settings.min_bits + 1))
        .and_then(|v| v.checked_mul(256))
        .ok_or_else(|| invalid("candidate history overflow"))
}

fn scratch_bytes(n: usize, factors: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| factors.checked_add(1)?.checked_mul(16)?.checked_add(v))
        .ok_or_else(|| invalid("allocation scratch overflow"))
}

fn validate_matrices(
    ctx: &Ctx,
    h: &Matrix<f64>,
    t: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<Vec<f64>> {
    let n = h.rows();
    for m in std::iter::once(h).chain(std::iter::once(t)).chain(vectors) {
        ctx.check_cancelled()?;
        if m.rows() != n || m.cols() != n || !m.all_finite() || !m.is_symmetric(1e-9) {
            return Err(invalid(
                "matching finite symmetric spatial matrices are required",
            ));
        }
    }
    vectors
        .iter()
        .map(|m| {
            let norm = reduce::try_sum_in_order(
                0.0,
                m.as_slice().iter().map(|v| {
                    ctx.check_cancelled()?;
                    Ok::<_, QError>(v.abs())
                }),
            )?;
            let bound = 2.0 * norm * norm;
            if !bound.is_finite() {
                return Err(invalid("discarded-factor bound overflow"));
            }
            Ok(bound)
        })
        .collect()
}

fn shift(ctx: &Ctx, used: &Matrix<f64>, reconstructed: &Matrix<f64>) -> Result<f64> {
    let differences = used
        .as_slice()
        .iter()
        .zip(reconstructed.as_slice())
        .map(|(&a, &b)| {
            ctx.check_cancelled()?;
            Ok((a - b).abs())
        })
        .collect::<Result<Vec<_>>>()?;
    let bound = 2.0 * reduce::sum(&differences);
    if !bound.is_finite() {
        return Err(invalid("fixed-T-prime one-body bound overflow"));
    }
    Ok(bound)
}

pub(crate) fn hermitian(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = matrix.rows();
    let mut out = Matrix::zeros(n, n);
    for q in 0..n {
        ctx.check_cancelled()?;
        for p in 0..=q {
            let a = matrix.get(p, q);
            let b = matrix.get(q, p);
            // Preserve identical entries (including subnormals) exactly.
            let value = if a.to_bits() == b.to_bits() {
                a
            } else {
                0.5 * a + 0.5 * b
            };
            out.set(p, q, value);
            out.set(q, p, value);
        }
    }
    Ok(out)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.allocation".into(),
        message: message.into(),
    }
}
