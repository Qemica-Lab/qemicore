//! SF rank, coefficient width, actual preparation widths and QPE allocation.
//!
//! Every member of the explicitly declared rectangular family is evaluated.
//! The same finite aliases feed the uniform bound and explicit-width native
//! costs. Prefix discard and fixed-T-prime shift retain the parent convention;
//! uniform failure is added after coefficient replacement and before assigning
//! QPE. No monotonicity of finite-angle errors, first-feasible shortcut or
//! postselection is assumed. Catalyst initialization, synthesis, physical errors
//! and outward-rounded arithmetic remain excluded. Ordinary jobs opt into this
//! search through `task.encoding.sf_allocation.uniform_preparation`; the separate
//! top-level fixed-width preparation control cannot accompany allocation.
//! Neither interface supplies a complete quantum-energy accuracy certificate.
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

use super::{Counts, Outcome};
use crate::encoding::{
    Inputs, SingleFactorization, sf_precision, uniform, uniform_cost, uniform_encoding,
};

/// Version of the exhaustive, explicit-preparation SF search.
pub const METHOD: &str = "native-sf-uniform-allocation/1";

/// Inclusive preparation windows, in addition to the inherited prefix/alias family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Target, inherited bound and rank/coefficient windows.
    pub allocation: super::Settings,
    /// Minimum root preparation width, 3..=64.
    pub min_root_bits: u32,
    /// Maximum root width, min_root_bits..=64.
    pub max_root_bits: u32,
    /// Minimum conditional preparation width, 3..=64.
    pub min_conditional_bits: u32,
    /// Maximum conditional width, min_conditional_bits..=64.
    pub max_conditional_bits: u32,
}

/// Rank-major, coefficient-major, root-major, then conditional-major record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Representation/coefficient terms, recomputed QPE and native costs.
    /// Its non_qpe_bound additionally includes this record's uniform_bound.
    pub allocation: super::Candidate,
    /// Actual root and conditional angle widths used for both analysis and cost.
    pub angles: uniform_encoding::AngleBits,
    /// Uniform-only replacement bound at the actual finite root probabilities.
    pub uniform_bound: Energy,
}

/// Complete declared family, including exhausted/unrepresentable candidates.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Exact controls used; no implicit preparation window.
    pub settings: Settings,
    /// Every declared candidate, without monotonicity pruning.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, rank, coefficient bits, root bits,
    /// conditional bits); None when the declared family has no feasible member.
    pub selected: Option<usize>,
    _storage: Reservation<'a>,
}

/// Conservative peak, excluding caller matrices, including retained history.
///
/// # Errors
/// Refuses invalid windows/shapes and size overflow before allocation.
pub fn workspace_bytes(n: usize, factors: usize, s: Settings) -> Result<u64> {
    let base = super::workspace_bytes(n, factors, s.allocation)?;
    validate(s)?;
    base.checked_add(uniform_encoding::single_workspace_bytes(n, factors)?)
        .and_then(|v| v.checked_add(history_bytes(s).ok()?))
        .ok_or_else(|| invalid("preparation allocation workspace overflow"))
}

/// Select a rank/alias/preparation family with a positive remaining QPE allowance.
///
/// Each rank uses its own ideal scalar restoration, fixed across width choices.
/// A selected row must export that offset separately. One-round irreducible
/// preparation failure is retained even at 64 bits. The legacy search is unchanged.
///
/// # Errors
/// Refuses malformed controls/matrices, bound overflow, memory exhaustion and
/// cancellation. Unrepresentable native costs are retained as CostUnavailable.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), settings)?)?;
    let storage = Reservation::new(ctx, history_bytes(settings)?)?;
    let _scratch = Reservation::new(ctx, super::scratch_bytes(n, vectors.len())?)?;
    let norms = super::validate_matrices(ctx, one_body, corrected, vectors)?;
    let mut reconstructed = super::hermitian(ctx, one_body)?;
    let used = super::hermitian(ctx, corrected)?;
    let count = usize::try_from(history_bytes(settings)? / 512)
        .map_err(|_| invalid("history exceeds address space"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    let nested = ctx.child("sf-uniform-allocation");
    let base = settings.allocation;
    for rank in 1..=base.max_rank {
        ctx.check_cancelled()?;
        let factor = super::hermitian(ctx, &vectors[rank - 1])?;
        reconstructed = crate::encoding::corrected_one_body_from_vectors_with_ctx(
            ctx,
            &reconstructed,
            std::slice::from_ref(&factor),
        )?;
        if rank < base.min_rank {
            continue;
        }
        let discarded = reduce::sum(&norms[rank..]);
        let shift = super::shift(ctx, &used, &reconstructed)?;
        for bits in base.min_bits..=base.max_bits {
            let coefficients = sf_precision::analyze(&nested, corrected, &vectors[..rank], bits)?;
            for root in settings.min_root_bits..=settings.max_root_bits {
                for conditional in settings.min_conditional_bits..=settings.max_conditional_bits {
                    ctx.check_cancelled()?;
                    let candidate = evaluate(
                        &nested,
                        n,
                        settings,
                        rank,
                        bits,
                        discarded,
                        shift,
                        &coefficients,
                        uniform_encoding::AngleBits { root, conditional },
                    )?;
                    if let Some(key) = cost_key(&candidate)
                        && selected
                            .is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
                    {
                        selected = Some(candidates.len());
                    }
                    candidates.push(candidate);
                    ctx.child("sf-uniform-allocation-candidate").progress(
                        None,
                        Some(candidate.allocation.non_qpe_bound.as_hartree()),
                        Some(candidates.len() as f64 / count as f64),
                    );
                    ctx.check_cancelled()?;
                }
            }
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
    ctx: &Ctx,
    n: usize,
    s: Settings,
    rank: usize,
    bits: u32,
    discarded: f64,
    shift: f64,
    coefficients: &sf_precision::Analysis<'_>,
    angles: uniform_encoding::AngleBits,
) -> Result<Candidate> {
    let (pairs, index_bits) = uniform_encoding::pair_layout(n)?;
    let conditional = uniform::prepare(ctx, pairs, index_bits, angles.conditional)?;
    let prep = uniform_encoding::compose(
        ctx,
        coefficients.lambda,
        &coefficients.root,
        angles.root,
        |_| Ok(conditional),
    )?;
    let non_qpe = (((s.allocation.fixed_bound.as_hartree() + discarded) + shift)
        + coefficients.bound.as_hartree())
        + prep.bound.as_hartree();
    if !non_qpe.is_finite() {
        return Err(invalid("preparation allocation bound overflow"));
    }
    let target = s.allocation.target.as_hartree();
    let mut remaining = target - non_qpe;
    if remaining > 0.0 && non_qpe + remaining > target {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    let precision = (remaining > 0.0 && non_qpe + remaining <= target).then_some(remaining);
    let outcome = if let Some(precision) = precision {
        counts(uniform_cost::single(
            SingleFactorization { rank },
            &Inputs {
                spin_orbitals: n
                    .checked_mul(2)
                    .ok_or_else(|| invalid("spin-orbital count overflow"))?,
                lambda: coefficients.lambda.as_hartree(),
                precision,
                coefficient_bits: bits,
            },
            angles,
        ))?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(Candidate {
        allocation: super::Candidate {
            rank,
            coefficient_bits: bits,
            lambda: coefficients.lambda,
            discarded_bound: Energy::hartree(discarded),
            one_body_bound: Energy::hartree(shift),
            coefficient_bound: coefficients.bound,
            non_qpe_bound: Energy::hartree(non_qpe),
            qpe_precision: precision.map(Energy::hartree),
            outcome,
        },
        angles,
        uniform_bound: prep.bound,
    })
}

fn counts(result: Result<crate::encoding::Cost>) -> Result<Outcome> {
    match result {
        Ok(c) => Ok(Outcome::Feasible(Counts {
            toffolis_per_step: c.toffolis_per_step,
            steps: c.steps,
            toffolis: c.toffolis,
            logical_qubits: c.logical_qubits,
            preparation_rotation_bits: c.rotation_bits,
        })),
        Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
            Ok(Outcome::CostUnavailable)
        }
        // Shapes and widths were validated before entering this candidate loop.
        // The remaining native-count domain/overflow refusals are cost outcomes.
        Err(QError::InvalidInput { field, .. }) if field == "encoding.uniform_cost" => {
            Ok(Outcome::CostUnavailable)
        }
        Err(e) => Err(e),
    }
}

type CostKey = (u64, u64, u64, usize, u32, u32, u32);
fn cost_key(c: &Candidate) -> Option<CostKey> {
    super::cost_key(&c.allocation)
        .map(|(a, b, d, e, f)| (a, b, d, e, f, c.angles.root, c.angles.conditional))
}

fn validate(s: Settings) -> Result<()> {
    if !(3..=64).contains(&s.min_root_bits)
        || !(s.min_root_bits..=64).contains(&s.max_root_bits)
        || !(3..=64).contains(&s.min_conditional_bits)
        || !(s.min_conditional_bits..=64).contains(&s.max_conditional_bits)
    {
        return Err(invalid(
            "ordered inclusive root and conditional windows must lie in 3..=64",
        ));
    }
    Ok(())
}

pub(crate) fn history_bytes(s: Settings) -> Result<u64> {
    // Called only after inherited controls and preparation windows are checked.
    let count = super::history_bytes(s.allocation)? / 256;
    count
        .checked_mul(u64::from(s.max_root_bits - s.min_root_bits + 1))
        .and_then(|v| {
            v.checked_mul(u64::from(
                s.max_conditional_bits - s.min_conditional_bits + 1,
            ))
        })
        .and_then(|v| v.checked_mul(512))
        .ok_or_else(|| invalid("preparation candidate history overflow"))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.allocation.uniform".into(),
        message: message.into(),
    }
}
