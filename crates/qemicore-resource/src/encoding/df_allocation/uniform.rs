//! Exhaustive DF threshold/alias/orbital/preparation-width allocation.
//!
//! Actual compact coefficient tables feed both orbital replacement and uniform
//! preparation. Their separate bounds are added before assigning QPE. Rounded
//! orbital columns need not be mutually orthogonal: each defines a normalized
//! projector, so the conditional SELECT blocks remain Hermitian contractions.
//! Ideal scalar restoration is threshold-specific, fixed across width choices.
//! Catalyst initialization, synthesis, routing, physical faults and outward
//! numerical enclosures remain excluded. Ordinary jobs opt into this search
//! through `task.encoding.df_allocation.uniform_preparation`, which also enables
//! orbital replacement accounting. The separate top-level fixed-width preparation
//! control cannot accompany allocation. Complete quantum-energy accuracy is not
//! certified by either interface.
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{Counts, Outcome, rotations};
use crate::encoding::{DoubleFactorization, Inputs, df_rotation, uniform_cost, uniform_encoding};

/// Version of the complete explicitly declared finite DF preparation family.
pub const METHOD: &str = "native-df-uniform-allocation/1";

/// Inclusive preparation windows and the existing threshold/alias/orbital family.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Target, inherited bound, ordered thresholds and coefficient/orbital widths.
    pub allocation: rotations::Settings,
    /// Minimum root angle width, 3..=64.
    pub min_root_bits: u32,
    /// Maximum root angle width, min_root_bits..=64.
    pub max_root_bits: u32,
    /// Minimum conditional angle width, 3..=64.
    pub min_conditional_bits: u32,
    /// Maximum conditional angle width, min_conditional_bits..=64.
    pub max_conditional_bits: u32,
}

/// Threshold/alias/orbital/root/conditional-major candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Representation and rotation terms; non_qpe_bound additionally includes
    /// this candidate's uniform_bound and costs use these preparation widths.
    pub allocation: rotations::Candidate,
    /// Root and conditional preparation angles, not orbital or alias widths.
    pub angles: uniform_encoding::AngleBits,
    /// Uniform-only replacement; absent for an unsupported empty factor set.
    pub uniform_bound: Option<Energy>,
}

/// Every declared candidate, with admitted retained history and no pruning.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Exact search controls.
    pub settings: Settings,
    /// Includes empty-factor, exhausted and cost-unrepresentable candidates.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, rank, eigenvectors, threshold index,
    /// coefficient bits, orbital bits, root bits, conditional bits), if feasible.
    pub selected: Option<usize>,
    _storage: Reservation<'a>,
}

/// Conservative peak beyond caller matrices, including retained history.
/// Threshold values are validated by select; planning checks shape and widths.
///
/// # Errors
/// Refuses malformed scalar/shape controls and checked-size overflow.
pub fn workspace_bytes(n: usize, factors: usize, s: &Settings) -> Result<u64> {
    let base = rotations::workspace_bytes(n, factors, &s.allocation)?;
    validate(s)?;
    base.checked_add(uniform_encoding::double_workspace_bytes(n, factors)?)
        .and_then(|v| v.checked_add(history_bytes(s).ok()?))
        .ok_or_else(|| invalid("preparation allocation workspace overflow"))
}

/// Search the entire declared family using matching finite errors and costs.
///
/// No monotonicity of angle errors or first-feasible shortcut is assumed.
/// Ordinary-f64 sums stay within the target, not an outward physical enclosure.
///
/// # Errors
/// Refuses malformed matrices/controls, bound overflow, memory exhaustion and
/// cancellation. Count overflow is an explicit unsuccessful candidate outcome.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: &Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), settings)?)?;
    let storage = Reservation::new(ctx, history_bytes(settings)?)?;
    let s = &settings.allocation;
    let base = super::Settings {
        target: s.target,
        fixed_bound: s.fixed_bound,
        thresholds: s.thresholds.clone(),
        min_bits: s.min_bits,
        max_bits: s.max_bits,
        rotation_bits: s.min_rotation_bits,
    };
    super::validate_thresholds(ctx, &base)?;
    let _summary = Reservation::new(ctx, super::summary_bytes(n, vectors.len())?)?;
    let count = usize::try_from(history_bytes(settings)? / 512)
        .map_err(|_| invalid("candidate count exceeds address space"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    let nested = ctx.child("df-uniform-allocation");
    for (index, threshold) in s.thresholds.iter().enumerate() {
        let errors = crate::budget::encoding_errors(
            &nested,
            one_body,
            corrected,
            vectors,
            threshold.as_hartree(),
        )?;
        for bits in s.min_bits..=s.max_bits {
            let coefficient = super::evaluate(&nested, corrected, &errors, &base, index, bits)?;
            for orbital in s.min_rotation_bits..=s.max_rotation_bits {
                let rotation = if coefficient.rank == 0 {
                    None
                } else {
                    Some(df_rotation::analyze_vectors(
                        &nested,
                        corrected,
                        vectors,
                        &errors.double,
                        bits,
                        orbital,
                    )?)
                };
                for root in settings.min_root_bits..=settings.max_root_bits {
                    for conditional in settings.min_conditional_bits..=settings.max_conditional_bits
                    {
                        ctx.check_cancelled()?;
                        let candidate = evaluate(
                            &nested,
                            n,
                            &errors.double,
                            coefficient,
                            orbital,
                            rotation.as_ref(),
                            uniform_encoding::AngleBits { root, conditional },
                            s.target,
                        )?;
                        if let Some(key) = cost_key(&candidate)
                            && selected.is_none_or(|i| {
                                cost_key(&candidates[i]).is_none_or(|old| key < old)
                            })
                        {
                            selected = Some(candidates.len());
                        }
                        candidates.push(candidate);
                        ctx.child("df-uniform-allocation-candidate").progress(
                            None,
                            candidate
                                .allocation
                                .allocation
                                .non_qpe_bound
                                .map(Energy::as_hartree),
                            Some(candidates.len() as f64 / count as f64),
                        );
                        ctx.check_cancelled()?;
                    }
                }
            }
        }
    }
    Ok(Selection {
        settings: settings.clone(),
        candidates,
        selected,
        _storage: storage,
    })
}

fn evaluate(
    ctx: &Ctx,
    n: usize,
    factors: &crate::encoding::DoubleFactors,
    coefficient: super::Candidate,
    orbital: u32,
    rotation: Option<&df_rotation::Analysis<'_>>,
    angles: uniform_encoding::AngleBits,
    target: Energy,
) -> Result<Candidate> {
    let mut result = Candidate {
        allocation: rotations::Candidate {
            allocation: coefficient,
            rotation_bits: orbital,
            rotation_bound: None,
        },
        angles,
        uniform_bound: None,
    };
    let Some(rotation) = rotation else {
        return Ok(result);
    };
    if coefficient.lambda.map(|v| v.as_hartree().to_bits())
        != Some(rotation.coefficients.lambda.as_hartree().to_bits())
        || coefficient
            .coefficient_bound
            .map(|v| v.as_hartree().to_bits())
            != Some(rotation.coefficients.bound.as_hartree().to_bits())
    {
        return Err(invalid("coefficient and rotation representations differ"));
    }
    let preparation =
        uniform_encoding::double_preparation(ctx, n, factors, &rotation.coefficients, angles)?;
    let used = (coefficient
        .non_qpe_bound
        .expect("nonempty candidate has coefficient bound")
        .as_hartree()
        + rotation.rotation_bound.as_hartree())
        + preparation.bound.as_hartree();
    if !used.is_finite() {
        return Err(invalid("preparation allocation bound overflow"));
    }
    result.uniform_bound = Some(preparation.bound);
    result.allocation.rotation_bound = Some(rotation.rotation_bound);
    let a = &mut result.allocation.allocation;
    a.non_qpe_bound = Some(Energy::hartree(used));
    a.qpe_precision = super::remaining(target.as_hartree(), used).map(Energy::hartree);
    a.outcome = if let Some(precision) = a.qpe_precision {
        counts(uniform_cost::double(
            DoubleFactorization {
                rank: a.rank,
                eigenvectors: a.eigenvectors,
                rotation_bits: orbital,
            },
            &Inputs {
                spin_orbitals: 2 * n,
                lambda: rotation.coefficients.lambda.as_hartree(),
                precision: precision.as_hartree(),
                coefficient_bits: a.coefficient_bits,
            },
            angles,
        ))?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(result)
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
        Err(QError::InvalidInput { field, .. }) if field == "encoding.uniform_cost" => {
            Ok(Outcome::CostUnavailable)
        }
        Err(e) => Err(e),
    }
}

type CostKey = ((u64, u64, u64, usize, usize, usize, u32), u32, u32, u32);
fn cost_key(c: &Candidate) -> Option<CostKey> {
    super::cost_key(&c.allocation.allocation).map(|base| {
        (
            base,
            c.allocation.rotation_bits,
            c.angles.root,
            c.angles.conditional,
        )
    })
}

fn validate(s: &Settings) -> Result<()> {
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

pub(crate) fn history_bytes(s: &Settings) -> Result<u64> {
    let a = &s.allocation;
    u64::try_from(a.thresholds.len())
        .ok()
        .and_then(|v| v.checked_mul(u64::from(a.max_bits - a.min_bits + 1)))
        .and_then(|v| v.checked_mul(u64::from(a.max_rotation_bits - a.min_rotation_bits + 1)))
        .and_then(|v| v.checked_mul(u64::from(s.max_root_bits - s.min_root_bits + 1)))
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
        field: "encoding.df_allocation.uniform".into(),
        message: message.into(),
    }
}
