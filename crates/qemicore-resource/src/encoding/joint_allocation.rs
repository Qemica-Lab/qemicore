//! Common-reference SF/DF/THC algorithmic allocation over complete declared families.
//!
//! All enabled searches account for finite coefficients and preparation (and
//! orbital angles where used). They share one target and inherited error floor,
//! with Hermitian parts of the supplied h, T-prime and factors as the reference.
//! Minima of the individual exhaustive searches yield the minimum of their union.
//! Nuclear/core constants and the physical orthonormal frame belong to the
//! caller; each representation retains its own electronic restoration convention.
//! This is not a physical accuracy certificate, source authentication, circuit
//! compilation or permission to refit a retained SCF provider. Active/source,
//! physical, synthesis/catalyst and outward-rounding errors remain excluded.

use super::{
    allocation::{self, Counts, Outcome, uniform as sf},
    df_allocation::uniform as df,
    thc::allocation::family as thc,
};
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, MemoryBudget},
    units::Energy,
};
use qemicore_tensor::dense::Matrix;

/// Original composition of the existing exhaustive native search policies.
pub const METHOD: &str = "native-cross-representation-allocation/1";

pub mod record;

/// Enabled finite families. Their target and inherited bound must agree by bits.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Ordered-prefix, coefficient and preparation windows; None disables SF.
    pub single: Option<sf::Settings>,
    /// Ordered thresholds and coefficient/orbital/preparation windows.
    pub double: Option<df::Settings>,
    /// Independently fitted ranks and coefficient/orbital/preparation windows.
    pub thc: Option<thc::Settings>,
}

/// Stable final tie order, used only after equal Toffolis, qubits and steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Representation {
    /// Single-factorization prefix family.
    Single,
    /// Double-factorization threshold family.
    Double,
    /// Independently fitted tensor-hypercontraction family.
    Thc,
}

/// Complete native histories and the globally selected family, if feasible.
/// Individual histories retain their own indices and tie-breaking conventions.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Common target in Hartree; not complete chemical accuracy.
    pub target: Energy,
    /// Common inherited bound, excluding each family's computed replacement.
    pub fixed_bound: Energy,
    /// Every declared SF candidate and its actual family minimum.
    pub single: Option<sf::Selection<'a>>,
    /// Every declared DF candidate and its actual family minimum.
    pub double: Option<df::Selection<'a>>,
    /// Every THC fit/width candidate, including its actual best fit without refitting.
    pub thc: Option<thc::Selection<'a>>,
    /// Minimum (Toffolis, logical qubits, steps, representation); None if exhausted.
    pub selected: Option<Representation>,
    // Original shape cannot be supplied independently when copying records.
    orbitals: usize,
    reference_rank: usize,
    // Exact small-history and header ownership supplements native reservations.
    _storage: Ctx,
}

impl Selection<'_> {
    /// Matching logical counts of the selected native candidate.
    #[must_use]
    pub fn selected_counts(&self) -> Option<Counts> {
        self.counts(self.selected?)
    }

    fn counts(&self, family: Representation) -> Option<Counts> {
        let outcome = match family {
            Representation::Single => {
                let a = self.single.as_ref()?;
                a.candidates.get(a.selected?)?.allocation.outcome
            }
            Representation::Double => {
                let a = self.double.as_ref()?;
                match a.candidates.get(a.selected?)?.allocation.allocation.outcome {
                    super::df_allocation::Outcome::Feasible(counts) => Outcome::Feasible(counts),
                    _ => return None,
                }
            }
            Representation::Thc => {
                let a = self.thc.as_ref()?;
                let (rank, width) = a.selected?;
                a.ranks.get(rank)?.allocation.candidates.get(width)?.outcome
            }
        };
        match outcome {
            Outcome::Feasible(counts) => Some(counts),
            _ => None,
        }
    }
}

/// Conservative simultaneous peak, excluding caller input matrices/settings.
/// Includes projected source copies, all histories, native fit/work envelopes
/// and exact retained metadata even below the legacy allocation threshold.
/// # Errors
/// Refuses no enabled family, mismatched allowances, native invalid controls,
/// incompatible dimensions and checked size/address-space overflow.
pub fn workspace_bytes(n: usize, factors: usize, settings: &Settings) -> Result<u64> {
    sizes(n, factors, settings).map(|(peak, _, _)| peak)
}

/// Exhaustively allocate all enabled representations against the same reference.
///
/// Inputs must be finite, matching spatial matrices symmetric within 1e-10;
/// their shared Hermitian projection defines this API's reference. The caller
/// supplies a physically orthonormal frame and common nuclear/core constants.
/// Native local fitting and each family's tie order remain unchanged. A failure
/// in any enabled search aborts the complete result, never a partial optimum.
/// # Errors
/// Refuses malformed inputs/controls, memory exhaustion, cancellation and native
/// scientific errors. No feasible candidate is an explicit selected=None result.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: &Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let (peak, source, retained) = sizes(one_body.rows(), vectors.len(), settings)?;
    ctx.memory().check(peak)?;
    let storage = ctx.reserve_memory(retained)?;
    let _source = ctx.reserve_memory(source)?;
    let n = one_body.rows();
    for matrix in std::iter::once(one_body)
        .chain(std::iter::once(corrected))
        .chain(vectors)
    {
        ctx.check_cancelled()?;
        if matrix.rows() != n
            || matrix.cols() != n
            || !matrix.all_finite()
            || !matrix.is_symmetric(1e-10)
        {
            return Err(invalid("matching finite symmetric matrices are required"));
        }
    }
    let h = allocation::hermitian(ctx, one_body)?;
    let t = allocation::hermitian(ctx, corrected)?;
    let factors = vectors
        .iter()
        .map(|v| allocation::hermitian(ctx, v))
        .collect::<Result<Vec<_>>>()?;
    let single = settings
        .single
        .map(|s| {
            stage(ctx, "joint-allocation-single")?;
            sf::select(ctx, &h, &t, &factors, s)
        })
        .transpose()?;
    let double = settings
        .double
        .as_ref()
        .map(|s| {
            stage(ctx, "joint-allocation-double")?;
            df::select(ctx, &h, &t, &factors, s)
        })
        .transpose()?;
    let thc = settings
        .thc
        .map(|s| {
            stage(ctx, "joint-allocation-thc")?;
            thc::select(ctx, &h, &factors, s)
        })
        .transpose()?;
    let (target, fixed_bound) = allowances(settings)?;
    let mut result = Selection {
        target,
        fixed_bound,
        single,
        double,
        thc,
        selected: None,
        orbitals: n,
        reference_rank: vectors.len(),
        _storage: storage,
    };
    result.selected = choose([
        result.counts(Representation::Single),
        result.counts(Representation::Double),
        result.counts(Representation::Thc),
    ]);
    stage(ctx, "joint-allocation-publish")?;
    Ok(result)
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}

fn choose(counts: [Option<Counts>; 3]) -> Option<Representation> {
    [
        Representation::Single,
        Representation::Double,
        Representation::Thc,
    ]
    .into_iter()
    .zip(counts)
    .filter_map(|(family, counts)| {
        counts.map(|c| ((c.toffolis, c.logical_qubits, c.steps, family), family))
    })
    .min_by_key(|(key, _)| *key)
    .map(|(_, family)| family)
}

fn allowances(s: &Settings) -> Result<(Energy, Energy)> {
    let controls = [
        s.single
            .map(|s| (s.allocation.target, s.allocation.fixed_bound)),
        s.double
            .as_ref()
            .map(|s| (s.allocation.target, s.allocation.fixed_bound)),
        s.thc.map(|s| (s.widths.target, s.widths.fixed_bound)),
    ];
    let mut values = controls.into_iter().flatten();
    let first = values
        .next()
        .ok_or_else(|| invalid("at least one representation family is required"))?;
    if values.any(|(target, fixed)| {
        target.as_hartree().to_bits() != first.0.as_hartree().to_bits()
            || fixed.as_hartree().to_bits() != first.1.as_hartree().to_bits()
    }) {
        return Err(invalid(
            "all enabled families must share exactly the same target and inherited bound",
        ));
    }
    Ok(first)
}

fn sizes(n: usize, factors: usize, s: &Settings) -> Result<(u64, u64, u64)> {
    allowances(s)?;
    if n < 2 {
        return Err(invalid("at least two spatial orbitals are required"));
    }
    let single = s
        .single
        .map(|s| sf::workspace_bytes(n, factors, s))
        .transpose()?
        .unwrap_or(0);
    let double = s
        .double
        .as_ref()
        .map(|s| df::workspace_bytes(n, factors, s))
        .transpose()?
        .unwrap_or(0);
    let thc = s
        .thc
        .map(|s| thc::workspace_bytes(n, factors, s))
        .transpose()?
        .unwrap_or(0);
    let sf_history = s.single.map(sf::history_bytes).transpose()?.unwrap_or(0);
    let df_history = s
        .double
        .as_ref()
        .map(df::history_bytes)
        .transpose()?
        .unwrap_or(0);
    let thresholds = s
        .double
        .as_ref()
        .map_or(0, |s| s.allocation.thresholds.len());
    let retained = [sf_history, df_history]
        .into_iter()
        .filter(|&bytes| bytes < MemoryBudget::THRESHOLD)
        .try_fold(4096_u64, u64::checked_add)
        .and_then(|v| v.checked_add(u64::try_from(thresholds).ok()?.checked_mul(8)?))
        .ok_or_else(|| invalid("retained history overflow"))?;
    let dim = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    let source = dim
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_mul(factors.checked_add(2)?))
        .and_then(|v| {
            v.checked_add(factors.checked_mul(std::mem::size_of::<Matrix<f64>>() as u64)?)
        })
        .ok_or_else(|| invalid("source projection overflow"))?;
    let peak = [single, double, thc, source, retained]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("joint workspace overflow"))?;
    Ok((peak, source, retained))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.joint_allocation".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_precede_representation_ties_and_absence_is_not_a_zero_cost() {
        let c = Counts {
            toffolis_per_step: 10,
            steps: 100,
            toffolis: 1000,
            logical_qubits: 50,
            preparation_rotation_bits: 8,
        };
        assert_eq!(choose([Some(c); 3]), Some(Representation::Single));
        assert_eq!(
            choose([None, Some(c), Some(c)]),
            Some(Representation::Double)
        );
        assert_eq!(choose([None; 3]), None);
        for better in [
            Counts { toffolis: 999, ..c },
            Counts {
                logical_qubits: 49,
                ..c
            },
            Counts { steps: 99, ..c },
        ] {
            assert_eq!(
                choose([Some(c), Some(c), Some(better)]),
                Some(Representation::Thc)
            );
        }
    }
}
