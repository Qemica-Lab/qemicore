//! Classical shadows from random single-qubit Pauli measurements.
//!
//! The scheme of Huang, Kueng and Preskill (2020) with the local Clifford
//! ensemble. Measuring a qubit after a uniformly random single-qubit
//! Clifford is, as far as the outcome statistics go, measuring it in the `X`,
//! `Y` or `Z` basis chosen uniformly; that is what a snapshot does here, on
//! every qubit independently.
//!
//! # The estimator
//!
//! A Pauli string `P` of weight `w` is hit by a snapshot when the random
//! basis agrees with `P` on every qubit of its support, which happens with
//! probability `3^{−w}`. The snapshot estimate is
//!
//! ```text
//! X_P = 3^w · [basis agrees with P] · (−1)^{|b ∧ supp P|}
//! ```
//!
//! so `E[X_P] = ⟨P⟩`. This is the inverse of the measurement channel applied
//! to the snapshot, `ρ̂ = ⊗_j (3 U_j†|b_j⟩⟨b_j|U_j − 1)`, traced against `P`:
//! each factor contributes `3·(±1)` on a qubit where `P` and the basis agree,
//! `0` where they differ, and `1` where `P` is the identity.
//!
//! # Variance
//!
//! `E[X_P²] = 3^{2w} · 3^{−w} = 3^w`, so `Var(X_P) = 3^w − ⟨P⟩²`: the squared
//! shadow norm of a weight-`w` Pauli string is `3^w`, exactly. For an
//! observable `O = Σ c_k P_k` the strings are correlated within a snapshot:
//! two strings are hit together only if they agree wherever both act, with
//! probability `3^{−|s_k ∪ s_l|}`, and then the product of their readings is
//! a reading of `P_k P_l`. Hence
//!
//! ```text
//! E[X_k X_l] = 3^{|s_k ∩ s_l|} ⟨P_k P_l⟩      (compatible k, l; else 0)
//! Var(X_O)   = Σ_kl c_k c_l E[X_k X_l] − ⟨O − c₀⟩²
//!            ≤ Σ_{kl compatible} |c_k| |c_l| 3^{|s_k ∩ s_l|}.
//! ```
//!
//! [`exact_variances`] evaluates the first line on a known state;
//! [`variance_bounds`] the second, which needs no state. Above
//! [`PAIRWISE_TERMS`] terms the bound falls back to the looser
//! `(Σ |c_k| 3^{w_k/2})²`, which follows from the triangle inequality in
//! `L²`.
//!
//! # Sample complexity
//!
//! The paper's Theorem 1 states that `O(log(L) · max_i ‖O_i‖²_shadow / ε²)`
//! snapshots predict `L` observables to `ε`, which for Pauli strings of
//! weight at most `k` is `O(log(L) · 3^k / ε²)`. **The constant of that
//! theorem is not asserted here.** [`sample_complexity`] instead reports two
//! bounds whose constants are derived in [`crate::stats`]: the median of
//! means, `⌈4V/ε²⌉ · ⌈8 ln(L/δ)⌉` snapshots, and Bernstein's inequality for
//! the empirical mean, `⌈(2V + 2bε/3) ln(2L/δ)/ε²⌉`, with `V` the variance
//! bound above and `b` a bound on `|X − E X|`. Both have the theorem's
//! scaling. With measured or exact variances it also reports the normal
//! approximation, labelled an estimate.
//!
//! # What is not here
//!
//! The global Clifford ensemble, whose shadow norm is governed by `tr(O²)`
//! rather than locality, is not implemented.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;

use crate::clifford;
use crate::grouping;
use crate::measure;
use crate::observable::{Observable, TermIndex};
use crate::snapshot::{self, Account, Ensemble, Hit, Report, Setting, SnapshotBound};

pub use crate::snapshot::Options;

/// Most terms of one observable for which the pairwise variance formulas
/// are evaluated; they cost the square of the term count.
pub const PAIRWISE_TERMS: usize = 2048;

/// `3^w`: the squared shadow norm of a Pauli string of weight `w` under
/// random Pauli-basis measurements.
#[must_use]
pub fn shadow_norm_squared(weight: u32) -> f64 {
    3.0f64.powi(i32::try_from(weight).unwrap_or(i32::MAX))
}

/// Whether two strings carry the same Pauli wherever both act.
fn compatible(a: &PauliString, b: &PauliString) -> bool {
    let common = (a.x | a.z) & (b.x | b.z);
    (a.x ^ b.x) & common == 0 && (a.z ^ b.z) & common == 0
}

/// The local Clifford ensemble: a uniformly random Pauli basis per qubit.
struct PauliBases<'a> {
    index: &'a TermIndex,
}

impl Ensemble for PauliBases<'_> {
    /// The basis as a full-weight Pauli string.
    type Key = PauliString;

    fn draw(&self, rng: &mut SplitMix64) -> PauliString {
        let mut basis = PauliString::IDENTITY;
        for q in 0..self.index.qubits {
            let pauli = match measure::uniform_below(rng, 3) {
                0 => Pauli::X,
                1 => Pauli::Y,
                _ => Pauli::Z,
            };
            let single = PauliString::single(q, pauli);
            basis.x |= single.x;
            basis.z |= single.z;
        }
        basis
    }

    fn setting(&self, key: &PauliString) -> Result<Setting> {
        let circuit = clifford::local_basis_change(self.index.qubits, *key)?;
        let hits = self
            .index
            .strings
            .iter()
            .enumerate()
            .filter(|(_, string)| compatible(key, string))
            .map(|(at, string)| Hit {
                string: at,
                mask: string.x | string.z,
                value: shadow_norm_squared(string.weight()),
            })
            .collect();
        Ok(Setting { circuit, hits })
    }
}

/// Estimate every observable from `options.snapshots` random Pauli-basis
/// snapshots of `state`.
///
/// # Errors
/// The refusals of [`TermIndex::new`] (at most [`grouping::MAX_TERMS`]
/// distinct strings) and [`snapshot::collect`].
pub fn run(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
    options: &Options,
) -> Result<Report> {
    let index = TermIndex::new(observables, grouping::MAX_TERMS)?;
    snapshot::collect(ctx, state, &index, &PauliBases { index: &index }, options)
}

/// A state-independent bound on the variance and the range of one snapshot
/// of each observable.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty list.
pub fn variance_bounds(observables: &[Observable]) -> Result<Vec<SnapshotBound>> {
    if observables.is_empty() {
        return Err(QError::InvalidInput {
            field: "observables".into(),
            message: "there are no observables to bound".into(),
        });
    }
    Ok(observables
        .iter()
        .map(|observable| {
            let terms = observable.terms();
            let deviation = terms.iter().fold(0.0, |acc, (s, c)| {
                acc + c.abs() * (shadow_norm_squared(s.weight()) + 1.0)
            });
            let variance = if terms.len() <= PAIRWISE_TERMS {
                let mut total = 0.0;
                for (a, ca) in terms {
                    for (b, cb) in terms {
                        if compatible(a, b) {
                            let shared = ((a.x | a.z) & (b.x | b.z)).count_ones();
                            total += ca.abs() * cb.abs() * shadow_norm_squared(shared);
                        }
                    }
                }
                total
            } else {
                terms
                    .iter()
                    .fold(0.0, |acc, (s, c)| {
                        acc + c.abs() * shadow_norm_squared(s.weight()).sqrt()
                    })
                    .powi(2)
            };
            SnapshotBound {
                variance,
                deviation,
            }
        })
        .collect())
}

/// The exact variance of one snapshot of each observable in `state`. An
/// oracle, for validating the estimator and for sizing a run on a state
/// that is known classically.
///
/// # Errors
/// [`QError::Unsupported`] for an observable of more than
/// [`PAIRWISE_TERMS`] terms; [`QError::InvalidInput`] for a state on a
/// different register; [`QError::Cancelled`].
pub fn exact_variances(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(observables.len());
    for observable in observables {
        ctx.check_cancelled()?;
        let terms = observable.terms();
        if terms.len() > PAIRWISE_TERMS {
            return Err(QError::Unsupported {
                what: format!(
                    "the exact shadow variance of an observable with {} terms",
                    terms.len()
                ),
                hint: Some(format!(
                    "the pairwise formula stops at {PAIRWISE_TERMS} terms"
                )),
            });
        }
        let mean = observable.exact(state)? - observable.constant();
        let mut second = 0.0;
        for (a, ca) in terms {
            for (b, cb) in terms {
                if !compatible(a, b) {
                    continue;
                }
                let (phase, product) = a.mul(b);
                if (phase - Complex::ONE).abs() > 1e-12 {
                    return Err(QError::Internal {
                        location: "qemicore_estim::shadows::exact_variances".into(),
                        message: "compatible strings multiplied with a phase".into(),
                    });
                }
                let shared = ((a.x | a.z) & (b.x | b.z)).count_ones();
                second += ca * cb * shadow_norm_squared(shared) * state.expectation(&product)?;
            }
        }
        out.push(mean.mul_add(-mean, second).max(0.0));
    }
    Ok(out)
}

/// Snapshots needed for every observable to be within `epsilon` with
/// probability `1 − failure_probability`.
///
/// The two bounds use [`variance_bounds`] and need no state. Supplying
/// `variances` — [`Report::variances`] of a pilot run, or
/// [`exact_variances`] — adds the central-limit estimate.
///
/// # Errors
/// As [`variance_bounds`] and [`snapshot::account`].
pub fn sample_complexity(
    observables: &[Observable],
    epsilon: f64,
    failure_probability: f64,
    variances: Option<&[f64]>,
) -> Result<Account> {
    let bounds = variance_bounds(observables)?;
    snapshot::account(&bounds, epsilon, failure_probability, variances)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_sim::statevector::Statevector;

    /// Averaged over all 27 bases of three qubits with the exact outcome
    /// distribution in each, the snapshot estimate of every one of the 63
    /// Pauli strings is its expectation value: the estimator is unbiased, as
    /// an identity and not within error bars.
    #[test]
    fn the_snapshot_is_unbiased_over_the_whole_ensemble() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(0x5AAD_0001);
        let raw: Vec<Complex> = (0..8)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let norm = raw.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let state =
            Statevector::from_amplitudes(3, raw.iter().map(|z| z.scale(1.0 / norm)).collect())
                .unwrap();
        let mut observables = Vec::new();
        for code in 1..64u64 {
            let string = PauliString {
                x: code & 7,
                z: code >> 3,
            };
            observables.push(Observable::from_string(3, string).unwrap());
        }
        let index = TermIndex::new(&observables, 64).unwrap();
        let ensemble = PauliBases { index: &index };
        let mut totals = vec![0.0; index.strings.len()];
        for code in 0..27 {
            let mut basis = PauliString::IDENTITY;
            for q in 0..3 {
                let pauli = [Pauli::X, Pauli::Y, Pauli::Z][code / 3usize.pow(q) % 3];
                let single = PauliString::single(q as usize, pauli);
                basis.x |= single.x;
                basis.z |= single.z;
            }
            let setting = ensemble.setting(&basis).unwrap();
            let distribution = measure::distribution_after(&ctx, &state, &setting.circuit).unwrap();
            for hit in &setting.hits {
                for (b, p) in distribution.iter().enumerate() {
                    totals[hit.string] += p * hit.value * measure::character(b, hit.mask) / 27.0;
                }
            }
        }
        for (string, total) in index.strings.iter().zip(&totals) {
            let exact = state.expectation(string).unwrap();
            assert!(
                (total - exact).abs() < 1e-12,
                "{}: ensemble mean {total}, expectation {exact}",
                string.label(3)
            );
        }
    }

    #[test]
    fn compatibility_and_norms() {
        let x0 = PauliString::single(0, Pauli::X);
        let z0 = PauliString::single(0, Pauli::Z);
        let z1 = PauliString::single(1, Pauli::Z);
        assert!(compatible(&x0, &z1) && !compatible(&x0, &z0));
        assert!((shadow_norm_squared(2) - 9.0).abs() < 1e-15);
        // O = X0 + Z1: the two are compatible and disjoint, so the bound is
        // 3 + 3 + 2·1 = 8, and the deviation bound (3+1) + (3+1).
        let o = Observable::new(2, 0.0, &[(x0, 1.0), (z1, 1.0)]).unwrap();
        let bound = variance_bounds(std::slice::from_ref(&o)).unwrap()[0];
        assert!((bound.variance - 8.0).abs() < 1e-14);
        assert!((bound.deviation - 8.0).abs() < 1e-14);
        // O = X0 + Z0: incompatible, never hit together: 3 + 3.
        let o = Observable::new(2, 0.0, &[(x0, 1.0), (z0, 1.0)]).unwrap();
        let bound = variance_bounds(&[o]).unwrap()[0];
        assert!((bound.variance - 6.0).abs() < 1e-14);
        assert!(variance_bounds(&[]).is_err());
    }
}
