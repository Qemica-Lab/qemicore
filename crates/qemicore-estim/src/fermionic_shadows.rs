//! Fermionic classical shadows from random Majorana pairings.
//!
//! The matchgate ("fermionic Gaussian") shadows of Zhao, Rubin and Miyake
//! (2021), in the form whose measurement ensemble is the Clifford subgroup of
//! the fermionic Gaussian unitaries: permutations of the `2n` Majorana
//! operators. This is what makes shadows usable for reduced density
//! matrices. A two-particle matrix element is a combination of products of
//! four Majorana operators, which under Jordan–Wigner are Pauli strings of
//! weight up to `n`; random Pauli-basis shadows pay `3^n` for those, and the
//! pairing ensemble pays `C(2n,4)/C(n,2) = O(n²)`.
//!
//! # Majorana operators
//!
//! With `γ_{2j} = a_j + a†_j` and `γ_{2j+1} = −i(a_j − a†_j)`, the
//! Jordan–Wigner images are `γ_{2j} = X_j Z_{j−1}⋯Z_0` and
//! `γ_{2j+1} = Y_j Z_{j−1}⋯Z_0`. Every Pauli string is, up to a phase, the
//! product of the Majorana operators in exactly one subset `S` of
//! `{0, …, 2n−1}`; [`majorana_support`] returns it and `|S|` is the string's
//! Majorana degree. Operators that conserve fermion parity — everything in a
//! reduced density matrix — have even degree.
//!
//! # A snapshot
//!
//! Draw a uniformly random permutation of the `2n` Majorana indices and pair
//! them off: `{π(0),π(1)}, {π(2),π(3)}, …`. The `n` operators
//! `i γ_a γ_b`, one per pair, are commuting Pauli strings; diagonalise them
//! with [`crate::clifford::diagonalise`] and read every qubit. A string of
//! degree `2k` is *hit* when its Majorana subset is a union of `k` of the
//! pairs — then it is, up to a sign, a product of the measured operators and
//! the circuit maps it to `±Z_m`. Its estimate is
//!
//! ```text
//! X_P = (C(2n,2k)/C(n,k)) · [hit] · (±1) · (−1)^{|b ∧ m|}.
//! ```
//!
//! # Why it is unbiased, from first principles
//!
//! Under a uniformly random permutation the preimage of `S` is a uniformly
//! random `2k`-subset of the `2n` slots, and `C(n,k)` of the `C(2n,2k)`
//! subsets are unions of slot pairs. So a string is hit with probability
//! `C(n,k)/C(2n,2k)`, and given a hit the signed reading has mean `⟨P⟩`
//! because it is a measurement of `P` itself. Hence `E[X_P] = ⟨P⟩`, and
//! `E[X_P²] = C(2n,2k)/C(n,k)`: the squared shadow norm, exactly. The unit
//! tests check the first statement as an identity by enumerating all 105
//! pairings of eight Majorana operators.
//!
//! That derivation is self-contained and is what this module rests on. The
//! paper is cited for the scheme and for its headline scaling — all `k`-body
//! reduced density matrices of `n` modes to `ε` from on the order of
//! `C(n,k) k^{3/2} log(n) / ε²` state preparations — and **no constant of
//! the paper is asserted**; the counts [`sample_complexity`] reports are the
//! bounds of [`crate::stats`] with the variance bound below. Note that the
//! scaling is in the number of *modes* `n`: `C(2n,2k)/C(n,k)` does not depend
//! on the number of electrons.
//!
//! # What is not here
//!
//! The paper's particle-number-conserving variant of the ensemble, which
//! shortens the circuits at the cost of more repetitions, is **not
//! implemented**. Nor is any shadow scheme whose variance scales with the
//! number of electrons instead of the number of modes; such bounds are
//! published as `O(·)` statements and none is reported here.
//! [`crate::force_cost`] refuses that estimator by name.
//!
//! # Variance of a combination
//!
//! Strings of one observable are correlated within a snapshot in a way that
//! depends on how their Majorana subsets overlap. [`variance_bounds`] uses
//! the triangle inequality in `L²`,
//! `Var(X_O) ≤ (Σ_k |c_k| √(C(2n,2k_k)/C(n,k_k)))²`, which is rigorous and
//! not tight.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::PauliString;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;

use crate::clifford;
use crate::grouping;
use crate::measure;
use crate::observable::{Observable, TermIndex};
use crate::snapshot::{self, Account, Ensemble, Hit, Report, Setting, SnapshotBound};

pub use crate::snapshot::Options;

/// Most terms of one observable for which the variance bound is expanded
/// pairwise; above it the same bound is evaluated as a squared sum.
pub const PAIRWISE_TERMS: usize = 2048;

/// `γ_m` as a Pauli string: `X` or `Y` on qubit `m/2` and `Z` below it.
#[must_use]
pub fn majorana(index: usize) -> PauliString {
    let j = index / 2;
    let bit = 1u64 << j;
    PauliString {
        x: bit,
        z: (bit - 1) | if index % 2 == 1 { bit } else { 0 },
    }
}

/// The subset `S` of Majorana indices whose product is `string` up to a
/// phase, as a bit mask over `0..2·qubits`.
///
/// From `γ_{2j} = X_j Z_{<j}`, `γ_{2j+1} = Y_j Z_{<j}`: a qubit carries an
/// `X` or `Y` exactly when one of its two Majoranas is in `S`, and its `Z`
/// bit is the presence of the odd one plus the parity of the `X`/`Y` above
/// it.
///
/// # Panics
/// If `qubits` exceeds 32, where the mask would not fit.
#[must_use]
pub fn majorana_support(qubits: usize, string: &PauliString) -> u64 {
    assert!(qubits <= 32, "a Majorana subset mask holds 64 indices");
    let mut support = 0u64;
    for j in 0..qubits {
        let above = if j + 1 >= 64 { 0 } else { string.x >> (j + 1) };
        let odd = (string.z >> j & 1) ^ (u64::from(above.count_ones()) & 1);
        let even = (string.x >> j & 1) ^ odd;
        support |= even << (2 * j) | odd << (2 * j + 1);
    }
    support
}

fn binomial(n: u32, k: u32) -> f64 {
    let k = k.min(n - k.min(n));
    let mut value: u128 = 1;
    for i in 0..k {
        value = value * u128::from(n - i) / u128::from(i + 1);
    }
    value as f64
}

/// `C(2n, 2k)/C(n, k)`: the squared shadow norm of a string of Majorana
/// degree `2k` on `n` modes, and the inverse of its hit probability.
///
/// # Errors
/// [`QError::InvalidInput`] for an odd degree or one above `2n`.
pub fn shadow_norm_squared(modes: usize, degree: u32) -> Result<f64> {
    let n = u32::try_from(modes).unwrap_or(u32::MAX);
    if !degree.is_multiple_of(2) || u64::from(degree) > 2 * u64::from(n) {
        return Err(QError::InvalidInput {
            field: "majorana_degree".into(),
            message: format!("degree {degree} on {modes} modes is odd or exceeds 2n"),
        });
    }
    Ok(binomial(2 * n, degree) / binomial(n, degree / 2))
}

/// A perfect matching of the Majorana indices: pairs `(a, b)` with `a < b`,
/// sorted.
type Matching = Vec<(u8, u8)>;

/// Random pairings of the `2n` Majorana operators.
struct Pairings<'a> {
    index: &'a TermIndex,
    /// Majorana subset of each string of the index.
    supports: Vec<u64>,
    /// Inverse hit probability of each string.
    scales: Vec<f64>,
}

impl<'a> Pairings<'a> {
    fn new(index: &'a TermIndex) -> Result<Self> {
        let mut supports = Vec::with_capacity(index.strings.len());
        let mut scales = Vec::with_capacity(index.strings.len());
        for string in &index.strings {
            let support = majorana_support(index.qubits, string);
            let degree = support.count_ones();
            if !degree.is_multiple_of(2) {
                return Err(QError::Unsupported {
                    what: format!(
                        "the string {} under fermionic shadows",
                        string.label(index.qubits)
                    ),
                    hint: Some(
                        "it has odd Majorana degree: it changes fermion parity, and no pairing \
                         of Majorana operators measures it"
                            .into(),
                    ),
                });
            }
            supports.push(support);
            scales.push(shadow_norm_squared(index.qubits, degree)?);
        }
        Ok(Self {
            index,
            supports,
            scales,
        })
    }
}

impl Ensemble for Pairings<'_> {
    type Key = Matching;

    fn draw(&self, rng: &mut SplitMix64) -> Matching {
        let count = 2 * self.index.qubits;
        let mut order: Vec<u8> = (0..count)
            .map(|m| u8::try_from(m).unwrap_or(u8::MAX))
            .collect();
        // Fisher–Yates with unbiased integers.
        for i in (1..count).rev() {
            // The draw is below `i + 1`, itself below `count`.
            let j = usize::try_from(measure::uniform_below(rng, i as u64 + 1)).unwrap_or(i);
            order.swap(i, j);
        }
        let mut pairs: Matching = order
            .chunks_exact(2)
            .map(|pair| (pair[0].min(pair[1]), pair[0].max(pair[1])))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    fn setting(&self, key: &Matching) -> Result<Setting> {
        let mut partner = [0u8; 64];
        let mut measured = Vec::with_capacity(key.len());
        for &(a, b) in key {
            partner[usize::from(a)] = b;
            partner[usize::from(b)] = a;
            // γ_a γ_b is ±i times a Pauli string; that string is the
            // Hermitian operator iγ_aγ_b up to a sign the diagonal image
            // carries.
            measured.push(majorana(usize::from(a)).mul(&majorana(usize::from(b))).1);
        }
        let diagonalisation = clifford::diagonalise(self.index.qubits, &measured)?;
        let mut hits = Vec::new();
        for (at, (string, &support)) in self.index.strings.iter().zip(&self.supports).enumerate() {
            let mut remaining = support;
            let mut closed = true;
            while remaining != 0 {
                let a = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                if support >> partner[a] & 1 == 0 {
                    closed = false;
                    break;
                }
            }
            if !closed {
                continue;
            }
            let image =
                clifford::diagonal_image(&diagonalisation.circuit, *string)?.ok_or_else(|| {
                    QError::Internal {
                        location: "qemicore_estim::fermionic_shadows".into(),
                        message: "a product of the measured pair operators is not diagonal".into(),
                    }
                })?;
            hits.push(Hit {
                string: at,
                mask: image.mask,
                value: image.sign() * self.scales[at],
            });
        }
        Ok(Setting {
            circuit: diagonalisation.circuit,
            hits,
        })
    }
}

fn index_of(observables: &[Observable]) -> Result<TermIndex> {
    let index = TermIndex::new(observables, grouping::MAX_TERMS)?;
    if index.qubits > measure::MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("fermionic shadows on {} qubits", index.qubits),
            hint: Some(format!(
                "the estimators stop at {} qubits",
                measure::MAX_QUBITS
            )),
        });
    }
    Ok(index)
}

/// Estimate every observable from `options.snapshots` random Majorana-pairing
/// snapshots of `state`.
///
/// # Errors
/// [`QError::Unsupported`] for an observable containing a string of odd
/// Majorana degree, and above [`measure::MAX_QUBITS`] qubits; the refusals
/// of [`TermIndex::new`] and [`snapshot::collect`].
pub fn run(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
    options: &Options,
) -> Result<Report> {
    let index = index_of(observables)?;
    let ensemble = Pairings::new(&index)?;
    snapshot::collect(ctx, state, &index, &ensemble, options)
}

/// A state-independent bound on the variance and the range of one snapshot
/// of each observable.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty list; [`QError::Unsupported`] for a
/// string of odd Majorana degree or a register above 32 qubits.
pub fn variance_bounds(observables: &[Observable]) -> Result<Vec<SnapshotBound>> {
    if observables.is_empty() {
        return Err(QError::InvalidInput {
            field: "observables".into(),
            message: "there are no observables to bound".into(),
        });
    }
    let mut out = Vec::with_capacity(observables.len());
    for observable in observables {
        let qubits = observable.qubits();
        if qubits > 32 {
            return Err(QError::Unsupported {
                what: format!("Majorana subsets on {qubits} qubits"),
                hint: Some("the subset mask holds 64 Majorana indices, 32 qubits".into()),
            });
        }
        // (|c_k|, norm_k) of every term.
        let mut weighted = Vec::with_capacity(observable.terms().len());
        let mut deviation = 0.0;
        for (string, coefficient) in observable.terms() {
            let degree = majorana_support(qubits, string).count_ones();
            if !degree.is_multiple_of(2) {
                return Err(QError::Unsupported {
                    what: format!(
                        "the string {} under fermionic shadows",
                        string.label(qubits)
                    ),
                    hint: Some("it has odd Majorana degree".into()),
                });
            }
            let norm = shadow_norm_squared(qubits, degree)?;
            deviation += coefficient.abs() * (norm + 1.0);
            weighted.push((coefficient.abs(), norm));
        }
        // (Σ |c_k| √norm_k)², expanded so that the diagonal is exact: a
        // single string's bound is its norm and not √norm squared.
        let mut variance = 0.0;
        if weighted.len() <= PAIRWISE_TERMS {
            for (k, &(ck, nk)) in weighted.iter().enumerate() {
                variance += ck * ck * nk;
                for &(cl, nl) in &weighted[k + 1..] {
                    variance += 2.0 * ck * cl * (nk * nl).sqrt();
                }
            }
        } else {
            let root = weighted
                .iter()
                .fold(0.0, |acc, &(c, norm)| acc + c * norm.sqrt());
            variance = root * root;
        }
        out.push(SnapshotBound {
            variance,
            deviation,
        });
    }
    Ok(out)
}

/// Snapshots needed for every observable to be within `epsilon` with
/// probability `1 − failure_probability`: the median-of-means and Bernstein
/// bounds from [`variance_bounds`], and the central-limit estimate when
/// `variances` (from [`Report::variances`] of a pilot run) are supplied.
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
    use qemicore_ops::{Complex, Pauli};

    #[test]
    fn majorana_subsets_invert_the_jordan_wigner_images() {
        for m in 0..12 {
            assert_eq!(majorana_support(6, &majorana(m)), 1 << m, "γ_{m}");
        }
        // Z_j is, up to a phase, γ_{2j} γ_{2j+1}.
        let z2 = PauliString::single(2, Pauli::Z);
        assert_eq!(majorana_support(6, &z2), 0b11 << 4);
        // The subset of a product is the symmetric difference.
        let (_, product) = majorana(1).mul(&majorana(8));
        assert_eq!(majorana_support(6, &product), (1 << 1) | (1 << 8));
        assert_eq!(majorana_support(6, &PauliString::IDENTITY), 0);
    }

    #[test]
    fn shadow_norms_are_the_binomial_ratio() {
        // n = 4: one pair, C(8,2)/C(4,1) = 28/4; two pairs, C(8,4)/C(4,2).
        assert!((shadow_norm_squared(4, 2).unwrap() - 7.0).abs() < 1e-14);
        assert!((shadow_norm_squared(4, 4).unwrap() - 70.0 / 6.0).abs() < 1e-14);
        assert!((shadow_norm_squared(4, 0).unwrap() - 1.0).abs() < 1e-14);
        assert!((shadow_norm_squared(4, 8).unwrap() - 1.0).abs() < 1e-14);
        assert!(shadow_norm_squared(4, 3).is_err());
        assert!(shadow_norm_squared(4, 10).is_err());
    }

    /// Every perfect matching of `indices`, by pairing the first with each
    /// of the others in turn.
    fn matchings(indices: &[u8]) -> Vec<Matching> {
        let Some((&first, rest)) = indices.split_first() else {
            return vec![Vec::new()];
        };
        let mut out = Vec::new();
        for (at, &second) in rest.iter().enumerate() {
            let mut others = rest.to_vec();
            others.remove(at);
            for mut tail in matchings(&others) {
                tail.push((first, second));
                tail.sort_unstable();
                out.push(tail);
            }
        }
        out
    }

    /// Averaged over all 105 pairings of the eight Majorana operators of
    /// four qubits, with the exact outcome distribution in each, the
    /// snapshot estimate of every one of the 127 even-degree Pauli strings
    /// is its expectation value in a random complex state. This is the
    /// unbiasedness of the scheme as an identity; it would fail for a wrong
    /// inverse eigenvalue, a wrong sign from the diagonalising circuit, or a
    /// wrong hit rule.
    #[test]
    fn the_snapshot_is_unbiased_over_all_pairings() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(0xFEA7_0001);
        let raw: Vec<Complex> = (0..16)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let norm = raw.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let state =
            Statevector::from_amplitudes(4, raw.iter().map(|z| z.scale(1.0 / norm)).collect())
                .unwrap();
        let mut observables = Vec::new();
        for code in 1..256u64 {
            let string = PauliString {
                x: code & 15,
                z: code >> 4,
            };
            if majorana_support(4, &string).count_ones().is_multiple_of(2) {
                observables.push(Observable::from_string(4, string).unwrap());
            }
        }
        assert_eq!(observables.len(), 127);
        let index = TermIndex::new(&observables, 256).unwrap();
        let ensemble = Pairings::new(&index).unwrap();
        let all = matchings(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(all.len(), 105);
        let mut totals = vec![0.0; index.strings.len()];
        let mut hits = vec![0usize; index.strings.len()];
        for matching in &all {
            let setting = ensemble.setting(matching).unwrap();
            let distribution = measure::distribution_after(&ctx, &state, &setting.circuit).unwrap();
            for hit in &setting.hits {
                hits[hit.string] += 1;
                for (b, p) in distribution.iter().enumerate() {
                    totals[hit.string] += p * hit.value * measure::character(b, hit.mask) / 105.0;
                }
            }
        }
        for (at, string) in index.strings.iter().enumerate() {
            let exact = state.expectation(string).unwrap();
            assert!(
                (totals[at] - exact).abs() < 1e-12,
                "{}: ensemble mean {}, expectation {exact}",
                string.label(4),
                totals[at]
            );
            // The hit count is 105 times the hit probability C(n,k)/C(2n,2k).
            let expected = 105.0 / ensemble.scales[at];
            assert!(
                (hits[at] as f64 - expected).abs() < 1e-9,
                "{}",
                string.label(4)
            );
        }
    }

    #[test]
    fn parity_changing_strings_are_refused() {
        let x0 = Observable::from_string(2, PauliString::single(0, Pauli::X)).unwrap();
        assert!(matches!(
            variance_bounds(std::slice::from_ref(&x0)),
            Err(QError::Unsupported { .. })
        ));
        let ctx = Ctx::new();
        let state = Statevector::zero(&ctx, 2).unwrap();
        assert!(matches!(
            run(&ctx, &state, &[x0], &Options::new(10)),
            Err(QError::Unsupported { .. })
        ));
        assert!(variance_bounds(&[]).is_err());
    }

    /// A drawn pairing is a perfect matching, and the 15 pairings of the six
    /// Majorana operators of three qubits occur with equal frequency.
    #[test]
    fn drawn_pairings_are_uniform_perfect_matchings() {
        let z = Observable::from_string(3, PauliString::single(0, Pauli::Z)).unwrap();
        let index = TermIndex::new(&[z], 4).unwrap();
        let ensemble = Pairings::new(&index).unwrap();
        let mut rng = SplitMix64::new(0xFEA7_0002);
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..30_000 {
            let matching = ensemble.draw(&mut rng);
            let mut seen = 0u64;
            for &(a, b) in &matching {
                assert!(a < b);
                seen |= 1 << a | 1 << b;
            }
            assert_eq!(seen, 0b11_1111);
            *counts.entry(matching).or_insert(0u32) += 1;
        }
        // Six Majoranas have 5·3·1 = 15 pairings; each count is
        // binomial(30000, 1/15): mean 2000, σ ≈ 43. Five σ.
        assert_eq!(counts.len(), 15);
        for count in counts.values() {
            assert!((i64::from(*count) - 2000).abs() < 216, "{counts:?}");
        }
    }
}
