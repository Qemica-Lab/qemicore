//! Determinant expansions: the classical wavefunction data a sum of Slater
//! determinants is prepared from.
//!
//! An [`Expansion`] is `Σ_I c_I |D_I⟩` with real coefficients over distinct
//! determinants. A determinant is a `u64` of interleaved occupation bits —
//! bit `2p` the α and bit `2p + 1` the β spin of orbital `p` — and its
//! coefficient is the amplitude of the Jordan–Wigner basis state with those
//! bits, the convention of [`crate::exact`], of `qemicore_ops` and of the
//! correlation layer's CI vectors. A CAS or selected-CI vector from that
//! layer is therefore an expansion as it stands.
//!
//! # Truncation is never silent
//!
//! [`Expansion::truncated`] keeps the `L` determinants of largest `|c|²`,
//! divides by the norm of what it kept, and returns the weight it dropped
//! beside the result. [`mp2_inspired`] does the same for the first-order
//! wavefunction built from supplied doubles amplitudes. Nothing here rescales
//! a vector without saying by how much.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};

use crate::exact::ladder;
use crate::system::{MAX_ORBITALS, invalid};

/// A real linear combination of distinct Slater determinants.
#[derive(Debug, Clone, PartialEq)]
pub struct Expansion {
    orbitals: usize,
    determinants: Vec<u64>,
    coefficients: Vec<f64>,
}

/// An expansion cut to its leading determinants, with what the cut cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Truncated {
    /// The kept determinants, normalised to one.
    pub expansion: Expansion,
    /// Squared norm of the expansion before the cut.
    pub source_norm_squared: f64,
    /// Fraction of that squared norm the kept determinants carry.
    pub kept_weight: f64,
    /// Fraction the cut discarded; `kept_weight + dropped_weight = 1`.
    pub dropped_weight: f64,
}

/// One double excitation of a reference determinant, over spin orbitals.
///
/// The amplitude multiplies `a†_a a†_b a_j a_i` applied to the reference, in
/// exactly that operator order; spin orbital `2p` is α of orbital `p` and
/// `2p + 1` its β.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Double {
    /// First occupied spin orbital, annihilated first.
    pub i: usize,
    /// Second occupied spin orbital.
    pub j: usize,
    /// First virtual spin orbital, created last.
    pub a: usize,
    /// Second virtual spin orbital.
    pub b: usize,
    /// The amplitude `t_ij^ab`.
    pub amplitude: f64,
}

impl Expansion {
    /// The expansion `Σ c |D⟩` over `orbitals` spatial orbitals.
    ///
    /// The terms are stored ascending in the determinant. Coefficients are
    /// taken as given: nothing is normalised and a zero coefficient is kept.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no terms, more than [`MAX_ORBITALS`]
    /// orbitals, a determinant with a bit outside the `2·orbitals` spin
    /// orbitals, a repeated determinant or a non-finite coefficient.
    pub fn new(orbitals: usize, mut terms: Vec<(u64, f64)>) -> Result<Self> {
        if orbitals == 0 || orbitals > MAX_ORBITALS {
            return Err(invalid(
                "expansion.orbitals",
                format!("{orbitals} orbitals; between 1 and {MAX_ORBITALS} are supported"),
            ));
        }
        if terms.is_empty() {
            return Err(invalid(
                "expansion.terms",
                "an expansion needs a determinant",
            ));
        }
        let outside = if orbitals == MAX_ORBITALS {
            0
        } else {
            !((1_u64 << (2 * orbitals)) - 1)
        };
        terms.sort_by_key(|term| term.0);
        if terms
            .iter()
            .any(|(bits, c)| bits & outside != 0 || !c.is_finite())
        {
            return Err(invalid(
                "expansion.terms",
                "a determinant occupies a spin orbital outside the register, or a coefficient \
                 is not finite",
            ));
        }
        if terms.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(invalid("expansion.terms", "a determinant is listed twice"));
        }
        Ok(Self {
            orbitals,
            determinants: terms.iter().map(|t| t.0).collect(),
            coefficients: terms.iter().map(|t| t.1).collect(),
        })
    }

    /// The single determinant `bits`, with coefficient one.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn single(orbitals: usize, bits: u64) -> Result<Self> {
        Self::new(orbitals, vec![(bits, 1.0)])
    }

    /// The determinant that fills the lowest `alpha` and `beta` orbitals: the
    /// Hartree–Fock state when the orbitals are canonical and energy-ordered.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the electrons do not fit the orbitals.
    pub fn hartree_fock(orbitals: usize, alpha: usize, beta: usize) -> Result<Self> {
        if alpha > orbitals || beta > orbitals {
            return Err(invalid(
                "expansion.sector",
                format!("{alpha} alpha and {beta} beta electrons do not fit {orbitals} orbitals"),
            ));
        }
        let bits = (0..alpha).fold(0_u64, |acc, p| acc | (1 << (2 * p)))
            | (0..beta).fold(0_u64, |acc, p| acc | (1 << (2 * p + 1)));
        Self::single(orbitals, bits)
    }

    /// Number of spatial orbitals.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }

    /// Number of determinants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.determinants.len()
    }

    /// Whether the expansion has no determinants; it never has none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.determinants.is_empty()
    }

    /// The determinants, ascending.
    #[must_use]
    pub fn determinants(&self) -> &[u64] {
        &self.determinants
    }

    /// The coefficients, in the order of [`Self::determinants`].
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The coefficient of one determinant, zero when it is not in the list.
    #[must_use]
    pub fn coefficient(&self, bits: u64) -> f64 {
        self.determinants
            .binary_search(&bits)
            .map_or(0.0, |index| self.coefficients[index])
    }

    /// `Σ c²`.
    #[must_use]
    pub fn norm_squared(&self) -> f64 {
        self.coefficients.iter().fold(0.0, |acc, c| acc + c * c)
    }

    /// `⟨self|other⟩`, signed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the two are over different numbers of
    /// orbitals.
    pub fn inner(&self, other: &Self) -> Result<f64> {
        if self.orbitals != other.orbitals {
            return Err(invalid(
                "expansion.orbitals",
                format!(
                    "expansions over {} and {} orbitals have no inner product",
                    self.orbitals, other.orbitals
                ),
            ));
        }
        Ok(self
            .determinants
            .iter()
            .zip(&self.coefficients)
            .fold(0.0, |acc, (&bits, c)| acc + c * other.coefficient(bits)))
    }

    /// Whether every determinant has exactly `alpha` and `beta` electrons.
    #[must_use]
    pub fn in_sector(&self, alpha: usize, beta: usize) -> bool {
        const ALPHA_MASK: u64 = 0x5555_5555_5555_5555;
        self.determinants.iter().all(|bits| {
            (bits & ALPHA_MASK).count_ones() as usize == alpha
                && (bits & !ALPHA_MASK).count_ones() as usize == beta
        })
    }

    /// The `max_terms` determinants of largest `|c|²`, normalised, with the
    /// weight the cut dropped.
    ///
    /// Ties are broken towards the smaller determinant, so the result is a
    /// function of the expansion alone. Asking for at least as many terms as
    /// there are only normalises.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for `max_terms = 0` or an expansion of zero
    /// norm.
    pub fn truncated(&self, max_terms: usize) -> Result<Truncated> {
        if max_terms == 0 {
            return Err(invalid(
                "expansion.max_terms",
                "at least one determinant must be kept",
            ));
        }
        let total = self.norm_squared();
        if total <= 0.0 || !total.is_finite() {
            return Err(invalid(
                "expansion.terms",
                "an expansion of zero norm has no direction",
            ));
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by(|&x, &y| {
            self.coefficients[y]
                .abs()
                .total_cmp(&self.coefficients[x].abs())
                .then(self.determinants[x].cmp(&self.determinants[y]))
        });
        order.truncate(max_terms);
        let kept = order.iter().fold(0.0, |acc, &i| {
            acc + self.coefficients[i] * self.coefficients[i]
        });
        if kept <= 0.0 {
            return Err(invalid(
                "expansion.terms",
                "the kept determinants carry no weight",
            ));
        }
        let scale = kept.sqrt();
        let terms = order
            .iter()
            .map(|&i| (self.determinants[i], self.coefficients[i] / scale))
            .collect();
        Ok(Truncated {
            expansion: Self::new(self.orbitals, terms)?,
            source_norm_squared: total,
            kept_weight: kept / total,
            dropped_weight: (1.0 - kept / total).max(0.0),
        })
    }
}

/// The first-order ("MP2-inspired") state `|Φ⟩ + Σ t_ij^ab a†_a a†_b a_j a_i |Φ⟩`
/// cut to its `max_terms` leading determinants.
///
/// `reference` is the determinant `Φ`; each [`Double`] contributes its
/// amplitude times the sign the operator string leaves on the Jordan–Wigner
/// basis state. Doubles that reach the same determinant add. The reported
/// weights are fractions of the squared norm `1 + Σ c_D²` of the untruncated
/// first-order state.
///
/// # Errors
/// [`QError::InvalidInput`] for a double that does not excite the reference
/// (an occupied index that is empty, a virtual that is filled, a repeated
/// index, an index outside the register) or a non-finite amplitude, and as
/// [`Expansion::truncated`].
pub fn mp2_inspired(
    orbitals: usize,
    reference: u64,
    doubles: &[Double],
    max_terms: usize,
) -> Result<Truncated> {
    let base = Expansion::single(orbitals, reference)?;
    let mut terms: BTreeMap<u64, f64> = BTreeMap::new();
    terms.insert(reference, 1.0);
    for double in doubles {
        let modes = [double.i, double.j, double.a, double.b];
        if modes.iter().any(|&m| m >= 2 * orbitals) || !double.amplitude.is_finite() {
            return Err(invalid(
                "mp2_inspired.doubles",
                format!("{double:?} names a spin orbital outside the register or is not finite"),
            ));
        }
        let excited = ladder(reference, double.i, false)
            .and_then(|(bits, s1)| ladder(bits, double.j, false).map(|(b, s2)| (b, s1 * s2)))
            .and_then(|(bits, s)| ladder(bits, double.b, true).map(|(b, s3)| (b, s * s3)))
            .and_then(|(bits, s)| ladder(bits, double.a, true).map(|(b, s4)| (b, s * s4)));
        let Some((bits, sign)) = excited else {
            return Err(invalid(
                "mp2_inspired.doubles",
                format!("{double:?} is not a double excitation of the reference"),
            ));
        };
        *terms.entry(bits).or_insert(0.0) += sign * double.amplitude;
    }
    let full = Expansion::new(base.orbitals(), terms.into_iter().collect())?;
    full.truncated(max_terms)
}

/// Spin-orbital doubles of a closed-shell reference from spatial amplitudes.
///
/// `amplitudes` holds `T_ij^ab` for occupied `i, j < occupied` and virtual
/// `a, b` counted from zero above them, flat at `((i·o + j)·v + a)·v + b`,
/// with the convention of first-order perturbation theory
/// `T_ij^ab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)`. The spin-orbital amplitude
/// of `a†_A a†_B a_J a_I` is then
///
/// ```text
/// t_IJ^AB = δ(σ_I,σ_A) δ(σ_J,σ_B) T_ij^ab − δ(σ_I,σ_B) δ(σ_J,σ_A) T_ij^ba
/// ```
///
/// which is `⟨AB‖IJ⟩` over the denominator, and one [`Double`] is returned
/// for every `I < J`, `A < B` whose amplitude is not exactly zero.
///
/// # Errors
/// [`QError::InvalidInput`] when the array is not `o²v²` long or holds a
/// non-finite value.
pub fn closed_shell_doubles(
    occupied: usize,
    virtuals: usize,
    amplitudes: &[f64],
) -> Result<Vec<Double>> {
    let (o, v) = (occupied, virtuals);
    if amplitudes.len() != o * o * v * v || amplitudes.iter().any(|t| !t.is_finite()) {
        return Err(QError::InvalidInput {
            field: "closed_shell_doubles.amplitudes".into(),
            message: format!(
                "{} amplitudes are not the {o}²·{v}² of the closed shell, or one is not finite",
                amplitudes.len()
            ),
        });
    }
    let t = |i: usize, j: usize, a: usize, b: usize| amplitudes[((i * o + j) * v + a) * v + b];
    let mut out = Vec::new();
    for big_i in 0..2 * o {
        for big_j in big_i + 1..2 * o {
            for big_a in 0..2 * v {
                for big_b in big_a + 1..2 * v {
                    let (i, j, a, b) = (big_i / 2, big_j / 2, big_a / 2, big_b / 2);
                    let (si, sj, sa, sb) = (big_i % 2, big_j % 2, big_a % 2, big_b % 2);
                    let mut amplitude = 0.0;
                    if si == sa && sj == sb {
                        amplitude += t(i, j, a, b);
                    }
                    if si == sb && sj == sa {
                        amplitude -= t(i, j, b, a);
                    }
                    if amplitude != 0.0 {
                        out.push(Double {
                            i: big_i,
                            j: big_j,
                            a: 2 * o + big_a,
                            b: 2 * o + big_b,
                            amplitude,
                        });
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_expansions_are_refused() {
        assert!(Expansion::new(2, Vec::new()).is_err());
        assert!(Expansion::new(2, vec![(0b1_0000, 1.0)]).is_err());
        assert!(Expansion::new(2, vec![(0b11, 1.0), (0b11, 0.5)]).is_err());
        assert!(Expansion::new(2, vec![(0b11, f64::NAN)]).is_err());
        assert!(Expansion::new(0, vec![(0, 1.0)]).is_err());
        assert!(Expansion::hartree_fock(2, 3, 0).is_err());
    }

    #[test]
    fn the_hartree_fock_determinant_fills_the_lowest_orbitals() {
        let hf = Expansion::hartree_fock(4, 2, 1).unwrap();
        assert_eq!(hf.determinants(), &[0b0111]);
        assert!(hf.in_sector(2, 1));
        assert!(!hf.in_sector(1, 2));
    }

    #[test]
    fn truncation_reports_exactly_the_weight_it_dropped() {
        let e = Expansion::new(
            2,
            vec![(0b0011, 0.8), (0b1100, -0.5), (0b0110, 0.3), (0b1001, 0.3)],
        )
        .unwrap();
        let total = 0.64 + 0.25 + 0.09 + 0.09;
        let cut = e.truncated(3).unwrap();
        assert_eq!(cut.expansion.len(), 3);
        // The tie between the two 0.3 terms goes to the smaller determinant.
        assert_eq!(cut.expansion.determinants(), &[0b0011, 0b0110, 0b1100]);
        assert!((cut.source_norm_squared - total).abs() < 1e-15);
        assert!((cut.dropped_weight - 0.09 / total).abs() < 1e-15);
        assert!((cut.kept_weight + cut.dropped_weight - 1.0).abs() < 1e-15);
        assert!((cut.expansion.norm_squared() - 1.0).abs() < 1e-15);
        // Signs survive, and the kept direction is the original one.
        assert!(cut.expansion.coefficient(0b1100) < 0.0);
        let whole = e.truncated(10).unwrap();
        assert_eq!(whole.expansion.len(), 4);
        assert!(whole.dropped_weight.abs() < 1e-15);
        assert!(e.truncated(0).is_err());
    }

    #[test]
    fn a_double_that_does_not_excite_the_reference_is_refused() {
        let bad = Double {
            i: 0,
            j: 2,
            a: 2,
            b: 3,
            amplitude: 0.1,
        };
        assert!(mp2_inspired(2, 0b0011, &[bad], 4).is_err());
        let outside = Double { a: 9, ..bad };
        assert!(mp2_inspired(2, 0b0011, &[outside], 4).is_err());
    }

    /// `a†_2 a†_3 a_1 a_0 |0011⟩ = +|1100⟩`: both annihilations and both
    /// creations pass an even number of occupied modes.
    #[test]
    fn the_minimal_double_excitation_has_a_plus_sign() {
        let double = Double {
            i: 0,
            j: 1,
            a: 2,
            b: 3,
            amplitude: -0.11,
        };
        let state = mp2_inspired(2, 0b0011, &[double], 2).unwrap();
        let norm = (1.0_f64 + 0.11 * 0.11).sqrt();
        assert!((state.expansion.coefficient(0b0011) - 1.0 / norm).abs() < 1e-15);
        assert!((state.expansion.coefficient(0b1100) + 0.11 / norm).abs() < 1e-15);
        assert!(state.dropped_weight.abs() < 1e-15);
    }
}
