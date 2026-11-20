//! Determinant-expanded states: spin ladders and one-particle transition
//! densities over spin orbitals.
//!
//! Occupation strings follow `qemicore_corr::casci`: spin orbital `2p` is
//! `p α`, `2p + 1` is `p β`, and `a†_k` / `a_k` carry the sign
//! `(−1)^(occupied spin orbitals below k)`. Everything here is exact
//! arithmetic on those strings; nothing is truncated.

use std::collections::BTreeMap;

/// A real state as ascending occupation strings and their amplitudes.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Expansion {
    pub(crate) determinants: Vec<u64>,
    pub(crate) coefficients: Vec<f64>,
}

/// `a†_k` (create) or `a_k` on one string, with its sign.
pub(crate) fn ladder(state: u64, orbital: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << orbital;
    if (state & bit != 0) == create {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((state ^ bit, sign))
}

/// `2 M_S` of one string.
pub(crate) fn twice_projection(state: u64) -> i64 {
    let alpha = state & 0x5555_5555_5555_5555;
    let beta = state & 0xAAAA_AAAA_AAAA_AAAA;
    i64::from(alpha.count_ones()) - i64::from(beta.count_ones())
}

impl Expansion {
    pub(crate) fn from_map(map: BTreeMap<u64, f64>) -> Self {
        let (determinants, coefficients) = map.into_iter().filter(|(_, c)| *c != 0.0).unzip();
        Self {
            determinants,
            coefficients,
        }
    }

    fn amplitude(&self, state: u64) -> f64 {
        self.determinants
            .binary_search(&state)
            .map_or(0.0, |i| self.coefficients[i])
    }

    pub(crate) fn dot(&self, other: &Self) -> f64 {
        self.determinants
            .iter()
            .zip(&self.coefficients)
            .map(|(&d, &c)| c * other.amplitude(d))
            .sum()
    }

    pub(crate) fn scale(&mut self, factor: f64) {
        for c in &mut self.coefficients {
            *c *= factor;
        }
    }

    /// `S₊ = Σ_p a†_{pα} a_{pβ}` (`raise`) or `S₋ = Σ_p a†_{pβ} a_{pα}`, over
    /// `orbitals` spatial orbitals.
    pub(crate) fn ladder_spin(&self, orbitals: usize, raise: bool) -> Self {
        let mut out = BTreeMap::new();
        for (&state, &c) in self.determinants.iter().zip(&self.coefficients) {
            for p in 0..orbitals {
                let (from, to) = if raise {
                    (2 * p + 1, 2 * p)
                } else {
                    (2 * p, 2 * p + 1)
                };
                let Some((after, s1)) = ladder(state, from, false) else {
                    continue;
                };
                let Some((result, s2)) = ladder(after, to, true) else {
                    continue;
                };
                *out.entry(result).or_insert(0.0) += s1 * s2 * c;
            }
        }
        Self::from_map(out)
    }

    /// `⟨S²⟩ = |S₊ψ|² + M(M + 1)` for a state of one projection.
    pub(crate) fn spin_squared(&self, orbitals: usize, twice_m: i64) -> f64 {
        let raised = self.ladder_spin(orbitals, true);
        let m = twice_m as f64 / 2.0;
        raised.dot(&raised) + m * (m + 1.0)
    }

    /// `γ[(2p+σ)·2n + (2q+τ)] = ⟨self|a†_{pσ} a_{qτ}|ket⟩` over all spin
    /// orbitals of `orbitals` spatial orbitals.
    pub(crate) fn transition_density(&self, ket: &Self, orbitals: usize) -> Vec<f64> {
        let n = 2 * orbitals;
        let mut gamma = vec![0.0; n * n];
        for (&state, &c) in ket.determinants.iter().zip(&ket.coefficients) {
            for q in 0..n {
                let Some((after, s1)) = ladder(state, q, false) else {
                    continue;
                };
                for p in 0..n {
                    let Some((result, s2)) = ladder(after, p, true) else {
                        continue;
                    };
                    let bra = self.amplitude(result);
                    if bra != 0.0 {
                        gamma[p * n + q] += bra * s1 * s2 * c;
                    }
                }
            }
        }
        gamma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_electrons_in_two_orbitals_split_into_a_singlet_and_a_triplet() {
        // a†_{0α} a†_{1β} and a†_{1α} a†_{0β}: bits {0, 3} and {1, 2}.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let (a, b) = ((1_u64 << 0) | (1 << 3), (1_u64 << 2) | (1 << 1));
        let mut found: Vec<f64> = [1.0, -1.0]
            .iter()
            .map(|sign| {
                let v = Expansion::from_map([(a, s), (b, sign * s)].into_iter().collect());
                v.spin_squared(2, 0)
            })
            .collect();
        found.sort_by(f64::total_cmp);
        assert!(
            found[0].abs() < 1e-14 && (found[1] - 2.0).abs() < 1e-14,
            "{found:?}"
        );
        // S₋ of the high-spin triplet |0α 1α⟩ is √2 times its M = 0 component.
        let high = Expansion::from_map([((1_u64 << 0) | (1 << 2), 1.0)].into_iter().collect());
        assert!((high.spin_squared(2, 2) - 2.0).abs() < 1e-14);
        let lowered = high.ladder_spin(2, false);
        assert!((lowered.dot(&lowered) - 2.0).abs() < 1e-14);
        assert!((lowered.spin_squared(2, 0) - 2.0 * 2.0).abs() < 1e-13);
        assert_eq!(twice_projection(a), 0);
        assert_eq!(twice_projection(0b0101), 2);
    }
}
