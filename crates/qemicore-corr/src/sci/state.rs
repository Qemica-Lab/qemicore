//! Expectation values of a wavefunction given as a list of determinants and
//! amplitudes: total spin and the one- and two-particle densities.
//!
//! The list need not be a complete sector. A determinant an operator reaches
//! that is not in the list has amplitude zero and contributes nothing — which
//! is exactly why a selected space is generally not a spin eigenfunction: the
//! spin-flipped partners of its open-shell determinants may be missing.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::casci::{OneParticleDensity, ladder};

/// Apply a string of ladder operators, rightmost first, tracking the sign.
fn apply(state: u64, operators: &[(usize, bool)]) -> Option<(u64, f64)> {
    let mut current = state;
    let mut sign = 1.0;
    for &(orbital, create) in operators {
        let (next, factor) = ladder(current, orbital, create)?;
        current = next;
        sign *= factor;
    }
    Some((current, sign))
}

/// `⟨Ψ|S²|Ψ⟩ = S_z(S_z + 1) + ⟨Ψ|S₋S₊|Ψ⟩` for ascending `states`.
pub(super) fn spin_squared(
    ctx: &Ctx,
    orbitals: usize,
    states: &[u64],
    coefficients: &[f64],
) -> Result<f64> {
    let Some(&first) = states.first() else {
        return Ok(0.0);
    };
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    let alpha = f64::from((first & alpha_mask).count_ones());
    let beta = f64::from((first & !alpha_mask).count_ones());
    let projection = 0.5 * (alpha - beta);
    let mut lowered = 0.0;
    for (column, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        // S₊ = Σ_p a†_pα a_pβ, then S₋ = Σ_q a†_qβ a_qα.
        for p in 0..orbitals {
            let Some((raised, sign_p)) = apply(state, &[(2 * p + 1, false), (2 * p, true)]) else {
                continue;
            };
            for q in 0..orbitals {
                let Some((out, sign_q)) = apply(raised, &[(2 * q, false), (2 * q + 1, true)])
                else {
                    continue;
                };
                if let Ok(row) = states.binary_search(&out) {
                    lowered += coefficients[row] * coefficients[column] * sign_p * sign_q;
                }
            }
        }
    }
    let value = projection * (projection + 1.0) + lowered;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "sci/spin".into(),
            message: "the spin expectation value is not finite".into(),
        })
    }
}

/// The one-particle density by spin, `D[p,q] = ⟨Ψ|a†_qσ a_pσ|Ψ⟩`, in the
/// convention of [`crate::casci::one_particle_density`], for ascending
/// `states`.
pub(super) fn density(
    ctx: &Ctx,
    orbitals: usize,
    states: &[u64],
    coefficients: &[f64],
) -> Result<OneParticleDensity> {
    let mut blocks = [Matrix::square(orbitals), Matrix::square(orbitals)];
    for (column, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        for (spin, block) in blocks.iter_mut().enumerate() {
            for p in 0..orbitals {
                let Some((annihilated, sign_p)) = ladder(state, 2 * p + spin, false) else {
                    continue;
                };
                for q in 0..orbitals {
                    let Some((out, sign_q)) = ladder(annihilated, 2 * q + spin, true) else {
                        continue;
                    };
                    if let Ok(row) = states.binary_search(&out) {
                        let value = block.get(p, q)
                            + coefficients[row] * coefficients[column] * sign_p * sign_q;
                        block.set(p, q, value);
                    }
                }
            }
        }
    }
    let [alpha, beta] = blocks;
    if alpha.all_finite() && beta.all_finite() {
        Ok(OneParticleDensity { alpha, beta })
    } else {
        Err(QError::Numeric {
            operation: "sci/density".into(),
            message: "the one-particle density is not finite".into(),
        })
    }
}

/// The spin-summed two-particle density
/// `Γ[t,u,v,w] = Σ_στ ⟨Ψ|a†_tσ a†_vτ a_wτ a_uσ|Ψ⟩`, flat `m⁴` at
/// `((t·m + u)·m + v)·m + w`, in the convention of
/// [`crate::casscf::two_particle_density`], for ascending `states`.
///
/// The contraction is that function's — the same ladder operator applied in
/// the same order — except that a determinant an operator string reaches
/// outside the list has amplitude zero and contributes nothing, where a
/// complete sector cannot be left.
pub(super) fn two_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    states: &[u64],
    coefficients: &[f64],
) -> Result<Vec<f64>> {
    let m = orbitals;
    let mut gamma = vec![0.0; m * m * m * m];
    for (column, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        let weight = coefficients[column];
        if weight == 0.0 {
            continue;
        }
        for q in 0..2 * m {
            let Some((after_q, sign_q)) = ladder(state, q, false) else {
                continue;
            };
            for s in 0..2 * m {
                let Some((after_s, sign_s)) = ladder(after_q, s, false) else {
                    continue;
                };
                for r in (s % 2..2 * m).step_by(2) {
                    let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                        continue;
                    };
                    for p in (q % 2..2 * m).step_by(2) {
                        let Some((out, sign_p)) = ladder(after_r, p, true) else {
                            continue;
                        };
                        if let Ok(row) = states.binary_search(&out) {
                            gamma[((p / 2 * m + q / 2) * m + r / 2) * m + s / 2] +=
                                coefficients[row] * weight * sign_q * sign_s * sign_r * sign_p;
                        }
                    }
                }
            }
        }
    }
    if gamma.iter().all(|value| value.is_finite()) {
        Ok(gamma)
    } else {
        Err(QError::Numeric {
            operation: "sci/density".into(),
            message: "the two-particle density is not finite".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pair_density_of_two_determinants_has_its_closed_form() {
        let ctx = Ctx::new();
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * 2 + u) * 2 + v) * 2 + w;
        // A closed shell in orbital 0: one pair, Γ[0,0,0,0] = 2 (both spin
        // orders of the one opposite-spin pair) and nothing else.
        let closed = two_particle_density(&ctx, 2, &[0b0011], &[1.0]).unwrap();
        for (index, value) in closed.iter().enumerate() {
            let expected = if index == at(0, 0, 0, 0) { 2.0 } else { 0.0 };
            assert!((value - expected).abs() < 1e-15, "{index}: {value}");
        }
        // c₀|0α0β⟩ + c₁|1α1β⟩: the pair moves as a whole, so beside the
        // two diagonal blocks there is Γ[1,0,1,0] = Γ[0,1,0,1] = 2 c₀ c₁.
        let (c0, c1) = (0.6, 0.8);
        let pair = two_particle_density(&ctx, 2, &[0b0011, 0b1100], &[c0, c1]).unwrap();
        assert!((pair[at(0, 0, 0, 0)] - 2.0 * c0 * c0).abs() < 1e-15);
        assert!((pair[at(1, 1, 1, 1)] - 2.0 * c1 * c1).abs() < 1e-15);
        assert!((pair[at(1, 0, 1, 0)] - 2.0 * c0 * c1).abs() < 1e-15);
        assert!((pair[at(0, 1, 0, 1)] - 2.0 * c0 * c1).abs() < 1e-15);
        let mut trace = 0.0;
        for t in 0..2 {
            for v in 0..2 {
                trace += pair[at(t, t, v, v)];
            }
        }
        // N(N − 1) for two electrons.
        assert!((trace - 2.0).abs() < 1e-15);
        // A determinant the list leaves out is amplitude zero: the open
        // shell alone has one pair and no coherence with its absent flip.
        let open = two_particle_density(&ctx, 2, &[0b1001], &[1.0]).unwrap();
        assert!((open[at(0, 0, 1, 1)] - 1.0).abs() < 1e-15);
        assert!((open[at(1, 1, 0, 0)] - 1.0).abs() < 1e-15);
        assert!(open[at(0, 1, 1, 0)].abs() < 1e-15);
    }

    #[test]
    fn spin_has_its_closed_forms_for_two_electrons() {
        let ctx = Ctx::new();
        let root = 0.5_f64.sqrt();
        // Bits: 0 = 0α, 1 = 0β, 2 = 1α, 3 = 1β.
        // A closed shell is a singlet.
        assert!(spin_squared(&ctx, 2, &[0b0011], &[1.0]).unwrap().abs() < f64::MIN_POSITIVE);
        // One open-shell determinant is half singlet, half triplet: ⟨S²⟩ = 1.
        let open = spin_squared(&ctx, 2, &[0b1001], &[1.0]).unwrap();
        assert!((open - 1.0).abs() < 1e-15);
        // 0α1β = a†_0α a†_1β and 0β1α = a†_0β a†_1α: the spatially symmetric
        // combination a†_0α a†_1β − a†_0β a†_1α is the singlet, the other the
        // triplet with S(S+1) = 2.
        let states = [0b0110, 0b1001];
        let singlet = spin_squared(&ctx, 2, &states, &[-root, root]).unwrap();
        let triplet = spin_squared(&ctx, 2, &states, &[root, root]).unwrap();
        assert!(singlet.abs() < 1e-15, "{singlet}");
        assert!((triplet - 2.0).abs() < 1e-15, "{triplet}");
        // High spin: two α electrons, S = 1.
        let high = spin_squared(&ctx, 2, &[0b0101], &[1.0]).unwrap();
        assert!((high - 2.0).abs() < 1e-15);
        // A doublet.
        let doublet = spin_squared(&ctx, 2, &[0b0001], &[1.0]).unwrap();
        assert!((doublet - 0.75).abs() < 1e-15);
        assert!(spin_squared(&ctx, 2, &[], &[]).unwrap().abs() < f64::MIN_POSITIVE);
    }

    #[test]
    fn the_density_of_a_determinant_is_its_occupation() {
        let ctx = Ctx::new();
        let one = density(&ctx, 2, &[0b1001], &[1.0]).unwrap();
        assert_eq!(one.alpha.as_slice(), &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(one.beta.as_slice(), &[0.0, 0.0, 0.0, 1.0]);
        // Two determinants differing by one α orbital: the cross term.
        let two = density(&ctx, 2, &[0b0011, 0b0110], &[0.6, 0.8]).unwrap();
        assert!((two.alpha.get(0, 0) - 0.36).abs() < 1e-15);
        assert!((two.alpha.get(1, 1) - 0.64).abs() < 1e-15);
        assert!((two.alpha.get(0, 1).abs() - 0.48).abs() < 1e-15);
        assert_eq!(two.alpha.get(0, 1).to_bits(), two.alpha.get(1, 0).to_bits());
        assert_eq!(two.beta.get(0, 0).to_bits(), 1.0_f64.to_bits());
    }
}
