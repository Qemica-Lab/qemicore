//! Spin-summed one- and two-particle densities of a configuration-interaction
//! vector.
//!
//! The democratic partitioning of a DMET energy needs the two-particle
//! density on the fragment, and `qemicore_corr::casci` returns the vector and
//! the one-particle density only. The contraction here applies the same
//! fermion strings that solver's Hamiltonian is made of, in the same order,
//!
//! ```text
//! γ_pq   = Σ_σ  ⟨Ψ| a†_pσ a_qσ |Ψ⟩
//! Γ_pqrs = Σ_στ ⟨Ψ| a†_pσ a†_rτ a_sτ a_qσ |Ψ⟩
//! ```
//!
//! so that `E = Σ h_pq γ_pq + ½ Σ (pq|rs) Γ_pqrs` is the expectation value of
//! `H = Σ h_pq a†_pσ a_qσ + ½ Σ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ` with no further
//! factor. Spin orbitals `2p` and `2p + 1` are α and β of spatial orbital
//! `p`, as in the solver.
//!
//! Parallel over the leading pair `(p, q)`: each task owns the `n²` slice
//! `Γ_pq··` and fills it by one ordered loop over the determinants, so the
//! result is the same for any number of threads.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

/// The densities of one wavefunction over `n` spatial orbitals.
#[derive(Debug, Clone)]
pub(crate) struct Densities {
    /// `γ_pq`, `n × n`, symmetric.
    pub(crate) one: Matrix<f64>,
    /// `Γ_pqrs`, flat `n⁴`, indexed `((p·n + q)·n + r)·n + s`.
    pub(crate) two: Vec<f64>,
}

/// Apply a creation (`create`) or annihilation operator on spin orbital
/// `orbital`, with the sign of the electrons below it.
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

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "embed/rdm".into(),
        message: message.into(),
    }
}

/// Contract both densities from a solver's eigenvector.
///
/// # Errors
/// [`QError::Numeric`] for a vector whose determinant list and amplitudes
/// disagree, an operator string that leaves the sector, or a non-finite
/// density; [`QError::Cancelled`] on cancellation.
pub(crate) fn from_ci(ctx: &Ctx, n: usize, reference: &casci::Reference) -> Result<Densities> {
    let states = &reference.determinants;
    let amplitudes = &reference.coefficients;
    if states.len() != amplitudes.len() || n > 32 {
        return Err(numeric("the determinant list and the amplitudes disagree"));
    }
    let find = |state: u64| {
        states
            .binary_search(&state)
            .map_err(|_| numeric("an operator string left the determinant sector"))
    };

    let mut one = Matrix::zeros(n, n);
    for (ket, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        for q in 0..2 * n {
            let Some((removed, sign_q)) = ladder(state, q, false) else {
                continue;
            };
            for p in (q % 2..2 * n).step_by(2) {
                if let Some((bra, sign_p)) = ladder(removed, p, true) {
                    let value = amplitudes[find(bra)?] * amplitudes[ket] * sign_q * sign_p;
                    one.set(p / 2, q / 2, one.get(p / 2, q / 2) + value);
                }
            }
        }
    }

    let mut two = vec![0.0; n * n * n * n];
    if n > 0 {
        two.par_chunks_mut(n * n)
            .enumerate()
            .try_for_each(|(pq, block)| -> Result<()> {
                ctx.check_cancelled()?;
                let (p, q) = (pq / n, pq % n);
                for (ket, &state) in states.iter().enumerate() {
                    for sigma in 0..2 {
                        let Some((after_q, sign_q)) = ladder(state, 2 * q + sigma, false) else {
                            continue;
                        };
                        for s in 0..2 * n {
                            let Some((after_s, sign_s)) = ladder(after_q, s, false) else {
                                continue;
                            };
                            for r in (s % 2..2 * n).step_by(2) {
                                let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                                    continue;
                                };
                                let Some((bra, sign_p)) = ladder(after_r, 2 * p + sigma, true)
                                else {
                                    continue;
                                };
                                block[(r / 2) * n + s / 2] += amplitudes[find(bra)?]
                                    * amplitudes[ket]
                                    * sign_q
                                    * sign_s
                                    * sign_r
                                    * sign_p;
                            }
                        }
                    }
                }
                Ok(())
            })?;
    }
    if !one.all_finite() || two.iter().any(|v| !v.is_finite()) {
        return Err(numeric("a density element is not finite"));
    }
    Ok(Densities { one, two })
}

/// The densities of a closed-shell determinant with per-spin density `d`:
/// `γ = 2D` and `Γ_pqrs = 4 D_pq D_rs − 2 D_ps D_rq`.
pub(crate) fn from_determinant(d: &Matrix<f64>) -> Densities {
    let n = d.rows();
    let mut one = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            one.set(p, q, 2.0 * d.get(p, q));
        }
    }
    let mut two = vec![0.0; n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two[((p * n + q) * n + r) * n + s] =
                        4.0 * d.get(p, q) * d.get(r, s) - 2.0 * d.get(p, s) * d.get(r, q);
                }
            }
        }
    }
    Densities { one, two }
}

impl Densities {
    /// `Σ h_pq γ_pq + ½ Σ (pq|rs) Γ_pqrs`, summed serially in index order.
    pub(crate) fn energy(&self, one_body: &Matrix<f64>, two_body: &[f64]) -> f64 {
        let n = self.one.rows();
        let mut acc = 0.0;
        for p in 0..n {
            for q in 0..n {
                acc += one_body.get(p, q) * self.one.get(p, q);
            }
        }
        let mut pair = 0.0;
        for (g, gamma) in two_body.iter().zip(&self.two) {
            pair += g * gamma;
        }
        acc + 0.5 * pair
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_corr::active::ActiveHamiltonian;
    use qemicore_corr::casci::Sector;

    /// A symmetric model Hamiltonian over `n` orbitals with the eightfold
    /// integral symmetry and no other structure.
    fn model(n: usize) -> ActiveHamiltonian {
        let mut one_body = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..=p {
                let value =
                    ((1 + p * 3 + q * 5) as f64 * 0.83).sin() - if p == q { 1.0 } else { 0.0 };
                one_body.set(p, q, value);
                one_body.set(q, p, value);
            }
        }
        let mut two_body = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let (a, b) = (p.min(q) + n * p.max(q), r.min(s) + n * r.max(s));
                        let key = a.min(b) + n * n * a.max(b);
                        two_body[((p * n + q) * n + r) * n + s] = 0.3 * (key as f64 * 0.57).cos();
                    }
                }
            }
        }
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        }
    }

    /// The densities reproduce the eigenvalue they were contracted from, the
    /// one-particle density agrees with the solver's own contraction, and the
    /// partial trace of the two-particle density is `(N − 1) γ`: three
    /// statements none of which the contraction is built from.
    #[test]
    fn the_densities_reproduce_the_energy_the_solver_density_and_the_partial_trace() {
        let ctx = Ctx::new();
        for (n, alpha, beta) in [(3, 1, 1), (4, 2, 2), (4, 2, 1), (3, 3, 2)] {
            let h = model(n);
            let sector = Sector { alpha, beta };
            let ci = casci::run(&ctx, &h, sector).expect("ci");
            let d = from_ci(&ctx, n, &ci).expect("densities");
            let energy = d.energy(&h.one_body, &h.two_body);
            assert!(
                (energy - ci.active_energy).abs() < 1e-11,
                "{n} {alpha} {beta}: {energy} vs {}",
                ci.active_energy
            );
            let solver = casci::one_particle_density(&ctx, n, sector, &ci).expect("solver density");
            let electrons = (alpha + beta) as f64;
            for p in 0..n {
                for q in 0..n {
                    let expected = solver.alpha.get(p, q) + solver.beta.get(p, q);
                    assert!((d.one.get(p, q) - expected).abs() < 1e-12);
                    let mut traced = 0.0;
                    for r in 0..n {
                        traced += d.two[((p * n + q) * n + r) * n + r];
                    }
                    assert!((traced - (electrons - 1.0) * d.one.get(p, q)).abs() < 1e-11);
                }
            }
        }
    }

    /// A determinant's closed-form densities are what the contraction gives
    /// for the one-determinant vector.
    #[test]
    fn a_single_determinant_has_the_closed_form_densities() {
        let ctx = Ctx::new();
        let n = 3;
        // Orbitals 0 and 1 doubly occupied: bits 0..4 set.
        let reference = casci::Reference {
            active_energy: 0.0,
            energy: 0.0,
            determinants: {
                let mut all = Vec::new();
                for a in 0_u64..8 {
                    for b in 0_u64..8 {
                        if a.count_ones() == 2 && b.count_ones() == 2 {
                            let mut state = 0_u64;
                            for p in 0..3 {
                                state |= ((a >> p) & 1) << (2 * p);
                                state |= ((b >> p) & 1) << (2 * p + 1);
                            }
                            all.push(state);
                        }
                    }
                }
                all.sort_unstable();
                all
            },
            coefficients: Vec::new(),
            residual_norm: 0.0,
            norm_error: 0.0,
        };
        let mut reference = reference;
        reference.coefficients = reference
            .determinants
            .iter()
            .map(|&s| if s == 0b1111 { 1.0 } else { 0.0 })
            .collect();
        let d = from_ci(&ctx, n, &reference).expect("densities");
        let mut occupied = Matrix::zeros(n, n);
        occupied.set(0, 0, 1.0);
        occupied.set(1, 1, 1.0);
        let closed = from_determinant(&occupied);
        for (a, b) in d.two.iter().zip(&closed.two) {
            assert!((a - b).abs() < 1e-14);
        }
        for (a, b) in d.one.as_slice().iter().zip(closed.one.as_slice()) {
            assert!((a - b).abs() < 1e-14);
        }
    }
}
