//! Spin-summed reduced density matrices of a determinant-sector wavefunction,
//! and their extension over a doubly occupied core.
//!
//! The two-particle density is
//! `Γ[t,u,v,w] = Σ_στ ⟨Ψ| a†_tσ a†_vτ a_wτ a_uσ |Ψ⟩`, the tensor that makes
//! `E = Σ h_tu D_tu + ½ Σ (tu|vw) Γ_tuvw` the expectation value of the
//! Hamiltonian [`crate::casci`] diagonalises. It is contracted with the same
//! ladder operator and the same interleaved spin-orbital ordering that module
//! builds its matrix with, so the two cannot disagree on a phase convention;
//! that they agree on the energy is checked on every orbital-optimisation
//! step, not assumed.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::casci::{self, Sector, ladder};

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "casscf.density".into(),
        message: message.into(),
    }
}

/// Spin-summed two-particle density of a real sector wavefunction.
///
/// Flat `m⁴`, indexed `((t·m + u)·m + v)·m + w`, with
/// `Γ[t,u,v,w] = Σ_στ ⟨a†_tσ a†_vτ a_wτ a_uσ⟩`. It has the symmetries
/// `Γ[t,u,v,w] = Γ[v,w,t,u] = Γ[u,t,w,v]` and the trace
/// `Σ_v Γ[t,u,v,v] = (N − 1) D[t,u]` for `N` active electrons. The vector is
/// taken as given: no eigenstate property is assumed or checked.
///
/// The cost is `D · N² · m²` ladder applications for `D` determinants, each
/// followed by a binary search of the determinant list.
///
/// # Errors
/// Returns [`QError::InvalidInput`] when the determinant list is not the
/// complete ascending list of `sector` over `orbitals`, or the amplitudes are
/// not finite and normalised to `1e-10`; propagates the sector refusals of
/// [`casci::dimension`], and cancellation.
pub fn two_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &casci::Reference,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let d = casci::dimension(orbitals, sector)?;
    let states = &reference.determinants;
    let c = &reference.coefficients;
    if states.len() != d || c.len() != d {
        return Err(invalid(
            "the wavefunction does not have the complete sector shape",
        ));
    }
    let electrons = sector.alpha + sector.beta;
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    let ordered = states.windows(2).all(|pair| pair[0] < pair[1]);
    let in_sector = states.iter().all(|&state| {
        state.count_ones() as usize == electrons
            && (state & alpha_mask).count_ones() as usize == sector.alpha
            && (orbitals == 32 || state >> (2 * orbitals) == 0)
    });
    if !ordered || !in_sector {
        return Err(invalid(
            "the determinant list is not the ascending list of the declared sector",
        ));
    }
    let mut norm = 0.0;
    for &x in c {
        if !x.is_finite() {
            return Err(invalid("amplitudes must be finite"));
        }
        norm += x * x;
    }
    if (norm - 1.0).abs() > 1e-10 {
        return Err(invalid(
            "amplitudes must have unit squared norm within 1e-10",
        ));
    }

    let m = orbitals;
    let mut gamma = vec![0.0; m * m * m * m];
    for (column, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        let weight = c[column];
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
                        let row = states.binary_search(&out).map_err(|_| QError::Numeric {
                            operation: "casscf/density".into(),
                            message: "a two-body operator left the declared sector".into(),
                        })?;
                        gamma[((p / 2 * m + q / 2) * m + r / 2) * m + s / 2] +=
                            c[row] * weight * sign_q * sign_s * sign_r * sign_p;
                    }
                }
            }
        }
    }
    Ok(gamma)
}

/// [`two_particle_density`] by the contraction `solver` names: the ladder
/// contraction above, or the string tables of [`casci::direct`] — the same
/// tensor in the same convention, to rounding — at a cost of the excitations
/// of each determinant squared and no search.
///
/// # Errors
/// As [`two_particle_density`]; on the direct route
/// [`QError::MemoryExceeded`] when
/// [`casci::direct::density_workspace_bytes`] does not fit the budget.
pub fn two_particle_density_with(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &casci::Reference,
    solver: casci::Solver,
) -> Result<Vec<f64>> {
    if solver.is_direct(orbitals, sector)? {
        casci::direct::two_particle_density(ctx, orbitals, sector, reference)
    } else {
        two_particle_density(ctx, orbitals, sector, reference)
    }
}

/// One- and two-particle densities over the occupied orbitals — `core` doubly
/// occupied ones followed by the active ones — of a wavefunction that is a
/// closed core times an active state.
pub(super) struct Occupied {
    /// Occupied orbital count, `core + active`.
    pub n: usize,
    /// `D[p,q]`, flat `n²`.
    pub one: Vec<f64>,
    /// `d[p,q,r,s]`, flat `n⁴`, same convention as [`two_particle_density`].
    pub two: Vec<f64>,
}

impl Occupied {
    /// Extend the active densities over `core` doubly occupied orbitals.
    ///
    /// With `i, j` core and `t, u` active: `D_ij = 2δ_ij`;
    /// `d_ijkl = 4δ_ij δ_kl − 2δ_il δ_jk`; `d_ijtu = d_tuij = 2δ_ij D_tu`;
    /// `d_ituj = d_tiju = −δ_ij D_tu`; every element with an odd number of
    /// core indices, or with the two core indices on one electron's creation
    /// and the other's annihilation in any other pattern, vanishes.
    pub(super) fn assemble(core: usize, active_one: &Matrix<f64>, active_two: &[f64]) -> Self {
        let m = active_one.rows();
        let n = core + m;
        let mut one = vec![0.0; n * n];
        let mut two = vec![0.0; n * n * n * n];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
        for i in 0..core {
            one[i * n + i] = 2.0;
            for k in 0..core {
                two[at(i, i, k, k)] += 4.0;
                two[at(i, k, k, i)] -= 2.0;
            }
        }
        for t in 0..m {
            for u in 0..m {
                let density = active_one.get(t, u);
                let (tt, uu) = (core + t, core + u);
                one[tt * n + uu] = density;
                for i in 0..core {
                    two[at(i, i, tt, uu)] = 2.0 * density;
                    two[at(tt, uu, i, i)] = 2.0 * density;
                    two[at(i, tt, uu, i)] = -density;
                    two[at(tt, i, i, uu)] = -density;
                }
                for v in 0..m {
                    for w in 0..m {
                        two[at(tt, uu, core + v, core + w)] =
                            active_two[((t * m + u) * m + v) * m + w];
                    }
                }
            }
        }
        Self { n, one, two }
    }

    /// The change of [`Occupied::assemble`] when the active densities change
    /// by `active_one` and `active_two`: the same extension over the core
    /// without the closed core's own densities, which do not change. The
    /// extension is linear in the active densities beside that constant
    /// part, so this is its linear part exactly.
    pub(super) fn response(core: usize, active_one: &Matrix<f64>, active_two: &[f64]) -> Self {
        let mut out = Self::assemble(core, active_one, active_two);
        let n = out.n;
        for i in 0..core {
            for j in 0..core {
                out.one[i * n + j] = 0.0;
                for k in 0..core {
                    for l in 0..core {
                        out.two[((i * n + j) * n + k) * n + l] = 0.0;
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::active::ActiveHamiltonian;

    /// Deterministic pseudo-random numbers in `(−1, 1)`.
    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// A random Hamiltonian with the real symmetries `casci` requires.
    fn random_hamiltonian(m: usize, seed: u64) -> ActiveHamiltonian {
        let mut next = stream(seed);
        let mut one_body = Matrix::square(m);
        for p in 0..m {
            for q in 0..=p {
                let value = next();
                one_body.set(p, q, value);
                one_body.set(q, p, value);
            }
        }
        let mut two_body = vec![0.0; m.pow(4)];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        for p in 0..m {
            for q in 0..=p {
                for r in 0..m {
                    for s in 0..=r {
                        if (p, q) < (r, s) {
                            continue;
                        }
                        let value = 0.3 * next();
                        for (a, b, c, e) in [
                            (p, q, r, s),
                            (q, p, r, s),
                            (p, q, s, r),
                            (q, p, s, r),
                            (r, s, p, q),
                            (s, r, p, q),
                            (r, s, q, p),
                            (s, r, q, p),
                        ] {
                            two_body[at(a, b, c, e)] = value;
                        }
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

    #[test]
    fn density_reproduces_the_eigenvalue_and_the_one_particle_trace() {
        let ctx = Ctx::new();
        for (m, sector, seed) in [
            (4, Sector { alpha: 2, beta: 2 }, 7),
            (4, Sector { alpha: 3, beta: 1 }, 11),
            (5, Sector { alpha: 2, beta: 1 }, 13),
        ] {
            let h = random_hamiltonian(m, seed);
            let state = casci::run(&ctx, &h, sector).unwrap();
            let gamma = two_particle_density(&ctx, m, sector, &state).unwrap();
            let one = casci::one_particle_density(&ctx, m, sector, &state).unwrap();
            let density = one.alpha.axpy(1.0, &one.beta).unwrap();
            let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;

            // The energy functional of the density is the eigenvalue casci
            // found by diagonalising a matrix this module never sees.
            let mut energy = 0.0;
            for p in 0..m {
                for q in 0..m {
                    energy += h.one_body.get(p, q) * density.get(p, q);
                    for r in 0..m {
                        for s in 0..m {
                            energy += 0.5 * h.two_body[at(p, q, r, s)] * gamma[at(p, q, r, s)];
                        }
                    }
                }
            }
            assert!((energy - state.active_energy).abs() < 1e-11, "{energy}");

            let electrons = (sector.alpha + sector.beta) as f64;
            for p in 0..m {
                for q in 0..m {
                    let mut trace = 0.0;
                    for r in 0..m {
                        trace += gamma[at(p, q, r, r)];
                        for s in 0..m {
                            let value = gamma[at(p, q, r, s)];
                            assert!((value - gamma[at(r, s, p, q)]).abs() < 1e-12);
                            assert!((value - gamma[at(q, p, s, r)]).abs() < 1e-12);
                        }
                    }
                    assert!((trace - (electrons - 1.0) * density.get(p, q)).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn a_closed_shell_determinant_has_the_closed_form_density() {
        // Two doubly occupied orbitals as an "active" determinant must give
        // exactly the core formulas `assemble` writes for a core of two.
        let ctx = Ctx::new();
        let sector = Sector { alpha: 2, beta: 2 };
        let state = casci::Reference {
            active_energy: 0.0,
            energy: 0.0,
            determinants: vec![0b1111],
            coefficients: vec![1.0],
            residual_norm: 0.0,
            norm_error: 0.0,
        };
        let gamma = two_particle_density(&ctx, 2, sector, &state).unwrap();
        let none = Matrix::square(0);
        let core = Occupied::assemble(2, &none, &[]);
        assert_eq!(core.n, 2);
        for (computed, closed) in gamma.iter().zip(&core.two) {
            assert!((computed - closed).abs() < 1e-15);
        }
        assert_eq!(core.one, vec![2.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn malformed_wavefunctions_are_refused() {
        let ctx = Ctx::new();
        let sector = Sector { alpha: 1, beta: 1 };
        let h = random_hamiltonian(2, 3);
        let good = casci::run(&ctx, &h, sector).unwrap();
        let mut short = good.clone();
        short.coefficients.pop();
        let mut scaled = good.clone();
        scaled.coefficients[0] += 0.5;
        let mut reordered = good.clone();
        reordered.determinants.swap(0, 1);
        let mut poisoned = good;
        poisoned.coefficients[1] = f64::NAN;
        for bad in [short, scaled, reordered, poisoned] {
            let error = two_particle_density(&ctx, 2, sector, &bad).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
    }
}
