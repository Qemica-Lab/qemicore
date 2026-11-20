//! The dipole estimate of a distant pair's semicanonical MP2 energy.
//!
//! For two localised orbitals far apart compared with their extent, the
//! exchange integral `(ia|jb)` is the interaction of two charge
//! distributions `ρ_ia = φ_i φ_a` and `ρ_jb`, centred at the orbital centroids
//! `r_i` and `r_j`. Orthogonality makes each distribution's charge zero, so
//! the multipole expansion starts at the dipole–dipole term:
//!
//! ```text
//! (ia|jb) ≈ [ μ_ia·μ_jb − 3 (μ_ia·R̂)(μ_jb·R̂) ] / R³,   μ_ia = ⟨i|r|a⟩,   R = r_i − r_j ,
//! ```
//!
//! with `μ_ia` independent of the origin because `⟨i|a⟩ = 0`. Leaving out the
//! exchange-type integral `(ib|ja)`, which decays exponentially with `R`, the
//! semicanonical pair energy `Σ_ab [2(ia|jb) − (ib|ja)] T_ab` of both orderings
//! becomes
//!
//! ```text
//! E_ij ≈ −4 Σ_{a∈[i]} Σ_{b∈[j]} (ia|jb)² / (ε_a + ε_b − f_ii − f_jj)
//! ```
//!
//! with `a` over the semicanonical basis of `i`'s domain and `b` over `j`'s.
//! The estimate decays as `R⁻⁶`, as the exact pair energy does, and its
//! ratio to the exact semicanonical energy tends to one as the pair
//! separates — which is tested, not assumed. Using a dipole estimate to
//! decide which pairs need no amplitudes at all is the device of Riplinger
//! and Neese; the formula is written out here from the expansion.
//!
//! Only a pair whose orbital domains share no atom is ever estimated: for
//! overlapping or adjacent orbitals the expansion does not hold, and such a
//! pair is always treated with amplitudes or at least its exact
//! semicanonical energy.

use qemicore_tensor::dense::Matrix;

use super::integrals::Integrals;
use super::linear::{Flops, product};
use super::paos::DomainBasis;

/// Dipole integrals between the correlated occupied orbitals and the PAOs,
/// and the orbitals' centroids.
pub(super) struct Dipoles {
    /// `⟨k|r_c|μ̃⟩`, `[c][k][μ]`.
    to_pao: [Vec<f64>; 3],
    /// `⟨k|r|k⟩`.
    pub(super) centroids: Vec<[f64; 3]>,
}

impl Dipoles {
    /// `⟨k|r|μ̃⟩ = Σ_a ⟨k|r|a⟩ X_aμ` from the atomic-orbital dipole integrals
    /// and the localised orbitals; `first` is the coefficient column of the
    /// first correlated occupied orbital and `virtuals` that of the first
    /// virtual one.
    pub(super) fn new(
        ints: &Integrals,
        coefficients: &Matrix<f64>,
        dipole: [&Matrix<f64>; 3],
        (first, virtuals): (usize, usize),
        flops: &mut Flops,
    ) -> Self {
        let (o, v, nbf) = (ints.o, ints.v, ints.paos);
        let mut centroids = vec![[0.0; 3]; o];
        let to_pao = std::array::from_fn(|c| {
            let d = dipole[c];
            // (D C_k)_ν for each correlated occupied k.
            let mut dc = vec![0.0; o * nbf];
            for k in 0..o {
                let column = coefficients.column(first + k);
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for (mu, x) in column.iter().enumerate() {
                        acc += d.get(nu, mu) * x;
                    }
                    dc[k * nbf + nu] = acc;
                }
                let mut centroid = 0.0;
                for (x, y) in column.iter().zip(&dc[k * nbf..(k + 1) * nbf]) {
                    centroid += x * y;
                }
                centroids[k][c] = centroid;
            }
            flops.add(o * nbf * nbf);
            // ⟨k|r|a⟩ = C_aᵀ D C_k, then × X.
            let mut ka = vec![0.0; o * v];
            for a in 0..v {
                let column = coefficients.column(virtuals + a);
                for k in 0..o {
                    let mut acc = 0.0;
                    for (x, y) in column.iter().zip(&dc[k * nbf..(k + 1) * nbf]) {
                        acc += x * y;
                    }
                    ka[k * v + a] = acc;
                }
            }
            flops.add(o * v * nbf);
            product(&ka, &ints.x, (o, v, nbf), flops)
        });
        Self { to_pao, centroids }
    }

    /// The transition dipoles `μ_ia` of orbital `i` with the vectors of its
    /// domain basis, `[a][c]`.
    pub(super) fn transition(
        &self,
        i: usize,
        basis: &DomainBasis,
        flops: &mut Flops,
    ) -> Vec<[f64; 3]> {
        let nbf = self.to_pao[0].len() / self.centroids.len().max(1);
        let mut out = vec![[0.0; 3]; basis.rank];
        for (c, to_pao) in self.to_pao.iter().enumerate() {
            let row = &to_pao[i * nbf..(i + 1) * nbf];
            for (r, &mu) in basis.functions.iter().enumerate() {
                let x = row[mu];
                for (a, slot) in out.iter_mut().enumerate() {
                    slot[c] += x * basis.y[r * basis.rank + a];
                }
            }
        }
        flops.add(3 * basis.functions.len() * basis.rank);
        out
    }
}

/// The dipole estimate of the semicanonical pair energy of `i` and `j`, both
/// orderings, from their transition dipoles and domain energies.
pub(super) fn estimate(
    (mu_i, eps_i, f_ii, r_i): (&[[f64; 3]], &[f64], f64, [f64; 3]),
    (mu_j, eps_j, f_jj, r_j): (&[[f64; 3]], &[f64], f64, [f64; 3]),
    flops: &mut Flops,
) -> f64 {
    let r = [r_i[0] - r_j[0], r_i[1] - r_j[1], r_i[2] - r_j[2]];
    let distance = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let unit = [r[0] / distance, r[1] / distance, r[2] / distance];
    let cube = distance.powi(3);
    let along = |m: &[f64; 3]| m[0] * unit[0] + m[1] * unit[1] + m[2] * unit[2];
    let mut total = 0.0;
    for (ma, ea) in mu_i.iter().zip(eps_i) {
        let pa = along(ma);
        for (mb, eb) in mu_j.iter().zip(eps_j) {
            let k = (ma[0] * mb[0] + ma[1] * mb[1] + ma[2] * mb[2] - 3.0 * pa * along(mb)) / cube;
            total -= 4.0 * k * k / (ea + eb - f_ii - f_jj);
        }
    }
    flops.add(8 * mu_i.len() * mu_j.len());
    total
}
