//! The spin–orbit part of a fully relativistic nonlocal pseudopotential,
//! acting on two-component spinors.
//!
//! # The operator
//!
//! A fully relativistic norm-conserving pseudopotential couples projectors of
//! one angular momentum `l` and one total angular momentum `j = l ± ½` through
//! the projector `P_{lj}` on that `j` inside `l ⊗ ½` (Dal Corso and Mosca
//! Conte's spin-angle functions summed over `m_j`). [`crate::species`] splits
//! it as `P_{lj} = w_j + s_j L·σ`; the spin-independent part goes into the
//! ordinary coupling of [`KBlock`], applied to each spin component alike, and
//! this module holds the rest:
//!
//! `V_SO = Σ_a Σ_{ij} Σ_{mm'} |β_i Y_lm⟩ s_j D_ij (L·σ)_{mm'} ⟨β_j Y_lm'|`.
//!
//! On real harmonics `L_a = −i A_a` with `A_a` real and antisymmetric,
//! `(A_a)_{mm'} = ∫ Y_lm (r × ∇ Y_lm')_a dΩ`, evaluated by a product
//! Gauss–Legendre × uniform-azimuth rule that is exact for these polynomial
//! integrands ([`angular_momentum`]). Writing `V_SO = Σ_a K_a σ_a`, the image
//! of a spinor `(u, d)` is `(K_z u + (K_x − i K_y) d, (K_x + i K_y) u − K_z d)`.
//! It is Hermitian because `A_a` is antisymmetric and `D` symmetric.
//!
//! The couplings depend on the atoms and their species only, not on the k
//! point: the projector columns of every [`KBlock`] built from the same
//! species and sites come in the same order (site, radial channel, `m`), and
//! [`SpinOrbit`] indexes them.
//!
//! # What is not here
//!
//! Ultrasoft or PAW spin–orbit data (the augmentation charges need the same
//! spin-angle coefficients), projectors above `l = 2`, and spin–orbit
//! coupling for anything but [`crate::noncollinear`] (whose forces, stress
//! and bands take it through [`crate::noncollinear::spinor`]): the collinear
//! cycle, its derivatives and linear response see the `j`-averaged operator
//! only.

use qemicore_tensor::complex::Complex;

use crate::{
    hamiltonian::KBlock,
    species::{Species, solid_harmonics},
    system::Site,
};

/// Gauss–Legendre nodes and weights on `[−1, 1]`, three points: exact to
/// degree five in `cos θ`.
const LEGENDRE: [(f64, f64); 3] = [
    (-0.774_596_669_241_483_4, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (0.774_596_669_241_483_4, 5.0 / 9.0),
];

/// Azimuthal points of the angular rule: exact for trigonometric degree up
/// to seven.
const AZIMUTHS: usize = 8;

/// `A_x, A_y, A_z` for angular momentum `l ≤ 2`, row-major `(2l+1)²`, in the
/// real-harmonic order of [`solid_harmonics`]: `L_a = −i A_a`.
#[must_use]
pub fn angular_momentum(l: usize) -> [Vec<f64>; 3] {
    let size = 2 * l + 1;
    let mut out = [
        vec![0.0; size * size],
        vec![0.0; size * size],
        vec![0.0; size * size],
    ];
    #[allow(clippy::cast_precision_loss)] // A small fixed count.
    let step = std::f64::consts::TAU / AZIMUTHS as f64;
    for &(z, weight) in &LEGENDRE {
        let ring = (1.0 - z * z).sqrt();
        for k in 0..AZIMUTHS {
            #[allow(clippy::cast_precision_loss)] // A small fixed count.
            let (s, c) = (step * k as f64).sin_cos();
            let point = [ring * c, ring * s, z];
            let w = weight * step;
            let values = solid_harmonics(l, point);
            let [x, y, z] = point;
            for (m, (value, _)) in values.iter().enumerate() {
                for (n, (_, g)) in values.iter().enumerate() {
                    let turn = [
                        y * g[2] - z * g[1],
                        z * g[0] - x * g[2],
                        x * g[1] - y * g[0],
                    ];
                    for (axis, matrix) in out.iter_mut().enumerate() {
                        matrix[m * size + n] += w * value * turn[axis];
                    }
                }
            }
        }
    }
    out
}

/// The spin–orbit couplings of every projector column: for column `p`, the
/// `(q, a)` pairs with `⟨p|K_b|q⟩ = −i a_b`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinOrbit {
    rows: Vec<Vec<(usize, [f64; 3])>>,
}

impl SpinOrbit {
    /// The couplings of `sites` with their `species`, in the column order of
    /// [`KBlock::new`]. Scalar-relativistic species contribute none.
    #[must_use]
    pub fn new(species: &[Species], sites: &[Site]) -> Self {
        let tables: [[Vec<f64>; 3]; 3] = std::array::from_fn(angular_momentum);
        let mut rows = Vec::new();
        for site in sites {
            let kind = &species[site.species];
            let first = rows.len();
            let mut starts = Vec::with_capacity(kind.projectors().len());
            let mut offset = first;
            for p in kind.projectors() {
                starts.push(offset);
                offset += 2 * p.l + 1;
            }
            for (channel, projector) in kind.projectors().iter().enumerate() {
                let l = projector.l;
                let size = 2 * l + 1;
                for m in 0..size {
                    let mut row = Vec::new();
                    for (other, partner) in kind.projectors().iter().enumerate() {
                        let s = kind.spin_orbit_coupling(channel, other);
                        if s == 0.0 || partner.l != l || l > 2 {
                            continue;
                        }
                        for n in 0..size {
                            let a: [f64; 3] =
                                std::array::from_fn(|axis| s * tables[l][axis][m * size + n]);
                            if a.iter().any(|x| x.abs() > 1e-14) {
                                row.push((starts[other] + n, a));
                            }
                        }
                    }
                    rows.push(row);
                }
            }
        }
        Self { rows }
    }

    /// Whether no column couples: every species is scalar-relativistic.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.iter().all(Vec::is_empty)
    }

    /// Number of projector columns the couplings index.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.rows.len()
    }

    /// The `(q, a)` pairs of column `p`.
    #[must_use]
    pub fn row(&self, p: usize) -> &[(usize, [f64; 3])] {
        &self.rows[p]
    }

    /// The coefficients `(w↑, w↓)` with which every projector column enters
    /// `V_SO (u, d)`, from the projections `⟨q|u⟩` and `⟨q|d⟩`.
    pub(crate) fn weights(&self, up: &[Complex], down: &[Complex]) -> Vec<[Complex; 2]> {
        self.rows
            .iter()
            .map(|row| {
                let mut w = [Complex::ZERO; 2];
                for &(q, [ax, ay, az]) in row {
                    let (u, d) = (up[q], down[q]);
                    // −i a_z u − (i a_x + a_y) d  and  (a_y − i a_x) u + i a_z d.
                    w[0] += Complex::new(0.0, -az) * u + Complex::new(-ay, -ax) * d;
                    w[1] += Complex::new(ay, -ax) * u + Complex::new(0.0, az) * d;
                }
                w
            })
            .collect()
    }

    /// `⟨ψ|V_SO|ψ⟩` from the projections of the two components.
    #[must_use]
    pub fn energy(&self, up: &[Complex], down: &[Complex]) -> f64 {
        let mut total = 0.0;
        for (p, w) in self.weights(up, down).iter().enumerate() {
            total += (up[p].conj() * w[0] + down[p].conj() * w[1]).re;
        }
        total
    }

    /// `M_{pσ,qσ'}` of the spin block `(σ, σ')` (0 up, 1 down) for one pair.
    pub(crate) fn element(a: [f64; 3], from: usize, to: usize) -> Complex {
        let [ax, ay, az] = a;
        match (from, to) {
            (0, 0) => Complex::new(0.0, -az),
            (0, _) => Complex::new(-ay, -ax),
            (_, 0) => Complex::new(ay, -ax),
            _ => Complex::new(0.0, az),
        }
    }

    /// Whether the couplings index the projector columns of `block`.
    pub(crate) fn matches(&self, block: &KBlock) -> bool {
        self.rows.len() == block.projectors().len()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop, reason = "small fixed matrices")]
    use super::*;

    /// `L·σ` on `l ⊗ ½` as a dense `2(2l+1)` matrix, spin-major.
    fn l_dot_sigma(l: usize) -> Vec<Vec<Complex>> {
        let [ax, ay, az] = angular_momentum(l);
        let size = 2 * l + 1;
        let mut m = vec![vec![Complex::ZERO; 2 * size]; 2 * size];
        for i in 0..size {
            for j in 0..size {
                let a = [ax[i * size + j], ay[i * size + j], az[i * size + j]];
                for from in 0..2 {
                    for to in 0..2 {
                        m[from * size + i][to * size + j] = SpinOrbit::element(a, from, to);
                    }
                }
            }
        }
        m
    }

    #[test]
    fn real_harmonic_angular_momentum_obeys_its_algebra() {
        for l in 0..=2 {
            let size = 2 * l + 1;
            let [ax, ay, az] = angular_momentum(l);
            let product = |a: &[f64], b: &[f64], i: usize, j: usize| {
                (0..size)
                    .map(|k| a[i * size + k] * b[k * size + j])
                    .sum::<f64>()
            };
            #[allow(clippy::cast_precision_loss)] // l ≤ 2.
            let casimir = (l * (l + 1)) as f64;
            for i in 0..size {
                for j in 0..size {
                    for a in [&ax, &ay, &az] {
                        assert!((a[i * size + j] + a[j * size + i]).abs() < 1e-13);
                    }
                    // [L_x, L_y] = i L_z with L = −iA is [A_x, A_y] = −A_z.
                    let commutator = product(&ax, &ay, i, j) - product(&ay, &ax, i, j);
                    assert!((commutator + az[i * size + j]).abs() < 1e-13, "l={l}");
                    // L² = l(l+1).
                    let square: f64 = [&ax, &ay, &az].iter().map(|a| product(a, a, i, j)).sum();
                    let expected = if i == j { -casimir } else { 0.0 };
                    assert!((square - expected).abs() < 1e-13, "l={l}");
                }
            }
        }
    }

    #[test]
    fn l_dot_sigma_has_eigenvalues_l_and_minus_l_plus_one() {
        // (L·σ)² = L² − L·σ, so every eigenvalue solves λ² + λ = l(l+1):
        // λ = l on j = l + ½ and −(l+1) on j = l − ½; the trace fixes the
        // multiplicities 2l+2 and 2l.
        for l in 0..=2 {
            let m = l_dot_sigma(l);
            let n = m.len();
            #[allow(clippy::cast_precision_loss)] // l ≤ 2.
            let casimir = (l * (l + 1)) as f64;
            let mut trace = Complex::ZERO;
            for i in 0..n {
                trace += m[i][i];
                for j in 0..n {
                    let mut square = Complex::ZERO;
                    for k in 0..n {
                        square += m[i][k] * m[k][j];
                    }
                    let identity = if i == j { casimir } else { 0.0 };
                    let residual = square - Complex::real(identity) + m[i][j];
                    assert!(residual.norm_sqr() < 1e-26, "l={l}");
                    assert!((m[i][j] - m[j][i].conj()).norm_sqr() < 1e-26);
                }
            }
            assert!(trace.norm_sqr() < 1e-26);
        }
    }
}
