//! Analytic model crystals for the `cell_*` integration tests.
//!
//! Two energy surfaces, each with forces and stress written out, plus the
//! small linear algebra the tests need. Nothing here calls the code under
//! test; `cell_gradient.rs` differences both models against their own
//! derivatives before anything else relies on them.
//!
//! # The Lennard-Jones crystal
//!
//! `E = ½ Σ_a Σ_b Σ_R' φ(|r_b − r_a + R|)` over all lattice vectors `R`, the
//! prime excluding a pair with itself, with
//!
//! ```text
//! φ(r) = 4ε[(σ/r)¹² − (σ/r)⁶] · s(r)
//! s(r) = 1                          r ≤ r_on
//!      = 1 − 10x³ + 15x⁴ − 6x⁵      x = (r − r_on)/(r_cut − r_on)
//!      = 0                          r ≥ r_cut
//! ```
//!
//! so `φ` is twice continuously differentiable everywhere. `ε = 0.01` Hartree,
//! `σ = 5` Bohr, `r_on = 2σ`, `r_cut = 2.5σ`.
//!
//! # The metric model
//!
//! An energy of the cell metric `G = A Aᵀ` and of the fractional separation
//! `t = s₁ − s₀` of the first two atoms, harmonic in the logarithmic strains
//! `x_i = ln(|a_i| / l_i)`, in the cosines between lattice vectors and in `t`:
//!
//! ```text
//! E = ½ Σ_i k_i x_i² + ½ k_θ Σ_p (c_p − c⁰_p)² + ½ Σ_k κ_k w_k²
//!   + ½ κ_ref Σ_i (ln|a_i| − ln|ref_i|)²
//! w_k = t_k − t⁰_k − Σ_i Γ_ki x_i
//! ```
//!
//! Its minimum is `x = 0`, `c = c⁰`, `t = t⁰` whatever the coupling `Γ`. The
//! last term depends on a reference lattice and vanishes, with its first
//! derivative, when the lattice is the reference.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "each test target uses part of this module; small fixed tables are indexed"
)]

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{Request, Sample};

pub(crate) type Mat3 = [[f64; 3]; 3];

/// Well depth, Hartree.
pub(crate) const EPSILON: f64 = 0.01;
/// Length parameter, Bohr.
pub(crate) const SIGMA: f64 = 5.0;
const R_ON: f64 = 2.0 * SIGMA;
const R_CUT: f64 = 2.5 * SIGMA;

/// The switched pair potential.
pub(crate) fn pair(r: f64) -> f64 {
    if r >= R_CUT {
        return 0.0;
    }
    let s6 = (SIGMA / r).powi(6);
    4.0 * EPSILON * (s6 * s6 - s6) * switch(r).0
}

/// Its derivative with respect to `r`.
pub(crate) fn pair_slope(r: f64) -> f64 {
    if r >= R_CUT {
        return 0.0;
    }
    let s6 = (SIGMA / r).powi(6);
    let bare = 4.0 * EPSILON * (s6 * s6 - s6);
    let bare_slope = 4.0 * EPSILON * (-12.0 * s6 * s6 + 6.0 * s6) / r;
    let (s, slope) = switch(r);
    bare_slope * s + bare * slope
}

/// The switching function and its derivative.
fn switch(r: f64) -> (f64, f64) {
    if r <= R_ON {
        return (1.0, 0.0);
    }
    let width = R_CUT - R_ON;
    let x = (r - R_ON) / width;
    (
        1.0 - 10.0 * x.powi(3) + 15.0 * x.powi(4) - 6.0 * x.powi(5),
        (-30.0 * x.powi(2) + 60.0 * x.powi(3) - 30.0 * x.powi(4)) / width,
    )
}

/// Energy, forces and stress of the Lennard-Jones crystal by an explicit sum
/// over pairs and images.
pub(crate) fn lennard_jones(lattice: &Mat3, fractional: &[[f64; 3]]) -> Sample {
    let volume = det(lattice);
    let mut images = [0_i32; 3];
    for i in 0..3 {
        let normal = cross(lattice[(i + 1) % 3], lattice[(i + 2) % 3]);
        let height = volume.abs() / norm(normal);
        // One more than the cutoff needs, because the separations below are
        // wrapped only to the nearest image along each lattice vector.
        images[i] = (R_CUT / height).ceil() as i32 + 1;
    }
    let mut energy = 0.0;
    let mut forces = vec![[0.0; 3]; fractional.len()];
    let mut virial = [[0.0; 3]; 3];
    for (a, first) in fractional.iter().enumerate() {
        for second in fractional {
            let wrapped = [0, 1, 2].map(|i| {
                let d = second[i] - first[i];
                d - d.round()
            });
            for n0 in -images[0]..=images[0] {
                for n1 in -images[1]..=images[1] {
                    for n2 in -images[2]..=images[2] {
                        let s = [
                            wrapped[0] + f64::from(n0),
                            wrapped[1] + f64::from(n1),
                            wrapped[2] + f64::from(n2),
                        ];
                        let v = rows_times(lattice, s);
                        let r = norm(v);
                        if !(1e-9..R_CUT).contains(&r) {
                            continue;
                        }
                        energy += 0.5 * pair(r);
                        let slope = pair_slope(r);
                        for i in 0..3 {
                            forces[a][i] += slope * v[i] / r;
                            for j in 0..3 {
                                virial[i][j] += 0.5 * slope * v[i] * v[j] / r;
                            }
                        }
                    }
                }
            }
        }
    }
    Sample {
        energy,
        forces,
        stress: virial.map(|row| row.map(|x| x / volume)),
        fixed_reference: false,
    }
}

/// The Lennard-Jones crystal as a closure for the driver.
#[allow(clippy::unnecessary_wraps, reason = "the signature the driver calls")]
pub(crate) fn lennard_jones_closure(_: &Ctx, request: &Request<'_>) -> Result<Sample> {
    Ok(lennard_jones(&request.lattice, request.fractional))
}

/// Energy per atom of the perfect fcc crystal with nearest-neighbour distance
/// `d`, and its derivative with respect to `d`, summed over the Bravais
/// lattice generated by the primitive vectors. Shares only `pair` and
/// `pair_slope` with [`lennard_jones`].
pub(crate) fn fcc_energy_per_atom(d: f64) -> (f64, f64) {
    let h = d / std::f64::consts::SQRT_2;
    let primitive = [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]];
    let (mut energy, mut slope) = (0.0, 0.0);
    for n0 in -5_i32..=5 {
        for n1 in -5_i32..=5 {
            for n2 in -5_i32..=5 {
                if (n0, n1, n2) == (0, 0, 0) {
                    continue;
                }
                let v = rows_times(&primitive, [f64::from(n0), f64::from(n1), f64::from(n2)]);
                let r = norm(v);
                energy += 0.5 * pair(r);
                // Every distance scales with d.
                slope += 0.5 * pair_slope(r) * r / d;
            }
        }
    }
    (energy, slope)
}

/// The root of a decreasing-then-increasing function's derivative by
/// bisection: `slope(lo) < 0 < slope(hi)`.
pub(crate) fn bisect(mut lo: f64, mut hi: f64, slope: impl Fn(f64) -> f64) -> f64 {
    assert!(slope(lo) < 0.0 && slope(hi) > 0.0, "root is not bracketed");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if slope(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The conventional cubic cell of fcc with nearest-neighbour distance `d`.
pub(crate) fn fcc_conventional(d: f64) -> (Mat3, Vec<[f64; 3]>) {
    let a = d * std::f64::consts::SQRT_2;
    (
        [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
    )
}

/// The coupling of the metric model to the fractional separation of atoms 0
/// and 1.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Internal {
    /// `t⁰`.
    pub(crate) target: [f64; 3],
    /// `κ_k`, Hartree.
    pub(crate) stiffness: [f64; 3],
    /// `Γ_ki`: the shift of the equilibrium of `t_k` per unit of `x_i`.
    pub(crate) coupling: Mat3,
}

/// The metric model; see the module documentation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MetricModel {
    /// Equilibrium lengths `l_i`, Bohr.
    pub(crate) lengths: [f64; 3],
    /// `k_i`, Hartree.
    pub(crate) stiffness: [f64; 3],
    /// Equilibrium cosines for the pairs `(b,c)`, `(a,c)`, `(a,b)`.
    pub(crate) cosines: [f64; 3],
    /// `k_θ`, Hartree.
    pub(crate) angle_stiffness: f64,
    /// The internal coordinate, when the model has one.
    pub(crate) internal: Option<Internal>,
    /// `κ_ref`, Hartree; zero for a model with no reference dependence.
    pub(crate) reference_stiffness: f64,
}

const ANGLE_PAIRS: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];

impl MetricModel {
    /// The logarithmic strains `x_i` of a lattice.
    pub(crate) fn strains(&self, lattice: &Mat3) -> [f64; 3] {
        [0, 1, 2].map(|i| (norm(lattice[i]) / self.lengths[i]).ln())
    }

    fn offsets(&self, lattice: &Mat3, fractional: &[[f64; 3]]) -> Option<[f64; 3]> {
        let internal = self.internal?;
        let x = self.strains(lattice);
        Some([0, 1, 2].map(|k| {
            let shift: f64 = (0..3).map(|i| internal.coupling[k][i] * x[i]).sum();
            fractional[1][k] - fractional[0][k] - internal.target[k] - shift
        }))
    }

    /// The energy alone.
    pub(crate) fn energy(&self, lattice: &Mat3, fractional: &[[f64; 3]], reference: &Mat3) -> f64 {
        let x = self.strains(lattice);
        let mut energy: f64 = (0..3).map(|i| 0.5 * self.stiffness[i] * x[i] * x[i]).sum();
        for (p, (i, j)) in ANGLE_PAIRS.iter().enumerate() {
            let cosine = dot(lattice[*i], lattice[*j]) / (norm(lattice[*i]) * norm(lattice[*j]));
            energy += 0.5 * self.angle_stiffness * (cosine - self.cosines[p]).powi(2);
        }
        if let (Some(internal), Some(w)) = (self.internal, self.offsets(lattice, fractional)) {
            energy += (0..3)
                .map(|k| 0.5 * internal.stiffness[k] * w[k] * w[k])
                .sum::<f64>();
        }
        for i in 0..3 {
            let y = (norm(lattice[i]) / norm(reference[i])).ln();
            energy += 0.5 * self.reference_stiffness * y * y;
        }
        energy
    }

    /// Energy, forces and stress.
    pub(crate) fn sample(
        &self,
        lattice: &Mat3,
        fractional: &[[f64; 3]],
        reference: &Mat3,
    ) -> Sample {
        let metric = [0, 1, 2].map(|i| [0, 1, 2].map(|j| dot(lattice[i], lattice[j])));
        let x = self.strains(lattice);
        let offsets = self.offsets(lattice, fractional);
        // D = ∂E/∂G as a symmetric matrix: an off-diagonal derivative is
        // split between the two equal entries.
        let mut d = [[0.0; 3]; 3];
        for i in 0..3 {
            let mut slope = self.stiffness[i] * x[i];
            if let (Some(internal), Some(w)) = (self.internal, offsets) {
                slope -= (0..3)
                    .map(|k| internal.stiffness[k] * w[k] * internal.coupling[k][i])
                    .sum::<f64>();
            }
            slope += self.reference_stiffness * (norm(lattice[i]) / norm(reference[i])).ln();
            // x_i = ½ ln G_ii − ln l_i.
            d[i][i] += slope / (2.0 * metric[i][i]);
        }
        for (p, (i, j)) in ANGLE_PAIRS.iter().enumerate() {
            let (i, j) = (*i, *j);
            let root = (metric[i][i] * metric[j][j]).sqrt();
            let cosine = metric[i][j] / root;
            let slope = self.angle_stiffness * (cosine - self.cosines[p]);
            d[i][j] += 0.5 * slope / root;
            d[j][i] += 0.5 * slope / root;
            d[i][i] -= 0.5 * slope * cosine / metric[i][i];
            d[j][j] -= 0.5 * slope * cosine / metric[j][j];
        }
        // dG = A (η + ηᵀ) Aᵀ, so Ω σ = 2 Aᵀ D A.
        let volume = det(lattice);
        let stress = product(&product(&transpose(lattice), &d), lattice)
            .map(|row| row.map(|value| 2.0 * value / volume));
        let mut forces = vec![[0.0; 3]; fractional.len()];
        if let (Some(internal), Some(w)) = (self.internal, offsets) {
            // ∂E/∂s₁ = κ w, and r = Aᵀ s gives ∂E/∂r = A⁻¹ ∂E/∂s.
            let slope = [0, 1, 2].map(|k| internal.stiffness[k] * w[k]);
            let cartesian = times(&inverse(lattice), slope);
            for i in 0..3 {
                forces[1][i] = -cartesian[i];
                forces[0][i] = cartesian[i];
            }
        }
        Sample {
            energy: self.energy(lattice, fractional, reference),
            forces,
            stress,
            fixed_reference: self.reference_stiffness != 0.0,
        }
    }

    /// The model as a closure for the driver.
    pub(crate) fn closure(&self) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample> + '_ {
        move |_, request| Ok(self.sample(&request.lattice, request.fractional, &request.reference))
    }
}

/// A lattice with the given lengths and cosines `(b,c)`, `(a,c)`, `(a,b)`, in
/// the usual setting: `a` along x, `b` in the xy plane.
pub(crate) fn lattice_of(lengths: [f64; 3], cosines: [f64; 3]) -> Mat3 {
    let [alpha, beta, gamma] = cosines;
    let sin_gamma = (1.0 - gamma * gamma).sqrt();
    let cy = (alpha - beta * gamma) / sin_gamma;
    let cz = (1.0 - beta * beta - cy * cy).sqrt();
    [
        [lengths[0], 0.0, 0.0],
        [lengths[1] * gamma, lengths[1] * sin_gamma, 0.0],
        [lengths[2] * beta, lengths[2] * cy, lengths[2] * cz],
    ]
}

/// The metric tensor `A Aᵀ` of a lattice given as rows.
pub(crate) fn metric(lattice: &Mat3) -> Mat3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| dot(lattice[i], lattice[j])))
}

/// Largest absolute difference of two matrices.
pub(crate) fn max_difference(a: &Mat3, b: &Mat3) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// A proper rotation by `angle` about the unit vector along `axis`.
pub(crate) fn rotation(axis: [f64; 3], angle: f64) -> Mat3 {
    let n = norm(axis);
    let u = axis.map(|x| x / n);
    let (s, c) = angle.sin_cos();
    [
        [
            c + u[0] * u[0] * (1.0 - c),
            u[0] * u[1] * (1.0 - c) - u[2] * s,
            u[0] * u[2] * (1.0 - c) + u[1] * s,
        ],
        [
            u[1] * u[0] * (1.0 - c) + u[2] * s,
            c + u[1] * u[1] * (1.0 - c),
            u[1] * u[2] * (1.0 - c) - u[0] * s,
        ],
        [
            u[2] * u[0] * (1.0 - c) - u[1] * s,
            u[2] * u[1] * (1.0 - c) + u[0] * s,
            c + u[2] * u[2] * (1.0 - c),
        ],
    ]
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn det(m: &Mat3) -> f64 {
    dot(m[0], cross(m[1], m[2]))
}

/// `m v`.
pub(crate) fn times(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| dot(m[i], v))
}

/// `Σ_i s_i a_i` for a lattice given as rows: the Cartesian position.
pub(crate) fn rows_times(lattice: &Mat3, s: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| s[0] * lattice[0][k] + s[1] * lattice[1][k] + s[2] * lattice[2][k])
}

pub(crate) fn product(a: &Mat3, b: &Mat3) -> Mat3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub(crate) fn transpose(m: &Mat3) -> Mat3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[j][i]))
}

/// The inverse by the cross-product formula: its rows are the reciprocal
/// vectors of the columns.
pub(crate) fn inverse(m: &Mat3) -> Mat3 {
    let t = transpose(m);
    let d = det(m);
    [cross(t[1], t[2]), cross(t[2], t[0]), cross(t[0], t[1])].map(|row| row.map(|x| x / d))
}

/// Solve a `3 × 3` system by Cramer's rule.
pub(crate) fn solve3(m: &Mat3, rhs: [f64; 3]) -> [f64; 3] {
    times(&inverse(m), rhs)
}
