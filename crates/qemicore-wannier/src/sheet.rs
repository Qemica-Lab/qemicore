//! The slab-truncated Coulomb interaction of a sheet periodic in two
//! directions: the geometry, the kernel on the reciprocal lattice, the
//! Madelung constant of the in-plane supercell lattice, its quadrupole
//! tensor, and the average over the `q = 0` cell of the screened head.
//!
//! # The kernel
//!
//! With the third lattice vector `a₃` perpendicular to the plane of `a₁` and
//! `a₂`, `L = |a₃|` and `z_c = L/2`, the interaction
//! `v_c(r) = θ(z_c − |z|)/|r|` has the transform, for `Q ≠ 0`,
//!
//! ```text
//! v_c(Q) = (4π/Q²) [1 − exp(−Q_∥ z_c) cos(Q_z z_c)] ,
//! ```
//!
//! the slab form of Ismail-Beigi (Phys. Rev. B 73, 233103, 2006). On the
//! reciprocal lattice `Q_z = 2πm/L`, so `cos(Q_z z_c) = (−1)^m` exactly and
//! the bracket is `−expm1(−Q_∥ z_c)` for even `m` and `1 + exp(−Q_∥ z_c)` for
//! odd `m`: never negative, zero for `Q_∥ = 0` and even `m ≠ 0`. Two
//! densities each confined within `L/4` of their common plane are at most
//! `z_c` apart along the normal, where `v_c` is `1/r`: their interaction is
//! that of the isolated sheets, without the images across the vacuum.
//!
//! # The `Q = 0` term
//!
//! In the plane the densities still repeat over the supercell lattice. With
//! the `Q = 0` term dropped, the sum over `Q ≠ 0` is the isolated interaction
//! plus the potential of the in-plane images in a neutralising background,
//! `φ_M + 2π z_c²/Ω_sc` per pair of unit charges: `φ_M` is the Madelung
//! potential of the two-dimensional lattice (Parry's sum, below) and
//! `2π z_c²/Ω_sc = π z_c/A` restores the `Q = 0` coefficient
//! `−2π z_c²` of the planar potential `−2π|z|` that `φ_M`'s convention keeps
//! and the dropped term removed. So
//!
//! ```text
//! ξ_2D = −φ_M − π z_c/A ,
//! φ_M  = Σ_{T≠0} erfc(αT)/T + (2π/A) Σ_{K≠0} erfc(K/2α)/K − 2α/√π − 2√π/(Aα) ,
//! ```
//!
//! (independent of `α`, tested) takes the place of the three-dimensional
//! Madelung constant. What remains is the quadrupole term of the images,
//! `½ Σ_ab M_ab ⟨u_a u_b⟩` with `M_ab = Σ_{T≠0} (3 T_a T_b − T² δ_ab)/T⁵` and
//! `⟨u u⟩` the second moment of the separation of the two densities: of order
//! `Ω/(N a)³`.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{quadrature::gauss_legendre, special::erfc};

use crate::linear::{dot3, unsupported};

/// Largest accepted `|â₃ · â_i|` (i = 1, 2) for the third lattice vector to
/// count as perpendicular to the plane.
pub(crate) const PERPENDICULAR: f64 = 1e-10;

/// Radial and azimuthal nodes of the average over the `q = 0` cell.
const RADIAL_NODES: usize = 48;
const AZIMUTHS: usize = 64;

/// A sheet periodic along the first two vectors of a supercell, truncated at
/// half its height along the third.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sheet {
    /// The two in-plane supercell vectors, Cartesian, Bohr.
    plane: [[f64; 3]; 2],
    /// Unit normal, along the third vector.
    normal: [f64; 3],
    /// `L`, the length of the third vector, Bohr.
    height: f64,
    /// In-plane supercell area `A`, Bohr².
    area: f64,
}

fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

impl Sheet {
    /// The sheet of the supercell with Cartesian rows `vectors`.
    ///
    /// # Errors
    /// Refuses a third vector that is not perpendicular to the first two
    /// (to [`PERPENDICULAR`]).
    pub(crate) fn new(vectors: [[f64; 3]; 3]) -> Result<Self> {
        let length = |v: [f64; 3]| dot3(v, v).sqrt();
        let height = length(vectors[2]);
        let tilted = (0..2).any(|i| {
            dot3(vectors[i], vectors[2]).abs() > PERPENDICULAR * length(vectors[i]) * height
        });
        if tilted || height <= 0.0 {
            return Err(unsupported(
                "the slab-truncated Coulomb interaction for a third lattice vector that is not perpendicular to the first two",
                "the truncation is along the third lattice vector and needs it normal to the periodic plane; build the cell with the vacuum along a perpendicular third vector",
            ));
        }
        let normal = vectors[2].map(|x| x / height);
        let area = length(cross(vectors[0], vectors[1]));
        Ok(Self {
            plane: [vectors[0], vectors[1]],
            normal,
            height,
            area,
        })
    }

    /// `z_c`, half the height, Bohr.
    pub(crate) fn cutoff(&self) -> f64 {
        0.5 * self.height
    }

    /// The height `L`, Bohr.
    pub(crate) fn height(&self) -> f64 {
        self.height
    }

    /// The unit normal.
    pub(crate) fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Supercell volume `A L`, Bohr³.
    pub(crate) fn volume(&self) -> f64 {
        self.area * self.height
    }

    /// `v_c(Q)` for the Cartesian reciprocal vector `q` whose component along
    /// the normal is `2πm/L`; zero at `Q = 0`.
    pub(crate) fn kernel(&self, q: [f64; 3], m: i64) -> f64 {
        let square = dot3(q, q);
        if square <= 0.0 {
            return 0.0;
        }
        let along = dot3(q, self.normal);
        let parallel = (square - along * along).max(0.0).sqrt();
        let decay = -parallel * self.cutoff();
        let bracket = if m.rem_euclid(2) == 0 {
            -decay.exp_m1()
        } else {
            1.0 + decay.exp()
        };
        4.0 * std::f64::consts::PI / square * bracket
    }

    /// The in-plane reciprocal vectors of the supercell lattice.
    fn reciprocal(&self) -> [[f64; 3]; 2] {
        let [a, b] = self.plane;
        let scale = std::f64::consts::TAU / self.area;
        [
            cross(b, self.normal).map(|x| x * scale),
            cross(self.normal, a).map(|x| x * scale),
        ]
    }

    /// `φ_M` of the module docs with splitting parameter `alpha` (Bohr⁻¹).
    pub(crate) fn parry(&self, alpha: f64) -> f64 {
        let pi = std::f64::consts::PI;
        let real_reach = 6.5 / alpha;
        let reciprocal_reach = 13.0 * alpha;
        let real = lattice_sum(self.plane, real_reach, |t| erfc(alpha * t) / t);
        let reciprocal = lattice_sum(self.reciprocal(), reciprocal_reach, |k| {
            erfc(k / (2.0 * alpha)) / k
        });
        real + 2.0 * pi / self.area * reciprocal
            - 2.0 * alpha / pi.sqrt()
            - 2.0 * pi.sqrt() / (self.area * alpha)
    }

    /// `ξ_2D = −φ_M − π z_c/A`, in Hartree (module docs).
    pub(crate) fn madelung(&self, ctx: &Ctx) -> Result<f64> {
        ctx.check_cancelled()?;
        let alpha = (std::f64::consts::PI / self.area).sqrt();
        Ok(-self.parry(alpha) - std::f64::consts::PI * self.cutoff() / self.area)
    }

    /// `M_ab = Σ_{T≠0} (3 T_a T_b − T² δ_ab)/T⁵` over the in-plane supercell
    /// lattice, Cartesian, Bohr⁻³: the lattice summed to a radius of forty
    /// times the longer vector, the rest as the continuum
    /// `(2π/(A R)) (½ (1 − n̂n̂ᵀ) − n̂n̂ᵀ)`.
    #[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
    pub(crate) fn quadrupole(&self) -> [[f64; 3]; 3] {
        let longest = dot3(self.plane[0], self.plane[0])
            .max(dot3(self.plane[1], self.plane[1]))
            .sqrt();
        let reach = 40.0 * longest;
        let mut out = [[0.0; 3]; 3];
        for_lattice(self.plane, reach, |t, length| {
            let fifth = length.powi(5);
            for a in 0..3 {
                for b in 0..3 {
                    let delta = if a == b { length * length } else { 0.0 };
                    out[a][b] += (3.0 * t[a] * t[b] - delta) / fifth;
                }
            }
        });
        let tail = std::f64::consts::TAU / (self.area * reach);
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 0.5 } else { 0.0 };
                out[a][b] += tail * (delta - 1.5 * self.normal[a] * self.normal[b]);
            }
        }
        out
    }

    /// The average over the `q = 0` cell of the screened head term and of the
    /// body weights of a sheet with macroscopic tensor `tensor` (see
    /// [`crate::crpa`], *slab*): with `s(q) = 1 − exp(−q z_c)` and
    /// `X(q̂) = q̂·(ε − 1)·q̂` for in-plane `q`,
    /// `(⟨−(4π/q²) s² X/(1 + sX)⟩, ⟨q̂_a q̂_b s/(1 + sX)⟩, −4π z_c² ⟨X⟩_φ)`,
    /// averaged over the disc of the area `(2π)²/A` of one cell of the
    /// mesh, the third the value at `q → 0`. Gauss–Legendre in `q`
    /// ([`RADIAL_NODES`]) and the trapezoid in the azimuth ([`AZIMUTHS`]);
    /// the integrand is analytic in both.
    #[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
    pub(crate) fn cell_average(&self, tensor: &[[f64; 3]; 3]) -> (f64, [[f64; 3]; 3], f64) {
        let pi = std::f64::consts::PI;
        // One q cell has the area (2π)²/A of the supercell's reciprocal
        // lattice: a disc of radius √(4π/A).
        let radius = (4.0 * pi / self.area).sqrt();
        let first = self.plane[0];
        let length = dot3(first, first).sqrt();
        let e1 = first.map(|x| x / length);
        let e2 = cross(self.normal, e1);
        let (nodes, weights) = gauss_legendre(RADIAL_NODES);
        let zc = self.cutoff();
        let (mut head, mut moments, mut limit) = (0.0, [[0.0; 3]; 3], 0.0);
        for j in 0..AZIMUTHS {
            let phi = std::f64::consts::TAU * j as f64 / AZIMUTHS as f64;
            let direction: [f64; 3] =
                std::array::from_fn(|a| phi.cos() * e1[a] + phi.sin() * e2[a]);
            let mut x = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    let unit = if a == b { 1.0 } else { 0.0 };
                    x += direction[a] * (tensor[a][b] - unit) * direction[b];
                }
            }
            limit += -4.0 * pi * zc * zc * x / AZIMUTHS as f64;
            for (&node, &weight) in nodes.iter().zip(&weights) {
                let q = 0.5 * radius * (node + 1.0);
                // ∫₀^R q dq (·) / (R²/2), the measure of the disc average.
                let measure = weight * 0.5 * radius * q * 2.0 / (radius * radius) / AZIMUTHS as f64;
                let s = -(-q * zc).exp_m1();
                // s²/q² stays finite at q → 0: s/q → z_c.
                let ratio = if q > 0.0 { s / q } else { zc };
                let denominator = 1.0 + s * x;
                head += measure * (-4.0 * pi * ratio * ratio * x / denominator);
                for a in 0..3 {
                    for b in 0..3 {
                        moments[a][b] += measure * direction[a] * direction[b] * s / denominator;
                    }
                }
            }
        }
        (head, moments, limit)
    }
}

/// Visit every nonzero vector `i u + j v` of a two-dimensional lattice with
/// length below `reach`, with its length.
fn for_lattice(rows: [[f64; 3]; 2], reach: f64, mut visit: impl FnMut([f64; 3], f64)) {
    let [u, v] = rows;
    let area = dot3(cross(u, v), cross(u, v)).sqrt();
    // The distance between neighbouring lines of the lattice along each
    // vector bounds the index range.
    #[allow(clippy::cast_possible_truncation)] // A few hundred lattice lines at most.
    let bound = |w: [f64; 3]| (reach * dot3(w, w).sqrt() / area).ceil() as i64 + 1;
    let (ni, nj) = (bound(v), bound(u));
    for i in -ni..=ni {
        for j in -nj..=nj {
            if i == 0 && j == 0 {
                continue;
            }
            let t: [f64; 3] = std::array::from_fn(|a| i as f64 * u[a] + j as f64 * v[a]);
            let length = dot3(t, t).sqrt();
            if length < reach {
                visit(t, length);
            }
        }
    }
}

/// `Σ f(|T|)` over the nonzero vectors of a two-dimensional lattice shorter
/// than `reach`, summed in a fixed order.
fn lattice_sum(rows: [[f64; 3]; 2], reach: f64, f: impl Fn(f64) -> f64) -> f64 {
    let mut total = 0.0;
    for_lattice(rows, reach, |_, length| total += f(length));
    total
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "the kernel is exactly zero on even planar harmonics"
    )]
    use super::*;

    fn hexagonal(side: f64, height: f64) -> Sheet {
        let r = 0.5 * side * 3.0_f64.sqrt();
        Sheet::new([
            [0.5 * side, -r, 0.0],
            [0.5 * side, r, 0.0],
            [0.0, 0.0, height],
        ])
        .unwrap()
    }

    #[test]
    fn parrys_sum_does_not_depend_on_the_splitting() {
        for sheet in [
            hexagonal(9.3, 20.0),
            Sheet::new([[7.0, 0.0, 0.0], [2.0, 9.0, 0.0], [0.0, 0.0, 15.0]]).unwrap(),
        ] {
            let base = (std::f64::consts::PI / sheet.area).sqrt();
            let reference = sheet.parry(base);
            for factor in [0.5, 0.8, 1.7, 3.0] {
                let other = sheet.parry(factor * base);
                assert!((other - reference).abs() < 1e-12, "{other} {reference}");
            }
        }
    }

    #[test]
    fn the_kernel_is_never_negative_and_vanishes_on_even_planar_harmonics() {
        let sheet = hexagonal(4.6, 20.0);
        let b = std::f64::consts::TAU / 20.0;
        for m in -6_i64..=6 {
            let q = [0.0, 0.0, b * m as f64];
            let value = sheet.kernel(q, m);
            if m % 2 == 0 {
                assert!(value == 0.0, "{m} {value}");
            } else {
                let expected = 8.0 * std::f64::consts::PI / (q[2] * q[2]);
                assert!((value - expected).abs() < 1e-14 * expected);
            }
        }
        // Far in the plane the bracket tends to one: the bare kernel.
        let q = [40.0, 0.0, 0.0];
        assert!((sheet.kernel(q, 0) - 4.0 * std::f64::consts::PI / 1600.0).abs() < 1e-18);
        assert!(Sheet::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 5.0]]).is_err());
    }

    #[test]
    fn the_cell_average_tends_to_its_limit_on_a_small_cell_and_matches_an_independent_rule() {
        // An isotropic in-plane tensor ε − 1 = x: the head average is
        // −(4π/R²/2) ∫₀^R s² x/(q(1 + s x)) dq; on a cell far smaller than
        // 1/z_c it is −4π z_c² x.
        let x = 0.37;
        let tensor = [[1.0 + x, 0.0, 0.0], [0.0, 1.0 + x, 0.0], [0.0, 0.0, 1.05]];
        let small = hexagonal(4000.0, 20.0);
        let (head, moments, limit) = small.cell_average(&tensor);
        assert!((limit + 4.0 * std::f64::consts::PI * 100.0 * x).abs() < 1e-9);
        assert!((head / limit - 1.0).abs() < 2e-2, "{head} {limit}");
        assert!(moments[2][2].abs() < 1e-15 && moments[0][0] > 0.0);
        // A cell comparable to 1/z_c, against the composite Simpson rule.
        let sheet = hexagonal(60.0, 20.0);
        let (head, moments, _) = sheet.cell_average(&tensor);
        let radius = (4.0 * std::f64::consts::PI / sheet.area).sqrt();
        let zc = 10.0;
        let steps = 20_000;
        let h = radius / f64::from(steps);
        let (mut reference, mut weight) = (0.0, 0.0);
        for i in 0..=steps {
            let q = f64::from(i) * h;
            let s = 1.0 - (-q * zc).exp();
            let ratio = if q > 0.0 { s / q } else { zc };
            let simpson = if i == 0 || i == steps {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            reference +=
                simpson * q * (-4.0 * std::f64::consts::PI * ratio * ratio * x / (1.0 + s * x));
            weight += simpson * q * 0.5 * s / (1.0 + s * x);
        }
        let norm = h / 3.0 * 2.0 / (radius * radius);
        assert!(
            (head - reference * norm).abs() < 1e-10 * head.abs(),
            "{head} {}",
            reference * norm
        );
        assert!(
            (moments[0][0] - weight * norm).abs() < 1e-10,
            "{:?} {}",
            moments,
            weight * norm
        );
        assert!((moments[0][0] - moments[1][1]).abs() < 1e-13 && moments[0][1].abs() < 1e-13);
    }
}
