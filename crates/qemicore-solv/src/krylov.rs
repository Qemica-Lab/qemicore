//! Iterative surface solvers: preconditioned conjugate gradients for the
//! symmetric C-PCM matrix and restarted GMRES for the non-symmetric IEF-PCM
//! one, with matrix-free products.
//!
//! # Why
//!
//! The dense solvers of [`crate::cpcm`] and [`crate::ief`] store and factorise
//! `K × K` matrices: 134 MiB and `O(K³)` work at their ceilings of
//! [`crate::cavity::MAX_SURFACE_ELEMENTS`] (4096) and [`crate::ief::MAX_ELEMENTS`]
//! (2048) elements, a few tens of atoms at the default 162 points per sphere.
//! A Krylov method needs only the product of the matrix with a vector, and
//! that product can be formed element pair by element pair without storing
//! anything: `O(K²)` work per product and `O(K)` memory. The surface Coulomb
//! matrix `S` is symmetric positive definite (the Coulomb self-energy of
//! distinct Gaussian charges; the switching function only raises its
//! diagonal), so conjugate gradients apply to it; the IEF-PCM matrix
//! `2π (ε+1)/(ε−1) I − D A` is not symmetric and takes GMRES.
//!
//! # Preconditioner
//!
//! Jacobi: the inverse diagonal. `S_kk = ζ_k √(2/π) / F_k` grows without
//! bound as an element is switched off, which is exactly the row a
//! diagonal preconditioner tames; the IEF matrix is `2π(ε+1)/(ε−1)` plus the
//! double layer's diagonal, which dominates its row by the row-sum identity.
//!
//! # Convergence and its effect on the energy
//!
//! A solve stops when the true residual satisfies `‖b − A x‖₂ ≤ τ ‖b‖₂`
//! ([`KrylovSettings::tolerance`]); one that does not within
//! [`KrylovSettings::max_iterations`] is refused, never returned. For C-PCM,
//! with `x` the solution of `S x = V` and `q = −f x`, the energy
//! `E = ½ qᵀ V` has error `(f/2) |x*ᵀ r| ≤ (f/2) ‖x‖ ‖r‖` to first order in
//! the residual `r`: [`SolveStats::energy_error`] reports that bound. For
//! IEF-PCM, whose charges chain four solves, the same product
//! `½ ‖q‖ ‖V‖ τ_max` is reported as an estimate rather than a bound. At the
//! default `τ = 1e-10` both are below `1e-10` of the reaction-field energy in
//! the tests, which compare against the dense solvers.
//!
//! # Determinism
//!
//! Every product is parallel over rows, each row a serial sum in index order,
//! and every reduction is serial, so a solve is the same bits at any thread
//! count. Each solve starts from zero: no state is carried between calls, so
//! the charges of a potential do not depend on what was solved before.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::cavity::{Cavity, smeared_coulomb, smeared_coulomb_slope};

/// Default relative residual at which a solve stops.
pub const DEFAULT_TOLERANCE: f64 = 1e-10;

/// Default iteration limit of one solve (counting every GMRES inner step).
pub const DEFAULT_MAX_ITERATIONS: usize = 2000;

/// Default GMRES restart length: the Krylov basis kept before restarting.
pub const DEFAULT_RESTART: usize = 60;

/// The most surface elements an iterative solve accepts. Memory is `O(K)`;
/// the bound is the `O(K²)` product, about `4e10` pair evaluations per
/// product here.
pub const MAX_ELEMENTS: usize = 200_000;

/// How an iterative solve is run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrylovSettings {
    /// Relative residual `‖b − A x‖ / ‖b‖` at which a solve stops, in
    /// `[1e-14, 1e-4]`.
    pub tolerance: f64,
    /// Iterations allowed per solve before it is refused, at least 1.
    pub max_iterations: usize,
    /// GMRES restart length, at least 2; ignored by conjugate gradients.
    pub restart: usize,
}

impl Default for KrylovSettings {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            restart: DEFAULT_RESTART,
        }
    }
}

impl KrylovSettings {
    /// Refuse settings outside their ranges.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the field.
    pub fn validate(&self) -> Result<()> {
        if !(self.tolerance.is_finite() && (1e-14..=1e-4).contains(&self.tolerance)) {
            return Err(invalid(
                "solver.tolerance",
                format!("must be in [1e-14, 1e-4], got {}", self.tolerance),
            ));
        }
        if self.max_iterations == 0 {
            return Err(invalid(
                "solver.max_iterations",
                "must be at least 1".into(),
            ));
        }
        if self.restart < 2 {
            return Err(invalid(
                "solver.restart",
                format!("must be at least 2, got {}", self.restart),
            ));
        }
        Ok(())
    }

    /// Bytes a solve holds besides its inputs: GMRES's basis of
    /// `restart + 1` vectors and five more, which covers conjugate gradients'
    /// five.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] on overflow.
    pub fn workspace_bytes(&self, elements: usize) -> Result<u64> {
        crate::potential::bytes_of(self.restart.saturating_add(6), elements)
    }
}

/// Which solver a continuum uses for its surface equation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solver {
    /// Dense factorisation, bounded by the dense ceilings: the original path,
    /// bit for bit.
    Dense,
    /// Iterative, at any size up to [`MAX_ELEMENTS`].
    Krylov(KrylovSettings),
    /// Dense up to the dense ceiling, iterative above it. Below the ceiling
    /// the result is the dense one to the bit, so this changes no result
    /// that the dense path could produce; it only replaces a refusal.
    Automatic(KrylovSettings),
}

/// What one iterative solve did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveStats {
    /// Iterations taken, summed over the solves behind one set of charges.
    pub iterations: usize,
    /// The largest true relative residual of those solves.
    pub relative_residual: f64,
    /// The first-order energy error of the charges, in Hartree: a bound for
    /// C-PCM and COSMO, an estimate for IEF-PCM (module documentation).
    pub energy_error: f64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// A linear operator applied without storage.
pub(crate) type Apply<'a> = dyn Fn(&[f64], &mut [f64]) -> Result<()> + Sync + 'a;

fn not_converged(method: &str, iterations: usize, residual: f64, tolerance: f64) -> QError {
    QError::Numeric {
        operation: format!("krylov::{method}"),
        message: format!(
            "no convergence in {iterations} iterations: relative residual {residual:e} \
             against the tolerance {tolerance:e}; raise solver.max_iterations or loosen \
             solver.tolerance"
        ),
    }
}

/// The true relative residual `‖b − A x‖ / ‖b‖`.
fn true_residual(apply: &Apply<'_>, x: &[f64], rhs: &[f64], scale: f64) -> Result<f64> {
    let mut product = vec![0.0; x.len()];
    apply(x, &mut product)?;
    let residual: Vec<f64> = rhs.iter().zip(&product).map(|(b, a)| b - a).collect();
    Ok(norm(&residual) / scale)
}

/// Solve the symmetric positive-definite system `A x = b` by conjugate
/// gradients preconditioned with `inverse_diagonal`.
///
/// # Errors
/// Returns [`QError::Numeric`] without convergence or on a breakdown (a
/// direction of non-positive curvature: the matrix is not what was promised),
/// and [`QError::Cancelled`].
pub(crate) fn conjugate_gradient(
    ctx: &Ctx,
    apply: &Apply<'_>,
    inverse_diagonal: &[f64],
    rhs: &[f64],
    settings: KrylovSettings,
) -> Result<(Vec<f64>, usize, f64)> {
    let n = rhs.len();
    let scale = norm(rhs);
    let mut x = vec![0.0; n];
    if scale == 0.0 {
        return Ok((x, 0, 0.0));
    }
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inverse_diagonal).map(|(a, d)| a * d).collect();
    let mut p = z.clone();
    let mut q = vec![0.0; n];
    let mut rz = dot(&r, &z);
    for iteration in 1..=settings.max_iterations {
        if iteration % 16 == 0 {
            ctx.check_cancelled()?;
        }
        apply(&p, &mut q)?;
        let curvature = dot(&p, &q);
        if !(curvature.is_finite() && curvature > 0.0) {
            return Err(QError::Numeric {
                operation: "krylov::conjugate_gradient".into(),
                message: format!(
                    "curvature {curvature:e} at iteration {iteration}: the surface matrix is \
                     not positive definite"
                ),
            });
        }
        let step = rz / curvature;
        for ((xi, ri), (pi, qi)) in x.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(&q)) {
            *xi += step * pi;
            *ri -= step * qi;
        }
        if norm(&r) <= settings.tolerance * scale {
            // The recurrence drifts from the true residual; confirm on it.
            let residual = true_residual(apply, &x, rhs, scale)?;
            if residual <= settings.tolerance {
                return Ok((x, iteration, residual));
            }
        }
        for ((zi, ri), d) in z.iter_mut().zip(&r).zip(inverse_diagonal) {
            *zi = ri * d;
        }
        let next = dot(&r, &z);
        let beta = next / rz;
        rz = next;
        for (pi, zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
    }
    let residual = true_residual(apply, &x, rhs, scale)?;
    Err(not_converged(
        "conjugate_gradient",
        settings.max_iterations,
        residual,
        settings.tolerance,
    ))
}

/// Solve the general system `A x = b` by restarted GMRES, right
/// preconditioned with `inverse_diagonal`, so the residual it minimises is
/// the true one.
///
/// # Errors
/// As [`conjugate_gradient`], less the curvature breakdown.
#[allow(
    clippy::too_many_lines,
    reason = "one restart cycle of Arnoldi, rotations and back substitution reads as one piece"
)]
pub(crate) fn gmres(
    ctx: &Ctx,
    apply: &Apply<'_>,
    inverse_diagonal: &[f64],
    rhs: &[f64],
    settings: KrylovSettings,
) -> Result<(Vec<f64>, usize, f64)> {
    let n = rhs.len();
    let scale = norm(rhs);
    let mut x = vec![0.0; n];
    if scale == 0.0 {
        return Ok((x, 0, 0.0));
    }
    let m = settings.restart.min(n.max(1));
    let mut iterations = 0;
    let mut product = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    loop {
        // r = b − A x.
        apply(&x, &mut product)?;
        let r: Vec<f64> = rhs.iter().zip(&product).map(|(b, a)| b - a).collect();
        let beta = norm(&r);
        if beta <= settings.tolerance * scale {
            return Ok((x, iterations, beta / scale));
        }
        if iterations >= settings.max_iterations {
            return Err(not_converged(
                "gmres",
                iterations,
                beta / scale,
                settings.tolerance,
            ));
        }
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        basis.push(r.iter().map(|v| v / beta).collect());
        // Hessenberg columns, rotated as they are built.
        let mut hessenberg: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut cosines: Vec<f64> = Vec::with_capacity(m);
        let mut sines: Vec<f64> = Vec::with_capacity(m);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut used = 0;
        for j in 0..m {
            if iterations % 16 == 0 {
                ctx.check_cancelled()?;
            }
            iterations += 1;
            for ((s, v), d) in scratch.iter_mut().zip(&basis[j]).zip(inverse_diagonal) {
                *s = v * d;
            }
            let mut w = vec![0.0; n];
            apply(&scratch, &mut w)?;
            let mut column = vec![0.0; j + 2];
            // Modified Gram–Schmidt.
            for (i, v) in basis.iter().enumerate() {
                let h = dot(&w, v);
                column[i] = h;
                for (wi, vi) in w.iter_mut().zip(v) {
                    *wi -= h * vi;
                }
            }
            let length = norm(&w);
            column[j + 1] = length;
            for i in 0..j {
                let (a, b) = (column[i], column[i + 1]);
                column[i] = cosines[i] * a + sines[i] * b;
                column[i + 1] = -sines[i] * a + cosines[i] * b;
            }
            let (a, b) = (column[j], column[j + 1]);
            let radius = a.hypot(b);
            let (c, s) = if radius == 0.0 {
                (1.0, 0.0)
            } else {
                (a / radius, b / radius)
            };
            cosines.push(c);
            sines.push(s);
            column[j] = radius;
            column[j + 1] = 0.0;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            hessenberg.push(column);
            used = j + 1;
            let estimate = g[j + 1].abs();
            if estimate <= settings.tolerance * scale
                || length == 0.0
                || iterations >= settings.max_iterations
            {
                break;
            }
            basis.push(w.iter().map(|v| v / length).collect());
        }
        // Back substitution for y, then x += M⁻¹ V y.
        let mut y = vec![0.0; used];
        for i in (0..used).rev() {
            let mut sum = g[i];
            for (k, value) in y.iter().enumerate().skip(i + 1) {
                sum -= hessenberg[k][i] * value;
            }
            y[i] = sum / hessenberg[i][i];
        }
        for (k, coefficient) in y.iter().enumerate() {
            for ((xi, v), d) in x.iter_mut().zip(&basis[k]).zip(inverse_diagonal) {
                *xi += coefficient * v * d;
            }
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(QError::Numeric {
                operation: "krylov::gmres".into(),
                message: "the iterate became non-finite".into(),
            });
        }
    }
}

/// The combined exponent of two elements' Gaussians, written as
/// [`crate::cpcm::coulomb_matrix`] writes it, so a product here is the dense
/// matrix's to the bit.
fn combined(exponents: &[f64], i: usize, j: usize) -> f64 {
    exponents[i] * exponents[j] / (exponents[i] * exponents[i] + exponents[j] * exponents[j]).sqrt()
}

fn separation(positions: &[[f64; 3]], i: usize, j: usize) -> [f64; 3] {
    [
        positions[i][0] - positions[j][0],
        positions[i][1] - positions[j][1],
        positions[i][2] - positions[j][2],
    ]
}

/// Which double layer, if any, the operators carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layer {
    /// None: C-PCM needs only `S`.
    None,
    /// The diagonal from the row-sum identity, as [`crate::ief`] defaults to.
    RowSum,
    /// The self-field diagonal of [`crate::ief::Diagonal::SelfField`].
    SelfField,
}

/// The surface matrices of one cavity as matrix-free operators.
#[derive(Debug, Clone)]
pub(crate) struct SurfaceOperators {
    cavity: Cavity,
    /// `S_kk`, the Coulomb diagonal.
    coulomb_diagonal: Vec<f64>,
    /// `(D A)_ii` from the row-sum identity, when the double layer is needed.
    layer_diagonal: Option<Vec<f64>>,
}

impl SurfaceOperators {
    /// The Coulomb operator of `cavity`, and its double layer if `layer`
    /// names a diagonal.
    ///
    /// # Errors
    /// Returns [`QError::Cancelled`].
    pub(crate) fn new(ctx: &Ctx, cavity: Cavity, layer: Layer) -> Result<Self> {
        let coulomb_diagonal = cavity
            .exponents()
            .iter()
            .zip(cavity.switches())
            .map(|(zeta, switch)| zeta * (2.0 / PI).sqrt() / switch)
            .collect();
        let layer_diagonal = match layer {
            Layer::None => None,
            Layer::RowSum => Some(layer_diagonal(ctx, &cavity)?),
            Layer::SelfField => Some(
                (0..cavity.len())
                    .map(|i| crate::ief::self_field_diagonal(&cavity, i))
                    .collect(),
            ),
        };
        Ok(Self {
            cavity,
            coulomb_diagonal,
            layer_diagonal,
        })
    }

    /// `S_kk`.
    pub(crate) fn coulomb_diagonal(&self) -> &[f64] {
        &self.coulomb_diagonal
    }

    /// `(D A)_ii`; empty without the double layer.
    pub(crate) fn layer_diagonal(&self) -> &[f64] {
        self.layer_diagonal.as_deref().unwrap_or(&[])
    }

    /// `y = S x`.
    pub(crate) fn coulomb(&self, x: &[f64], y: &mut [f64]) {
        let (positions, exponents) = (self.cavity.positions(), self.cavity.exponents());
        let n = positions.len();
        y.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut sum = 0.0;
            for j in 0..n {
                if j == i {
                    sum += self.coulomb_diagonal[i] * x[i];
                    continue;
                }
                let d = separation(positions, i, j);
                let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                sum += smeared_coulomb(combined(exponents, i, j), distance) * x[j];
            }
            *out = sum;
        });
    }

    /// `y = (D A) x`, or its transpose.
    pub(crate) fn layer(&self, x: &[f64], y: &mut [f64], transposed: bool) -> Result<()> {
        let diagonal = self
            .layer_diagonal
            .as_deref()
            .ok_or_else(|| QError::Internal {
                location: "krylov::layer".into(),
                message: "the double layer was not prepared".into(),
            })?;
        let (positions, normals, areas, exponents) = (
            self.cavity.positions(),
            self.cavity.normals(),
            self.cavity.areas(),
            self.cavity.exponents(),
        );
        let n = positions.len();
        y.par_iter_mut().enumerate().for_each(|(row, out)| {
            let mut sum = 0.0;
            for other in 0..n {
                if other == row {
                    sum += diagonal[row] * x[row];
                    continue;
                }
                // Entry (i, j) of D A: row i, column j.
                let (i, j) = if transposed {
                    (other, row)
                } else {
                    (row, other)
                };
                sum += layer_entry(positions, normals, areas, exponents, i, j) * x[other];
            }
            *out = sum;
        });
        Ok(())
    }
}

/// `(D A)_ij`, `i ≠ j`, as [`crate::ief`]'s dense double layer writes it.
pub(crate) fn layer_entry(
    positions: &[[f64; 3]],
    normals: &[[f64; 3]],
    areas: &[f64],
    exponents: &[f64],
    i: usize,
    j: usize,
) -> f64 {
    let delta = separation(positions, i, j);
    let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let projection = normals[j][0] * delta[0] + normals[j][1] * delta[1] + normals[j][2] * delta[2];
    -smeared_coulomb_slope(combined(exponents, i, j), distance) * projection * areas[j]
}

/// The double layer's diagonal from the row-sum identity, each row a serial
/// sum in column order as the dense matrix sums it.
fn layer_diagonal(ctx: &Ctx, cavity: &Cavity) -> Result<Vec<f64>> {
    let (positions, normals, areas, exponents) = (
        cavity.positions(),
        cavity.normals(),
        cavity.areas(),
        cavity.exponents(),
    );
    let n = positions.len();
    (0..n)
        .into_par_iter()
        .map(|i| {
            if i % 64 == 0 {
                ctx.check_cancelled()?;
            }
            let mut off_diagonal = 0.0;
            for j in 0..n {
                if j != i {
                    off_diagonal += layer_entry(positions, normals, areas, exponents, i, j);
                }
            }
            Ok(-2.0 * PI - off_diagonal)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::{self, Sphere};

    fn spheres() -> Cavity {
        cavity::from_spheres(
            &Ctx::new(),
            &[
                Sphere {
                    centre: [0.0; 3],
                    radius: 2.5,
                },
                Sphere {
                    centre: [0.3, 0.7, 2.6],
                    radius: 2.0,
                },
            ],
            2,
        )
        .unwrap()
    }

    /// The matrix-free products are the dense matrices' to rounding.
    #[test]
    fn the_matrix_free_products_are_the_dense_matrices() {
        let ctx = Ctx::new();
        let cavity = spheres();
        let n = cavity.len();
        let dense_s = crate::cpcm::coulomb_matrix(&ctx, &cavity).unwrap();
        let dense_m = crate::ief::double_layer(&ctx, &cavity).unwrap();
        let operators = SurfaceOperators::new(&ctx, cavity, Layer::RowSum).unwrap();
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let mut y = vec![0.0; n];
        for (which, dense) in [(0, &dense_s), (1, &dense_m), (2, &dense_m)] {
            match which {
                0 => operators.coulomb(&x, &mut y),
                1 => operators.layer(&x, &mut y, false).unwrap(),
                _ => operators.layer(&x, &mut y, true).unwrap(),
            }
            for i in 0..n {
                let want: f64 = (0..n)
                    .map(|j| {
                        let entry = if which == 2 {
                            dense[j * n + i]
                        } else {
                            dense[i * n + j]
                        };
                        entry * x[j]
                    })
                    .sum();
                assert!(
                    (y[i] - want).abs() < 1e-12 * want.abs().max(1.0),
                    "{which} {i}"
                );
            }
        }
    }

    #[test]
    fn settings_are_validated() {
        assert!(KrylovSettings::default().validate().is_ok());
        for bad in [
            KrylovSettings {
                tolerance: 0.0,
                ..KrylovSettings::default()
            },
            KrylovSettings {
                tolerance: 1e-2,
                ..KrylovSettings::default()
            },
            KrylovSettings {
                max_iterations: 0,
                ..KrylovSettings::default()
            },
            KrylovSettings {
                restart: 1,
                ..KrylovSettings::default()
            },
        ] {
            assert_eq!(bad.validate().unwrap_err().code(), "INVALID_INPUT");
        }
    }

    /// A non-symmetric system with a known solution, small enough that GMRES
    /// must restart (restart 3 on 12 unknowns).
    #[test]
    fn gmres_solves_a_nonsymmetric_system_through_restarts() {
        let n = 12;
        let matrix: Vec<f64> = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                if i == j {
                    4.0 + i as f64 * 0.1
                } else {
                    0.3 * (((3 * i + 7 * j) % 5) as f64 - 2.0) / (1.0 + (i as f64 - j as f64).abs())
                }
            })
            .collect();
        let exact: Vec<f64> = (0..n).map(|i| 1.0 - 0.1 * i as f64).collect();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| matrix[i * n + j] * exact[j]).sum())
            .collect();
        let apply = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                y[i] = (0..n).map(|j| matrix[i * n + j] * x[j]).sum();
            }
            Ok(())
        };
        let inverse: Vec<f64> = (0..n).map(|i| 1.0 / matrix[i * n + i]).collect();
        let settings = KrylovSettings {
            tolerance: 1e-12,
            max_iterations: 500,
            restart: 3,
        };
        let (x, iterations, residual) =
            gmres(&Ctx::new(), &apply, &inverse, &rhs, settings).unwrap();
        assert!(iterations > 3, "{iterations}");
        assert!(residual <= 1e-12);
        for (got, want) in x.iter().zip(&exact) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        let starved = KrylovSettings {
            max_iterations: 2,
            ..settings
        };
        assert_eq!(
            gmres(&Ctx::new(), &apply, &inverse, &rhs, starved)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}
