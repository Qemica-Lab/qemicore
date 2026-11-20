//! The lowest curvature of the *relaxed* energy at converged orbitals: the
//! second derivative with the configuration coefficients re-solved at every
//! orbital set, which the iteration's model Hessian — densities held fixed —
//! bounds from above.
//!
//! Re-solving the states can only lower the energy along a rotation (each
//! state is variational, and so is an average with non-increasing weights),
//! so the relaxed Hessian is the model's less a positive semidefinite part,
//! and a point the model calls a minimum can be a saddle of the relaxed
//! energy. For one state the part is small near equilibrium; for an average
//! it couples the averaged states to the ones just outside, close in energy,
//! and a two-step iteration from the reference orbitals was measured to stop
//! at such saddles (water 6-31G, three singlets: model curvature +0.016,
//! relaxed −0.020).
//!
//! The relaxed Hessian is applied to a vector by a central difference of the
//! exact orbital gradient, `H v ≈ |v| (g(+h v̂) − g(−h v̂)) / 2h`, each side a
//! full evaluation at rotated orbitals, and its lowest eigenpair found by a
//! Davidson iteration preconditioned with the model's diagonal. At a
//! stationary point the gradient is zero, so the rotated frame's gradient
//! differs from the derivative in the fixed frame only at second order in
//! the gradient.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::{Evaluated, orbital};

/// Rotation, in radians, of each side of the central difference.
pub(super) const STEP: f64 = 1e-4;
/// Curvature, in Hartree per radian squared, below which the relaxed energy
/// is taken to descend: well above the difference's error, which is of order
/// the gradient tolerance over `STEP` plus `STEP²` times the third
/// derivative.
pub const RELAXED_NEGATIVE_CURVATURE: f64 = 1e-4;
/// Davidson iterations after the guesses.
const ITERATIONS: usize = 16;
/// Starting vectors: unit vectors on the smallest model diagonal elements.
const GUESSES: usize = 3;
/// Residual norm at which the lowest pair is accepted, relative to
/// `max(1, |θ|)`.
const RESIDUAL: f64 = 1e-3;

/// The lowest eigenpair found, and the evaluations it cost.
pub(super) struct Probe {
    pub(super) value: f64,
    pub(super) vector: Vec<f64>,
    pub(super) evaluations: u32,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// The lowest eigenpair of the relaxed orbital Hessian at `point`.
pub(super) fn lowest<P: Evaluated>(
    ctx: &Ctx,
    point: &P,
    n: usize,
    rotations: &[(usize, usize)],
    evaluate: &dyn Fn(Matrix<f64>) -> Result<P>,
) -> Result<Probe> {
    let r = rotations.len();
    let diagonal = point.hessian_diagonal(ctx, rotations)?;
    let mut evaluations = 0;
    let mut apply = |v: &[f64]| -> Result<Vec<f64>> {
        let length = norm(v);
        let side = |sign: f64| -> Result<Vec<f64>> {
            let step: Vec<f64> = v.iter().map(|x| sign * STEP * x / length).collect();
            let rotation = linalg::expm_skew(&orbital::generator(n, rotations, &step))?;
            Ok(evaluate(point.coefficients().matmul(&rotation)?)?
                .gradient()
                .to_vec())
        };
        let (plus, minus) = (side(1.0)?, side(-1.0)?);
        evaluations += 2;
        Ok(plus
            .iter()
            .zip(&minus)
            .map(|(a, b)| length * (a - b) / (2.0 * STEP))
            .collect())
    };
    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by(|&i, &j| diagonal[i].total_cmp(&diagonal[j]).then(i.cmp(&j)));
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();
    for &k in order.iter().take(GUESSES.min(r)) {
        let mut v = vec![0.0; r];
        v[k] = 1.0;
        images.push(apply(&v)?);
        basis.push(v);
    }
    let mut best = (f64::INFINITY, vec![0.0; r]);
    for _ in 0..=ITERATIONS {
        ctx.check_cancelled()?;
        let k = basis.len();
        let mut projected = Matrix::square(k);
        for a in 0..k {
            for b in 0..k {
                let value = 0.5 * dot(&basis[a], &images[b]) + 0.5 * dot(&basis[b], &images[a]);
                projected.set(a, b, value);
            }
        }
        let (values, vectors) = linalg::eigh(ctx, &projected)?;
        let theta = values[0];
        let mut x = vec![0.0; r];
        let mut image = vec![0.0; r];
        for a in 0..k {
            let y = vectors.get(a, 0);
            for i in 0..r {
                x[i] += y * basis[a][i];
                image[i] += y * images[a][i];
            }
        }
        let residual: Vec<f64> = image.iter().zip(&x).map(|(h, v)| h - theta * v).collect();
        best = (theta, x);
        if norm(&residual) <= RESIDUAL * theta.abs().max(1.0) || basis.len() >= r {
            break;
        }
        let mut t: Vec<f64> = residual
            .iter()
            .zip(&diagonal)
            .map(|(res, d)| {
                let shift = d - theta;
                let shift = if shift.abs() < 1e-3 {
                    1e-3_f64.copysign(shift)
                } else {
                    shift
                };
                -res / shift
            })
            .collect();
        for _ in 0..2 {
            for v in &basis {
                let overlap = dot(v, &t);
                for (ti, vi) in t.iter_mut().zip(v) {
                    *ti -= overlap * vi;
                }
            }
        }
        let length = norm(&t);
        if length < 1e-8 {
            break;
        }
        for ti in &mut t {
            *ti /= length;
        }
        images.push(apply(&t)?);
        basis.push(t);
    }
    let (value, vector) = best;
    Ok(Probe {
        value,
        vector,
        evaluations,
    })
}
