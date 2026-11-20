//! Bounded restarted GMRES on the existing spin-rotation vector space.

use super::{MAX_ITERATIONS, RESTART, TOLERANCE, numeric};
use crate::soscf::{self, Rotation};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

// Numerical preconditioning only: no level shift is added to the operator.
const DIAGONAL_FLOOR: f64 = 0.05;

pub(super) fn solve(
    ctx: &Ctx,
    rhs: &Rotation,
    diagonal: &Rotation,
    apply: impl Fn(&Rotation) -> Result<Rotation>,
) -> Result<(Rotation, usize, f64)> {
    check(ctx, rhs, rhs)?;
    check(ctx, diagonal, rhs)?;
    let target = soscf::norm(rhs);
    if !target.is_finite() {
        return Err(numeric("nonfinite perturbation norm"));
    }
    let mut solution = soscf::zeros_like(rhs);
    if target == 0.0 {
        return Ok((solution, 0, 0.0));
    }
    let mut residual = rhs.clone();
    let mut iterations = 0;
    while iterations < MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let mut cycle = Cycle::new(&residual)?;
        for j in 0..RESTART.min(MAX_ITERATIONS - iterations) {
            let preconditioned = precondition(&cycle.basis[j], diagonal)?;
            let image = apply(&preconditioned)?;
            check(ctx, &image, rhs)?;
            let breakdown = cycle.advance(ctx, j, image)?;
            iterations += 1;
            if cycle.g[j + 1].abs() / target <= TOLERANCE
                || breakdown
                || j + 1 == RESTART
                || iterations == MAX_ITERATIONS
            {
                solution = cycle.update(ctx, j + 1, solution, diagonal)?;
                let image = apply(&solution)?;
                check(ctx, &image, rhs)?;
                residual = soscf::axpy(rhs, -1.0, &image)?;
                let relative = soscf::norm(&residual) / target;
                if !relative.is_finite() {
                    return Err(numeric("nonfinite true residual"));
                }
                if relative <= TOLERANCE {
                    ctx.check_cancelled()?;
                    return Ok((solution, iterations, relative));
                }
                if breakdown {
                    return Err(numeric(&format!(
                        "Krylov breakdown before true residual convergence after {iterations} iterations; rhs norm {target:.6e}, true relative residual {relative:.6e}"
                    )));
                }
                break;
            }
        }
    }
    Err(numeric(&format!(
        "GMRES did not converge in {MAX_ITERATIONS} iterations; true relative residual {:.3e}",
        soscf::norm(&residual) / target
    )))
}

struct Cycle {
    basis: Vec<Rotation>,
    h: [[f64; RESTART]; RESTART + 1],
    cosine: [f64; RESTART],
    sine: [f64; RESTART],
    g: [f64; RESTART + 1],
}

impl Cycle {
    fn new(residual: &Rotation) -> Result<Self> {
        let beta = soscf::norm(residual);
        if !beta.is_finite() || beta <= 0.0 {
            return Err(numeric("invalid restart residual"));
        }
        let mut basis = Vec::with_capacity(RESTART + 1);
        basis.push(scale(residual, 1.0 / beta));
        let mut g = [0.0; RESTART + 1];
        g[0] = beta;
        Ok(Self {
            basis,
            h: [[0.0; RESTART]; RESTART + 1],
            cosine: [0.0; RESTART],
            sine: [0.0; RESTART],
            g,
        })
    }

    fn advance(&mut self, ctx: &Ctx, j: usize, mut image: Rotation) -> Result<bool> {
        let initial = soscf::norm(&image);
        if !initial.is_finite() {
            return Err(numeric("nonfinite Arnoldi image norm"));
        }
        // Two fixed-order modified Gram–Schmidt passes limit loss of
        // orthogonality. No reduction depends on work stealing or thread count.
        for _ in 0..2 {
            for i in 0..=j {
                ctx.check_cancelled()?;
                let coefficient = soscf::dot(&self.basis[i], &image);
                self.h[i][j] += coefficient;
                image = soscf::axpy(&image, -coefficient, &self.basis[i])?;
            }
        }
        let next = soscf::norm(&image);
        if !next.is_finite() {
            return Err(numeric("nonfinite Arnoldi remainder"));
        }
        self.h[j + 1][j] = next;
        let breakdown = next <= 32.0 * f64::EPSILON * initial;
        if !breakdown {
            self.basis.push(scale(&image, 1.0 / next));
        }
        for i in 0..j {
            let upper = self.cosine[i] * self.h[i][j] + self.sine[i] * self.h[i + 1][j];
            self.h[i + 1][j] = -self.sine[i] * self.h[i][j] + self.cosine[i] * self.h[i + 1][j];
            self.h[i][j] = upper;
        }
        let length = self.h[j][j].hypot(self.h[j + 1][j]);
        if !length.is_finite() || length <= 0.0 {
            return Err(numeric("singular Arnoldi least-squares problem"));
        }
        self.cosine[j] = self.h[j][j] / length;
        self.sine[j] = self.h[j + 1][j] / length;
        self.h[j][j] = length;
        self.h[j + 1][j] = 0.0;
        self.g[j + 1] = -self.sine[j] * self.g[j];
        self.g[j] *= self.cosine[j];
        Ok(breakdown)
    }

    fn update(
        &self,
        ctx: &Ctx,
        count: usize,
        mut solution: Rotation,
        diagonal: &Rotation,
    ) -> Result<Rotation> {
        let mut weights = [0.0; RESTART];
        for i in (0..count).rev() {
            let mut value = self.g[i];
            for (j, &weight) in weights.iter().enumerate().take(count).skip(i + 1) {
                value -= self.h[i][j] * weight;
            }
            if self.h[i][i] == 0.0 {
                return Err(numeric("singular Krylov back substitution"));
            }
            weights[i] = value / self.h[i][i];
            if !weights[i].is_finite() {
                return Err(numeric("nonfinite Krylov coefficient"));
            }
        }
        for (i, &weight) in weights.iter().enumerate().take(count) {
            ctx.check_cancelled()?;
            solution = soscf::axpy(&solution, weight, &precondition(&self.basis[i], diagonal)?)?;
        }
        check(ctx, &solution, &self.basis[0])?;
        Ok(solution)
    }
}

fn scale(vector: &Rotation, factor: f64) -> Rotation {
    vector
        .iter()
        .map(|block| soscf::scaled(block, factor))
        .collect()
}

fn precondition(vector: &Rotation, diagonal: &Rotation) -> Result<Rotation> {
    vector
        .iter()
        .zip(diagonal)
        .map(|(v, d)| {
            let values = v
                .as_slice()
                .iter()
                .zip(d.as_slice())
                .map(|(&v, &d)| {
                    let denominator = if d < 0.0 {
                        -d.abs().max(DIAGONAL_FLOOR)
                    } else {
                        d.max(DIAGONAL_FLOOR)
                    };
                    v / denominator
                })
                .collect();
            Matrix::from_col_major(v.rows(), v.cols(), values)
        })
        .collect()
}

fn check(ctx: &Ctx, vector: &Rotation, shape: &Rotation) -> Result<()> {
    ctx.check_cancelled()?;
    if vector.len() != shape.len() {
        return Err(numeric("wrong spin-vector block count"));
    }
    for (v, s) in vector.iter().zip(shape) {
        if v.rows() != s.rows() || v.cols() != s.cols() {
            return Err(numeric("wrong spin-vector block shape"));
        }
        for chunk in v.as_slice().chunks(8192) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|x| !x.is_finite()) {
                return Err(numeric("nonfinite spin-vector entry"));
            }
        }
    }
    Ok(())
}
