//! A fixed independent chart of a redundant primitive set. Private because its
//! allocations are covered by the optimizer's lifetime reservation.
use super::{Coordinates, Primitive, RANK_CUTOFF, frame, invalid, numeric};
use crate::rfo::{displace, norm};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

pub(super) const FIT_TOLERANCE: f64 = 1e-10;
pub(super) const FIT_ITERATIONS: usize = 50;

pub(super) struct Chart {
    basis: Matrix<f64>,
}

pub(super) struct Frame {
    pub values: Vec<f64>,
    pub inverse: Matrix<f64>,
    pub non_rigid: usize,
    pub rotational_gauge: usize,
}

impl Chart {
    pub(super) fn lift_gradient(&self, gradient: &[f64]) -> Result<Vec<f64>> {
        frame::multiply(&self.basis, gradient, false)
    }

    pub(super) fn lift_hessian(&self, hessian: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.basis.matmul(hessian)?.matmul(&self.basis.transpose())
    }

    pub(super) fn lower_hessian(&self, hessian: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.basis.transpose().matmul(hessian)?.matmul(&self.basis)
    }

    pub(super) fn new(ctx: &Ctx, coordinates: &Coordinates, mol: &Molecule) -> Result<Self> {
        let primitive = coordinates.linearize(ctx, mol)?;
        if primitive.missing_degrees() != 0 || primitive.rank() == 0 {
            return Err(invalid(
                "internal optimization requires a complete non-rigid coordinate set",
            ));
        }
        let b = primitive.wilson();
        let (scale, values, vectors) = frame::spectrum(ctx, b)?;
        let threshold = RANK_CUTOFF * values.iter().copied().fold(0., f64::max);
        let mut basis = Matrix::zeros(b.rows(), primitive.rank());
        let mut column = 0;
        for (k, &value) in values.iter().enumerate() {
            if value <= threshold {
                continue;
            }
            for i in 0..b.rows() {
                let overlap: f64 = (0..b.cols()).map(|j| b.get(i, j) * vectors.get(j, k)).sum();
                basis.set(i, column, overlap / (scale * value).sqrt());
            }
            column += 1;
        }
        Ok(Self { basis })
    }

    pub(super) fn rank(&self) -> usize {
        self.basis.cols()
    }

    pub(super) fn frame(
        &self,
        ctx: &Ctx,
        coordinates: &Coordinates,
        mol: &Molecule,
    ) -> Result<Frame> {
        let primitive = coordinates.linearize(ctx, mol)?;
        if primitive.missing_degrees() != 0 {
            return Err(numeric(
                "internal coordinates no longer span the physical Cartesian subspace",
            ));
        }
        if primitive.rank() != self.rank() {
            return Err(numeric(
                "primitive rank changed during internal optimization",
            ));
        }
        let b = primitive.wilson();
        let mut wilson = Matrix::zeros(self.rank(), b.cols());
        for i in 0..self.rank() {
            ctx.check_cancelled()?;
            for j in 0..b.cols() {
                wilson.set(
                    i,
                    j,
                    (0..b.rows())
                        .map(|k| self.basis.get(k, i) * b.get(k, j))
                        .sum(),
                );
            }
        }
        let (inverse, rank) = frame::pseudoinverse(ctx, &wilson)?;
        if rank != self.rank() {
            return Err(numeric("fixed internal chart lost rank"));
        }
        Ok(Frame {
            values: primitive.values().to_vec(),
            inverse,
            non_rigid: primitive.non_rigid_degrees(),
            rotational_gauge: primitive.rotational_gauge(),
        })
    }

    pub(super) fn difference(
        &self,
        coordinates: &Coordinates,
        after: &[f64],
        before: &[f64],
    ) -> Result<Vec<f64>> {
        let primitive: Vec<_> = coordinates
            .primitives()
            .iter()
            .zip(after)
            .zip(before)
            .map(|((p, &a), &b)| p.difference(a, b))
            .collect();
        frame::multiply(&self.basis, &primitive, true)
    }

    pub(super) fn initial_hessian(&self, coordinates: &Coordinates) -> Matrix<f64> {
        // Numerical preconditioner, not a published force-field parameter set.
        let mut h = Matrix::zeros(self.rank(), self.rank());
        for i in 0..self.rank() {
            for j in 0..=i {
                let value = coordinates
                    .primitives()
                    .iter()
                    .enumerate()
                    .map(|(k, p)| {
                        let stiffness = match p {
                            Primitive::Bond(_) => 0.45,
                            Primitive::Angle(_)
                            | Primitive::ReferencedBend { .. }
                            | Primitive::AxialBend { .. }
                            | Primitive::Direction { .. } => 0.15,
                            Primitive::Dihedral(_) => 0.05,
                        };
                        stiffness * self.basis.get(k, i) * self.basis.get(k, j)
                    })
                    .sum();
                h.set(i, j, value);
                h.set(j, i, value);
            }
        }
        h
    }

    /// Fit only the independent coordinates. Unlike the primitive-target API,
    /// discarded redundant components are not promised as separate targets.
    pub(super) fn retract(
        &self,
        ctx: &Ctx,
        coordinates: &Coordinates,
        start: &Molecule,
        start_frame: &Frame,
        target: &[f64],
    ) -> Result<(Molecule, Frame, usize)> {
        let mut current = start.clone();
        let mut current_frame = Frame {
            values: start_frame.values.clone(),
            inverse: start_frame.inverse.clone(),
            non_rigid: start_frame.non_rigid,
            rotational_gauge: start_frame.rotational_gauge,
        };
        for iteration in 0..=FIT_ITERATIONS {
            ctx.check_cancelled()?;
            let achieved =
                self.difference(coordinates, &current_frame.values, &start_frame.values)?;
            let residual: Vec<f64> = target.iter().zip(&achieved).map(|(a, b)| a - b).collect();
            // FIT_TOLERANCE limits the residual after realizing a requested
            // displacement; it must not erase a small nonzero request. Take
            // at least one correction unless the requested step is zero.
            if residual.iter().all(|v| v.abs() <= FIT_TOLERANCE)
                && (iteration > 0 || target.iter().all(|v| v.abs() <= 0.))
            {
                return Ok((current, current_frame, iteration));
            }
            if iteration == FIT_ITERATIONS {
                break;
            }
            let mut step = frame::multiply(&current_frame.inverse, &residual, false)?;
            let length = norm(&step);
            if !length.is_finite() {
                return Err(numeric("nonfinite internal back-transformation step"));
            }
            if length > 0.3 {
                for v in &mut step {
                    *v *= 0.3 / length;
                }
            }
            let score = norm(&residual);
            let mut accepted = None;
            for _ in 0..16 {
                ctx.check_cancelled()?;
                let trial = displace(&current, &step)?;
                match coordinates.values(ctx, &trial) {
                    Ok(values) => {
                        let change = self.difference(coordinates, &values, &start_frame.values)?;
                        let error: Vec<_> =
                            target.iter().zip(&change).map(|(a, b)| a - b).collect();
                        if norm(&error) < score {
                            accepted = Some(trial);
                            break;
                        }
                    }
                    Err(QError::InvalidInput { .. }) => {}
                    Err(error) => return Err(error),
                }
                for v in &mut step {
                    *v *= 0.5;
                }
            }
            current = accepted
                .ok_or_else(|| numeric("independent-coordinate back-transformation stalled"))?;
            current_frame = self.frame(ctx, coordinates, &current)?;
        }
        Err(numeric(
            "independent-coordinate back-transformation did not converge",
        ))
    }
}
