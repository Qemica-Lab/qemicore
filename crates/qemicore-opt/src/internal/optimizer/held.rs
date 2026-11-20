//! Analytic held-coordinate equations and their null space in the fixed chart.
use super::{
    Chart, Coordinates, Ctx, Frame, MAX_FIT_CORRECTIONS, Matrix, Molecule, QError, Result, frame,
    invalid, numeric, rfo,
};
use crate::internal::Primitive;
use crate::{Constraint, Constraints};

pub(super) struct Held {
    pub(super) primitives: Vec<Primitive>,
    targets: Vec<f64>,
}

pub(super) struct Tangent {
    pub(super) basis: Matrix<f64>,
    pub(super) rows: Vec<Vec<f64>>,
}

impl Held {
    pub(super) fn new(constraints: &Constraints, mol: &Molecule) -> Result<Self> {
        if constraints.items().len() > 3 * mol.len() {
            return Err(invalid(
                "too many held coordinates for the Cartesian dimension",
            ));
        }
        Constraints::new(constraints.items().to_vec(), mol)?;
        let primitives = constraints
            .items()
            .iter()
            .map(|c| match *c {
                Constraint::Bond { atoms, .. } => Primitive::Bond(atoms),
                Constraint::Angle { atoms, .. } => Primitive::Angle(atoms),
                Constraint::Dihedral { atoms, .. } => Primitive::Dihedral(atoms),
            })
            .collect::<Vec<_>>();
        let targets = constraints
            .items()
            .iter()
            .map(Constraint::target)
            .collect::<Vec<_>>();
        for (p, &target) in primitives.iter().zip(&targets) {
            p.validate_target(target)?;
            p.evaluate(mol, None)?;
        }
        Ok(Self {
            primitives,
            targets,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.primitives.len()
    }

    pub(super) fn residual(&self, ctx: &Ctx, mol: &Molecule) -> Result<Vec<f64>> {
        self.primitives
            .iter()
            .zip(&self.targets)
            .map(|(p, &target)| {
                ctx.check_cancelled()?;
                Ok(p.difference(target, p.evaluate(mol, None)?.value))
            })
            .collect()
    }

    pub(super) fn rows(&self, ctx: &Ctx, mol: &Molecule) -> Result<Matrix<f64>> {
        let mut rows = Matrix::zeros(self.len(), 3 * mol.len());
        for (i, p) in self.primitives.iter().enumerate() {
            ctx.check_cancelled()?;
            p.evaluate(mol, None)?;
            for &atom in p.atoms() {
                for k in 3 * atom..3 * atom + 3 {
                    rows.set(i, k, p.evaluate(mol, Some(k))?.derivative);
                }
            }
        }
        Ok(rows)
    }

    pub(super) fn tangent(&self, ctx: &Ctx, mol: &Molecule, current: &Frame) -> Result<Tangent> {
        let rows = self.rows(ctx, mol)?;
        let internal = product(&rows, &current.inverse);
        let (_, values, vectors) = frame::spectrum(ctx, &internal)?;
        let threshold = super::super::RANK_CUTOFF * values.iter().copied().fold(0., f64::max);
        let rank = values.iter().filter(|&&v| v > threshold).count();
        if rank != self.len() {
            return Err(invalid(
                "held coordinate rows are dependent or lost rank in the internal chart",
            ));
        }
        let mut basis = Matrix::zeros(internal.cols(), internal.cols() - rank);
        let mut column = 0;
        for (k, &v) in values.iter().enumerate() {
            if v <= threshold {
                for i in 0..basis.rows() {
                    basis.set(i, column, vectors.get(i, k));
                }
                column += 1;
            }
        }
        Ok(Tangent {
            basis,
            rows: (0..rows.rows())
                .map(|i| (0..rows.cols()).map(|j| rows.get(i, j)).collect())
                .collect(),
        })
    }

    /// Obtain a feasible start before the first energy callback. No energy
    /// monotonicity is claimed for this necessary initial constraint correction.
    pub(super) fn enforce(
        &self,
        ctx: &Ctx,
        chart: &Chart,
        coords: &Coordinates,
        start: &Molecule,
    ) -> Result<(Molecule, Frame, usize)> {
        let mut mol = start.clone();
        for iteration in 0..=MAX_FIT_CORRECTIONS {
            let current = chart.frame(ctx, coords, &mol)?;
            self.tangent(ctx, &mol, &current)?;
            let residual = self.residual(ctx, &mol)?;
            if rfo::max_abs(&residual) <= super::super::chart::FIT_TOLERANCE {
                return Ok((mol, current, iteration));
            }
            if iteration == MAX_FIT_CORRECTIONS {
                break;
            }
            let rows = self.rows(ctx, &mol)?;
            let (inverse, rank) = frame::pseudoinverse(ctx, &rows)?;
            if rank != self.len() {
                return Err(invalid("dependent held coordinate rows"));
            }
            let step = frame::multiply(&inverse, &residual, false)?;
            mol = fit_step(ctx, &mol, step, rfo::norm(&residual), |trial| {
                coords.values(ctx, trial)?;
                self.residual(ctx, trial)
            })?;
        }
        Err(numeric("initial internal constraints did not converge"))
    }

    pub(super) fn retract(
        &self,
        ctx: &Ctx,
        chart: &Chart,
        coords: &Coordinates,
        start: &Molecule,
        current: &Frame,
        direction: &[f64],
    ) -> Result<(Molecule, Frame, usize)> {
        let tangent = self.tangent(ctx, start, current)?;
        let target = frame::multiply(&tangent.basis, direction, true)?;
        let residual_at = |mol: &Molecule, values: &[f64]| -> Result<Vec<f64>> {
            let achieved = chart.difference(coords, values, &current.values)?;
            let free = frame::multiply(&tangent.basis, &achieved, true)?;
            let mut residual: Vec<_> = target.iter().zip(free).map(|(a, b)| a - b).collect();
            residual.extend(self.residual(ctx, mol)?);
            Ok(residual)
        };
        let mut mol = start.clone();
        for iteration in 0..=MAX_FIT_CORRECTIONS {
            let next = chart.frame(ctx, coords, &mol)?;
            let residual = residual_at(&mol, &next.values)?;
            // Also validate rank when an already-feasible target needs no step.
            self.tangent(ctx, &mol, &next)?;
            // A tolerance on the attained free/held residual is not a cutoff
            // for discarding a nonzero requested free displacement.
            if rfo::max_abs(&residual) <= super::super::chart::FIT_TOLERANCE
                && (iteration > 0 || target.iter().all(|v| v.abs() <= 0.))
            {
                return Ok((mol, next, iteration));
            }
            if iteration == MAX_FIT_CORRECTIONS {
                break;
            }
            let a = product(&self.rows(ctx, &mol)?, &next.inverse);
            let n = chart.rank();
            let free = tangent.basis.cols();
            let mut equations = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    equations.set(
                        i,
                        j,
                        if i < free {
                            tangent.basis.get(j, i)
                        } else {
                            a.get(i - free, j)
                        },
                    );
                }
            }
            let (inverse, rank) = frame::pseudoinverse(ctx, &equations)?;
            if rank != n {
                return Err(numeric("constrained retraction equations lost rank"));
            }
            let internal = frame::multiply(&inverse, &residual, false)?;
            let step = frame::multiply(&next.inverse, &internal, false)?;
            mol = fit_step(ctx, &mol, step, rfo::norm(&residual), |trial| {
                residual_at(trial, &coords.values(ctx, trial)?)
            })?;
        }
        Err(numeric(
            "constrained internal back-transformation did not converge",
        ))
    }
}

impl Tangent {
    pub(super) fn project(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let free = frame::multiply(&self.basis, vector, true)?;
        frame::multiply(&self.basis, &free, false)
    }

    fn reduced_hessian(&self, h: &Matrix<f64>) -> Matrix<f64> {
        let hz = product(h, &self.basis);
        let mut result = Matrix::zeros(self.basis.cols(), self.basis.cols());
        for i in 0..result.rows() {
            for j in 0..=i {
                let value = (0..h.rows())
                    .map(|k| self.basis.get(k, i) * hz.get(k, j))
                    .sum();
                result.set(i, j, value);
                result.set(j, i, value);
            }
        }
        result
    }

    pub(super) fn direction(
        &self,
        ctx: &Ctx,
        h: &Matrix<f64>,
        gradient: &[f64],
    ) -> Result<Vec<f64>> {
        if self.basis.cols() == 0 {
            return Ok(vec![0.; self.basis.rows()]);
        }
        let g = frame::multiply(&self.basis, gradient, true)?;
        let step = rfo::rfo_step(ctx, &self.reduced_hessian(h), &g)?;
        frame::multiply(&self.basis, &step, false)
    }

    pub(super) fn residue(&self, ctx: &Ctx, h: &Matrix<f64>, gradient: &[f64]) -> Result<f64> {
        if self.basis.cols() == 0 {
            return Ok(0.);
        }
        super::residue(
            ctx,
            &self.reduced_hessian(h),
            &frame::multiply(&self.basis, gradient, true)?,
        )
    }
}

fn product(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    debug_assert_eq!(a.cols(), b.rows());
    let mut result = Matrix::zeros(a.rows(), b.cols());
    for i in 0..a.rows() {
        for j in 0..b.cols() {
            result.set(i, j, (0..a.cols()).map(|k| a.get(i, k) * b.get(k, j)).sum());
        }
    }
    result
}

fn fit_step<F>(
    ctx: &Ctx,
    mol: &Molecule,
    mut step: Vec<f64>,
    score: f64,
    residual: F,
) -> Result<Molecule>
where
    F: Fn(&Molecule) -> Result<Vec<f64>>,
{
    let length = rfo::norm(&step);
    if !length.is_finite() {
        return Err(numeric("nonfinite constrained correction"));
    }
    if length > 0.3 {
        for v in &mut step {
            *v *= 0.3 / length;
        }
    }
    for _ in 0..16 {
        ctx.check_cancelled()?;
        let trial = rfo::displace(mol, &step)?;
        match residual(&trial) {
            Ok(r) if rfo::norm(&r) < score => return Ok(trial),
            Ok(_) | Err(QError::InvalidInput { .. }) => (),
            Err(error) => return Err(error),
        }
        for v in &mut step {
            *v *= 0.5;
        }
    }
    Err(numeric("constrained internal correction stalled"))
}
