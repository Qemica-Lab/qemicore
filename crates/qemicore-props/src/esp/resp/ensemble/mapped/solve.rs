//! Weighted grouped normal equations and the existing native bordered solver.
use super::{
    Ctx, MAX_VARIABLES, Molecule, Result, Samples, Site, Stage, constraints, invalid, numeric, resp,
};
use qemicore_tensor::{dense::Matrix, reduce};

pub(super) struct Layout {
    map: Vec<Option<usize>>,
    heavy: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

impl Layout {
    pub(super) fn new(
        mols: &[&Molecule],
        weights: &[f64],
        free: Option<&[Site]>,
        classes: &[Vec<Site>],
    ) -> Result<Self> {
        let n = mols[0].atoms.len();
        let count = n * mols.len();
        let mut representative: Vec<_> = (0..count).collect();
        for group in classes {
            let first = group[0].conformer * n + group[0].atom;
            for s in group {
                representative[s.conformer * n + s.atom] = first;
            }
        }
        let mut selected = vec![free.is_none(); count];
        if let Some(free) = free {
            for s in free {
                selected[s.conformer * n + s.atom] = true;
            }
        }
        let mut map = vec![None; count];
        let mut heavy = Vec::new();
        for i in 0..count {
            if !selected[i] {
                continue;
            }
            let group = if let Some(g) = map[representative[i]] {
                g
            } else {
                if heavy.len() == MAX_VARIABLES {
                    return Err(invalid(
                        "mapped",
                        "a stage exceeds 512 independent variables",
                    ));
                }
                heavy.push(0.0);
                heavy.len() - 1
            };
            map[i] = Some(group);
            if mols[i / n].atoms[i % n].z != 1 {
                heavy[group] += weights[i / n];
            }
        }
        let mut rows = vec![vec![0.0; heavy.len()]; mols.len()];
        for (i, group) in map.iter().enumerate() {
            if let Some(g) = group {
                rows[i / n][*g] += 1.0;
            }
        }
        Ok(Self { map, heavy, rows })
    }

    pub(super) fn variables(&self) -> usize {
        self.heavy.len()
    }

    fn normal(
        &self,
        ctx: &Ctx,
        samples: &[Samples<'_>],
        weights: &[f64],
        previous: &[Vec<f64>],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let m = self.variables();
        let n = samples[0].molecule.atoms.len();
        let mut normal = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        let mut targets = Vec::with_capacity(samples.len());
        for (c, (s, &weight)) in samples.iter().zip(weights).enumerate() {
            ctx.check_cancelled()?;
            let (a, b) = resp::normal_equations(ctx, s.molecule, s.points, s.potential)?;
            let mut target = f64::from(s.molecule.charge);
            for i in 0..n {
                if let Some(g) = self.map[c * n + i] {
                    rhs[g] += weight * b[i];
                    for j in 0..n {
                        if let Some(h) = self.map[c * n + j] {
                            normal[g * m + h] += weight * a[i * n + j];
                        } else {
                            rhs[g] -= weight * a[i * n + j] * previous[c][j];
                        }
                    }
                } else {
                    target -= previous[c][i];
                }
            }
            targets.push(target);
        }
        if normal
            .iter()
            .chain(&rhs)
            .chain(&targets)
            .any(|v| !v.is_finite())
        {
            return Err(numeric("nonfinite mapped normal equations"));
        }
        Ok((normal, rhs, targets))
    }
}

pub(super) fn run(
    ctx: &Ctx,
    samples: &[Samples<'_>],
    weights: &[f64],
    layout: &Layout,
    previous: &[Vec<f64>],
    strength: f64,
) -> Result<Stage> {
    let m = layout.variables();
    let (normal, rhs, targets) = layout.normal(ctx, samples, weights, previous)?;
    let constraints = constraints::reduce(ctx, &layout.rows, &targets)?;
    let rank = constraints.rows.len();
    let dimension = m + rank;
    let mut bordered_rhs = rhs.clone();
    bordered_rhs.extend_from_slice(&constraints.targets);
    let mut q = vec![0.0_f64; m];
    for iteration in 1..=crate::esp::RESP_MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let mut bordered = Matrix::zeros(dimension, dimension);
        for i in 0..m {
            for j in 0..m {
                bordered.set(i, j, normal[i * m + j]);
            }
            bordered.set(
                i,
                i,
                normal[i * m + i] + strength * layout.heavy[i] / q[i].hypot(resp::WIDTH),
            );
        }
        for (k, row) in constraints.rows.iter().enumerate() {
            for (i, &v) in row.iter().enumerate() {
                bordered.set(i, m + k, v);
                bordered.set(m + k, i, v);
            }
        }
        let (solution, conditioning) = crate::esp::solve_symmetric(ctx, &bordered, &bordered_rhs)?;
        if !conditioning.is_finite() || solution.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite mapped constrained solution"));
        }
        let moved = q
            .iter()
            .zip(&solution)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        q.copy_from_slice(&solution[..m]);
        let stationarity = (0..m).fold(0.0_f64, |worst, i| {
            let aq: f64 = (0..m).map(|j| normal[i * m + j] * q[j]).sum();
            let penalty = strength * layout.heavy[i] * q[i] / q[i].hypot(resp::WIDTH);
            let lambda: f64 = constraints
                .rows
                .iter()
                .enumerate()
                .map(|(k, row)| row[i] * solution[m + k])
                .sum();
            let residual = (aq - rhs[i] + penalty + lambda).abs()
                / (1.0 + aq.abs() + rhs[i].abs() + lambda.abs());
            if residual.is_finite() {
                worst.max(residual)
            } else {
                f64::INFINITY
            }
        });
        if iteration > 1 && moved < crate::esp::RESP_TOLERANCE && stationarity <= 1e-9 {
            let n = samples[0].molecule.atoms.len();
            let charges: Vec<Vec<f64>> = previous
                .iter()
                .enumerate()
                .map(|(c, old)| {
                    old.iter()
                        .enumerate()
                        .map(|(i, &fixed)| layout.map[c * n + i].map_or(fixed, |g| q[g]))
                        .collect()
                })
                .collect();
            let charge_residuals: Vec<_> = charges
                .iter()
                .zip(samples)
                .map(|(q, s)| reduce::sum(q) - f64::from(s.molecule.charge))
                .collect();
            if charge_residuals.iter().zip(samples).any(|(r, s)| {
                !r.is_finite() || r.abs() > 1e-9 * (1.0 + f64::from(s.molecule.charge).abs())
            }) {
                return Err(numeric(
                    "original mapped conformer charge constraint did not converge",
                ));
            }
            return Ok(Stage {
                charges,
                iterations: iteration,
                conditioning: Some(conditioning),
                variables: m,
                constraint_rank: rank,
                stationarity,
                charge_residuals,
                rms: 0.0,
                relative_rms: 0.0,
            });
        }
    }
    Err(numeric(
        "mapped restrained fit did not converge in 100 iterations",
    ))
}
