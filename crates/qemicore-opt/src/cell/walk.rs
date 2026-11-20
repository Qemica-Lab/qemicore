//! The cycle loop of the cell relaxation.
//!
//! The same shape as [`crate::rfo`]'s: project, solve the rational-function
//! problem, backtrack along the direction until the enthalpy falls, update the
//! Hessian from the step actually taken. What differs is the coordinates, the
//! restoration of curved constraints after each trial, the outer loop over
//! reference lattices, and the check before every evaluation that supplied
//! symmetry operations still hold (see [`super::constraints`]).

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::chart::{Chart, Configuration, IDENTITY, Mat3, apply, from_six, inverse, product};
use super::constraints::{SYMMETRY_TOLERANCE, Subspace};
use super::{
    Parameters, ReferenceJump, Relaxed, Request, Sample, Settings, Step, StepKind, Stop, invalid,
    max_difference, numeric,
};
use crate::rfo;

/// One evaluated structure.
struct Point {
    q: Vec<f64>,
    configuration: Configuration,
    sample: Sample,
    enthalpy: f64,
    gradient: Vec<f64>,
}

/// The convergence measures of a point, and what the constraints hold back.
struct Measures {
    max_force: f64,
    max_stress: f64,
    held_force: f64,
    held_stress: f64,
}

struct Walk<'a, F> {
    chart: &'a Chart,
    space: &'a Subspace,
    settings: &'a Settings,
    callback: &'a F,
    hessian: Matrix<f64>,
    trust: f64,
    reference: Mat3,
    macro_cycle: usize,
    evaluations: usize,
    fixed_reference: Option<bool>,
    history: Vec<Step>,
    /// Largest symmetry drift of any structure evaluated, Bohr.
    symmetry_drift: f64,
}

pub(super) fn relax<F>(
    ctx: &Ctx,
    chart: &Chart,
    space: &Subspace,
    settings: &Settings,
    callback: &F,
) -> Result<Relaxed>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    let n = chart.dimension();
    // In the scaled coordinates the model is one curvature on both blocks;
    // see the parent module for why.
    let mut hessian = Matrix::zeros(n, n);
    for i in 0..n {
        hessian.set(i, i, settings.atomic_curvature);
    }
    let mut walk = Walk {
        chart,
        space,
        settings,
        callback,
        hessian,
        trust: settings.trust_radius,
        reference: chart.reference(),
        macro_cycle: 0,
        evaluations: 0,
        fixed_reference: None,
        history: Vec::new(),
        symmetry_drift: 0.0,
    };
    let mut point = walk.evaluate(ctx, chart.origin())?;
    let mut steps = 0_usize;
    let mut jump: Option<ReferenceJump> = None;
    let stop = loop {
        let measures = walk.measures(&point)?;
        let kind = if walk.macro_cycle == 0 {
            StepKind::Start
        } else {
            StepKind::Rereference
        };
        let change = jump.map_or(0.0, |j| j.energy);
        walk.record(kind, &point, &measures, change, 0.0, 0, false);
        // No step has been taken at this reference yet, so only the forces
        // and the stress can be tested: a structure handed in relaxed costs
        // one evaluation.
        let mut converged =
            measures.max_force <= settings.max_force && measures.max_stress <= settings.max_stress;
        while !converged && steps < settings.max_cycles {
            ctx.check_cancelled()?;
            let record = walk.advance(ctx, &mut point)?;
            steps += 1;
            converged = record.max_force <= settings.max_force
                && record.max_stress <= settings.max_stress
                && record.enthalpy_change.abs() <= settings.energy_change
                && record.max_displacement <= settings.max_displacement;
            ctx.partial(
                Some(u64::try_from(steps).unwrap_or(u64::MAX)),
                Some(record.enthalpy),
                None,
                Detail::OptCycle {
                    energy: record.enthalpy,
                    max_force: record.max_force,
                    max_displacement: record.max_displacement,
                },
            );
        }
        if !converged {
            break Stop::CycleLimit;
        }
        if !point.sample.fixed_reference {
            break Stop::Converged;
        }
        if mismatch(&point.configuration.lattice, &walk.reference)? <= settings.reference_tolerance
        {
            break Stop::Converged;
        }
        if walk.macro_cycle + 1 == settings.max_macro_cycles {
            break Stop::MacroCycleLimit;
        }
        // The basis the engine holds no longer belongs to this cell: ask for
        // the same structure at its own lattice and relax again from there.
        walk.reference = point.configuration.lattice;
        walk.macro_cycle += 1;
        let fresh = walk.evaluate(ctx, point.q.clone())?;
        jump = Some(ReferenceJump {
            energy: fresh.sample.energy - point.sample.energy,
            max_force: fresh
                .sample
                .forces
                .iter()
                .flatten()
                .zip(point.sample.forces.iter().flatten())
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs())),
            max_stress: max_difference(&fresh.sample.stress, &point.sample.stress),
        });
        point = fresh;
    };
    walk.finish(point, stop, jump)
}

impl<F> Walk<'_, F>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    /// Call the closure at `q` and assemble the enthalpy and its gradient.
    fn evaluate(&mut self, ctx: &Ctx, q: Vec<f64>) -> Result<Point> {
        ctx.check_cancelled()?;
        let configuration = self.chart.configuration(&q)?;
        // Before the closure sees it: a structure off its group is never
        // evaluated, let alone symmetrised back.
        if let Some(drift) = self.space.symmetry_drift(&configuration) {
            if drift.size > SYMMETRY_TOLERANCE {
                let place = drift
                    .atom
                    .map_or_else(|| "the lattice".to_string(), |atom| format!("atom {atom}"));
                return Err(numeric(&format!(
                    "the structure left its symmetry during the walk: under operation {} \
                     {place} moved {:e} Bohr off its image (tolerance {SYMMETRY_TOLERANCE:e}) \
                     after {} evaluations; the walk stops rather than symmetrise it back",
                    drift.operation, drift.size, self.evaluations
                )));
            }
            self.symmetry_drift = self.symmetry_drift.max(drift.size);
        }
        let sample = (self.callback)(
            ctx,
            &Request {
                lattice: configuration.lattice,
                fractional: &configuration.fractional,
                reference: self.reference,
                macro_cycle: self.macro_cycle,
            },
        )?;
        ctx.check_cancelled()?;
        self.evaluations += 1;
        let finite = sample.energy.is_finite()
            && sample.forces.iter().flatten().all(|x| x.is_finite())
            && sample.stress.iter().flatten().all(|x| x.is_finite());
        if !finite {
            return Err(numeric(
                "the closure returned a non-finite energy, force or stress",
            ));
        }
        let stress = &sample.stress;
        let asymmetry = (stress[0][1] - stress[1][0])
            .abs()
            .max((stress[0][2] - stress[2][0]).abs())
            .max((stress[1][2] - stress[2][1]).abs());
        if asymmetry > self.settings.max_stress {
            return Err(numeric(
                "the closure returned a stress whose antisymmetric part exceeds the stress \
                 threshold; it is not the strain derivative of a rotation-invariant energy",
            ));
        }
        if *self.fixed_reference.get_or_insert(sample.fixed_reference) != sample.fixed_reference {
            return Err(invalid(
                "cell.fixed_reference",
                "the closure changed its fixed_reference flag during the run".into(),
            ));
        }
        let gradient = self.chart.gradient(&q, &sample, self.settings.pressure)?;
        let enthalpy = sample.energy + self.settings.pressure * configuration.volume;
        Ok(Point {
            q,
            configuration,
            sample,
            enthalpy,
            gradient,
        })
    }

    /// Largest Cartesian force component of the atomic block of a gradient.
    fn force_size(point: &Point, gradient: &[f64]) -> Result<f64> {
        // ∂E/∂u = −F f, so f = −F⁻¹ ∂E/∂u; the sign does not matter here.
        let back = inverse(&point.configuration.deformation)
            .ok_or_else(|| numeric("singular deformation"))?;
        let atoms = gradient.len() - 6;
        Ok(gradient[..atoms].chunks_exact(3).fold(0.0_f64, |m, g| {
            apply(&back, [g[0], g[1], g[2]])
                .iter()
                .fold(m, |m, x| m.max(x.abs()))
        }))
    }

    /// Largest component of the cell block of a gradient as a stress.
    ///
    /// The block is `G = Ω sym(S F⁻¹)` for some stress `S`; it is mapped back
    /// as `sym(G F) / Ω`. That is `S` exactly when `S` or `F` is isotropic —
    /// the pressure a held volume holds back comes out as that pressure — and
    /// `S` to second order in the strain otherwise, where `G / Ω` alone would
    /// be off in first order.
    fn stress_size(&self, point: &Point, gradient: &[f64]) -> f64 {
        let cell = gradient.len() - 6;
        let scale = self.chart.cell_length() / point.configuration.volume;
        let mapped = product(
            &from_six(&gradient[cell..]),
            &point.configuration.deformation,
        );
        super::chart::to_six(&mapped)
            .iter()
            .enumerate()
            .fold(0.0_f64, |size, (k, x)| {
                // Undo the √2 the six-vector carries on its off-diagonals.
                let weight = if k < 3 {
                    1.0
                } else {
                    std::f64::consts::FRAC_1_SQRT_2
                };
                size.max((scale * weight * x).abs())
            })
    }

    fn measures(&self, point: &Point) -> Result<Measures> {
        let projector = self.space.projector(self.chart, &point.q)?;
        self.measures_with(&projector, point)
    }

    fn measures_with(&self, projector: &Matrix<f64>, point: &Point) -> Result<Measures> {
        let free = multiply(projector, &point.gradient);
        let held: Vec<f64> = point
            .gradient
            .iter()
            .zip(&free)
            .map(|(g, f)| g - f)
            .collect();
        Ok(Measures {
            max_force: Self::force_size(point, &free)?,
            max_stress: self.stress_size(point, &free),
            held_force: Self::force_size(point, &held)?,
            held_stress: self.stress_size(point, &held),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        kind: StepKind,
        point: &Point,
        measures: &Measures,
        enthalpy_change: f64,
        max_displacement: f64,
        rejected: usize,
        hessian_updated: bool,
    ) -> Step {
        let step = Step {
            kind,
            macro_cycle: self.macro_cycle,
            energy: point.sample.energy,
            enthalpy: point.enthalpy,
            enthalpy_change,
            lattice: point.configuration.lattice,
            volume: point.configuration.volume,
            max_force: measures.max_force,
            max_stress: measures.max_stress,
            max_displacement,
            trust_radius: self.trust,
            rejected,
            hessian_updated,
        };
        self.history.push(step);
        step
    }

    /// One accepted step from `point`, which is replaced by where it led.
    fn advance(&mut self, ctx: &Ctx, point: &mut Point) -> Result<Step> {
        let chart = self.chart;
        let cell = chart.dimension() - 6;
        let projector = self.space.projector(chart, &point.q)?;
        let internal = multiply(&projector, &point.gradient);
        let conditioned = condition(&projector, &self.hessian)?;
        let direction = multiply(&projector, &rfo::rfo_step(ctx, &conditioned, &internal)?);
        let full = rfo::norm(&direction);
        if !full.is_finite() {
            return Err(numeric("non-finite rational-function direction"));
        }
        let strain = from_six(&direction[cell..])
            .iter()
            .flatten()
            .fold(0.0_f64, |m, x| m.max(x.abs()))
            / chart.cell_length();

        let mut rejected = 0_usize;
        let (trial, step, change) = loop {
            ctx.check_cancelled()?;
            let mut scale = if full > self.trust {
                self.trust / full
            } else {
                1.0
            };
            if strain * scale > self.settings.max_strain_step {
                scale = self.settings.max_strain_step / strain;
            }
            let may_retry = rejected < rfo::MAX_REJECTIONS && self.trust > rfo::MIN_TRUST;
            let target: Vec<f64> = point
                .q
                .iter()
                .zip(&direction)
                .map(|(q, d)| q + scale * d)
                .collect();
            // A trial whose deformation is not positive definite, or whose
            // held volume cannot be restored, is a step too long: shorten it.
            let restored = match self.space.restore(chart, target) {
                Ok(q) => q,
                Err(QError::Numeric { .. }) if may_retry => {
                    self.shrink(scale * full);
                    rejected += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            // The displacement actually taken, restoration included: that is
            // what the Hessian update must pair with the gradient change.
            let step: Vec<f64> = restored.iter().zip(&point.q).map(|(a, b)| a - b).collect();
            let length = rfo::norm(&step);
            let predicted = rfo::dot(&internal, &step) + 0.5 * rfo::quadratic(&conditioned, &step);
            let trial = self.evaluate(ctx, restored)?;
            let change = trial.enthalpy - point.enthalpy;
            let ratio = if predicted < -rfo::PREDICTION_FLOOR {
                change / predicted
            } else {
                1.0
            };
            if ratio < 0.0 && may_retry {
                self.shrink(length);
                rejected += 1;
                continue;
            }
            if ratio < 0.25 {
                self.trust = (0.5 * self.trust).max(rfo::MIN_TRUST);
            } else if ratio > 0.75 && length > 0.8 * self.trust {
                self.trust = (2.0 * self.trust).min(self.settings.max_trust);
            }
            break (trial, step, change);
        };

        let difference: Vec<f64> = trial
            .gradient
            .iter()
            .zip(&point.gradient)
            .map(|(a, b)| a - b)
            .collect();
        let updated = rfo::bfgs(&mut self.hessian, &step, &multiply(&projector, &difference));
        if !self.hessian.all_finite() {
            return Err(numeric("non-finite Hessian after the update"));
        }
        let measures = self.measures(&trial)?;
        let displacement = rfo::max_abs(&step[..cell]).max(max_difference(
            &trial.configuration.lattice,
            &point.configuration.lattice,
        ));
        let record = self.record(
            StepKind::Accepted,
            &trial,
            &measures,
            change,
            displacement,
            rejected,
            updated,
        );
        *point = trial;
        Ok(record)
    }

    /// Halve the trust radius below the length of a trial that failed.
    fn shrink(&mut self, length: f64) {
        self.trust = (0.5 * self.trust.min(length)).max(rfo::MIN_TRUST);
    }

    fn finish(self, point: Point, stop: Stop, jump: Option<ReferenceJump>) -> Result<Relaxed> {
        let measures = self.measures(&point)?;
        let cell = self.chart.dimension() - 6;
        let dilation: f64 = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| self.hessian.get(cell + i, cell + j))
            .sum();
        let third = self.chart.cell_length() / 3.0;
        let volume_drift = self.space.volume_held.then(|| {
            let start = self.history[0].volume;
            self.history
                .iter()
                .fold(0.0_f64, |m, s| m.max((s.volume / start - 1.0).abs()))
        });
        let reference_mismatch = if point.sample.fixed_reference {
            Some(mismatch(&point.configuration.lattice, &self.reference)?)
        } else {
            None
        };
        Ok(Relaxed {
            lattice: point.configuration.lattice,
            parameters: Parameters::of(&point.configuration.lattice),
            volume: point.configuration.volume,
            energy: point.sample.energy,
            enthalpy: point.enthalpy,
            max_force: measures.max_force,
            max_stress: measures.max_stress,
            converged: stop == Stop::Converged,
            stop,
            evaluations: self.evaluations,
            macro_cycles: self.macro_cycle + 1,
            reference: self.reference,
            reference_mismatch,
            reference_jump: jump,
            cell_curvature: third * third * dilation / point.configuration.volume,
            constraints: self.space.report(
                self.chart,
                &point.q,
                volume_drift,
                measures.held_force,
                measures.held_stress,
                self.symmetry_drift,
            ),
            history: self.history,
            fractional: point.configuration.fractional,
            forces: point.sample.forces,
            stress: point.sample.stress,
        })
    }
}

/// Largest component of `R⁻¹A − 1` for lattices given as rows.
fn mismatch(lattice: &Mat3, reference: &Mat3) -> Result<f64> {
    let back = inverse(reference).ok_or_else(|| numeric("singular reference lattice"))?;
    Ok(max_difference(&product(&back, lattice), &IDENTITY))
}

fn multiply(matrix: &Matrix<f64>, vector: &[f64]) -> Vec<f64> {
    let n = vector.len();
    let mut out = vec![0.0; n];
    // Column-major storage: accumulate column by column.
    for (j, x) in vector.iter().enumerate() {
        if *x == 0.0 {
            continue;
        }
        for (o, m) in out.iter_mut().zip(matrix.column(j)) {
            *o += m * x;
        }
    }
    out
}

/// `P H P + stiffness·(I − P)`, symmetrised.
///
/// The held directions get a positive curvature so the augmented matrix stays
/// well conditioned; the gradient has no component along them, so any positive
/// value gives the same step, as [`rfo::RIGID_STIFFNESS`] records. No
/// curvature floor is added inside the free subspace: the model Hessian is
/// positive on every coordinate here, unlike the molecular one.
fn condition(projector: &Matrix<f64>, hessian: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = projector.rows();
    let mut out = projector.matmul(hessian)?.matmul(projector)?;
    for i in 0..n {
        for j in 0..n {
            let identity = f64::from(u8::from(i == j));
            let value = out.get(i, j) + rfo::RIGID_STIFFNESS * (identity - projector.get(i, j));
            out.set(i, j, value);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (out.get(i, j) + out.get(j, i));
            out.set(i, j, mean);
            out.set(j, i, mean);
        }
    }
    Ok(out)
}
