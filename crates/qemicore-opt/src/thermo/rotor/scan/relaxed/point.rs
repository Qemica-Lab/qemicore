use super::{
    Angle, Ctx, Energy, Molecule, Optimization, Point, QError, Result, Settings, Topology, finite,
    geometry, internal, invalid, optimizer_bytes, rfo,
};
use crate::{Constraint, Constraints};
use std::cell::Cell;

pub(super) fn validate(
    molecule: &Molecule,
    topology: &Topology,
    torsion: [usize; 4],
) -> Result<()> {
    if !(4..=internal::MAX_ATOMS).contains(&molecule.len())
        || torsion.iter().any(|&i| i >= molecule.len())
        || (0..4).any(|i| torsion[i + 1..].contains(&torsion[i]))
        || torsion.windows(2).any(|p| {
            !topology
                .bonds()
                .iter()
                .any(|b| b.atoms == [p[0], p[1]] || b.atoms == [p[1], p[0]])
        })
    {
        return Err(invalid(
            "expected 4..=32 atoms and four distinct bonded torsion atoms",
        ));
    }
    Ok(())
}

pub(super) struct Sampler<'a, F> {
    pub(super) ctx: &'a Ctx,
    pub(super) molecule: &'a Molecule,
    pub(super) topology: &'a Topology,
    pub(super) torsion: [usize; 4],
    pub(super) masses_u: &'a [f64],
    pub(super) settings: Settings,
    pub(super) resolution: Option<internal::optimizer::resolution::Settings>,
    pub(super) energy_gradient: F,
}

impl<F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>> Sampler<'_, F> {
    pub(super) fn at(&self, displacement: Angle, reference: Option<Energy>) -> Result<Point> {
        self.ctx.check_cancelled()?;
        let seed = geometry::run(
            self.ctx,
            self.molecule,
            self.topology,
            [self.torsion[1], self.torsion[2]],
            self.masses_u,
            displacement,
        )?
        .molecule;
        let mut held = Constraint::Dihedral {
            atoms: self.torsion,
            target: 0.,
        };
        let value = finite(held.value(&seed))?;
        let target = if value <= -std::f64::consts::PI {
            std::f64::consts::PI
        } else {
            value
        };
        if let Constraint::Dihedral { target: value, .. } = &mut held {
            *value = target;
        }
        let constraints = Constraints::new(vec![held], &seed)?;
        let bonds: Vec<_> = self.topology.bonds().iter().map(|b| b.atoms).collect();
        let coordinates = internal::Coordinates::from_bonds(self.ctx, &seed, &bonds)?;
        let ctx = self.ctx.reserve_memory(optimizer_bytes(self.settings)?)?;
        let initial_energy = Cell::new(None);
        let callback = |child: &Ctx, mol: &Molecule| {
            let value = self.evaluate(child, mol)?;
            if initial_energy.get().is_none() {
                initial_energy.set(Some(value.0));
            }
            Ok((value.0.as_hartree(), value.1))
        };
        let optimized = if let Some(policy) = self.resolution {
            internal::optimizer::resolution::run(
                &ctx,
                &seed,
                &coordinates,
                self.settings.optimization,
                &constraints,
                policy,
                callback,
            )?
        } else {
            internal::optimizer::run_constrained(
                &ctx,
                &seed,
                &coordinates,
                self.settings.optimization,
                &constraints,
                callback,
            )?
        };
        if !optimized.result.converged {
            return Err(nonconvergence(
                &optimized.result,
                self.settings.optimization,
            ));
        }
        let last = optimized.result.cycles.last();
        let mut point = Point {
            displacement,
            target: Angle::radians(target),
            molecule: optimized.result.molecule.clone(),
            gradient: Vec::new(),
            energy: Energy::hartree(optimized.result.energy),
            relative_energy: Energy::hartree(0.),
            optimization: Optimization {
                resolution: optimized.resolution,
                cycles: optimized.result.cycles.len(),
                evaluations: optimized.evaluations + 1,
                initial_energy: initial_energy
                    .get()
                    .ok_or_else(|| invalid("missing initial callback energy"))?,
                audit_energy_difference: Energy::hartree(0.),
                max_force: 0.,
                rms_force: 0.,
                max_displacement: last.map_or(0., |c| c.max_displacement),
                rms_displacement: last.map_or(0., |c| c.rms_displacement),
                constraint_error: Angle::radians(0.),
            },
        };
        // Release optimizer-returned storage before the full projector admission.
        drop(optimized);
        self.audit(&ctx, &seed, &coordinates, &constraints, &mut point)?;
        point.relative_energy = Energy::hartree(finite(
            point.energy.as_hartree() - reference.unwrap_or(point.energy).as_hartree(),
        )?);
        self.ctx.check_cancelled()?;
        Ok(point)
    }

    fn evaluate(&self, ctx: &Ctx, molecule: &Molecule) -> Result<(Energy, Vec<[f64; 3]>)> {
        let callback = ctx.reserve_memory(self.settings.scan.callback_workspace_bytes)?;
        let (energy, gradient) = (self.energy_gradient)(&callback, molecule)?;
        ctx.check_cancelled()?;
        rfo::check_length(&gradient, molecule.len())?;
        finite(energy.as_hartree())?;
        for &value in gradient.iter().flatten() {
            finite(value)?;
        }
        Ok((energy, gradient))
    }

    fn audit(
        &self,
        ctx: &Ctx,
        seed: &Molecule,
        coordinates: &internal::Coordinates,
        constraints: &Constraints,
        point: &mut Point,
    ) -> Result<()> {
        let modes = internal::optimizer::constrained_modes(
            ctx,
            seed,
            coordinates,
            constraints,
            &point.molecule,
        )?;
        let (energy, gradient) = self.evaluate(ctx, &point.molecule)?;
        let difference = finite(energy.as_hartree() - point.energy.as_hartree())?.abs();
        if difference > self.settings.scan.tolerance.as_hartree() {
            return Err(QError::TargetUnreachable {
                target: "consistent relaxed-point optimizer and audit energies".into(),
                achieved: difference.to_string(),
            });
        }
        let mut force = rfo::flatten(&gradient);
        modes.purge(&mut force);
        let maximum = finite(rfo::max_abs(&force))?;
        let rms = finite(rfo::rms(&force))?;
        if maximum > self.settings.optimization.max_force
            || rms > self.settings.optimization.rms_force
        {
            return Err(QError::TargetUnreachable {
                target: "fresh relaxed-point projected force convergence".into(),
                achieved: format!("maximum {maximum}, RMS {rms}"),
            });
        }
        let error = finite(constraints.items()[0].residual(&point.molecule))?.abs();
        if error > crate::constraints::ENFORCE_TOLERANCE {
            return Err(QError::TargetUnreachable {
                target: "relaxed-point dihedral constraint".into(),
                achieved: error.to_string(),
            });
        }
        point.energy = energy;
        point.gradient = gradient;
        point.optimization.audit_energy_difference = Energy::hartree(difference);
        point.optimization.max_force = maximum;
        point.optimization.rms_force = rms;
        point.optimization.constraint_error = Angle::radians(error);
        Ok(())
    }
}

fn nonconvergence(result: &rfo::Optimized, settings: rfo::Settings) -> QError {
    QError::OptNoConvergence {
        cycles: u32::try_from(result.cycles.len()).unwrap_or(u32::MAX),
        max_force: result.max_force,
        force_threshold: settings.max_force,
        max_displacement: result.cycles.last().map_or(0., |c| c.max_displacement),
        displacement_threshold: settings.max_displacement,
    }
}
