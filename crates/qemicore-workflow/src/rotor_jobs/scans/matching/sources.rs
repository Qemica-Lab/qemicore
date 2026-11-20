//! Fresh primary-frame source construction; retained copies belong to the scan owner.
use super::{
    Ctx, JobSpec, Molecule, NormalMode, NormalModesBlock, Result, RotorMatchingBlock,
    RotorScanSpec, RotorTangentSource, correspondence, invalid, model_paths,
};
use crate::frequency_response;
use qemicore_common::schema::rotor::scan::matching::{
    RotorMatchingReference, RotorModelPathSource, RotorModelPaths,
};
use qemicore_opt::{
    thermo::rotor::{correspondence::paths, path},
    vibrations,
};
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod tests;

pub(super) struct Input<'a> {
    pub ctx: &'a Ctx,
    pub spec: &'a JobSpec,
    pub mol: &'a Molecule,
    pub masses: &'a [f64],
    pub waves: &'a [f64],
    pub modes: &'a [NormalMode],
    pub stored_modes: &'a NormalModesBlock,
    pub models: &'a [RotorScanSpec],
    pub primary_energy: f64,
    pub controls: correspondence::Settings,
}

struct Fresh {
    evidence: RotorMatchingReference,
    hessian: Matrix<f64>,
}

impl Input<'_> {
    pub(super) fn assess(
        self,
    ) -> Result<(correspondence::Correspondence, Option<RotorModelPaths>)> {
        let first = self
            .models
            .first()
            .ok_or_else(|| invalid("missing matching candidates"))?;
        let graph = super::super::topology(self.mol, first)?;
        if !model_paths(self.spec) {
            let axes: Vec<_> = self.models.iter().map(|m| m.axis).collect();
            return Ok((
                correspondence::run(
                    self.ctx,
                    self.mol,
                    &graph,
                    &axes,
                    self.masses,
                    self.waves,
                    self.modes,
                    self.controls,
                )?,
                None,
            ));
        }
        let motions: Vec<_> = self
            .models
            .iter()
            .map(|m| {
                m.relaxation
                    .map_or(paths::Motion::Rigid(m.axis), |r| paths::Motion::Relaxed {
                        torsion: r.torsion,
                        settings: path::Settings {
                            stationarity_tolerance: r.stationarity_tolerance_hartree_per_bohr,
                            curvature_floor: r.curvature_floor_hartree_per_bohr2,
                            relative_curvature_floor: r.relative_curvature_floor,
                            hessian_tolerance: r.hessian_tolerance,
                        },
                    })
            })
            .collect();
        // Heavy reference/Hessian owners are serial with the path workspace.
        // The enclosing 32-MiB scan retention funds the small primary copies,
        // native sources, wire conversion and bounded JSON comparison buffers.
        let fresh = self
            .models
            .iter()
            .any(|m| m.relaxation.is_some())
            .then(|| self.fresh())
            .transpose()?;
        let result = paths::run(
            self.ctx,
            self.mol,
            &graph,
            &motions,
            self.masses,
            self.waves,
            self.modes,
            fresh.as_ref().map(|r| paths::Derivatives {
                gradient: &r.evidence.gradient_hartree_per_bohr,
                hessian: &r.hessian,
            }),
            self.controls,
        )?
        .into_assigned()?;
        let sources = result
            .sources
            .iter()
            .map(|s| match s {
                paths::Source::Rigid {
                    axis,
                    tangent,
                    inertia_au,
                } => RotorModelPathSource::Rigid {
                    axis: *axis,
                    tangent: tangent.clone(),
                    inertia_au: *inertia_au,
                },
                paths::Source::Relaxed(a) => RotorModelPathSource::Relaxed {
                    torsion: a.torsion,
                    analysis: Box::new(super::super::relaxed::wire::analysis(a)),
                },
            })
            .collect();
        let evidence = RotorModelPaths {
            reference: fresh.map(|r| r.evidence),
            sources,
        };
        Ok((
            result
                .correspondence
                .ok_or_else(|| invalid("missing accepted model-path correspondence"))?,
            Some(evidence),
        ))
    }

    fn fresh(&self) -> Result<Fresh> {
        let bytes = super::super::callback_workspace(self.spec, self.mol)?;
        let child = self
            .ctx
            .reserve_memory(bytes)?
            .child("rotor-matching-reference");
        let basis = qemicore_basis::BasisSet::build(&self.spec.method.basis, self.mol)?;
        let reference = frequency_response::Reference::new(&child, self.spec, self.mol, &basis)?;
        if !self.primary_energy.is_finite()
            || reference.energy().to_bits() != self.primary_energy.to_bits()
        {
            return Err(invalid(
                "model-path matching reference energy differs from the primary job",
            ));
        }
        let hessian = reference.hessian()?;
        let hessian = hessian.view();
        let modes = vibrations::run_with_masses(&child, self.mol, hessian.matrix, self.masses)?;
        let wire_modes = frequency_response::normal_modes(self.spec, self.mol, &modes)?;
        if !same_waves(&modes.wavenumbers, self.waves)
            || serde_json::to_vec(&wire_modes).map_err(|e| invalid(&e.to_string()))?
                != serde_json::to_vec(self.stored_modes).map_err(|e| invalid(&e.to_string()))?
        {
            return Err(invalid(
                "model-path matching derivatives and primary harmonic modes have different provenance",
            ));
        }
        let n = 3 * self.mol.len();
        self.ctx.check_cancelled()?;
        Ok(Fresh {
            evidence: RotorMatchingReference {
                algorithm: frequency_response::algorithm(self.spec).into(),
                energy_hartree: reference.energy(),
                iterations: reference.iterations(),
                geometry_bohr: self
                    .mol
                    .atoms
                    .iter()
                    .map(|a| [a.position.x, a.position.y, a.position.z])
                    .collect(),
                masses_u: self.masses.to_vec(),
                gradient_hartree_per_bohr: hessian.gradient.to_vec(),
                hessian_hartree_per_bohr2: (0..n)
                    .map(|i| (0..n).map(|j| hessian.matrix.get(i, j)).collect())
                    .collect(),
            },
            hessian: hessian.matrix.clone(),
        })
    }
}

fn same_waves(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub(super) fn bounded(block: &RotorMatchingBlock) -> bool {
    let Some(paths) = &block.model_paths else {
        return block.settings.tangent_source == RotorTangentSource::RigidFragment;
    };
    if block.settings.tangent_source != RotorTangentSource::ModelPath
        || paths.sources.len() != block.candidates.len()
        || paths.sources.len() > super::super::MAX_MODELS
    {
        return false;
    }
    let relaxed = paths
        .sources
        .iter()
        .any(|s| matches!(s, RotorModelPathSource::Relaxed { .. }));
    if relaxed != paths.reference.is_some() {
        return false;
    }
    if let Some(r) = &paths.reference {
        let atoms = r.geometry_bohr.len();
        if !(4..=32).contains(&atoms)
            || r.algorithm.len() > 128
            || r.masses_u.len() != atoms
            || r.gradient_hartree_per_bohr.len() != atoms
            || r.hessian_hartree_per_bohr2.len() != 3 * atoms
            || r.hessian_hartree_per_bohr2
                .iter()
                .any(|row| row.len() != 3 * atoms)
        {
            return false;
        }
    }
    paths
        .sources
        .iter()
        .zip(&block.candidates)
        .all(|(source, candidate)| match source {
            RotorModelPathSource::Rigid { axis, tangent, .. } => {
                *axis == candidate.axis
                    && (4..=128).contains(&tangent.len())
                    && paths
                        .reference
                        .as_ref()
                        .is_none_or(|r| tangent.len() == r.geometry_bohr.len())
            }
            RotorModelPathSource::Relaxed { torsion, analysis } => {
                let atoms = paths
                    .reference
                    .as_ref()
                    .map_or(0, |r| r.geometry_bohr.len());
                [torsion[1], torsion[2]] == candidate.axis
                    && analysis.curvatures.len() == 3 * atoms - 7
                    && analysis.status == "resolved-minimum"
                    && analysis
                        .metric
                        .as_ref()
                        .is_some_and(|m| m.tangent.len() == atoms)
            }
        })
}
