use super::{Ctx, Molecule, Result, RotorScanSpec, invalid, joint, scan};
use qemicore_common::schema::rotor::scan::relaxed::{
    RotorPathAnalysis, RotorPathMetric, RotorRelaxationEvidence, RotorRelaxationRecovery,
    RotorRelaxationResolution, RotorRelaxedGeometryChanges, RotorRelaxedPoint, RotorRelaxedRecord,
    RotorRelaxedSampling,
};
use qemicore_opt::thermo::rotor::path;

pub(in super::super) fn sampling(s: &joint::Step) -> Result<Option<RotorRelaxedSampling>> {
    let joint::Sampling::Relaxed(d) = s.sampling else {
        return Ok(None);
    };
    let geometry = s
        .geometry
        .ok_or_else(|| invalid("missing relaxed-grid geometry evidence"))?;
    Ok(Some(RotorRelaxedSampling {
        energy_errors_hartree: [
            d.sampling.training_error.as_hartree(),
            d.sampling.midpoint_error.as_hartree(),
            d.sampling.closure_energy_error.as_hartree(),
        ],
        closure_rmsd_bohr: d.sampling.closure_rmsd.as_bohr(),
        negative_points: d.negative_points,
        unresolved_points: d.unresolved_points,
        inertias_au: d.inertia.map(|i| [i.reference, i.minimum, i.maximum]),
        relative_inertia_span: d.inertia.map(|i| i.relative_span),
        closure_inertia_error: d.closure_inertia_error,
        reference_rmsd_bohr: geometry.reference_rmsd.as_bohr(),
        changes: geometry.changes.map(|g| RotorRelaxedGeometryChanges {
            potential_envelope_hartree: g.potential_envelope.as_hartree(),
            maximum_common_rmsd_bohr: g.maximum_common_rmsd.as_bohr(),
            compared_geometries: g.compared_geometries,
        }),
    }))
}

pub(in super::super) fn record(
    ctx: &Ctx,
    mol: &Molecule,
    model: &RotorScanSpec,
    r: &joint::Refinement<scan::relaxed::audit::Audit>,
) -> Result<RotorRelaxedRecord> {
    let controls = model
        .relaxation
        .ok_or_else(|| invalid("missing relaxed request"))?;
    let source = r
        .relaxation
        .as_ref()
        .ok_or_else(|| invalid("missing relaxed source"))?;
    let audit = &r.construction.source;
    if source.training.len() != audit.training.len()
        || source.midpoints.len() != audit.midpoints.len()
    {
        return Err(invalid("relaxed source and audit dimensions disagree"));
    }
    Ok(RotorRelaxedRecord {
        initial_reference_geometry_bohr: geometry(
            r.initial_reference_molecule
                .as_ref()
                .ok_or_else(|| invalid("missing initial relaxed geometry"))?,
        ),
        primary_reference_rmsds_bohr: super::reference_rmsds(
            ctx,
            mol,
            r,
            controls.geometry_tolerance_bohr,
        )?,
        training: source
            .training
            .iter()
            .zip(&audit.training)
            .map(|(p, a)| point(p, a))
            .collect(),
        midpoints: source
            .midpoints
            .iter()
            .zip(&audit.midpoints)
            .map(|(p, a)| point(p, a))
            .collect(),
        closure: point(&source.closure, &audit.closure),
    })
}

fn geometry(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn point(p: &scan::relaxed::Point, a: &scan::relaxed::audit::Point) -> RotorRelaxedPoint {
    let o = p.optimization;
    RotorRelaxedPoint {
        displacement_radians: p.displacement.as_radians(),
        target_radians: p.target.as_radians(),
        geometry_bohr: geometry(&p.molecule),
        gradient_hartree_per_bohr: p.gradient.clone(),
        energy_hartree: p.energy.as_hartree(),
        relative_energy_hartree: p.relative_energy.as_hartree(),
        optimization: RotorRelaxationEvidence {
            cycles: o.cycles,
            evaluations: o.evaluations,
            initial_energy_hartree: o.initial_energy.as_hartree(),
            audit_energy_difference_hartree: o.audit_energy_difference.as_hartree(),
            forces: [o.max_force, o.rms_force],
            displacements: [o.max_displacement, o.rms_displacement],
            constraint_error_radians: o.constraint_error.as_radians(),
            recovery: o.resolution.map(|e| RotorRelaxationRecovery {
                settings: RotorRelaxationResolution {
                    energy_tolerance_hartree: e.settings.energy_tolerance.as_hartree(),
                    force_ratio: e.settings.force_ratio,
                    maximum_steps: e.settings.maximum_steps,
                },
                steps: e.steps,
                cumulative_energy_increase_hartree: e.cumulative_energy_increase.as_hartree(),
                maximum_energy_increase_hartree: e.maximum_energy_increase.as_hartree(),
            }),
        },
        audit_energy_hartree: a.energy.as_hartree(),
        audit_relative_energy_hartree: a.relative_energy.as_hartree(),
        audit_energy_difference_hartree: a.energy_difference.as_hartree(),
        audit_gradient_difference_hartree_per_bohr: a.gradient_difference,
        analysis: analysis(&a.analysis),
    }
}

pub(in super::super) fn analysis(a: &path::Analysis) -> RotorPathAnalysis {
    RotorPathAnalysis {
        angle_radians: a.angle.as_radians(),
        multiplier: a.multiplier,
        stationarity_residual: a.stationarity_residual,
        lagrangian_asymmetry: a.lagrangian_asymmetry,
        rigid_hessian_residual: a.rigid_hessian_residual,
        numerical_curvature_floor: a.numerical_curvature_floor,
        curvature_threshold: a.curvature_threshold,
        curvatures: a.curvatures.clone(),
        eigen_residual: a.eigen_residual,
        status: match a.status {
            path::Status::ResolvedMinimum => "resolved-minimum",
            path::Status::NegativeCurvature => "negative-curvature",
            path::Status::Unresolved => "unresolved",
        }
        .into(),
        metric: a.metric.as_ref().map(|m| RotorPathMetric {
            tangent: m.tangent.clone(),
            inertia_au: m.inertia_au,
            coordinate_residual: m.coordinate_residual,
            response_residual: m.response_residual,
        }),
    }
}

pub(in super::super) fn sample(a: &scan::relaxed::audit::Point) -> Result<[f64; 3]> {
    Ok([
        a.displacement.as_radians(),
        a.relative_energy.as_hartree(),
        a.analysis
            .metric
            .as_ref()
            .ok_or_else(|| invalid("accepted relaxed model lacks a resolved point metric"))?
            .inertia_au,
    ])
}

pub(in super::super) fn bounded(r: &RotorRelaxedRecord, atoms: usize) -> bool {
    let point = |p: &RotorRelaxedPoint| {
        p.geometry_bohr.len() == atoms
            && p.gradient_hartree_per_bohr.len() == atoms
            && p.analysis.curvatures.len() <= 3 * atoms
            && p.analysis.status.len() <= 32
            && p.analysis
                .metric
                .as_ref()
                .is_none_or(|m| m.tangent.len() == atoms)
    };
    r.initial_reference_geometry_bohr.len() == atoms
        && r.training.len() <= 513
        && r.midpoints.len() <= 513
        && r.training
            .iter()
            .chain(&r.midpoints)
            .chain([&r.closure])
            .all(point)
}
