//! Ordinary-job composition of native constrained scans and fresh derivative audits.
use super::{
    BasisSet, Ctx, Energy, JobSpec, Molecule, Native, RefCell, Result, RotorScanEvaluation,
    RotorScanSpec, controls, finite, invalid, joint, request, scan, topology,
};
use qemicore_common::{QError, schema::rotor::scan::relaxed::RotorRelaxationSpec, units::Length};
use qemicore_opt::{internal::optimizer::resolution, thermo::rotor::path};
use qemicore_tensor::workspace::Reservation;

#[cfg(test)]
mod tests;
pub(super) mod wire;

pub(crate) const METHOD: &str = "native-fresh-relaxed-rotor-thermochemistry/1";
pub(crate) const NOTE: &str = "Explicit independent rotor models include freshly constrained, independently seeded relaxation with full energy/gradient/Hessian and local path-metric audits. Two joint grid/spectrum intervals and primary-reference geometry/energy checks establish finite observed agreement, not global branches, electronic-state continuity, full rovibrational reduction or physical accuracy. Modes and per-axis symmetry divisors remain explicit. Rigid-tangent matching and rigid-fragment joint counting do not establish relaxed-path correspondence and are refused.";
pub(super) const CALLBACK_OUTPUT_BYTES: u64 = 1 << 20;

pub(super) fn requested(spec: &JobSpec) -> bool {
    request(spec).is_some_and(|models| models.iter().any(|m| m.relaxation.is_some()))
}

pub(super) fn retained_bytes(spec: &JobSpec) -> u64 {
    // Per model: <=1027 points * 32 atoms with native source/audit and typed
    // copies, curvature/tangent arrays, both JSON buffers at worst f64 widths,
    // all grid/cutoff histories and conversion scratch. Trial trajectories are
    // not retained; native per-point counts and final evidence are retained.
    request(spec).map_or(0, |models| {
        models.iter().filter(|m| m.relaxation.is_some()).count() as u64 * (128 << 20)
    })
}

pub(in super::super) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    let mut bytes = crate::rotor_jobs::CACHE_PAYLOAD_BYTES;
    if !requested(spec) {
        return Ok(bytes);
    }
    let atoms = crate::settings::molecule_of(spec)?.len() as u64;
    for model in request(spec)
        .into_iter()
        .flatten()
        .filter(|m| m.relaxation.is_some())
    {
        let points = *model
            .grids
            .iter()
            .max()
            .ok_or_else(|| invalid("missing relaxed grids"))? as u64;
        let extra = points
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(512 * atoms + 4096))
            .and_then(|n| n.checked_add(1 << 20))
            .ok_or_else(|| invalid("relaxed cache payload overflow"))?;
        bytes = bytes
            .checked_add(extra)
            .ok_or_else(|| invalid("relaxed cache payload overflow"))?;
    }
    Ok(bytes)
}

pub(super) fn settings(s: RotorRelaxationSpec, scan: scan::Settings) -> joint::RelaxedSettings {
    let o = s.optimization;
    joint::RelaxedSettings {
        relaxation: scan::relaxed::Settings {
            scan,
            optimization: qemicore_opt::Settings {
                max_cycles: o.max_cycles,
                max_force: o.max_force,
                rms_force: o.rms_force,
                max_displacement: o.max_displacement,
                rms_displacement: o.rms_displacement,
                trust_radius: o.trust_radius,
                max_trust: o.max_trust,
            },
            closure_rmsd_tolerance: Length::bohr(s.closure_rmsd_tolerance_bohr),
        },
        resolution: s.resolution.map(|r| resolution::Settings {
            energy_tolerance: Energy::hartree(r.energy_tolerance_hartree),
            force_ratio: r.force_ratio,
            maximum_steps: r.maximum_steps,
        }),
        audit: scan::relaxed::audit::Settings {
            path: path::Settings {
                stationarity_tolerance: s.stationarity_tolerance_hartree_per_bohr,
                curvature_floor: s.curvature_floor_hartree_per_bohr2,
                relative_curvature_floor: s.relative_curvature_floor,
                hessian_tolerance: s.hessian_tolerance,
            },
            energy_tolerance: Energy::hartree(s.energy_tolerance_hartree),
            gradient_tolerance: s.gradient_tolerance_hartree_per_bohr,
            closure_inertia_tolerance: s.closure_inertia_tolerance,
            callback_workspace_bytes: scan.callback_workspace_bytes,
        },
        geometry_tolerance: Length::bohr(s.geometry_tolerance_bohr),
    }
}

pub(super) fn validate(spec: &JobSpec, mol: &Molecule, model: &RotorScanSpec) -> Result<()> {
    let Some(s) = model.relaxation else {
        return Ok(());
    };
    if (super::matching::requested(spec).is_some() && !super::matching::model_paths(spec))
        || super::counting::requested(spec).is_some()
    {
        return Err(QError::Unsupported {
            what: "rigid mode matching or rigid-fragment joint counting on relaxed scan jobs".into(),
            hint: Some("supply explicit original modes or opt into rotor_matching.tangent_source=model-path; retain per-axis divisors because whole-group relaxed counting is not implemented".into()),
        });
    }
    let graph = topology(mol, model)?;
    if !(4..=qemicore_opt::internal::MAX_ATOMS).contains(&mol.len())
        || [s.torsion[1], s.torsion[2]] != model.axis
        || s.torsion.iter().any(|&a| a >= mol.len())
        || (0..4).any(|i| s.torsion[i + 1..].contains(&s.torsion[i]))
        || s.torsion.windows(2).any(|p| {
            !graph
                .bonds()
                .iter()
                .any(|b| b.atoms == [p[0], p[1]] || b.atoms == [p[1], p[0]])
        })
    {
        return Err(invalid(
            "relaxed scans require 4..=32 atoms and a distinct bonded torsion with middle atoms equal to the oriented axis",
        ));
    }
    Ok(())
}

pub(super) fn sample(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    model: &RotorScanSpec,
    masses: &[f64],
    temperature: f64,
    callback: u64,
) -> Result<(Native, Vec<RotorScanEvaluation>)> {
    let input = model
        .relaxation
        .ok_or_else(|| invalid("missing relaxation controls"))?;
    let graph = topology(mol, model)?;
    let temperatures = [temperature];
    let (scan, controls) = controls::native(model, &temperatures, callback)?;
    let calls = RefCell::new(Vec::with_capacity(
        model.grids.iter().map(|n| 2 * n + 1).sum(),
    ));
    let result = joint::run_relaxed(
        ctx,
        mol,
        &graph,
        input.torsion,
        masses,
        settings(input, scan),
        controls,
        |child, moved| gradient(child, spec, moved),
        |child, moved| {
            let _output = Reservation::new(child, CALLBACK_OUTPUT_BYTES)?;
            let basis = BasisSet::build(&spec.method.basis, moved)?;
            let reference = crate::frequency_response::Reference::new(child, spec, moved, &basis)?;
            let hessian = reference.hessian()?;
            let view = hessian.view();
            calls.borrow_mut().push(RotorScanEvaluation {
                energy_hartree: reference.energy(),
                iterations: reference.iterations(),
            });
            Ok(scan::relaxed::audit::Derivatives {
                energy: Energy::hartree(reference.energy()),
                gradient: view.gradient.to_vec(),
                hessian: view.matrix.clone(),
            })
        },
    )?
    .into_converged()?;
    // Check both endpoints against the actual frequency geometry; grid-to-grid
    // agreement alone can consistently select another basin at zero angle.
    reference_rmsds(ctx, mol, &result, input.geometry_tolerance_bohr)?;
    Ok((Native::Relaxed(Box::new(result)), calls.into_inner()))
}

pub(super) fn reference_rmsds(
    ctx: &Ctx,
    mol: &Molecule,
    r: &joint::Refinement<scan::relaxed::audit::Audit>,
    tolerance: f64,
) -> Result<[f64; 2]> {
    let initial = r
        .initial_reference_molecule
        .as_ref()
        .ok_or_else(|| invalid("missing initial relaxed geometry"))?;
    let final_scan = r
        .relaxation
        .as_ref()
        .ok_or_else(|| invalid("missing final relaxed source"))?;
    let final_reference = &final_scan
        .training
        .first()
        .ok_or_else(|| invalid("empty relaxed source"))?
        .molecule;
    let mut output = [0.; 2];
    for (value, geometry) in output.iter_mut().zip([initial, final_reference]) {
        *value = finite(qemicore_opt::align::rmsd(
            mol,
            &qemicore_opt::align::superpose(ctx, mol, geometry)?,
        ))?;
        if *value > tolerance {
            return Err(QError::TargetUnreachable {
                target: "relaxed zero-angle reference agrees with the primary frequency geometry"
                    .into(),
                achieved: format!("aligned RMSD {value} Bohr exceeds {tolerance}"),
            });
        }
    }
    Ok(output)
}

fn gradient(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<(Energy, Vec<[f64; 3]>)> {
    let _output = Reservation::new(ctx, CALLBACK_OUTPUT_BYTES)?;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    let reference = crate::frequency_response::Reference::new(ctx, spec, mol, &basis)?;
    // Existing analytic HF contractions consume this exact freshly rebuilt
    // state, without reconverging it. The independent native Hessian audit
    // checks gradient agreement at every accepted source point.
    if let Some(r) = reference.rhf() {
        return Ok((
            Energy::hartree(reference.energy()),
            qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, r.state())?,
        ));
    }
    if let Some(r) = reference.uhf() {
        return Ok((
            Energy::hartree(reference.energy()),
            qemicore_scf::grad::analytic::gradient_unrestricted(ctx, mol, &basis, r.state())?,
        ));
    }
    let mut gradient = vec![[0.; 3]; mol.len()];
    let mut direction = vec![[0.; 3]; mol.len()];
    for (a, row) in gradient.iter_mut().enumerate() {
        for (k, value) in row.iter_mut().enumerate() {
            ctx.check_cancelled()?;
            direction[a][k] = 1.;
            *value = finite(reference.dipole(&direction)?.energy_derivative)?;
            direction[a][k] = 0.;
        }
    }
    ctx.check_cancelled()?;
    Ok((Energy::hartree(reference.energy()), gradient))
}
