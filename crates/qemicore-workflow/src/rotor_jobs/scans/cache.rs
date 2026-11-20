use super::{Ctx, JobSpec, Result, build, callback_workspace, invalid, reference, request};
use qemicore_common::schema::result::{CalcResult, Status};

#[cfg(test)]
mod tests;

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> Result<bool> {
    let Some(models) = request(spec) else {
        return Ok(result
            .thermo
            .as_ref()
            .is_none_or(|t| t.rotor_scans.is_none()));
    };
    ctx.check_cancelled()?;
    let Some(stored) = &result.thermo else {
        return Ok(false);
    };
    let Some(block) = &stored.rotor_scans else {
        return Ok(false);
    };
    let Some(freq) = &result.freq_analytic else {
        return Ok(false);
    };
    let energy = &result.energy;
    if result.status == Status::Fail
        || result.freq.is_some()
        || stored.rotors.is_some()
        || block.method != super::counting::convention(spec).0
        || block.model_note != super::counting::convention(spec).1
        || block.matching.is_some() != super::matching::requested(spec).is_some()
        || block.counting.is_some() != super::counting::requested(spec).is_some()
        || block.records.len() != models.len()
        || !bounded(block)
        || !crate::isotopes::is_current(ctx, spec, result)?
    {
        return Ok(false);
    }
    let mol = crate::settings::molecule_of(spec)?;
    if !source_shapes_match(block, models, mol.len()) {
        return Ok(false);
    }
    if let (Some(stored), Some(request)) = (&block.counting, super::counting::requested(spec))
        && !super::counting::bounded(stored, mol.len(), models.len(), request.max_group_order)
    {
        return Ok(false);
    }
    if freq.wavenumbers.len() > 3 * mol.len()
        || stored.low_frequencies.len() > freq.wavenumbers.len()
    {
        return Ok(false);
    }
    let fresh = || -> Result<bool> {
        // A separate retained owner covers fresh modes while scan replay owns
        // its own conversions/evidence. Planning includes both for matched jobs.
        let rebuild_modes =
            super::matching::requested(spec).is_some() || super::relaxed::requested(spec);
        let _mode_owner = rebuild_modes
            .then(|| qemicore_tensor::workspace::Reservation::new(ctx, super::OWNED_BYTES))
            .transpose()?;
        let callback = callback_workspace(spec, &mol)?;
        let workspace = ctx.reserve_memory(callback)?.child("rotor-cache-reference");
        let (primary, modes) = if rebuild_modes {
            let Some(fresh) = fresh_modes(&workspace, spec, &mol, freq)? else {
                return Ok(false);
            };
            (fresh.0, Some(fresh.1))
        } else {
            (reference(&workspace, spec, &mol)?, None)
        };
        if primary.energy_hartree.to_bits() != energy.scf.to_bits()
            || primary.energy_hartree.to_bits() != energy.total.to_bits()
            || primary.energy_hartree.to_bits() != freq.reference_energy_hartree.to_bits()
        {
            return Ok(false);
        }
        drop(workspace);
        let mut warnings = Vec::new();
        let mut expected = build(
            ctx,
            spec,
            &mol,
            &freq.wavenumbers,
            modes.as_ref(),
            super::super::conditions(spec)?,
            primary.energy_hartree,
            &mut warnings,
        )?;
        expected.value.isotopes.clone_from(&stored.isotopes);
        let a = serde_json::to_vec(stored).map_err(|e| invalid(&e.to_string()))?;
        let b = serde_json::to_vec(&expected.value).map_err(|e| invalid(&e.to_string()))?;
        ctx.check_cancelled()?;
        Ok(a == b
            && result
                .warnings
                .iter()
                .filter(|w| w.code == "THERMO_LOW_FREQUENCY")
                .eq(warnings.iter()))
    };
    match fresh() {
        Ok(current) => Ok(current),
        Err(error) if matches!(error.code(), "CANCELLED" | "MEM_EXCEEDED") => Err(error),
        Err(_) => Ok(false),
    }
}

fn source_shapes_match(
    block: &qemicore_common::schema::rotor::scan::RotorScanBlock,
    models: &[super::RotorScanSpec],
    atoms: usize,
) -> bool {
    block.records.iter().all(|record| {
        let Some(model) = models
            .iter()
            .find(|model| model.axis == record.request.axis)
        else {
            return false;
        };
        record.relaxation.is_some() == model.relaxation.is_some()
            && record
                .relaxation
                .as_ref()
                .is_none_or(|value| super::relaxed::wire::bounded(value, atoms))
            && record.history.iter().all(|grid| {
                grid.relaxed_sampling.is_some() == model.relaxation.is_some()
                    && grid.sampling.is_some() != model.relaxation.is_some()
            })
    })
}

fn bounded(b: &qemicore_common::schema::rotor::scan::RotorScanBlock) -> bool {
    b.masses_u.len() <= 128
        && b.matching.as_ref().is_none_or(super::matching::bounded)
        && b.records.iter().all(|r| {
            r.request.bonds.len() <= 8128
                && r.request.formal_charges.len() <= 128
                && r.request.grids.len() <= 16
                && r.request.cutoffs.len() <= 16
                && r.evaluations.len() <= 16 * 1027
                && r.history.len() <= 16
                && r.training.len() <= 513
                && r.midpoints.len() <= 513
                && r.potential_coefficients_hartree.len() <= 64
                && r.inertia_coefficients_au.len() <= 64
                && r.history.iter().all(|s| {
                    s.spectral.as_ref().is_none_or(|q| {
                        q.history.len() <= 16 && q.levels_relative_to_offset_hartree.len() <= 257
                    })
                })
        })
}

fn fresh_modes(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    stored: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
) -> Result<
    Option<(
        super::RotorScanEvaluation,
        qemicore_common::schema::result::NormalModesBlock,
    )>,
> {
    let basis = qemicore_basis::BasisSet::build(&spec.method.basis, mol)?;
    let reference = crate::frequency_response::Reference::new(ctx, spec, mol, &basis)?;
    let hessian = reference.hessian()?;
    let hessian = hessian.view();
    let n = 3 * mol.len();
    if stored.hessian_hartree_per_bohr2.len() != n
        || stored
            .hessian_hartree_per_bohr2
            .iter()
            .any(|row| row.len() != n)
        || (0..n).any(|i| {
            (0..n).any(|j| {
                stored.hessian_hartree_per_bohr2[i][j].to_bits()
                    != hessian.matrix.get(i, j).to_bits()
            })
        })
    {
        return Ok(None);
    }
    let masses = super::masses_u(
        mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    let modes = qemicore_opt::vibrations::run_with_masses(ctx, mol, hessian.matrix, &masses)?;
    let normal = crate::frequency_response::normal_modes(spec, mol, &modes)?;
    if modes.wavenumbers != stored.wavenumbers || normal != stored.normal_modes {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    Ok(Some((
        super::RotorScanEvaluation {
            energy_hartree: reference.energy(),
            iterations: reference.iterations(),
        },
        normal,
    )))
}
