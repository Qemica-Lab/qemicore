//! Bounded ordinary-cache validation of mapped charge vectors and provenance.
use super::{
    Ctx, Molecule, OWNED_BYTES, Reservation, RespResult, RespVariablesSpec, TaskSpec, native, plan,
    resp, spec,
};
use qemicore_common::schema::result::{RespMappedBlock, RespMappedStage};
use qemicore_tensor::reduce;

pub(in crate::resp) fn is_current(
    ctx: &Ctx,
    result: Option<&RespResult>,
    task: &TaskSpec,
    mol: &Molecule,
    basis: &str,
) -> bool {
    let Some(RespResult::ComputedMapped { data }) = result else {
        return false;
    };
    let Some(input) = task.resp_ensemble.as_ref() else {
        return false;
    };
    if super::validate_request(task).is_err() {
        return false;
    }
    let Ok(_owner) = Reservation::new(ctx, OWNED_BYTES) else {
        return false;
    };
    let Ok(planned) = plan(ctx, input, mol) else {
        return false;
    };
    let Ok(canonical) = super::super::ensemble::canonical(input, mol) else {
        return false;
    };
    let Ok(basis) = qemicore_basis::BasisSet::build(&crate::settings::largest_rung(basis), mol)
    else {
        return false;
    };
    let settings = spec(planned.settings);
    let skipped = settings.stage_two_free.is_empty();
    let count = input.weights.len();
    if data.method != native::METHOD
        || data.density != super::super::DENSITY
        || data.settings != settings
        || data.ensemble.input != canonical
        || data.ensemble.basis != basis.name
        || data.ensemble.retained.is_some()
        || data.ensemble.conformers.len() != count
        || data.stage_two_skipped != skipped
        || (skipped && !skipped_diagnostics_match(data))
        || !valid_stage(
            &data.stage_one,
            mol,
            count,
            planned.variables[0],
            resp::STAGE_ONE_STRENGTH,
            false,
        )
        || !valid_stage(
            &data.stage_two,
            mol,
            count,
            planned.variables[1],
            resp::STAGE_TWO_STRENGTH,
            skipped,
        )
        || !constraints(data, &settings, mol.len())
    {
        return false;
    }
    conformers_current(ctx, data, &canonical, mol) && weighted_rms(data)
}

fn conformers_current(
    ctx: &Ctx,
    data: &RespMappedBlock,
    canonical: &qemicore_common::schema::job::RespEnsembleSpec,
    mol: &Molecule,
) -> bool {
    let Ok(additional) = canonical
        .conformers
        .iter()
        .map(|c| super::super::ensemble::geometry(c, mol).map(|p| p.0))
        .collect::<qemicore_common::Result<Vec<_>>>()
    else {
        return false;
    };
    let sum = reduce::sum(&canonical.weights);
    let mut points = 0_usize;
    for (i, (c, geometry)) in data
        .ensemble
        .conformers
        .iter()
        .zip(std::iter::once(mol).chain(&additional))
        .enumerate()
    {
        if ctx.check_cancelled().is_err()
            || !geometry
                .content_hash()
                .is_ok_and(|h| h.to_hex() == c.molecule_hash)
            || c.weight.to_bits() != (canonical.weights[i] / sum).to_bits()
            || c.points == 0
            || c.points > resp::ensemble::MAX_POINTS
            || [
                c.stage_one_rms,
                c.stage_two_rms,
                c.stage_one_relative_rms,
                c.stage_two_relative_rms,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
            || !super::super::ensemble::dipole_matches(
                geometry,
                &data.stage_two.charges[i],
                c.dipole_au,
            )
        {
            return false;
        }
        match (&c.scf, i) {
            (None, 0) => {}
            (Some(s), 1..)
                if s.energy_hartree.is_finite()
                    && s.iterations > 0
                    && s.residual.is_finite()
                    && s.residual >= 0.
                    && matches!(
                        s.stability.as_str(),
                        "unchecked" | "stable" | "unstable" | "unconverged"
                    ) => {}
            _ => return false,
        }
        let Some(total) = points
            .checked_add(c.points)
            .filter(|&n| n <= resp::ensemble::MAX_POINTS)
        else {
            return false;
        };
        points = total;
    }
    points == data.points
}

fn valid_stage(
    s: &RespMappedStage,
    mol: &Molecule,
    count: usize,
    variables: usize,
    strength: f64,
    skipped: bool,
) -> bool {
    s.charges.len() == count
        && s.charge_residuals.len() == count
        && s.variables == variables
        && if skipped {
            s.iterations == 0
                && s.conditioning.is_none()
                && s.constraint_rank == 0
                && s.stationarity.to_bits() == 0.0_f64.to_bits()
        } else {
            (2..=100).contains(&s.iterations)
                && s.conditioning.is_some_and(|v| v.is_finite() && v >= 1.)
                && (1..=variables.min(count)).contains(&s.constraint_rank)
        }
        && s.strength.to_bits() == strength.to_bits()
        && s.width.to_bits() == resp::WIDTH.to_bits()
        && [s.rms, s.relative_rms, s.stationarity]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.)
        && s.stationarity <= 1e-9
        && s.charges.iter().zip(&s.charge_residuals).all(|(q, &r)| {
            q.len() == mol.len()
                && q.iter().all(|v| v.is_finite())
                && r.is_finite()
                && r.abs() <= 1e-9 * (1. + f64::from(mol.charge).abs())
                && (reduce::sum(q) - f64::from(mol.charge)).to_bits() == r.to_bits()
        })
}

fn constraints(data: &RespMappedBlock, settings: &RespVariablesSpec, atoms: usize) -> bool {
    for (stage, groups) in [
        (&data.stage_one, &settings.stage_one_equivalences),
        (&data.stage_two, &settings.stage_two_equivalences),
    ] {
        if !groups.iter().all(|g| {
            let first = g[0]; // Canonical native plan proved all indices and class lengths.
            g.iter().all(|s| {
                stage.charges[s.conformer][s.atom].to_bits()
                    == stage.charges[first.conformer][first.atom].to_bits()
            })
        }) {
            return false;
        }
    }
    data.stage_one
        .charges
        .iter()
        .zip(&data.stage_two.charges)
        .enumerate()
        .all(|(conformer, (one, two))| {
            (0..atoms).all(|atom| {
                settings
                    .stage_two_free
                    .binary_search(&qemicore_common::schema::job::RespSite { conformer, atom })
                    .is_ok()
                    || one[atom].to_bits() == two[atom].to_bits()
            })
        })
}

fn weighted_rms(data: &RespMappedBlock) -> bool {
    for (second, stage) in [(false, &data.stage_one), (true, &data.stage_two)] {
        let mut error = 0.;
        let mut count = 0.;
        for c in &data.ensemble.conformers {
            let rms = if second {
                c.stage_two_rms
            } else {
                c.stage_one_rms
            };
            let points = c.weight * c.points as f64;
            error += points * rms * rms;
            count += points;
        }
        let expected = (error / count).sqrt();
        if !expected.is_finite() || (expected - stage.rms).abs() > 1e-12 * (1. + expected.abs()) {
            return false;
        }
    }
    true
}

fn skipped_diagnostics_match(data: &RespMappedBlock) -> bool {
    data.stage_one.rms.to_bits() == data.stage_two.rms.to_bits()
        && data.stage_one.relative_rms.to_bits() == data.stage_two.relative_rms.to_bits()
        && data.ensemble.conformers.iter().all(|c| {
            c.stage_one_rms.to_bits() == c.stage_two_rms.to_bits()
                && c.stage_one_relative_rms.to_bits() == c.stage_two_relative_rms.to_bits()
        })
}
