//! Bounded explicit conformer orchestration; native SCF is supplied by execution.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::{RespConformerSpec, RespEnsembleSpec, TaskSpec},
        result::{
            RespBlock, RespConformerBlock, RespConformerScf, RespEnsembleBlock, RespMappedBlock,
            RespResult,
        },
    },
};
use qemicore_mol::{
    Molecule,
    io::{self, Format},
};
use qemicore_props::esp::resp::{self, ensemble};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

pub(crate) const MAX_INPUT_BYTES: usize = 1 << 20;

pub(crate) fn validate_budget(task: &TaskSpec) -> Result<()> {
    super::mapped::validate_request(task)?;
    if task.resp_ensemble.is_some() && task.budget.is_some() {
        return Err(QError::Unsupported {
            what: "time-budget selection for a RESP ensemble".into(),
            hint: Some("the cost model covers one energy evaluation, not multiple SCFs and RESP surfaces; choose an explicit method/basis without task.budget".into()),
        });
    }
    Ok(())
}

pub(super) fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.resp_ensemble".into(),
        message: message.into(),
    }
}

pub(super) fn geometry(
    input: &RespConformerSpec,
    primary: &Molecule,
) -> Result<(Molecule, &'static str)> {
    let format = match &input.format {
        Some(name) => Format::from_name(name)?,
        None => Format::classify(&input.geom)?,
    };
    let name = match format {
        Format::Xyz => "xyz",
        Format::ZMatrix => "zmat",
        Format::Pdb => "pdb",
        Format::Sdf => "sdf",
        Format::Mol2 => "mol2",
        _ => return Err(invalid("unsupported conformer format")),
    };
    let mol = io::parse(&input.geom, format, primary.charge, primary.multiplicity)?;
    if mol.charge != primary.charge
        || mol.multiplicity != primary.multiplicity
        || !mol
            .atoms
            .iter()
            .map(|a| a.z)
            .eq(primary.atoms.iter().map(|a| a.z))
    {
        return Err(invalid(
            "conformers must match primary ordered elements, charge and spin; atom rows assert correspondence",
        ));
    }
    Ok((mol, name))
}

pub(crate) fn canonical(input: &RespEnsembleSpec, primary: &Molecule) -> Result<RespEnsembleSpec> {
    super::mapped::validate_input(input)?;
    if input.conformers.len() >= ensemble::MAX_CONFORMERS
        || input.weights.len() != input.conformers.len() + 1
        || primary.atoms.is_empty()
        || primary.atoms.len() > resp::MAX_ATOMS
    {
        return Err(invalid(
            "expected 1..64 total conformers with matching weights and 1..256 atoms",
        ));
    }
    let mut bytes = 0_usize;
    for c in &input.conformers {
        bytes = bytes
            .checked_add(c.geom.len())
            .filter(|&n| n <= MAX_INPUT_BYTES)
            .ok_or_else(|| invalid("additional geometry text exceeds 1 MiB"))?;
        if c.geom.lines().take(4097).count() > 4096 || c.geom.lines().any(|l| l.len() > 4096) {
            return Err(invalid(
                "conformer exceeds 4096 lines or 4096 bytes per line",
            ));
        }
    }
    if input.weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err(invalid("weights must be positive and finite"));
    }
    // Maximum scaling is idempotent: one weight is exactly 1. Sum normalization
    // belongs to the numerical core, not a repeatedly canonicalized identity.
    let maximum = input.weights.iter().copied().fold(0.0_f64, f64::max);
    let weights: Vec<_> = input.weights.iter().map(|w| w / maximum).collect();
    let sum = reduce::sum(&weights);
    if weights.iter().any(|w| *w / sum == 0.0) {
        return Err(invalid("normalized weight underflow"));
    }
    let conformers = input
        .conformers
        .iter()
        .map(|c| {
            let (_, format) = geometry(c, primary)?;
            Ok(RespConformerSpec {
                geom: c.geom.clone(),
                format: Some(format.into()),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RespEnsembleSpec {
        conformers,
        weights,
        variables: input
            .variables
            .as_ref()
            .map(|_| {
                super::mapped::plan(&Ctx::new(), input, primary)
                    .map(|p| super::mapped::spec(p.settings))
            })
            .transpose()?,
    })
}

/// Resident densities/bases plus transient SCF-result handoff storage.
/// SCF's own workspace expires on return, before spin summation drops its
/// orbital and spin-density matrices; account for that overlap explicitly.
pub(crate) fn retained_bytes(functions: usize, count: usize) -> u64 {
    (1 << 20)
        + 64 * (functions as u64).pow(2)
        + (count as u64).saturating_mul(
            8_u64.saturating_mul((functions as u64).pow(2)) + 4096 * functions as u64,
        )
}

pub(crate) struct Reference {
    pub basis: BasisSet,
    pub density: Matrix<f64>,
    pub scf: RespConformerScf,
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    task: &TaskSpec,
    mut evaluate: impl FnMut(&Molecule) -> Result<Reference>,
) -> RespResult {
    let mut calculate = || -> Result<RespResult> {
        ctx.check_cancelled()?;
        super::mapped::validate_request(task)?;
        let _mapped_owner = super::mapped::requested(task)
            .then(|| Reservation::new(ctx, super::mapped::OWNED_BYTES))
            .transpose()?;
        let input = canonical(
            task.resp_ensemble
                .as_ref()
                .ok_or_else(|| invalid("missing request"))?,
            mol,
        )?;
        let _memory = Reservation::new(
            ctx,
            retained_bytes(basis.n_functions(), input.conformers.len()),
        )?;
        let mapped = input
            .variables
            .as_ref()
            .map(|_| super::mapped::plan(ctx, &input, mol))
            .transpose()?;
        let shared = if mapped.is_some() {
            None
        } else {
            Some(super::prepare(
                ctx,
                mol,
                task.resp.as_ref(),
                task.resp_topology.as_ref(),
            )?)
        };
        let mut molecules = Vec::with_capacity(input.conformers.len());
        let mut references = Vec::with_capacity(input.conformers.len());
        for conformer in &input.conformers {
            ctx.check_cancelled()?;
            let (geometry, _) = geometry(conformer, mol)?;
            let reference = evaluate(&geometry)?;
            if reference.basis.name != basis.name
                || reference.basis.n_functions() != basis.n_functions()
            {
                return Err(invalid("all conformers must use the same native basis"));
            }
            molecules.push(geometry);
            references.push(reference);
        }
        let mut densities = vec![ensemble::Density {
            molecule: mol,
            basis,
            density,
            weight: input.weights[0],
        }];
        densities.extend(
            molecules
                .iter()
                .zip(&references)
                .zip(&input.weights[1..])
                .map(|((m, r), &weight)| ensemble::Density {
                    molecule: m,
                    basis: &r.basis,
                    density: &r.density,
                    weight,
                }),
        );
        if let Some(plan) = mapped {
            let fit = ensemble::mapped::fit_densities(ctx, &densities, &plan.settings)?;
            let conformers = conformer_blocks(&fit.conformers, &densities, &references)?;
            return Ok(mapped_result(fit, input, basis, conformers));
        }
        let (settings, topology) = shared.expect("shared controls");
        let fit = ensemble::fit_densities(ctx, &densities, &settings)?;
        let conformers = conformer_blocks(&fit.conformers, &densities, &references)?;
        Ok(shared_result(fit, input, basis, conformers, topology))
    };
    match calculate() {
        Ok(data) => data,
        Err(error) => RespResult::Unavailable { error },
    }
}

fn mapped_result(
    fit: ensemble::mapped::Fit,
    input: RespEnsembleSpec,
    basis: &BasisSet,
    conformers: Vec<RespConformerBlock>,
) -> RespResult {
    RespResult::ComputedMapped {
        data: Box::new(RespMappedBlock {
            method: fit.method.into(),
            density: super::DENSITY.into(),
            settings: super::mapped::spec(fit.settings),
            points: conformers.iter().map(|c| c.points).sum(),
            stage_one: super::mapped::stage(fit.stage_one, resp::STAGE_ONE_STRENGTH),
            stage_two: super::mapped::stage(fit.stage_two, resp::STAGE_TWO_STRENGTH),
            stage_two_skipped: fit.stage_two_skipped,
            ensemble: RespEnsembleBlock {
                input,
                basis: basis.name.clone(),
                conformers,
                retained: None,
            },
        }),
    }
}

fn shared_result(
    fit: ensemble::Fit,
    input: RespEnsembleSpec,
    basis: &BasisSet,
    conformers: Vec<RespConformerBlock>,
    topology: Option<qemicore_common::schema::result::RespTopologyBlock>,
) -> RespResult {
    RespResult::Computed {
        data: Box::new(RespBlock {
            method: fit.method.into(),
            density: super::DENSITY.into(),
            settings: super::spec(fit.settings),
            points: conformers.iter().map(|c| c.points).sum(),
            stage_one: super::stage(fit.stage_one, resp::STAGE_ONE_STRENGTH),
            stage_two: super::stage(fit.stage_two, resp::STAGE_TWO_STRENGTH),
            stage_two_skipped: fit.stage_two_skipped,
            topology,
            dipole_au: conformers[0].dipole_au,
            ensemble: Some(RespEnsembleBlock {
                input,
                basis: basis.name.clone(),
                conformers,
                retained: None,
            }),
        }),
    }
}

fn conformer_blocks(
    fit: &[ensemble::Conformer],
    densities: &[ensemble::Density<'_>],
    references: &[Reference],
) -> Result<Vec<RespConformerBlock>> {
    fit.iter()
        .zip(densities)
        .enumerate()
        .map(|(i, (c, d))| {
            Ok(RespConformerBlock {
                molecule_hash: d.molecule.content_hash()?.to_hex(),
                weight: c.weight,
                points: c.points,
                stage_one_rms: c.stage_one.rms,
                stage_one_relative_rms: c.stage_one.relative_rms,
                stage_two_rms: c.stage_two.rms,
                stage_two_relative_rms: c.stage_two.relative_rms,
                dipole_au: c.dipole_au,
                scf: i.checked_sub(1).map(|j| references[j].scf.clone()),
            })
        })
        .collect()
}

pub(crate) fn is_current(
    data: &RespBlock,
    input: Option<&RespEnsembleSpec>,
    mol: &Molecule,
    basis: &str,
) -> bool {
    let Some(input) = input else {
        return data.ensemble.is_none();
    };
    let Some(block) = &data.ensemble else {
        return false;
    };
    let Ok(canonical) = canonical(input, mol) else {
        return false;
    };
    let Ok(basis) = BasisSet::build(&crate::settings::largest_rung(basis), mol) else {
        return false;
    };
    if block.input != canonical
        || block.retained.is_some()
        || block.basis != basis.name
        || block.conformers.len() != input.weights.len()
        || data.points > ensemble::MAX_POINTS
        || data.stage_two.charges.len() != mol.atoms.len()
    {
        return false;
    }
    let Ok(additional) = canonical
        .conformers
        .iter()
        .map(|c| geometry(c, mol).map(|p| p.0))
        .collect::<Result<Vec<_>>>()
    else {
        return false;
    };
    let sum = reduce::sum(&canonical.weights);
    let mut points = 0_usize;
    for (i, (c, geometry)) in block
        .conformers
        .iter()
        .zip(std::iter::once(mol).chain(&additional))
        .enumerate()
    {
        if !geometry
            .content_hash()
            .is_ok_and(|h| h.to_hex() == c.molecule_hash)
            || c.weight.to_bits() != (canonical.weights[i] / sum).to_bits()
            || c.points == 0
            || c.points > ensemble::MAX_POINTS
            || [
                c.stage_one_rms,
                c.stage_one_relative_rms,
                c.stage_two_rms,
                c.stage_two_relative_rms,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || !dipole_matches(geometry, &data.stage_two.charges, c.dipole_au)
        {
            return false;
        }
        match (&c.scf, i) {
            (None, 0) => {}
            (Some(s), 1..)
                if s.energy_hartree.is_finite()
                    && s.iterations > 0
                    && s.residual.is_finite()
                    && s.residual >= 0.0
                    && matches!(
                        s.stability.as_str(),
                        "unchecked" | "stable" | "unstable" | "unconverged"
                    ) => {}
            _ => return false,
        }
        points += c.points;
    }
    points == data.points
        && data.dipole_au.map(f64::to_bits) == block.conformers[0].dipole_au.map(f64::to_bits)
}

// Mirror the published point-charge convention without trusting cached dipoles.
pub(super) fn dipole_matches(mol: &Molecule, charges: &[f64], actual: [f64; 3]) -> bool {
    let mut center = [0.0; 3];
    let mut z = 0.0;
    for a in &mol.atoms {
        let r = [a.position.x, a.position.y, a.position.z];
        for k in 0..3 {
            center[k] += f64::from(a.z) * r[k];
        }
        z += f64::from(a.z);
    }
    let origin = center.map(|v| v / z);
    let mut expected = [0.0; 3];
    for (a, q) in mol.atoms.iter().zip(charges) {
        let r = [a.position.x, a.position.y, a.position.z];
        for k in 0..3 {
            expected[k] += q * (r[k] - origin[k]);
        }
    }
    expected
        .iter()
        .zip(actual)
        .all(|(a, b)| b.is_finite() && a.to_bits() == b.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_additional_reference_never_yields_a_partial_fit() {
        let mol = io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let density = Matrix::square(basis.n_functions());
        let task = TaskSpec {
            resp: Some(qemicore_common::schema::job::RespSpec {
                stage_one_equivalences: vec![],
                stage_two_free: vec![0, 1],
                stage_two_equivalences: vec![],
            }),
            resp_ensemble: Some(RespEnsembleSpec {
                variables: None,
                conformers: vec![RespConformerSpec {
                    geom: "H 0 0 0\nH 0 0 0.8".into(),
                    format: None,
                }],
                weights: vec![1.0, 1.0],
            }),
            ..Default::default()
        };
        let ctx = Ctx::new();
        let result = analyze(&ctx, &mol, &basis, &density, &task, |_| {
            Err(QError::Numeric {
                operation: "test additional SCF".into(),
                message: "reference unavailable".into(),
            })
        });
        assert!(matches!(
            result,
            RespResult::Unavailable {
                error: QError::Numeric { .. }
            }
        ));
        assert_eq!(ctx.memory().used(), 0);
        let tiny = Ctx::new().with_memory_limit(1);
        let result = analyze(&tiny, &mol, &basis, &density, &task, |_| {
            panic!("admission must precede SCF")
        });
        assert!(matches!(
            result,
            RespResult::Unavailable {
                error: QError::MemoryExceeded { .. }
            }
        ));
        assert_eq!(tiny.memory().used(), 0);
        ctx.cancel_token().cancel();
        let result = analyze(&ctx, &mol, &basis, &density, &task, |_| {
            panic!("cancellation must precede SCF")
        });
        assert!(matches!(
            result,
            RespResult::Unavailable {
                error: QError::Cancelled { .. }
            }
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
}
