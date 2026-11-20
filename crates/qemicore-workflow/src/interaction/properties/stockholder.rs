//! Neutral native references applied to the actual retained molecular density.
use super::{
    Ctx, Input, InteractionPropertyFailure, Matrix, Properties, QError, Result, diagnostic,
};
use crate::settings::{ChargeScheme, Resolved};
use qemicore_basis::BasisSet;
use qemicore_common::schema::{job::TaskSpec, result::HirshfeldBlock};
use qemicore_dft::grid::GridSettings;
use qemicore_mol::Molecule;

const LIMITS: &str = " Neutral Hirshfeld reference convention: retained-native-neutral-stockholder/1. Isolated neutral-atom SCFs use native dense integrals, fractional occupations and per-element reuse; they do not rerun the molecular SCF. The ordinary non-DFT default Becke grid and raw molecular/promolecule quadrature integrals are retained without charge rescaling. The promolecule targets the sum of nuclear charges, not the molecular electron count for ions. CM5 and iterative ionic references are not included; no physical-accuracy or quadrature-convergence certificate.";

const CM5_LIMITS: &str = " Native correction convention: retained-native-cm5/1. Raw Hirshfeld charges and native CM5-corrected charges are separate. The unchanged H-Ar pair correction uses the CM5PAC-2015-verified decimal parameters; source hashes, Apache-2.0 license, radius attribution and historical provenance are retained in data/cm5. The correction needs no additional atomic or molecular SCF and does not rescale quadrature counts. It is not CM5M, a force-field compatibility certificate or universal patent clearance.";

fn requested(scheme: Option<ChargeScheme>) -> bool {
    matches!(scheme, Some(ChargeScheme::Hirshfeld | ChargeScheme::Cm5))
}

pub(super) fn correction_workspace(atoms: usize) -> Result<u64> {
    // Raw charges plus radii, pair-correction and corrected-charge vectors,
    // their descriptors and bounded construction scratch. Reserve this owner
    // while the native partition is live; result storage is funded by caller.
    u64::try_from(atoms)
        .ok()
        .and_then(|n| n.checked_mul(32))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| super::invalid("CM5 correction workspace overflow"))
}

pub(in crate::interaction) fn workspace(
    ctx: &Ctx,
    resolved: &Resolved,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<u64> {
    if resolved.charges == Some(ChargeScheme::HirshfeldI) {
        return super::ionic::workspace(ctx, resolved, mol, basis);
    }
    if !requested(resolved.charges) {
        return Ok(0);
    }
    // Retained jobs are non-DFT and reject engine.grid/task.charge_grid here.
    // Plan actual embedded atomic bases under the caller's preparation budget;
    // carry the quote into every candidate/property owner, never just AO shape.
    let native =
        crate::hirshfeld::native_workspace_bytes(ctx, mol, basis, GridSettings::default())?;
    if resolved.charges == Some(ChargeScheme::Cm5) {
        native
            .checked_add(correction_workspace(mol.len())?)
            .filter(|&n| isize::try_from(n).is_ok())
            .ok_or_else(|| super::invalid("CM5 combined workspace overflow"))
    } else {
        Ok(native)
    }
}

pub(super) fn model(task: &TaskSpec) -> String {
    if task.charges.as_deref() == Some("hirshfeld-i") {
        let mut model = super::MODEL.replace(
            "no additional SCF or external runtime.",
            "no additional molecular SCF or external runtime.",
        );
        model.push_str(super::ionic::LIMITS);
        return model;
    }
    if matches!(task.charges.as_deref(), Some("hirshfeld" | "cm5")) {
        let mut model = super::MODEL.replace(
            "no additional SCF or external runtime.",
            "no additional molecular SCF or external runtime.",
        );
        if task.charges.as_deref() == Some("cm5") {
            model.push_str(&LIMITS.replace(
                "CM5 and iterative ionic references are not included;",
                "Iterative ionic references are not included;",
            ));
            model.push_str(CM5_LIMITS);
        } else {
            model.push_str(LIMITS);
        }
        model
    } else {
        super::MODEL.into()
    }
}

pub(super) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    density: &Matrix<f64>,
    props: &mut Properties,
    failures: &mut Vec<InteractionPropertyFailure>,
) -> Result<()> {
    if requested(input.resolved.charges) {
        let scheme = input.resolved.charges.expect("requested stockholder");
        props.hirshfeld = diagnostic(
            ctx,
            failures,
            scheme.name(),
            produce(ctx, input, density, scheme),
        )?;
    }
    Ok(())
}

fn produce(
    ctx: &Ctx,
    input: &Input<'_>,
    density: &Matrix<f64>,
    scheme: ChargeScheme,
) -> Result<HirshfeldBlock> {
    ctx.check_cancelled()?;
    let _correction = if scheme == ChargeScheme::Cm5 {
        // This small but simultaneous quota must not be elided by the generic
        // Reservation's 1 MiB threshold. Its context owns an exact parent charge.
        Some(ctx.reserve_memory(correction_workspace(input.mol.len())?)?)
    } else {
        None
    };
    let p = crate::hirshfeld::charges_native(
        ctx,
        &input.mol,
        &input.basis,
        density,
        GridSettings::default(),
    )?;
    let cm5 = if scheme == ChargeScheme::Cm5 {
        let stage = ctx.stage("cm5-correction");
        stage.ctx().check_cancelled()?;
        let corrected = qemicore_props::cm5::cm5(&input.mol, &p.charges)?;
        stage.ctx().check_cancelled()?;
        if corrected.len() != input.mol.len() || corrected.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "retained CM5 correction".into(),
                message: "nonfinite or malformed corrected charges".into(),
            });
        }
        Some(corrected)
    } else {
        None
    };
    Ok(HirshfeldBlock {
        scheme: scheme.name().into(),
        charges: p.charges,
        cm5,
        electrons: p.electrons,
        promolecule_electrons: p.promolecule_electrons,
        points: p.points,
    })
}

pub(super) fn current(
    props: &Properties,
    task: &TaskSpec,
    mol: &Molecule,
    failures: &[InteractionPropertyFailure],
) -> bool {
    let neutral_failed = failures.iter().any(|f| f.property == "hirshfeld");
    let cm5_failed = failures.iter().any(|f| f.property == "cm5");
    let (scheme, failed, other_failed) = match task.charges.as_deref() {
        Some("hirshfeld") => ("hirshfeld", neutral_failed, cm5_failed),
        Some("cm5") => ("cm5", cm5_failed, neutral_failed),
        _ => return props.hirshfeld.is_none() && !neutral_failed && !cm5_failed,
    };
    if other_failed {
        return false;
    }
    match &props.hirshfeld {
        None => failed,
        Some(p) => {
            !failed
                && p.scheme == scheme
                && match (&p.cm5, scheme) {
                    (None, "hirshfeld") => true,
                    (Some(values), "cm5") => {
                        values.len() == mol.len() && values.iter().all(|v| v.is_finite())
                    }
                    _ => false,
                }
                && p.charges.len() == mol.len()
                && p.charges.iter().all(|v| v.is_finite())
                && p.electrons.is_finite()
                && p.promolecule_electrons.is_finite()
                && p.points > 0
                && GridSettings::default()
                    .max_points(mol.len())
                    .is_ok_and(|n| p.points <= n)
        }
    }
}
