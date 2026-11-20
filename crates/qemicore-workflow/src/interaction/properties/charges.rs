//! Native charge fits of the actual retained, full SCF reference density.
use super::{
    Ctx, Input, InteractionPropertyFailure, Matrix, Properties, QError, Result, diagnostic,
};
use crate::{esp::valid_esp, settings::ChargeScheme};
use qemicore_common::schema::{
    job::TaskSpec,
    result::{EspBlock, RespResult},
};
use qemicore_mol::Molecule;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.charges".into(),
        message: message.into(),
    }
}

/// Validate size before the retained resolver clones any request controls.
pub(in crate::interaction) fn validate_request(task: &TaskSpec) -> Result<()> {
    if task.charges.as_ref().is_some_and(|s| s.len() > 32) {
        return Err(invalid("bounded retained ESP/RESP request required"));
    }
    super::super::ensemble::validate_request(task)?;
    if task
        .charge_grid
        .as_ref()
        .and_then(|g| g.preset.as_ref())
        .is_some_and(|s| s.len() > 32)
    {
        return Err(invalid("bounded population grid preset required"));
    }
    if let Some(name) = &task.charges {
        ChargeScheme::parse(name)?;
    }
    if let Some(s) = &task.resp
        && (s.stage_two_free.len() > 256
            || [&s.stage_one_equivalences, &s.stage_two_equivalences]
                .into_iter()
                .any(|groups| {
                    groups.len() > 256
                        || groups
                            .iter()
                            .try_fold(0_usize, |sum, g| sum.checked_add(g.len()))
                            .is_none_or(|n| n > 256)
                }))
    {
        return Err(invalid(
            "RESP constraints exceed the 256-atom native domain",
        ));
    }
    if task.resp_topology.as_ref().is_some_and(|s| {
        s.bonds.len() > 32_640 || s.formal_charges.len() > 256 || s.isotopes.len() > 256
    }) || task
        .resp_import
        .as_ref()
        .is_some_and(|s| s.formal_charges.len() > 256 || s.isotopes.len() > 256)
    {
        return Err(invalid(
            "RESP topology/labels exceed the 256-atom native domain",
        ));
    }
    Ok(())
}

pub(super) fn workspace(task: &TaskSpec, mol: &Molecule) -> Result<u64> {
    let Some(name) = &task.charges else {
        return Ok(0);
    };
    match ChargeScheme::parse(name)? {
        ChargeScheme::Becke
        | ChargeScheme::Bader
        | ChargeScheme::Hirshfeld
        | ChargeScheme::HirshfeldI
        | ChargeScheme::Cm5 => Ok(0), // Separate partition admission.
        ChargeScheme::Esp(scheme) => qemicore_props::esp::workspace_bytes(mol, scheme),
        ChargeScheme::RespTwoStage => {
            if let Some(bytes) = crate::resp::mapped::workspace(&Ctx::new(), task, mol)? {
                return Ok(bytes);
            }
            if !(1..=256).contains(&mol.len()) {
                return Err(invalid("RESP requires 1–256 atoms"));
            }
            let n = mol.len() as u64;
            let count = task.resp_ensemble.as_ref().map_or(1, |s| s.weights.len()) as u64;
            if !(1..=64).contains(&count) {
                return Err(invalid("RESP requires 1–64 conformers"));
            }
            // Existing fit_resp surface allowance plus fit_samples normal/KKT
            // work and topology assignment. The latter runs before fitting;
            // summing both remains conservative. These are not new reservations
            // inside the native kernels, whose guards remain unchanged.
            Ok((16 << 20)
                + 64 * 4096 * n * count
                + (1 << 20)
                + if task.resp_ensemble.is_some() {
                    160
                } else {
                    128
                } * (n + 1).pow(2)
                + (1 << 20)
                + 64 * n.pow(2))
        }
    }
}

pub(super) fn geometry_bound_workspace(task: &TaskSpec, mol: &Molecule) -> Result<u64> {
    match task
        .charges
        .as_deref()
        .map(ChargeScheme::parse)
        .transpose()?
    {
        Some(ChargeScheme::Esp(scheme)) => {
            qemicore_props::esp::geometry_bound_workspace_bytes(mol, scheme)
        }
        // Two-stage RESP already funds element/atom-count shell capacities.
        _ => workspace(task, mol),
    }
}

pub(super) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    density: &Matrix<f64>,
    props: &mut Properties,
    failures: &mut Vec<InteractionPropertyFailure>,
) -> Result<()> {
    match input.resolved.charges {
        None
        | Some(
            ChargeScheme::Becke
            | ChargeScheme::Bader
            | ChargeScheme::Hirshfeld
            | ChargeScheme::HirshfeldI
            | ChargeScheme::Cm5,
        ) => {}
        Some(ChargeScheme::Esp(scheme)) => {
            let fit =
                qemicore_props::esp::owned::fit(ctx, &input.mol, &input.basis, density, scheme)
                    .map(|owned| {
                        // Fixed atomic and family/nuclear result owners already
                        // cover this fourth charge/spin vector after handoff.
                        let v = owned.into_value();
                        EspBlock {
                            scheme: v.scheme.name().into(),
                            charges: v.charges,
                            points: v.points,
                            rms: v.rms,
                            relative_rms: v.relative_rms,
                            conditioning: v.conditioning,
                            dipole_au: v.dipole_au,
                        }
                    })
                    .and_then(|v| {
                        if valid_esp(&v, scheme.name(), &input.mol) {
                            Ok(v)
                        } else {
                            Err(QError::Numeric {
                                operation: "retained ESP".into(),
                                message: "invalid native charge-fit diagnostics".into(),
                            })
                        }
                    });
            props.esp = diagnostic(ctx, failures, "esp", fit)?;
        }
        Some(ChargeScheme::RespTwoStage) => {
            let fit = match crate::resp::requested(
                ctx,
                &input.mol,
                &input.basis,
                density,
                &input.spec.task,
            ) {
                Some(RespResult::Unavailable { error }) => Err(error),
                Some(value @ RespResult::Computed { .. }) => Ok(value),
                Some(RespResult::ComputedMapped { .. }) => {
                    Err(invalid("mapped RESP requires the ensemble producer"))
                }
                None => Err(invalid("missing canonical two-stage RESP controls")),
            };
            // The ordinary producer encodes resource refusal in Unavailable.
            // Retained jobs must propagate it through their top-level contract.
            props.resp = diagnostic(ctx, failures, "resp", fit)?;
        }
    }
    Ok(())
}

pub(super) fn current(
    ctx: &Ctx,
    props: &Properties,
    task: &TaskSpec,
    mol: &Molecule,
    basis: &str,
    failures: &[InteractionPropertyFailure],
) -> bool {
    if task.resp_ensemble.is_some() {
        return false; // Ensembles require complete native replay, not metadata checks.
    }
    let esp_failed = failures.iter().any(|f| f.property == "esp");
    let resp_failed = failures.iter().any(|f| f.property == "resp");
    match task.charges.as_deref().map(ChargeScheme::parse).transpose() {
        Ok(
            None
            | Some(
                ChargeScheme::Becke
                | ChargeScheme::Bader
                | ChargeScheme::Hirshfeld
                | ChargeScheme::HirshfeldI
                | ChargeScheme::Cm5,
            ),
        ) => props.esp.is_none() && props.resp.is_none() && !esp_failed && !resp_failed,
        Ok(Some(ChargeScheme::Esp(scheme))) => {
            props.resp.is_none()
                && !resp_failed
                && match &props.esp {
                    Some(v) => !esp_failed && valid_esp(v, scheme.name(), mol),
                    None => esp_failed,
                }
        }
        Ok(Some(ChargeScheme::RespTwoStage)) => {
            props.esp.is_none()
                && !esp_failed
                && match &props.resp {
                    Some(RespResult::Computed { data }) => {
                        !resp_failed
                            && data.points <= (1 << 20)
                            && crate::resp::is_current(ctx, props.resp.as_ref(), task, mol, basis)
                    }
                    Some(RespResult::Unavailable { .. } | RespResult::ComputedMapped { .. }) => {
                        false
                    }
                    None => resp_failed,
                }
        }
        _ => false,
    }
}
