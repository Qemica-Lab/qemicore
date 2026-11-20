//! Native real-space partitions of the supplied full retained SCF density.
use super::{
    CalcResult, Ctx, Input, InteractionPropertyFailure, JobSpec, Matrix, Properties, Result,
    diagnostic, invalid,
};
use crate::settings::ChargeScheme;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::{bader::BaderResult, job::TaskSpec, result::BeckeResult};
use qemicore_mol::Molecule;

pub(super) fn warnings(props: &Properties) -> Vec<Warning> {
    let mut warnings = Vec::new();
    if let Some(BaderResult::Computed { data }) = &props.bader {
        if data.convergence.as_ref().is_some_and(|c| {
            c.stop != qemicore_common::schema::bader_convergence::BaderConvergenceStop::Converged
        }) {
            warnings.push(Warning {
                code:"BADER_NOT_CONVERGED".into(), severity:Severity::Warning,
                stage:"population/bader/convergence".into(),
                message:"Bader grid/box convergence stopped at a round or grid-domain limit. The last complete fine-expanded populations and comparison history are retained; they are not converged charges.".into(),
            });
        }
        if data.charges.iter().any(Option::is_none) {
            warnings.push(Warning {
                code:"BADER_ASSIGNMENT_INCOMPLETE".into(), severity:Severity::Warning,
                stage:"population/bader".into(),
                message:"Bader basins were integrated, but geometric atom assignment is incomplete. Null charges are unresolved; raw basin populations are retained in props.bader.".into(),
            });
        }
    }
    warnings
}

pub(super) fn workspace(n: usize, task: &TaskSpec, mol: &Molecule) -> Result<u64> {
    match task
        .charges
        .as_deref()
        .map(ChargeScheme::parse)
        .transpose()?
    {
        Some(ChargeScheme::Becke) => crate::becke::workspace_bytes(
            mol.len(),
            n,
            crate::settings::resolve_grid(task.charge_grid.as_ref())?,
        ),
        Some(ChargeScheme::Bader) => crate::bader::convergence::job_workspace_bytes(
            &Ctx::new(),
            mol,
            n,
            task.bader.unwrap_or_default(),
            task.bader_convergence,
        )?
        .checked_add(crate::bader::reference_bytes(n)?)
        .ok_or_else(|| invalid("Bader property workspace overflow")),
        _ => Ok(0),
    }
}

pub(super) fn geometry_bound_workspace(n: usize, task: &TaskSpec, mol: &Molecule) -> Result<u64> {
    if task
        .charges
        .as_deref()
        .map(ChargeScheme::parse)
        .transpose()?
        == Some(ChargeScheme::Bader)
    {
        crate::bader::convergence::geometry_bound_job_workspace_bytes(
            n,
            mol.len(),
            task.bader.unwrap_or_default(),
            task.bader_convergence,
        )?
        .checked_add(crate::bader::reference_bytes(n)?)
        .ok_or_else(|| invalid("Bader whole-geometry property workspace overflow"))
    } else {
        // Becke uses the unpruned atom/rule bound, not a geometry-specific grid.
        workspace(n, task, mol)
    }
}

pub(super) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    props: &mut Properties,
    failures: &mut Vec<InteractionPropertyFailure>,
) -> Result<()> {
    match input.resolved.charges {
        Some(ChargeScheme::Becke) => {
            let value = crate::becke::charges(
                ctx,
                &input.mol,
                &input.basis,
                density,
                spins,
                input
                    .resolved
                    .charge_grid
                    .ok_or_else(|| invalid("missing population grid"))?,
            );
            props.becke = diagnostic(ctx, failures, "becke", value)?
                .map(|data| BeckeResult::Computed { data });
        }
        Some(ChargeScheme::Bader) => {
            let value = match crate::bader::analyze(
                ctx,
                &input.mol,
                &input.basis,
                density,
                spins,
                input.spec.task.bader.unwrap_or_default(),
                input.spec.task.bader_convergence,
            ) {
                BaderResult::Computed { data } => Ok(data),
                BaderResult::Unavailable { error } => Err(error),
            };
            props.bader = diagnostic(ctx, failures, "bader", value)?
                .map(|data| BaderResult::Computed { data });
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn current(
    ctx: &Ctx,
    result: &CalcResult,
    spec: &JobSpec,
    mol: &Molecule,
    failures: &[InteractionPropertyFailure],
) -> bool {
    let Some(props) = &result.props else {
        return false;
    };
    if let Some(BaderResult::Computed { data }) = &props.bader
        && data.charges.len() != mol.len()
    {
        return false;
    }
    if !result
        .warnings
        .iter()
        .filter(|w| {
            matches!(
                w.code.as_str(),
                "BADER_NOT_CONVERGED" | "BADER_ASSIGNMENT_INCOMPLETE"
            )
        })
        .eq(warnings(props).iter())
    {
        return false;
    }
    let becke_failed = failures.iter().any(|f| f.property == "becke");
    let bader_failed = failures.iter().any(|f| f.property == "bader");
    match spec.task.charges.as_deref() {
        Some("becke") => {
            props.bader.is_none()
                && !bader_failed
                && match &props.becke {
                    Some(BeckeResult::Computed { data }) => {
                        !becke_failed
                            && crate::becke::data_current(data, spec, mol).unwrap_or(false)
                    }
                    Some(BeckeResult::Unavailable { .. }) => false,
                    None => becke_failed,
                }
        }
        Some("bader") => {
            props.becke.is_none()
                && !becke_failed
                && match &props.bader {
                    Some(BaderResult::Computed { .. }) => {
                        !bader_failed && crate::bader::is_current(ctx, result, spec)
                    }
                    Some(BaderResult::Unavailable { .. }) => false,
                    None => bader_failed,
                }
        }
        _ => props.becke.is_none() && props.bader.is_none() && !becke_failed && !bader_failed,
    }
}
