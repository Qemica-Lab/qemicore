//! Native integer-ion stockholder analysis of the full retained SCF density.
use super::{
    CalcResult, Ctx, Input, InteractionPropertyFailure, JobSpec, Matrix, Properties, Result,
    diagnostic, invalid,
};
use crate::settings::{ChargeScheme, Resolved};
use qemicore_basis::BasisSet;
use qemicore_common::{
    error::{Severity, Warning},
    schema::hirshfeld_i::HirshfeldIResult,
};
use qemicore_mol::Molecule;

pub(super) const LIMITS: &str = " Iterative ionic reference convention: retained-native-ionic-stockholder/1. The full retained SCF molecular density is reused without another molecular SCF. Requested integer-ion references use native RHF/Roothaan ROHF with explicit Aufbau/Hund multiplicities and analytic spherical averaging; distinct requested ions are cached lazily. This is not the neutral fractional-occupation convention or the paper's term-averaged ATOMSCF solver. Explicit population-grid, iteration, mixing, ionic-range and refusal controls are retained, with no rescaling or implicit CM5 correction. Cycle limits retain nonconverged populations and unmixed residuals. No free-anion binding, ground-state, quadrature/basis-convergence or physical-charge accuracy certificate.";

const WARNING: &str = "HIRSHFELD_I_NOT_CONVERGED";

pub(super) fn workspace(
    ctx: &Ctx,
    resolved: &Resolved,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<u64> {
    crate::hirshfeld_i::workspace_bytes(
        ctx,
        mol,
        basis,
        resolved
            .charge_grid
            .ok_or_else(|| invalid("missing ionic population grid"))?,
    )
}

pub(super) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    density: &Matrix<f64>,
    props: &mut Properties,
    failures: &mut Vec<InteractionPropertyFailure>,
) -> Result<()> {
    if input.resolved.charges != Some(ChargeScheme::HirshfeldI) {
        return Ok(());
    }
    let value = crate::hirshfeld_i::charges(
        ctx,
        &input.mol,
        &input.basis,
        density,
        input
            .resolved
            .charge_grid
            .ok_or_else(|| invalid("missing ionic population grid"))?,
        input
            .spec
            .task
            .hirshfeld_i
            .ok_or_else(|| invalid("missing canonical ionic controls"))?,
    );
    props.hirshfeld_i =
        diagnostic(ctx, failures, "hirshfeld-i", value)?.map(|data| HirshfeldIResult::Computed {
            data: Box::new(data),
        });
    Ok(())
}

pub(super) fn warnings(props: &Properties) -> Vec<Warning> {
    if matches!(&props.hirshfeld_i, Some(HirshfeldIResult::Computed { data }) if !data.converged) {
        vec![Warning {
            code: WARNING.into(),
            severity: Severity::Warning,
            stage: "population/hirshfeld-i".into(),
            message: "Hirshfeld-I reached its iteration limit. The last populations and unmixed residual are retained in props.hirshfeld_i; they are not converged charges.".into(),
        }]
    } else {
        Vec::new()
    }
}

pub(super) fn current(
    result: &CalcResult,
    spec: &JobSpec,
    mol: &Molecule,
    failures: &[InteractionPropertyFailure],
) -> bool {
    let Some(props) = &result.props else {
        return false;
    };
    let failed = failures.iter().any(|f| f.property == "hirshfeld-i");
    if !result
        .warnings
        .iter()
        .filter(|w| w.code == WARNING)
        .eq(warnings(props).iter())
    {
        return false;
    }
    if spec.task.charges.as_deref() != Some("hirshfeld-i") {
        return props.hirshfeld_i.is_none() && !failed;
    }
    match &props.hirshfeld_i {
        Some(HirshfeldIResult::Computed { data }) => {
            !failed
                && crate::hirshfeld_i::record_is_current(data, spec, mol, &spec.method.basis)
                    .unwrap_or(false)
        }
        Some(HirshfeldIResult::Unavailable { .. }) => false,
        None => failed,
    }
}
