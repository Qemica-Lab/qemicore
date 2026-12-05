//! Ordinary exact ROHF gradient dispatch, admission and cache boundaries.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{job::JobSpec, plan::PlanDocument, result::CalcResult},
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, driver::FockBuild, grad::analytic::restricted_open, rohf};
use qemicore_tensor::workspace::Reservation;

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "default": "analytic for exact dense/direct ROHF; finite-difference for fitted ROHF",
        "kohn_sham": "with a functional (ROKS) the same assembly on the Kohn-Sham spin operators, the exact exchange scaled by the functional's fraction, plus the functional's own quadrature gradient; consumers gradient and optimize only",
        "numerical_override": "explicit task.step in Bohr",
        "consumers": ["gradient", "optimize", "frequencies", "saddle", "irc", "neb"],
        "convention": "roothaan; physical spin Focks and shared-orbital Pulay multiplier",
        "requires": "full-rank stationary all-electron point-nuclear zero-field native reference",
        "angular_momenta": ["s", "p", "d", "f", "g", "h", "i"],
        "memory": "shape-only conservative output, matrices and concurrent shell-pair scratch admission",
        "projected_reference": "refused; explicitly request task.step for numerical gradients",
        "external_runtime_required": false, "certified_error_bound": false
    })
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case("ROHF")
        && !crate::frequency_response::requested(spec)
        && crate::settings::uses_analytic_gradient(spec)
}

// Parent reference and concurrent inner-SCF matrices survive the integral
// reservations. Also cover the Cartesian Hessian/mode matrices and returned
// components. This is conservative shape admission, not a measured RSS bound.
fn retained_bytes(mol: &Molecule, basis: &BasisSet) -> Result<u64> {
    let n = basis.n_functions() as u64;
    let a = mol.len() as u64;
    n.checked_mul(n)
        .and_then(|x| x.checked_mul(64 * 8))
        .and_then(|x| a.checked_mul(a)?.checked_mul(9 * 32 * 8)?.checked_add(x))
        .and_then(|x| x.checked_add(1 << 20))
        .ok_or_else(overflow)
}

pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    restricted_open::work_plan(ctx, mol, basis)?
        .required_bytes
        .checked_add(retained_bytes(mol, basis)?)
        .ok_or_else(overflow)
}

pub(crate) fn admit<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &Molecule,
) -> Result<Option<Reservation<'a>>> {
    if !requested(spec) {
        return Ok(None);
    }
    let plan = crate::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    let basis = BasisSet::build(&plan.basis.name, mol)?;
    let retained = Reservation::new(ctx, retained_bytes(mol, &basis)?)?;
    validate_rank(ctx, mol, &basis, crate::settings::resolve(spec)?.scf)?;
    Ok(Some(retained))
}

fn validate_rank(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, settings: ScfSettings) -> Result<()> {
    let overlap = MdEngine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    if qemicore_tensor::linalg::sqrt_inv_sym(ctx, &overlap, settings.linear_dependency_threshold)?
        .cols()
        != basis.n_functions()
    {
        return Err(QError::Unsupported {
            what: "analytic ROHF gradient with a projected overlap space".into(),
            hint: Some("use a full-rank basis/cutoff, or set task.step for numerical gradients; rank/root continuity is not certified".into()),
        });
    }
    Ok(())
}

/// The energy and analytic gradient of a restricted open-shell reference at
/// this geometry: Hartree–Fock, or with `xc` restricted open-shell
/// Kohn–Sham — the same driver and the same assembly with the functional's
/// term in the two spin operators, and the functional's own gradient (its
/// quadrature differentiated with its basis functions and weights) added.
pub(crate) fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    xc: Option<&qemicore_dft::contribution::XcContribution>,
) -> Result<(f64, Vec<[f64; 3]>)> {
    if !matches!(settings.fock, FockBuild::Dense | FockBuild::Direct) {
        return Err(QError::Unsupported {
            what: "analytic fitted ROHF gradient".into(),
            hint: Some("use numerical gradients for a density-fitted reference".into()),
        });
    }
    let bytes = restricted_open::work_plan(ctx, mol, basis)?.required_bytes;
    ctx.memory().check(
        bytes
            .checked_add(crate::ks_response::integral_bytes(
                mol,
                basis.n_functions(),
                settings.fock,
            )?)
            .ok_or_else(overflow)?,
    )?;
    // Recheck at every moved geometry, before spending an SCF on a projected
    // reference. Never change the algorithm silently midway through a path.
    validate_rank(ctx, mol, basis, settings)?;
    let Some(xc) = xc else {
        let state = rohf::run(ctx, mol, basis, &MdEngine, settings)?;
        let gradient = restricted_open::gradient(ctx, mol, basis, &state)?;
        return Ok((state.energy_total, gradient.components));
    };
    let state = rohf::run_with_contribution(
        ctx,
        mol,
        basis,
        &MdEngine,
        settings,
        rohf::Convention::default(),
        Some(xc),
    )?;
    let mut components =
        restricted_open::gradient_with_term(ctx, mol, basis, &state, xc)?.components;
    let functional = xc.gradient(ctx, basis, &state.density_alpha, &state.density_beta)?;
    for (found, own) in components.iter_mut().zip(&functional) {
        for (component, term) in found.iter_mut().zip(own) {
            *component += term;
        }
    }
    Ok((state.energy_total, components))
}

pub(crate) fn cached_plan(
    ctx: &Ctx,
    spec: &JobSpec,
    has_store: bool,
) -> Result<Option<PlanDocument>> {
    if !has_store || !requested(spec) {
        return Ok(None);
    }
    let plan = crate::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    let mol = crate::settings::molecule_of(&plan.spec)?;
    let basis = BasisSet::build(&plan.basis.name, &mol)?;
    let _retained = Reservation::new(ctx, retained_bytes(&mol, &basis)?)?;
    validate_rank(ctx, &mol, &basis, crate::settings::resolve(&plan.spec)?.scf)?;
    Ok(Some(plan))
}

pub(crate) fn is_current(hit: &CalcResult, plan: Option<&PlanDocument>) -> bool {
    let Some(plan) = plan else {
        return true;
    };
    if hit.run.id != plan.run_id {
        return false;
    }
    if matches!(
        plan.spec.task.prop.as_str(),
        "gradient" | "optimize" | "saddle"
    ) {
        return hit.gradient.as_ref().is_some_and(|g| {
            g.method == "analytic"
                && g.step.is_none()
                && g.components.len()
                    == crate::settings::molecule_of(&plan.spec).map_or(0, |m| m.len())
                && g.components.iter().flatten().all(|x| x.is_finite())
        });
    }
    true
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "gradient.rohf.workspace".into(),
        message: "ordinary ROHF gradient workspace overflow".into(),
    }
}
