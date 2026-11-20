//! Analytic nuclear-Hessian frequency dispatch on one native HF/KS reference.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::{EngineSpec, JobSpec},
        plan::PlanDocument,
    },
};
use qemicore_mol::Molecule;
use qemicore_scf::cphf::directional::molecular;
use qemicore_tensor::workspace::Reservation;

mod cache;
mod evaluate;
mod ks;
mod reference;
mod spectroscopy;
pub(crate) use cache::is_current;
pub(crate) use evaluate::normal_modes;
pub(crate) use evaluate::run;
pub(crate) use reference::Reference;
pub(crate) use spectroscopy::attach;
pub(crate) use spectroscopy::static_response;

pub(crate) const ALGORITHM: &str = "native-rhf-hyperdual-cphf-frequencies-v1";
pub(crate) const UHF_ALGORITHM: &str = "native-uhf-hyperdual-cphf-frequencies-v1";
pub(crate) const ROHF_ALGORITHM: &str = "native-rohf-hyperdual-cphf-frequencies-v1";
pub(crate) const RKS_ALGORITHM: &str = "native-rks-hyperdual-cpks-frequencies-v1";
pub(crate) const UKS_ALGORITHM: &str = "native-uks-hyperdual-cpks-frequencies-v1";
pub(crate) const RETAINED_BYTES: u64 = 4 << 20;

pub(crate) use crate::infrared_response::{kohn_sham, response_tolerance};

pub(super) fn response_max_iterations(spec: &JobSpec) -> usize {
    if kohn_sham(spec) {
        qemicore_scf::cpks::MAX_ITERATIONS
    } else {
        qemicore_scf::cphf::MAX_ITERATIONS
    }
}

pub(crate) fn unrestricted(spec: &JobSpec) -> bool {
    crate::infrared_response::unrestricted(spec)
}

pub(crate) fn restricted_open(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case("ROHF")
}

pub(crate) fn reference_convention(spec: &JobSpec) -> Option<&'static str> {
    restricted_open(spec).then_some("roothaan")
}

pub(crate) fn algorithm(spec: &JobSpec) -> &'static str {
    if kohn_sham(spec) {
        if unrestricted(spec) {
            UKS_ALGORITHM
        } else {
            RKS_ALGORITHM
        }
    } else if unrestricted(spec) {
        UHF_ALGORITHM
    } else if restricted_open(spec) {
        ROHF_ALGORITHM
    } else {
        ALGORITHM
    }
}

pub(crate) fn reference_label(spec: &JobSpec) -> &'static str {
    if kohn_sham(spec) {
        if unrestricted(spec) { "UKS" } else { "RKS" }
    } else if unrestricted(spec) {
        "UHF"
    } else if restricted_open(spec) {
        "ROHF"
    } else {
        "RHF"
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == "frequencies" && spec.engine.hessian_response.as_deref() == Some("analytic")
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<bool> {
    let Some(route) = spec.engine.hessian_response.as_deref() else {
        return Ok(false);
    };
    if spec.task.prop != "frequencies" {
        return Err(invalid("a Hessian route applies only to frequency jobs"));
    }
    match route {
        "finite-difference" => return Ok(false),
        "analytic" => (),
        _ => return Err(invalid("choose analytic or finite-difference")),
    }
    if spec.engine.hessian_step.is_some() || spec.task.step.is_some() {
        return Err(invalid(
            "analytic Hessians have no gradient/Hessian displacement; omit engine.hessian_step and task.step",
        ));
    }
    if !matches!(
        spec.method.method.to_ascii_uppercase().as_str(),
        "HF" | "RHF" | "UHF" | "ROHF"
    ) || (spec.method.method.eq_ignore_ascii_case("RHF") && spec.mol.mult != 1)
        || (kohn_sham(spec) && restricted_open(spec))
        || !spec.method.solvent.is_empty()
        || spec.method.nuclei.is_some()
        || spec.task.target.is_some()
        || spec.engine.fock.as_deref().is_some_and(|f| f != "dense")
        || qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some()
    {
        return Err(QError::Unsupported { what: "analytic nuclear Hessian for this reference".into(),
            hint: Some("use all-electron RHF/UHF/ROHF/HF (optionally a functional on RHF/UHF/HF) with one fixed basis and dense Fock; fitted, relativistic/model, basis-ladder and accuracy-target Hessians are not implemented".into()) });
    }
    Ok(true)
}

pub(crate) fn materialize_defaults(spec: &mut JobSpec) {
    if !requested(spec) {
        return;
    }
    spec.engine
        .convergence
        .get_or_insert(molecular::CONVERGENCE);
    spec.engine
        .max_iterations
        .get_or_insert(molecular::MAX_SCF_ITERATIONS);
    spec.engine
        .linear_dependency_threshold
        .get_or_insert(molecular::LINEAR_DEPENDENCY_THRESHOLD);
    spec.engine.guess.get_or_insert_with(|| "core".into());
}

pub(crate) fn validate_controls(actual: &EngineSpec, expected: &EngineSpec) -> Result<()> {
    let actual = serde_json::to_value(actual).map_err(|e| invalid(&e.to_string()))?;
    let expected = serde_json::to_value(expected).map_err(|e| invalid(&e.to_string()))?;
    for key in [
        "convergence",
        "max_iterations",
        "linear_dependency_threshold",
        "diis_space",
        "guess",
        "level_shift",
        "fock",
        "second_order",
        "stability",
    ] {
        if actual[key] != expected[key] {
            return Err(QError::InvalidInput {
                field: format!("engine.{key}"),
                message: format!(
                    "analytic frequency reference requires {}; omit this conflicting control or use the finite-difference Hessian",
                    expected[key]
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_domain(spec: &JobSpec, mol: &Molecule, basis: &BasisSet) -> Result<()> {
    if requested(spec) {
        resolve(spec)?;
        mol.validate()?;
        qemicore_ints::autodiff::validate(mol, basis)?;
        let occupied = if unrestricted(spec) || restricted_open(spec) {
            mol.occupation()?.alpha
        } else {
            mol.n_occupied_closed_shell()?
        };
        if occupied > basis.n_functions() {
            return Err(invalid("not enough orbitals for the reference occupation"));
        }
    }
    Ok(())
}

fn factor_bytes(spec: &JobSpec, functions: usize) -> u64 {
    if spec.engine.cholesky_threshold.is_some() {
        8 * (functions as u64).pow(4)
    } else {
        0
    }
}

// Additional to the ordinary plan's dense ERI bytes. The second dense-sized
// allowance covers retained factorization vectors if requested. The 64 MiB
// spectroscopy stage covers bounded native displaced SCF/CPHF work without
// treating the unscreened reference as released while modes still consume it.
pub(crate) fn workspace_bytes(spec: &JobSpec, functions: usize, atoms: usize) -> Result<u64> {
    if kohn_sham(spec) {
        return ks::workspace_bytes(spec, functions, atoms);
    }
    let hessian = molecular::hessian::OUTPUT_BYTES
        + if unrestricted(spec) {
            qemicore_scf::cphf::directional::unrestricted::molecular::hessian::WORKSPACE_BYTES
        } else if restricted_open(spec) {
            qemicore_scf::cphf::directional::restricted_open::molecular::hessian::WORKSPACE_BYTES
        } else {
            molecular::hessian::WORKSPACE_BYTES
        }
        + qemicore_ints::autodiff::second::WORKSPACE_BYTES;
    let scratch = if spec.engine.ir_step.is_some() || spec.engine.raman_step.is_some() {
        hessian.max(64 << 20)
    } else {
        hessian
    };
    Ok(RETAINED_BYTES + molecular::REFERENCE_BYTES + scratch + factor_bytes(spec, functions))
}

pub(crate) fn admit<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<Option<Reservation<'a>>> {
    if !requested(spec) {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    validate_domain(spec, mol, basis)?;
    let plan = crate::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    // Source ERIs copied to the ordinary parent only for its factorization;
    // native-reference ERIs are already charged by molecular::Reference.
    Ok(Some(Reservation::new(
        ctx,
        RETAINED_BYTES
            + 2 * factor_bytes(spec, basis.n_functions())
            + crate::isotope_spectrum::wire_bytes(spec)?,
    )?))
}

pub(crate) fn cached_plan(
    ctx: &Ctx,
    spec: &JobSpec,
    has_store: bool,
) -> Result<Option<PlanDocument>> {
    if !requested(spec) || !has_store {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    let plan = crate::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    let mol = crate::settings::molecule_of(&plan.spec)?;
    let basis = BasisSet::build(&plan.basis.name, &mol)?;
    crate::infrared_response::validate_primary_rank(
        ctx,
        &mol,
        &basis,
        molecular::LINEAR_DEPENDENCY_THRESHOLD,
    )?;
    Ok(Some(plan))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.hessian_response".into(),
        message: message.into(),
    }
}
