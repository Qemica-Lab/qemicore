//! Bind enclosed comparisons to actual resource-job inputs and operators.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        active_bound::{ActiveBoundInfo, METHOD, MODEL},
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
    },
};
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_resource::budget::active_subspace::determinants::{
    self as det, Sector, Space,
    transformed::{comparison, projection},
};
use qemicore_tensor::dense::Matrix;

pub(crate) mod factors;
pub(crate) mod retained;

pub(crate) const CACHE_PAYLOAD: u64 = 1 << 20;
pub(crate) const CACHE_STORAGE: u64 = 64 << 20;
pub(crate) const OMISSION: &str = "Enclosed active-space term covers the exact finite input model only: earlier AO generation, physical orbital orthonormality, omitted particle sectors and physical accuracy remain unestimated.";

pub(crate) fn add_omissions(
    estimate: &mut qemicore_resource::Estimate,
    active: Option<&qemicore_common::schema::result::ActiveSpaceInfo>,
) {
    if active.is_some_and(|a| a.bound.is_some()) {
        estimate.budget.missing.push(OMISSION);
        estimate.budget.budget.omitted.push(OMISSION.into());
        if active.is_some_and(|a| a.bound.as_ref().is_some_and(|b| b.factor_input.is_some())) {
            estimate.budget.missing.push(factors::OMISSION);
            estimate
                .budget
                .budget
                .omitted
                .push(factors::OMISSION.into());
        }
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.active_space.diagnostic".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .active_space
        .as_ref()
        .and_then(|a| a.diagnostic.as_deref())
        .is_some_and(|s| s.eq_ignore_ascii_case("enclosed"))
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<bool> {
    match spec
        .task
        .active_space
        .as_ref()
        .and_then(|a| a.construction.as_deref())
    {
        None => {}
        Some(s) if s.eq_ignore_ascii_case("legacy") => {}
        Some(s) if s.eq_ignore_ascii_case("enclosed-hermitian") && requested(spec) => {}
        Some(_) => {
            return Err(invalid(
                "construction must be legacy or enclosed-hermitian; enclosed-hermitian requires diagnostic=enclosed",
            ));
        }
    }
    if !requested(spec) {
        return Ok(false);
    }
    let paired = ["ECP-RHF", "ECP-RKS"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m));
    if paired {
        if spec.task.prop != "resource"
            || spec.cell.is_some()
            || spec.mol.mult != 1
            || spec.task.target.is_some()
            || spec.task.budget.is_some()
            || !construction_requested(spec)
            || spec.engine.interaction.is_some()
        {
            return Err(invalid(
                "paired enclosed requires restricted ECP-RHF/RKS resources, explicit enclosed-hermitian construction and no target/budget or retained interaction",
            ));
        }
        return Ok(true);
    }
    let x2c = ["X2C-RHF", "X2C-RKS"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m));
    if x2c {
        if spec.task.prop != "resource"
            || spec.cell.is_some()
            || spec.mol.mult != 1
            || spec.task.target.is_some()
            || spec.task.budget.is_some()
            || !construction_requested(spec)
            || spec.engine.interaction.is_some()
        {
            return Err(invalid(
                "X2C enclosed requires restricted X2C-RHF/RKS resources, explicit enclosed-hermitian construction and no target/budget or retained interaction",
            ));
        }
        return Ok(true);
    }
    // A paired-ECP or X2C ROHF window: refused in that route's terms, not in
    // the ordinary route's below, which names methods it could not switch to.
    if ["ECP-ROHF", "X2C-ROHF"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
    {
        return Err(invalid(
            "the enclosed comparison and enclosed-hermitian construction require a closed-shell restricted reference (ECP-RHF/RKS or X2C-RHF/RKS on these routes); neither is implemented for an ECP-ROHF or X2C-ROHF window, which takes no diagnostic",
        ));
    }
    if spec.task.prop != "resource"
        || spec.cell.is_some()
        || spec.mol.mult != 1
        || !["HF", "RHF", "MP2"]
            .iter()
            .any(|m| spec.method.method.eq_ignore_ascii_case(m))
        || !spec.method.functional.is_empty()
        || spec.method.xc.is_some()
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
        || if spec.engine.interaction.is_some() {
            !retained::supported(spec)
        } else {
            !factors::supported(spec)
        }
    {
        return Err(invalid(
            "enclosed requires a closed-shell HF/RHF/MP2 resource job without functional or target/budget contracts; Cholesky and retained providers require enclosed-hermitian construction. Retained and automatic providers support source-bound allocation on actual candidates, not fresh THC rank-family fits. THC controls require a THC provider/candidate. DF allocation requires explicit orbital accounting; simultaneous SF/THC allocation requires joint controls",
        ));
    }
    Ok(true)
}

pub(crate) fn construction_requested(spec: &JobSpec) -> bool {
    spec.task
        .active_space
        .as_ref()
        .and_then(|a| a.construction.as_deref())
        .is_some_and(|s| s.eq_ignore_ascii_case("enclosed-hermitian"))
}

/// Route identity only; request validation and full source replay are separate.
pub(crate) fn factor_source_requested(spec: &JobSpec) -> bool {
    requested(spec)
        && (spec.engine.cholesky_threshold.is_some()
            || matches!(
                spec.engine.interaction,
                Some(
                    qemicore_common::schema::interaction::InteractionSpec::Spectral { .. }
                        | qemicore_common::schema::interaction::InteractionSpec::Thc { .. }
                        | qemicore_common::schema::interaction::InteractionSpec::Automatic { .. }
                )
            ))
}

/// Never coerce retained declarations into Cholesky metadata.
pub(crate) fn source_residual(
    info: &ActiveBoundInfo,
) -> Result<&qemicore_common::schema::active_bound::SourceResidual> {
    source_binding(info).map(|(source, _)| source)
}

/// Actual unrecompressed/recompressed factor count and its authenticated prior.
pub(crate) fn source_binding(
    info: &ActiveBoundInfo,
) -> Result<(
    &qemicore_common::schema::active_bound::SourceResidual,
    usize,
)> {
    term(info)?;
    match (&info.factor_input, &info.retained_input) {
        (Some(f), None) => f.source_residual.as_ref().map(|s| (s, f.actual_factors)),
        (None, Some(r)) => Some((&r.source_residual, r.actual_factors)),
        _ => None,
    }
    .ok_or_else(|| invalid("missing unique enclosed AO/active source binding"))
}

/// Report ceilings must include unrecompressed retained AO Cholesky factors.
pub(crate) fn allocation_factor_ceiling(spec: &JobSpec) -> Result<usize> {
    if spec.engine.interaction.is_none() {
        return Ok(64);
    }
    let mol = crate::settings::molecule_of(spec)?;
    let basis =
        qemicore_basis::BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), &mol)?;
    let n = basis.n_functions();
    if n > 32 {
        return Err(invalid("enclosed supports at most 32 AO functions"));
    }
    Ok((n * (n + 1) / 2).max(64))
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "path":"task.active_space.diagnostic", "value":"enclosed", "method":METHOD,
        "report":"resource.active_space.bound", "confidence":"Bound", "model":MODEL,
        "max_ao_functions":32, "max_full_orbitals":8, "max_full_determinants":4096,
        "exact_symmetry_required":true, "trial":"first selected determinant",
        "native_cache_replay":true, "external_runtime":false,
        "factorized_inputs":true, "encodings":true, "encoded_operator_certificate":false,
        "factorized":factors::capabilities(),
        "retained":retained::capabilities(),
        "construction":{"path":"task.active_space.construction","default":"legacy","options":["legacy","enclosed-hermitian"],"method":projection::METHOD,"requires":"diagnostic=enclosed","changes_resource_operator":true,"changes_classical_operator":false}
    })
}

fn masks(space: &ActiveSpace, n: usize) -> Result<Space> {
    let mask = |indices: &[usize]| -> Result<u32> {
        if n > det::MAX_ORBITALS
            || indices.iter().any(|&p| p >= n)
            || indices.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid(
                "enclosed needs ascending unique core/active indices within eight full orbitals",
            ));
        }
        Ok(indices.iter().fold(0, |m, &p| m | (1 << p)))
    };
    Ok(Space {
        core: mask(&space.core)?,
        active: mask(&space.active)?,
    })
}

pub(crate) fn workspace_bytes(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    ao: usize,
) -> Result<u64> {
    let Some(settings) = resolved.active_space.as_ref().filter(|s| s.enclosed) else {
        return Ok(0);
    };
    if ao > 32 {
        return Err(invalid("enclosed supports at most 32 AO functions"));
    }
    let occupied = mol.occupation()?.alpha;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let mut maximum = None;
    for n in occupied..=ao.min(det::MAX_ORBITALS) {
        for core in 0..=occupied {
            for m in (occupied - core)..=(n - core) {
                if settings.orbitals != 0
                    && (settings.orbitals != m || settings.electrons != 2 * (occupied - core))
                {
                    continue;
                }
                let space = Space {
                    core: (1 << core) - 1,
                    active: ((1 << m) - 1) << core,
                };
                if resolved.cholesky.is_some() {
                    if let Ok(bytes) = factors::workspace_bytes(ao, n, sector, space) {
                        maximum = Some(maximum.unwrap_or(0).max(bytes));
                    }
                } else if let Ok(plan) = comparison::work_plan(ao, n, sector, space) {
                    let extra = if settings.hermitian {
                        projection::workspace_bytes(ao, n, space)?
                    } else {
                        0
                    };
                    maximum = Some(maximum.unwrap_or(0).max(plan.bytes + extra));
                }
            }
        }
    }
    let native = maximum.ok_or_else(|| invalid("no admissible enclosed full sector/selection within eight orbitals and 4096 determinants"))?;
    // Additional caller-owned arrays, trial and selected projection intermediates.
    // The same quote funds two bounded decoded results and exact replay buffers.
    Ok(native
        + 64 * (ao as u64).pow(4)
        + 256 * (ao as u64).pow(2)
        + (1 << 20)
        + 2 * CACHE_STORAGE
        + crate::store::audit::REPLAY_WORKSPACE_BYTES)
}

pub(crate) fn dense(
    ctx: &Ctx,
    h: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    active: &ActiveHamiltonian,
    constructed: bool,
) -> Result<ActiveBoundInfo> {
    ctx.check_cancelled()?;
    if !space.electrons.is_multiple_of(2) {
        return Err(invalid("enclosed requires even active electrons"));
    }
    let occupied = space.core.len() + space.electrons / 2;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let selection = masks(space, coefficients.cols())?;
    let plan = comparison::work_plan(h.rows(), coefficients.cols(), sector, selection)?;
    let _trial_storage = ctx.reserve_memory(8 * plan.selected_dimension as u64)?;
    let mut trial = vec![0.; plan.selected_dimension];
    trial[0] = 1.;
    let evidence = comparison::run(
        ctx,
        comparison::Source {
            one_body: h,
            two_body: eri,
            coefficients,
        },
        sector,
        selection,
        &trial,
        comparison::Active {
            one_body: &active.one_body,
            two_body: &active.two_body,
            scalar_ha: active.core_energy,
        },
    )?;
    let r = evidence.reference();
    Ok(ActiveBoundInfo {
        retained_input: None,
        factor_input: None,
        operator_construction: constructed.then(|| projection::METHOD.into()),
        method: METHOD.into(),
        model: MODEL.into(),
        ao_functions: r.ao_functions(),
        full_orbitals: r.orbitals(),
        alpha_electrons: sector.alpha,
        beta_electrons: sector.beta,
        core: space.core.clone(),
        active: space.active.clone(),
        full_dimension: r.dimensions().0,
        selected_dimension: r.dimensions().1,
        trial_upper_ha: r.trial_energy_upper_ha(),
        complement_lower_ha: r.complement_lower_ha(),
        coupling_upper_ha: r.coupling_norm_upper_ha(),
        restriction_loss_upper_ha: r.loss_upper_ha(),
        operator_mismatch_upper_ha: evidence.operator_mismatch_upper_ha(),
        active_scalar_ha: evidence.active_scalar_ha(),
        minus_ha: evidence.minus_ha(),
        plus_ha: evidence.plus_ha(),
    })
}

// Declaration checks only. Scientific authentication is mandatory full replay.
pub(crate) fn term(info: &ActiveBoundInfo) -> Result<ErrorTerm> {
    if !factors::valid_convention(info)
        || ![
            info.trial_upper_ha,
            info.active_scalar_ha,
            info.coupling_upper_ha,
            info.restriction_loss_upper_ha,
            info.operator_mismatch_upper_ha,
            info.minus_ha,
            info.plus_ha,
        ]
        .iter()
        .all(|v| v.is_finite())
        || info.complement_lower_ha.is_some_and(|v| !v.is_finite())
        || info.coupling_upper_ha < 0.
        || info.restriction_loss_upper_ha < 0.
        || info.operator_mismatch_upper_ha < 0.
        || info.minus_ha < info.restriction_loss_upper_ha
        || info.minus_ha < info.operator_mismatch_upper_ha
        || info.plus_ha.to_bits() != info.operator_mismatch_upper_ha.to_bits()
    {
        return Err(invalid(
            "invalid enclosed report convention or scalar evidence",
        ));
    }
    let space = masks(
        &ActiveSpace {
            core: info.core.clone(),
            active: info.active.clone(),
            electrons: 0,
        },
        info.full_orbitals,
    )?;
    let sector = Sector {
        alpha: info.alpha_electrons,
        beta: info.beta_electrons,
    };
    let plan = factors::report_plan(info, sector, space)?;
    if (plan.full_dimension, plan.selected_dimension)
        != (info.full_dimension, info.selected_dimension)
        || info.complement_lower_ha.is_none() != (info.full_dimension == info.selected_dimension)
    {
        return Err(invalid("invalid enclosed report dimensions"));
    }
    let mut term = ErrorTerm::asymmetric(
        TermKind::ActiveSpace,
        info.minus_ha,
        info.plus_ha,
        ConfidenceBasis::Bound,
    );
    let (method, model) = (&info.method, &info.model);
    term.source = Some(match &info.operator_construction {
        Some(construction) => format!(
            "{method}: {model} Explicit operator construction: {construction}; one point per enclosed symmetry orbit, not a repair of supplied active arrays."
        ),
        None => format!("{method}: {model}"),
    });
    Ok(term)
}

pub(crate) fn project(
    ctx: &Ctx,
    h: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    constructed: bool,
) -> Result<ActiveHamiltonian> {
    if !constructed {
        return qemicore_corr::active::hamiltonian(ctx, h, eri, coefficients, space);
    }
    let p = projection::run(
        ctx,
        comparison::Source {
            one_body: h,
            two_body: eri,
            coefficients,
        },
        masks(space, coefficients.cols())?,
    )?;
    Ok(ActiveHamiltonian {
        one_body: p.one_body,
        two_body: p.two_body,
        core_energy: p.core_energy,
    })
}
