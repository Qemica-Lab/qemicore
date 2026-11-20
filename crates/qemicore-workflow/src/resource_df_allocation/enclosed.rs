//! Original-source DF allocation; full ordinary/retained replay authenticates it.
use super::{Ctx, EncodingInfo, Energy, Request, Result, canonical, encoding, invalid};
use qemicore_common::schema::{
    active_bound::ActiveBoundInfo,
    df_allocation::enclosed::{Candidate, Info, METHOD, MODEL},
    job::{DfAllocationSpec, JobSpec},
    result::CalcResult,
    uniform_preparation::Spec,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    Active, df::allocation as native,
};

mod binding;
mod report;
pub(crate) use binding::{bind, current};

pub(crate) fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
fn settings(s: &DfAllocationSpec, rotation: u32, prior: f64) -> Result<native::Settings> {
    let s = canonical(s.clone())?;
    Ok(native::Settings {
        target: s.algorithm_target_ha,
        prior_bound: Energy::hartree(prior),
        thresholds: s.thresholds_ha.clone(),
        coefficient_bits: [s.min_bits.unwrap(), s.max_bits.unwrap()],
        rotation_bits: super::rotations::window(&s).map_or([rotation, rotation], |(a, b)| [a, b]),
        preparation: s.uniform_preparation.map(|w| native::PreparationWindow {
            root_bits: [w.min_root_bits, w.max_root_bits],
            conditional_bits: [w.min_conditional_bits, w.max_conditional_bits],
        }),
    })
}
fn count(s: &native::Settings) -> Result<u64> {
    let (r, c) = s
        .preparation
        .map_or(([0, 0], [0, 0]), |w| (w.root_bits, w.conditional_bits));
    [s.coefficient_bits, s.rotation_bits, r, c].iter().try_fold(
        s.thresholds.len() as u64,
        |n, [a, b]| {
            n.checked_mul(u64::from(b - a + 1))
                .ok_or_else(|| invalid("DF history overflow"))
        },
    )
}
pub(crate) fn payload(s: &DfAllocationSpec, rotation: u32, factors: usize) -> Result<u64> {
    let controls = settings(s, rotation, 0.)?;
    // Include all original factors in every exact-count/register history.
    let per = if controls.preparation.is_some() {
        2048 + (factors as u64 + 1) * 1024
    } else {
        2048
    };
    count(&controls)?
        .checked_mul(per)
        .and_then(|b| b.checked_add(1 << 20))
        .ok_or_else(|| invalid("DF payload overflow"))
}
pub(crate) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    let Some(e) = &spec.task.encoding else {
        return Ok(0);
    };
    e.df_allocation.as_ref().map_or(Ok(0), |s| {
        payload(
            s,
            e.rotation_bits.unwrap_or(encoding::DEFAULT_ROTATION_BITS),
            crate::resource_active_bound::allocation_factor_ceiling(spec)?,
        )
    })
}
pub(crate) fn cache_storage(spec: &JobSpec) -> Result<u64> {
    cache_payload(spec)?
        .checked_mul(65)
        .ok_or_else(|| invalid("DF replay storage overflow"))
}
pub(crate) fn cache_envelope(spec: &JobSpec, payload: u64, storage: u64) -> Result<(u64, u64)> {
    Ok((
        payload
            .checked_add(cache_payload(spec)?)
            .ok_or_else(|| invalid("combined enclosed payload overflow"))?,
        storage
            .checked_add(cache_storage(spec)?)
            .ok_or_else(|| invalid("combined enclosed storage overflow"))?,
    ))
}
pub(crate) fn workspace_bytes(
    n: usize,
    factors: usize,
    s: &DfAllocationSpec,
    rotation: u32,
) -> Result<u64> {
    let controls = settings(s, rotation, 0.)?;
    payload(s, rotation, factors.max(64))?
        .checked_mul(132)
        .and_then(|b| b.checked_add(native::workspace_bytes(n, factors, &controls).ok()?))
        .and_then(|b| b.checked_add(crate::resource_rotation::workspace_bytes(n, factors).ok()?))
        .and_then(|b| {
            b.checked_add(crate::resource_uniform::enclosure::workspace_bytes(factors).ok()?)
        })
        .ok_or_else(|| invalid("DF enclosed workspace overflow"))
}

type Sources<'a> = (
    &'a [qemicore_tensor::dense::Matrix<f64>],
    (
        &'a qemicore_tensor::dense::Matrix<f64>,
        &'a qemicore_tensor::dense::Matrix<f64>,
        f64,
        f64,
    ),
);

pub(crate) fn apply_requested(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    settings: &crate::settings::EncodingSettings,
    sources: Sources<'_>,
    projected: &qemicore_resource::budget::Projected,
    active: Option<&ActiveBoundInfo>,
) -> Result<Option<Info>> {
    let (Some(active), Some(search)) = (active, settings.df_allocation.as_ref()) else {
        return Ok(None);
    };
    apply(
        ctx,
        rows,
        &Request {
            vectors: sources.0,
            operators: sources.1,
            bits: settings.precision,
            projected,
            search,
        },
        active,
    )
    .map(Some)
}

fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &Request<'_>,
    active: &ActiveBoundInfo,
) -> Result<Info> {
    let (prior, factors) = crate::resource_active_bound::source_binding(active)?;
    let prior = [prior.combined_minus_ha, prior.combined_plus_ha];
    apply_with_prior(ctx, rows, request, prior, factors)
}

/// Caller authenticates the complete source and preceding correction.
pub(crate) fn apply_with_prior(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &Request<'_>,
    prior: [f64; 2],
    factors: usize,
) -> Result<Info> {
    stage(ctx, "df_enclosed_job_validate")?;
    if prior.iter().any(|v| !v.is_finite() || *v < 0.)
        || request.vectors.len() != factors
        || factors > 1024
    {
        return Err(invalid("invalid DF prior or source count"));
    }
    let settings = settings(
        request.search,
        request.bits.rotation_bits,
        prior[0].max(prior[1]),
    )?;
    let _report = ctx.reserve_memory(payload(
        request.search,
        request.bits.rotation_bits,
        factors.max(64),
    )?)?;
    let search = native::run(
        ctx,
        Active {
            one_body: request.operators.0,
            factors: request.vectors,
            scalar_ha: request.operators.3,
        },
        request.operators.1,
        request.operators.2,
        &settings,
    )?;
    if let Some(index) = search.selected() {
        stage(ctx, "df_enclosed_job_selected")?;
        let row = selected_row(ctx, request, &search.candidates()[index])?;
        if let Some(old) = rows
            .iter_mut()
            .find(|r| r.encoding == "double-factorization")
        {
            *old = row;
        } else {
            rows.push(row);
        }
    }
    let info = Info {
        method: METHOD.into(),
        native_method: native::METHOD.into(),
        model: MODEL.into(),
        target_ha: settings.target.as_hartree(),
        thresholds_ha: settings.thresholds.iter().map(|e| e.as_hartree()).collect(),
        coefficient_bits: settings.coefficient_bits,
        rotation_bits: settings.rotation_bits,
        uniform_preparation: request
            .search
            .uniform_preparation
            .map(super::uniform::window_info),
        reference_factors: request.vectors.len(),
        prior_correction_ha: prior,
        prior_bound_ha: settings.prior_bound.as_hartree(),
        candidates: search
            .candidates()
            .iter()
            .map(|c| {
                ctx.check_cancelled()?;
                Ok(report::candidate(c))
            })
            .collect::<Result<_>>()?,
        selected: search.selected(),
    };
    stage(ctx, "df_enclosed_job_publish")?;
    Ok(info)
}

fn selected_row(ctx: &Ctx, r: &Request<'_>, c: &native::Candidate) -> Result<EncodingInfo> {
    let qpe = c
        .qpe_precision
        .ok_or_else(|| invalid("selected DF allowance missing"))?;
    let mut projected = r.projected.clone();
    super::replace_qpe(&mut projected, qpe)?;
    let (h, t, nuclear, core) = r.operators;
    let errors =
        qemicore_resource::budget::encoding_errors(ctx, h, t, r.vectors, c.settings.threshold)?;
    let lambda = encoding::lambda_double(ctx, t, &errors.double)?;
    let bits = encoding::PrecisionSettings {
        coefficient_bits: c.settings.coefficient_bits,
        rotation_bits: c.settings.rotation_bits,
    };
    let cost = super::preparation_cost(
        encoding::DoubleFactorization {
            rank: c.rank,
            eigenvectors: c.eigenvectors,
            rotation_bits: bits.rotation_bits,
        },
        &encoding::Inputs {
            spin_orbitals: 2 * t.rows(),
            lambda: lambda.total(),
            precision: qpe.as_hartree(),
            coefficient_bits: bits.coefficient_bits,
        },
        c.preparation_bits.map(|p| Spec {
            root_bits: p.root,
            conditional_bits: p.conditional,
        }),
    )?;
    let offsets = encoding::energy_offsets(
        ctx,
        t,
        r.vectors,
        &errors.double,
        Energy::hartree(nuclear),
        Energy::hartree(core),
    )?;
    if c.evidence
        .is_none_or(|e| e.lambda_ha().to_bits() != lambda.total().to_bits())
        || c.outcome != native::Outcome::Feasible(super::native_counts(&cost))
        || offsets[1].total.to_bits() != c.restored_total_ha.to_bits()
    {
        return Err(invalid("selected DF source/cost/restoration mismatch"));
    }
    let mut row = crate::execute::encoding_cost_info(
        &cost,
        lambda,
        c.rank,
        Some(c.eigenvectors),
        crate::execute::encoding_budget(
            &projected,
            &[errors.second_factorization, errors.double_one_body],
        ),
        bits,
    );
    row.energy_offset = Some(offsets[1].clone());
    crate::resource_precision::df::attach(ctx, &mut row, t, &errors.double, bits.coefficient_bits)?;
    crate::resource_rotation::apply(
        ctx,
        std::slice::from_mut(&mut row),
        t,
        r.vectors,
        c.settings.threshold,
        None,
    )?;
    crate::resource_rotation::mark_enclosed(&mut row);
    row.factory = Some(qemicore_resource::factory::estimate(
        ctx,
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )?);
    if let Some(p) = c.preparation_bits {
        crate::resource_uniform::apply(
            ctx,
            std::slice::from_mut(&mut row),
            t.rows(),
            qpe.as_hartree(),
            Spec {
                root_bits: p.root,
                conditional_bits: p.conditional,
            },
        )?;
    }
    row.model.push('\n');
    row.model.push_str(MODEL);
    Ok(row)
}

pub(crate) fn selected(info: Option<&Info>) -> Option<&Candidate> {
    let i = info?;
    i.candidates.get(i.selected?)
}
pub(crate) fn selected_preparation(
    row: &EncodingInfo,
    info: Option<&Info>,
) -> Option<(Spec, f64, u32)> {
    if row.encoding != "double-factorization" {
        return None;
    }
    let c = selected(info)?;
    let [root_bits, conditional_bits] = c.preparation_bits?;
    Some((
        Spec {
            root_bits,
            conditional_bits,
        },
        c.qpe_precision_ha?,
        c.coefficient_bits,
    ))
}
