//! Enclosed SF allocation on authenticated ordinary or retained factor sources.
use super::{
    Ctx, EncodingInfo, Energy, Request, Result, SfAllocationCounts, SfAllocationSpec, TermKind,
    controls, encoding, invalid,
};
use qemicore_common::schema::{
    active_bound::{ActiveBoundInfo, SfOperatorBound},
    allocation::enclosed::{
        Candidate, Info, METHOD, MODEL, Preparation, UNIFORM_METHOD, UNIFORM_MODEL,
    },
    job::JobSpec,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{Active, residual, sf},
    encoding::BlockEncoding,
};

pub(crate) mod uniform;

fn convention(s: SfAllocationSpec) -> (&'static str, &'static str) {
    if s.uniform_preparation.is_some() {
        (UNIFORM_METHOD, UNIFORM_MODEL)
    } else {
        (METHOD, MODEL)
    }
}
fn history_bytes(
    s: super::allocation::Settings,
    window: Option<qemicore_common::schema::uniform_preparation::Window>,
) -> Result<u64> {
    super::history_bytes(s)?
        .checked_mul(uniform::lanes(window)?)
        .ok_or_else(|| invalid("enclosed SF history overflow"))
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}

// Retained operators need their original AO source ceiling, not active m*m.
// Two bounded JSON values and audit copies coexist during mandatory replay.
pub(crate) fn payload(s: SfAllocationSpec, factors: usize) -> Result<u64> {
    let c = controls(s, factors, Energy::hartree(0.))?;
    history_bytes(c, s.uniform_preparation)?
        .checked_mul(if s.uniform_preparation.is_some() {
            8
        } else {
            4
        })
        .and_then(|v| v.checked_add(1 << 20))
        .ok_or_else(|| invalid("enclosed SF payload overflow"))
}
pub(crate) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.sf_allocation)
        .map_or(Ok(0), |s| {
            payload(
                s,
                crate::resource_active_bound::allocation_factor_ceiling(spec)?,
            )
        })
}
pub(crate) fn cache_storage(spec: &JobSpec) -> Result<u64> {
    cache_payload(spec)?
        .checked_mul(65)
        .ok_or_else(|| invalid("enclosed SF cache overflow"))
}
pub(crate) fn workspace_bytes(n: usize, factors: usize, s: SfAllocationSpec) -> Result<u64> {
    let preparation = if s.uniform_preparation.is_some() {
        uniform::workspace_bytes(n, factors)?
    } else {
        0
    };
    payload(s, factors.max(64))?
        .checked_mul(132)
        .and_then(|v| v.checked_add(sf::workspace_bytes(n, factors).ok()?))
        .and_then(|v| v.checked_add(preparation))
        .ok_or_else(|| invalid("enclosed SF workspace overflow"))
}

pub(crate) fn apply(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &Request<'_>,
    active: &ActiveBoundInfo,
) -> Result<()> {
    let (prior, factors) = crate::resource_active_bound::source_binding(active)?;
    apply_with_prior(
        ctx,
        row,
        request,
        [prior.combined_minus_ha, prior.combined_plus_ha],
        factors,
    )
}

/// The caller authenticates this comparison to the complete reference factors.
pub(crate) fn apply_with_prior(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &Request<'_>,
    prior: [f64; 2],
    factors: usize,
) -> Result<()> {
    stage(ctx, "sf_enclosed_allocation_validate")?;
    if row.allocation.is_some() {
        return Err(invalid(
            "enclosed SF requires a separate source-bound search",
        ));
    }
    if prior.iter().any(|v| !v.is_finite() || *v < 0.)
        || request.vectors.len() != factors
        || factors > 1024
    {
        return Err(invalid("invalid enclosed SF prior/source count"));
    }
    let s = controls(
        request.search,
        request.vectors.len(),
        Energy::hartree(prior[0].max(prior[1])),
    )?;
    let bytes = history_bytes(s, request.search.uniform_preparation)?;
    let _history = ctx.reserve_memory(
        bytes
            .checked_mul(if request.search.uniform_preparation.is_some() {
                8
            } else {
                4
            })
            .ok_or_else(|| invalid("history overflow"))?,
    )?;
    let mut info = Info {
        method: convention(request.search).0.into(),
        model: convention(request.search).1.into(),
        target_ha: s.target.as_hartree(),
        ranks: [s.min_rank, s.max_rank],
        coefficient_bits: [s.min_bits, s.max_bits],
        uniform_preparation: request.search.uniform_preparation.map(uniform::window),
        reference_factors: request.vectors.len(),
        prior_correction_ha: prior,
        prior_bound_ha: s.fixed_bound.as_hartree(),
        candidates: Vec::new(),
        selected: None,
    };
    for rank in s.min_rank..=s.max_rank {
        search_rank(ctx, row, request, &mut info, rank)?;
    }
    stage(ctx, "sf_enclosed_allocation_publish")?;
    row.model.push('\n');
    row.model.push_str(&info.model);
    if info.selected.is_none() {
        row.model.push_str(" No feasible representable candidate; this row is the unallocated reference, not a successful allocation.");
    }
    row.sf_enclosed_allocation = Some(info);
    Ok(())
}

fn search_rank(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &Request<'_>,
    info: &mut Info,
    rank: usize,
) -> Result<()> {
    let reference = Active {
        one_body: request.operators.0,
        factors: request.vectors,
        scalar_ha: request.operators.3,
    };
    stage(ctx, "sf_enclosed_allocation_rank")?;
    let vectors = &request.vectors[..rank];
    let errors = qemicore_resource::budget::encoding_errors(
        ctx,
        request.operators.0,
        request.operators.1,
        vectors,
        request.threshold,
    )?;
    let offsets = encoding::energy_offsets(
        ctx,
        request.operators.1,
        vectors,
        &errors.double,
        Energy::hartree(request.operators.2),
        Energy::hartree(request.operators.3),
    )?;
    for bits in info.coefficient_bits[0]..=info.coefficient_bits[1] {
        stage(ctx, "sf_enclosed_allocation_operator")?;
        let e = sf::run_prefix(
            ctx,
            reference,
            request.operators.1,
            rank,
            offsets[0].total,
            request.operators.2,
            bits,
        )?;
        for controls in uniform::widths(request.search.uniform_preparation) {
            let preparation = controls
                .map(|c| uniform::analyze(ctx, request.operators.1, vectors, bits, c, &e))
                .transpose()?;
            let (candidate, cost) = candidate(&e, info, offsets[0].total, preparation)?;
            if key(&candidate).is_some_and(|k| {
                info.selected
                    .is_none_or(|i| key(&info.candidates[i]).is_none_or(|old| k < old))
            }) {
                stage(ctx, "sf_enclosed_allocation_selected")?;
                *row = selected_row(
                    ctx,
                    request,
                    &candidate,
                    cost.as_ref().unwrap(),
                    &errors.single_one_body,
                    offsets[0].clone(),
                )?;
                info.selected = Some(info.candidates.len());
            }
            info.candidates.push(candidate);
            stage(ctx, "sf_enclosed_allocation_candidate")?;
        }
    }
    Ok(())
}

fn candidate(
    e: &sf::Evidence,
    info: &Info,
    restored_total: f64,
    preparation: Option<Preparation>,
) -> Result<(Candidate, Option<encoding::Cost>)> {
    let rank = e.encoded_factors();
    let bits = e.coefficient_bits();
    let base_used = residual::compose_correction(
        e.operator_norm_upper_ha(),
        info.prior_bound_ha,
        info.prior_bound_ha,
    )?[0];
    let used = preparation.as_ref().map_or(Ok(base_used), |p| {
        residual::compose_correction(p.operator_norm_upper_ha, base_used, base_used).map(|v| v[0])
    })?;
    let remaining = if used < info.target_ha {
        (info.target_ha - used).next_down()
    } else {
        0.
    };
    let qpe = (remaining > 0.).then_some(remaining);
    let cost = qpe
        .map(|precision| {
            let inputs = encoding::Inputs {
                spin_orbitals: 2 * e.orbitals(),
                lambda: e.lambda_ha(),
                coefficient_bits: bits,
                precision,
            };
            if let Some(p) = &preparation {
                encoding::uniform_cost::single(
                    encoding::SingleFactorization { rank },
                    &inputs,
                    encoding::uniform_encoding::AngleBits {
                        root: p.root.angle_bits,
                        conditional: p.conditional.angle_bits,
                    },
                )
            } else {
                (encoding::SingleFactorization { rank }).cost(&inputs)
            }
        })
        .transpose();
    let (outcome, cost) = match cost {
        Ok(Some(c)) => ("feasible", Some(c)),
        Ok(None) => ("allowance_exhausted", None),
        Err(qemicore_common::QError::Numeric { .. }) => ("cost_unavailable", None),
        Err(qemicore_common::QError::InvalidInput { field, .. })
            if preparation.is_some() && field == "encoding.uniform_cost" =>
        {
            ("cost_unavailable", None)
        }
        Err(e) => return Err(e),
    };
    let candidate = Candidate {
        rank,
        coefficient_bits: bits,
        lambda_ha: e.lambda_ha(),
        restored_total_ha: restored_total,
        components_ha: [
            e.scalar_upper_ha(),
            e.one_body_upper_ha(),
            e.two_body_upper_ha(),
        ],
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
        uniform_preparation: preparation,
        non_qpe_bound_ha: used,
        qpe_precision_ha: qpe,
        outcome: outcome.into(),
        counts: cost.as_ref().map(|c| SfAllocationCounts {
            toffolis_per_step: c.toffolis_per_step,
            steps: c.steps,
            toffolis: c.toffolis,
            logical_qubits: c.logical_qubits,
            preparation_rotation_bits: c.rotation_bits,
        }),
    };
    Ok((candidate, cost))
}

fn selected_row(
    ctx: &Ctx,
    r: &Request<'_>,
    c: &Candidate,
    cost: &encoding::Cost,
    shift: &qemicore_common::schema::error_term::ErrorTerm,
    offset: qemicore_common::schema::result::EncodingEnergyOffset,
) -> Result<EncodingInfo> {
    let mut projected = r.projected.clone();
    if projected
        .budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .count()
        != 1
    {
        return Err(invalid("expected exactly one QPE budget term"));
    }
    for term in &mut projected.budget.terms {
        if term.kind == TermKind::QpePrecision {
            *term = qemicore_resource::budget::qpe_precision(c.qpe_precision_ha.unwrap());
        }
    }
    let vectors = &r.vectors[..c.rank];
    let lambda = encoding::lambda_single(r.operators.1, vectors)?;
    if lambda.total().to_bits() != c.lambda_ha.to_bits() {
        return Err(invalid("SF candidate normalization mismatch"));
    }
    let mut row = crate::execute::encoding_cost_info(
        cost,
        lambda,
        c.rank,
        None,
        crate::execute::encoding_budget(&projected, std::slice::from_ref(shift)),
        encoding::PrecisionSettings {
            coefficient_bits: c.coefficient_bits,
            ..r.bits
        },
    );
    row.energy_offset = Some(offset);
    row.factory = Some(qemicore_resource::factory::estimate(
        ctx,
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )?);
    crate::resource_precision::attach(ctx, &mut row, r.operators.1, vectors, c.coefficient_bits)?;
    uniform::apply(ctx, &mut row, r.operators.1.rows(), c)?;
    Ok(row)
}

fn key(c: &Candidate) -> Option<(u64, u64, u64, usize, u32, u32, u32)> {
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.coefficient_bits,
            c.uniform_preparation
                .as_ref()
                .map_or(0, |p| p.root.angle_bits),
            c.uniform_preparation
                .as_ref()
                .map_or(0, |p| p.conditional.angle_bits),
        )
    })
}

pub(crate) fn check_selected(row: &EncodingInfo, e: &SfOperatorBound) -> Result<()> {
    let Some(info) = &row.sf_enclosed_allocation else {
        return Ok(());
    };
    let Some(index) = info.selected else {
        return Ok(());
    };
    let c = info
        .candidates
        .get(index)
        .ok_or_else(|| invalid("missing selected enclosed SF candidate"))?;
    let counts = c
        .counts
        .ok_or_else(|| invalid("missing selected enclosed SF costs"))?;
    if c.rank != row.rank
        || Some(c.coefficient_bits) != row.coefficient_bits
        || c.lambda_ha.to_bits() != row.lambda.to_bits()
        || c.restored_total_ha.to_bits() != e.restored_total_ha.to_bits()
        || c.components_ha.map(f64::to_bits)
            != [e.scalar_upper_ha, e.one_body_upper_ha, e.two_body_upper_ha].map(f64::to_bits)
        || c.operator_norm_upper_ha.to_bits() != e.operator_norm_upper_ha.to_bits()
        || (
            counts.toffolis_per_step,
            counts.steps,
            counts.toffolis,
            counts.logical_qubits,
        ) != (
            row.toffolis_per_step,
            row.steps,
            row.toffolis,
            row.logical_qubits,
        )
        || row.budget.as_ref().is_none_or(|b| {
            b.terms
                .iter()
                .filter(|t| {
                    t.kind == TermKind::QpePrecision
                        && Some(t.magnitude().to_bits()) == c.qpe_precision_ha.map(f64::to_bits)
                })
                .count()
                != 1
        })
    {
        return Err(invalid(
            "selected enclosed SF operator/cost/allowance mismatch",
        ));
    }
    Ok(())
}

/// Declaration guard only; full original-source replay is mandatory before lookup.
pub(crate) fn current(row: &EncodingInfo, request: SfAllocationSpec) -> bool {
    let Some(i) = &row.sf_enclosed_allocation else {
        return false;
    };
    let Ok(s) = controls(
        request,
        i.reference_factors,
        Energy::hartree(i.prior_bound_ha),
    ) else {
        return false;
    };
    row.allocation.is_none()
        && i.uniform_preparation == request.uniform_preparation.map(uniform::window)
        && i.method == convention(request).0
        && i.model == convention(request).1
        && row.model.contains(&i.model)
        && i.ranks == [s.min_rank, s.max_rank]
        && i.coefficient_bits == [s.min_bits, s.max_bits]
        && i.target_ha.to_bits() == s.target.as_hartree().to_bits()
        && history_bytes(s, request.uniform_preparation)
            .is_ok_and(|b| i.candidates.len() as u64 == b / 512)
        && uniform::check(row).is_ok()
        && i.selected
            == i.candidates
                .iter()
                .enumerate()
                .filter_map(|(n, c)| key(c).map(|k| (k, n)))
                .min_by_key(|(k, _)| *k)
                .map(|(_, n)| n)
        && row
            .sf_operator_bound
            .as_ref()
            .is_some_and(|e| check_selected(row, e).is_ok())
}
