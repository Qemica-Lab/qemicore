//! Actual bare operator, Hermitian factors and existing SF/DF resource reports.
use super::{CONVENTION, Input, OMISSION, active, enclosed, invalid};
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        result::{ActiveSpaceInfo, CalcResult, EncodingInfo, ResourceInfo},
        x2c::resource::{ActiveResource, Resource, ResourcePlan},
    },
};
use qemicore_corr::ao2mo::x2c;
use qemicore_ints::cholesky;
use qemicore_resource::encoding::{self, PrecisionSettings};
use qemicore_tensor::dense::Matrix;

/// Identity the complete typed report is hashed under.
pub(super) const REPORT_HASH: &str = "x2c-resource-report/1";

pub(crate) fn record(
    ctx: &Ctx,
    input: &Input<'_>,
    c: &Matrix<f64>,
    energies: &[f64],
    result: &mut CalcResult,
) -> Result<()> {
    let Some(plan) = &input.identity.resource else {
        return Ok(());
    };
    let work = ctx.reserve_memory(plan.workspace_bytes)?;
    let stage = work.stage("x2c/resource");
    work.check_cancelled()?;
    let h = x2c::assemble(&work, &input.mol, &input.basis, &input.nuclei, c)?;
    let source_hash = source_hash(input, &h)?;
    let mut selected = active::prepare(&work, input, &h, c, energies, source_hash.clone())?;
    // An allocation, THC or joint option on the enclosed route states its own
    // scope, in the binding as everywhere else. `None` for every other job.
    let extended = enclosed::extended_model(&plan.convention);
    if let (Some(s), Some(model)) = (selected.as_mut(), extended) {
        s.binding.model = model.into();
    }
    let (one, two, core) = selected
        .as_ref()
        .map_or((h.one_body(), h.two_body(), 0.), |s| {
            (
                &s.operator.one_body,
                s.operator.two_body.as_slice(),
                s.operator.core_energy,
            )
        });
    let n = one.rows();
    let factors = cholesky::decompose(&work, two, n, plan.threshold)?;
    let (vectors, change) = hermitian(&work, &factors)?;
    let reconstructed = reconstruct(&work, n, &vectors)?;
    let residual = two
        .iter()
        .zip(&reconstructed)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    // The extended route encloses the active tensor against these factors and
    // composes that with the AO-to-active comparison; every other job keeps
    // the ordinary measured residual.
    let bound = selected.as_ref().and_then(|s| s.info.bound.as_ref());
    let factor_residual =
        enclosed::factor_residual(&work, extended.is_some(), two, &vectors, bound)?;
    let error = match &factor_residual {
        Some(info) => enclosed::term(info),
        None => qemicore_resource::budget::factorization(two, &reconstructed, n)?,
    };
    let lambda = qemicore_resource::hamiltonian::lambda(one, two)?;
    let open = selected
        .as_ref()
        .is_some_and(|s| s.info.correlation_outside_omitted.is_some());
    let omission = extended.unwrap_or_else(|| {
        input
            .resource_active
            .as_ref()
            .map_or(OMISSION, |s| active::model(s, open))
    });
    let mut estimate = estimate(lambda, plan.precision, error, selected.as_ref())?;
    estimate.budget.budget.omitted.push(omission.into());
    let corrected = encoding::corrected_one_body(one, two)?;
    let (encodings, df_allocation) = rows(
        &work,
        plan,
        &vectors,
        (one, &corrected, h.nuclear_repulsion(), core),
        &estimate.budget,
        bound.zip(factor_residual.as_ref()),
    )?;
    // The rows copied an open-shell window's omission from the projection's
    // own list; the resource-level budget names it only now, so once each.
    if let Some(stated) = selected
        .as_ref()
        .and_then(|s| s.info.correlation_outside_omitted.clone())
    {
        estimate.budget.budget.omitted.push(stated);
    }
    let operator_hash = operator_hash(
        selected.as_ref(),
        (one, two),
        (h.nuclear_repulsion(), core),
        source_hash,
    )?;
    let (active_info, binding) = selected.map_or((None, None), |s| (Some(s.info), Some(s.binding)));
    let mut report = report(estimate, encodings, active_info, omission);
    report.df_enclosed_allocation = df_allocation;
    let reference = result.x2c.as_ref().expect("native reference recorded");
    let mut metadata = metadata(
        input,
        &h,
        (&reference.hamiltonian_hash, c),
        &factors,
        &vectors,
        &report,
        (binding, operator_hash, change, residual),
    )?;
    metadata.active_factor_residual = factor_residual;
    drop(stage);
    work.check_cancelled()?;
    result
        .x2c
        .as_mut()
        .expect("native reference recorded")
        .resource = Some(metadata);
    result.resource = Some(report);
    enclosed::warn_unfinished(result);
    Ok(())
}

// The SF/DF reference rows, then the families an extended enclosed job
// declared over them; `source` is absent for every other job, which gets the
// reference rows alone. Returns the rows and the DF history.
fn rows(
    ctx: &Ctx,
    plan: &ResourcePlan,
    vectors: &[Matrix<f64>],
    operators: (&Matrix<f64>, &Matrix<f64>, f64, f64),
    projected: &qemicore_resource::budget::Projected,
    source: Option<enclosed::Source<'_>>,
) -> Result<(Vec<EncodingInfo>, Option<enclosed::DfHistory>)> {
    let bits = PrecisionSettings {
        coefficient_bits: plan.coefficient_bits,
        rotation_bits: plan.rotation_bits,
    };
    let mut encodings = crate::execute::sf_df_encoding_costs(
        ctx,
        vectors,
        operators,
        plan.threshold,
        plan.precision,
        bits,
        projected,
    )?;
    crate::resource_precision::attach(
        ctx,
        &mut encodings[0],
        operators.1,
        vectors,
        bits.coefficient_bits,
    )?;
    let history = match source {
        Some(source) => enclosed::extend(
            ctx,
            plan,
            &mut encodings,
            vectors,
            operators,
            projected,
            source,
        )?,
        None => None,
    };
    Ok((encodings, history))
}

// What the target operator is bound by: a selection's operator with its
// scalar offsets and sector, under that selection's identity; with no
// selection, the source operator's own hash.
fn operator_hash(
    selected: Option<&active::Target>,
    (one, two): (&Matrix<f64>, &[f64]),
    (nuclear_repulsion, core): (f64, f64),
    source_hash: String,
) -> Result<String> {
    let Some(s) = selected else {
        return Ok(source_hash);
    };
    Ok(content_hash(
        &(
            one.as_slice(),
            two,
            nuclear_repulsion,
            core,
            s.binding.occupation,
        ),
        s.convention,
    )?
    .to_string())
}

// The budget with its active-space part: the full space, a selection's
// diagnostic term, or for an open-shell window the named omission. That
// window has no diagnostic, so its budget is not assembled as a full space.
// The omission is in the projection's own list, which every encoding row
// copies; the caller adds it to the resource-level budget after the rows
// are built, so that no list names it twice.
fn estimate(
    lambda: qemicore_resource::Lambda,
    precision: f64,
    factorization: qemicore_common::schema::error_term::ErrorTerm,
    selected: Option<&active::Target>,
) -> Result<qemicore_resource::Estimate> {
    let Some(target) = selected.filter(|s| s.info.correlation_outside_omitted.is_some()) else {
        let active_term = selected
            .map(|s| crate::resource_active_correction::term(&s.info))
            .transpose()?;
        return qemicore_resource::estimate_with(
            lambda,
            precision,
            Some(factorization),
            active_term,
        );
    };
    qemicore_resource::estimate_stated(
        lambda,
        precision,
        Some(factorization),
        target.composition()?,
        qemicore_resource::budget::BasisComposition::Omitted(
            qemicore_resource::budget::BASIS_NOT_COMPOSED,
        ),
    )
}

fn metadata(
    input: &Input<'_>,
    h: &x2c::Hamiltonian,
    frame: (&str, &Matrix<f64>),
    factors: &cholesky::Cholesky,
    vectors: &[Matrix<f64>],
    report: &ResourceInfo,
    evidence: (Option<ActiveResource>, String, f64, f64),
) -> Result<Resource> {
    let (binding, operator_hash, change, residual) = evidence;
    let (reference_hash, c) = frame;
    let n = factors.nbf;
    let plan = input.identity.resource.as_ref().expect("resource plan");
    Ok(Resource {
        active_factor_residual: None,
        active: binding,
        frame_hash: content_hash(
            &(reference_hash, c.rows(), c.cols(), c.as_slice()),
            "x2c-resource-frame/1",
        )?
        .to_string(),
        operator_hash,
        raw_factors_hash: content_hash(
            &(n, plan.threshold, &factors.vectors),
            "x2c-resource-raw-factors/1",
        )?
        .to_string(),
        factors_hash: content_hash(
            &(
                n,
                plan.threshold,
                vectors.iter().map(Matrix::as_slice).collect::<Vec<_>>(),
            ),
            "x2c-resource-hermitian-factors/1",
        )?
        .to_string(),
        report_hash: content_hash(&report, REPORT_HASH)?.to_string(),
        alpha_electrons: h.occupation().alpha,
        beta_electrons: h.occupation().beta,
        nuclear_repulsion_hartree: h.nuclear_repulsion(),
        metric_residual: h.metric_residual(),
        rank: factors.rank,
        factor_symmetry_change: change,
        reconstruction_residual: residual,
    })
}

fn source_hash(input: &Input<'_>, h: &x2c::Hamiltonian) -> Result<String> {
    Ok(content_hash(
        &(
            &input.identity.basis_hash,
            &input.identity.nuclei,
            h.one_body().as_slice(),
            h.two_body(),
            h.nuclear_repulsion(),
            h.occupation().alpha,
            h.occupation().beta,
        ),
        CONVENTION,
    )?
    .to_string())
}

fn hermitian(ctx: &Ctx, factors: &cholesky::Cholesky) -> Result<(Vec<Matrix<f64>>, f64)> {
    let n = factors.nbf;
    let mut vectors = Vec::with_capacity(factors.rank);
    let mut change = 0.0_f64;
    for values in factors.vectors.chunks_exact(n * n) {
        ctx.check_cancelled()?;
        let mut v = Matrix::from_col_major(n, n, values.to_vec())?;
        if !v.all_finite() || !v.is_symmetric(1e-9) {
            return Err(invalid(
                "resource.factors",
                "native MO factors must be finite and symmetric within 1e-9",
            ));
        }
        for p in 0..n {
            for q in 0..p {
                let (a, b) = (v.get(p, q), v.get(q, p));
                let value = 0.5 * a + 0.5 * b;
                change = change.max((value - a).abs()).max((value - b).abs());
                v.set(p, q, value);
                v.set(q, p, value);
            }
        }
        vectors.push(v);
    }
    Ok((vectors, change))
}

fn reconstruct(ctx: &Ctx, n: usize, vectors: &[Matrix<f64>]) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    out.push(vectors.iter().map(|v| v.get(p, q) * v.get(r, s)).sum());
                }
            }
        }
    }
    Ok(out)
}

fn report(
    estimate: qemicore_resource::Estimate,
    encodings: Vec<EncodingInfo>,
    active_space: Option<ActiveSpaceInfo>,
    omission: &str,
) -> ResourceInfo {
    let lambda = estimate.lambda;
    let physical = estimate.physical(
        &qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        crate::execute::DEFAULT_TARGET_FAILURE,
    );
    let mut omitted: Vec<String> = estimate
        .budget
        .missing
        .iter()
        .map(|s| (*s).into())
        .collect();
    omitted.push(encoding::FINITE_PRECISION_OMISSION.into());
    omitted.push(omission.into());
    ResourceInfo {
        symmetry_shift: None,
        joint_allocation: None,
        df_allocation: None,
        df_enclosed_allocation: None,
        sparsity: None,
        spectral: None,
        orbitals: lambda.orbitals,
        system_qubits: estimate.system_qubits,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        precision: estimate.precision,
        queries: estimate.queries,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!("{}\n{}\n{omission}", estimate.model, physical.model),
        budget_omits: omitted,
        precision_is_dominant: false,
        encodings,
        active_space,
        budget: Some(estimate.budget.budget),
        // One basis: `estimate_with` names the basis term as not composed.
        basis: None,
        force_cost: None,
        layout: None,
        refinement: None,
    }
}
