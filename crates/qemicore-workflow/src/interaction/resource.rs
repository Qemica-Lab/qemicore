//! Full/active costs of the actual retained SCF interaction; no second THC fit.
use super::{Ctx, Input, Matrix, OMISSION, Result, invalid, model::Model, solve::Frame};
use qemicore_common::{
    hash::content_hash,
    schema::{
        df_allocation::DfAllocationInfo,
        interaction::{InteractionInfo, InteractionResource, InteractionSpec},
        job::JobSpec,
        result::{CalcResult, EncodingEnergyOffset, EncodingInfo, ResourceInfo},
        sparsity::SparsityInfo,
        spectral::SpectralInfo,
    },
};
use qemicore_resource::{QecScheme, encoding};
use qemicore_tensor::workspace::Reservation;

mod active;
pub(super) mod digest;
mod enclosed;

const CONVENTION: &str = "retained-interaction-full-space-resource/1";
const MODEL: &str = "Full retained SCF orbital space; UHF uses its alpha spatial frame. No new THC fit or requested spectral truncation. Classical frozen-core/FNO controls do not select or freeze quantum orbitals. Source/model and overlap-projection errors are unestimated. No complete physical-accuracy certificate or precision-dominance claim.";

const ALLOCATION_MODEL: &str = "SF/DF allocation is relative to the retained resource reference above, not the original source integrals: selected encoding rows may replace factors and widths without changing that reference or classical results. Source/model and active-selection errors are outside the algorithmic allowance; no physical-accuracy or complete circuit certificate.";

pub(super) fn workspace(
    n: usize,
    provider: &InteractionSpec,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
) -> Result<u64> {
    let extra = if resolved.encoding.as_ref().is_some_and(|e| {
        e.allocation.is_some()
            || e.df_allocation.is_some()
            || e.df_rotation_precision
            || e.uniform_preparation.is_some()
    }) {
        // Histories coexist with both selected rows and downstream analyzers.
        crate::resource_allocation::workspace_bytes(resolved, n)?
            .checked_add(crate::resource_df_allocation::workspace_bytes(resolved, n)?)
            .and_then(|v| {
                v.checked_add(crate::resource_precision::workspace_bytes(resolved, n).ok()?)
            })
            .and_then(|v| v.checked_add(64 << 20))
            .ok_or_else(|| invalid("resource allocation workspace overflow"))?
    } else {
        0
    };
    let spectral = crate::resource_spectral::workspace_bytes(resolved, mol, n)?;
    let sparsity = crate::resource_sparsity::workspace_bytes(resolved, n)?;
    let factory_optimization = crate::resource_factory_optimization::workspace(&resolved.spec, n)?;
    let correction = crate::resource_active_correction::workspace_bytes(resolved, mol, n)?;
    let enclosure = enclosed::workspace(n, provider, resolved, mol)?;
    let joint = if resolved
        .encoding
        .as_ref()
        .is_some_and(|e| e.joint_allocation)
    {
        let mut spec = resolved.spec.clone();
        spec.engine.interaction = Some(provider.clone());
        crate::resource_joint::workspace_spec(&spec, n)?
    } else {
        0
    };
    let allocation = resolved.encoding.as_ref().and_then(|e| e.thc_allocation);
    let thc_precision = crate::resource_thc::precision::retained_workspace_bytes(
        n,
        provider,
        resolved
            .encoding
            .as_ref()
            .is_some_and(|e| e.thc_rotation_precision),
        resolved
            .encoding
            .as_ref()
            .and_then(|e| e.thc_preparation_bits)
            .is_some()
            || allocation.is_some(),
    )?;
    let allocation_bytes = if let (Some(s), Some(rank)) = (
        allocation,
        crate::resource_thc::precision::retained_rank(provider),
    ) {
        let mut spec = resolved.spec.clone();
        spec.engine.interaction = Some(provider.clone());
        crate::resource_thc::allocation::workspace(
            n,
            1,
            rank,
            s,
            qemicore_resource::thc::Settings::default(),
        )?
        .checked_add(crate::resource_thc::allocation::cache_extra(
            crate::resource_thc::precision::cache_payload_bytes(&spec)?,
        )?)
        .ok_or_else(|| invalid("THC allocation workspace overflow"))?
    } else {
        0
    };
    let n = u64::try_from(n).map_err(|_| invalid("resource workspace overflow"))?;
    n.checked_pow(4)
        .and_then(|v| v.checked_mul(512))
        .and_then(|v| v.checked_add(64 << 20))
        .and_then(|v| v.checked_add(extra))
        .and_then(|v| v.checked_add(spectral))
        .and_then(|v| v.checked_add(sparsity))
        .and_then(|v| v.checked_add(correction))
        .and_then(|v| v.checked_add(enclosure))
        .and_then(|v| v.checked_add(joint))
        .and_then(|v| v.checked_add(factory_optimization))
        .and_then(|v| v.checked_add(thc_precision))
        .and_then(|v| v.checked_add(allocation_bytes))
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("resource workspace overflow"))
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: Model<'_, '_>,
    frame: &Frame,
    source: &InteractionInfo,
) -> Result<(ResourceInfo, InteractionResource)> {
    ctx.check_cancelled()?;
    let n = frame.coefficients.cols();
    if n < 2 {
        return Err(invalid(
            "resource circuits require at least two retained spatial orbitals",
        ));
    }
    let total = workspace(
        frame.coefficients.rows(),
        input.spec.engine.interaction.as_ref().expect("resolved"),
        &input.resolved,
        &input.mol,
    )?;
    let _region = Reservation::new(ctx, total)?;
    // Distinct caller-owned vectors/frame/report storage and nested analyzer work.
    let retained = 32 * (frame.coefficients.rows() as u64).pow(4) + (16 << 20);
    let work = ctx
        .child("retained-resource")
        .with_memory_limit(total - retained);
    validate_frame(&work, frame)?;
    let mut target = active::prepare(&work, input, provider, frame)?;
    let transformed = match provider {
        Model::Thc(fit) => Some(fit.transform(&work, &target.coefficients)?),
        Model::SelectedThc { fit, back, .. } => Some(super::selection::transform(
            &work,
            fit,
            back,
            &target.coefficients,
        )?),
        Model::Spectral(_) => None,
    };
    let mut vectors = target
        .constructed_factors
        .take()
        .unwrap_or_else(|| Vec::with_capacity(provider.factor_count()));
    for index in vectors.len()..provider.factor_count() {
        work.check_cancelled()?;
        vectors.push(match &transformed {
            Some(view) => view.reconstruct_factor(&work, index)?,
            None => qemicore_corr::ao2mo::one_electron(
                &provider.reconstruct(&work, index)?,
                &target.coefficients,
            )?,
        });
    }
    enclosed::bind(&work, input, frame, &mut target, &vectors)?;
    let h = &target.one_body;
    let precision = input
        .resolved
        .precision
        .ok_or_else(|| invalid("missing resource precision"))?;
    let (lambda, sparsity) = if input.spec.task.sparsity.is_some() {
        crate::resource_sparsity::factors(&work, h, &vectors, input.spec.task.sparsity.as_ref())?
    } else {
        // Preserve the admitted, cancellable no-profile route and its norm bits.
        (
            qemicore_resource::hamiltonian::lambda_from_vectors_with_ctx(&work, h, &vectors)?,
            None,
        )
    };
    let active_term = target
        .info
        .as_ref()
        .map(crate::resource_active_correction::term)
        .transpose()?;
    let source_term = target
        .info
        .as_ref()
        .and_then(|a| a.bound.as_ref())
        .map(crate::resource_active_bound::retained::source_term)
        .transpose()?;
    let mut estimate =
        qemicore_resource::estimate_with(lambda, precision, source_term, active_term)?;
    estimate.budget.missing.extend([OMISSION, target.model()]);
    let rows = encoding_rows(
        &work,
        input,
        &target,
        &vectors,
        transformed.as_ref(),
        frame.nuclear,
        &estimate,
    )?;
    let resource = counted(input, assemble(estimate, rows, &target, sparsity))?;
    let provenance = provenance(
        &work,
        &input.spec,
        source,
        frame,
        &vectors,
        &resource,
        &target,
    )?;
    work.check_cancelled()?;
    Ok((resource, provenance))
}

fn validate_frame(ctx: &Ctx, frame: &Frame) -> Result<()> {
    let metric = frame
        .coefficients
        .transpose()
        .matmul(&frame.overlap)?
        .matmul(&frame.coefficients)?;
    for p in 0..metric.rows() {
        ctx.check_cancelled()?;
        for q in 0..metric.cols() {
            if !metric.get(p, q).is_finite()
                || (metric.get(p, q) - if p == q { 1.0 } else { 0.0 }).abs() > 1e-8
            {
                return Err(invalid(
                    "resource SCF orbitals must be orthonormal in the AO overlap metric",
                ));
            }
        }
    }
    Ok(())
}

struct Rows {
    encodings: Vec<EncodingInfo>,
    df_allocation: Option<DfAllocationInfo>,
    df_enclosed_allocation: Option<qemicore_common::schema::df_allocation::enclosed::Info>,
    spectral: Option<SpectralInfo>,
    note: String,
}

fn encoding_rows(
    work: &Ctx,
    input: &Input<'_>,
    target: &active::Target,
    vectors: &[Matrix<f64>],
    transformed: Option<&qemicore_resource::thc::transport::Transformed<'_, '_>>,
    nuclear: f64,
    estimate: &qemicore_resource::Estimate,
) -> Result<Rows> {
    let h = &target.one_body;
    let controls = input
        .resolved
        .encoding
        .as_ref()
        .ok_or_else(|| invalid("missing resolved resource controls"))?;
    let precision = estimate.precision;
    let core_energy = target.core_energy;
    let model = target.model();
    let convention = if input.spec.task.active_space.is_some() {
        active::CONVENTION
    } else {
        CONVENTION
    };
    let corrected = encoding::corrected_one_body_from_vectors_with_ctx(work, h, vectors)?;
    let joint_sources = (controls.joint_allocation && target.enclosed.is_none())
        .then(|| crate::resource_joint::Sources::new(work, h, &corrected, vectors))
        .transpose()?;
    let (h, corrected, vectors) = joint_sources
        .as_ref()
        .map_or((h, &corrected, vectors), |s| {
            (&s.h, &s.corrected, s.vectors.as_slice())
        });
    // The diagnostic consumes the fixed retained reference, independently of
    // selected encoding replacements. Folded cores are not sector electrons.
    let occupation = input.mol.occupation()?;
    let electrons = target
        .info
        .as_ref()
        .map_or(occupation.alpha + occupation.beta, |a| a.electrons);
    let (mut encodings, mut spectral, df_allocation, df_enclosed_allocation) =
        crate::execute::encoding_costs(
            work,
            vectors,
            (h, corrected, nuclear, core_energy),
            0.0,
            precision,
            Some(controls),
            electrons,
            &estimate.budget,
            target.info.as_ref().and_then(|a| a.bound.as_ref()),
        )?;
    if let Some(info) = &mut spectral {
        crate::resource_spectral::retained_reference(info);
    }
    enclosed::bind_rows(
        work,
        target,
        vectors,
        corrected,
        &mut encodings,
        controls,
        df_enclosed_allocation.as_ref(),
    )?;
    let mut note = String::new();
    if let Some(view) = transformed {
        if view.leaves().cols() >= h.rows() {
            let mut row = thc_row(
                work,
                h,
                view,
                (nuclear, core_energy),
                (
                    precision,
                    controls.precision,
                    model,
                    controls.thc_rotation_precision,
                    controls.thc_preparation_bits,
                    controls.thc_allocation,
                ),
                &estimate.budget,
                target
                    .info
                    .as_ref()
                    .and_then(|a| a.bound.as_ref())
                    .map(|b| (vectors, b)),
            )?;
            // SF/DF scenarios already use their final selected counts in the
            // shared pipeline. Only the separately transported THC row remains.
            crate::resource_factory::attach(
                work,
                std::slice::from_mut(&mut row),
                controls.parallel_factory,
            )?;
            encodings.push(row);
        } else {
            note = insufficient_thc_rank(target, controls)?;
        }
    }
    append_models(
        &mut encodings,
        controls,
        convention,
        model,
        &mut note,
        target.enclosed.is_some(),
    );
    Ok(Rows {
        encodings,
        df_allocation,
        df_enclosed_allocation,
        spectral,
        note,
    })
}

fn append_models(
    encodings: &mut [EncodingInfo],
    controls: &crate::settings::EncodingSettings,
    convention: &str,
    model: &str,
    note: &mut String,
    enclosed: bool,
) {
    for row in encodings {
        row.model.push('\n');
        row.model.push_str(convention);
        row.model.push_str(": ");
        row.model.push_str(model);
        if !enclosed
            && ((row.encoding == "single-factorization" && controls.allocation.is_some())
                || (row.encoding == "double-factorization" && controls.df_allocation.is_some()))
        {
            row.model.push('\n');
            row.model.push_str(ALLOCATION_MODEL);
        }
    }
    if !enclosed && (controls.allocation.is_some() || controls.df_allocation.is_some()) {
        note.push('\n');
        note.push_str(ALLOCATION_MODEL);
    }
}

fn insufficient_thc_rank(
    target: &active::Target,
    controls: &crate::settings::EncodingSettings,
) -> Result<String> {
    if target.enclosed.is_some() && controls.thc_rotation_precision {
        return Err(invalid(
            "retained THC enclosure requires at least as many leaves as active orbitals",
        ));
    }
    Ok(" THC circuit not costed: source leaf rank is below the target spatial dimension; SF/DF still describe the same retained interaction.".into())
}

// Logical counts follow the rows that are reported, before they are bound.
fn counted(input: &Input<'_>, mut resource: ResourceInfo) -> Result<ResourceInfo> {
    let enabled = input
        .resolved
        .encoding
        .as_ref()
        .is_some_and(|e| e.logical_counts);
    crate::resource_counts::attach(&mut resource.encodings, resource.system_qubits, enabled)?;
    Ok(resource)
}

fn assemble(
    estimate: qemicore_resource::Estimate,
    rows: Rows,
    target: &active::Target,
    sparsity: Option<SparsityInfo>,
) -> ResourceInfo {
    let Rows {
        encodings,
        df_allocation,
        df_enclosed_allocation,
        spectral,
        note,
    } = rows;
    let lambda = estimate.lambda;
    let physical = estimate.physical(
        &qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        crate::execute::DEFAULT_TARGET_FAILURE,
    );
    let mut budget = estimate.budget.budget;
    budget
        .omitted
        .extend(estimate.budget.missing.iter().map(|s| (*s).to_string()));
    let model = target.model();
    let convention = if target.info.is_some() {
        active::CONVENTION
    } else {
        CONVENTION
    };
    ResourceInfo {
        symmetry_shift: None,
        df_enclosed_allocation,
        joint_allocation: None,
        df_allocation,
        sparsity,
        spectral,
        active_space: target.info.clone(),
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
        model: format!(
            "{}\n{}\n{convention}: {model}{note}",
            estimate.model, physical.model
        ),
        budget_omits: budget.omitted.clone(),
        budget: Some(budget),
        // One basis: `estimate_with` names the basis term as not composed.
        basis: None,
        precision_is_dominant: false,
        encodings,
        force_cost: None,
        layout: None,
        refinement: None,
    }
}

fn provenance(
    ctx: &Ctx,
    spec: &JobSpec,
    source: &InteractionInfo,
    frame: &Frame,
    vectors: &[Matrix<f64>],
    resource: &ResourceInfo,
    target: &active::Target,
) -> Result<InteractionResource> {
    let mut provenance = InteractionResource {
        convention: if target.info.is_some() {
            active::CONVENTION
        } else {
            CONVENTION
        }
        .into(),
        request_hash: spec.content_hash()?.to_string(),
        frame: frame.kind.into(),
        source_orbitals: frame.coefficients.rows(),
        orbitals: target.coefficients.cols(),
        coefficients_hash: content_hash(
            &(
                source.basis_hash.as_str(),
                frame.overlap.as_slice(),
                frame.coefficients.as_slice(),
                frame.kind,
            ),
            "retained-resource-frame/1",
        )?
        .to_string(),
        factors_hash: super::retained_hash(ctx, target.coefficients.cols(), vectors.len(), |i| {
            Ok(vectors[i].clone())
        })?,
        report_hash: String::new(),
        active: target.binding.clone(),
    };
    provenance.report_hash = report_hash(ctx, source, &provenance, resource)?;
    Ok(provenance)
}

fn thc_row(
    ctx: &Ctx,
    h: &Matrix<f64>,
    view: &qemicore_resource::thc::transport::Transformed<'_, '_>,
    constants: (f64, f64),
    controls: (
        f64,
        encoding::PrecisionSettings,
        &'static str,
        bool,
        Option<u32>,
        Option<qemicore_common::schema::thc_allocation::Spec>,
    ),
    projected: &qemicore_resource::budget::Projected,
    enclosed: Option<(
        &[Matrix<f64>],
        &qemicore_common::schema::active_bound::ActiveBoundInfo,
    )>,
) -> Result<EncodingInfo> {
    let (precision, bits, model, rotations, preparation_bits, allocation_request) = controls;
    let allocation = allocation_request
        .map(|s| match enclosed {
            Some((factors, active)) => crate::resource_thc::allocation::enclosed::transformed(
                ctx, qemicore_resource::budget::active_subspace::determinants::transformed::factorized::Active {
                    one_body: h, factors, scalar_ha: constants.1,
                }, constants.0, active, view, s,
            ),
            None => crate::resource_thc::allocation::transformed(ctx, h, view, s, projected),
        })
        .transpose()?;
    let (precision, bits, preparation_bits) = match (&allocation, allocation_request) {
        (Some(a), Some(s)) => a.effective(precision, bits, s)?,
        _ => (precision, bits, preparation_bits),
    };
    let allocated = allocation
        .as_ref()
        .map(|a| a.projected(projected))
        .transpose()?;
    let projected = allocated.as_ref().unwrap_or(projected);
    let (nuclear, core_energy) = constants;
    let native = crate::resource_thc::rotation::transformed(
        ctx,
        h,
        view,
        precision,
        bits,
        rotations,
        preparation_bits,
    )?;
    let analysis = native.coefficients();
    let mut row = crate::execute::encoding_cost_info(
        native.cost(),
        analysis.lambda,
        view.leaves().cols(),
        None,
        crate::execute::encoding_budget(projected, &[]),
        bits,
    );
    row.rotation_bits = Some(bits.rotation_bits);
    let total = analysis.electronic_offset.as_hartree() + nuclear;
    let total = if core_energy == 0.0 {
        total
    } else {
        total + core_energy
    };
    if !total.is_finite() {
        return Err(invalid("nonfinite retained THC scalar restoration"));
    }
    row.energy_offset = Some(EncodingEnergyOffset {
        one_body_trace: analysis.one_body_trace.as_hartree(), factor_centering: analysis.factor_centering.as_hartree(),
        amplification: 0.0, nuclear_repulsion: nuclear, core_energy, total,
        convention: if core_energy == 0.0 {
            "retained-thc-transport/1: E_total=lambda*block_eigenvalue+total; fixed target normal-ordered h, fitted J/K; no amplification shift or refit; nuclear constant once"
        } else {
            "retained-thc-transport/1: E_total=lambda*block_eigenvalue+total; fixed target normal-ordered h, fitted J/K; no amplification shift or refit; nuclear and electronic core constants each once"
        }.into(),
    });
    row.factory = Some(crate::resource_factory::serial(
        ctx,
        row.logical_qubits,
        row.toffolis,
        allocation.is_some(),
    )?);
    // Source AO diagnostics stay on factorization.interaction; this is no MO fit.
    let physical = qemicore_resource::SurfaceCode::default().physical(
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis as f64,
        crate::execute::DEFAULT_TARGET_FAILURE,
    );
    row.model = format!(
        "{}\n{}\n{}\n{}",
        native.cost().model,
        physical.model,
        encoding::FINITE_PRECISION_OMISSION,
        model
    );
    native.attach(ctx, &mut row)?;
    if let Some((factors, active)) = enclosed
        && rotations
    {
        crate::resource_thc::enclosure::retained::attach(
            ctx,
            &mut row,
            (h, factors, view),
            active,
            precision,
            native.preparation(),
        )?;
    }
    if let Some(a) = allocation {
        a.attach(ctx, &mut row, 1)?;
    }
    Ok(row)
}

fn report_hash(
    ctx: &Ctx,
    source: &InteractionInfo,
    frame: &InteractionResource,
    report: &ResourceInfo,
) -> Result<String> {
    let payload = (
        &source.basis_hash,
        &source.retained_hash,
        &source.request,
        &frame.convention,
        &frame.request_hash,
        &frame.frame,
        frame.source_orbitals,
        frame.orbitals,
        &frame.coefficients_hash,
        &frame.factors_hash,
        report,
    );
    let optimized = report
        .encodings
        .iter()
        .any(|row| row.factory_optimization.is_some() || row.heterogeneous_optimization.is_some());
    if let Some(active) = &frame.active {
        if optimized {
            digest::hash_with_limit(ctx, &(payload, active), active::CONVENTION, 64 << 20)
        } else {
            digest::hash(ctx, &(payload, active), active::CONVENTION)
        }
    } else if optimized {
        digest::hash_with_limit(ctx, &payload, CONVENTION, 64 << 20)
    } else {
        digest::hash(ctx, &payload, CONVENTION)
    }
}

pub(crate) fn refresh(ctx: &Ctx, result: &mut CalcResult) -> Result<()> {
    let Some(report) = &result.resource else {
        return Ok(());
    };
    let Some(source) = result
        .factorization
        .as_mut()
        .and_then(|f| f.interaction.as_mut())
    else {
        return Ok(());
    };
    let hash = report_hash(
        ctx,
        source,
        source
            .resource
            .as_ref()
            .ok_or_else(|| invalid("missing retained resource binding"))?,
        report,
    )?;
    source
        .resource
        .as_mut()
        .ok_or_else(|| invalid("missing retained resource binding"))?
        .report_hash = hash;
    Ok(())
}

pub(super) fn current(
    ctx: &Ctx,
    result: &CalcResult,
    spec: &JobSpec,
    source: &InteractionInfo,
) -> bool {
    if spec.task.prop != "resource" {
        return source.resource.is_none() && result.resource.is_none();
    }
    let (Some(frame), Some(report)) = (&source.resource, &result.resource) else {
        return false;
    };
    let convention = if spec.task.active_space.is_some() {
        active::CONVENTION
    } else {
        CONVENTION
    };
    if frame.convention != convention
        || !spec
            .content_hash()
            .is_ok_and(|h| h.to_string() == frame.request_hash)
        || !(2..=128).contains(&frame.source_orbitals)
        || !(2..=frame.source_orbitals).contains(&frame.orbitals)
        || report.orbitals != frame.orbitals
        || result
            .factorization
            .as_ref()
            .is_none_or(|f| f.pairs != frame.source_orbitals * frame.source_orbitals)
        || spec.task.precision.map(f64::to_bits) != Some(report.precision.to_bits())
        || report.encodings.is_empty()
        || report.encodings.len() > 3
        || !active::current(report, frame, spec)
        || report.sparsity.is_some() != spec.task.sparsity.is_some()
        || report.spectral.is_some() != spec.task.spectral.is_some()
        || report.precision_is_dominant
        || report.model.len() > 16384
        || report.budget_omits.len() > 64
        || report.budget_omits.iter().any(|s| s.len() > 16384)
        || !report.budget_omits.iter().any(|s| s == OMISSION)
        || [
            &frame.coefficients_hash,
            &frame.request_hash,
            &frame.factors_hash,
            &frame.report_hash,
        ]
        .iter()
        .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
        || !report
            .encodings
            .iter()
            .all(|r| r.model.len() <= 32768 && r.thc_fit.is_none())
    {
        return false;
    }
    let expected_frame = if spec.method.method == "ROHF" {
        "rohf"
    } else if spec.method.method == "UHF" || spec.mol.mult != 1 {
        "alpha"
    } else {
        "restricted"
    };
    if frame.frame != expected_frame || ctx.check_cancelled().is_err() {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, 32 << 20) else {
        return false;
    };
    report_hash(ctx, source, frame, report).is_ok_and(|hash| hash == frame.report_hash)
}

pub(super) fn metadata_bounded(frame: &InteractionResource) -> bool {
    frame.active.as_ref().is_none_or(active::bounded)
}

pub(super) fn thc_current(row: &EncodingInfo, result: &CalcResult, spec: &JobSpec) -> bool {
    let Some(InteractionSpec::Thc {
        rank,
        replacement_target_ha,
        ..
    }) = &spec.engine.interaction
    else {
        return false;
    };
    let Some(source) = result
        .factorization
        .as_ref()
        .and_then(|f| f.interaction.as_ref())
    else {
        return false;
    };
    if !super::selection_report::bounded(source) {
        return false;
    }
    let actual_rank = if replacement_target_ha.is_some() {
        let Some(selection) = &source.selection else {
            return false;
        };
        selection.rank_search.selected_rank
    } else {
        *rank
    };
    spec.task.prop == "resource"
        && row.rank == actual_rank
        && row.thc_fit.is_none()
        && result
            .factorization
            .as_ref()
            .and_then(|f| f.interaction.as_ref())
            .and_then(|i| i.resource.as_ref())
            .is_some()
}
