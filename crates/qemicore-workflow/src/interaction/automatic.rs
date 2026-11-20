//! Ordinary native family calculation: one source, all candidates, actual winner.
use super::{
    CalcResult, Ctx, FactorizationInfo, Input, InteractionInfo, InteractionSpec, JobSpec, Matrix,
    Molecule, PARSER_BYTES, Result, Screening, Status, basis_hash, cholesky, config, evaluate,
    family_config, family_driver, family_history, family_provider, family_result,
    family_validation, initial_result, invalid, load, model, retained_hash, selection_report,
};
use qemicore_common::schema::interaction_family::Spec;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};

const FRAME_CONVENTION: &str = "native-canonical-family-interaction/1";

pub(super) const CACHE_PAYLOAD_BYTES: u64 = 16 << 20;
// Conservative decoded typed result, input text and allocator-growth envelope.
// Kept separately funded while the complete native family is replayed.
pub(super) const CACHE_STORAGE_BYTES: u64 = 65 * CACHE_PAYLOAD_BYTES + (1 << 20);

pub(super) fn requested(spec: &JobSpec) -> bool {
    matches!(
        spec.engine.interaction,
        Some(InteractionSpec::Automatic { .. })
    )
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("automatic family workspace overflow"))
}

pub(super) fn source_bytes(n: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| invalid("source shape overflow"))?;
    n.checked_pow(4)
        .and_then(|v| v.checked_mul(128))
        .and_then(|v| {
            n.checked_pow(2)
                .and_then(|p| p.checked_mul(4096))
                .and_then(|p| v.checked_add(p))
        })
        .and_then(|v| v.checked_add(32 << 20))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("automatic source workspace overflow"))
}

fn settings(
    n: usize,
    controls: &family_config::Resolved,
    resolved: &crate::settings::Resolved,
    mol: &Molecule,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<family_driver::Settings> {
    controls.check_shape(n)?;
    let mut bytes = 0;
    for index in 0..controls.spec().candidates.len() {
        let extra = super::ensemble::workspace(
            n,
            super::ensemble::Mode::Family(controls, index),
            &resolved.spec,
            mol,
            moment_bytes,
        )?;
        bytes = bytes.max(config::fixed_workspace(
            n,
            &controls.request(index)?,
            resolved,
            mol,
            extra,
            hirshfeld_bytes,
            moment_bytes,
        )?);
    }
    Ok(family_driver::Settings {
        allocation: super::family_allocation::policy(&resolved.spec),
        dependency_threshold: resolved.scf.linear_dependency_threshold,
        result_bytes: bytes,
    })
}

pub(super) fn workspace(
    n: usize,
    spec: &Spec,
    resolved: &crate::settings::Resolved,
    mol: &Molecule,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<u64> {
    let controls = family_config::resolve(spec)?;
    let settings = settings(n, &controls, resolved, mol, hirshfeld_bytes, moment_bytes)?;
    // Source and consumer work are distinct from the driver's frame/provider,
    // history and two retained-result allowances. Ordered source pairs bound L.
    let native = add(
        add(PARSER_BYTES, source_bytes(n)?)?,
        add(
            family_driver::workspace_bytes(n, n * n, &controls, settings)?,
            settings.result_bytes,
        )?,
    )?;
    let mut original = resolved.spec.clone();
    original.engine.interaction = Some(InteractionSpec::Automatic {
        family: spec.clone(),
    });
    add(native, cache_workspace(&original)?)
}

fn cache_workspace(spec: &JobSpec) -> Result<u64> {
    let enclosed = crate::resource_active_bound::requested(spec);
    let storage = super::family_allocation::cache_bounds(spec)?
        .map_or(CACHE_STORAGE_BYTES, |(_, storage)| storage);
    add(
        storage
            .checked_mul(if enclosed { 2 } else { 1 })
            .ok_or_else(|| invalid("family cache workspace overflow"))?,
        crate::store::audit::REPLAY_WORKSPACE_BYTES,
    )
}

pub(super) fn source_report(
    ctx: &Ctx,
    input: &Input<'_>,
    cd: &cholesky::Cholesky,
    request: InteractionSpec,
    candidate: &family_provider::Candidate<'_, '_>,
) -> Result<FactorizationInfo> {
    let (thc, spectral_eigenvectors) = match &candidate.provider {
        family_provider::Provider::Spectral { fit, .. } => (None, Some(fit.summary().eigenvectors)),
        family_provider::Provider::Thc { fit, .. } => (Some(selection_report::fit(fit)), None),
    };
    Ok(FactorizationInfo {
        rank: cd.rank,
        pairs: cd.nbf * cd.nbf,
        residual: cd.residual,
        compression: cd.compression(),
        interaction: Some(InteractionInfo {
            family: None,
            convention: FRAME_CONVENTION.into(),
            request,
            basis_hash: basis_hash(input)?,
            retained_hash: retained_hash(ctx, cd.nbf, cd.rank.max(1), |i| {
                candidate.provider.reconstruct(ctx, i)
            })?,
            source_rank: cd.rank,
            source_residual_trace: cd.residual_trace,
            spectral_eigenvectors,
            thc,
            selection: None,
            resource: None,
            properties: None,
            limitations: family_history::LIMITS.into(),
        }),
    })
}

pub(super) fn calculate(
    ctx: &Ctx,
    input: &Input<'_>,
) -> Result<family_driver::Selected<super::exports::Owned>> {
    let InteractionSpec::Automatic { family } =
        input.spec.engine.interaction.as_ref().expect("resolved")
    else {
        return Err(invalid("automatic family request required"));
    };
    let controls = family_config::resolve(family)?;
    let n = input.basis.n_functions();
    let settings = settings(
        n,
        &controls,
        &input.resolved,
        &input.mol,
        input.hirshfeld_bytes,
        input.moment_bytes,
    )?;
    // The cache owner may already be live. Its separately admitted envelope
    // must not be counted twice by the native comparison's preflight.
    ctx.memory()
        .check(input.total_bytes()? - PARSER_BYTES - cache_workspace(&input.spec)?)?;
    let source = ctx.reserve_memory(source_bytes(n)?)?;
    let cd = cholesky::decompose_direct(
        &source,
        &input.basis,
        family.cholesky_threshold,
        Screening { threshold: 0. },
    )?;
    let mut vectors = Vec::with_capacity(cd.rank.max(1));
    for values in cd.vectors.chunks_exact(n * n) {
        ctx.check_cancelled()?;
        vectors.push(Matrix::from_col_major(n, n, values.to_vec())?.transpose());
    }
    if vectors.is_empty() {
        vectors.push(Matrix::zeros(n, n));
    }
    let overlap = MdEngine.one_electron(
        &source,
        &input.mol,
        &input.basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let selected = family_driver::run_with_attachment(
        ctx,
        &overlap,
        &vectors,
        &controls,
        settings,
        |index, frame, candidate| {
            let consumer = ctx.reserve_memory(settings.result_bytes)?;
            let model = match &candidate.provider {
                family_provider::Provider::Spectral { ao, .. } => model::Model::Spectral(*ao),
                family_provider::Provider::Thc { fit, ao } => model::Model::SelectedThc {
                    fit,
                    ao,
                    back: &frame.back,
                },
            };
            let report = source_report(&consumer, input, &cd, controls.request(index)?, candidate)?;
            // Keep the complete automatic request in Input. Only the provider record
            // is fixed-candidate-specific; run and consumer identities bind the family.
            let mut result = initial_result(ctx, input)?;
            let exports = evaluate(
                &consumer,
                input,
                model,
                candidate.provider.mean_field_workspace_bytes()?,
                report,
                &mut result,
                ctx,
            )?;
            if settings.allocation.is_some_and(|p| p.joint) {
                crate::resource_joint::finish(&consumer, &input.spec, &mut result)?;
            }
            result.status = Status::Warn;
            result.error = None;
            result.diag.converged = true;
            Ok((result, exports))
        },
    )?;
    let checked = family_validation::check(
        ctx,
        &controls,
        n,
        settings.dependency_threshold,
        selected.report(),
    )?;
    if !checked.matches_native(ctx, selected.result(), &selected)? {
        return Err(invalid("native family result binding mismatch"));
    }
    Ok(selected)
}

pub(super) fn execute(
    ctx: &Ctx,
    original: &JobSpec,
    input: &Input<'_>,
) -> Result<(CalcResult, crate::execute::Exports)> {
    let started = std::time::Instant::now();
    let calculation = ctx
        .memory()
        .check(input.total_bytes()? - PARSER_BYTES)
        .and_then(|()| calculate(ctx, input))
        .and_then(|v| v.with_attachment(ctx, |result, exports| Ok((result, exports))));
    let (mut result, exports) = match calculation {
        Ok(value) => value,
        Err(error) => {
            let mut value = initial_result(ctx, input)?;
            value.error = Some(error);
            (value, super::exports::Owned::default())
        }
    };
    result.run.intent.clone_from(&original.task.intent);
    result.run.experiment.clone_from(&original.task.experiment);
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok((result, exports.into_exports()))
}

/// The caller has admitted the full plan before bounded lookup. Recompute once
/// and finalize while the winning result/history still have live owner guards.
pub(super) fn replay(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let input = load(ctx, spec)?;
    let selected = match calculate(ctx, &input) {
        Ok(value) => value,
        Err(error) => {
            let mut failed = initial_result(ctx, &input)?;
            failed.error = Some(error);
            return consume(failed, false, stored);
        }
    };
    let matches = stored.as_ref().is_some_and(|cached| {
        let Some(history) = family_result::history(cached) else {
            return false;
        };
        let Some(InteractionSpec::Automatic { family }) = &input.spec.engine.interaction else {
            return false;
        };
        family_config::resolve(family)
            .and_then(|controls| {
                family_validation::check(
                    ctx,
                    &controls,
                    input.basis.n_functions(),
                    input.resolved.scf.linear_dependency_threshold,
                    history,
                )?
                .matches_native(ctx, cached, &selected)
            })
            .unwrap_or(false)
    });
    // A malformed stored document is a miss; cancellation is not.
    ctx.check_cancelled()?;
    selected.with_attachment(ctx, |fresh, _exports| consume(fresh, matches, stored))
}
