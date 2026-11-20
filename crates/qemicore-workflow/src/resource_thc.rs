//! Opt-in native THC resource assembly over the actual full/active factors.
use qemicore_common::schema::result::{EncodingEnergyOffset, EncodingInfo, ThcFitInfo};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::{QecScheme, encoding, thc};
use qemicore_tensor::dense::Matrix;

pub(crate) mod allocation;
pub(crate) mod enclosure;
pub(crate) mod precision;
pub(crate) mod preparation;
mod rank;
pub(crate) mod rotation;

pub(crate) const FIT_METHOD: &str = "native-factor-space-variable-projection/1";
const INTEGRAL_FIT_METHOD: &str = "native-full-integral-variable-projection/1";

fn method(objective: thc::Objective) -> &'static str {
    match objective {
        thc::Objective::Factors => FIT_METHOD,
        thc::Objective::Integrals => INTEGRAL_FIT_METHOD,
    }
}

pub(crate) fn workspace_bytes(
    resolved: &crate::settings::Resolved,
    ao_functions: usize,
) -> Result<u64> {
    let request = resolved.encoding.as_ref().and_then(|e| e.thc_allocation);
    if request.is_some() && resolved.encoding.as_ref().is_none_or(|e| e.thc.is_none()) {
        return Err(QError::InvalidInput {
            field: "task.encoding.thc_allocation".into(),
            message: "ordinary allocation requires task.encoding.thc".into(),
        });
    }
    let Some(settings) = resolved.encoding.as_ref().and_then(|e| e.thc) else {
        return Ok(0);
    };
    let n = resolved
        .active_space
        .as_ref()
        .filter(|a| a.orbitals > 0)
        .map_or(ao_functions, |a| a.orbitals);
    let factors = ao_functions
        .checked_add(1)
        .and_then(|a| ao_functions.checked_mul(a))
        .map(|v| v / 2)
        .ok_or_else(|| QError::InvalidInput {
            field: "task.encoding.thc".into(),
            message: "factor-count planning overflow".into(),
        })?;
    let fitting = if let Some(mut controls) = rank::controls(settings, n) {
        // AVAS/entropy can determine n only after the electronic reference.
        // Use the AO dimension for matrices and a conservative history count;
        // do not mistake that upper bound for the eventual search minimum.
        if resolved
            .active_space
            .as_ref()
            .is_some_and(|a| a.orbitals == 0)
        {
            controls.min_rank = 1;
        }
        thc::rank::workspace_bytes(n, factors, controls)?
    } else if settings.fit.objective == thc::Objective::Integrals
        || request.is_some()
        || enclosure::requested(&resolved.spec)
    {
        let planned_n = if request.is_some() {
            n.min(settings.rank).max(2)
        } else {
            n
        };
        thc::fit_workspace_bytes(planned_n, settings.rank, factors, settings.fit)?
    } else {
        0
    };
    let extra = request
        .map(|s| {
            let bytes = if enclosure::requested(&resolved.spec) {
                allocation::enclosed::workspace(n, factors, settings.rank, s, settings.fit)?
            } else {
                allocation::workspace(n, factors, settings.rank, s, settings.fit)?
            };
            bytes
                .checked_add(allocation::cache_extra(precision::cache_payload_bytes(
                    &resolved.spec,
                )?)?)
                .ok_or_else(|| QError::InvalidInput {
                    field: "task.encoding.thc_allocation".into(),
                    message: "workspace overflow".into(),
                })
        })
        .transpose()?
        .unwrap_or(0);
    // A refusal from either quote is the job's refusal; only the sums below
    // can overflow.
    let enclosed_bytes = enclosure::workspace_bytes(resolved, n)?;
    let precision_bytes = precision::workspace_bytes(&resolved.spec, ao_functions)?;
    fitting
        .checked_add(extra)
        .and_then(|v| v.checked_add(enclosed_bytes))
        .and_then(|v| v.checked_add(precision_bytes))
        .ok_or_else(|| QError::InvalidInput {
            field: "task.encoding.thc".into(),
            message: "THC coefficient planning overflow".into(),
        })
}
const CONVENTION: &str = "nonorthogonal-thc/1: E_total = lambda * block_eigenvalue + total; \
T-prime = h - K_fit(I)/2 + J_fit(I), fixed normal-ordered h; \
electronic offset = tr(T-prime) - sum(Z_tilde)/2; \
Z_tilde absorbs squared leaf norms; no SF/DF amplification identity; \
nuclear/electronic-core constants added once; ideal real arithmetic, not a compiled circuit or finite-register certificate";

pub(crate) fn estimate(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    operators: (&Matrix<f64>, &Matrix<f64>, f64, f64),
    precision: f64,
    (bits, rotations, preparation_bits, allocation_request): (
        encoding::PrecisionSettings,
        bool,
        Option<u32>,
        Option<qemicore_common::schema::thc_allocation::Spec>,
    ),
    projected: &qemicore_resource::budget::Projected,
    settings: crate::settings::ThcSettings,
    enclosed: Option<enclosure::Source<'_>>,
) -> Result<EncodingInfo> {
    let allocation_source = enclosed.filter(|_| allocation_request.is_some());
    let (h, _, nuclear_repulsion, core_energy) = operators;
    rank::validate(h.rows(), settings.rank)?;
    let stage = ctx.stage("thc");
    let ctx = stage.ctx();
    let reference =
        qemicore_resource::budget::active_subspace::determinants::transformed::factorized::Active {
            one_body: h,
            factors: vectors,
            scalar_ha: core_energy,
        };
    let family = if let (Some(active), Some(s)) = (allocation_source, allocation_request) {
        allocation::enclosed::family(ctx, reference, nuclear_repulsion, active, s, settings.fit)?
    } else {
        allocation::family(ctx, h, vectors, allocation_request, settings.fit, projected)?
    };
    let winner = family.as_ref().and_then(allocation::Search::fit);
    let search = rank::controls(settings, h.rows())
        .filter(|_| winner.is_none())
        .map(|controls| thc::rank::select(ctx, vectors, controls))
        .transpose()?;
    let fixed = if search.is_none() && winner.is_none() {
        let initial = thc::pair_leaves(ctx, h.rows(), settings.rank)?;
        Some(thc::fit_thc(ctx, vectors, &initial, settings.fit)?)
    } else {
        None
    };
    let fitted = match (winner, &search, &fixed) {
        (Some(fit), _, _) => fit,
        (_, Some(selection), _) => &selection.fit,
        (_, _, Some(fit)) => fit,
        _ => unreachable!("one native fitting path is always selected"),
    };
    let widths = if family.is_none() {
        allocation_request
            .map(|s| {
                if let Some(active) = allocation_source {
                    allocation::enclosed::fixed(
                        ctx,
                        reference,
                        nuclear_repulsion,
                        active,
                        fitted,
                        s,
                    )
                } else {
                    allocation::fixed(ctx, h, fitted, s, projected)
                }
            })
            .transpose()?
    } else {
        None
    };
    let allocation = family.as_ref().or(widths.as_ref());
    let (precision, bits, preparation_bits) = match (allocation, allocation_request) {
        (Some(a), Some(s)) => a.effective(precision, bits, s)?,
        _ => (precision, bits, preparation_bits),
    };
    let allocated = allocation.map(|a| a.projected(projected)).transpose()?;
    let projected = allocated.as_ref().unwrap_or(projected);
    let native = rotation::fitted(ctx, h, fitted, precision, bits, rotations, preparation_bits)?;
    let mut fit_info = selected_diagnostics(fitted, settings, winner.is_some());
    fit_info.rank_search = search.as_ref().map(|s| rank::diagnostics(s, settings));
    let budget =
        super::execute::encoding_budget(projected, std::slice::from_ref(&fitted.replacement_error));
    let mut row = assemble(
        ctx,
        &native,
        bits,
        settings,
        (fitted.leaves().cols(), fit_info, budget),
        (nuclear_repulsion, core_energy),
        (family.is_some(), search.is_some(), allocation.is_some()),
    )?;
    if let Some(a) = allocation.filter(|_| enclosed.is_none()) {
        a.attach(ctx, &mut row, vectors.len())?;
    }
    if let Some(active) = enclosed.filter(|_| rotations) {
        enclosure::attach(
            ctx,
            &mut row,
            (h, vectors, fitted),
            active,
            precision,
            native.preparation(),
        )?;
    }
    if let Some(a) = allocation.filter(|_| enclosed.is_some()) {
        a.attach(ctx, &mut row, vectors.len())?;
    }
    Ok(row)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "logical count passed to existing physical model"
)]
fn assemble(
    ctx: &Ctx,
    native: &rotation::Analysis<'_>,
    bits: encoding::PrecisionSettings,
    settings: crate::settings::ThcSettings,
    (rank, fit_info, budget): (
        usize,
        ThcFitInfo,
        qemicore_common::schema::error_term::Budget,
    ),
    (nuclear_repulsion, core_energy): (f64, f64),
    (family, search, allocated): (bool, bool, bool),
) -> Result<EncodingInfo> {
    let analysis = native.coefficients();
    let cost = native.cost();
    let physical = qemicore_resource::SurfaceCode::default().physical(
        qemicore_resource::Device::default(),
        cost.logical_qubits,
        cost.toffolis as f64,
        super::execute::DEFAULT_TARGET_FAILURE,
    );
    let total = restoration_total(
        analysis.electronic_offset.as_hartree(),
        nuclear_repulsion,
        core_energy,
    )?;
    let factory =
        crate::resource_factory::serial(ctx, cost.logical_qubits, cost.toffolis, allocated)?;
    let mut row = EncodingInfo {
        thc_allocation: None,
        uniform_preparation: None,
        parallel_factory: None,
        logical_counts: None,
        factory_optimization: None,
        heterogeneous_optimization: None,
        df_rotation_precision: None,
        thc_rotation_precision: None,
        thc_preparation: None,
        df_coefficient_precision: None,
        thc_coefficient_precision: None,
        allocation: None,
        sf_enclosed_allocation: None,
        coefficient_precision: None,
        sf_operator_bound: None,
        df_operator_bound: None,
        thc_operator_bound: None,
        thc_fit: Some(fit_info),
        energy_offset: Some(EncodingEnergyOffset {
            one_body_trace: analysis.one_body_trace.as_hartree(),
            factor_centering: analysis.factor_centering.as_hartree(),
            amplification: 0.0,
            nuclear_repulsion,
            core_energy,
            total,
            convention: CONVENTION.into(),
        }),
        factory: Some(factory),
        budget: Some(budget),
        encoding: cost.encoding.into(),
        coefficient_bits: Some(bits.coefficient_bits),
        rotation_bits: Some(bits.rotation_bits),
        preparation_rotation_bits: Some(cost.rotation_bits),
        rank,
        eigenvectors: None,
        lambda: analysis.lambda.total(),
        lambda_one_body: analysis.lambda.one_body,
        lambda_two_body: analysis.lambda.two_body,
        toffolis_per_step: cost.toffolis_per_step,
        steps: cost.steps,
        toffolis: cost.toffolis,
        logical_qubits: cost.logical_qubits,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!(
            "{}\n{}\n{}\nTHC uses the actual native {} fit at fixed normal-ordered h, with fitted J/K corrections; it does not retain the SF/DF fixed T-prime. {} Fit diagnostics distinguish residual success from stationarity/limits. Its separate replacement bound is added to prior factorization, active-space and QPE terms; ordinary f64 is not an outward-rounded enclosure. Classical energies and the SF/DF estimates remain unchanged.",
            cost.model,
            physical.model,
            encoding::FINITE_PRECISION_OMISSION,
            match settings.fit.objective {
                thc::Objective::Factors => "factor-space",
                thc::Objective::Integrals => "full-integral",
            },
            if family {
                "Every declared independent rank fit and width candidate was evaluated; inspect thc_allocation for the minimum-cost choice or explicit failure. This is not a global nonlinear optimum or complete accuracy certificate."
            } else if search {
                "Rank is selected by an ascending native search against the explicit THC-only replacement allowance; inspect rank_search.met. It is not a global-optimum or complete quantum-energy accuracy certificate."
            } else {
                "Rank is caller-selected, not accuracy-optimized."
            }
        ),
    };
    native.attach(ctx, &mut row)?;
    Ok(row)
}

fn restoration_total(electronic: f64, nuclear: f64, core: f64) -> Result<f64> {
    let total = electronic + nuclear + core;
    if total.is_finite() {
        Ok(total)
    } else {
        Err(QError::Numeric {
            operation: "THC total restoration offset".into(),
            message: "nonfinite sum of electronic and nuclear/core constants".into(),
        })
    }
}

fn stop_name(stop: thc::Stop) -> &'static str {
    match stop {
        thc::Stop::ResidualTarget => "residual_target",
        thc::Stop::Stationary => "stationary",
        thc::Stop::IterationLimit => "iteration_limit",
        thc::Stop::LineSearchStalled => "line_search_stalled",
    }
}

fn selected_diagnostics(
    fit: &thc::Factorization<'_>,
    mut settings: crate::settings::ThcSettings,
    selected: bool,
) -> ThcFitInfo {
    if selected {
        settings.rank = fit.leaves().cols();
    }
    diagnostics(fit, settings)
}

fn diagnostics(fit: &thc::Factorization<'_>, settings: crate::settings::ThcSettings) -> ThcFitInfo {
    ThcFitInfo {
        rank_search: None,
        method: method(fit.objective).into(),
        settings: settings.canonical(),
        stop: stop_name(fit.stop).into(),
        accepted_steps: fit.loss_history.len() - 1,
        loss_history: fit.loss_history.clone(),
        relative_residual: fit.relative_residual,
        factor_relative_residual: (fit.objective == thc::Objective::Integrals)
            .then_some(fit.factor_relative_residual),
        gradient_norm: fit.gradient_norm,
        metric_ratio: fit.metric_ratio,
        replacement_error: fit.replacement_error.clone(),
    }
}

pub(crate) fn warn_unfinished(
    resource: Option<&qemicore_common::schema::result::ResourceInfo>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) {
    allocation::warn(resource, warnings);
    for fit in resource
        .into_iter()
        .flat_map(|r| &r.encodings)
        .filter_map(|e| e.thc_fit.as_ref())
    {
        if let Some(search) = &fit.rank_search
            && !search.met
        {
            warnings.push(qemicore_common::error::Warning {
                code: "THC_RANK_TARGET_NOT_REACHED".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "resource/thc/rank".into(),
                message: format!("No tested THC rank met the {:.6e} Ha replacement allowance. Costs use rank {} with the best measured bound {:.6e} Ha; this is an unmet allocation, not accuracy success.", search.replacement_target_ha, search.selected_rank, fit.replacement_error.magnitude()),
            });
        }
        if fit.stop != "residual_target" {
            warnings.push(qemicore_common::error::Warning {
                code: "THC_RESIDUAL_NOT_REACHED".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "resource/thc".into(),
                message: format!("THC stopped at {} with relative {} residual {:.6e}; the requested target was not reached. Costs describe the actual fitted operator, not a chemical-accuracy certificate.", fit.stop, if fit.settings.objective == Some(qemicore_common::schema::job::ThcObjective::Integrals) { "integral" } else { "factor" }, fit.relative_residual),
            });
        }
    }
}

pub(crate) fn fit_is_current(
    fit: &ThcFitInfo,
    request: qemicore_common::schema::job::ThcSpec,
    encoding_rank: usize,
    orbitals: usize,
) -> bool {
    let Ok(settings) = crate::settings::ThcSettings::resolve(request) else {
        return false;
    };
    fit.method == method(settings.fit.objective)
        && rank::current(fit, settings, encoding_rank, orbitals)
        && fit.settings == settings.canonical()
        && fit.relative_residual.is_finite()
        && fit.relative_residual >= 0.0
        && match settings.fit.objective {
            thc::Objective::Factors => fit.factor_relative_residual.is_none(),
            thc::Objective::Integrals => fit
                .factor_relative_residual
                .is_some_and(|v| v.is_finite() && v >= 0.0),
        }
}
