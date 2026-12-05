//! Compact native comparison records and bounded deterministic payload binding.
//! These records are not a substitute for native cache replay.
use super::{
    family_config::Resolved, family_decision::Choice, family_provider, family_result,
    resource::digest,
};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        interaction_family::{FitObjective, report},
        result::{CalcResult, EncodingInfo, RunInfo, Status},
    },
};
use qemicore_resource::thc;

pub(super) const METHOD: &str = "native-retained-family-logical-toffolis/1";
pub(super) const LIMITS: &str = "Actual retained-reference logical-cost comparison of declared candidates only; not a global fit or SCF-root optimum. Provider allowance applies at fixed normal-ordered h in the shared full canonical frame. Source Cholesky, basis, correlation, active-space, finite-register and floating-point enclosure errors remain separate; no complete physical-accuracy certificate.";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.family".into(),
        message: message.into(),
    }
}

pub(super) fn workspace_bytes(count: usize) -> Result<u64> {
    if !(1..=qemicore_common::schema::interaction_family::MAX_CANDIDATES).contains(&count) {
        return Err(invalid("history requires 1..=128 candidates"));
    }
    // Fixed summaries, <=3 compact rows, four 64-byte hashes per candidate,
    // canonical controls and frame metadata; no nested calculation clones.
    Ok(((4 << 20) + count as u64 * 4096 + (1 << 20) - 1) & !((1 << 20) - 1))
}

fn checked_hash(value: &str) -> Result<String> {
    if value.len() != 64 || !value.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(invalid(
            "native candidate identities require 64 hexadecimal bytes",
        ));
    }
    Ok(value.to_string())
}

/// Refused rather than hashed, like the coupled-cluster block: a
/// retained-interaction request that names a solvent or external charges is
/// refused at the door, and leaving the blocks out of the tuple keeps every
/// existing candidate digest the bytes it was.
/// Refused rather than hashed: the retained-interaction route runs no
/// coupled-cluster, no multireference and no excited-state method, and
/// leaving the blocks out of the tuple keeps every existing candidate digest
/// the bytes it was.
fn refuse_correlated(coupled_cluster: bool, multireference: bool, excitations: bool) -> Result<()> {
    if coupled_cluster {
        return Err(invalid(
            "retained interaction candidates cannot contain coupled-cluster results",
        ));
    }
    if multireference {
        return Err(invalid(
            "retained interaction candidates cannot contain multireference results",
        ));
    }
    if excitations {
        return Err(invalid(
            "retained interaction candidates cannot contain excited-state results",
        ));
    }
    Ok(())
}

fn refuse_environment(present: bool) -> Result<()> {
    if present {
        return Err(invalid(
            "retained interaction candidates cannot contain implicit-solvent or point-charge embedding results",
        ));
    }
    Ok(())
}

/// Exhaustive destructuring makes new result fields require an explicit digest
/// decision. Stream without cloning a full result or materializing JSON.
#[allow(clippy::too_many_lines)] // One line per result field: the destructuring is the point.
pub(super) fn payload_hash(ctx: &Ctx, value: &CalcResult) -> Result<String> {
    let CalcResult {
        // Attached after the job proper returned (see the cache audit's
        // projection): never on a stored payload.
        basis_adaptation: _,
        // Likewise attached by the entry point that chose the basis set.
        basis_selection: _,
        cache_audit: _,
        run,
        counterpoise,
        ecp,
        x2c,
        cell,
        plane_wave,
        gaussian_bloch,
        model,
        schema,
        status,
        formula,
        plan,
        energy,
        unc,
        diag,
        gradient,
        factorization,
        fitting,
        correlation,
        coupled_cluster,
        multireference,
        field_dipole,
        excitations,
        answer,
        anharmonic,
        solvation,
        embedding,
        dispersion,
        fragmentation,
        symmetry,
        polarizability,
        hyperpolarizability,
        spectroscopy,
        gw,
        rpa,
        basis_correction,
        md,
        resource,
        dynamics,
        opt,
        freq,
        freq_analytic,
        thermo,
        irc,
        neb,
        props,
        orbitals,
        decisions,
        warnings: _,
        remediation,
        error,
    } = value;
    if !decisions.is_empty() {
        return Err(invalid(
            "retained interaction candidates cannot carry provider decisions",
        ));
    }
    if orbitals.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot carry an orbital table: file-export \
             requests bypass native cache replay",
        ));
    }
    if answer.is_some()
        || anharmonic.is_some()
        || model.is_some()
        || spectroscopy.is_some()
        || gw.is_some()
        || rpa.is_some()
        || basis_correction.is_some()
        || md.is_some()
    {
        return Err(invalid(
            "retained interaction candidates cannot contain answer, anharmonic, model, spectroscopy, G0W0, RPA, basis-correction or molecular-dynamics results",
        ));
    }
    if ecp.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot contain paired ECP results",
        ));
    }
    refuse_correlated(
        coupled_cluster.is_some() || field_dipole.is_some(),
        multireference.is_some(),
        excitations.is_some(),
    )?;
    refuse_environment(solvation.is_some() || embedding.is_some())?;
    if dispersion.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot contain a dispersion correction",
        ));
    }
    if fragmentation.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot contain fragmentation results",
        ));
    }
    if plane_wave.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot contain plane-wave cell results",
        ));
    }
    if gaussian_bloch.is_some() {
        return Err(invalid(
            "retained interaction candidates cannot contain Gaussian periodic cell results",
        ));
    }
    let RunInfo {
        id,
        version,
        numerical_convention,
        engine,
        determinism,
        memory_limit_bytes,
        cached: _,
        wall_seconds: _,
        intent: _,
        experiment: _,
        distributed: _,
        files: _,
    } = run;
    let warnings = family_result::warnings(value)?;
    let factorization = family_result::factorization(factorization.as_ref());
    digest::hash(
        ctx,
        &(
            (
                id,
                version,
                numerical_convention,
                engine,
                determinism,
                memory_limit_bytes,
            ),
            (schema, status, formula, plan, energy, unc, diag),
            (
                factorization,
                correlation,
                resource,
                props,
                warnings,
                remediation,
                error,
            ),
            (
                counterpoise,
                x2c,
                cell,
                gradient,
                fitting,
                symmetry,
                polarizability,
                hyperpolarizability,
            ),
            (dynamics, opt, freq, freq_analytic, thermo, irc, neb),
        ),
        "retained-family-candidate-payload/4",
    )
}

pub(super) fn row(value: &EncodingInfo) -> Result<report::Row> {
    let encoding = match value.encoding.as_str() {
        "single-factorization" => report::Encoding::SingleFactorization,
        "double-factorization" => report::Encoding::DoubleFactorization,
        "tensor-hypercontraction" => report::Encoding::TensorHypercontraction,
        _ => return Err(invalid("unknown native encoding")),
    };
    Ok(report::Row {
        allocation: None,
        encoding,
        rank: value.rank,
        eigenvectors: value.eigenvectors,
        lambda: value.lambda,
        toffolis: value.toffolis,
        logical_qubits: value.logical_qubits,
        steps: value.steps,
        toffolis_per_step: value.toffolis_per_step,
    })
}

fn fit(value: &thc::Factorization<'_>) -> Result<report::Fit> {
    Ok(report::Fit {
        objective: match value.objective {
            thc::Objective::Factors => FitObjective::Factors,
            thc::Objective::Integrals => FitObjective::Integrals,
        },
        stop: match value.stop {
            thc::Stop::ResidualTarget => report::Stop::ResidualTarget,
            thc::Stop::Stationary => report::Stop::Stationary,
            thc::Stop::IterationLimit => report::Stop::IterationLimit,
            thc::Stop::LineSearchStalled => report::Stop::LineSearchStalled,
        },
        accepted_steps: value
            .loss_history
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("empty native fit history"))?,
        relative_residual: value.relative_residual,
        factor_relative_residual: value.factor_relative_residual,
        gradient_norm: value.gradient_norm,
        metric_ratio: value.metric_ratio,
    })
}

/// A successful callback must supply a complete native resource calculation.
/// This is a driver contract guard, not validation of arbitrary cached results.
pub(super) fn record(
    ctx: &Ctx,
    controls: &Resolved,
    candidate: &family_provider::Candidate<'_, '_>,
    result: &CalcResult,
    choice: Choice,
    rows: Vec<report::Row>,
) -> Result<report::Evaluation> {
    ctx.check_cancelled()?;
    if result.status == Status::Fail
        || result.error.is_some()
        || !result.diag.converged
        || result.run.cached
        || result.cache_audit.is_some()
        || !result.energy.total.is_finite()
        || !result.energy.scf.is_finite()
        || !result.energy.nuclear.is_finite()
        || result.energy.correlation.is_some_and(|v| !v.is_finite())
    {
        return Err(invalid(
            "family comparison requires a successful fresh native calculation",
        ));
    }
    let source = result
        .factorization
        .as_ref()
        .and_then(|f| f.interaction.as_ref())
        .ok_or_else(|| invalid("missing native interaction provenance"))?;
    let resource = source
        .resource
        .as_ref()
        .ok_or_else(|| invalid("missing resource-frame provenance"))?;
    if source.request != controls.request(choice.candidate)?
        || source.selection.is_some()
        || source.family.is_some()
        || source.properties.is_none()
        || rows.len() > 3
    {
        return Err(invalid(
            "candidate controls or native consumer provenance mismatch",
        ));
    }
    let (fit, spectral_eigenvectors) = match &candidate.provider {
        family_provider::Provider::Spectral { fit, .. } => {
            if source.thc.is_some()
                || source.spectral_eigenvectors != Some(fit.summary().eigenvectors)
            {
                return Err(invalid("spectral callback diagnostics mismatch"));
            }
            (None, Some(fit.summary().eigenvectors))
        }
        family_provider::Provider::Thc { fit: value, .. } => {
            if source.spectral_eigenvectors.is_some()
                || source.thc.as_ref() != Some(&super::selection_report::fit(value))
            {
                return Err(invalid("THC callback diagnostics mismatch"));
            }
            (Some(fit(value)?), None)
        }
    };
    Ok(report::Evaluation {
        candidate: controls.spec().candidates[choice.candidate],
        replacement_bound_ha: choice.provider_bound,
        provider_met: choice.provider_met,
        fit,
        spectral_eigenvectors,
        retained_hash: checked_hash(&source.retained_hash)?,
        resource_frame_hash: checked_hash(&resource.coefficients_hash)?,
        resource_factors_hash: checked_hash(&resource.factors_hash)?,
        payload_hash: payload_hash(ctx, result)?,
        rows,
        best_row: choice.row,
    })
}
