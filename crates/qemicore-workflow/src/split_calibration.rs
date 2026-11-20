//! Explicit native split-model transfer for pinned same-basis energy jobs.
//! A replayed benchmark is not a certificate of molecular applicability.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        error_term::{CalibrationStatus, ErrorTerm, SplitArtifactInfo, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_uq::{
    Calibration,
    calibration::split::{Artifact, MAX_JSON_BYTES},
    estimator::{Request, ResidualUnits},
};

const OUTPUT_BYTES: u64 = 2 << 20;
const QUANTITY: &str = "same-basis total energy";

/// Small checked output stays independently funded after replay storage drops.
#[derive(Debug)]
pub(crate) struct Prepared {
    pub term: ErrorTerm,
    pub peak_bytes: u64,
    _memory: Ctx,
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.split_calibration.is_some()
}

pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if !spec
        .task
        .split_calibration
        .as_ref()
        .expect("requested")
        .artifact
        .is_object()
    {
        return Err(invalid(
            "artifact must be an inline JSON object, never a path or provider name",
        ));
    }
    if spec.task.prop != "energy"
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
        || spec.task.counterpoise.is_some()
        || spec.task.active_space.is_some()
        || spec.method.basis.contains('[')
        || spec.method.xc.is_some()
        || spec.method.frozen_core.is_some()
        || spec.method.fno_threshold.is_some()
        || crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::ecp::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(invalid(
            "requires a pinned ordinary all-electron, single-basis, full-space energy job without target selection, custom XC or counterpoise",
        ));
    }
    // Canonicalization clones the JobSpec. Reject deeply nested or oversized
    // programmatic Values before that clone, even on context-free schema paths.
    json_bound(
        &Ctx::new(),
        &spec
            .task
            .split_calibration
            .as_ref()
            .expect("requested")
            .artifact,
        0,
        &mut 0,
    )?;
    Ok(())
}

/// Bounded traversal before any artifact serialization. Values are caller-owned;
/// depth, nodes and a conservative escaped-JSON byte bound are checked in place.
fn json_bound(
    ctx: &Ctx,
    value: &serde_json::Value,
    depth: usize,
    nodes: &mut usize,
) -> Result<u64> {
    ctx.check_cancelled()?;
    *nodes += 1;
    if depth > 32 || *nodes > 1_048_576 {
        return Err(invalid("artifact exceeds input depth/node bounds"));
    }
    let mut bytes = match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) => 5,
        serde_json::Value::Number(_) => 32,
        serde_json::Value::String(text) => (text.len() as u64).saturating_mul(6).saturating_add(2),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => 2,
    };
    match value {
        serde_json::Value::Array(values) => {
            for child in values {
                bytes = bytes.saturating_add(json_bound(ctx, child, depth + 1, nodes)? + 1);
                if bytes > MAX_JSON_BYTES as u64 {
                    return Err(invalid("artifact exceeds bounded serialized input size"));
                }
            }
        }
        serde_json::Value::Object(values) => {
            for (key, child) in values {
                bytes =
                    bytes.saturating_add((key.len() as u64).saturating_mul(6).saturating_add(4));
                bytes = bytes.saturating_add(json_bound(ctx, child, depth + 1, nodes)?);
                if bytes > MAX_JSON_BYTES as u64 {
                    return Err(invalid("artifact exceeds bounded serialized input size"));
                }
            }
        }
        _ => {}
    }
    if bytes > MAX_JSON_BYTES as u64 {
        return Err(invalid("artifact exceeds bounded serialized input size"));
    }
    Ok(bytes)
}

fn binding(spec: &JobSpec) -> Result<(String, String)> {
    use crate::execute::Flavour;
    let mol = crate::settings::molecule_of(spec)?;
    let flavour =
        crate::execute::flavour_for(&spec.method.method, mol.multiplicity, &mol.occupation()?)?;
    let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &mol)?;
    let functional = crate::execute::select_functional(spec, &mut Vec::new())?;
    let method = if let Some((_, functional)) = functional {
        let prefix = match flavour {
            Flavour::Rhf => "RKS",
            Flavour::Uhf => "UKS",
            Flavour::Rohf => return Err(invalid("ROHF-KS calibration is unsupported")),
        };
        format!("{prefix}-{}", functional.name().to_ascii_uppercase())
    } else if spec.method.method.eq_ignore_ascii_case("MP2") {
        match flavour {
            Flavour::Rhf => "RMP2".into(),
            Flavour::Uhf => "UMP2".into(),
            Flavour::Rohf => return Err(invalid("ROHF-MP2 calibration is unsupported")),
        }
    } else {
        match flavour {
            Flavour::Rhf => "RHF".into(),
            Flavour::Uhf => "UHF".into(),
            Flavour::Rohf => "ROHF".into(),
        }
    };
    Ok((method, basis.name))
}

pub(crate) fn prepare(ctx: &Ctx, spec: &JobSpec) -> Result<Option<Prepared>> {
    if !requested(spec) {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    let stage = ctx.stage("calibration/split");
    let result = prepare_inner(stage.ctx(), spec);
    drop(stage);
    ctx.check_cancelled()?;
    result.map(Some)
}

fn prepare_inner(ctx: &Ctx, spec: &JobSpec) -> Result<Prepared> {
    ctx.check_cancelled()?;
    validate_request(spec)?;
    let input = &spec
        .task
        .split_calibration
        .as_ref()
        .expect("requested")
        .artifact;
    let bound = json_bound(ctx, input, 0, &mut 0)?;
    // Covers growth while serializing one compact text buffer. The original
    // parsed JobSpec is caller-owned, like geometry and other inline controls.
    let input_bytes = (2 * bound).next_multiple_of(1 << 20);
    let _input = ctx.reserve_memory(input_bytes)?;
    let text = serde_json::to_string(input).map_err(|e| invalid(&e.to_string()))?;
    let artifact = Artifact::from_json(ctx, &text)?;
    if artifact.source().engine != env!("CARGO_PKG_VERSION") {
        return Err(invalid("artifact declares a different engine version"));
    }
    let peak_bytes = input_bytes + artifact.replay_workspace_bytes(text.len())? + OUTPUT_BYTES;
    let output = ctx.reserve_memory(OUTPUT_BYTES)?;
    let (method, basis) = binding(spec)?;
    let recorded = artifact.estimate(&Request {
        method: method.clone(),
        basis: basis.clone(),
        quantity: QUANTITY.into(),
        system_class: artifact.plan().system_class.clone(),
        units: ResidualUnits::Hartree,
        coverage: artifact.plan().coverage,
    })?;
    let mut term = recorded.energy_term(TermKind::Method, None)?;
    let model = &artifact.models()[&Calibration::key(&method, &basis)];
    term.calibration.as_mut().expect("recorded").split_artifact = Some(SplitArtifactInfo {
        source_plan_hash: artifact.source_plan_hash().into(),
        training_count: artifact.plan().training.len(),
        calibration_count: artifact.plan().calibration.len(),
        validation_count: model.validation.len(),
        covered_count: model.covered_count,
    });
    term.restrict_calibration(CalibrationStatus::Unverified, vec![
        "explicit caller-supplied same-basis benchmark transfer; geometry, chemical-class membership and single-reference character have not been validated".into(),
        "engine/reference/class labels are declarations, not authentication; held-out validation counts do not certify job coverage or reference accuracy".into(),
    ]);
    ctx.check_cancelled()?;
    Ok(Prepared {
        term,
        peak_bytes,
        _memory: output,
    })
}

pub(crate) fn attach(prepared: Option<&Prepared>, result: &mut CalcResult) {
    if let Some(prepared) = prepared.filter(|_| result.status == Status::Ok) {
        result
            .unc
            .terms
            .retain(|term| term.kind != TermKind::Method);
        result.unc.push(prepared.term.clone());
    }
}

pub(crate) fn current(prepared: &Prepared, result: &CalcResult) -> bool {
    let mut methods = result
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Method);
    methods.next().is_some_and(|term| {
        term == &prepared.term
            && term.minus.to_bits() == prepared.term.minus.to_bits()
            && term.plus.to_bits() == prepared.term.plus.to_bits()
    }) && methods.next().is_none()
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.split_calibration".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
