//! Borrowed candidate-payload projection and exact final family decorations.
use super::invalid;
use qemicore_common::{
    Result,
    error::{Severity, Warning},
    schema::{
        interaction::InteractionInfo,
        interaction_family::report::{Outcome, Selection},
        result::{CalcResult, FactorizationInfo},
    },
};

const WARNING: &str = "INTERACTION_FAMILY_UNMET";
const STAGE: &str = "interaction/family";

fn warning(outcome: Outcome) -> Option<Warning> {
    let message = match outcome {
        Outcome::Met => return None,
        Outcome::UnmetAllowance => {
            "No costable declared interaction candidate met the provider-replacement allowance. The retained result uses the costable candidate with the smallest native bound; logical-cost selection was unsuccessful, not an accuracy certificate."
        }
        Outcome::NoCostableEncoding => {
            "No declared interaction candidate supplied a costable encoding. The retained result uses the smallest native provider bound and has no selected encoding; provider-allowance satisfaction does not imply successful cost selection."
        }
    };
    Some(Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: STAGE.into(),
        message: message.into(),
    })
}

pub(super) fn history(value: &CalcResult) -> Option<&Selection> {
    value
        .factorization
        .as_ref()?
        .interaction
        .as_ref()?
        .family
        .as_ref()
}

/// Validate every reserved decoration before excluding exactly its final entry.
/// The remaining complete ordered warnings are included in the payload digest.
pub(super) fn warnings(value: &CalcResult) -> Result<&[Warning]> {
    let expected = history(value).and_then(|s| warning(s.outcome));
    let rows = value.warnings.as_slice();
    let rows = if let Some(expected) = expected {
        let Some((last, prefix)) = rows.split_last() else {
            return Err(invalid("missing family outcome warning"));
        };
        if last != &expected {
            return Err(invalid("altered family outcome warning"));
        }
        prefix
    } else {
        rows
    };
    if rows.iter().any(|w| w.code == WARNING) {
        return Err(invalid("unexpected or duplicate family outcome warning"));
    }
    Ok(rows)
}

pub(super) fn attach(value: &mut CalcResult, selection: Selection) -> Result<()> {
    warnings(value)?;
    let source = value
        .factorization
        .as_mut()
        .and_then(|f| f.interaction.as_mut())
        .ok_or_else(|| invalid("missing winning provider record"))?;
    if source.family.is_some() {
        return Err(invalid("family result already decorated"));
    }
    if let Some(warning) = warning(selection.outcome) {
        value.warnings.push(warning);
    }
    source.family = Some(selection);
    Ok(())
}

pub(super) fn factorization(value: Option<&FactorizationInfo>) -> impl serde::Serialize + '_ {
    value.map(|value| {
        let FactorizationInfo {
            interaction,
            rank,
            pairs,
            residual,
            compression,
        } = value;
        (
            interaction.as_ref().map(source),
            rank,
            pairs,
            residual,
            compression,
        )
    })
}

fn source(value: &InteractionInfo) -> impl serde::Serialize + '_ {
    // Exhaustive: each future source field needs an explicit binding decision.
    let InteractionInfo {
        family: _,
        convention,
        request,
        basis_hash,
        retained_hash,
        source_rank,
        source_residual_trace,
        spectral_eigenvectors,
        thc,
        selection,
        resource,
        properties,
        limitations,
    } = value;
    (
        convention,
        request,
        basis_hash,
        retained_hash,
        source_rank,
        source_residual_trace,
        spectral_eigenvectors,
        thc,
        selection,
        resource,
        properties,
        limitations,
    )
}
