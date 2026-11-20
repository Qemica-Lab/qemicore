//! The decision record at a trait-call boundary.
//!
//! Four adaptive steps sit behind traits a model may implement:
//! `InitialGuessProvider` (`qemicore_scf::guess::provider`),
//! `ActiveSpaceSelector` (`qemicore_corr::active::selector`),
//! `OverlapEstimator` (`qemicore_stateprep::overlap::estimator`) and
//! `WorkflowPlanner` (`qemicore_workflow::planner`). Each has a deterministic
//! default, and each crate's `recorded` function runs a provider through
//! [`decide`] here, which is the one place the never-worse rule is
//! applied:
//!
//! 1. The default runs alone when the provider *is* the default — the path
//!    every job takes today — and the record says [`Outcome::Default`].
//! 2. Otherwise the provider proposes. An error is
//!    [`Outcome::ProviderError`] and the default runs; a cancellation is the
//!    caller's and propagates.
//! 3. The proposal is judged by the site's [`Judge`], with the default's
//!    decision beside it when the site compares ([`Compare::Always`]). A
//!    refusal is [`Outcome::Refused`] with the reason, and the default's
//!    decision is used.
//! 4. An accepted proposal is [`Outcome::Accepted`] and is used; the record
//!    keeps the deterministic decision it overrode.
//!
//! A learned or external provider without a model card is refused before it
//! runs: the card is the condition of being inspectable, and an
//! uninspectable decision is not one this engine takes.
//!
//! The record holds a *summary* of each decision — a hash and a few scalars
//! for a density matrix, the orbital indices for an active space — not the
//! decision itself, so it stays small enough to keep for every call.
//!
//! # What is not here
//!
//! - **A sink.** [`decide`] returns the record beside the decision; the
//!   caller keeps it. A job that names providers (`task.providers`) carries
//!   every record its run took in the result's `decisions` block, and a
//!   quantum `prepare` request in its own (`qemicore_workflow::providers`).
//! - **A convergence-monitored fallback.** The never-worse rule for
//!   an SCF guess is ultimately "the SCF it starts converges, to the right
//!   solution"; the boundary checks what can be checked before the SCF runs,
//!   and the rerun from the default on non-convergence is the driver's
//!   (`qemicore_scf::guess::guided`).
//! - **No isolation of provider memory.** A provider draws on the caller's
//!   budget, as [`crate::ctx::Ctx::child`] does.

use serde::{Deserialize, Serialize};
/// The summary type of a record, re-exported so an implementing crate needs
/// no JSON dependency of its own to write one.
pub use serde_json::{Value, json};

use super::model_card::ModelCardRef;
use crate::ctx::Ctx;
use crate::hash::{ContentHash, HASH_VERSION, canonical_f64};
use crate::{QError, Result};

/// Schema of a [`DecisionRecord`].
pub const DECISION_SCHEMA: &str = "qemicore.decision/1";

/// Longest provider identifier accepted, in bytes.
pub const MAX_ID_BYTES: usize = 256;

/// Which adaptive step a decision was taken at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DecisionSite {
    /// The SCF's starting density.
    InitialGuess,
    /// The orbitals of an active space.
    ActiveSpace,
    /// What a job will run.
    WorkflowPlan,
    /// What a trial state's overlap with the ground state is known to be.
    Overlap,
}

impl DecisionSite {
    /// Stable spelling, used as the input-hash domain.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::InitialGuess => "initial_guess",
            Self::ActiveSpace => "active_space",
            Self::WorkflowPlan => "workflow_plan",
            Self::Overlap => "overlap",
        }
    }
}

/// What kind of thing produced a decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// A fixed algorithm with no fitted parameters.
    Deterministic,
    /// A model fitted to data, described by a model card.
    Learned,
    /// Code outside this build — a Python implementation, an agent.
    External,
}

/// Who decided. Fixed for the lifetime of a provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProviderIdentity {
    /// Stable identifier, e.g. `qemicore.scf.guess.sad`.
    pub id: String,
    /// Version of the implementation; the engine version for built-ins.
    pub version: String,
    /// Deterministic, learned or external.
    pub kind: ProviderKind,
    /// The model card, required for a learned or external provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_card: Option<ModelCardRef>,
}

impl ProviderIdentity {
    /// A built-in deterministic provider at this engine version.
    #[must_use]
    pub fn deterministic(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            kind: ProviderKind::Deterministic,
            model_card: None,
        }
    }
}

/// How a decision came to be the one used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    /// The provider was the deterministic default; nothing was compared.
    Default,
    /// The proposal passed the never-worse check and was used.
    Accepted,
    /// The proposal failed the never-worse check; the default was used.
    Refused {
        /// Why, in one sentence.
        reason: String,
    },
    /// The provider failed; the default was used.
    ProviderError {
        /// The error's stable code, e.g. `NUMERIC`.
        code: String,
        /// Its message.
        message: String,
    },
}

/// One decision at a trait boundary, with what it was compared to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DecisionRecord {
    /// [`DECISION_SCHEMA`].
    pub schema: String,
    /// Which step.
    pub site: DecisionSite,
    /// Who was asked.
    pub provider: ProviderIdentity,
    /// The deterministic default it answers to.
    pub default_provider: String,
    /// blake3 over the inputs the provider saw, under [`InputHash`]'s rules.
    pub input_hash: String,
    /// Summary of the decision used.
    pub decision: Value,
    /// Summary of the proposal, when it was refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal: Option<Value>,
    /// Summary of the deterministic decision an accepted proposal overrode,
    /// when the site computed it for comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deterministic: Option<Value>,
    /// How the decision used came to be the one used.
    pub outcome: Outcome,
}

/// A decision and its record, constructible only by [`decide`].
#[derive(Debug, Clone)]
pub struct Recorded<T> {
    value: T,
    record: DecisionRecord,
}

impl<T> Recorded<T> {
    /// The decision used.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// The record of how it was reached.
    pub fn record(&self) -> &DecisionRecord {
        &self.record
    }

    /// Both, by value.
    pub fn into_parts(self) -> (T, DecisionRecord) {
        (self.value, self.record)
    }
}

/// A never-worse verdict on a proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The proposal may be used.
    Accept,
    /// It may not, for this reason.
    Refuse(String),
}

/// Whether the default runs before the proposal is judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    /// Always: the check compares the two, and the record keeps the default.
    /// For a site whose default is cheap beside what follows it.
    Always,
    /// Only on fallback: the check reads the proposal and the inputs alone.
    /// For a site whose default is the cost a provider exists to avoid.
    OnFallback,
}

/// The site-specific half of the boundary: how a proposal is judged and how
/// a decision is summarised for the record.
pub trait Judge<T> {
    /// Whether the default runs before judging.
    fn compare(&self) -> Compare {
        Compare::Always
    }

    /// Judge a proposal. `deterministic` is the default's decision under
    /// [`Compare::Always`] and `None` under [`Compare::OnFallback`].
    ///
    /// # Errors
    /// A check that cannot be completed. A cancellation propagates; any
    /// other error refuses the proposal with the error as the reason.
    fn never_worse(&self, proposal: &T, deterministic: Option<&T>) -> Result<Verdict>;

    /// A small summary of a decision for the record.
    fn summary(&self, value: &T) -> Value;
}

/// The fixed half of the boundary: where, who, and over what.
#[derive(Debug, Clone, Copy)]
pub struct Boundary<'a> {
    /// The step.
    pub site: DecisionSite,
    /// The provider asked.
    pub provider: &'a ProviderIdentity,
    /// The deterministic default it falls back on.
    pub default: &'a ProviderIdentity,
    /// The inputs' hash.
    pub input_hash: ContentHash,
}

/// Run a provider under the never-worse rule; see the module documentation.
///
/// # Errors
/// A cancellation, from the provider, the check or the default; the default's
/// own failure when the default runs; [`QError::InvalidInput`] for a default
/// that is not deterministic or an identity with an empty or oversized id.
pub fn decide<T>(
    ctx: &Ctx,
    boundary: &Boundary<'_>,
    judge: &dyn Judge<T>,
    propose: impl FnOnce(&Ctx) -> Result<T>,
    deterministic: impl FnOnce(&Ctx) -> Result<T>,
) -> Result<Recorded<T>> {
    ctx.check_cancelled()?;
    let default = boundary.default;
    if default.kind != ProviderKind::Deterministic {
        return Err(invalid("the fallback of a decision must be deterministic"));
    }
    validate(boundary.provider)?;
    validate(default)?;
    let make = |decision: Value, outcome| DecisionRecord {
        schema: DECISION_SCHEMA.to_owned(),
        site: boundary.site,
        provider: boundary.provider.clone(),
        default_provider: default.id.clone(),
        input_hash: boundary.input_hash.to_hex(),
        decision,
        proposal: None,
        deterministic: None,
        outcome,
    };
    let fallback = ctx.child(&format!("decision/{}", boundary.site.name()));
    if boundary.provider == default {
        let value = deterministic(&fallback)?;
        let record = make(judge.summary(&value), Outcome::Default);
        return Ok(Recorded { value, record });
    }
    if boundary.provider.kind != ProviderKind::Deterministic
        && boundary.provider.model_card.is_none()
    {
        let value = deterministic(&fallback)?;
        let reason = "a learned or external provider without a model card is not consulted";
        let record = make(
            judge.summary(&value),
            Outcome::Refused {
                reason: reason.to_owned(),
            },
        );
        return Ok(Recorded { value, record });
    }
    let proposal = match propose(&ctx.child(&format!("provider/{}", boundary.site.name()))) {
        Ok(proposal) => proposal,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => {
            ctx.check_cancelled()?;
            let value = deterministic(&fallback)?;
            let record = make(
                judge.summary(&value),
                Outcome::ProviderError {
                    code: error.code().to_owned(),
                    message: error.to_string(),
                },
            );
            return Ok(Recorded { value, record });
        }
    };
    ctx.check_cancelled()?;
    let (compared, deferred) = match judge.compare() {
        Compare::Always => (Some(deterministic(&fallback)?), None),
        Compare::OnFallback => (None, Some(deterministic)),
    };
    let verdict = match judge.never_worse(&proposal, compared.as_ref()) {
        Ok(verdict) => verdict,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => Verdict::Refuse(format!(
            "the never-worse check could not be completed: {}: {error}",
            error.code()
        )),
    };
    match verdict {
        Verdict::Accept => {
            let mut record = make(judge.summary(&proposal), Outcome::Accepted);
            record.deterministic = compared.as_ref().map(|d| judge.summary(d));
            Ok(Recorded {
                value: proposal,
                record,
            })
        }
        Verdict::Refuse(reason) => {
            let value = match (compared, deferred) {
                (Some(value), _) => value,
                (None, Some(deterministic)) => deterministic(&fallback)?,
                (None, None) => {
                    return Err(QError::Internal {
                        location: "provenance::record::decide".into(),
                        message: "no deterministic decision to fall back on".into(),
                    });
                }
            };
            let mut record = make(judge.summary(&value), Outcome::Refused { reason });
            record.proposal = Some(judge.summary(&proposal));
            Ok(Recorded { value, record })
        }
    }
}

/// An input hash built field by field, for inputs that are not documents.
///
/// [`crate::hash::content_hash`] walks a serialised document, which suits a
/// job spec and is far too slow for a density matrix. This feeds the hasher
/// directly, under the same rules: every field tagged with its type, every
/// float through [`canonical_f64`], the domain and [`HASH_VERSION`] first.
#[derive(Debug, Clone)]
pub struct InputHash {
    hasher: blake3::Hasher,
}

impl InputHash {
    /// A hash over the inputs of one decision site.
    #[must_use]
    pub fn new(site: DecisionSite) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(HASH_VERSION.as_bytes());
        hasher.update(b"\0decision-input/1\0");
        hasher.update(site.name().as_bytes());
        hasher.update(b"\0");
        Self { hasher }
    }

    /// A text field.
    #[must_use]
    pub fn text(mut self, value: &str) -> Self {
        self.hasher.update(b"s");
        self.hasher.update(&(value.len() as u64).to_le_bytes());
        self.hasher.update(value.as_bytes());
        self
    }

    /// A count.
    #[must_use]
    pub fn count(mut self, value: usize) -> Self {
        self.hasher.update(b"u");
        self.hasher.update(&(value as u64).to_le_bytes());
        self
    }

    /// A float array, in order.
    #[must_use]
    pub fn floats(mut self, values: &[f64]) -> Self {
        self.hasher.update(b"f");
        self.hasher.update(&(values.len() as u64).to_le_bytes());
        for &value in values {
            self.hasher.update(&canonical_f64(value));
        }
        self
    }

    /// A serialisable document, through [`crate::hash::content_hash`].
    ///
    /// # Errors
    /// As [`crate::hash::content_hash`].
    pub fn document<D: Serialize>(mut self, value: &D, schema: &str) -> Result<Self> {
        let hash = crate::hash::content_hash(value, schema)?;
        self.hasher.update(b"d");
        self.hasher.update(hash.to_hex().as_bytes());
        Ok(self)
    }

    /// The hash.
    #[must_use]
    pub fn finish(&self) -> ContentHash {
        ContentHash::from_bytes(*self.hasher.finalize().as_bytes())
    }
}

fn validate(identity: &ProviderIdentity) -> Result<()> {
    let short = |text: &str| !text.trim().is_empty() && text.len() <= MAX_ID_BYTES;
    if short(&identity.id) && short(&identity.version) {
        Ok(())
    } else {
        Err(invalid(
            "a provider id and version must be short and non-empty",
        ))
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "decision".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
