//! Deterministic sampled recomputation of otherwise reusable cache entries.
use super::CacheKey;
use qemicore_common::schema::{
    cache::{AuditOutcome, CacheAudit},
    job::JobSpec,
    result::{CalcResult, Status},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;
use std::time::Instant;

mod snapshot;

// Two maximum-sized exact-field buffers plus the small streamed snapshots.
// Cached and fresh result owners are funded separately by the native replay adapter.
pub(crate) const REPLAY_WORKSPACE_BYTES: u64 = 2 * (64 << 20) + (1 << 20);

/// Exact native replay comparison with the same exhaustive projection as audit.
/// Both result owners must remain separately funded by the caller.
pub(crate) fn matches_recomputed(
    ctx: &Ctx,
    cached: &CalcResult,
    fresh: &CalcResult,
) -> Result<bool> {
    if fresh.status == Status::Fail || fresh.error.is_some() {
        return Ok(false);
    }
    let _memory = Reservation::new(ctx, REPLAY_WORKSPACE_BYTES)?;
    let a = snapshot::of(ctx, cached)?;
    let b = snapshot::of(ctx, fresh)?;
    Ok(snapshot::differences(ctx, cached, fresh, &a, &b)?.is_empty())
}

/// What the exhaustive projection found between a recorded result and its
/// replay: the same per-field canonical-byte comparison as the audit, kept
/// instead of reduced to a verdict.
pub(crate) struct Comparison {
    /// How many typed top-level fields were compared.
    pub(crate) compared_fields: usize,
    /// Digest of the recorded result's projection.
    pub(crate) recorded_digest: String,
    /// Digest of the replayed result's projection.
    pub(crate) replayed_digest: String,
    /// Top-level JSON pointers whose canonical bytes differ.
    pub(crate) differing_fields: Vec<String>,
}

/// The audit's comparison for `qemicore replay`, which reports where two
/// results differ and so needs the pointers and digests, not only whether
/// there are any. A failed replay is compared like any other result: a
/// recorded failure that fails again the same way is a faithful replay.
pub(crate) fn compare(
    ctx: &Ctx,
    recorded: &CalcResult,
    replayed: &CalcResult,
) -> Result<Comparison> {
    let _memory = Reservation::new(ctx, REPLAY_WORKSPACE_BYTES)?;
    let a = snapshot::of(ctx, recorded)?;
    let b = snapshot::of(ctx, replayed)?;
    Ok(Comparison {
        compared_fields: a.fields.len(),
        recorded_digest: a.digest.to_hex().to_string(),
        replayed_digest: b.digest.to_hex().to_string(),
        differing_fields: snapshot::differences(ctx, recorded, replayed, &a, &b)?,
    })
}

/// Machine-readable native audit scope and controls.
#[must_use]
pub fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "method": METHOD, "flags": ["--verify-cache", "--verify-cache-every"],
        "requires_store": true, "sample_every_range": [1, 1_000_000],
        "sampling": "deterministic distinct-key buckets", "external_runtime": false,
        "preserves_audited_entries": true, "mismatch_code": "NUMERIC",
        "mismatch_exit_code": 20, "model": MODEL,
    })
}

/// Version of the sampling, projection and finite-number comparison convention.
pub const METHOD: &str = "native-cache-scientific-json-bits/1";
const MODEL: &str = "Deterministic key sampling and native recomputation, not a physical-accuracy certificate. Every typed top-level result field is compared, including nested scientific data, warnings, budgets and provenance. Only wall time, cache-hit flag, caller intent/experiment and this invocation's audit record are excluded. Canonical typed JSON preserves finite f64 bits, including signed zero; null/unavailable values do not preserve arbitrary NaN payload bits. Differing fields are top-level JSON pointers. Audited hits leave the stored entry intact, including on mismatch or failed recomputation. Recorded native engine/version, strong/fp64 tier and exact memory ceiling must agree before reuse; this is not a source/toolchain/architecture attestation. Repeated keys select the same bucket; the sample is over keys, not an independent random draw on each hit.";

/// Native deterministic audit selection. The default audits every reusable key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verification {
    every: u64,
}

impl Default for Verification {
    fn default() -> Self {
        Self { every: 1 }
    }
}

impl Verification {
    /// Select approximately one in `every` distinct cache keys, reproducibly.
    ///
    /// # Errors
    /// Refuses zero or values above one million.
    pub fn every(every: u64) -> Result<Self> {
        if !(1..=1_000_000).contains(&every) {
            return Err(QError::InvalidInput {
                field: "cache.verification.every".into(),
                message: "requires an integer from 1 through 1000000".into(),
            });
        }
        Ok(Self { every })
    }

    /// Selection denominator; one means every reusable entry.
    #[must_use]
    pub fn sample_every(self) -> u64 {
        self.every
    }

    /// Stable selection, independent of thread count, timing and visit order.
    #[must_use]
    pub fn selects(self, key: &CacheKey) -> bool {
        let mut hash = blake3::Hasher::new();
        hash.update(b"qemicore/cache-sample/1\0");
        for text in [&key.spec_hash, &key.engine_version] {
            hash.update(&(text.len() as u64).to_le_bytes());
            hash.update(text.as_bytes());
        }
        let bytes = hash.finalize();
        let mut bucket = [0; 8];
        bucket.copy_from_slice(&bytes.as_bytes()[..8]);
        u64::from_le_bytes(bucket).is_multiple_of(self.every)
    }
}

pub(super) fn compatible(ctx: &Ctx, spec: &JobSpec, hit: &CalcResult, key: &CacheKey) -> bool {
    let engine = if crate::answers::requested(spec).is_some() {
        crate::answers::ENGINE
    } else if crate::lattice_model::requested(spec).is_some() {
        crate::lattice_model::ENGINE
    } else if crate::interaction::requested(spec) {
        "native-md/shared-interaction"
    } else if crate::periodic::density::requested(spec) {
        crate::periodic::density::ENGINE
    } else if crate::periodic::plane_wave::requested(spec) {
        crate::periodic::plane_wave::ENGINE
    } else if crate::periodic::gaussian::requested(spec) {
        crate::periodic::gaussian::ENGINE
    } else if crate::periodic::requested(spec) {
        "native-ewald"
    } else if crate::x2c::requested(spec) {
        "native-md/x2c-1e"
    } else if crate::ecp::requested(spec) {
        crate::ecp::engine(spec)
    } else {
        "native-md"
    };
    hit.error.is_none()
        && hit.status != Status::Fail
        // RunInfo carries ContentHash::short(), not the full storage key.
        && key.spec_hash.get(..8) == Some(hit.run.id.as_str())
        && hit.run.version == key.engine_version
        && hit.run.numerical_convention.as_deref() == Some(crate::execute::NUMERICAL_CONVENTION)
        && hit.run.engine == engine
        && hit.run.determinism == "strong/fp64"
        && ctx.tier() == qemicore_common::ctx::DeterminismTier::Strong
        && hit.run.memory_limit_bytes == ctx.memory().limit()
}

fn report(policy: Verification, outcome: AuditOutcome) -> CacheAudit {
    CacheAudit {
        method: METHOD.into(),
        sample_every: policy.every,
        outcome,
        compared_fields: 0,
        cached_digest: None,
        recomputed_digest: None,
        differing_fields: Vec::new(),
        model: MODEL.into(),
    }
}

pub(super) fn unreused(policy: Verification) -> CacheAudit {
    report(policy, AuditOutcome::NotReused)
}

pub(super) fn not_selected(policy: Verification) -> CacheAudit {
    report(policy, AuditOutcome::NotSelected)
}

/// Audit the already evaluated native winner, without executing another family.
/// The caller retains both result owners and never records an audited entry.
pub(super) fn inspect_recomputed(
    ctx: &Ctx,
    spec: &JobSpec,
    hit: &CalcResult,
    fresh: CalcResult,
    policy: Verification,
    started: Instant,
) -> Result<CalcResult> {
    let _memory = Reservation::new(ctx, REPLAY_WORKSPACE_BYTES)?;
    let _stage = ctx.stage("cache/verify");
    let cached = snapshot::of(ctx, hit)?;
    finish_recomputed(ctx, spec, hit, fresh, policy, started, &cached)
}

pub(super) fn inspect_hit(
    ctx: &Ctx,
    spec: &JobSpec,
    key: &CacheKey,
    mut hit: CalcResult,
    policy: Verification,
    started: Instant,
) -> Result<CalcResult> {
    if !policy.selects(key) {
        hit.run.cached = true;
        hit.run.intent.clone_from(&spec.task.intent);
        hit.run.experiment.clone_from(&spec.task.experiment);
        hit.run.wall_seconds = started.elapsed().as_secs_f64();
        hit.cache_audit = Some(report(policy, AuditOutcome::NotSelected));
        return Ok(hit);
    }
    let cached = snapshot::of(ctx, &hit)?;
    // Retained cached document plus fresh result/serialization overhead. Hashing
    // streams; exact comparisons hold only two bounded field byte buffers.
    let bytes = cached.bytes.saturating_mul(64).saturating_add(16 * 1024);
    ctx.memory().check(bytes)?;
    let memory = Reservation::new(ctx, bytes)?;
    let _stage = ctx.stage("cache/verify");
    // Keep the original numerical scope, so audit instrumentation does not
    // change otherwise identical warning/provenance stage names.
    let fresh = crate::execute::recompute_cached(ctx, spec, &memory).unwrap_or_else(|error| {
        CalcResult::failed(
            crate::run_info(ctx, &hit.run.id, 0.0),
            hit.formula.clone(),
            error,
        )
    });
    finish_recomputed(ctx, spec, &hit, fresh, policy, started, &cached)
}

fn finish_recomputed(
    ctx: &Ctx,
    spec: &JobSpec,
    hit: &CalcResult,
    mut fresh: CalcResult,
    policy: Verification,
    started: Instant,
    cached: &snapshot::Snapshot,
) -> Result<CalcResult> {
    let mut audit = report(policy, AuditOutcome::RecomputeFailed);
    audit.cached_digest = Some(cached.digest.to_hex().to_string());
    if fresh.status != Status::Fail && fresh.error.is_none() {
        let computed = snapshot::of(ctx, &fresh)?;
        audit.compared_fields = cached.fields.len();
        audit.recomputed_digest = Some(computed.digest.to_hex().to_string());
        audit.differing_fields = snapshot::differences(ctx, hit, &fresh, cached, &computed)?;
        audit.outcome = if audit.differing_fields.is_empty() {
            AuditOutcome::Matched
        } else {
            AuditOutcome::Mismatch
        };
        if audit.outcome == AuditOutcome::Mismatch {
            fresh.status = Status::Fail;
            fresh.error = Some(QError::Numeric {
                operation: "cache/verify".into(),
                message: format!(
                    "cached scientific fields differ from native recomputation: {}; stored entry left intact",
                    audit.differing_fields.join(", ")
                ),
            });
            fresh.remediation = crate::remediation::suggest(&fresh, spec);
        }
    }
    fresh.run.cached = false;
    fresh.run.wall_seconds = started.elapsed().as_secs_f64();
    fresh.cache_audit = Some(audit);
    Ok(fresh)
}
