//! Content-addressed result store and cache.
//!
//! Campaign-wide memoization: a calculation that has already been done is
//! looked up instead of repeated. In a 10⁴-job sweep over conformers or
//! substituent patterns, duplicate specifications are the rule rather than the
//! exception, so deduplication alone is a large throughput win — and it is one
//! the one-process-per-job incumbents structurally cannot match, because they
//! have nothing that identifies a calculation independently of its file name.
//!
//! # Why this is nearly free, and where it is not
//!
//! The provenance layer already content-hashes the resolved specification to
//! produce the run id. Keying results by that hash is an index and a
//! lookup-before-execute, which really is almost nothing. What was *not* free is
//! the queryable-results half — "every ωB97M-V energy in this campaign
//! with error below 1 kcal/mol" needs the error terms as columns, and they live
//! inside the payload. That half is [`crate::query`], and it cost a schema
//! expansion and this container's first migration; every write here now carries
//! the derived columns and the terms as rows beside the payload they came from.
//!
//! # Three rules a cache has to obey, and they are not obvious
//!
//! **1. The key is the *resolved* spec, never the submitted one.** A sparse
//! document and the same document with a setting spelled out at its compiled
//! default are one calculation, and a cache that disagreed would miss on every
//! such pair while its hits correlated with no run id. The container had exactly
//! this bug; see [`crate::container::sqlite`].
//!
//! **2. The engine version is part of the key.** A result computed by a build
//! whose numerics have since changed must not be served to a later one. This
//! invalidates the whole cache on every release, which is expensive and correct:
//! a cache that serves stale numbers after a kernel changes is worse than no
//! cache, because the wrong answer arrives instantly and with provenance.
//! Numerical-convention provenance is checked as well: within-release changes
//! invalidate older documents even when the package version and key agree.
//! Legacy documents remain readable; missing/unknown conventions are misses.
//!
//! **3. A cache hit must be distinguishable from a fresh run.** [`RunInfo::cached`](qemicore_common::schema::result::RunInfo::cached)
//! says so on the returned document. Without it a user cannot tell whether a
//! number was recomputed, which is precisely the question anyone debugging a
//! campaign asks first.
//!
//! # The store is an index, never the only home
//!
//! The design is explicit, and it is a durability argument: result files remain the
//! record, and the store points at them. A store that were the sole copy would
//! make a corrupted SQLite file a lost campaign. It is also **entirely
//! optional** — every path in this workspace runs correctly with none
//! configured, which is why [`execute_cached`] takes an `Option`.
//!
//! # Why this lives in `workflow` rather than in a crate
//!
//! `store` starts as a module here and is to be extracted when
//! its API stabilizes. There is a harder constraint underneath: computing the
//! cache key requires [`crate::settings::resolve`], which reads compiled
//! defaults out of `qemicore-scf` and `qemicore-dft`. A store crate at
//! a dependency-light rank could not name those, so **the trait takes an
//! already-computed key and never a `JobSpec`**. That shape survives extraction
//! and is designed for now rather than discovered later.

use crate::container::sqlite as container;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;

pub mod audit;
pub use audit::Verification;

#[cfg(test)]
mod atomic;
#[cfg(test)]
mod bounded;

/// What must match for a stored result to be reusable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    /// Content hash of the **resolved** specification.
    pub spec_hash: String,
    /// Engine version that produced the result.
    pub engine_version: String,
}

impl CacheKey {
    /// The key for a specification, as this build would run it.
    ///
    /// Resolution happens here rather than in the caller, so there is one place
    /// that can get rule 1 wrong and it is covered by a test.
    ///
    /// Under installed providers built from weight files
    /// ([`crate::providers::Named::with_weights_hash`]) the key also folds
    /// their weights' hashes in: a job names a local provider by its version,
    /// and two files of one version are two calculations. The folded key
    /// keeps the run id as its first eight hex digits (the freshness guard
    /// reads it there); the rest is the hash of the plain key and the
    /// weights. Without such a provider the key is the plain one.
    ///
    /// # Errors
    /// Propagates failure from settings resolution or from hashing.
    pub fn of(spec: &JobSpec) -> Result<Self> {
        let plain = crate::settings::canonical_spec(spec)?
            .content_hash()?
            .to_string();
        let salt = crate::providers::cache_salt();
        let spec_hash = if salt.is_empty() {
            plain
        } else {
            let folded = qemicore_common::hash::content_hash(
                &serde_json::json!({"spec_hash": plain, "weights": salt}),
                WEIGHTS_KEY_SCHEMA,
            )?
            .to_hex();
            format!(
                "{}{}",
                plain.get(..8).unwrap_or_default(),
                folded.get(8..).unwrap_or_default()
            )
        };
        Ok(Self {
            spec_hash,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
        })
    }
}

/// Schema of a cache key folded with provider weights.
pub const WEIGHTS_KEY_SCHEMA: &str = "qemicore.cache-key.weights/1";

/// A content-addressed store of finished calculations.
///
/// Takes a [`CacheKey`], never a `JobSpec` — see the module docs for why that
/// constraint is permanent rather than a convenience.
pub trait ResultStore {
    /// A previously recorded result for this key, if there is one.
    ///
    /// # Errors
    /// Returns an error only when the store itself is unusable. A miss is
    /// `Ok(None)`: a cache that failed a job because it could not find
    /// something would be worse than no cache.
    fn lookup(&self, key: &CacheKey) -> Result<Option<CalcResult>>;

    /// Read at most `max_payload_bytes` serialized UTF-8 bytes before allocating
    /// the owned payload or deserializing it. Oversized entries are cache misses.
    /// The caller separately admits decoded-result storage and validates contents.
    ///
    /// Backends must opt in to this stronger contract. The default is a miss,
    /// never a fall-through to potentially unbounded [`Self::lookup`].
    ///
    /// # Errors
    /// Implementations may propagate storage, invalid-limit and in-limit parse
    /// failures. They must not mutate stored entries on oversize or error.
    fn lookup_bounded(
        &self,
        _key: &CacheKey,
        _max_payload_bytes: u64,
    ) -> Result<Option<CalcResult>> {
        Ok(None)
    }

    /// Record a finished result, replacing any earlier one for the key.
    ///
    /// `of_record` is the path of the result file when the caller wrote one, so
    /// the store stays an index over files rather than their only home.
    ///
    /// # Errors
    /// Returns an error when the write fails.
    fn record(
        &mut self,
        key: &CacheKey,
        result: &CalcResult,
        of_record: Option<&Path>,
    ) -> Result<()>;

    /// Keep the resolved specification beside the result recorded under
    /// `key`, so a reader of the store (the flywheel) has the job's geometry;
    /// a backend that keeps none does nothing.
    ///
    /// # Errors
    /// Returns an error when the write fails.
    fn record_spec(&mut self, _key: &CacheKey, _spec: &JobSpec) -> Result<()> {
        Ok(())
    }

    /// Backend name, for the provenance record.
    fn backend(&self) -> &'static str;
}

/// The SQLite-backed store, in the same file as the campaign container.
///
/// The design asks for exactly this — "same file, same schema, so a campaign's
/// inputs, queue, and results live together" — so a campaign database is also
/// its own cache with no second file to keep in step.
pub struct SqliteStore {
    connection: Connection,
}

impl std::fmt::Debug for SqliteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteStore").finish_non_exhaustive()
    }
}

impl SqliteStore {
    /// Open or create a store at `path`.
    ///
    /// # Errors
    /// Returns [`QError::Io`] if the file cannot be opened, and
    /// [`QError::InvalidInput`] if it belongs to another application.
    pub fn open(path: &Path) -> Result<Self> {
        // Routed through the container so the application-id and schema-version
        // guards apply to a store file too. A store opened straight from
        // `Connection::open` would happily write its table into someone else's
        // database.
        // Keep that exact handle, including its foreign-key and journal
        // settings, rather than reopening an unchecked file by pathname.
        Ok(Self {
            connection: container::Campaign::open(path)?.into_connection(),
        })
    }

    /// An in-memory store, for tests.
    ///
    /// # Errors
    /// Returns [`QError::Io`] if SQLite refuses an in-memory database.
    pub fn in_memory() -> Result<Self> {
        Ok(Self {
            connection: container::Campaign::in_memory()?.into_connection(),
        })
    }

    /// How many results are stored.
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error.
    pub fn len(&self) -> Result<usize> {
        let n: i64 = self
            .connection
            .query_row("SELECT COUNT(*) FROM cached_result", [], |row| row.get(0))
            .map_err(|e| QError::Io {
                path: "store".into(),
                message: format!("count: {e}"),
            })?;
        Ok(usize::try_from(n).unwrap_or(0))
    }

    /// Is the store empty?
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// The store's own connection, for a document kept in the same file
    /// beside the results ([`crate::graph::store`]).
    pub(crate) fn connection(&self) -> &Connection {
        &self.connection
    }
}

impl ResultStore for SqliteStore {
    fn lookup_bounded(&self, key: &CacheKey, max_payload_bytes: u64) -> Result<Option<CalcResult>> {
        let limit = i64::try_from(max_payload_bytes)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| QError::InvalidInput {
                field: "store.max_payload_bytes".into(),
                message: "positive serialized-byte ceiling fitting SQLite INTEGER required".into(),
            })?;
        // One read snapshot: no separate length/read race. CAST measures UTF-8
        // bytes (including embedded NUL), not Unicode scalar-value characters.
        let payload: Option<Option<String>> = self
            .connection
            .query_row(
                "SELECT CASE WHEN length(CAST(payload AS BLOB)) <= ?3 THEN payload ELSE NULL END
             FROM cached_result WHERE spec_hash = ?1 AND engine_version = ?2",
                params![key.spec_hash, key.engine_version, limit],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| QError::Io {
                path: "store".into(),
                message: format!("bounded lookup: {e}"),
            })?;
        payload
            .flatten()
            .map(|text| CalcResult::from_json(&text))
            .transpose()
    }

    fn lookup(&self, key: &CacheKey) -> Result<Option<CalcResult>> {
        let payload: Option<String> = self
            .connection
            .query_row(
                "SELECT payload FROM cached_result
                 WHERE spec_hash = ?1 AND engine_version = ?2",
                params![key.spec_hash, key.engine_version],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| QError::Io {
                path: "store".into(),
                message: format!("lookup: {e}"),
            })?;
        payload.map(|text| CalcResult::from_json(&text)).transpose()
    }

    fn record(
        &mut self,
        key: &CacheKey,
        result: &CalcResult,
        of_record: Option<&Path>,
    ) -> Result<()> {
        // A failed calculation is not cached. Failures are frequently transient
        // — a memory ceiling, a cancelled run — and serving one from a cache
        // would make a fixed environment look permanently broken. A refusal that
        // is genuinely deterministic costs one cheap re-derivation to rediscover.
        if result.status == qemicore_common::schema::result::Status::Fail {
            return Ok(());
        }
        let payload = result.to_json()?;
        // The derived columns of the queryable half travel with the payload
        // they come from, on one statement, so a row cannot carry an index of a
        // different result than the one it stores.
        let mut parameters: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::from(key.spec_hash.clone()),
            rusqlite::types::Value::from(key.engine_version.clone()),
            rusqlite::types::Value::from(container::outcome(result).to_owned()),
            rusqlite::types::Value::from(result.energy.total),
            rusqlite::types::Value::from(payload),
            of_record.map_or(rusqlite::types::Value::Null, |p| {
                rusqlite::types::Value::from(p.display().to_string())
            }),
        ];
        parameters.extend(crate::container::index::indexed(result));
        // The payload/index row and the replacement error-term rows describe
        // one result. A later term or commit failure must not publish a partial
        // update (or destroy the previous terms on replacement).
        let transaction = self.connection.transaction().map_err(|e| QError::Io {
            path: "store".into(),
            message: format!("begin record: {e}"),
        })?;
        transaction
            .execute(
                &format!(
                    "INSERT OR REPLACE INTO cached_result
                     (spec_hash, engine_version, status, e_total, payload, of_record, {})
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, {})",
                    crate::container::index::names(crate::container::index::INDEX_COLUMNS),
                    crate::container::index::placeholders(
                        crate::container::index::INDEX_COLUMNS,
                        7
                    ),
                ),
                rusqlite::params_from_iter(parameters),
            )
            .map_err(|e| QError::Io {
                path: "store".into(),
                message: format!("record: {e}"),
            })?;
        container::write_terms(&transaction, &key.spec_hash, &key.engine_version, result).map_err(
            |e| QError::Io {
                path: "store".into(),
                message: format!("record terms: {e}"),
            },
        )?;
        transaction.commit().map_err(|e| QError::Io {
            path: "store".into(),
            message: format!("commit record: {e}"),
        })
    }

    fn record_spec(&mut self, key: &CacheKey, spec: &JobSpec) -> Result<()> {
        let payload = serde_json::to_string(spec).map_err(|e| QError::Internal {
            location: "store::record_spec".into(),
            message: e.to_string(),
        })?;
        self.connection
            .execute(
                "INSERT OR REPLACE INTO cached_spec (spec_hash, engine_version, payload)
                 VALUES (?1, ?2, ?3)",
                params![key.spec_hash, key.engine_version, payload],
            )
            .map_err(|e| QError::Io {
                path: "store".into(),
                message: format!("record spec: {e}"),
            })?;
        Ok(())
    }

    fn backend(&self) -> &'static str {
        "sqlite"
    }
}

/// Run a job, consulting `store` first and recording the result.
///
/// With `store` as `None` this is exactly [`crate::execute()`] — the store is
/// optional at every layer, and a caller that has not configured one
/// pays nothing.
///
/// # What a hit returns
///
/// The stored document, with the run-varying fields corrected to describe *this*
/// invocation: `cached` set, and `wall_seconds` set to lookup and validation time,
/// not the original calculation. Automatic interaction families and retained RESP
/// ensembles require complete native replay even on a hit; no acceleration is promised for that
/// path. The stored document is returned only after native agreement. Optional
/// sampled audits return the already recomputed result with `cached = false`.
/// The original timing remains in the store's payload.
///
/// # Errors
/// Propagates whatever [`crate::execute()`] would. A store failure on *record* is
/// also propagated: a cache that silently failed to write would degrade to no
/// cache while claiming to be one.
pub fn execute_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
) -> Result<CalcResult> {
    execute_cached_with(ctx, spec, store, None)
}

/// Recompute a deterministic sample of reusable entries and compare all typed
/// scientific fields. A mismatch is a `NUMERIC` failure at `cache/verify`;
/// sampled entries are never replaced, including after failed recomputation.
///
/// # Errors
/// Propagates normal execution, admission, serialization and store errors.
/// Requests that export files are refused because they bypass cache reuse.
pub fn execute_cached_verified(
    ctx: &Ctx,
    spec: &JobSpec,
    store: &mut dyn ResultStore,
    verification: Verification,
) -> Result<CalcResult> {
    if !spec.task.cubes.is_empty()
        || spec.task.molden
        || spec.task.fchk
        || spec.task.fcidump
        || spec.task.operators.is_some()
        || crate::environment::exports_requested(spec)
    {
        return Err(QError::InvalidInput {
            field: "cache.verification".into(),
            message: "file-export jobs bypass cache reuse and cannot be audited".into(),
        });
    }
    // A planner decides before the job is resolved; the audit recomputes the
    // resolved job and could not take that decision again.
    if spec
        .task
        .providers
        .as_ref()
        .is_some_and(|names| names.named().iter().any(|(site, _)| *site == "planner"))
    {
        return Err(QError::InvalidInput {
            field: "cache.verification".into(),
            message: "a job naming a planner (task.providers.planner) cannot be audited: the \
                      planner's decision precedes the resolved job the audit recomputes"
                .into(),
        });
    }
    execute_cached_with(ctx, spec, Some(store), Some(verification))
}

/// [`execute_cached_verified`] with `providers` deciding the job's adaptive
/// steps; see [`execute_cached_providers`].
///
/// # Errors
/// As [`execute_cached_verified`] and [`crate::execute_with`].
pub fn execute_cached_verified_providers(
    ctx: &Ctx,
    spec: &JobSpec,
    store: &mut dyn ResultStore,
    verification: Verification,
    providers: &crate::providers::Providers,
) -> Result<CalcResult> {
    crate::providers::run(ctx, spec, providers, |ctx, spec| {
        execute_cached_verified(ctx, spec, store, verification)
    })
}

/// [`execute_cached`] with `providers` deciding the job's adaptive steps:
/// their names written into the job before its key is computed, the planner
/// consulted first. See [`crate::execute_with`].
///
/// # Errors
/// As [`execute_cached`] and [`crate::execute_with`].
pub fn execute_cached_providers(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    providers: &crate::providers::Providers,
) -> Result<CalcResult> {
    crate::providers::run(ctx, spec, providers, |ctx, spec| {
        execute_cached(ctx, spec, store)
    })
}

fn cached_response_plan(
    ctx: &Ctx,
    spec: &JobSpec,
    has_store: bool,
) -> Result<Option<qemicore_common::schema::plan::PlanDocument>> {
    if has_store && crate::ks_response::admits_complete_plan(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan(spec, ctx.memory().limit())?;
        ctx.memory().check(plan.memory.required_bytes)?;
        Ok(Some(plan))
    } else {
        Ok(None)
    }
}

fn execute_cached_with(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
) -> Result<CalcResult> {
    let mut result = execute_cached_core(ctx, spec, store, verification)?;
    // Canonical scientific identity intentionally omits caller annotations.
    // Restore them only after freshness checks, never into the canonical spec.
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    Ok(result)
}

fn canonical_cached_input(spec: &JobSpec) -> Result<Option<JobSpec>> {
    // Imported topology and named masses must reach freshness guards in their
    // resolved forms, including when the caller supplied only isotope labels.
    (spec.task.resp_import.is_some()
        || crate::split_calibration::requested(spec)
        || spec.task.resp_ensemble.is_some()
        || crate::isotopes::requested(spec)
        || crate::isotope_spectrum::requested(spec)
        || crate::rotor_jobs::requested(spec)
        || crate::resource_active_correction::requested(spec)
        || crate::resource_active_bound::requested(spec)
        || crate::resource_thc::precision::requested(spec)
        || crate::resource_joint::requested(spec)
        || crate::resource_factory_optimization::any_requested(spec)
        || crate::interaction::requested(spec))
    .then(|| crate::settings::canonical_spec(spec))
    .transpose()
}

fn admit_cached_properties(ctx: &Ctx, spec: &JobSpec) -> Result<Option<usize>> {
    // Ordinary hits must respect the same admission as point-group reporting
    // and thermochemistry, even without a separately requested property.
    let ordinary = !crate::interaction::requested(spec)
        && !crate::periodic::requested(spec)
        && !crate::x2c::requested(spec);
    if ordinary
        || spec.task.spectral.is_some()
        || crate::resource_joint::requested(spec)
        || crate::resource_factory_optimization::any_requested(spec)
        || crate::resource_thc::precision::requested(spec)
        || spec.task.sparsity.is_some()
        || spec.task.bond_orders
        || crate::hirshfeld::requested(spec)
        || crate::becke::requested(spec)
        || crate::hirshfeld_i::requested(spec)
        || crate::bader::requested(spec)
        || crate::resp::owned::requested(&spec.task)
        || spec.task.localize.is_some()
        || spec.task.irreps
        || crate::resource_active_correction::requested(spec)
        || crate::resource_active_bound::requested(spec)
    {
        let plan = crate::plan::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
        return Ok(Some(plan.basis.functions));
    }
    Ok(None)
}

fn execute_cached_core(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    // Before the key is computed: a provider the entry point did not install
    // is refused, never looked up under a key it would not have run under.
    crate::providers::admit(spec)?;
    let spec = &*crate::providers::normalized(spec);
    crate::split_calibration::validate_request(spec)?;
    if crate::ecp::requested(spec) {
        return ecp_cached(ctx, spec, store, verification);
    }
    if crate::x2c::optimization::requested(spec)
        || crate::x2c::frequencies::requested(spec)
        || crate::x2c::resource::requested(spec)
    {
        return x2c_replayed_cached(ctx, spec, store, verification);
    }
    if crate::answers::requested(spec).is_some() {
        return answer_cached(
            ctx,
            spec,
            store,
            verification,
            crate::answers::cache_is_current,
        );
    }
    if crate::lattice_model::requested(spec).is_some() {
        return answer_cached(
            ctx,
            spec,
            store,
            verification,
            crate::lattice_model::cache_is_current,
        );
    }
    execute_cached_other(ctx, spec, store, verification)
}

#[allow(clippy::too_many_lines)] // One line per cache currency check: the chain is the point.
fn execute_cached_other(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
) -> Result<CalcResult> {
    crate::rotor_jobs::validate_request(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    crate::resp::mapped::admit_cache(ctx, spec)?;
    let imported = canonical_cached_input(spec)?;
    let spec = imported.as_ref().unwrap_or(spec);
    let interaction = crate::interaction::cached_input(ctx, spec, store.is_some())?;
    crate::internal_optimization::admit(ctx, spec)?;
    crate::raman_intensity::admit(ctx, spec)?;
    crate::isotopes::admit(ctx, spec)?;
    crate::isotope_spectrum::admit(ctx, spec)?;
    crate::rotor_jobs::admit(ctx, spec)?;
    let ir_plan = crate::infrared_response::cached_plan(ctx, spec, store.is_some())?;
    let frequency_plan = crate::frequency_response::cached_plan(ctx, spec, store.is_some())?;
    let rohf_gradient_plan = crate::rohf_gradient::cached_plan(ctx, spec, store.is_some())?;
    let ks_plan = cached_response_plan(ctx, spec, store.is_some())?;
    let periodic_symmetry = (periodic_diagnostics_requested(spec) && store.is_some())
        .then(|| crate::periodic::validate_cached_input(ctx, spec))
        .transpose()?;
    let x2c_plan = (crate::x2c::requested(spec) && store.is_some())
        .then(|| crate::x2c::validate_cached_input(ctx, spec))
        .transpose()?;
    let Some(store) = store else {
        return crate::execute(ctx, spec);
    };
    let property_functions = admit_cached_properties(ctx, spec)?;
    // A job asking for cube files bypasses the cache entirely — it is neither
    // looked up nor recorded. The store holds *documents*, and a hit would
    // return the numbers in microseconds while producing none of the files the
    // caller asked for: a result that is correct, marked cached, and silently
    // missing the thing that was actually wanted. Recomputing is the honest
    // answer, and a cube job is dominated by the grid rather than by the SCF
    // anyway, so the cache had little to offer it.
    if exports_bypass_cache(spec) {
        return crate::execute(ctx, spec);
    }

    let key = CacheKey::of(spec)?;
    let started = std::time::Instant::now();
    if allocation_replay_required(spec) {
        return whole_job_replay_cached(ctx, spec, store, verification, &key);
    }
    if let Some(bounds) = crate::interaction::native_replay_cache_bounds(spec) {
        return native_replay_cached(ctx, spec, store, verification, &key, bounds);
    }
    let split_calibration = crate::split_calibration::prepare(ctx, spec)?;
    let storage = property_cache_storage(ctx, spec)?;
    let lookup = match storage.payload {
        Some(bytes) => store.lookup_bounded(&key, bytes),
        None => store.lookup(&key),
    };
    // A lookup failure is not a job failure: fall through and compute. The
    // cache is an optimization, and an optimization that can fail a calculation
    // is a liability.
    if let Ok(Some(mut hit)) = lookup
        && audit::compatible(ctx, spec, &hit, &key)
        && crate::infrared_response::is_current(&hit, ir_plan.as_ref())
        && crate::frequency_response::is_current(ctx, &hit, frequency_plan.as_ref())
        && crate::isotope_spectrum::is_current(ctx, spec, &hit)?
        && crate::raman_intensity::is_current(ctx, spec, &hit)?
        && crate::isotopes::is_current(ctx, spec, &hit)?
        && crate::rotor_jobs::is_current(ctx, spec, &hit)?
        && crate::rohf_gradient::is_current(&hit, rohf_gradient_plan.as_ref())
        && crate::internal_optimization::is_current(ctx, spec, &hit)
        && crate::periodic::cache_is_current(&hit, spec, periodic_symmetry.as_ref())
        && crate::x2c::is_current(ctx, &hit, spec, x2c_plan.as_ref())
        && hit.ecp.is_none()
        && crate::interaction::is_current(ctx, &hit, interaction.as_ref(), spec)
        && (if crate::open_response::raman_requested(spec) {
            crate::open_response::raman_cache_is_current(&hit, ks_plan.as_ref())
        } else {
            crate::ks_response::cache_is_current(&hit, ks_plan.as_ref())
        })
        && calibration_is_current(ctx, &hit, split_calibration.as_ref())
        && contract_request_is_current(&hit, spec)
        && resource_budget_reports_are_current(&hit, spec)
        && encoding_reports_are_current(ctx, &hit, spec)
        && crate::resource_spectral::is_current(&hit, spec)
        && crate::resource_sparsity::is_current(&hit, spec)
        && crate::bond_orders::is_current(&hit, spec)
        && crate::becke::is_current(&hit, spec)
        && stockholder_is_current(&hit, spec)
        && crate::counterpoise::is_current(ctx, &hit, spec)
        && crate::focal_point::is_current(&hit, spec)
        && crate::bader::is_current(ctx, &hit, spec)
        && crate::esp::is_current(&hit, spec)
        && resp_is_current(ctx, &hit, spec)
        && orbital_properties_are_current(&hit, spec, property_functions)
        && multipoles_are_current(&hit, spec)
        && optimization_paths_are_current(&hit)
    {
        // The freshly recomputed periodic report no longer needs to coexist
        // with an audit/recalculation. Release its retained admission first.
        drop(periodic_symmetry);
        if let Some(verification) = verification {
            // Audit takes over decoded-result funding. Plain hits keep their
            // existing storage owner until the public result handoff below.
            drop(storage);
            drop(split_calibration);
            return audit::inspect_hit(ctx, spec, &key, hit, verification, started);
        }
        hit.cache_audit = None;
        hit.run.cached = true;
        // The stored run's reason was the earlier caller's; this caller's is
        // what belongs in this result's provenance.
        hit.run.intent.clone_from(&spec.task.intent);
        hit.run.experiment.clone_from(&spec.task.experiment);
        hit.run.wall_seconds = started.elapsed().as_secs_f64();
        hit.run.memory_limit_bytes = ctx.memory().limit();
        return Ok(hit);
    }

    drop(storage);
    drop(periodic_symmetry);
    drop(split_calibration);
    let mut result = crate::execute(ctx, spec)?;
    record_with_spec(store, &key, spec, &result)?;
    if let Some(verification) = verification {
        result.cache_audit = Some(audit::unreused(verification));
    }
    Ok(result)
}

/// Record `result` and, when it was recorded (not a failure), the resolved
/// specification beside it.
fn record_with_spec(
    store: &mut dyn ResultStore,
    key: &CacheKey,
    spec: &JobSpec,
    result: &CalcResult,
) -> Result<()> {
    store.record(key, result, None)?;
    if result.status != qemicore_common::schema::result::Status::Fail {
        store.record_spec(key, &crate::settings::canonical_spec(spec)?)?;
    }
    Ok(())
}

/// An answer job, or a model-Hamiltonian job, against the store: numbers in
/// its own document, with no molecule for the molecular freshness guards to
/// read. A hit is served when it is this build's and `current` accepts it —
/// it carries the block of the relation or property asked for; anything
/// else is evaluated and recorded.
fn answer_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
    current: fn(&CalcResult, &JobSpec) -> bool,
) -> Result<CalcResult> {
    let Some(store) = store else {
        return crate::execute(ctx, spec);
    };
    let key = CacheKey::of(spec)?;
    let started = std::time::Instant::now();
    if let Ok(Some(mut hit)) = store.lookup(&key)
        && audit::compatible(ctx, spec, &hit, &key)
        && current(&hit, spec)
    {
        if let Some(verification) = verification {
            return audit::inspect_hit(ctx, spec, &key, hit, verification, started);
        }
        hit.cache_audit = None;
        hit.run.cached = true;
        hit.run.intent.clone_from(&spec.task.intent);
        hit.run.experiment.clone_from(&spec.task.experiment);
        hit.run.wall_seconds = started.elapsed().as_secs_f64();
        hit.run.memory_limit_bytes = ctx.memory().limit();
        return Ok(hit);
    }
    let mut result = crate::execute(ctx, spec)?;
    store.record(&key, &result, None)?;
    if let Some(verification) = verification {
        result.cache_audit = Some(audit::unreused(verification));
    }
    Ok(result)
}

// Files travel beside a result, never in the store: cubes, molden, a
// formatted checkpoint, an FCIDUMP with its property operators, and the
// model of a downfolded cell.
fn exports_bypass_cache(spec: &JobSpec) -> bool {
    !spec.task.cubes.is_empty()
        || spec.task.molden
        || spec.task.fchk
        || spec.task.fcidump
        || spec.task.operators.is_some()
        || crate::periodic::plane_wave::exports_requested(spec)
        || crate::environment::exports_requested(spec)
}

fn periodic_diagnostics_requested(spec: &JobSpec) -> bool {
    crate::periodic::requested(spec)
        && !crate::periodic::density::requested(spec)
        && !crate::periodic::plane_wave::requested(spec)
        && !crate::periodic::gaussian::requested(spec)
}

// Full native replay is mandatory for the newly registered physical pair.
// The execution envelope remains parent-funded through decode/comparison/report.
fn x2c_replayed_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
) -> Result<CalcResult> {
    let Some(store) = store else {
        return crate::x2c::execute(ctx, spec);
    };
    let started = std::time::Instant::now();
    let frequencies = crate::x2c::frequencies::requested(spec);
    let resource = crate::x2c::resource::requested(spec);
    let consume = |stage: &Ctx, canonical: &JobSpec, mut fresh: CalcResult| {
        let payload = if resource {
            crate::x2c::resource::payload(canonical)?
        } else if frequencies {
            crate::x2c::frequencies::PAYLOAD_BYTES
        } else {
            crate::x2c::optimization::payload(canonical)?
        };
        let _storage =
            stage.reserve_memory(payload * if frequencies || resource { 64 } else { 72 })?;
        let key = CacheKey::of(canonical)?;
        let stored = store
            .lookup_bounded(&key, payload)
            .ok()
            .flatten()
            .filter(|hit| audit::compatible(ctx, canonical, hit, &key));
        if let Some(mut hit) = stored {
            if let Some(policy) = verification.filter(|p| p.selects(&key)) {
                return audit::inspect_recomputed(stage, canonical, &hit, fresh, policy, started);
            }
            if audit::matches_recomputed(stage, &hit, &fresh)? {
                hit.run.cached = true;
                hit.run.intent.clone_from(&spec.task.intent);
                hit.run.experiment.clone_from(&spec.task.experiment);
                hit.run.wall_seconds = started.elapsed().as_secs_f64();
                hit.cache_audit = verification.map(audit::not_selected);
                return Ok(hit);
            }
        }
        stage.check_cancelled()?;
        fresh.run.wall_seconds = started.elapsed().as_secs_f64();
        store.record(&key, &fresh, None)?;
        fresh.cache_audit = verification.map(audit::unreused);
        Ok(fresh)
    };
    if resource {
        crate::x2c::resource::with_result(ctx, spec, consume)
    } else if frequencies {
        crate::x2c::frequencies::with_result(ctx, spec, consume)
    } else {
        crate::x2c::optimization::with_result(ctx, spec, consume)
    }
}

fn ecp_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: Option<&mut dyn ResultStore>,
    verification: Option<Verification>,
) -> Result<CalcResult> {
    let Some(store) = store else {
        return crate::ecp::execute(ctx, spec);
    };
    let started = std::time::Instant::now();
    crate::ecp::with_result(ctx, spec, |stage, canonical, mut fresh| {
        let _output = stage.reserve_memory(crate::ecp::output_bytes(canonical)?)?;
        let _cache = stage.reserve_memory(crate::ecp::cache_bytes(canonical)?)?;
        let key = CacheKey::of(canonical)?;
        let stored = store
            .lookup_bounded(&key, crate::ecp::cache_payload(canonical)?)
            .ok()
            .flatten()
            .filter(|hit| audit::compatible(ctx, canonical, hit, &key));
        if let Some(mut hit) = stored {
            if let Some(policy) = verification.filter(|p| p.selects(&key)) {
                return audit::inspect_recomputed(stage, canonical, &hit, fresh, policy, started);
            }
            if audit::matches_recomputed(stage, &hit, &fresh)? {
                hit.run.cached = true;
                hit.run.wall_seconds = started.elapsed().as_secs_f64();
                hit.cache_audit = verification.map(audit::not_selected);
                return Ok(hit);
            }
        }
        stage.check_cancelled()?;
        fresh.run.wall_seconds = started.elapsed().as_secs_f64();
        store.record(&key, &fresh, None)?;
        fresh.cache_audit = verification.map(audit::unreused);
        Ok(fresh)
    })
}

struct PropertyCacheStorage {
    _owners: [Option<Ctx>; 4],
    payload: Option<u64>,
}

// Full recomputation is mandatory for allocation and supplied-density hits,
// including retained and automatic providers. Fresh execution precedes lookup, so no decoded cache
// survives while the full native job is admitted again. Exact result owners
// and the bounded comparison workspace are priced in the allocation plan.
fn allocation_replay_required(spec: &JobSpec) -> bool {
    crate::resource_active_bound::requested(spec)
        || crate::periodic::density::requested(spec)
        || crate::resource_thc::allocation::requires_replay(spec)
        || crate::resource_joint::requested(spec)
        || crate::resource_factory_optimization::any_requested(spec)
}

fn whole_job_replay_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: &mut dyn ResultStore,
    verification: Option<Verification>,
    key: &CacheKey,
) -> Result<CalcResult> {
    let started = std::time::Instant::now();
    let mut fresh = crate::execute(ctx, spec)?;
    if crate::resource_active_bound::requested(spec)
        && fresh.status == qemicore_common::schema::result::Status::Fail
    {
        return Ok(fresh);
    }
    let joint = crate::resource_joint::requested(spec);
    let factory = crate::resource_factory_optimization::any_requested(spec);
    let periodic_density = crate::periodic::density::requested(spec);
    let enclosed = crate::resource_active_bound::requested(spec);
    let limit = if enclosed && joint {
        crate::resource_joint::cache_payload_bytes(spec)?
    } else if enclosed {
        if spec
            .task
            .encoding
            .as_ref()
            .is_some_and(|e| e.sf_allocation.is_some())
        {
            crate::resource_active_bound::CACHE_PAYLOAD
                .max(crate::resource_allocation::enclosed::cache_payload(spec)?)
                .max(crate::resource_thc::precision::cache_payload_bytes(spec)?)
        } else if crate::resource_thc::allocation::requested(spec).is_some() {
            crate::resource_active_bound::CACHE_PAYLOAD
                .max(crate::resource_thc::precision::cache_payload_bytes(spec)?)
        } else {
            crate::resource_active_bound::CACHE_PAYLOAD
        }
    } else if periodic_density {
        crate::periodic::density::cache_payload_bytes(spec)?
    } else if factory {
        crate::resource_factory_optimization::cache_payload_bytes(spec)?
    } else if joint {
        crate::resource_joint::cache_payload_bytes(spec)?
    } else {
        crate::resource_thc::precision::cache_payload_bytes(spec)?
    };
    let storage = if enclosed && joint {
        crate::resource_joint::cache_storage_bytes(spec)?
    } else if enclosed {
        if spec
            .task
            .encoding
            .as_ref()
            .is_some_and(|e| e.sf_allocation.is_some())
        {
            crate::resource_active_bound::CACHE_STORAGE
                .max(crate::resource_allocation::enclosed::cache_storage(spec)?)
                .max(crate::resource_thc::precision::cache_storage_bytes(spec)?)
        } else if crate::resource_thc::allocation::requested(spec).is_some() {
            crate::resource_active_bound::CACHE_STORAGE
                .max(crate::resource_thc::precision::cache_storage_bytes(spec)?)
        } else {
            crate::resource_active_bound::CACHE_STORAGE
        }
    } else if periodic_density {
        crate::periodic::density::cache_storage_bytes(spec)?
    } else if factory {
        crate::resource_factory_optimization::cache_storage_bytes(spec)?
    } else if joint {
        crate::resource_joint::cache_storage_bytes(spec)?
    } else {
        crate::resource_thc::precision::cache_storage_bytes(spec)?
    };
    let (limit, storage) = if enclosed && !joint {
        crate::resource_df_allocation::enclosed::cache_envelope(spec, limit, storage)?
    } else {
        (limit, storage)
    };
    let (limit, storage) = family_cache_envelope(spec, limit, storage)?;
    let bytes = storage.checked_mul(2).ok_or_else(|| QError::InvalidInput {
        field: "store.max_payload_bytes".into(),
        message: "native replay storage overflow".into(),
    })?;
    let _owners = ctx.reserve_memory(bytes)?;
    let stored = store
        .lookup_bounded(key, limit)
        .ok()
        .flatten()
        .filter(|hit| audit::compatible(ctx, spec, hit, key));
    if let Some(mut hit) = stored {
        if let Some(policy) = verification.filter(|v| v.selects(key)) {
            return audit::inspect_recomputed(ctx, spec, &hit, fresh, policy, started);
        }
        if audit::matches_recomputed(ctx, &hit, &fresh)? {
            hit.run.cached = true;
            hit.run.intent.clone_from(&spec.task.intent);
            hit.run.experiment.clone_from(&spec.task.experiment);
            hit.run.wall_seconds = started.elapsed().as_secs_f64();
            hit.cache_audit = verification.map(audit::not_selected);
            return Ok(hit);
        }
    }
    ctx.check_cancelled()?;
    fresh.run.wall_seconds = started.elapsed().as_secs_f64();
    fresh.cache_audit = verification.map(audit::unreused);
    store.record(key, &fresh, None)?;
    Ok(fresh)
}

// Enclosed automatic results carry full family history in addition to selected
// operator witnesses. The automatic plan funds both comparison owners.
fn family_cache_envelope(spec: &JobSpec, limit: u64, storage: u64) -> Result<(u64, u64)> {
    if !crate::resource_active_bound::requested(spec) {
        return Ok((limit, storage));
    }
    if let Some((family_limit, family_storage)) =
        crate::interaction::enclosed_family_cache_bounds(spec)?
    {
        return Ok((limit.max(family_limit), storage.max(family_storage)));
    }
    Ok(crate::interaction::native_replay_cache_bounds(spec)
        .map_or((limit, storage), |(family_limit, family_storage)| {
            (limit.max(family_limit), storage.max(family_storage))
        }))
}

fn property_cache_storage(ctx: &Ctx, spec: &JobSpec) -> Result<PropertyCacheStorage> {
    if crate::x2c::requested(spec) && crate::bader::requested(spec) {
        return Ok(PropertyCacheStorage {
            _owners: [
                Some(ctx.reserve_memory(crate::x2c::bader::CACHE_STORAGE_BYTES)?),
                None,
                None,
                None,
            ],
            payload: Some(crate::x2c::bader::CACHE_PAYLOAD_BYTES),
        });
    }
    let thc_payload = crate::resource_thc::precision::requested(spec)
        .then(|| crate::resource_thc::precision::cache_payload_bytes(spec))
        .transpose()?;
    let thc = thc_payload
        .map(|_| ctx.reserve_memory(crate::resource_thc::precision::cache_storage_bytes(spec)?))
        .transpose()?;
    let mapped = crate::resp::mapped::requested(&spec.task)
        .then(|| ctx.reserve_memory(crate::resp::mapped::CACHE_STORAGE_BYTES))
        .transpose()?;
    let rotor_payload = (crate::rotor_jobs::requested(spec) && mapped.is_none())
        .then(|| crate::rotor_jobs::cache_payload_bytes(spec))
        .transpose()?;
    let rotor = rotor_payload
        .map(|_| ctx.reserve_memory(crate::rotor_jobs::cache_storage_bytes(spec)?))
        .transpose()?;
    let isotope_payload = crate::isotope_spectrum::requested(spec)
        .then(|| crate::isotope_spectrum::cache_payload_bytes(spec))
        .transpose()?;
    let isotope = isotope_payload
        .map(|_| ctx.reserve_memory(crate::isotope_spectrum::cache_storage_bytes(spec)?))
        .transpose()?;
    let base = if mapped.is_some() {
        Some(crate::resp::mapped::CACHE_PAYLOAD_BYTES)
    } else {
        rotor_payload
    };
    let payload = if let Some(bytes) = isotope_payload {
        Some(
            base.unwrap_or(0)
                .checked_add(bytes)
                .ok_or_else(|| QError::InvalidInput {
                    field: "store.max_payload_bytes".into(),
                    message: "combined property payload overflow".into(),
                })?,
        )
    } else {
        base
    };
    let payload = if let Some(bytes) = thc_payload {
        Some(
            payload
                .unwrap_or(0)
                .checked_add(bytes)
                .ok_or_else(|| QError::InvalidInput {
                    field: "store.max_payload_bytes".into(),
                    message: "combined THC/property payload overflow".into(),
                })?,
        )
    } else {
        payload
    };
    Ok(PropertyCacheStorage {
        _owners: [mapped, rotor, isotope, thc],
        payload,
    })
}

fn orbital_properties_are_current(
    hit: &CalcResult,
    spec: &JobSpec,
    functions: Option<usize>,
) -> bool {
    crate::localization::is_current(hit, spec)
        && crate::irreps::ordinary::is_current(hit, spec, functions)
}

/// An optimization stored before its path was recorded carries no
/// `trajectory`, and a fresh run of the same job would: serving it would hand
/// back a different document under the same run id. The internal-coordinate
/// driver records no path, so its blocks are judged by
/// `internal_optimization::is_current` alone.
fn optimization_paths_are_current(hit: &CalcResult) -> bool {
    let current = |block: &qemicore_common::schema::result::OptimizationBlock| {
        block.internal.is_some() || block.trajectory.is_some()
    };
    hit.opt.as_ref().is_none_or(current)
        && hit
            .neb
            .as_ref()
            .and_then(|neb| neb.endpoint_opt.as_ref())
            .is_none_or(|ends| {
                current(&ends.reactant.optimization) && current(&ends.product.optimization)
            })
}

fn multipoles_are_current(hit: &CalcResult, spec: &JobSpec) -> bool {
    spec.task.multipoles.as_ref().is_none_or(|request| {
        hit.props
            .as_ref()
            .is_some_and(|p| crate::multipoles::is_current(p.multipoles.as_ref(), request))
    })
}

fn resp_is_current(ctx: &Ctx, hit: &CalcResult, spec: &JobSpec) -> bool {
    // Retained fits (including named unavailable diagnostics) are checked by
    // the source/density-bound retained property guard above. Ordinary jobs
    // retain their existing computed-fit freshness policy.
    if crate::interaction::requested(spec) {
        return true;
    }
    if !crate::resp::owned::requested(&spec.task) {
        return hit.props.as_ref().is_none_or(|p| p.resp.is_none());
    }
    crate::settings::molecule_of(spec).is_ok_and(|mol| {
        hit.props.as_ref().is_some_and(|p| {
            crate::resp::is_current(ctx, p.resp.as_ref(), &spec.task, &mol, &spec.method.basis)
        })
    })
}

fn native_replay_cached(
    ctx: &Ctx,
    spec: &JobSpec,
    store: &mut dyn ResultStore,
    verification: Option<Verification>,
    key: &CacheKey,
    (limit, bytes): (u64, u64),
) -> Result<CalcResult> {
    let started = std::time::Instant::now();
    let _cache_memory = ctx.reserve_memory(bytes)?;
    let stored = store
        .lookup_bounded(key, limit)
        .ok()
        .flatten()
        .filter(|hit| audit::compatible(ctx, spec, hit, key));
    crate::interaction::replay_native(ctx, spec, stored, |mut fresh, matches, stored| {
        if let Some(mut hit) = stored {
            // Native replay is mandatory regardless of optional sampling.
            // An audited, profile-compatible entry is never overwritten.
            if let Some(policy) = verification.filter(|p| p.selects(key)) {
                return audit::inspect_recomputed(ctx, spec, &hit, fresh, policy, started);
            }
            if matches {
                hit.run.cached = true;
                hit.run.wall_seconds = started.elapsed().as_secs_f64();
                hit.cache_audit = verification.map(audit::not_selected);
                return Ok(hit);
            }
        }
        ctx.check_cancelled()?;
        fresh.run.wall_seconds = started.elapsed().as_secs_f64();
        store.record(key, &fresh, None)?;
        fresh.cache_audit = verification.map(audit::unreused);
        Ok(fresh)
    })
}

/// Targets/budgets are provenance, not the energy identity. A pinned result
/// cannot answer an automatic request (or vice versa) with its old report.
/// Conservatively recompute differing, missed or escalated contracts so the
/// normal executor owns second-look escalation and all request-specific warnings.
fn contract_request_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    if spec.task.target.is_none() {
        return result.plan.contract.is_none();
    }
    let Ok(resolved) = crate::settings::resolve(spec) else {
        return false;
    };
    let Some(selection) = resolved.contract else {
        return false;
    };
    // A contracted composite is answered only by a result that carries its
    // focal-point correction: the request names no level, so the composite's
    // own guard cannot ask.
    let composite_complete = !crate::contract::is_composite(&selection.rung)
        || result.status == qemicore_common::schema::result::Status::Fail
        || result
            .coupled_cluster
            .as_ref()
            .is_some_and(|cluster| cluster.focal_point.is_some());
    composite_complete
        && result.plan.contract.as_ref() == Some(&crate::execute::contract_info(&selection))
        && result.plan.rationale
            == crate::execute::plan_rationale(
                Some(&selection),
                selection.rung.method,
                spec.mol.mult == 1,
            )
        && result.plan.level
            == qemicore_uq::Calibration::key(selection.rung.model_method(), selection.rung.basis)
}

fn stockholder_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    crate::hirshfeld::is_current(result, spec) && hirshfeld_i_is_current(result, spec)
}

fn hirshfeld_i_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    if !crate::interaction::requested(spec) {
        return crate::hirshfeld_i::is_current(result, spec);
    }
    // The preceding retained-property guard has already validated the complete
    // ionic record using its admitted molecule and canonical basis name. Do not
    // invoke the ordinary guard's additional molecule construction.
    // Keep unavailable and cycle-limited ionic records ineligible for cache hits.
    spec.task.charges.as_deref() != Some("hirshfeld-i")
        || matches!(result.props.as_ref().and_then(|p| p.hirshfeld_i.as_ref()),
            Some(qemicore_common::schema::hirshfeld_i::HirshfeldIResult::Computed { data }) if data.converged)
}

// This metadata freshness check does not authenticate the canonical diagnostic.
// Retained interactions additionally require full native replay. Old documents
// stay readable; obsolete selected-space claims are recomputed, not relabelled.
fn active_space_reports_are_current(result: &CalcResult, spec: &JobSpec) -> bool {
    use qemicore_common::schema::error_term::TermKind;
    let Some(resource) = result.resource.as_ref() else {
        return !(spec.task.active_space.is_some()
            && spec.task.prop.trim().eq_ignore_ascii_case("resource"));
    };
    if resource.active_space.is_some() != spec.task.active_space.is_some() {
        return false;
    }
    let mut budgets = std::iter::once(resource.budget.as_ref())
        .chain(resource.encodings.iter().map(|row| row.budget.as_ref()));
    let Some(active) = resource.active_space.as_ref() else {
        return budgets.all(|budget| {
            budget.is_none_or(|budget| {
                budget
                    .terms
                    .iter()
                    .all(|term| term.kind != TermKind::ActiveSpace)
            })
        });
    };
    // This route selects over closed-shell references only, and each records
    // the diagnostic: a document without the number is not one of its results.
    if active.correlation_outside.is_none_or(|v| !v.is_finite())
        || active.correlation_outside_omitted.is_some()
        || active.spin_electrons.is_some()
        || !crate::resource_active_correction::current(active, spec)
    {
        return false;
    }
    if let Some(correction) = &active.correction {
        use qemicore_common::schema::active_correction::ActiveCorrectionInput;
        if spec.engine.interaction.is_none() {
            let factor_path = spec.engine.cholesky_threshold.is_some()
                && matches!(spec.engine.fock.as_deref(), Some("direct" | "df"));
            if factor_path
                && (!resource
                    .model
                    .contains(crate::resource_active_correction::FACTOR_STORAGE_MODEL)
                    || !resource
                        .model
                        .contains(crate::resource_active_correction::FACTOR_BUDGET_MODEL))
            {
                return false;
            }
            match correction.input {
                ActiveCorrectionInput::Dense if !factor_path => {}
                ActiveCorrectionInput::OrbitalPairFactors { count }
                    if factor_path
                        && result
                            .factorization
                            .as_ref()
                            .is_some_and(|f| f.rank == count) => {}
                _ => return false,
            }
        }
    }
    let Ok(expected) = crate::resource_active_correction::term(active) else {
        return false;
    };
    budgets.all(|budget| {
        budget.is_some_and(|budget| {
            let mut terms = budget
                .terms
                .iter()
                .filter(|term| term.kind == TermKind::ActiveSpace);
            terms.next() == Some(&expected) && terms.next().is_none()
        })
    })
}

// The two request-derived parts of a stored resource budget, checked together:
// the active-space diagnostic's term and the basis-set term or omission.
fn resource_budget_reports_are_current(result: &CalcResult, spec: &JobSpec) -> bool {
    active_space_reports_are_current(result, spec) && resource_basis_is_current(result, spec)
}

// The basis-set part of a resource budget is a ladder term re-derived from its
// record, or one named omission. A document whose term is absent, duplicated
// or not the one its record gives, whose record is not this request's ladder,
// or whose budget does not carry the omissions named beside it (every document
// written before the resource-level budget carried them, and before the basis
// omission said why) stays readable and is recomputed rather than served.
// Metadata freshness only: the ladder's energies are not replayed here.
fn resource_basis_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    use qemicore_common::schema::error_term::TermKind;
    use qemicore_resource::budget::{BASIS_NOT_COMPOSED, BASIS_OMISSION_PREFIX};
    let Some(resource) = result.resource.as_ref() else {
        return true;
    };
    // The all-electron restricted route decides from the request; retained
    // interactions build one basis and never compose a term.
    let Ok(ladder) = qemicore_basis::auto::ladder::parse(&spec.method.basis) else {
        return false;
    };
    let expected = if crate::interaction::requested(spec) {
        Some(BASIS_NOT_COMPOSED)
    } else {
        crate::execute::resource_basis_omission(
            ladder.is_some(),
            spec.method.method.eq_ignore_ascii_case("MP2"),
            crate::resource_active_bound::requested(spec),
        )
    };
    let Some(reference) = resource.budget.as_ref() else {
        return false;
    };
    if reference.omitted.is_empty() || !reference.omitted.ends_with(&resource.budget_omits) {
        return false;
    }
    let mut named = resource
        .budget_omits
        .iter()
        .filter(|text| text.starts_with(BASIS_OMISSION_PREFIX));
    let mut budgets = std::iter::once(reference).chain(
        resource
            .encodings
            .iter()
            .filter_map(|row| row.budget.as_ref()),
    );
    if resource.encodings.iter().any(|row| row.budget.is_none()) {
        return false;
    }
    match (expected, resource.basis.as_ref()) {
        (Some(text), None) => {
            named.next().map(String::as_str) == Some(text)
                && named.next().is_none()
                && budgets.all(|budget| budget.terms.iter().all(|t| t.kind != TermKind::Basis))
        }
        (None, Some(record)) => {
            let Some(rungs) = ladder else {
                return false;
            };
            let Ok(term) = crate::execute::resource_basis_term(record) else {
                return false;
            };
            named.next().is_none()
                && record.rungs == rungs.len()
                && rungs
                    .last()
                    .is_some_and(|rung| rung.basis == record.largest)
                && budgets.all(|budget| {
                    let mut terms = budget.terms.iter().filter(|t| t.kind == TermKind::Basis);
                    terms.next() == Some(&term) && terms.next().is_none()
                })
        }
        _ => false,
    }
}

// Old documents remain readable, but missing representation budgets or factory
// scenarios/energy offsets are not served as current resource answers. Recompute normally.
fn encoding_reports_are_current(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    if spec
        .task
        .encoding
        .as_ref()
        .is_some_and(|e| e.parallel_factory.is_some() || e.uniform_preparation.is_some())
        && result.resource.as_ref().is_none_or(|r| {
            r.encodings
                .iter()
                .filter(|e| e.encoding == "single-factorization")
                .count()
                != 1
        })
    {
        return false;
    }
    if !crate::resource_allocation::current(ctx, result, spec)
        || !crate::resource_df_allocation::current(ctx, result, spec)
    {
        return false;
    }
    let wants_thc = spec.task.encoding.as_ref().is_some_and(|e| e.thc.is_some());
    if wants_thc
        && result.resource.as_ref().is_none_or(|r| {
            !r.encodings
                .iter()
                .any(|e| e.encoding == "tensor-hypercontraction")
        })
    {
        return false;
    }
    result.resource.as_ref().is_none_or(|r| {
        let df_selected = r
            .df_allocation
            .as_ref()
            .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)));
        let df_enclosed =
            crate::resource_df_allocation::enclosed::selected(r.df_enclosed_allocation.as_ref());
        r.encodings.iter().all(|e| {
            e.budget.is_some()
                && e.factory_optimization.is_none()
                && e.heterogeneous_optimization.is_none()
                && (e.thc_allocation.is_none()
                    || (e.encoding == "tensor-hypercontraction"
                        && crate::resource_thc::allocation::requested(spec).is_some()))
                && crate::resource_precision::current(ctx, e, r.orbitals)
                && crate::resource_precision::enclosure::expected(e, spec)
                && crate::resource_precision::df_enclosure::expected(
                    e,
                    spec,
                    r.df_enclosed_allocation.as_ref(),
                )
                && crate::resource_thc::enclosure::expected(e, spec)
                && crate::resource_thc::precision::widths_match(e, spec)
                && crate::resource_thc::rotation::current(ctx, e, r.orbitals, spec)
                && crate::resource_thc::preparation::current(ctx, e, r.orbitals, r.precision, spec)
                && crate::resource_precision::df::requested_widths_match(
                    e,
                    spec,
                    df_enclosed
                        .map(|c| c.coefficient_bits)
                        .or_else(|| df_selected.map(|c| c.coefficient_bits)),
                    df_enclosed
                        .map(|c| c.rotation_bits)
                        .or_else(|| df_selected.and_then(|c| c.rotation_bits)),
                )
                && crate::resource_rotation::current_enclosed(
                    ctx,
                    e,
                    r.orbitals,
                    spec,
                    r.df_enclosed_allocation.as_ref(),
                )
                && crate::resource_uniform::current_enclosed(
                    ctx,
                    e,
                    r.orbitals,
                    r.precision,
                    spec,
                    r.df_allocation.as_ref(),
                    r.df_enclosed_allocation.as_ref(),
                )
                && e.factory.is_some()
                && crate::resource_factory::current(ctx, e, spec)
                && crate::resource_counts::current(e, r.system_qubits, spec)
                && e.energy_offset.is_some()
                && (e.encoding != "tensor-hypercontraction"
                    || crate::interaction::retained_thc_report_current(e, result, spec)
                    || e.thc_fit.as_ref().is_some_and(|fit| {
                        spec.task
                            .encoding
                            .as_ref()
                            .and_then(|e| e.thc)
                            .is_some_and(|request| {
                                crate::resource_thc::fit_is_current(
                                    fit, request, e.rank, r.orbitals,
                                )
                            })
                    }))
        })
    })
}

/// Old calibrated job claims lack an applicability assessment. Keep archived
/// documents readable, but do not serve them as fresh answers from this build.
fn calibration_is_current(
    ctx: &Ctx,
    result: &CalcResult,
    split: Option<&crate::split_calibration::Prepared>,
) -> bool {
    use qemicore_common::schema::error_term::{CalibrationStatus, ConfidenceBasis};
    if split.is_some_and(|prepared| !crate::split_calibration::current(prepared, result)) {
        return false;
    }
    let current = |term: &qemicore_common::schema::error_term::ErrorTerm| {
        if let Some(prepared) =
            split.filter(|_| term.kind == qemicore_common::schema::error_term::TermKind::Method)
        {
            return term == &prepared.term;
        }
        crate::contract::estimator_is_current(ctx, term, result.energy.correlation)
            && term.basis != ConfidenceBasis::Calibrated
            && term
                .calibration
                .as_ref()
                .is_none_or(|c| c.status != CalibrationStatus::BenchmarkOnly)
    };
    result.unc.terms.iter().all(current)
        && result.plan.contract.as_ref().is_none_or(|c| {
            c.level.calibration.is_some()
                && current(&c.level)
                && c.reference.as_ref().is_none_or(current)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enclosed_uniform_guards_replay_controls_and_require_explicit_route() {
        let ctx = Ctx::new();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
            "task":{"prop":"resource","encoding":{"coefficient_bits":8,"rotation_bits":8,"df_rotation_precision":true,"uniform_preparation":{"root_bits":8,"conditional_bits":8}},
                "active_space":{"selection":"window","electrons":2,"orbitals":2,"diagnostic":"enclosed","construction":"enclosed-hermitian"}}
        })).unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(encoding_reports_are_current(&ctx, &result, &spec));
        for row in &result.resource.as_ref().unwrap().encodings {
            let bytes = crate::resource_uniform::enclosure::workspace_bytes(row.rank).unwrap();
            let exact = Ctx::new().with_memory_limit(bytes);
            let controls = spec
                .task
                .encoding
                .as_ref()
                .unwrap()
                .uniform_preparation
                .unwrap();
            let evidence =
                crate::resource_uniform::enclosure::analyze(&exact, row, 2, controls).unwrap();
            assert_eq!(
                &evidence,
                row.uniform_preparation
                    .as_ref()
                    .unwrap()
                    .enclosure
                    .as_ref()
                    .unwrap()
            );
            assert_eq!(exact.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(bytes - 1);
            assert_eq!(
                crate::resource_uniform::enclosure::analyze(&short, row, 2, controls)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            let owner = exact.reserve_memory(1).unwrap();
            assert_eq!(
                crate::resource_uniform::enclosure::analyze(&exact, row, 2, controls)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            drop(owner);
            assert_eq!(exact.memory().used(), 0);
        }
        for index in 0..2 {
            for mutation in 0..5 {
                let mut bad = result.clone();
                let row = &mut bad.resource.as_mut().unwrap().encodings[index];
                let p = row.uniform_preparation.as_mut().unwrap();
                match mutation {
                    0 => p.enclosure = None,
                    1 => p.enclosure.as_mut().unwrap().branches[0].count.push('0'),
                    2 => p.enclosure.as_mut().unwrap().root.numerator = Some("999".into()),
                    3 => p.enclosure.as_mut().unwrap().combined_minus_ha += 0.125,
                    _ => {
                        p.enclosure.as_mut().unwrap().branches[0]
                            .preparation
                            .failure[1] += 0.125;
                    }
                }
                assert!(
                    !encoding_reports_are_current(&ctx, &bad, &spec),
                    "row {index}, mutation {mutation}"
                );
            }
        }
        let mut absent = spec.clone();
        absent.task.encoding.as_mut().unwrap().uniform_preparation = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &absent));
        let mut cost_only = spec.clone();
        cost_only
            .task
            .encoding
            .as_mut()
            .unwrap()
            .df_rotation_precision = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &cost_only));
        let cost_result = crate::execute(&ctx, &cost_only).unwrap();
        assert!(encoding_reports_are_current(&ctx, &cost_result, &cost_only));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn enclosed_df_report_guards_require_the_requested_route() {
        let ctx = Ctx::new();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
            "task":{"prop":"resource","encoding":{"coefficient_bits":8,"rotation_bits":8,"df_rotation_precision":true},
                "active_space":{"selection":"window","electrons":2,"orbitals":2,"diagnostic":"enclosed","construction":"enclosed-hermitian"}}
        })).unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(encoding_reports_are_current(&ctx, &result, &spec));
        let mut unrequested = spec.clone();
        unrequested
            .task
            .encoding
            .as_mut()
            .unwrap()
            .df_rotation_precision = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &unrequested));
        let mut legacy = spec.clone();
        let a = legacy.task.active_space.as_mut().unwrap();
        a.diagnostic = None;
        a.construction = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &legacy));
        let mut missing = result.clone();
        missing.resource.as_mut().unwrap().encodings[1].df_operator_bound = None;
        assert!(!encoding_reports_are_current(&ctx, &missing, &spec));
        let mut wrong = result.clone();
        let rows = &mut wrong.resource.as_mut().unwrap().encodings;
        rows[0].df_operator_bound = rows[1].df_operator_bound.clone();
        assert!(!encoding_reports_are_current(&ctx, &wrong, &spec));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn enclosed_thc_report_guards_require_the_requested_route() {
        let ctx = Ctx::new();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
            "task":{"prop":"resource","encoding":{"thc":{"rank":3,"max_iterations":0},"coefficient_bits":8,"rotation_bits":8,"thc_rotation_precision":true},
                "active_space":{"selection":"window","electrons":2,"orbitals":2,"diagnostic":"enclosed","construction":"enclosed-hermitian"}}
        })).unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(encoding_reports_are_current(&ctx, &result, &spec));
        let mut cost_only = spec.clone();
        cost_only
            .task
            .encoding
            .as_mut()
            .unwrap()
            .thc_rotation_precision = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &cost_only));
        let mut missing = result.clone();
        missing.resource.as_mut().unwrap().encodings[2].thc_operator_bound = None;
        assert!(!encoding_reports_are_current(&ctx, &missing, &spec));
        let mut wrong = result.clone();
        let rows = &mut wrong.resource.as_mut().unwrap().encodings;
        rows[0].thc_operator_bound = rows[2].thc_operator_bound.clone();
        assert!(!encoding_reports_are_current(&ctx, &wrong, &spec));
        let mut duplicated = result.clone();
        let row = &mut duplicated.resource.as_mut().unwrap().encodings[2];
        row.budget
            .as_mut()
            .unwrap()
            .terms
            .push(row.thc_fit.as_ref().unwrap().replacement_error.clone());
        assert!(!encoding_reports_are_current(&ctx, &duplicated, &spec));
        let mut legacy = spec.clone();
        let a = legacy.task.active_space.as_mut().unwrap();
        a.diagnostic = None;
        a.construction = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &legacy));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn enclosed_thc_preparation_guards_bind_route_controls_and_replacement_budget() {
        let ctx = Ctx::new();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
            "task":{"prop":"resource","encoding":{"thc":{"rank":3,"max_iterations":0},"coefficient_bits":8,"rotation_bits":8,"thc_preparation_bits":8},
                "active_space":{"selection":"window","electrons":2,"orbitals":2,"diagnostic":"enclosed","construction":"enclosed-hermitian"}}
        })).unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(encoding_reports_are_current(&ctx, &result, &spec));
        let mut absent = spec.clone();
        absent.task.encoding.as_mut().unwrap().thc_preparation_bits = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &absent));
        for mutation in 0..5 {
            let mut bad = result.clone();
            let row = &mut bad.resource.as_mut().unwrap().encodings[2];
            match mutation {
                0 => row.thc_preparation.as_mut().unwrap().enclosure = None,
                1 => row.thc_operator_bound = None,
                2 => row.thc_preparation.as_mut().unwrap().register.register_bits = u32::MAX,
                3 => {
                    let base = crate::resource_thc::enclosure::term(
                        row.thc_operator_bound.as_ref().unwrap(),
                    );
                    row.budget.as_mut().unwrap().terms.push(base);
                }
                _ => {
                    let rows = &mut bad.resource.as_mut().unwrap().encodings;
                    rows[0].thc_preparation = rows[2].thc_preparation.clone();
                }
            }
            assert!(
                !encoding_reports_are_current(&ctx, &bad, &spec),
                "mutation {mutation}"
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn enclosed_sf_report_guards_require_the_requested_route() {
        let ctx = Ctx::new();
        let spec: JobSpec = serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
            "task":{"prop":"resource","active_space":{"selection":"window","electrons":2,
                "orbitals":2,"diagnostic":"enclosed","construction":"enclosed-hermitian"}}
        }))
        .unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(encoding_reports_are_current(&ctx, &result, &spec));
        let mut legacy = spec.clone();
        let active = legacy.task.active_space.as_mut().unwrap();
        active.diagnostic = None;
        active.construction = None;
        assert!(!encoding_reports_are_current(&ctx, &result, &legacy));
        let mut missing = result.clone();
        missing.resource.as_mut().unwrap().encodings[0].sf_operator_bound = None;
        assert!(!encoding_reports_are_current(&ctx, &missing, &spec));
        let mut other_row = result.clone();
        let rows = &mut other_row.resource.as_mut().unwrap().encodings;
        rows[1].sf_operator_bound = rows[0].sf_operator_bound.clone();
        assert!(!encoding_reports_are_current(&ctx, &other_row, &spec));
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn retained_uniform_allocation_cache_guards_accept_native_reports() {
        let ctx = Ctx::new();
        let mut spec = JobSpec::from_toml(include_str!(
            "../../../doc/examples/shared-interaction-active.toml"
        ))
        .unwrap();
        spec.task.encoding = Some(serde_json::from_value(serde_json::json!({
            "sf_allocation":{"algorithm_target_ha":100.0,"min_bits":10,"max_bits":11,
                "uniform_preparation":{"min_root_bits":10,"max_root_bits":11,"min_conditional_bits":10,"max_conditional_bits":11}},
            "df_allocation":{"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.01,100.0],"min_bits":10,"max_bits":11,
                "min_rotation_bits":10,"max_rotation_bits":11,
                "uniform_preparation":{"min_root_bits":10,"max_root_bits":11,"min_conditional_bits":10,"max_conditional_bits":11}}
        })).unwrap());
        let spec = crate::settings::canonical_spec(&spec).unwrap();
        let result = crate::execute(&ctx, &spec).unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        assert!(
            crate::resource_allocation::current(&ctx, &result, &spec),
            "SF allocation"
        );
        assert!(
            crate::resource_df_allocation::current(&ctx, &result, &spec),
            "DF allocation"
        );
        retained_omissions_are_bound(&ctx, &result, &spec);
        let resource = result.resource.as_ref().unwrap();
        for row in &resource.encodings {
            assert!(
                crate::resource_precision::current(&ctx, row, resource.orbitals),
                "coefficient {}",
                row.encoding
            );
            assert!(
                crate::resource_rotation::current(&ctx, row, resource.orbitals, &spec),
                "rotation {}",
                row.encoding
            );
            assert!(
                crate::resource_uniform::current(
                    &ctx,
                    row,
                    resource.orbitals,
                    resource.precision,
                    &spec,
                    resource.df_allocation.as_ref()
                ),
                "uniform {}",
                row.encoding
            );
        }
        assert!(
            encoding_reports_are_current(&ctx, &result, &spec),
            "encoding envelope"
        );
        let expected = crate::interaction::cached_input(&ctx, &spec, true).unwrap();
        assert!(
            crate::interaction::is_current(&ctx, &result, expected.as_ref(), &spec),
            "retained provenance"
        );
        assert!(audit::compatible(
            &ctx,
            &spec,
            &result,
            &CacheKey::of(&spec).unwrap()
        ));
        assert_eq!(ctx.memory().used(), 0);
    }

    fn retained_omissions_are_bound(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) {
        for case in 0..4 {
            let mut altered = result.clone();
            let resource = altered.resource.as_mut().unwrap();
            match case {
                0 => resource.budget_omits.clear(),
                1 => resource.budget.as_mut().unwrap().omitted.clear(),
                2 => {
                    resource.budget_omits.clear();
                    resource.budget.as_mut().unwrap().omitted.clear();
                }
                _ => resource
                    .encodings
                    .iter_mut()
                    .find(|row| row.encoding == "double-factorization")
                    .unwrap()
                    .budget
                    .as_mut()
                    .unwrap()
                    .omitted
                    .clear(),
            }
            assert!(
                !crate::resource_df_allocation::current(ctx, &altered, spec),
                "accepted changed omission contract {case}"
            );
        }
    }

    /// Remove every basis-incompleteness term from one budget.
    fn without_basis_terms(budget: &mut qemicore_common::schema::error_term::Budget) {
        budget
            .terms
            .retain(|t| t.kind != qemicore_common::schema::error_term::TermKind::Basis);
    }

    /// The sentence a build before the ladder term existed wrote in its place.
    const RETIRED_BASIS_OMISSION: &str = "basis-set incompleteness — owned by the basis layer and \
                                          composed from there, not here";

    /// **A ladder's resource result is current only with its own basis term.**
    ///
    /// The term is a function of the record beside it, so every way the two
    /// can come apart — in the resource-level budget or in one encoding's —
    /// must make the document stale. Case 0 is the document a build before
    /// the term existed wrote for this same request: no record, no term, the
    /// retired omission sentence and no omissions in the budget.
    ///
    /// The guard is called directly on each stale variant, and the document
    /// that carries the term goes through the store as well: served when
    /// current, recomputed when it is the older shape. The requests that
    /// compose no term make the same round trip in the next test.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one document through every stale variant and the store round trip"
    )]
    fn a_ladder_resource_result_is_current_only_with_its_own_basis_term() {
        use qemicore_common::schema::error_term::TermKind;
        const RETIRED: &str = RETIRED_BASIS_OMISSION;
        let job = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                "method":{"method":"MP2","basis":"cc-pV[DT]Z"},
                "task":{"prop":"resource"},
                "engine":{"cholesky_threshold":1e-4}}"#,
        )
        .expect("spec");
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().expect("store");
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).expect("first");
        assert!(fresh.error.is_none(), "{:?}", fresh.error);
        assert!(!fresh.run.cached);
        let resource = fresh.resource.as_ref().expect("resource");
        assert!(resource.basis.is_some());
        assert!(resource.encodings.len() >= 2);
        assert!(resource_basis_is_current(&fresh, &job));
        // What the store holds reads back as the same estimate and is still
        // current: the re-derived term survives the document's round trip.
        let key = CacheKey::of(&job).expect("key");
        let read = store.lookup(&key).expect("lookup").expect("stored");
        assert_eq!(read.resource, fresh.resource);
        assert!(resource_basis_is_current(&read, &job));
        // And it is served. It was not before the classical method term was
        // scaled by the correlation energy the result reports: the executor
        // used the largest rung's, the calibration guard re-derives the term
        // from the extrapolated one, and no correlated ladder's document was
        // ever found current — this request's or the energy job's below.
        assert!(calibration_is_current(&ctx, &read, None));
        let second = execute_cached(&ctx, &job, Some(&mut store)).expect("second");
        assert!(
            second.run.cached,
            "a current ladder document was not served"
        );
        assert_eq!(second.resource, fresh.resource);
        assert_eq!(second.unc, fresh.unc);
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        energy.engine.cholesky_threshold = None;
        let mut energies = SqliteStore::in_memory().expect("store");
        let first = execute_cached(&ctx, &energy, Some(&mut energies)).expect("energy");
        assert!(
            first.error.is_none() && !first.run.cached,
            "{:?}",
            first.error
        );
        let again = execute_cached(&ctx, &energy, Some(&mut energies)).expect("energy again");
        assert!(
            again.run.cached,
            "a ladder's energy document was not served"
        );
        assert_eq!(again.unc, first.unc);

        let stale = |case: usize| {
            let mut stale = fresh.clone();
            let r = stale.resource.as_mut().unwrap();
            match case {
                0 => {
                    r.basis = None;
                    without_basis_terms(r.budget.as_mut().unwrap());
                    for row in &mut r.encodings {
                        without_basis_terms(row.budget.as_mut().unwrap());
                    }
                    r.budget_omits.push(RETIRED.into());
                    r.budget.as_mut().unwrap().omitted.clear();
                }
                1 => r.basis = None,
                2 => without_basis_terms(r.budget.as_mut().unwrap()),
                3 => without_basis_terms(r.encodings[1].budget.as_mut().unwrap()),
                4 => {
                    let terms = &mut r.encodings[0].budget.as_mut().unwrap().terms;
                    let term = terms
                        .iter()
                        .find(|t| t.kind == TermKind::Basis)
                        .unwrap()
                        .clone();
                    terms.push(term);
                }
                5 => r.basis.as_mut().unwrap().correlation_gap_ha *= 2.0,
                6 => r.basis.as_mut().unwrap().largest = "cc-pVQZ".into(),
                7 => r.basis.as_mut().unwrap().rungs = 3,
                8 => {
                    for term in &mut r.budget.as_mut().unwrap().terms {
                        if term.kind == TermKind::Basis {
                            term.plus = term.minus;
                        }
                    }
                }
                9 => r.basis.as_mut().unwrap().reference_residual_ha = -1e-3,
                10 => r.budget.as_mut().unwrap().omitted.clear(),
                _ => r.budget_omits.push(RETIRED.into()),
            }
            stale
        };
        for case in 0..12 {
            assert!(
                !resource_basis_is_current(&stale(case), &job),
                "case {case} was accepted"
            );
        }
        store.record(&key, &stale(0), None).expect("record");
        let again = execute_cached(&ctx, &job, Some(&mut store)).expect("third");
        assert!(!again.run.cached, "a document without the term was served");
        assert_eq!(again.resource, fresh.resource);

        // The record belongs to the request that ran the ladder: the same
        // document is not an answer in one basis, or for a reference ladder.
        for (method, basis) in [("MP2", "cc-pVTZ"), ("RHF", "cc-pV[DT]Z")] {
            let mut other = job.clone();
            other.method.method = method.into();
            other.method.basis = basis.into();
            assert!(
                !resource_basis_is_current(&fresh, &other),
                "{method}/{basis}"
            );
        }
    }

    /// **A current resource document is served; an older one is recomputed.**
    ///
    /// Through the store, on the two requests that compose no term: a
    /// Hartree–Fock ladder and one basis set. The second run is a hit, so the
    /// miss that follows is this guard's. What is then put in the store is
    /// the document an earlier build wrote for the same request — no
    /// omissions inside the resource-level budget, which therefore offered a
    /// total, and the retired basis sentence — and the next run must compute
    /// again and return the current estimate.
    #[test]
    fn a_current_resource_document_is_served_and_an_older_one_recomputed() {
        for (basis, omission) in [
            (
                "cc-pV[DT]Z",
                crate::execute::resource_basis_omission(true, false, false),
            ),
            (
                "STO-3G",
                crate::execute::resource_basis_omission(false, false, false),
            ),
        ] {
            let omission = omission.expect("these requests compose no term");
            let job = JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
                    "method":{{"method":"RHF","basis":"{basis}"}},
                    "task":{{"prop":"resource"}},
                    "engine":{{"cholesky_threshold":1e-4}}}}"#
            ))
            .expect("spec");
            let ctx = Ctx::new();
            let mut store = SqliteStore::in_memory().expect("store");
            let fresh = execute_cached(&ctx, &job, Some(&mut store)).expect("first");
            assert!(fresh.error.is_none(), "{basis}: {:?}", fresh.error);
            assert!(!fresh.run.cached, "{basis}");
            let hit = execute_cached(&ctx, &job, Some(&mut store)).expect("second");
            assert!(
                hit.run.cached,
                "{basis}: the current document must be served"
            );
            assert_eq!(hit.resource, fresh.resource, "{basis}");

            let mut older = fresh.clone();
            let r = older.resource.as_mut().unwrap();
            let named = r
                .budget_omits
                .iter_mut()
                .find(|text| text.as_str() == omission)
                .unwrap_or_else(|| panic!("{basis}: the omission is not named"));
            *named = RETIRED_BASIS_OMISSION.into();
            let budget = r.budget.as_mut().unwrap();
            budget.omitted.clear();
            // The shape this slice retires: a partial budget with a total.
            assert!(budget.total().0.is_finite() && budget.basis().is_some());
            for row in &mut r.encodings {
                for text in &mut row.budget.as_mut().unwrap().omitted {
                    if text.as_str() == omission {
                        *text = RETIRED_BASIS_OMISSION.into();
                    }
                }
            }
            assert!(!resource_basis_is_current(&older, &job), "{basis}");
            let key = CacheKey::of(&job).expect("key");
            store.record(&key, &older, None).expect("record");
            let again = execute_cached(&ctx, &job, Some(&mut store)).expect("third");
            assert!(!again.run.cached, "{basis}: an older document was served");
            assert_eq!(again.resource, fresh.resource, "{basis}");
            let budget = again.resource.as_ref().unwrap().budget.as_ref().unwrap();
            assert!(budget.total().0.is_nan() && budget.basis().is_none());
            // And what replaced it in the store is served again.
            assert!(
                execute_cached(&ctx, &job, Some(&mut store))
                    .expect("fourth")
                    .run
                    .cached,
                "{basis}"
            );
        }
    }

    /// One basis composes no term, and its document says so in one sentence
    /// that the budget itself carries.
    #[test]
    fn a_single_basis_resource_result_is_current_only_with_its_omission() {
        let job = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                "method":{"method":"RHF","basis":"STO-3G"},
                "task":{"prop":"resource"},
                "engine":{"cholesky_threshold":1e-4}}"#,
        )
        .expect("spec");
        let fresh = crate::execute(&Ctx::new(), &job).expect("run");
        assert!(fresh.error.is_none(), "{:?}", fresh.error);
        assert!(resource_basis_is_current(&fresh, &job));
        let resource = fresh.resource.as_ref().unwrap();
        assert!(resource.basis.is_none());
        let named: Vec<_> = resource
            .budget_omits
            .iter()
            .filter(|s| s.starts_with(qemicore_resource::budget::BASIS_OMISSION_PREFIX))
            .collect();
        assert_eq!(named.len(), 1);
        assert_eq!(
            Some(named[0].as_str()),
            crate::execute::resource_basis_omission(false, false, false)
        );
        for case in 0..4 {
            let mut stale = fresh.clone();
            let r = stale.resource.as_mut().unwrap();
            match case {
                // What a build before this convention wrote.
                0 => r.budget.as_mut().unwrap().omitted.clear(),
                1 => r
                    .budget_omits
                    .retain(|s| !s.starts_with(qemicore_resource::budget::BASIS_OMISSION_PREFIX)),
                2 => {
                    let term = qemicore_resource::budget::basis_incompleteness(
                        1e-3, 1e-3, 1e-3, 2, "cc-pVTZ",
                    )
                    .unwrap();
                    r.encodings[0].budget.as_mut().unwrap().terms.push(term);
                }
                _ => {
                    r.basis = Some(qemicore_common::schema::result::ResourceBasisInfo {
                        largest: "STO-3G".into(),
                        rungs: 2,
                        reference_residual_ha: 0.0,
                        correlation_gap_ha: 0.0,
                        correlation_residual_ha: 0.0,
                    });
                }
            }
            assert!(
                !resource_basis_is_current(&stale, &job),
                "case {case} was accepted"
            );
        }
        // A job with no resource block has nothing to check.
        let energy = spec("STO-3G");
        let result = crate::execute(&Ctx::new(), &energy).expect("run");
        assert!(resource_basis_is_current(&result, &energy));
    }

    fn spec(basis: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
                "method":{{"method":"RHF","basis":"{basis}"}}}}"#
        ))
        .expect("spec")
    }

    /// **A hit returns the same numbers as a fresh run.**
    ///
    /// The property the whole feature rests on. Everything about the
    /// calculation must be identical; only the fields describing *this
    /// invocation* may differ.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "a cache hit must be the same number, not a nearby one; a tolerance would pass on a store that lost bits"
    )]
    fn a_cache_hit_returns_the_same_calculation() {
        let mut store = SqliteStore::in_memory().expect("store");
        let job = spec("STO-3G");

        let fresh = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("first");
        assert!(!fresh.run.cached, "the first run cannot be a hit");
        assert_eq!(store.len().expect("len"), 1);

        let hit = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("second");
        assert!(hit.run.cached, "the second run must be a hit");

        assert_eq!(fresh.energy.total, hit.energy.total);
        assert_eq!(fresh.run.id, hit.run.id);
        assert_eq!(fresh.props, hit.props);
        assert_eq!(fresh.symmetry, hit.symmetry);
        assert_eq!(store.len().expect("len"), 1, "a hit must not insert again");
    }

    /// **Rule 1: the key is the resolved spec.**
    ///
    /// A sparse document and the same document with a default spelled out are
    /// one calculation, so the second must hit the first. Keyed on the submitted
    /// document they would be two entries, and the cache would miss on exactly
    /// the pairs it exists to catch.
    #[test]
    fn a_default_spelled_out_hits_the_sparse_entry() {
        let mut store = SqliteStore::in_memory().expect("store");
        let default_convergence = qemicore_scf::ScfSettings::default().convergence;
        let explicit = JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
                 "method":{{"method":"RHF","basis":"STO-3G"}},
                 "engine":{{"convergence":{default_convergence}}}}}"#
        ))
        .expect("spec");

        execute_cached(&Ctx::new(), &spec("STO-3G"), Some(&mut store)).expect("first");
        let hit = execute_cached(&Ctx::new(), &explicit, Some(&mut store)).expect("second");

        assert!(
            hit.run.cached,
            "spelling out a compiled default must not miss the cache"
        );
        assert_eq!(store.len().expect("len"), 1);
    }

    /// **Rule 2: a different engine version does not hit.**
    ///
    /// A result computed by a build whose numerics have since changed must not
    /// be served to a later one. The whole cache invalidating on release is the
    /// price, and it is the right one: a wrong answer arriving instantly and
    /// with provenance is worse than no cache at all.
    #[test]
    fn a_different_engine_version_is_a_miss() {
        let mut store = SqliteStore::in_memory().expect("store");
        let job = spec("STO-3G");
        let key = CacheKey::of(&job).expect("key");
        let result = crate::execute(&Ctx::new(), &job).expect("run");
        store.record(&key, &result, None).expect("record");

        let future = CacheKey {
            spec_hash: key.spec_hash.clone(),
            engine_version: "99.0.0".into(),
        };
        assert!(
            store.lookup(&future).expect("lookup").is_none(),
            "a result from another engine version must not be served"
        );
        assert!(store.lookup(&key).expect("lookup").is_some());
    }

    /// A different calculation is a miss.
    #[test]
    fn a_different_job_is_a_miss() {
        let mut store = SqliteStore::in_memory().expect("store");
        execute_cached(&Ctx::new(), &spec("STO-3G"), Some(&mut store)).expect("first");
        let other = execute_cached(&Ctx::new(), &spec("6-31G"), Some(&mut store)).expect("second");
        assert!(!other.run.cached);
        assert_eq!(store.len().expect("len"), 2);
    }

    /// **No store configured is not an error.**
    ///
    /// The library must run correctly with none, so the `None` path
    /// is exactly `execute` and costs nothing.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the no-store path must be exactly `execute`, not approximately it"
    )]
    fn no_store_is_the_uncached_path() {
        let job = spec("STO-3G");
        let without = execute_cached(&Ctx::new(), &job, None).expect("run");
        let direct = crate::execute(&Ctx::new(), &job).expect("run");
        assert_eq!(without.energy.total, direct.energy.total);
        assert!(!without.run.cached);
    }

    /// A failed calculation is not cached.
    ///
    /// Failures are frequently about the environment rather than the chemistry —
    /// a memory ceiling, a cancellation — and serving one from a cache would
    /// make a fixed machine look permanently broken.
    #[test]
    fn a_failure_is_not_stored() {
        let mut store = SqliteStore::in_memory().expect("store");
        let bad = spec("no-such-basis");
        let key = CacheKey::of(&bad).expect("key");
        let result = crate::execute(&Ctx::new(), &bad).expect("a refusal is a result");
        assert_eq!(result.status, qemicore_common::schema::result::Status::Fail);

        store.record(&key, &result, None).expect("record");
        assert_eq!(
            store.len().expect("len"),
            0,
            "a failure must not be served from a cache"
        );
    }
}
