//! The SQLite campaign container.
//!
//! The third of the three containers, and the one a 10⁴-job
//! campaign needs: a directory of a million TOML files is the wrong answer, and
//! a JSON sidecar per job is the same answer with more inodes.
//!
//! # The rule this container is built to obey
//!
//! **The struct is canonical and every container is a view.**
//! TOML, JSON and SQLite are three renderings of one schema, never three
//! parsers. Nothing here re-implements a field of [`JobSpec`] or
//! [`CalcResult`] — the `payload` columns hold the canonical serde JSON, and
//! everything else in a row is derived from it on the way in.
//!
//! That is what makes round-trip testing meaningful: a spec written
//! here and read back must be the *same spec*, because there is only one
//! definition of what a spec is.
//!
//! # Hot columns plus payload, and why
//!
//! Each row carries indexed columns for what campaigns actually filter and sort
//! on — method, basis, status, formula — and a `payload` column holding the
//! full canonical JSON. Schema evolution then never requires migrating
//! historical rows: a reader that wants a field the columns do not have reads
//! the payload, and a spec written by a newer version is still readable.
//!
//! The derived columns are a **cache of the payload, never a second source of
//! truth**. Every read reconstructs from `payload`; the columns exist for `WHERE`
//! clauses. Any code that read a value from a column instead of the payload
//! would be the beginning of two definitions of a job.
//!
//! # Scope boundary, stated because it is the failure mode
//!
//! This holds job specs, queue state, and *small* results. Bulk arrays — MO
//! coefficients, densities, RDMs, cube grids — do not belong here and are not
//! written here. A campaign database that inlines a million coefficient
//! matrices as blobs is slow, unqueryable, and impossible to fetch partially.
//! `arrays_ref` exists to point at a sidecar by content hash; nothing populates
//! it yet, and that is honest rather than pending.

use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;

/// `PRAGMA application_id`, so the file identifies itself.
///
/// `0x514D4351` is `"QMCQ"` in ASCII. Without it a campaign database is an
/// anonymous SQLite file, and `file(1)` — plus every backup and forensics tool —
/// can say only "SQLite 3.x database". With it, the container is recognizable
/// without opening the schema.
pub const APPLICATION_ID: i32 = 0x514D_4351;

/// `PRAGMA user_version`: the container schema version.
///
/// Separate from the `job/0.x` and `result/0.x` document schemas on purpose.
/// This one versions the *table layout*; those version the payloads. They move
/// independently, and conflating them would force a container migration every
/// time a result gained a field.
///
/// Version 2 added the queryable half of the store: derived columns on both result
/// tables, the index module's `unc_term`, and the `finished_result` view that
/// unions the campaign's results with the store's. It is the first version that
/// needed a migration, implemented by the internal `migrate` function.
pub const SCHEMA_VERSION: i32 = 2;

/// Where a job is in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    /// Not yet claimed.
    Pending,
    /// Claimed by a worker and in flight.
    Running,
    /// Finished; a result row exists.
    Done,
    /// Finished badly; a result row exists carrying the structured error.
    Failed,
}

impl JobStatus {
    /// The string stored in the `status` column.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    /// Parse from the stored string.
    ///
    /// Deliberately not `FromStr`: that trait's `Err` would have to be a type,
    /// and the only failure here is "not one of four words", which `Option`
    /// says exactly. An unrecognized value means the file was written by
    /// something else.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "pending" => Some(Self::Pending),
            "running" => Some(Self::Running),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// One job as the container stores it.
#[derive(Debug, Clone)]
pub struct Job {
    /// Row id, assigned on insert.
    pub id: i64,
    /// The canonical specification, reconstructed from the payload.
    pub spec: JobSpec,
    /// Lifecycle state.
    pub status: JobStatus,
}

/// An open campaign container.
pub struct Campaign {
    connection: Connection,
}

impl std::fmt::Debug for Campaign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Campaign").finish_non_exhaustive()
    }
}

impl Campaign {
    /// Open a container, creating and initializing it if absent.
    ///
    /// Persistent files use write-ahead logging: readers retain their snapshot
    /// while one writer commits. Close all connections before copying only the
    /// main database file; live `-wal`/`-shm` sidecars must not be discarded.
    ///
    /// # Errors
    /// Returns [`QError::Io`] if the file cannot be opened, and
    /// [`QError::InvalidInput`] if it is a SQLite database belonging to some
    /// other application, or a container written by a newer schema version.
    pub fn open(path: &Path) -> Result<Self> {
        let connection = Connection::open(path).map_err(|e| sql_error("open", &e))?;
        let mut campaign = Self { connection };
        campaign.initialize(path)?;
        campaign.configure_journal()?;
        Ok(campaign)
    }

    /// An in-memory container, for tests.
    ///
    /// # Errors
    /// Returns [`QError::Io`] if SQLite refuses to open an in-memory database.
    pub fn in_memory() -> Result<Self> {
        let connection = Connection::open_in_memory().map_err(|e| sql_error("open", &e))?;
        let mut campaign = Self { connection };
        campaign.initialize(Path::new(":memory:"))?;
        Ok(campaign)
    }

    fn initialize(&mut self, path: &Path) -> Result<()> {
        // Foreign-key enforcement must be enabled outside the transaction.
        self.connection
            .execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(|e| sql_error("enable foreign keys", &e))?;
        // Hold the initialization lock through inspection, migration and
        // backfill. A failed open must not stamp or partially migrate a file.
        let transaction = self
            .connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| sql_error("begin initialization", &e))?;
        let existing: i32 = transaction
            .query_row("PRAGMA application_id", [], |row| row.get(0))
            .map_err(|e| sql_error("read application_id", &e))?;

        // A fresh database reports 0, but so do untagged databases belonging
        // to other applications. Only an empty, unversioned file is adoptable.
        if existing != 0 && existing != APPLICATION_ID {
            return Err(QError::InvalidInput {
                field: "campaign".into(),
                message: format!(
                    "{} is a SQLite database belonging to another application \
                     (application_id {existing:#x}, expected {APPLICATION_ID:#x}); \
                     refusing to write campaign tables into it",
                    path.display()
                ),
            });
        }

        let version: i32 = transaction
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .map_err(|e| sql_error("read user_version", &e))?;
        if existing == 0 {
            let populated: bool = transaction
                .query_row("SELECT EXISTS(SELECT 1 FROM sqlite_master)", [], |row| {
                    row.get(0)
                })
                .map_err(|e| sql_error("inspect untagged database", &e))?;
            if version != 0 || populated {
                return Err(QError::InvalidInput {
                    field: "campaign".into(),
                    message: format!(
                        "{} is an untagged SQLite database with an existing schema or \
                         user_version; refusing to adopt it as a campaign",
                        path.display()
                    ),
                });
            }
        }
        check_version(version, SCHEMA_VERSION, path)?;

        // Order matters and is not arbitrary. `migrate` widens tables that
        // already exist, so it runs while they still have their old shape;
        // `create_schema` then adds whatever is wholly new and stamps the
        // version; `backfill` fills the widened columns of rows written before
        // they existed. None of these changes becomes visible unless all three
        // succeed and the transaction commits.
        migrate(&transaction, version, path)?;
        create_schema(&transaction)?;
        backfill(&transaction, version, path)?;
        transaction
            .commit()
            .map_err(|e| sql_error("commit initialization", &e))?;
        Ok(())
    }

    fn configure_journal(&self) -> Result<()> {
        // SQLite reports an empty filename for anonymous temporary/in-memory
        // databases. They retain their native journal; only persistent files
        // need shared WAL state. Unknown/non-UTF8 paths still attempt WAL.
        if self.connection.path() == Some("") {
            return Ok(());
        }
        // Journal-mode changes cannot run inside the migration transaction.
        // Ownership checks and migration must succeed before this persistent
        // setting can touch a file; refused foreign databases remain unchanged.
        let mode: String = self
            .connection
            .query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))
            .map_err(|e| sql_error("enable write-ahead logging", &e))?;
        if mode != "wal" {
            return Err(QError::Io {
                path: "campaign".into(),
                message: format!("write-ahead logging was requested but SQLite retained {mode:?}"),
            });
        }
        Ok(())
    }

    /// Add a job, returning its row id.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the spec cannot be serialized, and
    /// [`QError::Io`] on a database error.
    pub fn add(&self, spec: &JobSpec) -> Result<i64> {
        let payload = serde_json::to_string(spec).map_err(|e| QError::Internal {
            location: "Campaign::add".into(),
            message: format!("a job spec that deserialized will not serialize: {e}"),
        })?;
        // Derived columns, all from the payload that was just written. They are
        // a query cache; `get` never reads them.
        let method = spec.method.method.clone();
        let basis = spec.method.basis.clone();
        let prop = spec.task.prop.clone();
        let formula = spec.mol.geom.clone();
        // Hashed **after resolution**, which is the whole discipline. `execute`
        // resolves the spec against the compiled defaults and hashes the result,
        // so a sparse document and the same document with `engine.convergence`
        // spelled out at its default are one calculation with one run id.
        //
        // The first version of this line hashed the *submitted* spec, under a
        // comment claiming it matched the run id "by construction" — it did not,
        // and a cache keyed on it would have forked in exactly the place the
        // resolve-then-hash rule exists to prevent forking. The comment asserting
        // correctness is what would have carried a reviewer past it.
        //
        // `run.id` is `ContentHash::short()`, the first eight hex characters of
        // this, so the relationship between the two is a prefix and is tested.
        let hash = crate::settings::canonical_spec(spec)?
            .content_hash()?
            .to_string();

        self.connection
            .execute(
                "INSERT INTO job (formula, method, basis, prop, status, spec_hash, payload)
                 VALUES (?1, ?2, ?3, ?4, 'pending', ?5, ?6)",
                params![formula, method, basis, prop, hash, payload],
            )
            .map_err(|e| sql_error("add job", &e))?;
        Ok(self.connection.last_insert_rowid())
    }

    /// Read one job back.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the row's payload is not a valid job
    /// spec, which means the file was edited by something other than this code.
    pub fn get(&self, id: i64) -> Result<Option<Job>> {
        let row: Option<(String, String)> = self
            .connection
            .query_row(
                "SELECT payload, status FROM job WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|e| sql_error("get job", &e))?;

        let Some((payload, status)) = row else {
            return Ok(None);
        };
        // Reconstructed from the payload, never assembled from the derived
        // columns — the whole point of principle 1.
        let spec = JobSpec::from_json(&payload)?;
        Ok(Some(Job {
            id,
            spec,
            // A status this build does not know is a container from a newer
            // build or a corrupt row; either is refused rather than read as
            // "pending", which would run the job again.
            status: JobStatus::parse(&status).ok_or_else(|| QError::InvalidInput {
                field: "job.status".into(),
                message: format!(
                    "job {id} has status {status:?}, which this build does not recognise"
                ),
            })?,
        }))
    }

    /// Every job with the given status, in insertion order.
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error, or [`QError::InvalidInput`]
    /// if any payload does not parse.
    pub fn with_status(&self, status: JobStatus) -> Result<Vec<Job>> {
        let mut statement = self
            .connection
            .prepare("SELECT id, payload FROM job WHERE status = ?1 ORDER BY id")
            .map_err(|e| sql_error("prepare", &e))?;
        let rows = statement
            .query_map(params![status.as_str()], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|e| sql_error("query", &e))?;

        let mut jobs = Vec::new();
        for row in rows {
            let (id, payload) = row.map_err(|e| sql_error("read row", &e))?;
            jobs.push(Job {
                id,
                spec: JobSpec::from_json(&payload)?,
                status,
            });
        }
        Ok(jobs)
    }

    /// Record a finished job's result and move it out of the queue.
    ///
    /// Both writes happen in one transaction. A result row without its status
    /// update is a job that reruns forever; a status update without its result
    /// is a job reported done with nothing to show. Neither is recoverable by
    /// inspection, so neither is allowed to happen alone.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the result cannot be serialized and
    /// [`QError::Io`] on a database error.
    pub fn finish(&mut self, job_id: i64, result: &CalcResult) -> Result<()> {
        let payload = result.to_json()?;
        let status = match result.status {
            qemicore_common::schema::result::Status::Fail => JobStatus::Failed,
            _ => JobStatus::Done,
        };
        let transaction = self
            .connection
            .transaction()
            .map_err(|e| sql_error("begin", &e))?;
        // The derived columns of the queryable half, written on the same
        // statement as the payload they come from, so a row can never carry an
        // index of a different result than the one it stores.
        let index = super::index::indexed(result);
        let mut parameters: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::from(job_id),
            rusqlite::types::Value::from(status.as_str().to_owned()),
            rusqlite::types::Value::from(result.energy.total),
            rusqlite::types::Value::from(i64::from(result.diag.converged)),
            rusqlite::types::Value::from(payload),
            rusqlite::types::Value::from(result.run.version.clone()),
            rusqlite::types::Value::from(outcome(result).to_owned()),
        ];
        parameters.extend(index);
        transaction
            .execute(
                &format!(
                    "INSERT OR REPLACE INTO result
                     (job_id, status, e_total, converged, payload, arrays_ref, \
                      engine_version, outcome, {})
                 VALUES (?1, ?2, ?3, ?4, ?5, NULL, ?6, ?7, {})",
                    super::index::names(super::index::INDEX_COLUMNS),
                    super::index::placeholders(super::index::INDEX_COLUMNS, 8),
                ),
                rusqlite::params_from_iter(parameters),
            )
            .map_err(|e| sql_error("insert result", &e))?;
        let hash: String = transaction
            .query_row(
                "SELECT spec_hash FROM job WHERE id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .map_err(|e| sql_error("read spec hash", &e))?;
        write_terms(&transaction, &hash, &result.run.version, result)?;
        transaction
            .execute(
                "UPDATE job SET status = ?1 WHERE id = ?2",
                params![status.as_str(), job_id],
            )
            .map_err(|e| sql_error("update job", &e))?;
        transaction.commit().map_err(|e| sql_error("commit", &e))?;
        Ok(())
    }

    /// Read a finished job's result back.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the stored payload does not parse.
    pub fn result(&self, job_id: i64) -> Result<Option<CalcResult>> {
        let payload: Option<String> = self
            .connection
            .query_row(
                "SELECT payload FROM result WHERE job_id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| sql_error("get result", &e))?;
        payload
            .map(|text| {
                serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
                    field: "campaign.result".into(),
                    message: format!("stored result payload does not parse: {e}"),
                })
            })
            .transpose()
    }

    /// Mark a pending job as running; an already transitioned row is a no-op.
    ///
    /// This compatibility API does not report ownership. Executors must use
    /// [`Self::try_claim`] and execute only when it returns `true`.
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error.
    pub fn claim(&self, job_id: i64) -> Result<()> {
        self.try_claim(job_id).map(|_| ())
    }

    /// Atomically claim a pending job, reporting whether this caller won.
    ///
    /// Returns `false` for missing or non-pending rows, including rows claimed
    /// since the caller read its pending list. No other state is changed.
    /// This is a state transition, not a worker lease or crash-recovery token.
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error.
    pub fn try_claim(&self, job_id: i64) -> Result<bool> {
        let changed = self
            .connection
            .execute(
                "UPDATE job SET status = 'running' WHERE id = ?1 AND status = 'pending'",
                params![job_id],
            )
            .map_err(|e| sql_error("claim", &e))?;
        Ok(changed == 1)
    }

    /// The open connection, for [`crate::query`].
    ///
    /// Read-only by convention: the query layer never writes, and giving it the
    /// connection rather than duplicating the open-and-guard sequence is what
    /// keeps `application_id`, the version check and the migration on one path.
    pub(crate) fn connection(&self) -> &Connection {
        &self.connection
    }

    /// Transfer the already guarded/configured handle to the shared store.
    pub(crate) fn into_connection(self) -> Connection {
        self.connection
    }

    /// How many jobs are in each state.
    ///
    /// # Errors
    /// Returns [`QError::Io`] on a database error.
    pub fn count(&self, status: JobStatus) -> Result<usize> {
        let n: i64 = self
            .connection
            .query_row(
                "SELECT COUNT(*) FROM job WHERE status = ?1",
                params![status.as_str()],
                |row| row.get(0),
            )
            .map_err(|e| sql_error("count", &e))?;
        Ok(usize::try_from(n).unwrap_or(0))
    }
}

/// Create every table, index and view this schema version defines.
///
/// Shared by the campaign container and by [`crate::store::SqliteStore`], which
/// is not a convenience: the design asks for one file holding a campaign's inputs,
/// queue *and* results, so there is one schema and both openers must produce all
/// of it. A store that created only its own table would leave a file whose
/// `finished_result` view referenced a table that was not there.
///
/// # Errors
/// Returns [`QError::Io`] when SQLite refuses a statement.
pub(crate) fn create_schema(connection: &Connection) -> Result<()> {
    let index = super::index::declarations(super::index::INDEX_COLUMNS);
    let result_only = super::index::declarations(super::index::RESULT_ONLY_COLUMNS);
    connection
        .execute_batch(&format!(
            "PRAGMA application_id = {APPLICATION_ID};
                 PRAGMA user_version = {SCHEMA_VERSION};
                 PRAGMA foreign_keys = ON;
                 CREATE TABLE IF NOT EXISTS job (
                     id          INTEGER PRIMARY KEY,
                     formula     TEXT    NOT NULL,
                     method      TEXT    NOT NULL,
                     basis       TEXT    NOT NULL,
                     prop        TEXT    NOT NULL,
                     status      TEXT    NOT NULL DEFAULT 'pending',
                     spec_hash   TEXT    NOT NULL,
                     payload     TEXT    NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS result (
                     job_id      INTEGER PRIMARY KEY REFERENCES job(id),
                     status      TEXT    NOT NULL,
                     e_total     REAL,
                     converged   INTEGER,
                     payload     TEXT    NOT NULL,
                     arrays_ref  TEXT{result_only}{index}
                 );
                 CREATE TABLE IF NOT EXISTS cached_result (
                     spec_hash      TEXT NOT NULL,
                     engine_version TEXT NOT NULL,
                     status         TEXT NOT NULL,
                     e_total        REAL,
                     payload        TEXT NOT NULL,
                     of_record      TEXT{index},
                     PRIMARY KEY (spec_hash, engine_version)
                 );
                 CREATE TABLE IF NOT EXISTS cached_spec (
                     spec_hash      TEXT NOT NULL,
                     engine_version TEXT NOT NULL,
                     payload        TEXT NOT NULL,
                     PRIMARY KEY (spec_hash, engine_version)
                 );
                 CREATE TABLE IF NOT EXISTS unc_term (
                     spec_hash      TEXT    NOT NULL,
                     engine_version TEXT    NOT NULL,
                     ordinal        INTEGER NOT NULL,
                     kind           TEXT,
                     minus          REAL    NOT NULL,
                     plus           REAL    NOT NULL,
                     confidence     TEXT,
                     coverage       REAL,
                     source         TEXT,
                     PRIMARY KEY (spec_hash, engine_version, ordinal)
                 );
                 CREATE INDEX IF NOT EXISTS job_status  ON job(status);
                 CREATE INDEX IF NOT EXISTS job_method  ON job(method, basis);
                 CREATE INDEX IF NOT EXISTS job_hash    ON job(spec_hash);
                 CREATE INDEX IF NOT EXISTS cached_result_hash ON cached_result(spec_hash);
                 CREATE INDEX IF NOT EXISTS cached_result_unc  ON cached_result(unc_total);
                 CREATE INDEX IF NOT EXISTS result_unc         ON result(unc_total);
                 CREATE INDEX IF NOT EXISTS unc_term_kind      ON unc_term(kind);
                 CREATE VIEW IF NOT EXISTS finished_result AS
                     SELECT j.spec_hash      AS spec_hash,
                            r.engine_version AS engine_version,
                            'campaign'       AS origin,
                            r.outcome        AS status,
                            r.level          AS level,
                            r.method         AS method,
                            r.basis          AS basis,
                            r.formula        AS formula,
                            r.e_total        AS e_total,
                            r.e_corr         AS e_corr,
                            r.unc_total      AS unc_total,
                            r.unc_confidence AS unc_confidence,
                            r.dominant       AS dominant,
                            r.experiment     AS experiment,
                            r.run_id         AS run_id,
                            r.wall_seconds   AS wall_seconds,
                            NULL             AS of_record
                     FROM result r JOIN job j ON j.id = r.job_id
                     UNION ALL
                     SELECT spec_hash, engine_version, 'store', status, level,
                            method, basis, formula, e_total, e_corr, unc_total,
                            unc_confidence, dominant, experiment, run_id,
                            wall_seconds, of_record
                     FROM cached_result;"
        ))
        .map_err(|e| sql_error("create schema", &e))?;
    Ok(())
}

/// Which container versions this build can bring forward, and to what.
///
/// A list rather than a `<` comparison, because "older" is not the same as
/// "migratable": a version-1 file has a migration and a hypothetical version-0.5
/// does not, and the difference has to be checkable before any table is touched.
const MIGRATIONS: &[(i32, i32)] = &[(1, 2)];

/// Can a container at `found` be brought to `current`?
fn migration_exists(found: i32, current: i32) -> bool {
    MIGRATIONS.contains(&(found, current))
}

/// Bring an older container up to [`SCHEMA_VERSION`], adding the columns the
/// new version declares.
///
/// Only the widening happens here. Wholly new tables and views are left to
/// [`create_schema`], which runs next and creates them with `IF NOT EXISTS`, so
/// a migration never restates a definition that already has one home.
///
/// # Errors
/// Returns [`QError::Io`] when a statement fails, and [`QError::Unsupported`]
/// when there is no path from `found` — which [`check_version`] has normally
/// refused already, so reaching it means the two disagreed.
fn migrate(connection: &Connection, found: i32, path: &Path) -> Result<()> {
    if found == 0 || found >= SCHEMA_VERSION {
        return Ok(());
    }
    if !migration_exists(found, SCHEMA_VERSION) {
        return Err(no_migration(found, SCHEMA_VERSION, path));
    }
    // 1 -> 2: the queryable half of the store.
    add_columns(connection, "result", super::index::RESULT_ONLY_COLUMNS)?;
    add_columns(connection, "result", super::index::INDEX_COLUMNS)?;
    add_columns(connection, "cached_result", super::index::INDEX_COLUMNS)?;
    Ok(())
}

/// `ALTER TABLE ... ADD COLUMN` for each column the table does not have.
///
/// Skips a table that is not there at all: a file that only ever held a store
/// has no `result`, and one that only ever held a queue has no `cached_result`.
/// Both are valid containers, and a migration that assumed otherwise would
/// refuse to open half the files in the wild.
fn add_columns(connection: &Connection, table: &str, columns: &[(&str, &str)]) -> Result<()> {
    if !table_exists(connection, table)? {
        return Ok(());
    }
    let present = existing_columns(connection, table)?;
    for (name, ty) in columns {
        if present.iter().any(|c| c == name) {
            continue;
        }
        connection
            .execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {name} {ty};"))
            .map_err(|e| sql_error(&format!("add {table}.{name}"), &e))?;
    }
    Ok(())
}

fn table_exists(connection: &Connection, table: &str) -> Result<bool> {
    let count: i64 = connection
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .map_err(|e| sql_error("look for a table", &e))?;
    Ok(count > 0)
}

/// The column names a table has, in declaration order.
pub(crate) fn existing_columns(connection: &Connection, table: &str) -> Result<Vec<String>> {
    let mut statement = connection
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| sql_error("read table info", &e))?;
    let rows = statement
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| sql_error("read table info", &e))?;
    let mut names = Vec::new();
    for row in rows {
        names.push(row.map_err(|e| sql_error("read table info", &e))?);
    }
    Ok(names)
}

/// Index the rows that were written before the columns existed.
///
/// The payload is canonical, so a row written by version 1 already contains
/// everything version 2 wants to index — this re-derives from it exactly what a
/// fresh write would have derived. `unc_total IS NULL` is the sentinel for
/// "not yet indexed" and is sound: every result has a budget, and a budget with
/// no terms totals zero rather than nothing.
///
/// # Errors
/// Returns [`QError::InvalidInput`] when a stored payload does not parse. That
/// is a refusal rather than a skip, because a query is only useful if it sees
/// everything: a database that silently indexed 999 of 1000 results would
/// answer "every result below 1 kcal/mol" with a number that is quietly wrong,
/// which is the failure the whole error-budget apparatus exists to prevent.
fn backfill(connection: &Connection, found: i32, path: &Path) -> Result<()> {
    if found == 0 || found >= SCHEMA_VERSION {
        return Ok(());
    }
    for (table, select) in [
        (
            "cached_result",
            "SELECT spec_hash, spec_hash, engine_version, payload
             FROM cached_result WHERE unc_total IS NULL",
        ),
        (
            "result",
            "SELECT CAST(r.job_id AS TEXT), j.spec_hash, NULL, r.payload
             FROM result r JOIN job j ON j.id = r.job_id WHERE r.unc_total IS NULL",
        ),
    ] {
        if table_exists(connection, table)? {
            backfill_table(connection, table, select, path)?;
        }
    }
    Ok(())
}

/// Index one table's unindexed rows.
///
/// `select` yields the row's own key as text, the calculation's spec hash, the
/// engine version when the table already records one, and the payload.
fn backfill_table(connection: &Connection, table: &str, select: &str, path: &Path) -> Result<()> {
    let rows: Vec<(String, String, Option<String>, String)> = {
        let mut statement = connection
            .prepare(select)
            .map_err(|e| sql_error("select for backfill", &e))?;
        let mapped = statement
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .map_err(|e| sql_error("select for backfill", &e))?;
        let mut collected = Vec::new();
        for row in mapped {
            collected.push(row.map_err(|e| sql_error("select for backfill", &e))?);
        }
        collected
    };

    for (id, spec_hash, recorded_version, payload) in rows {
        let result = CalcResult::from_json(&payload).map_err(|e| QError::InvalidInput {
            field: format!("{table}.payload"),
            message: format!(
                "{}: {table} row {id} holds a payload this build cannot read, so the \
                 container cannot be indexed for querying ({e}). Export the results \
                 and re-create the container",
                path.display()
            ),
        })?;
        index_row(connection, table, &id, recorded_version.as_deref(), &result)?;
        // The version the row is keyed on when it has one, and the result's own
        // otherwise. They agree — the store keys on the build that computed the
        // result — and preferring the column keeps the terms reachable from the
        // row even if a hand-edited file ever made them disagree.
        let engine_version = recorded_version.unwrap_or_else(|| result.run.version.clone());
        write_terms(connection, &spec_hash, &engine_version, &result)?;
    }
    Ok(())
}

/// Write the derived columns of one already-stored row.
///
/// The `result` table also gains the two columns only it has; `cached_result`
/// already carries both, one in its primary key and one as its own `status`.
/// `version` is that primary key's other half: one calculation may be stored at
/// several engine versions, and each row is indexed from its own payload.
fn index_row(
    connection: &Connection,
    table: &str,
    id: &str,
    version: Option<&str>,
    result: &CalcResult,
) -> Result<()> {
    let mut parameters = super::index::indexed(result);
    let mut assignments: Vec<String> = super::index::INDEX_COLUMNS
        .iter()
        .enumerate()
        .map(|(i, (name, _))| format!("{name} = ?{}", i + 1))
        .collect();
    if table == "result" {
        parameters.push(rusqlite::types::Value::from(result.run.version.clone()));
        assignments.push(format!("engine_version = ?{}", parameters.len()));
        parameters.push(rusqlite::types::Value::from(outcome(result).to_owned()));
        assignments.push(format!("outcome = ?{}", parameters.len()));
    }
    let key = if table == "result" {
        "job_id"
    } else {
        "spec_hash"
    };
    parameters.push(rusqlite::types::Value::from(id.to_owned()));
    let position = parameters.len();
    let build = if let Some(version) = version {
        parameters.push(rusqlite::types::Value::from(version.to_owned()));
        format!(" AND engine_version = ?{}", parameters.len())
    } else {
        String::new()
    };
    connection
        .execute(
            &format!(
                "UPDATE {table} SET {} WHERE CAST({key} AS TEXT) = ?{position}{build}",
                assignments.join(", ")
            ),
            rusqlite::params_from_iter(parameters),
        )
        .map_err(|e| sql_error("backfill", &e))?;
    Ok(())
}

/// The calculation's own outcome, which is not the queue's state.
pub(crate) fn outcome(result: &CalcResult) -> &'static str {
    match result.status {
        qemicore_common::schema::result::Status::Ok => "ok",
        qemicore_common::schema::result::Status::Warn => "warn",
        qemicore_common::schema::result::Status::Fail => "fail",
    }
}

/// Replace the error terms recorded for one calculation.
///
/// Keyed by the calculation rather than by the row that holds it, so the store
/// and the campaign — which live in one file and may both hold the same
/// calculation — share one set of terms instead of two copies that could
/// disagree. Deleting first makes a re-record idempotent, which matters because
/// the `INSERT OR REPLACE` on the row above already is.
///
/// # Errors
/// Returns [`QError::Io`] when a statement fails.
pub(crate) fn write_terms(
    connection: &Connection,
    spec_hash: &str,
    engine_version: &str,
    result: &CalcResult,
) -> Result<()> {
    connection
        .execute(
            "DELETE FROM unc_term WHERE spec_hash = ?1 AND engine_version = ?2",
            params![spec_hash, engine_version],
        )
        .map_err(|e| sql_error("clear terms", &e))?;
    for (ordinal, term) in result.unc.terms.iter().enumerate() {
        let mut parameters: Vec<rusqlite::types::Value> = vec![
            rusqlite::types::Value::from(spec_hash.to_owned()),
            rusqlite::types::Value::from(engine_version.to_owned()),
        ];
        parameters.extend(super::index::term_values(ordinal, term));
        connection
            .execute(
                "INSERT INTO unc_term
                     (spec_hash, engine_version, ordinal, kind, minus, plus,
                      confidence, coverage, source)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                rusqlite::params_from_iter(parameters),
            )
            .map_err(|e| sql_error("insert term", &e))?;
    }
    Ok(())
}

/// The refusal for a container this build has no path from.
fn no_migration(found: i32, current: i32, path: &Path) -> QError {
    QError::Unsupported {
        what: format!(
            "opening a version-{found} campaign container with a version-{current} build"
        ),
        hint: Some(format!(
            "{} predates this container schema and no migration is \
             implemented. Migrating means adding the missing columns and \
             re-stamping `PRAGMA user_version`; until that exists, export \
             the jobs and re-create the container",
            path.display()
        )),
    }
}

/// Decide whether a container at `found` can be opened by a build at `current`.
///
/// A free function taking both versions rather than a branch inside
/// [`Campaign::initialize`], because the interesting case cannot otherwise be
/// tested: `SCHEMA_VERSION` is a constant, so a test cannot manufacture a build
/// that is *newer* than the file in front of it. Passing both makes the rule
/// checkable at every combination that will ever matter.
///
/// `found == 0` is a fresh SQLite file, which has everything to gain and
/// nothing to migrate.
fn check_version(found: i32, current: i32, path: &Path) -> Result<()> {
    // A container from the future may have columns this build does not know how
    // to maintain. Reading it would appear to work and would drop them on the
    // next write, which is worse than refusing.
    if found > current {
        return Err(QError::InvalidInput {
            field: "campaign".into(),
            message: format!(
                "{} was written by a newer container schema (version {found}, \
                 this build understands {current}); upgrade qemicore",
                path.display()
            ),
        });
    }
    // ...and one from the past is admitted only when there is a way forward.
    //
    // This branch was a flat refusal while `SCHEMA_VERSION` was 1 and nothing
    // could reach it, and it said so: bumping the constant without writing a
    // migration would re-stamp an old file with the new version and run
    // `CREATE TABLE IF NOT EXISTS`, which adds no columns to a table that
    // already exists — so the file would claim a schema it does not have, and
    // every later query would fail at runtime with "no such column", on a
    // user's campaign database rather than in CI.
    //
    // The obligation it created has now been paid once, for 1 → 2, and the
    // refusal stands for every step that has not been. [`MIGRATIONS`] is the
    // list, so the two cannot disagree.
    if found != 0 && found < current && !migration_exists(found, current) {
        return Err(no_migration(found, current, path));
    }
    Ok(())
}

/// Wrap a `rusqlite` error, naming the operation.
///
/// A bare SQLite message says what SQLite could not do; it never says which of
/// a dozen statements asked. The operation name is the difference between a
/// diagnosable failure and a mystery in a campaign of ten thousand.
fn sql_error(operation: &str, error: &rusqlite::Error) -> QError {
    QError::Io {
        path: "campaign".into(),
        message: format!("{operation}: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(basis: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
                "method":{{"method":"RHF","basis":"{basis}"}}}}"#
        ))
        .expect("spec")
    }

    /// **The required round trip.** A spec written and read back is the
    /// same spec.
    ///
    /// This is the assertion that makes "the struct is canonical, every
    /// container is a view" a fact rather than a slogan. It compares the
    /// canonical JSON rather than field by field, so a field added to `JobSpec`
    /// tomorrow is covered without touching this test — which is exactly the
    /// case a hand-written comparison would silently stop covering.
    #[test]
    fn a_spec_round_trips_through_the_container() {
        let campaign = Campaign::in_memory().expect("open");
        let original = spec("cc-pVDZ");
        let id = campaign.add(&original).expect("add");
        let read = campaign.get(id).expect("get").expect("present");

        assert_eq!(
            serde_json::to_string(&original).unwrap(),
            serde_json::to_string(&read.spec).unwrap(),
            "the container must not lose or invent a field"
        );
        assert_eq!(read.status, JobStatus::Pending);
    }

    /// **The stored hash is the resolved spec's, matching the run id.**
    ///
    /// Two documents describing one calculation — one sparse, one spelling out a
    /// setting at its compiled default — must share a hash. Keyed on the
    /// submitted document instead, they do not, and a campaign's deduplication
    /// forks precisely where the resolve-then-hash rule exists to stop it.
    ///
    /// This is the test that was missing when the container shipped hashing the
    /// unresolved spec.
    #[test]
    fn a_default_spelled_out_hashes_the_same_as_one_left_implicit() {
        let campaign = Campaign::in_memory().expect("open");
        let sparse = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                "method":{"method":"RHF","basis":"STO-3G"}}"#,
        )
        .expect("spec");
        let default_convergence = qemicore_scf::ScfSettings::default().convergence;
        let explicit = JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
                 "method":{{"method":"RHF","basis":"STO-3G"}},
                 "engine":{{"convergence":{default_convergence}}}}}"#
        ))
        .expect("spec");

        let a = campaign.add(&sparse).expect("add");
        let b = campaign.add(&explicit).expect("add");
        let hash_of = |id: i64| -> String {
            campaign
                .connection
                .query_row(
                    "SELECT spec_hash FROM job WHERE id = ?1",
                    params![id],
                    |r| r.get(0),
                )
                .expect("hash")
        };
        assert_eq!(
            hash_of(a),
            hash_of(b),
            "a setting left implicit and the same setting spelled out at its \
             default are one calculation"
        );
    }

    /// The stored hash and the run id are the same hash at two lengths.
    ///
    /// `run.id` is the first eight hex characters of the full hash. Asserting
    /// the prefix relation is what ties a campaign row to the `result.json` a
    /// direct run would write, which is the join a result store needs.
    #[test]
    fn the_stored_hash_has_the_run_id_as_its_prefix() {
        let campaign = Campaign::in_memory().expect("open");
        let spec = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                "method":{"method":"RHF","basis":"STO-3G"}}"#,
        )
        .expect("spec");
        let id = campaign.add(&spec).expect("add");
        let stored: String = campaign
            .connection
            .query_row(
                "SELECT spec_hash FROM job WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .expect("hash");

        let result = crate::execute(&qemicore_common::ctx::Ctx::new(), &spec).expect("run");
        assert!(
            stored.starts_with(&result.run.id),
            "run id {} is not a prefix of the stored hash {stored}",
            result.run.id
        );
    }

    /// The file identifies itself, and refuses to be confused with another one.
    ///
    /// Without `application_id`, initializing over an unrelated SQLite file
    /// would silently add tables to it. That is someone else's data.
    #[test]
    fn a_foreign_database_is_refused() {
        let dir = std::env::temp_dir().join("qemicore-campaign-test");
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("foreign.db");
        let _ = std::fs::remove_file(&path);

        let foreign = Connection::open(&path).expect("open");
        foreign
            .execute_batch("PRAGMA application_id = 305419896;")
            .expect("stamp");
        drop(foreign);

        let error = Campaign::open(&path).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("another application"), "{error}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn untagged_databases_are_refused_without_changing_the_file() {
        let dir =
            std::env::temp_dir().join(format!("qemicore-untagged-open-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("unique directory");
        for (index, schema) in [
            "CREATE TABLE unrelated (data BLOB); INSERT INTO unrelated VALUES (x'00ff');",
            "CREATE TABLE job (private_data TEXT); INSERT INTO job VALUES ('keep');",
            "CREATE VIEW unrelated AS SELECT 42;",
            "PRAGMA user_version = 1;",
            VERSION_ONE_SCHEMA,
        ]
        .iter()
        .enumerate()
        {
            let path = dir.join(format!("{index}.db"));
            let connection = Connection::open(&path).expect("fixture");
            connection.execute_batch(schema).expect("schema");
            drop(connection);
            let before = std::fs::read(&path).expect("snapshot");
            for error in [
                Campaign::open(&path).expect_err("campaign must refuse"),
                crate::store::SqliteStore::open(&path).expect_err("store must refuse"),
            ] {
                assert_eq!(error.code(), "INVALID_INPUT");
                assert!(error.to_string().contains("untagged SQLite"), "{error}");
            }
            assert_eq!(std::fs::read(&path).expect("after refusal"), before);
            std::fs::remove_file(path).expect("remove owned fixture");
        }
        std::fs::remove_dir(dir).expect("remove empty owned directory");
    }

    #[test]
    fn an_empty_untagged_database_initializes_and_enforces_foreign_keys() {
        let mut campaign = Campaign {
            connection: Connection::open_in_memory().expect("empty database"),
        };
        campaign
            .initialize(Path::new(":memory:"))
            .expect("initialize");
        for (pragma, expected) in [
            ("PRAGMA application_id", APPLICATION_ID),
            ("PRAGMA user_version", SCHEMA_VERSION),
            ("PRAGMA foreign_keys", 1),
        ] {
            let actual: i32 = campaign
                .connection
                .query_row(pragma, [], |r| r.get(0))
                .unwrap();
            assert_eq!(actual, expected);
        }
        assert!(campaign.connection.is_autocommit());
        assert!(
            campaign
                .connection
                .execute(
                    "INSERT INTO result (job_id, status, payload) VALUES (999, 'done', '{}')",
                    [],
                )
                .is_err()
        );
        campaign
            .initialize(Path::new(":memory:"))
            .expect("reopen current schema");
    }

    #[test]
    fn wal_readers_keep_their_snapshot_while_campaign_and_store_commit() {
        use crate::store::{CacheKey, ResultStore, SqliteStore};
        let dir =
            std::env::temp_dir().join(format!("qemicore-wal-snapshot-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("campaign.qdb");
        let mut campaign = Campaign::open(&path).unwrap();
        campaign
            .connection
            .busy_timeout(std::time::Duration::ZERO)
            .unwrap();
        let request = spec("STO-3G");
        let id = campaign.add(&request).unwrap();
        let result = crate::execute(&qemicore_common::ctx::Ctx::new(), &request).unwrap();
        let reader = Connection::open(&path).unwrap();
        reader.busy_timeout(std::time::Duration::ZERO).unwrap();
        let mode: String = reader
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        let counts = |c: &Connection| -> (usize, usize) {
            c.query_row(
                "SELECT (SELECT COUNT(*) FROM result), (SELECT COUNT(*) FROM cached_result)",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap()
        };
        reader.execute_batch("BEGIN DEFERRED").unwrap();
        assert_eq!(counts(&reader), (0, 0));
        // Even opening the store must work while the reader pins its snapshot.
        let mut store = SqliteStore::open(&path).unwrap();
        assert!(campaign.try_claim(id).unwrap());
        campaign.finish(id, &result).unwrap();
        store
            .record(&CacheKey::of(&request).unwrap(), &result, None)
            .unwrap();
        assert_eq!(counts(&reader), (0, 0));
        assert_eq!(counts(&campaign.connection), (1, 1));
        reader.execute_batch("COMMIT").unwrap();
        assert_eq!(counts(&reader), (1, 1));
        drop(store);
        drop(reader);
        drop(campaign);
        // With every handle closed, SQLite checkpoints the sidecar; copying
        // just the database is then sufficient and preserves both records.
        let copy = dir.join("closed-copy.qdb");
        std::fs::copy(&path, &copy).unwrap();
        let reopened = Campaign::open(&copy).unwrap();
        assert_eq!(counts(&reopened.connection), (1, 1));
        assert_eq!(
            reopened.result(id).unwrap().unwrap().to_json().unwrap(),
            result.to_json().unwrap()
        );
        let integrity: String = reopened
            .connection
            .query_row("PRAGMA quick_check", [], |r| r.get(0))
            .unwrap();
        assert_eq!(integrity, "ok");
        drop(reopened);
        std::fs::remove_file(copy).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn tagged_legacy_store_migrates_before_entering_wal_mode() {
        let dir = std::env::temp_dir().join(format!("qemicore-wal-legacy-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("legacy.qdb");
        let old = Connection::open(&path).unwrap();
        old.execute_batch(VERSION_ONE_SCHEMA).unwrap();
        old.execute_batch(&format!("PRAGMA application_id = {APPLICATION_ID};"))
            .unwrap();
        let mode: String = old
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "delete");
        drop(old);
        let store = crate::store::SqliteStore::open(&path).unwrap();
        assert!(store.is_empty().unwrap());
        let observer = Connection::open(&path).unwrap();
        let mode: String = observer
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        let version: i32 = observer
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        assert_eq!(version, SCHEMA_VERSION);
        drop(observer);
        drop(store);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn anonymous_databases_keep_native_journals_without_wal_sidecars() {
        for path in [":memory:", ""] {
            let campaign = Campaign::open(Path::new(path)).unwrap();
            assert_eq!(campaign.connection.path(), Some(""));
            let mode: String = campaign
                .connection
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap();
            assert_eq!(mode, if path.is_empty() { "delete" } else { "memory" });
            assert_eq!(campaign.count(JobStatus::Pending).unwrap(), 0);
        }
        let mut store = crate::store::SqliteStore::in_memory().unwrap();
        let request = spec("STO-3G");
        let result = crate::store::execute_cached(
            &qemicore_common::ctx::Ctx::new(),
            &request,
            Some(&mut store),
        )
        .unwrap();
        assert!(!result.run.cached);
        let cached = crate::store::execute_cached(
            &qemicore_common::ctx::Ctx::new(),
            &request,
            Some(&mut store),
        )
        .unwrap();
        assert!(cached.run.cached);
        assert_eq!(store.len().unwrap(), 1);
    }

    #[test]
    fn failed_migration_rolls_back_schema_version_and_backfill_then_retries() {
        let mut campaign = Campaign {
            connection: Connection::open_in_memory().expect("old database"),
        };
        campaign
            .connection
            .execute_batch(VERSION_ONE_SCHEMA)
            .unwrap();
        campaign
            .connection
            .execute_batch(&format!("PRAGMA application_id = {APPLICATION_ID};"))
            .unwrap();
        let result = crate::execute(&qemicore_common::ctx::Ctx::new(), &spec("STO-3G"))
            .expect("native fixture");
        let payload = result.to_json().unwrap();
        for (key, document) in [("first-valid", payload.as_str()), ("second-invalid", "{}")] {
            campaign
                .connection
                .execute(
                    "INSERT INTO cached_result (spec_hash, engine_version, status, payload)
                 VALUES (?1, 'fixture', 'ok', ?2)",
                    params![key, document],
                )
                .unwrap();
        }
        let schema = |connection: &Connection| -> Vec<(String, String)> {
            connection
                .prepare("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name")
                .unwrap()
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        let before = schema(&campaign.connection);
        // Repeat refusal: a failed first open must not make a second open
        // silently skip the malformed row under an advanced schema version.
        for _ in 0..2 {
            let error = campaign.initialize(Path::new(":memory:")).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("second-invalid"), "{error}");
            assert!(campaign.connection.is_autocommit());
            assert_eq!(schema(&campaign.connection), before);
            let version: i32 = campaign
                .connection
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(version, 1);
            let documents: Vec<String> = campaign
                .connection
                .prepare("SELECT payload FROM cached_result ORDER BY spec_hash")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            assert_eq!(documents, [payload.clone(), "{}".into()]);
        }
        campaign
            .connection
            .execute(
                "UPDATE cached_result SET payload = ?1 WHERE spec_hash = 'second-invalid'",
                params![payload],
            )
            .unwrap();
        campaign
            .initialize(Path::new(":memory:"))
            .expect("retry after repair");
        let fresh = Campaign::in_memory().unwrap();
        for table in ["job", "result", "cached_result", "unc_term"] {
            assert_eq!(
                existing_columns(&campaign.connection, table).unwrap(),
                existing_columns(&fresh.connection, table).unwrap(),
            );
        }
        let version: i32 = campaign
            .connection
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let indexed: usize = campaign
            .connection
            .query_row(
                "SELECT COUNT(*) FROM cached_result WHERE level = ?1",
                params![result.plan.level],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(indexed, 2);
        let terms: usize = campaign
            .connection
            .query_row("SELECT COUNT(*) FROM unc_term", [], |r| r.get(0))
            .unwrap();
        assert_eq!(terms, 2 * result.unc.terms.len());
    }

    /// A container from a newer build is refused rather than silently downgraded.
    #[test]
    fn a_newer_schema_version_is_refused() {
        let dir = std::env::temp_dir().join("qemicore-campaign-test");
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("future.db");
        let _ = std::fs::remove_file(&path);

        {
            let campaign = Campaign::open(&path).expect("create");
            campaign
                .connection
                .execute_batch("PRAGMA user_version = 99;")
                .expect("bump");
        }
        let error = Campaign::open(&path).expect_err("must refuse");
        assert!(
            error.to_string().contains("newer container schema"),
            "{error}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// **The version rule, at every combination that will ever matter.**
    ///
    /// A free function taking both versions, because `SCHEMA_VERSION` is a
    /// constant and a test cannot otherwise manufacture a build newer than the
    /// file in front of it. It fires the moment someone bumps the constant, and
    /// what it prevents is a file that claims a schema it does not have.
    #[test]
    fn the_version_rule_admits_only_what_it_can_read() {
        let path = Path::new("campaign.qdb");

        // Fresh file, and a file this build wrote.
        assert!(check_version(0, 1, path).is_ok());
        assert!(check_version(1, 1, path).is_ok());
        assert!(
            check_version(0, 7, path).is_ok(),
            "a fresh file at any version"
        );

        // Newer than this build.
        let newer = check_version(2, 1, path).expect_err("newer must be refused");
        assert_eq!(newer.code(), "INVALID_INPUT");
        assert!(newer.to_string().contains("upgrade qemicore"), "{newer}");

        // Older, with a migration: the step this build actually implements.
        assert!(
            check_version(1, 2, path).is_ok(),
            "a version-1 container has a migration and must be admitted"
        );

        // Older, without one — the obligation the next bump inherits.
        let older = check_version(1, 3, path).expect_err("an unmigrated step must be refused");
        assert_eq!(older.code(), "UNSUPPORTED");
        assert!(
            older.to_string().contains("no migration is implemented"),
            "the refusal must say why, not merely that: {older}"
        );

        // The two refusals must not be the same error, because the remedies
        // differ: one is "upgrade", the other is "this build cannot help you".
        assert_ne!(newer.code(), older.code());
    }

    /// The version-1 tables, exactly as the build that wrote them declared
    /// them. Copied rather than generated: a fixture that tracked the current
    /// schema would migrate nothing and pass forever.
    const VERSION_ONE_SCHEMA: &str = "PRAGMA user_version = 1;
         CREATE TABLE job (
             id INTEGER PRIMARY KEY, formula TEXT NOT NULL, method TEXT NOT NULL,
             basis TEXT NOT NULL, prop TEXT NOT NULL,
             status TEXT NOT NULL DEFAULT 'pending', spec_hash TEXT NOT NULL,
             payload TEXT NOT NULL);
         CREATE TABLE result (
             job_id INTEGER PRIMARY KEY REFERENCES job(id), status TEXT NOT NULL,
             e_total REAL, converged INTEGER, payload TEXT NOT NULL, arrays_ref TEXT);
         CREATE TABLE cached_result (
             spec_hash TEXT NOT NULL, engine_version TEXT NOT NULL,
             status TEXT NOT NULL, e_total REAL, payload TEXT NOT NULL,
             of_record TEXT, PRIMARY KEY (spec_hash, engine_version));";

    fn version_one_file(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("qemicore-campaign-test");
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join(name);
        let _ = std::fs::remove_file(&path);
        let old = Connection::open(&path).expect("open");
        // The application id comes from the constant rather than from a literal:
        // it identifies the file, not its shape, and has not changed.
        old.execute_batch(&format!("PRAGMA application_id = {APPLICATION_ID};"))
            .expect("stamp");
        old.execute_batch(VERSION_ONE_SCHEMA).expect("v1 schema");
        drop(old);
        path
    }

    /// **A migrated container and a fresh one are the same container.**
    ///
    /// The failure this catches is the one the version rule's comment named
    /// before a migration existed: a file re-stamped with a new version whose
    /// tables never gained the new columns, which fails at query time on a
    /// user's database rather than here. Comparing the column layouts is the
    /// cheapest statement of "the migration and the schema agree", and it holds
    /// because both are generated from one list.
    #[test]
    fn a_migrated_container_has_the_columns_a_fresh_one_has() {
        let path = version_one_file("migrate-columns.db");
        let migrated = Campaign::open(&path).expect("migrate");
        let fresh = Campaign::in_memory().expect("fresh");

        for table in ["job", "result", "cached_result", "unc_term"] {
            assert_eq!(
                existing_columns(&migrated.connection, table).expect("columns"),
                existing_columns(&fresh.connection, table).expect("columns"),
                "table {table} differs between a migrated container and a fresh one"
            );
        }
        drop(migrated);
        let _ = std::fs::remove_file(&path);
    }

    /// **The migration indexes what the container already held.**
    ///
    /// A migration that only widened the tables would leave every existing
    /// result invisible to every query, which is the same as not having
    /// migrated: the rows a campaign most wants to ask about are the ones it
    /// already ran.
    #[test]
    fn the_migration_indexes_the_rows_that_were_already_there() {
        let path = version_one_file("migrate-backfill.db");
        let job = spec("STO-3G");
        let result = crate::execute(&qemicore_common::ctx::Ctx::new(), &job).expect("run");
        let hash = crate::settings::resolve(&job)
            .expect("resolve")
            .spec
            .content_hash()
            .expect("hash")
            .to_string();
        {
            let old = Connection::open(&path).expect("open");
            old.execute(
                "INSERT INTO cached_result
                     (spec_hash, engine_version, status, e_total, payload, of_record)
                 VALUES (?1, ?2, 'ok', ?3, ?4, NULL)",
                params![
                    hash,
                    result.run.version,
                    result.energy.total,
                    result.to_json().expect("json")
                ],
            )
            .expect("insert a version-1 row");
        }

        let migrated = Campaign::open(&path).expect("migrate");
        let level: String = migrated
            .connection
            .query_row(
                "SELECT level FROM cached_result WHERE spec_hash = ?1",
                params![hash],
                |row| row.get(0),
            )
            .expect("the backfilled level");
        assert_eq!(level, result.plan.level);
        let terms: i64 = migrated
            .connection
            .query_row(
                "SELECT COUNT(*) FROM unc_term WHERE spec_hash = ?1",
                params![hash],
                |row| row.get(0),
            )
            .expect("count");
        assert_eq!(
            usize::try_from(terms).expect("count"),
            result.unc.terms.len(),
            "every error term of an already-stored result must become a row"
        );
        drop(migrated);
        let _ = std::fs::remove_file(&path);
    }

    /// A payload the migration cannot read stops the migration and says which
    /// row it was.
    ///
    /// Skipping it would produce a container that answers "every result below
    /// 1 kcal/mol" with a list that quietly omits one, which is the failure the
    /// error budget exists to prevent — a wrong number with provenance.
    #[test]
    fn a_payload_the_migration_cannot_read_is_named() {
        let path = version_one_file("migrate-corrupt.db");
        {
            let old = Connection::open(&path).expect("open");
            old.execute_batch(
                "INSERT INTO cached_result
                     (spec_hash, engine_version, status, e_total, payload, of_record)
                 VALUES ('deadbeef', '0.0.0', 'ok', -1.0, '{\"not\": \"a result\"}', NULL);",
            )
            .expect("insert");
        }
        let error = Campaign::open(&path).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("deadbeef"),
            "the refusal must name the row: {error}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// Queue transitions, and the query the queue exists for.
    #[test]
    fn the_queue_moves_jobs_through_their_states() {
        let campaign = Campaign::in_memory().expect("open");
        let a = campaign.add(&spec("STO-3G")).expect("add");
        let b = campaign.add(&spec("6-31G")).expect("add");

        assert_eq!(campaign.count(JobStatus::Pending).expect("count"), 2);
        assert_eq!(
            campaign
                .with_status(JobStatus::Pending)
                .expect("list")
                .iter()
                .map(|j| j.id)
                .collect::<Vec<_>>(),
            vec![a, b],
            "pending jobs come back in insertion order, so a campaign is reproducible"
        );

        campaign.claim(a).expect("claim");
        assert_eq!(campaign.count(JobStatus::Pending).expect("count"), 1);
        assert_eq!(campaign.count(JobStatus::Running).expect("count"), 1);

        // The compatibility API stays idempotent. Executors need try_claim's
        // boolean to distinguish ownership from this successful no-op.
        campaign.claim(a).expect("second claim");
        assert_eq!(campaign.count(JobStatus::Running).expect("count"), 1);
    }

    #[test]
    fn claim_outcome_distinguishes_pending_missing_and_terminal_rows() {
        let campaign = Campaign::in_memory().unwrap();
        assert!(!campaign.try_claim(123).unwrap());
        for state in ["pending", "running", "done", "failed", "future-state"] {
            let id = campaign.add(&spec("STO-3G")).unwrap();
            campaign
                .connection
                .execute(
                    "UPDATE job SET status = ?1 WHERE id = ?2",
                    params![state, id],
                )
                .unwrap();
            assert_eq!(campaign.try_claim(id).unwrap(), state == "pending");
            assert!(!campaign.try_claim(id).unwrap());
            let after: String = campaign
                .connection
                .query_row("SELECT status FROM job WHERE id = ?1", [id], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(after, if state == "pending" { "running" } else { state });
            assert!(campaign.result(id).unwrap().is_none());
        }
    }

    #[test]
    fn independent_connections_cannot_claim_the_same_stale_pending_row() {
        let root =
            std::env::temp_dir().join(format!("qemicore-claim-ownership-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("campaign.qdb");
        {
            let first = Campaign::open(&path).unwrap();
            let a = first.add(&spec("STO-3G")).unwrap();
            let b = first.add(&spec("STO-3G")).unwrap();
            let second = Campaign::open(&path).unwrap();
            // Both runners observed the same pending snapshot before either
            // claims anything. Exercise each connection winning one row.
            let first_pending = first.with_status(JobStatus::Pending).unwrap();
            let second_pending = second.with_status(JobStatus::Pending).unwrap();
            assert_eq!(first_pending.len(), 2);
            assert_eq!(second_pending.len(), 2);
            assert_eq!(first_pending[0].id, a);
            assert_eq!(second_pending[1].id, b);
            assert!(first.try_claim(first_pending[0].id).unwrap());
            assert!(!second.try_claim(second_pending[0].id).unwrap());
            assert!(second.try_claim(second_pending[1].id).unwrap());
            assert!(!first.try_claim(first_pending[1].id).unwrap());
            assert_eq!(first.count(JobStatus::Pending).unwrap(), 0);
            assert_eq!(second.count(JobStatus::Running).unwrap(), 2);
            assert!(first.result(a).unwrap().is_none());
            assert!(second.result(b).unwrap().is_none());
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    /// Identical specs hash identically, which is what campaign dedup rests on.
    #[test]
    fn identical_specs_share_a_hash() {
        let campaign = Campaign::in_memory().expect("open");
        campaign.add(&spec("STO-3G")).expect("add");
        campaign.add(&spec("STO-3G")).expect("add");
        campaign.add(&spec("6-31G")).expect("add");

        let mut statement = campaign
            .connection
            .prepare("SELECT COUNT(DISTINCT spec_hash) FROM job")
            .expect("prepare");
        let distinct: i64 = statement.query_row([], |row| row.get(0)).expect("count");
        assert_eq!(
            distinct, 2,
            "two identical specs must share one hash; a third differs"
        );
    }

    #[test]
    fn x2c_submissions_store_canonical_hamiltonian_specific_hashes() {
        let campaign = Campaign::in_memory().unwrap();
        let mut job = spec("STO-3G");
        job.method.method = "X2C-RHF".into();
        let canonical = crate::settings::canonical_spec(&job).unwrap();
        let a = campaign.add(&job).unwrap();
        let b = campaign.add(&canonical).unwrap();
        let hash = |id| {
            campaign
                .connection
                .query_row("SELECT spec_hash FROM job WHERE id = ?1", [id], |row| {
                    row.get::<_, String>(0)
                })
                .unwrap()
        };
        let expected = crate::store::CacheKey::of(&job).unwrap().spec_hash;
        assert_eq!(hash(a), expected);
        assert_eq!(hash(b), expected);
        let mut direct = job;
        direct.engine.fock = Some("direct".into());
        assert_ne!(hash(campaign.add(&direct).unwrap()), expected);
    }

    /// Derived columns are queryable, and are not what a read reconstructs from.
    ///
    /// The second half is the one worth a test. Corrupting a derived column and
    /// then reading the job back must still give the original spec, because the
    /// payload is the source of truth. If this ever fails, the container has
    /// acquired a second definition of what a job is.
    #[test]
    fn a_read_reconstructs_from_the_payload_not_the_columns() {
        let campaign = Campaign::in_memory().expect("open");
        let id = campaign.add(&spec("cc-pVDZ")).expect("add");

        campaign
            .connection
            .execute(
                "UPDATE job SET basis = 'nonsense' WHERE id = ?1",
                params![id],
            )
            .expect("corrupt the cache");

        let read = campaign.get(id).expect("get").expect("present");
        assert_eq!(
            read.spec.method.basis, "cc-pVDZ",
            "the payload is the source of truth; the column is a query cache"
        );
    }
}
