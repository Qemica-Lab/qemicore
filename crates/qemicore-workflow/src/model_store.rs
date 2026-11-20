//! Optional local storage for explicitly unvalidated model documents.
//!
//! A separate SQLite application/schema identity prevents physical campaign
//! stores from mixing with model results. Keys are resolved model-job hashes,
//! already including the numerical algorithm and engine version. Payload
//! digests detect corruption, not malicious edits or physical suitability.
//! The original result document remains the scientific record.

use std::{path::Path, time::Duration};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

const APPLICATION_ID: i32 = 0x514d_4d31; // QMM1, deliberately not Qemica campaigns
const SCHEMA_VERSION: i32 = 1;
pub(crate) const MAX_PAYLOAD_BYTES: usize = 48 << 20;
// Covers the owned document, SQLite's transient payload copy and small parsing,
// hashing and page-cache scratch. No expanded JSON diagnostic tree is built.
pub(crate) const CACHE_WORKSPACE_BYTES: u64 = 100 << 20;

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "model.store".into(),
        message: message.into(),
    }
}

// The owned signature matches Result::map_err at the SQLite boundary.
#[allow(clippy::needless_pass_by_value)]
fn sql_error(error: rusqlite::Error) -> QError {
    QError::Io {
        path: "model.store".into(),
        message: error.to_string(),
    }
}

fn digest(ctx: &Ctx, payload: &[u8]) -> Result<String> {
    let mut h = blake3::Hasher::new();
    h.update(b"qemicore-model-payload/1\0");
    for chunk in payload.chunks(1 << 20) {
        ctx.check_cancelled()?;
        h.update(chunk);
    }
    Ok(h.finalize().to_hex().to_string())
}

/// Local model-only SQLite cache. Never opens a physical campaign/result store.
#[derive(Debug)]
pub struct ModelStore {
    connection: Connection,
}

impl ModelStore {
    /// Open/create a model store. Existing nonempty unmarked databases,
    /// physical stores and unknown schema versions are refused without mutation.
    ///
    /// # Errors
    /// Propagates cancellation, 4 MiB setup admission, file and SQLite errors.
    pub fn open(ctx: &Ctx, path: &Path) -> Result<Self> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, 4 << 20)?;
        Self::initialize(ctx, Connection::open(path).map_err(sql_error)?)
    }

    // Test fixture only: an in-memory database can grow with retained rows,
    // independently of the bounded per-operation workspace. Public stores are
    // disk-backed so their total payload size need not fit in process memory.
    #[cfg(test)]
    pub(crate) fn in_memory(ctx: &Ctx) -> Result<Self> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, 4 << 20)?;
        Self::initialize(ctx, Connection::open_in_memory().map_err(sql_error)?)
    }

    fn initialize(ctx: &Ctx, mut connection: Connection) -> Result<Self> {
        connection
            .busy_timeout(Duration::from_millis(100))
            .map_err(sql_error)?;
        connection
            .pragma_update(None, "cache_size", -1024)
            .map_err(sql_error)?;
        // Hold the writer lock while inspecting/stamping a fresh database so
        // two processes cannot initialize incompatible schemas between checks.
        let tx = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sql_error)?;
        let application: i32 = tx
            .query_row("PRAGMA application_id", [], |r| r.get(0))
            .map_err(sql_error)?;
        let version: i32 = tx
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .map_err(sql_error)?;
        let objects: i64 = tx
            .query_row("SELECT COUNT(*) FROM sqlite_schema", [], |r| r.get(0))
            .map_err(sql_error)?;
        if application == 0 && version == 0 && objects == 0 {
            tx.execute_batch(
                "CREATE TABLE model_result (
                id TEXT PRIMARY KEY NOT NULL,
                payload BLOB NOT NULL,
                digest TEXT NOT NULL,
                of_record TEXT
            );",
            )
            .map_err(sql_error)?;
            tx.pragma_update(None, "application_id", APPLICATION_ID)
                .map_err(sql_error)?;
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)
                .map_err(sql_error)?;
        } else if application != APPLICATION_ID || version != SCHEMA_VERSION {
            return Err(invalid(
                "not a supported model-only store; physical, unmarked nonempty and unknown-version databases are refused",
            ));
        }
        // Do not silently repair an incomplete/corrupt already-stamped store.
        drop(
            tx.prepare("SELECT id, payload, digest, of_record FROM model_result LIMIT 0")
                .map_err(sql_error)?,
        );
        ctx.check_cancelled()?;
        tx.commit().map_err(sql_error)?;
        Ok(Self { connection })
    }

    /// Number of stored successful model results.
    ///
    /// # Errors
    /// Propagates cancellation or a database read failure.
    pub fn len(&self, ctx: &Ctx) -> Result<usize> {
        ctx.check_cancelled()?;
        let n: i64 = self
            .connection
            .query_row("SELECT COUNT(*) FROM model_result", [], |r| r.get(0))
            .map_err(sql_error)?;
        usize::try_from(n).map_err(|_| invalid("invalid model-store row count"))
    }

    /// Whether this model store contains no results.
    ///
    /// # Errors
    /// As [`Self::len`].
    pub fn is_empty(&self, ctx: &Ctx) -> Result<bool> {
        Ok(self.len(ctx)? == 0)
    }

    pub(crate) fn lookup(&self, ctx: &Ctx, id: &str) -> Result<Option<String>> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, CACHE_WORKSPACE_BYTES)?;
        // CASE prevents a corrupt oversized cell from being copied into a Rust
        // allocation before its size is checked. Also bound the digest column.
        let row = self
            .connection
            .query_row(
                "SELECT CASE WHEN typeof(payload)='blob' AND length(payload)<=?2 THEN payload END,
                    CASE WHEN typeof(digest)='text' AND length(digest)=64 THEN digest END
             FROM model_result WHERE id=?1",
                params![id, MAX_PAYLOAD_BYTES],
                |r| {
                    Ok((
                        r.get::<_, Option<Vec<u8>>>(0)?,
                        r.get::<_, Option<String>>(1)?,
                    ))
                },
            )
            .optional()
            .map_err(sql_error)?;
        let Some((payload, stored_digest)) = row else {
            return Ok(None);
        };
        let (Some(payload), Some(stored_digest)) = (payload, stored_digest) else {
            return Err(invalid("corrupt or oversized model-store entry"));
        };
        if digest(ctx, &payload)? != stored_digest {
            return Err(invalid("model-store payload digest mismatch"));
        }
        ctx.check_cancelled()?;
        String::from_utf8(payload)
            .map(Some)
            .map_err(|_| invalid("model-store payload is not UTF-8"))
    }

    // Called only by the model executor after a successful validated execution.
    // Oversized results remain usable but are not cached.
    pub(crate) fn record(
        &mut self,
        ctx: &Ctx,
        id: &str,
        payload: &str,
        of_record: Option<&Path>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Ok(());
        }
        let _memory = Reservation::new(ctx, CACHE_WORKSPACE_BYTES)?;
        let stamp = digest(ctx, payload.as_bytes())?;
        let tx = self
            .connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sql_error)?;
        tx.execute("INSERT INTO model_result(id,payload,digest,of_record) VALUES(?1,?2,?3,?4)
            ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,digest=excluded.digest,of_record=excluded.of_record",
            params![id, payload.as_bytes(), stamp, of_record.map(|p| p.to_string_lossy().into_owned())]).map_err(sql_error)?;
        ctx.check_cancelled()?;
        tx.commit().map_err(sql_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_store_round_trip_replacement_digest_and_size_guards() {
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let mut store = ModelStore::in_memory(&ctx).unwrap();
        assert!(store.is_empty(&ctx).unwrap());
        assert!(store.lookup(&ctx, "missing").unwrap().is_none());
        store.record(&ctx, "key", "first", None).unwrap();
        store
            .record(&ctx, "key", "second", Some(Path::new("result.json")))
            .unwrap();
        assert_eq!(store.len(&ctx).unwrap(), 1);
        assert_eq!(
            store.lookup(&ctx, "key").unwrap().as_deref(),
            Some("second")
        );
        let hint: String = store
            .connection
            .query_row("SELECT of_record FROM model_result", [], |r| r.get(0))
            .unwrap();
        assert_eq!(hint, "result.json");
        store
            .connection
            .execute(
                "UPDATE model_result SET payload=?1",
                [b"corrupt".as_slice()],
            )
            .unwrap();
        assert_eq!(
            store.lookup(&ctx, "key").unwrap_err().code(),
            "INVALID_INPUT"
        );
        store
            .connection
            .execute(
                "UPDATE model_result SET payload=zeroblob(?1)",
                [MAX_PAYLOAD_BYTES + 1],
            )
            .unwrap();
        assert_eq!(
            store.lookup(&ctx, "key").unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_store_cancellation_memory_and_transaction_rollback() {
        let ctx = Ctx::new();
        let mut store = ModelStore::in_memory(&ctx).unwrap();
        store.record(&ctx, "key", "preserved", None).unwrap();
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            store.lookup(&cancelled, "key").unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(
            store
                .record(&cancelled, "key", "changed", None)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let limited = Ctx::new().with_memory_limit(CACHE_WORKSPACE_BYTES - 1);
        assert_eq!(
            store.lookup(&limited, "key").unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            store
                .record(&limited, "key", "changed", None)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        store.connection.execute_batch("CREATE TRIGGER refuse_update BEFORE UPDATE ON model_result BEGIN SELECT RAISE(ABORT, 'test write failure'); END;").unwrap();
        assert_eq!(
            store
                .record(&ctx, "key", "changed", None)
                .unwrap_err()
                .code(),
            "IO"
        );
        assert_eq!(
            store.lookup(&ctx, "key").unwrap().as_deref(),
            Some("preserved")
        );
        assert_eq!(limited.memory().used(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_store_reopens_and_refuses_foreign_or_unknown_databases_unchanged() {
        let root = std::env::temp_dir().join(format!(
            "qemicore-model-store-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let ctx = Ctx::new();
        let path = root.join("model.sqlite");
        let mut store = ModelStore::open(&ctx, &path).unwrap();
        store.record(&ctx, "key", "persistent", None).unwrap();
        drop(store);
        let store = ModelStore::open(&ctx, &path).unwrap();
        assert_eq!(
            store.lookup(&ctx, "key").unwrap().as_deref(),
            Some("persistent")
        );
        drop(store);
        for (index, sql) in [
            "CREATE TABLE unrelated (value TEXT); INSERT INTO unrelated VALUES ('preserve');",
            "PRAGMA application_id=123;",
            "PRAGMA application_id=1364020529; PRAGMA user_version=99;",
            "PRAGMA user_version=1;",
        ]
        .into_iter()
        .enumerate()
        {
            let path = root.join(format!("refused-{index}.sqlite"));
            let connection = Connection::open(&path).unwrap();
            connection.execute_batch(sql).unwrap();
            drop(connection);
            let before = std::fs::read(&path).unwrap();
            assert_eq!(
                ModelStore::open(&ctx, &path).unwrap_err().code(),
                "INVALID_INPUT"
            );
            assert_eq!(std::fs::read(&path).unwrap(), before);
        }
        let physical = root.join("physical.qdb");
        drop(crate::store::SqliteStore::open(&physical).unwrap());
        let before = std::fs::read(&physical).unwrap();
        assert_eq!(
            ModelStore::open(&ctx, &physical).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(std::fs::read(&physical).unwrap(), before);
        assert!(crate::store::SqliteStore::open(&path).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
