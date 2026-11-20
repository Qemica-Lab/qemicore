//! Byte limits are enforced before reading/parsing the SQLite payload.
use super::*;

fn fixture() -> (CacheKey, CalcResult, SqliteStore) {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"}}"#,
    )
    .unwrap();
    let mut result = crate::execute(&Ctx::new(), &spec).unwrap();
    result.formula = "Å–H₂".into(); // UTF-8 byte count must not become character count.
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &result, None).unwrap();
    (key, result, store)
}

#[test]
fn exact_utf8_byte_ceiling_succeeds_one_short_misses_without_changing_entry() {
    let (key, result, store) = fixture();
    let text = result.to_json().unwrap();
    let bytes = text.len() as u64;
    assert!(text.chars().count() < text.len());
    let found = store.lookup_bounded(&key, bytes).unwrap().unwrap();
    assert_eq!(found.to_json().unwrap(), text);
    assert!(store.lookup_bounded(&key, bytes - 1).unwrap().is_none());
    assert!(
        store
            .lookup_bounded(&key, text.chars().count() as u64)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        text
    );
    let absent = CacheKey {
        spec_hash: "absent".into(),
        engine_version: key.engine_version.clone(),
    };
    assert!(store.lookup_bounded(&absent, bytes).unwrap().is_none());
    assert!(store.lookup_bounded(&key, 0).is_err());
    assert!(store.lookup_bounded(&key, u64::MAX).is_err());
}

#[test]
fn oversized_invalid_json_and_blob_are_not_read_or_deserialized() {
    let (key, _, store) = fixture();
    let text = "{".repeat(4096);
    store
        .connection
        .execute("UPDATE cached_result SET payload = ?1", params![text])
        .unwrap();
    assert!(store.lookup_bounded(&key, 4095).unwrap().is_none());
    assert!(store.lookup_bounded(&key, 4096).is_err());
    let stored: String = store
        .connection
        .query_row("SELECT payload FROM cached_result", [], |r| r.get(0))
        .unwrap();
    assert_eq!(stored, text);
    store
        .connection
        .execute("UPDATE cached_result SET payload = zeroblob(4096)", [])
        .unwrap();
    assert!(store.lookup_bounded(&key, 4095).unwrap().is_none());
    assert!(store.lookup_bounded(&key, 4096).is_err());
    let bytes: i64 = store
        .connection
        .query_row(
            "SELECT length(CAST(payload AS BLOB)) FROM cached_result",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(bytes, 4096);
}

struct LegacyOnly;
impl ResultStore for LegacyOnly {
    fn lookup(&self, _: &CacheKey) -> Result<Option<CalcResult>> {
        panic!("unbounded fallback must never run")
    }
    fn record(&mut self, _: &CacheKey, _: &CalcResult, _: Option<&Path>) -> Result<()> {
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "legacy-only"
    }
}

#[test]
fn unimplemented_bounded_read_is_an_explicit_miss_without_legacy_lookup() {
    let key = CacheKey {
        spec_hash: "key".into(),
        engine_version: "version".into(),
    };
    assert!(LegacyOnly.lookup_bounded(&key, 4096).unwrap().is_none());
}
