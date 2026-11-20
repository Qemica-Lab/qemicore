//! Canonical serialization and content hashing.
//!
//! The content hash is the identity behind the result store, the
//! campaign dedup `UNIQUE` constraint, the replay handle, and the
//! reproducibility claim. If it is unstable the cache silently misses; if it is
//! stable but wrong, the cache silently *hits* wrongly — which is worse.
//!
//! Every classic trap applies here, so each is closed explicitly:
//!
//! | Trap | Closure |
//! |---|---|
//! | `HashMap` iteration order | hashed structs use `BTreeMap` only |
//! | `f64` text formatting varies | hash the IEEE-754 bit pattern, never a string |
//! | `-0.0` != `0.0` bitwise, equal numerically | normalized to `+0.0` before hashing |
//! | `NaN` payload bits vary | normalized to a single canonical `NaN` |
//! | struct field reordering | serialized through a stable, explicit field order |
//! | schema drift | the schema version is hashed with the content |

use serde::Serialize;

/// Identifier of the hash construction. Versioned so a future change is
/// detectable rather than silent.
pub const HASH_VERSION: &str = "qemicore-blake3-v1";

/// Normalize a float so that numerically equal values hash identically.
#[must_use]
pub fn canonical_f64(value: f64) -> [u8; 8] {
    let v = if value.is_nan() {
        f64::NAN // single canonical NaN; payload bits are not meaningful
    } else if value == 0.0 {
        0.0 // collapses -0.0 into +0.0
    } else {
        value
    };
    v.to_le_bytes()
}

/// A content hash, rendered as the first 8 hex characters in reports
/// ([`ContentHash::short`]) and as full hex in storage keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentHash([u8; 32]);

impl ContentHash {
    /// A hash finished elsewhere under this module's rules.
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Full 64-character hex.
    #[must_use]
    pub fn to_hex(self) -> String {
        self.0.iter().fold(String::with_capacity(64), |mut s, b| {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
            s
        })
    }

    /// Short form used as a run id in reports.
    #[must_use]
    pub fn short(self) -> String {
        self.to_hex()[..8].to_string()
    }
}

impl std::fmt::Display for ContentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Hash any serializable value under the canonical rules.
///
/// `schema_version` is mixed in so that identical content under different schema
/// versions cannot collide.
///
/// # Errors
/// Returns [`crate::QError::Internal`] if the value cannot be serialized.
pub fn content_hash<T: Serialize>(value: &T, schema_version: &str) -> crate::Result<ContentHash> {
    // serde_json emits object keys in insertion order for `BTreeMap`, which is
    // sorted — this is why hashed structs must not contain `HashMap`.
    let value = serde_json::to_value(value).map_err(|e| crate::QError::Internal {
        location: "hash::content_hash".into(),
        message: e.to_string(),
    })?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(HASH_VERSION.as_bytes());
    hasher.update(b"\0");
    hasher.update(schema_version.as_bytes());
    hasher.update(b"\0");
    hash_value(&mut hasher, &value);
    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

/// Feed a JSON value to the hasher under the canonical float rules.
///
/// Walking the tree rather than hashing `serde_json`'s serialized bytes is what
/// makes [`canonical_f64`] actually apply. Hashing the text directly — which an
/// earlier version did — leaves every float at the mercy of `serde_json`'s
/// formatting: `-0.0` and `0.0` render as different strings and so hash
/// differently, despite comparing equal and being the same geometry. The
/// normalization was written and unit-tested, but nothing called it, so the
/// tests passed while the property they describe did not hold.
fn hash_value(hasher: &mut blake3::Hasher, value: &serde_json::Value) {
    use serde_json::Value;
    match value {
        // Tag each type so `null`, `false`, `0`, and `""` cannot collide.
        Value::Null => hasher.update(b"n"),
        Value::Bool(b) => hasher.update(if *b { b"t" } else { b"f" }),
        Value::Number(n) => {
            hasher.update(b"#");
            // Integers keep their exact form; anything else goes through the
            // float normalization.
            //
            // KNOWN COLLISION, deliberate deferral: the two integer arms share
            // a byte encoding, so `-1` (i64: eight 0xFF bytes) hashes as
            // `18446744073709551615` (u64: the same eight bytes). No pair of
            // *valid* documents can reach it — every integer field in the job
            // schema is typed (`charge: i32`, `mult: u32`, `rng_seed: u64`),
            // so no field admits both spellings, and the untyped `params` map
            // is refused when non-empty. Tagging the arms (`i`/`u`) fixes it
            // and changes the hash of EVERY document containing an integer,
            // i.e. every run id ever issued. That price buys nothing today, so
            // the fix is scheduled for the next `HASH_VERSION` bump, where ids
            // change anyway; the test beside `identical_specs_hash_identically`
            // pins the collision so its silent disappearance — someone paying
            // the price without the version bump — fails loudly.
            if let Some(i) = n.as_i64() {
                hasher.update(&i.to_le_bytes())
            } else if let Some(u) = n.as_u64() {
                hasher.update(&u.to_le_bytes())
            } else {
                hasher.update(&canonical_f64(n.as_f64().unwrap_or(f64::NAN)))
            }
        }
        Value::String(s) => {
            hasher.update(b"s");
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes())
        }
        Value::Array(items) => {
            hasher.update(b"[");
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_value(hasher, item);
            }
            hasher
        }
        // `serde_json::Map` preserves insertion order by default, and structs
        // serialize in declaration order — but a struct reordering must not
        // change identity, so keys are sorted here regardless.
        Value::Object(map) => {
            hasher.update(b"{");
            hasher.update(&(map.len() as u64).to_le_bytes());
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            for key in keys {
                hasher.update(&(key.len() as u64).to_le_bytes());
                hasher.update(key.as_bytes());
                hash_value(hasher, &map[key]);
            }
            hasher
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn insertion_order_does_not_change_the_hash() {
        let mut a = BTreeMap::new();
        a.insert("basis", "def2-TZVP");
        a.insert("method", "wB97M-V");

        let mut b = BTreeMap::new();
        b.insert("method", "wB97M-V");
        b.insert("basis", "def2-TZVP");

        assert_eq!(
            content_hash(&a, "job/0.1").expect("hash a"),
            content_hash(&b, "job/0.1").expect("hash b"),
            "BTreeMap must make field order irrelevant"
        );
    }

    #[test]
    fn schema_version_participates() {
        let v = vec![1.0_f64, 2.0];
        assert_ne!(
            content_hash(&v, "job/0.1").expect("v1"),
            content_hash(&v, "job/0.2").expect("v2"),
        );
    }

    #[test]
    fn negative_zero_normalizes() {
        assert_eq!(canonical_f64(-0.0), canonical_f64(0.0));
    }

    /// The property the module claims, tested **through `content_hash`** rather
    /// than through the helper in isolation.
    ///
    /// The isolated tests above passed for a long time while this one would have
    /// failed: `content_hash` hashed `serde_json`'s serialized bytes, so
    /// `canonical_f64` was never called and `-0.0` hashed differently from
    /// `0.0`. A helper that is unit-tested but unwired is worse than none — it
    /// reads as a closed trap.
    #[test]
    fn negative_zero_normalizes_end_to_end() {
        #[derive(serde::Serialize)]
        struct Point {
            x: f64,
        }
        assert_eq!(
            content_hash(&Point { x: -0.0 }, "test/1").expect("neg"),
            content_hash(&Point { x: 0.0 }, "test/1").expect("pos"),
            "-0.0 and 0.0 are the same geometry and must be the same identity"
        );
    }

    /// Likewise: distinct NaN payloads must not produce distinct identities.
    #[test]
    fn nan_payloads_normalize_end_to_end() {
        // serde_json renders any non-finite float as `null`, which normalizes
        // them to each other for free — assert it rather than assume it.
        #[derive(serde::Serialize)]
        struct Point {
            x: f64,
        }
        let a = f64::from_bits(0x7ff8_0000_0000_0001);
        let b = f64::from_bits(0x7ff8_0000_0000_0002);
        assert_eq!(
            content_hash(&Point { x: a }, "test/1").expect("a"),
            content_hash(&Point { x: b }, "test/1").expect("b"),
        );
    }

    /// Field *declaration* order must not be part of a job's identity: adding a
    /// field or reordering a struct would otherwise invalidate every stored
    /// result and every cache entry.
    #[test]
    fn object_key_order_does_not_affect_identity() {
        let a: serde_json::Value =
            serde_json::from_str(r#"{"basis":"STO-3G","method":"HF"}"#).expect("a");
        let b: serde_json::Value =
            serde_json::from_str(r#"{"method":"HF","basis":"STO-3G"}"#).expect("b");
        assert_eq!(
            content_hash(&a, "test/1").expect("a"),
            content_hash(&b, "test/1").expect("b"),
        );
    }

    /// Type tags must keep structurally different documents apart, or a cache
    /// hit could return a result computed for different input — which is far
    /// worse than a miss.
    #[test]
    fn different_types_do_not_collide() {
        let candidates: Vec<serde_json::Value> = vec![
            serde_json::Value::Null,
            serde_json::json!(false),
            serde_json::json!(0),
            serde_json::json!(""),
            serde_json::json!([]),
            serde_json::json!({}),
            serde_json::json!("0"),
            serde_json::json!([0]),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for value in &candidates {
            let hash = content_hash(value, "test/1").expect("hash").to_hex();
            assert!(seen.insert(hash), "collision on {value:?}");
        }
    }

    #[test]
    fn nan_payloads_normalize() {
        let a = f64::from_bits(0x7ff8_0000_0000_0001);
        let b = f64::from_bits(0x7ff8_0000_0000_0002);
        assert!(a.is_nan() && b.is_nan());
        assert_eq!(canonical_f64(a), canonical_f64(b));
    }

    /// The known i64/u64 collision, pinned until the next `HASH_VERSION` bump.
    ///
    /// See the comment on the integer arms in `hash_value`. If this test ever
    /// FAILS, someone fixed the collision without bumping the version — which
    /// silently changes every run id ever issued and must not happen as a side
    /// effect. Fix it *with* the bump, then invert this assertion.
    #[test]
    fn the_integer_arm_collision_is_known_and_version_gated() {
        let a = content_hash(&serde_json::json!({ "x": -1i64 }), "test/0").expect("a");
        let b = content_hash(
            &serde_json::json!({ "x": 18_446_744_073_709_551_615u64 }),
            "test/0",
        )
        .expect("b");
        assert_eq!(
            a, b,
            "the collision was fixed: bump HASH_VERSION in the same change, \
             then invert this test"
        );
    }
}
