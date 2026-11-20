//! Where two result documents differ: JSON pointers, both values, and for
//! floats the distance in units in the last place.
//!
//! The cache audit ([`crate::store::audit`]) decides *whether* a stored
//! result and its recomputation agree, by canonical bytes, one typed
//! top-level field at a time. That is the verdict a cache needs. Replay
//! reports to a person, who needs the address of the number that moved and
//! by how much — so this module walks the two documents and names the leaves.
//!
//! # Bitwise means bitwise
//!
//! Two numbers are equal here when their bit patterns are. `0.0` and `-0.0`
//! are different (the workspace builds `serde_json` with `float_roundtrip`,
//! so a float read from a document is the float that was written). No
//! tolerance exists anywhere in this file, and none may be added: a replay
//! that passed within a tolerance would be a regression test, which the
//! golden suites already are.
//!
//! # The distance
//!
//! [`ulps`] is the number of representable doubles between two values,
//! counted along the total order of IEEE 754 (`f64::total_cmp`), in which
//! `-0.0` sits one step below `0.0`. One ulp is the smallest possible
//! difference; a few is what a reordered sum looks like; `2^52` and up is a
//! different number. A value that is not a float on both sides has none.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Most differences a report lists. The count of all of them is reported
/// beside the list, so a truncated report says so.
pub const MAX_LISTED: usize = 256;

/// One place where the recorded and the replayed document differ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difference {
    /// RFC 6901 JSON pointer into the result document.
    pub pointer: String,
    /// The recorded value; absent when the record has no such member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded: Option<Value>,
    /// The replayed value; absent when the replay has no such member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replayed: Option<Value>,
    /// Representable doubles between the two, when both are floats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ulps: Option<u64>,
}

/// A member left out of the comparison, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exclusion {
    /// RFC 6901 JSON pointer into the result document.
    pub pointer: String,
    /// Why it is not compared.
    pub reason: String,
}

/// The position of a double in the IEEE 754 total order, as an integer:
/// adjacent doubles are adjacent integers, and `-0.0` is one below `0.0`.
fn ordinal(value: f64) -> i128 {
    let bits = value.to_bits();
    let magnitude = i128::from(bits & 0x7fff_ffff_ffff_ffff);
    if bits >> 63 == 1 {
        -magnitude - 1
    } else {
        magnitude
    }
}

/// Representable doubles between `a` and `b`: zero exactly when the bit
/// patterns are equal.
#[must_use]
pub fn ulps(a: f64, b: f64) -> u64 {
    u64::try_from((ordinal(a) - ordinal(b)).unsigned_abs()).unwrap_or(u64::MAX)
}

/// Escape one reference token of a JSON pointer (RFC 6901 §3).
fn token(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// Whether two JSON numbers are the same number, bit for bit when either is
/// a float. `serde_json` compares floats numerically, under which the two
/// zeros are equal; this does not.
fn same_number(a: &serde_json::Number, b: &serde_json::Number) -> bool {
    match (a.is_f64(), b.is_f64()) {
        (true, true) => a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits),
        (false, false) => a == b,
        // An integer on one side and a float on the other are different
        // documents even when the values agree: `1` and `1.0` are not the
        // same bytes, and a typed field never changes between them.
        _ => false,
    }
}

/// Collects differences up to [`MAX_LISTED`] and counts all of them.
#[derive(Debug, Default)]
pub struct Differences {
    /// The first [`MAX_LISTED`] differences, in document order.
    pub listed: Vec<Difference>,
    /// How many there are.
    pub total: usize,
}

impl Differences {
    fn push(&mut self, pointer: &str, recorded: Option<&Value>, replayed: Option<&Value>) {
        self.total += 1;
        if self.listed.len() >= MAX_LISTED {
            return;
        }
        let distance = match (recorded, replayed) {
            (Some(Value::Number(a)), Some(Value::Number(b))) if a.is_f64() && b.is_f64() => {
                a.as_f64().zip(b.as_f64()).map(|(x, y)| ulps(x, y))
            }
            _ => None,
        };
        self.listed.push(Difference {
            pointer: pointer.to_string(),
            recorded: recorded.cloned(),
            replayed: replayed.cloned(),
            ulps: distance,
        });
    }

    /// Record a difference found by other means at `pointer`, unless one at
    /// or below that pointer is already listed.
    pub fn note(&mut self, pointer: &str, recorded: Option<&Value>, replayed: Option<&Value>) {
        let below = format!("{pointer}/");
        if self
            .listed
            .iter()
            .any(|d| d.pointer == pointer || d.pointer.starts_with(&below))
        {
            return;
        }
        self.push(pointer, recorded, replayed);
    }
}

/// Walk `recorded` and `replayed` together from `pointer`, recording every
/// leaf that differs. A member or an array element present on one side only
/// is one difference at its own pointer; a value whose JSON type differs is
/// one difference at that value. Pointers in `excluded` are skipped with
/// everything below them.
pub fn walk(
    pointer: &str,
    recorded: &Value,
    replayed: &Value,
    excluded: &[Exclusion],
    found: &mut Differences,
) {
    if excluded.iter().any(|e| e.pointer == pointer) {
        return;
    }
    match (recorded, replayed) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let below = format!("{pointer}/{}", token(key));
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => walk(&below, x, y, excluded, found),
                    (x, y) => {
                        if !excluded.iter().any(|e| e.pointer == below) {
                            found.push(&below, x, y);
                        }
                    }
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            for index in 0..a.len().max(b.len()) {
                let below = format!("{pointer}/{index}");
                match (a.get(index), b.get(index)) {
                    (Some(x), Some(y)) => walk(&below, x, y, excluded, found),
                    (x, y) => found.push(&below, x, y),
                }
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            if !same_number(a, b) {
                found.push(pointer, Some(recorded), Some(replayed));
            }
        }
        (a, b) => {
            // Null, booleans and strings compare as themselves; two values of
            // different JSON types are unequal by the derived comparison.
            if a != b {
                found.push(pointer, Some(a), Some(b));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn diff(a: &Value, b: &Value, excluded: &[Exclusion]) -> Differences {
        let mut found = Differences::default();
        walk("", a, b, excluded, &mut found);
        found
    }

    /// The distance against the definition: stepping a double `n` times
    /// through its neighbours gives a distance of `n`, across zero included.
    #[test]
    fn the_distance_counts_representable_doubles() {
        assert_eq!(ulps(1.0, 1.0), 0);
        assert_eq!(ulps(1.0, f64::from_bits(1.0_f64.to_bits() + 1)), 1);
        assert_eq!(ulps(-1.0, f64::from_bits((-1.0_f64).to_bits() + 3)), 3);
        // The two zeros are different bit patterns, one step apart.
        assert_eq!(ulps(0.0, -0.0), 1);
        // Smallest positive subnormal to its negative: +min, +0, -0, -min.
        assert_eq!(ulps(f64::from_bits(1), -f64::from_bits(1)), 3);
        // One binade of doubles has 2^52 members.
        assert_eq!(ulps(1.0, 2.0), 1 << 52);
        assert_eq!(ulps(2.0, 1.0), 1 << 52);
        // The whole finite range fits the counter.
        assert!(ulps(f64::MAX, f64::MIN) > 1 << 63);
        let mut x = -3.5e-300_f64;
        for _ in 0..1000 {
            x = f64::from_bits(x.to_bits() - 1); // towards zero for a negative
        }
        assert_eq!(ulps(-3.5e-300, x), 1000);
    }

    #[test]
    fn leaves_are_addressed_with_values_and_distances() {
        let energy = -74.963_063_154_137_74_f64;
        let moved = f64::from_bits(energy.to_bits() + 1);
        let a = json!({"energy": {"total": energy, "list": [1.0, 2.0, 3.0]},
                       "plan": {"level": "RHF/STO-3G"}, "a/b": {"~": 1}, "n": 4});
        let b = json!({"energy": {"total": moved, "list": [1.0, 2.5]},
                       "plan": {"level": "RHF/6-31G"}, "a/b": {"~": 2}, "n": 4, "new": null});
        let found = diff(&a, &b, &[]);
        let pointers: Vec<&str> = found.listed.iter().map(|d| d.pointer.as_str()).collect();
        assert_eq!(
            pointers,
            [
                "/a~1b/~0",
                "/energy/list/1",
                "/energy/list/2",
                "/energy/total",
                "/new",
                "/plan/level"
            ]
        );
        assert_eq!(found.total, 6);
        let total = &found.listed[3];
        assert_eq!(total.ulps, Some(1));
        assert_eq!(
            total
                .recorded
                .as_ref()
                .and_then(Value::as_f64)
                .map(f64::to_bits),
            Some(energy.to_bits())
        );
        assert_eq!(
            total
                .replayed
                .as_ref()
                .and_then(Value::as_f64)
                .map(f64::to_bits),
            Some(moved.to_bits())
        );
        // An element on one side only: present there, absent on the other.
        assert_eq!(found.listed[2].recorded, Some(json!(3.0)));
        assert_eq!(found.listed[2].replayed, None);
        assert_eq!(found.listed[4].recorded, None);
        assert_eq!(found.listed[4].replayed, Some(Value::Null));
        // A string has no distance; an integer pair has none either.
        assert_eq!(found.listed[5].ulps, None);
        assert_eq!(found.listed[0].ulps, None);
    }

    #[test]
    fn zeros_integer_spellings_and_types_are_not_conflated() {
        assert_eq!(diff(&json!({"x": 0.0}), &json!({"x": -0.0}), &[]).total, 1);
        assert_eq!(
            diff(&json!({"x": 0.0}), &json!({"x": -0.0}), &[]).listed[0].ulps,
            Some(1)
        );
        assert_eq!(diff(&json!({"x": 1}), &json!({"x": 1.0}), &[]).total, 1);
        assert_eq!(diff(&json!({"x": null}), &json!({"x": 0.0}), &[]).total, 1);
        assert_eq!(
            diff(&json!({"x": [1]}), &json!({"x": {"0": 1}}), &[]).total,
            1
        );
        assert_eq!(
            diff(&json!({"x": u64::MAX}), &json!({"x": u64::MAX}), &[]).total,
            0
        );
        assert_eq!(
            diff(&json!({"x": u64::MAX}), &json!({"x": u64::MAX - 1}), &[]).total,
            1
        );
        assert_eq!(
            diff(
                &json!([1.5, "a", true, null]),
                &json!([1.5, "a", true, null]),
                &[]
            )
            .total,
            0
        );
    }

    #[test]
    fn exclusions_cover_their_subtree_and_the_list_is_capped_not_the_count() {
        let excluded = [Exclusion {
            pointer: "/run/wall_seconds".into(),
            reason: "clock".into(),
        }];
        let a = json!({"run": {"wall_seconds": 1.0, "id": "a"}});
        let b = json!({"run": {"id": "a"}});
        assert_eq!(diff(&a, &b, &excluded).total, 0);
        assert_eq!(diff(&a, &b, &[]).listed[0].pointer, "/run/wall_seconds");

        let long: Vec<f64> = (0..1000).map(f64::from).collect();
        let other: Vec<f64> = long.iter().map(|v| v + 0.5).collect();
        let found = diff(&json!(long), &json!(other), &[]);
        assert_eq!((found.listed.len(), found.total), (MAX_LISTED, 1000));

        let mut noted = Differences::default();
        walk(
            "",
            &json!({"e": {"t": 1.0}}),
            &json!({"e": {"t": 2.0}}),
            &[],
            &mut noted,
        );
        noted.note("/e", None, None);
        assert_eq!(
            noted.total, 1,
            "a parent of a listed leaf is not listed again"
        );
        noted.note("/other", Some(&json!(1)), Some(&json!(2)));
        assert_eq!(noted.total, 2);
    }
}
