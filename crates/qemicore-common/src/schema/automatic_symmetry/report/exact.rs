//! Lossless signed integer transport through JSON, TOML and canonical hashing.
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::fmt;

/// An i128 serialized as a canonical base-ten string, never as a JSON number.
///
/// Parsing validates the scalar spelling/domain only. It does not establish
/// positive/reduced rational-origin semantics or validate a symmetry receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactInteger(i128);

impl From<i128> for ExactInteger {
    fn from(value: i128) -> Self {
        Self(value)
    }
}

impl From<ExactInteger> for i128 {
    fn from(value: ExactInteger) -> Self {
        value.0
    }
}

impl Serialize for ExactInteger {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for ExactInteger {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct IntegerVisitor;
        impl de::Visitor<'_> for IntegerVisitor {
            type Value = ExactInteger;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a canonical decimal i128 string")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                // Even i128::MIN needs only 40 bytes. Bound parsing and the
                // formatting comparison independently of untrusted input size.
                if value.len() > 40 {
                    return Err(E::custom("decimal i128 string exceeds 40 bytes"));
                }
                let integer = value.parse::<i128>().map_err(E::custom)?;
                if integer.to_string() != value {
                    return Err(E::custom("noncanonical decimal i128 string"));
                }
                Ok(ExactInteger(integer))
            }
        }
        deserializer.deserialize_str(IntegerVisitor)
    }
}

// Hand-written because the serde impls above are: the wire form is a canonical
// base-ten string, which a derive would describe as a number.
#[cfg(feature = "json-schema")]
impl schemars::JsonSchema for ExactInteger {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ExactInteger".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "pattern": "^(0|-?[1-9][0-9]{0,38})$",
            "description": "A signed 128-bit integer as its canonical base-ten string.",
        })
    }
}
