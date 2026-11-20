//! A small JSON Schema validator, for exactly the keywords the bundle uses.
//!
//! It exists so the schema can be tested against real documents without a new
//! dependency. It implements the keywords `schemars` emits for these types and
//! **refuses any other keyword**: a validator that skipped what it did not
//! understand would pass documents the schema rejects, and the test built on
//! it would certify nothing.
//!
//! # Strict keys
//!
//! JSON Schema lets an object carry keys its `properties` do not name unless
//! `additionalProperties` is `false`, and only the types with
//! `deny_unknown_fields` say so. [`Options::strict_keys`] reports those keys
//! anyway: a key the engine wrote that the schema does not describe is a hole
//! in the schema, whichever way serde treats it on the way back in.

use serde_json::{Map, Value};

/// How strictly to read the schema.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Report object keys that no `properties` entry describes, even where the
    /// schema leaves `additionalProperties` open.
    pub strict_keys: bool,
}

/// The canonical decimal `i128` pattern that `ExactInteger` declares. The one
/// `pattern` this validator knows; any other is refused as unimplemented.
const EXACT_INTEGER_PATTERN: &str = "^(0|-?[1-9][0-9]{0,38})$";

/// Keywords that annotate and never constrain.
const ANNOTATIONS: [&str; 5] = ["description", "title", "default", "$schema", "examples"];

/// Validate `value` against the definition `root` of a schema bundle.
///
/// Returns every violation, each prefixed with the JSON pointer of the value
/// it concerns. An empty list means the document conforms.
#[must_use]
pub fn validate(bundle: &Value, root: &str, value: &Value, options: Options) -> Vec<String> {
    let mut errors = Vec::new();
    let validator = Validator { bundle, options };
    let schema = Value::String(format!("#/$defs/{root}"));
    let mut reference = Map::new();
    reference.insert("$ref".into(), schema);
    validator.check(&Value::Object(reference), value, "", &mut errors);
    errors
}

struct Validator<'a> {
    bundle: &'a Value,
    options: Options,
}

impl Validator<'_> {
    fn check(&self, schema: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
        let schema = match schema {
            Value::Bool(true) => return,
            Value::Bool(false) => {
                errors.push(format!("{path}: no value is allowed here"));
                return;
            }
            Value::Object(schema) => schema,
            other => {
                errors.push(format!("{path}: schema is not an object: {other}"));
                return;
            }
        };
        for (keyword, argument) in schema {
            match keyword.as_str() {
                "$ref" => self.reference(argument, value, path, errors),
                "type" => type_check(argument, value, path, errors),
                "const" if value != argument => {
                    errors.push(format!("{path}: expected {argument}, found {value}"));
                }
                "enum" => {
                    if !argument.as_array().is_some_and(|a| a.contains(value)) {
                        errors.push(format!("{path}: {value} is not one of {argument}"));
                    }
                }
                // Object and array keywords are read together, once, below;
                // a matching `const` was handled by the guarded arm above.
                "properties"
                | "required"
                | "additionalProperties"
                | "items"
                | "prefixItems"
                | "minItems"
                | "maxItems"
                | "const" => {}
                "oneOf" | "anyOf" => self.alternatives(keyword, argument, value, path, errors),
                "allOf" => {
                    for part in argument.as_array().into_iter().flatten() {
                        self.check(part, value, path, errors);
                    }
                }
                "minimum" | "maximum" => bound(keyword, argument, value, path, errors),
                "minLength" | "maxLength" => length(keyword, argument, value, path, errors),
                "format" => format(argument, value, path, errors),
                "pattern" => pattern(argument, value, path, errors),
                other if ANNOTATIONS.contains(&other) => {}
                other => errors.push(format!(
                    "{path}: schema keyword `{other}` is not implemented by this validator"
                )),
            }
        }
        if let Value::Object(object) = value {
            self.object(schema, object, path, errors);
        }
        if let Value::Array(items) = value {
            self.array(schema, items, path, errors);
        }
    }

    fn reference(&self, argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
        let Some(target) = argument
            .as_str()
            .and_then(|r| r.strip_prefix("#/$defs/"))
            .and_then(|name| self.bundle.get("$defs")?.get(name))
        else {
            errors.push(format!("{path}: unresolvable $ref {argument}"));
            return;
        };
        self.check(target, value, path, errors);
    }

    fn alternatives(
        &self,
        keyword: &str,
        argument: &Value,
        value: &Value,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        let Some(options) = argument.as_array() else {
            errors.push(format!("{path}: `{keyword}` is not an array"));
            return;
        };
        let mut matched = 0usize;
        let mut closest: Option<Vec<String>> = None;
        for option in options {
            let mut attempt = Vec::new();
            self.check(option, value, path, &mut attempt);
            if attempt.is_empty() {
                matched += 1;
            } else if closest.as_ref().is_none_or(|c| attempt.len() < c.len()) {
                closest = Some(attempt);
            }
        }
        match (keyword, matched) {
            (_, 0) => {
                errors.push(format!(
                    "{path}: matches none of the {} `{keyword}` alternatives; closest:",
                    options.len()
                ));
                errors.extend(closest.unwrap_or_default());
            }
            ("oneOf", n) if n > 1 => {
                errors.push(format!(
                    "{path}: matches {n} `oneOf` alternatives, exactly one is required"
                ));
            }
            _ => {}
        }
    }

    fn object(
        &self,
        schema: &Map<String, Value>,
        object: &Map<String, Value>,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        let properties = schema.get("properties").and_then(Value::as_object);
        for key in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !object.contains_key(key) {
                errors.push(format!("{path}: missing required key `{key}`"));
            }
        }
        let additional = schema.get("additionalProperties");
        for (key, item) in object {
            let child = format!("{path}/{key}");
            if let Some(property) = properties.and_then(|p| p.get(key)) {
                self.check(property, item, &child, errors);
            } else if let Some(additional) = additional {
                self.check(additional, item, &child, errors);
            } else if self.options.strict_keys && (properties.is_some() || is_object_type(schema)) {
                errors.push(format!("{child}: key not described by the schema"));
            }
        }
    }

    fn array(
        &self,
        schema: &Map<String, Value>,
        items: &[Value],
        path: &str,
        errors: &mut Vec<String>,
    ) {
        let prefix = schema
            .get("prefixItems")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        for (index, item) in items.iter().enumerate() {
            let child = format!("{path}/{index}");
            if let Some(position) = prefix.get(index) {
                self.check(position, item, &child, errors);
            } else if let Some(rest) = schema.get("items") {
                self.check(rest, item, &child, errors);
            }
        }
        let count = items.len() as u64;
        if let Some(min) = schema.get("minItems").and_then(Value::as_u64)
            && count < min
        {
            errors.push(format!("{path}: {count} items, at least {min} required"));
        }
        if let Some(max) = schema.get("maxItems").and_then(Value::as_u64)
            && count > max
        {
            errors.push(format!("{path}: {count} items, at most {max} allowed"));
        }
    }
}

fn is_object_type(schema: &Map<String, Value>) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(types)) => types.iter().any(|t| t == "object"),
        _ => false,
    }
}

fn type_check(argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
    let allowed: Vec<&str> = match argument {
        Value::String(t) => vec![t.as_str()],
        Value::Array(types) => types.iter().filter_map(Value::as_str).collect(),
        _ => {
            errors.push(format!("{path}: malformed `type` {argument}"));
            return;
        }
    };
    let fits = |t: &str| match t {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        // Integral in the wire form, as the engine writes it: `3`, never `3.0`.
        "integer" => value.is_i64() || value.is_u64(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    };
    if !allowed.iter().any(|t| fits(t)) {
        errors.push(format!("{path}: expected {argument}, found {value}"));
    }
}

fn bound(keyword: &str, argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
    let (Some(limit), Some(number)) = (argument.as_f64(), value.as_f64()) else {
        return;
    };
    let violated = if keyword == "minimum" {
        number < limit
    } else {
        number > limit
    };
    if violated {
        errors.push(format!("{path}: {value} violates {keyword} {argument}"));
    }
}

fn length(keyword: &str, argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
    let (Some(limit), Some(text)) = (argument.as_u64(), value.as_str()) else {
        return;
    };
    let count = text.chars().count() as u64;
    let violated = if keyword == "minLength" {
        count < limit
    } else {
        count > limit
    };
    if violated {
        errors.push(format!("{path}: length {count} violates {keyword} {limit}"));
    }
}

/// Integer formats are the widths of the Rust fields, so a value outside one
/// is a value the engine could neither have written nor read back.
fn format(argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
    let Some(format) = argument.as_str() else {
        errors.push(format!("{path}: malformed `format` {argument}"));
        return;
    };
    let range: Option<(i128, i128)> = match format {
        "uint8" => Some((0, i128::from(u8::MAX))),
        "uint16" => Some((0, i128::from(u16::MAX))),
        "uint32" => Some((0, i128::from(u32::MAX))),
        "uint64" | "uint" => Some((0, i128::from(u64::MAX))),
        "int8" => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        "int16" => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        "int32" => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        "int64" | "int" => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        "double" | "float" => None,
        other => {
            errors.push(format!("{path}: format `{other}` is not implemented"));
            return;
        }
    };
    let Some((low, high)) = range else { return };
    let integer = value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from));
    if let Some(integer) = integer
        && !(low..=high).contains(&integer)
    {
        errors.push(format!("{path}: {integer} does not fit `{format}`"));
    }
}

fn pattern(argument: &Value, value: &Value, path: &str, errors: &mut Vec<String>) {
    if argument.as_str() != Some(EXACT_INTEGER_PATTERN) {
        errors.push(format!(
            "{path}: pattern {argument} is not implemented by this validator"
        ));
        return;
    }
    let Some(text) = value.as_str() else { return };
    let digits = text.strip_prefix('-').unwrap_or(text);
    let canonical = text == "0"
        || (!digits.is_empty()
            && digits.len() <= 39
            && digits.bytes().all(|b| b.is_ascii_digit())
            && !digits.starts_with('0'));
    if !canonical {
        errors.push(format!(
            "{path}: {value} is not a canonical decimal integer"
        ));
    }
}
