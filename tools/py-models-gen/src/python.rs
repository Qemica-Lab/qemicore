//! Python dataclass modules from the two schema bundles.
//!
//! # What a model is
//!
//! Every object definition becomes a `@dataclass(kw_only=True)` subclass of
//! `_runtime.Model`, with one annotated field per JSON key and a
//! `__qemicore__` record the runtime reads to decode and encode it. Every
//! internally or adjacently tagged enum becomes a base class plus one dataclass
//! per variant (`RespResult` → `RespResultComputed`, `RespResultUnavailable`
//! …), the tag a `Literal` field defaulted to its value; `RespResult.from_dict`
//! dispatches on the tag. A unit-only enum becomes a `Literal` alias, and an
//! untagged enum a base class over its titled variants (objects) or a union
//! alias (scalars). Nothing else is translated: a schema construct outside
//! that list is refused with [`QError::Unsupported`] naming where it is, rather
//! than generated as `Any`.
//!
//! # Which fields are optional
//!
//! A field is *required* in Python — no default, `from_dict` refuses a
//! document without it — exactly when the deserialize contract requires it.
//! Every other field defaults to `None`, which means "absent: the engine
//! applies its own default"; the generator never copies a Rust default into
//! Python, because two copies of a default drift. The serialize contract says
//! which fields the engine always writes, and the runtime uses it for one
//! thing: a `None` on a field the engine writes as `null` is emitted as
//! `null`.
//!
//! # Round trip
//!
//! `from_dict` records which keys were absent and which were an explicit
//! `null`, so `to_dict(from_dict(d))` reproduces `d` key for key — including a
//! hand-written job that leaves defaults out. Keys come back in schema order
//! (alphabetical: the schema's maps are sorted, and the Rust declaration order
//! is not in it), so the comparison that holds is on canonical JSON with
//! sorted keys. Unknown keys are **refused** on a type with
//! `deny_unknown_fields` (the schema says `additionalProperties: false`) and
//! **kept and re-emitted** on any other, where serde would ignore them.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use qemicore_common::{QError, Result};
use serde_json::{Map, Value};

use crate::schema::{ROOTS, definitions};

/// The generated module each root's types land in, in claiming order.
const MODULES: [(&str, &[&str], &str); 4] = [
    (
        "job",
        &["JobSpec"],
        "The job document (`JobSpec`) and every type it reaches.",
    ),
    (
        "result",
        &["CalcResult"],
        "The result document (`CalcResult`) and the types it reaches that a job does not.",
    ),
    (
        "plan",
        &["PlanDocument"],
        "The plan document (`PlanDocument`), what a request would run before it runs.",
    ),
    (
        "graph",
        &["GraphSpec", "GraphResult", "GraphPlan"],
        "The workflow graph documents: the request, its result and its plan.",
    ),
];

/// Roots whose class renders itself in a notebook through the Rust report
/// renderer, and the binding function that does it.
const RENDERERS: [(&str, &str); 3] = [
    ("CalcResult", "render_markdown"),
    ("GraphResult", "render_graph_markdown"),
    ("GraphPlan", "render_graph_plan_markdown"),
];

/// Names a generated class may not take: the generated modules' own imports
/// and the package's non-generated exports. (`Model` is free: the runtime base
/// is only ever spelled `_rt.Model`, and the package exports it as
/// `QemicoreModel`, because the factory optimiser has a type called `Model`.)
const RESERVED: [&str; 10] = [
    "Any",
    "Callable",
    "ClassVar",
    "Literal",
    "QemicoreModel",
    "SchemaError",
    "annotations",
    "dataclass",
    "importlib",
    "run",
];

/// Python keywords, which cannot be attribute names.
const KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

/// Methods every model has, which a field may not shadow.
const METHODS: [&str; 4] = ["from_dict", "to_dict", "from_json", "to_json"];

/// Keywords that annotate and never constrain.
const ANNOTATIONS: [&str; 3] = ["description", "title", "default"];

/// A field or element type.
#[derive(Debug, Clone, PartialEq)]
enum Ty {
    Any,
    Bool,
    Str {
        min: Option<u64>,
        max: Option<u64>,
        pattern: Option<String>,
    },
    Int {
        low: i128,
        high: i128,
    },
    Float {
        low: Option<f64>,
        high: Option<f64>,
    },
    Lit(Vec<String>),
    Opt(Box<Ty>),
    Arr {
        item: Box<Ty>,
        min: Option<u64>,
        max: Option<u64>,
    },
    Tuple(Vec<Ty>),
    Map(Box<Ty>),
    Ref(String),
    /// A scalar untagged enum, at definition level only.
    Union(Vec<Ty>),
}

#[derive(Debug)]
struct Field {
    key: String,
    attr: String,
    ty: Ty,
    /// The deserialize contract requires it.
    required: bool,
    /// The serialize contract always writes it.
    emitted: bool,
    description: Option<String>,
    default: Option<Value>,
}

#[derive(Debug)]
struct Object {
    closed: bool,
    fields: Vec<Field>,
}

#[derive(Debug)]
enum Kind {
    Struct(Object),
    Tagged {
        tag: String,
        variants: Vec<(String, String, Option<String>, Object)>,
    },
    UntaggedObjects(Vec<(String, Option<String>, Object)>),
    Alias(Ty),
}

#[derive(Debug)]
struct Def {
    name: String,
    description: Option<String>,
    kind: Kind,
}

fn unsupported(at: &str, what: &str) -> QError {
    QError::Unsupported {
        what: format!("schema construct at {at}: {what}"),
        hint: Some(
            "extend tools/py-models-gen/src/python.rs to translate it; it refuses rather \
             than emitting a looser Python type"
                .into(),
        ),
    }
}

fn description(schema: &Map<String, Value>) -> Option<String> {
    schema
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn only_keys(schema: &Map<String, Value>, allowed: &[&str], at: &str) -> Result<()> {
    for key in schema.keys() {
        if !allowed.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
            return Err(unsupported(at, &format!("keyword `{key}`")));
        }
    }
    Ok(())
}

fn integer_bound(value: Option<&Value>) -> Option<i128> {
    let value = value?;
    value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
        .or_else(|| {
            value
                .as_f64()
                .filter(|f| f.fract() == 0.0 && f.abs() < 1e30)
                .map(|f| {
                    #[allow(clippy::cast_possible_truncation)]
                    let truncated = f as i128;
                    truncated
                })
        })
}

fn integer_range(format: Option<&str>, at: &str) -> Result<(i128, i128)> {
    Ok(match format {
        Some("uint8") => (0, i128::from(u8::MAX)),
        Some("uint16") => (0, i128::from(u16::MAX)),
        Some("uint32") => (0, i128::from(u32::MAX)),
        Some("uint64" | "uint") => (0, i128::from(u64::MAX)),
        Some("int8") => (i128::from(i8::MIN), i128::from(i8::MAX)),
        Some("int16") => (i128::from(i16::MIN), i128::from(i16::MAX)),
        Some("int32") => (i128::from(i32::MIN), i128::from(i32::MAX)),
        Some("int64" | "int") | None => (i128::from(i64::MIN), i128::from(i64::MAX)),
        Some(other) => return Err(unsupported(at, &format!("integer format `{other}`"))),
    })
}

/// The type of a field or element schema.
fn ty(schema: &Value, at: &str) -> Result<Ty> {
    let schema = match schema {
        Value::Bool(true) => return Ok(Ty::Any),
        Value::Object(schema) => schema,
        other => return Err(unsupported(at, &format!("schema {other}"))),
    };
    if schema.keys().all(|k| ANNOTATIONS.contains(&k.as_str())) {
        return Ok(Ty::Any);
    }
    if let Some(reference) = schema.get("$ref") {
        only_keys(schema, &["$ref"], at)?;
        let name = reference
            .as_str()
            .and_then(|r| r.strip_prefix("#/$defs/"))
            .ok_or_else(|| unsupported(at, &format!("$ref {reference}")))?;
        return Ok(Ty::Ref(name.to_string()));
    }
    if let Some(alternatives) = schema.get("anyOf") {
        only_keys(schema, &["anyOf"], at)?;
        let alternatives = alternatives.as_array().map_or(&[][..], Vec::as_slice);
        let null = Value::Object(Map::from_iter([("type".into(), "null".into())]));
        return match alternatives {
            [a, b] if *b == null => Ok(Ty::Opt(Box::new(ty(a, at)?))),
            [a, b] if *a == null => Ok(Ty::Opt(Box::new(ty(b, at)?))),
            _ => Err(unsupported(at, "an inline `anyOf` other than T-or-null")),
        };
    }
    if let Some(constant) = schema.get("const") {
        only_keys(schema, &["const", "type"], at)?;
        let constant = constant
            .as_str()
            .ok_or_else(|| unsupported(at, &format!("non-string const {constant}")))?;
        return Ok(Ty::Lit(vec![constant.to_string()]));
    }
    if let Some(values) = schema.get("enum") {
        only_keys(schema, &["enum", "type"], at)?;
        let values = values
            .as_array()
            .into_iter()
            .flatten()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| unsupported(at, "an `enum` that is not all strings"))?;
        return Ok(Ty::Lit(values));
    }
    let kind = match schema.get("type") {
        Some(Value::String(kind)) => kind.as_str(),
        Some(Value::Array(kinds)) => {
            let kinds: Vec<&str> = kinds.iter().filter_map(Value::as_str).collect();
            return match kinds.as_slice() {
                [kind, "null"] | ["null", kind] => {
                    let mut inner = schema.clone();
                    inner.insert("type".into(), Value::String((*kind).to_string()));
                    Ok(Ty::Opt(Box::new(ty(&Value::Object(inner), at)?)))
                }
                _ => Err(unsupported(at, &format!("type list {kinds:?}"))),
            };
        }
        _ => {
            return Err(unsupported(
                at,
                "a schema with no `type`, `$ref` or `const`",
            ));
        }
    };
    typed(kind, schema, at)
}

/// The type of a schema with a single `type`.
fn typed(kind: &str, schema: &Map<String, Value>, at: &str) -> Result<Ty> {
    match kind {
        "boolean" => {
            only_keys(schema, &["type"], at)?;
            Ok(Ty::Bool)
        }
        "string" => {
            only_keys(
                schema,
                &["type", "minLength", "maxLength", "pattern", "format"],
                at,
            )?;
            if let Some(format) = schema.get("format") {
                return Err(unsupported(at, &format!("string format {format}")));
            }
            Ok(Ty::Str {
                min: schema.get("minLength").and_then(Value::as_u64),
                max: schema.get("maxLength").and_then(Value::as_u64),
                pattern: schema
                    .get("pattern")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            })
        }
        "integer" => {
            only_keys(schema, &["type", "format", "minimum", "maximum"], at)?;
            let (mut low, mut high) =
                integer_range(schema.get("format").and_then(Value::as_str), at)?;
            if let Some(minimum) = integer_bound(schema.get("minimum")) {
                low = low.max(minimum);
            }
            if let Some(maximum) = integer_bound(schema.get("maximum")) {
                high = high.min(maximum);
            }
            Ok(Ty::Int { low, high })
        }
        "number" => {
            only_keys(schema, &["type", "format", "minimum", "maximum"], at)?;
            match schema.get("format").and_then(Value::as_str) {
                None | Some("double" | "float") => {}
                Some(other) => return Err(unsupported(at, &format!("number format `{other}`"))),
            }
            Ok(Ty::Float {
                low: schema.get("minimum").and_then(Value::as_f64),
                high: schema.get("maximum").and_then(Value::as_f64),
            })
        }
        "array" => array(schema, at),
        "object" => {
            only_keys(schema, &["type", "additionalProperties"], at)?;
            match schema.get("additionalProperties") {
                None | Some(Value::Bool(true)) => Ok(Ty::Map(Box::new(Ty::Any))),
                Some(Value::Bool(false)) => Err(unsupported(at, "an object that admits no keys")),
                Some(values) => Ok(Ty::Map(Box::new(ty(values, &format!("{at}{{}}"))?))),
            }
        }
        other => Err(unsupported(at, &format!("type `{other}`"))),
    }
}

/// The type of an array schema: a list, or a fixed-length tuple.
fn array(schema: &Map<String, Value>, at: &str) -> Result<Ty> {
    only_keys(
        schema,
        &["type", "items", "prefixItems", "minItems", "maxItems"],
        at,
    )?;
    if let Some(prefix) = schema.get("prefixItems") {
        let positions = prefix.as_array().map_or(&[][..], Vec::as_slice);
        let count = positions.len() as u64;
        let fixed = schema.get("minItems").and_then(Value::as_u64) == Some(count)
            && schema.get("maxItems").and_then(Value::as_u64) == Some(count)
            && schema.get("items").is_none_or(|i| *i == Value::Bool(false));
        if !fixed {
            return Err(unsupported(at, "a `prefixItems` array of open length"));
        }
        return positions
            .iter()
            .enumerate()
            .map(|(i, p)| ty(p, &format!("{at}[{i}]")))
            .collect::<Result<Vec<_>>>()
            .map(Ty::Tuple);
    }
    let item = match schema.get("items") {
        Some(items) => ty(items, &format!("{at}[]"))?,
        None => Ty::Any,
    };
    Ok(Ty::Arr {
        item: Box::new(item),
        min: schema.get("minItems").and_then(Value::as_u64),
        max: schema.get("maxItems").and_then(Value::as_u64),
    })
}

fn camel(text: &str) -> String {
    text.split(['_', '-', ' '])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let lower = part.to_ascii_lowercase();
            let mut chars = lower.chars();
            chars.next().map_or_else(String::new, |first| {
                first.to_ascii_uppercase().to_string() + chars.as_str()
            })
        })
        .collect()
}

fn attribute(key: &str) -> String {
    let mut attr: String = key
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if attr.is_empty() || attr.starts_with(|c: char| c.is_ascii_digit()) {
        attr.insert(0, '_');
    }
    if KEYWORDS.contains(&attr.as_str()) || METHODS.contains(&attr.as_str()) {
        attr.push('_');
    }
    attr
}

fn required(schema: &Map<String, Value>) -> BTreeSet<String> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// An object schema under both contracts.
fn object(ser: &Map<String, Value>, de: &Map<String, Value>, at: &str) -> Result<Object> {
    only_keys(
        ser,
        &["type", "properties", "required", "additionalProperties"],
        at,
    )?;
    let closed = match ser.get("additionalProperties") {
        None => false,
        Some(Value::Bool(false)) => true,
        Some(other) => {
            return Err(unsupported(
                at,
                &format!("additionalProperties {other} beside named properties"),
            ));
        }
    };
    let emitted = required(ser);
    let demanded = required(de);
    let empty = Map::new();
    let ser_properties = ser
        .get("properties")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let de_properties = de
        .get("properties")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if ser_properties.keys().ne(de_properties.keys()) {
        return Err(unsupported(
            at,
            "properties differ between the two contracts",
        ));
    }
    let mut fields = Vec::with_capacity(ser_properties.len());
    let mut attrs = BTreeSet::new();
    for (key, schema) in ser_properties {
        let here = format!("{at}.{key}");
        let field_ty = ty(schema, &here)?;
        if ty(&de_properties[key], &here)? != field_ty {
            return Err(unsupported(
                &here,
                "a type that differs between the contracts",
            ));
        }
        let attr = attribute(key);
        if !attrs.insert(attr.clone()) {
            return Err(unsupported(
                &here,
                &format!("attribute `{attr}` taken twice"),
            ));
        }
        fields.push(Field {
            key: key.clone(),
            attr,
            ty: field_ty,
            required: demanded.contains(key),
            emitted: emitted.contains(key),
            description: schema.as_object().and_then(description),
            default: de_properties[key].get("default").cloned(),
        });
    }
    for key in emitted.iter().chain(&demanded) {
        if !ser_properties.contains_key(key) {
            return Err(unsupported(
                at,
                &format!("required key `{key}` with no property"),
            ));
        }
    }
    Ok(Object { closed, fields })
}

fn as_object<'a>(value: &'a Value, at: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| unsupported(at, "a definition that is not an object"))
}

fn classify(name: &str, ser: &Value, de: &Value) -> Result<Def> {
    let at = name;
    let ser = as_object(ser, at)?;
    let de = as_object(de, at)?;
    let kind = if ser.contains_key("properties") {
        Kind::Struct(object(ser, de, at)?)
    } else if let Some(variants) = ser.get("oneOf").and_then(Value::as_array) {
        only_keys(ser, &["oneOf"], at)?;
        let de_variants = de.get("oneOf").and_then(Value::as_array);
        let de_variants = de_variants
            .filter(|d| d.len() == variants.len())
            .ok_or_else(|| unsupported(at, "`oneOf` differs between the contracts"))?;
        oneof(name, variants, de_variants)?
    } else if let Some(variants) = ser.get("anyOf").and_then(Value::as_array) {
        only_keys(ser, &["anyOf"], at)?;
        let de_variants = de.get("anyOf").and_then(Value::as_array);
        let de_variants = de_variants
            .filter(|d| d.len() == variants.len())
            .ok_or_else(|| unsupported(at, "`anyOf` differs between the contracts"))?;
        untagged(name, variants, de_variants)?
    } else if ser.contains_key("type") {
        let mut bare = ser.clone();
        bare.remove("description");
        Kind::Alias(ty(&Value::Object(bare), at)?)
    } else {
        return Err(unsupported(at, "a definition with no recognised shape"));
    };
    Ok(Def {
        name: name.to_string(),
        description: description(ser),
        kind,
    })
}

fn oneof(name: &str, variants: &[Value], de_variants: &[Value]) -> Result<Kind> {
    let at = name;
    // A unit-only enum: every variant a string constant.
    let constants: Option<Vec<String>> = variants
        .iter()
        .map(|v| {
            let v = v.as_object()?;
            let keys_ok = v.keys().all(|k| {
                ["const", "type"].contains(&k.as_str()) || ANNOTATIONS.contains(&k.as_str())
            });
            keys_ok.then(|| v.get("const")?.as_str().map(str::to_string))?
        })
        .collect();
    if let Some(constants) = constants {
        return Ok(Kind::Alias(Ty::Lit(constants)));
    }
    let objects = variants
        .iter()
        .map(|v| as_object(v, at))
        .collect::<Result<Vec<_>>>()?;
    // The tag: a key every variant requires and fixes to a string constant.
    let tag = objects
        .first()
        .and_then(|first| first.get("properties")?.as_object())
        .into_iter()
        .flat_map(|p| p.keys())
        .find(|key| {
            objects.iter().all(|o| {
                required(o).contains(*key)
                    && o.get("properties")
                        .and_then(|p| p.get(*key))
                        .and_then(|p| p.get("const"))
                        .is_some_and(Value::is_string)
            })
        })
        .cloned()
        .ok_or_else(|| unsupported(at, "a `oneOf` whose object variants share no constant tag"))?;
    let mut out = Vec::with_capacity(objects.len());
    for (index, (ser, de)) in objects.iter().zip(de_variants).enumerate() {
        let value = ser["properties"][&tag]["const"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let here = format!("{at}/oneOf[{index}]({value})");
        let class = format!("{name}{}", camel(&value));
        let body = object(ser, as_object(de, &here)?, &here)?;
        out.push((value, class, description(ser), body));
    }
    Ok(Kind::Tagged { tag, variants: out })
}

fn untagged(name: &str, variants: &[Value], de_variants: &[Value]) -> Result<Kind> {
    let at = name;
    let objects: Vec<bool> = variants
        .iter()
        .map(|v| v.get("properties").is_some())
        .collect();
    if objects.iter().all(|o| *o) {
        let mut out = Vec::with_capacity(variants.len());
        for (index, (ser, de)) in variants.iter().zip(de_variants).enumerate() {
            let here = format!("{at}/anyOf[{index}]");
            let ser = as_object(ser, &here)?;
            let title = ser
                .get("title")
                .and_then(Value::as_str)
                .ok_or_else(|| unsupported(&here, "an untagged object variant with no title"))?;
            let class = format!("{name}{}", camel(title));
            let body = object(ser, as_object(de, &here)?, &here)?;
            out.push((class, description(ser), body));
        }
        return Ok(Kind::UntaggedObjects(out));
    }
    if objects.iter().any(|o| *o) {
        return Err(unsupported(
            at,
            "an untagged enum mixing objects and scalars",
        ));
    }
    // Scalars only: a union alias, decoded first match first, as serde does.
    let members = variants
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut bare = v.as_object().cloned().unwrap_or_default();
            bare.remove("title");
            ty(&Value::Object(bare), &format!("{at}/anyOf[{i}]"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Kind::Alias(Ty::Union(members)))
}

fn references(ty: &Ty, out: &mut BTreeSet<String>) {
    match ty {
        Ty::Ref(name) => {
            out.insert(name.clone());
        }
        Ty::Opt(inner) | Ty::Map(inner) | Ty::Arr { item: inner, .. } => references(inner, out),
        Ty::Tuple(items) | Ty::Union(items) => items.iter().for_each(|t| references(t, out)),
        _ => {}
    }
}

fn def_references(def: &Def) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut fields = |object: &Object| {
        for field in &object.fields {
            references(&field.ty, &mut out);
        }
    };
    match &def.kind {
        Kind::Struct(object) => fields(object),
        Kind::Tagged { variants, .. } => variants.iter().for_each(|v| fields(&v.3)),
        Kind::UntaggedObjects(variants) => variants.iter().for_each(|v| fields(&v.2)),
        Kind::Alias(ty) => references(ty, &mut out),
    }
    out
}

fn py_str(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".into())
}

fn py_float(value: f64) -> String {
    let text = format!("{value:?}");
    if value.is_finite() {
        text
    } else {
        "None".into()
    }
}

fn annotation(ty: &Ty) -> String {
    match ty {
        Ty::Any => "Any".into(),
        Ty::Bool => "bool".into(),
        Ty::Str { .. } => "str".into(),
        Ty::Int { .. } => "int".into(),
        Ty::Float { .. } => "float".into(),
        Ty::Lit(values) => format!(
            "Literal[{}]",
            values
                .iter()
                .map(|v| py_str(v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Ty::Opt(inner) => format!("{} | None", annotation(inner)),
        Ty::Arr { item, .. } => format!("list[{}]", annotation(item)),
        Ty::Tuple(items) => format!(
            "tuple[{}]",
            items.iter().map(annotation).collect::<Vec<_>>().join(", ")
        ),
        Ty::Union(members) => members
            .iter()
            .map(annotation)
            .collect::<Vec<_>>()
            .join(" | "),
        Ty::Map(inner) => format!("dict[str, {}]", annotation(inner)),
        Ty::Ref(name) => name.clone(),
    }
}

fn runtime(ty: &Ty) -> String {
    match ty {
        Ty::Any => "_rt.ANY".into(),
        Ty::Bool => "_rt.BOOL".into(),
        Ty::Str {
            min: None,
            max: None,
            pattern: None,
        } => "_rt.STR".into(),
        Ty::Str { min, max, pattern } => format!(
            "_rt.Str({}, {}, {})",
            min.map_or("None".into(), |m| m.to_string()),
            max.map_or("None".into(), |m| m.to_string()),
            pattern.as_deref().map_or("None".into(), py_str)
        ),
        Ty::Int { low, high } => format!("_rt.Int({low}, {high})"),
        Ty::Float {
            low: None,
            high: None,
        } => "_rt.FLOAT".into(),
        Ty::Float { low, high } => format!(
            "_rt.Float({}, {})",
            low.map_or("None".into(), py_float),
            high.map_or("None".into(), py_float)
        ),
        Ty::Lit(values) => format!(
            "_rt.Lit(({},))",
            values
                .iter()
                .map(|v| py_str(v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Ty::Opt(inner) => format!("_rt.Opt({})", runtime(inner)),
        Ty::Arr { item, min, max } => match (min, max) {
            (None, None) => format!("_rt.Arr({})", runtime(item)),
            _ => format!(
                "_rt.Arr({}, {}, {})",
                runtime(item),
                min.map_or("None".into(), |m| m.to_string()),
                max.map_or("None".into(), |m| m.to_string())
            ),
        },
        Ty::Tuple(items) => format!(
            "_rt.Tup(({},))",
            items.iter().map(runtime).collect::<Vec<_>>().join(", ")
        ),
        Ty::Union(members) => format!(
            "_rt.Union(({},))",
            members.iter().map(runtime).collect::<Vec<_>>().join(", ")
        ),
        Ty::Map(inner) => format!("_rt.Map({})", runtime(inner)),
        Ty::Ref(name) => format!("_rt.Ref({})", py_str(name)),
    }
}

/// Text safe inside a `"""` docstring.
fn docstring_text(text: &str) -> String {
    let mut text = text.replace('\\', "\\\\").replace("\"\"\"", "\\\"\\\"\\\"");
    if text.ends_with('"') {
        text.pop();
        text.push_str("\\\"");
    }
    text
}

fn indent(text: &str, by: &str) -> String {
    text.lines()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                format!("{by}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn write_docstring(out: &mut String, summary: Option<&str>, fallback: &str, fields: &[Field]) {
    let summary = summary.unwrap_or(fallback);
    let _ = writeln!(out, "    \"\"\"{}", docstring_text(summary).trim_end());
    let documented: Vec<&Field> = fields.iter().collect();
    if !documented.is_empty() {
        let _ = writeln!(out, "\n    Attributes:");
        for field in documented {
            let mut entry = field
                .description
                .as_deref()
                .unwrap_or("(undocumented in the Rust source)")
                .trim()
                .to_string();
            if field.attr != field.key {
                let _ = write!(entry, "\n\nJSON key `{}`.", field.key);
            }
            if !field.required {
                match &field.default {
                    Some(default) => {
                        let _ = write!(
                            entry,
                            "\n\nOptional; `None` means absent, and the engine then uses `{default}`."
                        );
                    }
                    None => entry.push_str("\n\nOptional; `None` means absent."),
                }
            }
            let entry = docstring_text(&entry);
            let mut lines = entry.lines();
            let first = lines.next().unwrap_or_default();
            let _ = writeln!(out, "        {}: {}", field.attr, first.trim_end());
            let rest: Vec<&str> = lines.collect();
            if !rest.is_empty() {
                let _ = writeln!(out, "{}", indent(&rest.join("\n"), "            "));
            }
        }
    }
    let _ = writeln!(out, "    \"\"\"");
}

fn write_fields(out: &mut String, object: &Object, tag: Option<(&str, &str)>) {
    for field in &object.fields {
        let annotation = annotation(&field.ty);
        match tag {
            Some((key, value)) if key == field.key => {
                let _ = writeln!(out, "    {}: {annotation} = {}", field.attr, py_str(value));
            }
            _ if field.required => {
                let _ = writeln!(out, "    {}: {annotation}", field.attr);
            }
            _ => {
                let annotation = match field.ty {
                    Ty::Opt(_) => annotation,
                    _ => format!("{annotation} | None"),
                };
                let _ = writeln!(out, "    {}: {annotation} = None", field.attr);
            }
        }
    }
    let _ = writeln!(
        out,
        "\n    __qemicore__: ClassVar[_rt.Struct] = _rt.Struct(closed={}, fields=(",
        if object.closed { "True" } else { "False" }
    );
    for field in &object.fields {
        let _ = writeln!(
            out,
            "        _rt.Field({}, {}, {}, required={}, emitted={}),",
            py_str(&field.key),
            py_str(&field.attr),
            runtime(&field.ty),
            if field.required { "True" } else { "False" },
            if field.emitted { "True" } else { "False" },
        );
    }
    let _ = writeln!(out, "    ))");
}

fn write_class(
    out: &mut String,
    name: &str,
    base: &str,
    summary: Option<&str>,
    object: &Object,
    tag: Option<(&str, &str)>,
) {
    let renderer = RENDERERS.iter().find(|(root, _)| *root == name);
    let bases = if renderer.is_some() {
        format!("{base}, _rt.MarkdownReport")
    } else {
        base.to_string()
    };
    let _ = writeln!(
        out,
        "\n\n@_rt.model\n@dataclass(kw_only=True)\nclass {name}({bases}):"
    );
    let fallback = format!("The `{name}` block.");
    write_docstring(out, summary, &fallback, &object.fields);
    out.push('\n');
    write_fields(out, object, tag);
    if let Some((_, function)) = renderer {
        let _ = writeln!(
            out,
            "\n    _qemicore_renderer: ClassVar[str] = {}",
            py_str(function)
        );
    }
}

fn write_def(out: &mut String, def: &Def) {
    let name = def.name.as_str();
    match &def.kind {
        Kind::Struct(object) => {
            write_class(
                out,
                name,
                "_rt.Model",
                def.description.as_deref(),
                object,
                None,
            );
        }
        Kind::Tagged { tag, variants } => {
            let _ = writeln!(out, "\n\n@_rt.model\nclass {name}(_rt.Model):");
            let summary = def.description.as_deref().unwrap_or("A tagged union.");
            let _ = writeln!(
                out,
                "    \"\"\"{}\n\n    Tagged by `{tag}`; one subclass per variant:\n",
                docstring_text(summary).trim_end()
            );
            for (value, class, _, _) in variants {
                let _ = writeln!(out, "    - `{value}`: `{class}`");
            }
            let _ = writeln!(out, "    \"\"\"\n");
            let _ = writeln!(out, "    __slots__ = ()");
            let _ = writeln!(
                out,
                "    __qemicore__: ClassVar[_rt.Tagged] = _rt.Tagged({}, {{",
                py_str(tag)
            );
            for (value, class, _, _) in variants {
                let _ = writeln!(out, "        {}: {},", py_str(value), py_str(class));
            }
            let _ = writeln!(out, "    }})");
            for (value, class, summary, object) in variants {
                write_class(
                    out,
                    class,
                    name,
                    summary.as_deref().or(def.description.as_deref()),
                    object,
                    Some((tag.as_str(), value.as_str())),
                );
            }
        }
        Kind::UntaggedObjects(variants) => {
            let _ = writeln!(out, "\n\n@_rt.model\nclass {name}(_rt.Model):");
            let summary = def.description.as_deref().unwrap_or("An untagged union.");
            let _ = writeln!(
                out,
                "    \"\"\"{}\n\n    Untagged: the first variant that decodes wins, as in serde:\n",
                docstring_text(summary).trim_end()
            );
            for (class, _, _) in variants {
                let _ = writeln!(out, "    - `{class}`");
            }
            let _ = writeln!(out, "    \"\"\"\n");
            let _ = writeln!(out, "    __slots__ = ()");
            let _ = writeln!(
                out,
                "    __qemicore__: ClassVar[_rt.Untagged] = _rt.Untagged(({},))",
                variants
                    .iter()
                    .map(|(class, _, _)| py_str(class))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for (class, summary, object) in variants {
                write_class(out, class, name, summary.as_deref(), object, None);
            }
        }
        Kind::Alias(ty) => {
            // An alias is evaluated when the module loads, unlike the
            // postponed field annotations, so a class it names is written
            // as a forward reference: the class may be defined further down.
            let mut named = BTreeSet::new();
            references(ty, &mut named);
            match ty {
                _ if named.is_empty() => {
                    let _ = writeln!(out, "\n\n{name} = {}", annotation(ty));
                }
                Ty::Union(members) => {
                    let members = members
                        .iter()
                        .map(|member| match member {
                            Ty::Ref(class) => py_str(class),
                            other => annotation(other),
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(out, "\n\n{name} = Union[{members}]");
                }
                _ => {
                    let _ = writeln!(out, "\n\n{name}: TypeAlias = {}", py_str(&annotation(ty)));
                }
            }
            if let Some(summary) = &def.description {
                let _ = writeln!(out, "\"\"\"{}\"\"\"", docstring_text(summary).trim_end());
            }
            let _ = writeln!(out, "_rt.alias({}, {})", py_str(name), runtime(ty));
        }
    }
}

/// The class and alias names a definition introduces.
fn introduced(def: &Def) -> Vec<String> {
    let mut names = vec![def.name.clone()];
    match &def.kind {
        Kind::Tagged { variants, .. } => names.extend(variants.iter().map(|v| v.1.clone())),
        Kind::UntaggedObjects(variants) => names.extend(variants.iter().map(|v| v.0.clone())),
        Kind::Struct(_) | Kind::Alias(_) => {}
    }
    names
}

const HEADER: &str = "# Generated by tools/py-models-gen from the Rust JSON Schema of qemicore-common.\n\
# Do not edit: run `cargo run -p py-models-gen` and commit the result; CI runs\n\
# `cargo run -p py-models-gen -- --check`.\n";

/// The generated Python files, keyed by file name within the models package.
///
/// # Errors
/// Returns [`QError::Unsupported`] when the schema holds a construct this
/// generator does not translate, or when two generated names collide.
pub fn generate(ser: &Value, de: &Value) -> Result<BTreeMap<String, String>> {
    let ser_defs = definitions(ser)?;
    let de_defs = definitions(de)?;
    if ser_defs.keys().ne(de_defs.keys()) {
        return Err(unsupported(
            "$defs",
            "the two contracts define different types",
        ));
    }
    let mut defs = BTreeMap::new();
    for (name, schema) in ser_defs {
        defs.insert(name.clone(), classify(name, schema, &de_defs[name])?);
    }
    let mut seen = BTreeSet::new();
    for def in defs.values() {
        for name in introduced(def) {
            if RESERVED.contains(&name.as_str()) || !seen.insert(name.clone()) {
                return Err(unsupported(
                    &def.name,
                    &format!("generated name `{name}` collides"),
                ));
            }
        }
    }
    for root in ROOTS {
        if !defs.contains_key(root) {
            return Err(unsupported(root, "a root with no definition"));
        }
    }

    // Each type lives in the first module whose roots reach it.
    let mut home: BTreeMap<String, &str> = BTreeMap::new();
    for (module, roots, _) in MODULES {
        let mut queue: VecDeque<String> = roots.iter().map(|r| (*r).to_string()).collect();
        while let Some(name) = queue.pop_front() {
            if home.contains_key(&name) {
                continue;
            }
            let def = defs
                .get(&name)
                .ok_or_else(|| unsupported(&name, "a $ref to an undefined type"))?;
            home.insert(name.clone(), module);
            queue.extend(def_references(def));
        }
    }

    let mut files = BTreeMap::new();
    let mut exports: Vec<(&str, Vec<String>)> = Vec::new();
    for (module, _, summary) in MODULES {
        let local: Vec<&Def> = defs
            .values()
            .filter(|d| home.get(&d.name) == Some(&module))
            .collect();
        let mut imports: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for def in &local {
            for name in def_references(def) {
                let source = home[&name];
                if source != module {
                    imports.entry(source).or_default().insert(name);
                }
            }
        }
        let names: Vec<String> = local.iter().flat_map(|d| introduced(d)).collect();
        let mut out = String::new();
        out.push_str(HEADER);
        let _ = writeln!(out, "\"\"\"{summary}\"\"\"\n");
        out.push_str("from __future__ import annotations\n\n");
        out.push_str("from dataclasses import dataclass\n");
        out.push_str("from typing import Any, ClassVar, Literal, TypeAlias, Union\n\n");
        out.push_str("from . import _runtime as _rt\n");
        for (source, names) in &imports {
            let _ = writeln!(out, "from .{source} import (");
            for name in names {
                let _ = writeln!(out, "    {name},");
            }
            out.push_str(")\n");
        }
        out.push_str("\n__all__ = [\n");
        for name in &names {
            let _ = writeln!(out, "    {},", py_str(name));
        }
        out.push_str("]\n");
        for def in &local {
            write_def(&mut out, def);
        }
        files.insert(format!("{module}.py"), out);
        exports.push((module, names));
    }
    files.insert("__init__.py".into(), package_init(&exports));
    Ok(files)
}

const PACKAGE_DOC: &str = r#""""Typed models of the qemicore documents, generated from the Rust JSON Schema.

Every class is a dataclass with typed fields; ``from_dict``/``to_dict`` and
``from_json``/``to_json`` convert to and from the JSON the engine reads and
writes, and a round trip reproduces a document key for key. The JSON boundary
is unchanged underneath: :func:`run` hands the engine JSON text, exactly as
:func:`qemicore.run` does, and builds a :class:`CalcResult` from the reply.

    >>> from qemicore.models import JobSpec, run
    >>> spec = JobSpec.from_dict({
    ...     "mol": {"geom": "H 0 0 0\\nH 0 0 0.74\\n"},
    ...     "method": {"method": "RHF", "basis": "STO-3G"},
    ... })
    >>> result = run(spec)
    >>> result.energy.total
    -1.1167593...

In a notebook a :class:`CalcResult` (and a :class:`GraphResult` or
:class:`GraphPlan`) displays as the report the CLI writes, rendered by the same
Rust code.
"""
"#;

const PACKAGE_RUN: &str = r#"

def run(
    spec: JobSpec | dict[str, Any] | str,
    progress: Callable[[dict[str, Any]], object] | None = None,
) -> CalcResult:
    """Run one job and return the typed result.

    ``spec`` is a :class:`JobSpec`, a job ``dict`` or JSON text. The engine is
    called through :func:`qemicore.run` with JSON, as before; only the reply is
    typed. A refusal is a result whose ``status`` is ``"fail"``, not an
    exception, as for :func:`qemicore.run`.
    """
    native = importlib.import_module("qemicore._qemicore")
    if isinstance(spec, JobSpec):
        spec = spec.to_json()
    return CalcResult.from_dict(native.run(spec, progress))
"#;

fn package_init(exports: &[(&str, Vec<String>)]) -> String {
    let mut out = String::new();
    out.push_str(HEADER);
    out.push_str(PACKAGE_DOC);
    out.push_str("\nfrom __future__ import annotations\n\n");
    out.push_str("import importlib\nfrom typing import Any, Callable\n\n");
    out.push_str(
        "from ._runtime import Model as QemicoreModel\nfrom ._runtime import SchemaError\n",
    );
    for (module, _) in exports {
        let _ = writeln!(out, "from .{module} import *  # noqa: F403");
    }
    for (module, _) in exports {
        let _ = writeln!(out, "from .{module} import __all__ as _{module}_all");
    }
    out.push_str("from .job import JobSpec\nfrom .result import CalcResult\n");
    out.push_str(PACKAGE_RUN);
    out.push_str("\n\n__all__ = [\"QemicoreModel\", \"SchemaError\", \"run\"]");
    for (module, _) in exports {
        let _ = write!(out, " + _{module}_all");
    }
    out.push('\n');
    out
}
