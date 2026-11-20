//! The structured rendering of the manual.
//!
//! The human manual is prose for a reader; this is the same surface as data
//! for a caller that consumes none: every command and tool with its
//! arguments, every job field with its type, its serde default, the default
//! the resolver writes into a canonical request, its allowed values where the
//! type is an enumeration, and its documentation; every property and method
//! with its limits; every error, warning and guardrail code with its meaning,
//! the conditions that raise it and the way through.
//!
//! # Rendered, never written
//!
//! Nothing here is typed twice. Each section is read from the source the
//! engine itself uses:
//!
//! - **commands** from the CLI's own usage text, which the CLI passes in
//!   ([`commands_from_usage`]); **tools** from [`crate::surface::tools`];
//! - **job fields** from the schema's source — the `JobSpec` structs, their
//!   `serde` attributes and doc comments, compiled in with `include_str!` —
//!   with resolved defaults from [`crate::settings::canonical_spec`] applied
//!   to a minimal closed-shell single point;
//! - **properties, methods and limits** from [`crate::capabilities_document`],
//!   whose method records come from the gate-checked method cards;
//! - **codes** from [`crate::explain::explain_code`] over the error
//!   catalogue, the warning catalogue and the guardrail codes.
//!
//! The document is byte-stable for a given build and carries no package
//! version, so a committed copy (`doc/qemicore-manual.json`) is held to the
//! build by `qemicore manual --check`, the way `qemicore codes --check` holds
//! `doc/error-codes.json`.
//!
//! # What the source cannot say
//!
//! Units and the jobs a field applies to are written in prose in the doc
//! comments, not as data; they are carried in `doc` and not parsed out.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::schema::job::JobSpec;
use serde_json::{Map, Value, json};

/// Schema identifier of the structured manual.
pub const MANUAL_SCHEMA: &str = "manual/0.1";

/// The schema source files the job-field table is read from, by module name.
const SCHEMA_SOURCES: &[(&str, &str)] = &[
    (
        "job",
        include_str!("../../qemicore-common/src/schema/job.rs"),
    ),
    (
        "cell",
        include_str!("../../qemicore-common/src/schema/cell.rs"),
    ),
    (
        "bader",
        include_str!("../../qemicore-common/src/schema/bader.rs"),
    ),
    (
        "bader_convergence",
        include_str!("../../qemicore-common/src/schema/bader_convergence.rs"),
    ),
    (
        "counterpoise",
        include_str!("../../qemicore-common/src/schema/counterpoise.rs"),
    ),
    (
        "df_allocation",
        include_str!("../../qemicore-common/src/schema/df_allocation.rs"),
    ),
    (
        "ecp",
        include_str!("../../qemicore-common/src/schema/ecp.rs"),
    ),
    (
        "factory_optimization",
        include_str!("../../qemicore-common/src/schema/factory_optimization.rs"),
    ),
    (
        "heterogeneous_optimization",
        include_str!("../../qemicore-common/src/schema/heterogeneous_optimization.rs"),
    ),
    (
        "hirshfeld_i",
        include_str!("../../qemicore-common/src/schema/hirshfeld_i.rs"),
    ),
    (
        "interaction",
        include_str!("../../qemicore-common/src/schema/interaction.rs"),
    ),
    (
        "isotope",
        include_str!("../../qemicore-common/src/schema/isotope.rs"),
    ),
    (
        "parallel_factory",
        include_str!("../../qemicore-common/src/schema/parallel_factory.rs"),
    ),
    (
        "raman",
        include_str!("../../qemicore-common/src/schema/raman.rs"),
    ),
    (
        "rotor",
        include_str!("../../qemicore-common/src/schema/rotor.rs"),
    ),
    (
        "sparsity",
        include_str!("../../qemicore-common/src/schema/sparsity.rs"),
    ),
    (
        "spectral",
        include_str!("../../qemicore-common/src/schema/spectral.rs"),
    ),
    (
        "thc_allocation",
        include_str!("../../qemicore-common/src/schema/thc_allocation.rs"),
    ),
    (
        "uniform_preparation",
        include_str!("../../qemicore-common/src/schema/uniform_preparation.rs"),
    ),
];

/// One field of a struct, as the source declares it.
#[derive(Debug, Clone, Default)]
struct Field {
    name: String,
    ty: String,
    doc: Vec<String>,
    serde: Vec<String>,
}

/// A struct or an enum, as the source declares it.
#[derive(Debug, Clone)]
enum Item {
    Struct {
        fields: Vec<Field>,
    },
    Enum {
        serde: Vec<String>,
        /// `(variant, its own serde attributes, whether it carries data)`.
        variants: Vec<(String, Vec<String>, bool)>,
    },
}

/// The contents of every `#[serde(...)]` attribute in `attributes`.
fn serde_args(attributes: &[String]) -> Vec<String> {
    attributes
        .iter()
        .filter_map(|a| {
            a.strip_prefix("#[serde(")
                .and_then(|rest| rest.strip_suffix(")]"))
        })
        .map(str::to_owned)
        .collect()
}

/// Parse the structs and enums declared at column zero of a schema source.
fn parse_items(source: &str, into: &mut BTreeMap<String, Item>) {
    let lines: Vec<&str> = source.lines().collect();
    let mut doc: Vec<String> = Vec::new();
    let mut attributes: Vec<String> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some(text) = line.strip_prefix("///") {
            doc.push(text.trim().to_owned());
        } else if line.starts_with("#[") {
            let (attribute, next) = attribute_at(&lines, i);
            attributes.push(attribute);
            i = next;
            continue;
        } else if let Some(rest) = line.strip_prefix("pub struct ") {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if rest.trim_end().ends_with('{') {
                let (fields, next) = struct_fields(&lines, i + 1);
                into.insert(name, Item::Struct { fields });
                doc.clear();
                attributes.clear();
                i = next;
                continue;
            }
            doc.clear();
            attributes.clear();
        } else if let Some(rest) = line.strip_prefix("pub enum ") {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let (variants, next) = enum_variants(&lines, i + 1);
            into.insert(
                name,
                Item::Enum {
                    serde: serde_args(&attributes),
                    variants,
                },
            );
            doc.clear();
            attributes.clear();
            i = next;
            continue;
        } else if !line.starts_with("//") {
            doc.clear();
            attributes.clear();
        }
        i += 1;
    }
}

/// An attribute starting at line `i`, joined if it spans lines, and the line
/// after it.
fn attribute_at(lines: &[&str], i: usize) -> (String, usize) {
    let mut text = lines[i].trim().to_owned();
    let mut j = i + 1;
    while !text.ends_with(")]") && !text.ends_with(']') && j < lines.len() {
        text.push(' ');
        text.push_str(lines[j].trim());
        j += 1;
    }
    (text.replace("( ", "(").replace(" )", ")"), j)
}

/// The public fields of a struct body starting at line `start`, and the line
/// after its closing brace.
fn struct_fields(lines: &[&str], start: usize) -> (Vec<Field>, usize) {
    let mut fields = Vec::new();
    let mut doc = Vec::new();
    let mut attributes = Vec::new();
    let mut i = start;
    while i < lines.len() {
        let line = lines[i];
        if line.starts_with('}') {
            return (fields, i + 1);
        }
        let trimmed = line.trim();
        if let Some(text) = trimmed.strip_prefix("///") {
            doc.push(text.trim().to_owned());
        } else if trimmed.starts_with("#[") {
            let (attribute, next) = attribute_at(lines, i);
            attributes.push(attribute);
            i = next;
            continue;
        } else if let Some(rest) = trimmed.strip_prefix("pub ") {
            if let Some((name, ty)) = rest.split_once(':') {
                let mut ty = ty.trim().to_owned();
                let mut j = i;
                while !ty.ends_with(',') && j + 1 < lines.len() && !lines[j + 1].starts_with('}') {
                    j += 1;
                    ty.push_str(lines[j].trim());
                }
                i = j;
                fields.push(Field {
                    name: name.trim().to_owned(),
                    ty: ty.trim_end_matches(',').trim().to_owned(),
                    doc: std::mem::take(&mut doc),
                    serde: serde_args(&attributes),
                });
            }
            attributes.clear();
        } else if !trimmed.starts_with("//") {
            doc.clear();
            attributes.clear();
        }
        i += 1;
    }
    (fields, i)
}

/// The variants of an enum body starting at line `start`, and the line after
/// its closing brace.
fn enum_variants(lines: &[&str], start: usize) -> (Vec<(String, Vec<String>, bool)>, usize) {
    let mut variants = Vec::new();
    let mut attributes = Vec::new();
    let mut depth = 0usize;
    let mut i = start;
    while i < lines.len() {
        let line = lines[i];
        if depth == 0 && line.starts_with('}') {
            return (variants, i + 1);
        }
        let trimmed = line.trim();
        if depth == 0 {
            if trimmed.starts_with("#[") {
                let (attribute, next) = attribute_at(lines, i);
                attributes.push(attribute);
                i = next;
                continue;
            }
            let name: String = trimmed
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() && name.starts_with(|c: char| c.is_ascii_uppercase()) {
                let data = trimmed[name.len()..].trim_start().starts_with(['{', '(']);
                variants.push((name, serde_args(&attributes), data));
                attributes.clear();
            }
        }
        depth += trimmed.matches('{').count();
        depth = depth.saturating_sub(trimmed.matches('}').count());
        i += 1;
    }
    (variants, i)
}

/// The value of `key = "..."` in a list of serde argument strings.
fn serde_value(args: &[String], key: &str) -> Option<String> {
    args.iter().flat_map(|a| a.split(',')).find_map(|part| {
        let (k, v) = part.split_once('=')?;
        (k.trim() == key).then(|| v.trim().trim_matches('"').to_owned())
    })
}

fn serde_flag(args: &[String], key: &str) -> bool {
    args.iter()
        .flat_map(|a| a.split(','))
        .any(|part| part.trim() == key)
}

/// A variant name under a container's `rename_all`.
fn renamed(name: &str, rule: Option<&str>) -> String {
    let words = {
        let mut words: Vec<String> = Vec::new();
        for c in name.chars() {
            if c.is_ascii_uppercase() || words.is_empty() {
                words.push(String::new());
            }
            if let Some(last) = words.last_mut() {
                last.push(c);
            }
        }
        words
    };
    match rule {
        Some("snake_case") => words.join("_").to_ascii_lowercase(),
        Some("kebab-case") => words.join("-").to_ascii_lowercase(),
        Some("SCREAMING_SNAKE_CASE") => words.join("_").to_ascii_uppercase(),
        Some("lowercase") => name.to_ascii_lowercase(),
        Some("UPPERCASE") => name.to_ascii_uppercase(),
        _ => name.to_owned(),
    }
}

/// The innermost type name of `ty` and how it is wrapped: `Option`, `Vec`,
/// `Box`, map values.
fn unwrap_type(ty: &str) -> (String, bool, &'static str) {
    let mut inner = ty.trim().to_owned();
    let mut optional = false;
    let mut shape = "";
    loop {
        let (head, rest) = match inner.split_once('<') {
            Some((head, rest)) if inner.ends_with('>') => (
                head.rsplit("::").next().unwrap_or(head).to_owned(),
                rest[..rest.len() - 1].to_owned(),
            ),
            _ => break,
        };
        match head.as_str() {
            "Option" => optional = true,
            "Box" => {}
            "Vec" => shape = "[]",
            "BTreeMap" | "HashMap" => {
                shape = "{}";
                match rest.split_once(',') {
                    Some((_, value)) => {
                        value.trim().clone_into(&mut inner);
                        continue;
                    }
                    None => break,
                }
            }
            _ => break,
        }
        inner = rest;
    }
    let name = inner
        .rsplit("::")
        .next()
        .unwrap_or(&inner)
        .trim()
        .to_owned();
    (name, optional, shape)
}

fn json_type(name: &str, items: &BTreeMap<String, Item>) -> &'static str {
    match name {
        "String" | "str" | "&str" => "string",
        "bool" => "boolean",
        "f64" | "f32" => "number",
        "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize" => {
            "integer"
        }
        _ => match items.get(name) {
            Some(Item::Struct { .. }) => "object",
            Some(Item::Enum { .. }) => "enum",
            None => "value",
        },
    }
}

/// Allowed spellings of an enum: its unit variants under `rename_all`, and
/// whether any variant carries data (then the list is not exhaustive).
fn allowed(
    name: &str,
    items: &BTreeMap<String, Item>,
) -> Option<(Vec<String>, bool, Option<String>)> {
    let Some(Item::Enum {
        serde, variants, ..
    }) = items.get(name)
    else {
        return None;
    };
    let rule = serde_value(serde, "rename_all");
    let tag = serde_value(serde, "tag")
        .or_else(|| serde_flag(serde, "untagged").then(|| "untagged".into()));
    let spellings = variants
        .iter()
        .map(|(variant, args, _)| {
            serde_value(args, "rename").unwrap_or_else(|| renamed(variant, rule.as_deref()))
        })
        .collect();
    Some((spellings, variants.iter().any(|(_, _, data)| *data), tag))
}

/// Walk the struct `name`, appending one record per field under `prefix`.
fn walk(
    name: &str,
    prefix: &str,
    items: &BTreeMap<String, Item>,
    resolved: &BTreeMap<String, Value>,
    stack: &mut Vec<String>,
    out: &mut Vec<Value>,
) {
    let Some(Item::Struct { fields, .. }) = items.get(name) else {
        return;
    };
    if stack.iter().any(|s| s == name) || stack.len() > 8 {
        return;
    }
    stack.push(name.to_owned());
    for field in fields {
        if serde_flag(&field.serde, "skip") {
            continue;
        }
        let (inner, optional, shape) = unwrap_type(&field.ty);
        if serde_flag(&field.serde, "flatten") {
            walk(&inner, prefix, items, resolved, stack, out);
            continue;
        }
        let key = serde_value(&field.serde, "rename").unwrap_or_else(|| field.name.clone());
        let path = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        let has_default = field.serde.iter().flat_map(|a| a.split(',')).any(|p| {
            p.trim() == "default"
                || p.trim().starts_with("default ")
                || p.trim().starts_with("default=")
        });
        let mut record = Map::new();
        record.insert("path".into(), json!(format!("{path}{shape}")));
        record.insert("type".into(), json!(field.ty));
        record.insert(
            "json_type".into(),
            json!(match shape {
                "[]" => "array",
                "{}" => "object",
                _ => json_type(&inner, items),
            }),
        );
        record.insert("required".into(), json!(!optional && !has_default));
        if let Some(function) = serde_value(&field.serde, "default") {
            record.insert("serde_default".into(), json!(function));
        }
        if let Some(value) = resolved.get(&path) {
            record.insert("resolved_default".into(), value.clone());
        }
        if let Some((values, open, tag)) = allowed(&inner, items) {
            record.insert("allowed".into(), json!(values));
            if open {
                record.insert("allowed_exhaustive".into(), json!(false));
            }
            if let Some(tag) = tag {
                record.insert("enum_tag".into(), json!(tag));
            }
        }
        record.insert("doc".into(), json!(field.doc.join(" ").trim()));
        out.push(Value::Object(record));
        let child = format!("{path}{shape}");
        walk(&inner, &child, items, resolved, stack, out);
    }
    stack.pop();
}

/// Scalar leaves of a JSON document by dotted path.
fn leaves(value: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    if let Value::Object(map) = value {
        for (key, child) in map {
            let path = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            if !child.is_object() {
                out.insert(path.clone(), child.clone());
            }
            leaves(child, &path, out);
        }
    }
}

/// The request whose canonical form supplies `resolved_default`.
pub const DEFAULTS_REQUEST: &str =
    r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"}}"#;

/// Every job field, from the schema source.
///
/// # Errors
/// The resolver's refusal of [`DEFAULTS_REQUEST`], which would be a bug.
pub fn job_fields() -> Result<Vec<Value>> {
    let mut items = BTreeMap::new();
    for (_, source) in SCHEMA_SOURCES {
        parse_items(source, &mut items);
    }
    let spec = JobSpec::from_json(DEFAULTS_REQUEST)?;
    let canonical = crate::settings::canonical_spec(&spec)?;
    let mut resolved = BTreeMap::new();
    leaves(
        &serde_json::to_value(&canonical).map_err(|e| qemicore_common::QError::Internal {
            location: "manual".into(),
            message: e.to_string(),
        })?,
        "",
        &mut resolved,
    );
    let mut out = Vec::new();
    walk("JobSpec", "", &items, &resolved, &mut Vec::new(), &mut out);
    Ok(out)
}

/// The commands of the CLI's usage text: each `qemicore <name> …` synopsis,
/// its flags and their value placeholders, and the description beside them.
#[must_use]
pub fn commands_from_usage(usage: &str) -> Value {
    let mut commands: Vec<Map<String, Value>> = Vec::new();
    for line in usage.lines() {
        if let Some(rest) = line.strip_prefix("  qemicore ") {
            let name: String = rest.chars().take_while(|c| !c.is_whitespace()).collect();
            if name.is_empty() || name.starts_with('-') {
                continue;
            }
            let mut command = Map::new();
            command.insert("name".into(), json!(name));
            command.insert(
                "synopsis".into(),
                json!(format!("qemicore {}", rest.trim())),
            );
            command.insert("flags".into(), json!([]));
            command.insert("description".into(), json!(""));
            commands.push(command);
        }
        let Some(command) = commands.last_mut() else {
            continue;
        };
        if line.trim().is_empty() || !line.starts_with("  ") {
            continue;
        }
        let (left, right) = split_columns(line);
        let mut flags = command["flags"].as_array().cloned().unwrap_or_default();
        for flag in flag_tokens(left) {
            if !flags.iter().any(|f| f["flag"] == flag["flag"]) {
                flags.push(flag);
            }
        }
        command.insert("flags".into(), Value::Array(flags));
        if !right.is_empty() {
            let mut description = command["description"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            if !description.is_empty() {
                description.push(' ');
            }
            description.push_str(right);
            command.insert("description".into(), json!(description));
        }
    }
    Value::Array(commands.into_iter().map(Value::Object).collect())
}

/// A usage line's synopsis column and its description column, split at the
/// first run of three or more spaces after the synopsis starts.
fn split_columns(line: &str) -> (&str, &str) {
    let body = line.trim_start();
    let indent = line.len() - body.len();
    match body.find("   ") {
        Some(at) => (&line[..indent + at], line[indent + at..].trim()),
        None if indent >= 20 => ("", body.trim()),
        None => (line, ""),
    }
}

/// `--flag <value>` tokens of a synopsis column.
fn flag_tokens(text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let tokens: Vec<&str> = text
        .split(|c: char| c.is_whitespace() || c == '[' || c == ']' || c == '|')
        .filter(|t| !t.is_empty())
        .collect();
    for (i, token) in tokens.iter().enumerate() {
        if let Some(name) = token.strip_prefix("--")
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
            && !name.is_empty()
        {
            let value = tokens
                .get(i + 1)
                .filter(|next| next.starts_with('<'))
                .map(|next| next.trim_matches(['<', '>']).to_owned());
            out.push(json!({"flag": format!("--{name}"), "value": value}));
        }
    }
    out
}

/// The structured manual.
///
/// # Errors
/// As [`crate::capabilities_document`] and [`job_fields`].
pub fn document(commands: &Value) -> Result<Value> {
    let mut capabilities = crate::capabilities_document()?;
    let mut properties = Value::Null;
    let mut methods = Value::Null;
    if let Some(object) = capabilities.as_object_mut() {
        object.remove("version");
        object.remove("error_codes");
        properties = object.remove("properties").unwrap_or(Value::Null);
        methods = object.remove("methods").unwrap_or(Value::Null);
        // The platform is a fact about the running binary, which
        // `capabilities` reports; the manual is one committed document for
        // every platform and is byte-compared against each build.
        if let Some(replay) = object.get_mut("replay").and_then(Value::as_object_mut) {
            replay.remove("platform");
        }
    }
    let mut codes = Vec::new();
    for entry in crate::code_catalogue_document().codes {
        codes.push(entry.code);
    }
    for entry in crate::explain::WARNING_CODES {
        if !codes.iter().any(|code| code == entry.code) {
            codes.push(entry.code.to_owned());
        }
    }
    codes.extend(
        crate::guardrails::GUARDRAIL_CODES
            .iter()
            .map(|(code, _, _)| (*code).to_owned()),
    );
    let codes: Vec<Value> = codes
        .iter()
        .filter_map(|code| crate::explain::explain_code(code))
        .filter_map(|explained| serde_json::to_value(explained).ok())
        .collect();
    Ok(json!({
        "schema": MANUAL_SCHEMA,
        "generated_from": {
            "commands": "the CLI's usage text (qemicore help)",
            "tools": "qemicore_workflow::surface::tools, the served interface's tools/list",
            "job_fields": "the JobSpec structs' serde attributes and doc comments in crates/qemicore-common/src/schema, compiled in; resolved defaults from the resolver applied to defaults_request",
            "properties_methods": "the capabilities document: the executor's property table and the method cards compiled in by manual-gen",
            "codes": "the published error catalogue, the warning catalogue (qemicore_workflow::explain::warnings) and the guardrail codes",
        },
        "defaults_request": serde_json::from_str::<Value>(DEFAULTS_REQUEST).unwrap_or(Value::Null),
        "commands": commands.clone(),
        "tools": crate::surface::tools(),
        "job_fields": job_fields()?,
        "properties": properties,
        "methods": methods,
        "codes": codes,
        "capabilities": capabilities,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_job_field_table_reads_the_schema_source() {
        let fields = job_fields().unwrap();
        let find = |path: &str| {
            fields
                .iter()
                .find(|f| f["path"] == path)
                .unwrap_or_else(|| panic!("{path} missing"))
        };
        assert_eq!(find("mol.geom")["json_type"], "string");
        assert_eq!(find("mol.geom")["required"], true);
        let target = find("task.target");
        assert_eq!(target["required"], false);
        assert!(
            target["doc"]
                .as_str()
                .unwrap()
                .contains("Target uncertainty")
        );
        assert_eq!(find("task.prop")["resolved_default"], "energy");
    }

    #[test]
    fn usage_lines_become_commands_with_flags() {
        let usage = "USAGE\n  qemicore plan --request <in.json> [--memory-gib <N>]\n                            what the request would run\n  qemicore about            version\n";
        let commands = commands_from_usage(usage);
        assert_eq!(commands[0]["name"], "plan");
        assert_eq!(commands[0]["flags"][0]["flag"], "--request");
        assert_eq!(commands[0]["flags"][1]["value"], "N");
        assert_eq!(commands[0]["description"], "what the request would run");
        assert_eq!(commands[1]["name"], "about");
        assert_eq!(commands[1]["description"], "version");
    }
}
