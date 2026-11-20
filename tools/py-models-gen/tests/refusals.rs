//! The generator refuses what it does not translate instead of emitting a
//! looser Python type.
//!
//! Each case is a hand-built bundle pair holding one construct outside the
//! translated set. A refusal is `QError::Unsupported` naming where it is; an
//! `Any` field or a silently dropped variant would be the failure.

use py_models_gen::python::generate;
use qemicore_common::QError;
use serde_json::{Value, json};

fn bundle(defs: &Value) -> Value {
    json!({ "$defs": defs })
}

fn refusal(defs: &Value) -> String {
    match generate(&bundle(defs), &bundle(defs)) {
        Err(QError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected Unsupported, got {other}"),
        Ok(_) => panic!("expected a refusal for {defs}"),
    }
}

#[test]
fn an_inline_object_field_is_refused() {
    let what = refusal(&json!({"T": {"type": "object", "properties": {
        "inner": {"type": "object", "properties": {"x": {"type": "number"}}}
    }}}));
    assert!(what.contains("T.inner"), "{what}");
}

#[test]
fn an_unknown_keyword_is_refused() {
    let what = refusal(&json!({"T": {"type": "object", "properties": {
        "x": {"type": "object", "patternProperties": {"^a": {"type": "number"}}}
    }}}));
    assert!(what.contains("patternProperties"), "{what}");
}

#[test]
fn a_oneof_without_a_shared_constant_tag_is_refused() {
    let what = refusal(&json!({"T": {"oneOf": [
        {"type": "object", "properties": {"a": {"type": "number"}}, "required": ["a"]},
        {"type": "object", "properties": {"b": {"type": "number"}}, "required": ["b"]},
    ]}}));
    assert!(what.contains("no constant tag"), "{what}");
}

#[test]
fn an_untagged_mix_of_objects_and_scalars_is_refused() {
    let what = refusal(&json!({"T": {"anyOf": [
        {"title": "A", "type": "object", "properties": {"a": {"type": "number"}}},
        {"type": "string"},
    ]}}));
    assert!(what.contains("mixing objects and scalars"), "{what}");
}

#[test]
fn an_untitled_untagged_object_variant_is_refused() {
    let what = refusal(&json!({"T": {"anyOf": [
        {"type": "object", "properties": {"a": {"type": "number"}}},
        {"type": "object", "properties": {"b": {"type": "number"}}},
    ]}}));
    assert!(what.contains("no title"), "{what}");
}

#[test]
fn a_name_that_collides_with_the_module_imports_is_refused() {
    let what = refusal(&json!({"Literal": {"type": "string"}}));
    assert!(what.contains("collides"), "{what}");
    // And a variant class that would shadow a definition.
    let what = refusal(&json!({
        "T": {"oneOf": [
            {"type": "object", "properties": {"k": {"const": "a", "type": "string"}}, "required": ["k"]},
        ]},
        "TA": {"type": "string"},
    }));
    assert!(what.contains("`TA` collides"), "{what}");
}

#[test]
fn contracts_that_disagree_on_a_type_are_refused() {
    let ser = bundle(&json!({"T": {"type": "object", "properties": {"x": {"type": "number"}}}}));
    let de = bundle(&json!({"T": {"type": "object", "properties": {"x": {"type": "string"}}}}));
    match generate(&ser, &de) {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains("T.x"), "{what}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_bundle_without_the_document_roots_is_refused() {
    let what = refusal(&json!({"T": {"type": "string"}}));
    assert!(what.contains("a root with no definition"), "{what}");
}
