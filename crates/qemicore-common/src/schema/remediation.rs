//! Typed remediation: the way through a refusal or a warning, as data.
//!
//! Every refusal and warning already carries a sentence naming the way
//! through ("pin a method explicitly", "rerun with `--stability follow`").
//! An agent cannot act on a sentence. It can act on a [`Remediation`]: a
//! JSON Patch (RFC 6902, the `add`/`replace`/`remove` subset) against the job
//! that triggered it, or a named alternative outside the job document, with
//! the effect stated and, where known, the cost.
//!
//! The one rule: **every remediation closes**.
//! Applying its patch to the job that triggered it yields either success or
//! a *different* code — never the same code again, because a remediation that
//! loops is a budget sink for a caller that cannot tell. The workflow's
//! closure test applies every patch this crate's producers emit and holds
//! them to it.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{QError, Result};

/// One way through a refusal or a warning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Remediation {
    /// The code this addresses: an error code, or a warning code.
    pub trigger: String,
    /// What to do.
    pub action: Action,
    /// What it changes, in one sentence: the physics, the promise, the cost.
    pub effect: String,
    /// The cost of the way through, where known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<String>,
    /// What applying it leads to: `"success"`, or the code expected instead.
    pub closes: String,
}

/// A typed action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    /// A JSON Patch against the job document that triggered the code.
    Patch {
        /// The operations, applied in order.
        patch: Vec<PatchOp>,
    },
    /// Something outside the job document: a command-line flag, a level the
    /// build does not have yet.
    Alternative {
        /// The alternative, as a caller would type or request it.
        name: String,
    },
}

/// One JSON Patch operation, RFC 6902's `add`, `replace` or `remove`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PatchOp {
    /// `add`, `replace` or `remove`.
    pub op: String,
    /// A JSON pointer into the job document, e.g. `/task/target`.
    pub path: String,
    /// The value for `add` and `replace`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

impl PatchOp {
    /// `add` — creates the member, and any object on the way to it.
    #[must_use]
    pub fn add(path: &str, value: impl Into<Value>) -> Self {
        Self {
            op: "add".into(),
            path: path.into(),
            value: Some(value.into()),
        }
    }

    /// `replace` — sets an existing member; on a job document, where every
    /// optional member may be absent, this crate applies it as `add`.
    #[must_use]
    pub fn replace(path: &str, value: impl Into<Value>) -> Self {
        Self {
            op: "replace".into(),
            path: path.into(),
            value: Some(value.into()),
        }
    }

    /// `remove` — deletes the member; absent already is not an error here,
    /// for the same reason.
    #[must_use]
    pub fn remove(path: &str) -> Self {
        Self {
            op: "remove".into(),
            path: path.into(),
            value: None,
        }
    }
}

impl Remediation {
    /// A patch remediation expected to succeed.
    #[must_use]
    pub fn patch(trigger: &str, patch: Vec<PatchOp>, effect: &str) -> Self {
        Self {
            trigger: trigger.into(),
            action: Action::Patch { patch },
            effect: effect.into(),
            cost: None,
            closes: "success".into(),
        }
    }

    /// A named alternative outside the job document.
    #[must_use]
    pub fn alternative(trigger: &str, name: &str, effect: &str) -> Self {
        Self {
            trigger: trigger.into(),
            action: Action::Alternative { name: name.into() },
            effect: effect.into(),
            cost: None,
            closes: "success".into(),
        }
    }

    /// With the code the patch is expected to lead to instead of success.
    #[must_use]
    pub fn closing_with(mut self, code: &str) -> Self {
        self.closes = code.into();
        self
    }

    /// With a stated cost.
    #[must_use]
    pub fn costing(mut self, cost: &str) -> Self {
        self.cost = Some(cost.into());
        self
    }

    /// The patch, when the action is one.
    #[must_use]
    pub fn patch_ops(&self) -> Option<&[PatchOp]> {
        match &self.action {
            Action::Patch { patch } => Some(patch),
            Action::Alternative { .. } => None,
        }
    }
}

/// Apply a patch to a JSON document in place.
///
/// `add` and `replace` both set the member, creating the objects on the way
/// (a job document's optional members may be absent, so a strict `replace`
/// would fail on exactly the jobs it is meant for); `remove` deletes it and
/// is satisfied by absence. Array indices are not supported: nothing in a job
/// document a remediation targets is an array element.
///
/// # Errors
/// [`QError::InvalidInput`] for an unknown op, a pointer that is not a
/// pointer, or a path through a non-object.
pub fn apply(document: &mut Value, patch: &[PatchOp]) -> Result<()> {
    for op in patch {
        let segments = pointer_segments(&op.path)?;
        let Some((last, parents)) = segments.split_last() else {
            return Err(QError::InvalidInput {
                field: "remediation.patch.path".into(),
                message: "a patch cannot address the whole document".into(),
            });
        };
        match op.op.as_str() {
            "add" | "replace" => {
                let mut cursor = &mut *document;
                for segment in parents {
                    let object = as_object(cursor, &op.path)?;
                    cursor = object
                        .entry(segment.clone())
                        .or_insert_with(|| Value::Object(serde_json::Map::new()));
                }
                let object = as_object(cursor, &op.path)?;
                object.insert(last.clone(), op.value.clone().unwrap_or(Value::Null));
            }
            "remove" => {
                let parent = parents.iter().fold(String::new(), |mut acc, segment| {
                    acc.push('/');
                    acc.push_str(&segment.replace('~', "~0").replace('/', "~1"));
                    acc
                });
                if let Some(object) = document.pointer_mut(&parent).and_then(Value::as_object_mut) {
                    object.remove(last.as_str());
                }
            }
            other => {
                return Err(QError::InvalidInput {
                    field: "remediation.patch.op".into(),
                    message: format!("unknown patch operation {other:?}; add, replace or remove"),
                });
            }
        }
    }
    Ok(())
}

fn as_object<'a>(
    value: &'a mut Value,
    path: &str,
) -> Result<&'a mut serde_json::Map<String, Value>> {
    if value.is_null() {
        *value = Value::Object(serde_json::Map::new());
    }
    value.as_object_mut().ok_or_else(|| QError::InvalidInput {
        field: "remediation.patch.path".into(),
        message: format!("{path}: the path runs through a value that is not an object"),
    })
}

fn pointer_segments(path: &str) -> Result<Vec<String>> {
    let Some(rest) = path.strip_prefix('/') else {
        return Err(QError::InvalidInput {
            field: "remediation.patch.path".into(),
            message: format!("{path:?} is not a JSON pointer; it must start with '/'"),
        });
    };
    Ok(rest
        .split('/')
        .map(|s| s.replace("~1", "/").replace("~0", "~"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn add_replace_and_remove_shape_a_job_document() {
        let mut job = json!({"mol": {"geom": "H 0 0 0"}, "task": {"target": "1 kcal/mol"}});
        apply(
            &mut job,
            &[
                PatchOp::remove("/task/target"),
                PatchOp::replace("/method/method", "MP2"),
                PatchOp::add("/engine/stability/mode", "follow"),
                PatchOp::remove("/task/budget"),
            ],
        )
        .expect("apply");
        assert_eq!(
            job,
            json!({
                "mol": {"geom": "H 0 0 0"},
                "task": {},
                "method": {"method": "MP2"},
                "engine": {"stability": {"mode": "follow"}}
            })
        );
    }

    #[test]
    fn a_bad_pointer_or_op_is_refused() {
        let mut job = json!({"task": "not an object"});
        assert!(apply(&mut job, &[PatchOp::add("task/target", "x")]).is_err());
        assert!(apply(&mut job, &[PatchOp::add("/task/target", "x")]).is_err());
        assert!(
            apply(
                &mut job,
                &[PatchOp {
                    op: "move".into(),
                    path: "/a".into(),
                    value: None
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn the_wire_form_is_rfc_6902_with_a_kind_tag() {
        let r = Remediation::patch(
            "TARGET_UNREACHABLE",
            vec![PatchOp::replace("/task/target", "17 kcal/mol")],
            "the loosest target the ladder meets",
        );
        let json = serde_json::to_value(&r).expect("json");
        assert_eq!(json["action"]["kind"], "patch");
        assert_eq!(json["action"]["patch"][0]["op"], "replace");
        assert_eq!(json["action"]["patch"][0]["path"], "/task/target");
        assert_eq!(json["closes"], "success");
        let back: Remediation = serde_json::from_value(json).expect("round trip");
        assert_eq!(back, r);
    }
}
