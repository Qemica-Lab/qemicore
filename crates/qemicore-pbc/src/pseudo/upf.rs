//! Strict offline UPF 2.0.1 import of norm-conserving data: scalar-relativistic,
//! nonrelativistic, or fully relativistic with a `PP_SPIN_ORB` section.
//!
//! Full-mesh real arrays and a full row-major projector coupling matrix are
//! required. A fully relativistic file (`relativistic="full"`, `has_so="T"`)
//! must label every projector with its `j` (`PP_RELBETA.i`: `lll`, `jjj`) and
//! every pseudo-orbital with its `j` (`PP_RELWFC.i`: `lchi`, `jchi`, `nn`);
//! these attribute-only entries are kept as arrays with no samples. Unsupported
//! physical sections, short projector arrays, PAW, ultrasoft and Coulomb-only
//! files are refused, never discarded.
//! No XML declarations/DTDs/entities other than the five predefined attribute
//! entities are accepted. PP_INFO is preserved as opaque human-readable text.

mod validate;
mod xml;
pub(super) use validate::validate;

use super::{Array, Loaded, Payload, Provenance, SCHEMA, admit, invalid, source_hash};
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeMap;
use xml::Node;

/// Import a local UPF text with explicitly supplied license/source provenance.
///
/// # Errors
/// Refuses source hash mismatch, unsupported physics, malformed arrays/metadata,
/// memory exhaustion or cancellation. No files or network resources are opened.
pub fn import<'ctx>(ctx: &'ctx Ctx, text: &str, provenance: Provenance) -> Result<Loaded<'ctx>> {
    // Provenance is caller-owned; cap its serialized size before cloning into
    // any canonical hash tree. Serialization is bounded by the input API below.
    validate::provenance(&provenance)?;
    let memory = admit(ctx, text.len().saturating_add(65_536))?;
    if source_hash(ctx, text)? != provenance.source_hash {
        return Err(invalid("UPF source hash mismatch"));
    }
    let root = xml::parse(ctx, text)?;
    if root.name != "UPF"
        || root.attributes.len() != 1
        || attr(&root.attributes, "version")? != "2.0.1"
    {
        return Err(invalid("only UPF version 2.0.1 is supported"));
    }
    let mut sections = BTreeMap::new();
    for node in root.children {
        if !matches!(
            node.name,
            "PP_INFO"
                | "PP_HEADER"
                | "PP_MESH"
                | "PP_LOCAL"
                | "PP_NONLOCAL"
                | "PP_PSWFC"
                | "PP_NLCC"
                | "PP_RHOATOM"
                | "PP_SPIN_ORB"
        ) {
            return Err(invalid(format!(
                "unsupported physical UPF section {}",
                node.name
            )));
        }
        if sections.insert(node.name, node).is_some() {
            return Err(invalid("duplicate UPF section"));
        }
    }
    let info = take(&mut sections, "PP_INFO")?;
    if !info.attributes.is_empty() {
        return Err(invalid("PP_INFO attributes unsupported"));
    }
    let header = take(&mut sections, "PP_HEADER")?;
    leaf(&header)?;
    let mesh = take(&mut sections, "PP_MESH")?;
    let mut arrays = BTreeMap::new();
    for node in mesh.children {
        if !matches!(node.name, "PP_R" | "PP_RAB") {
            return Err(invalid("unsupported mesh data"));
        }
        insert(ctx, &mut arrays, node)?;
    }
    for group in ["PP_NONLOCAL", "PP_PSWFC"] {
        let node = take(&mut sections, group)?;
        if !node.attributes.is_empty() || !node.text.trim().is_empty() {
            return Err(invalid("unsupported group attributes/text"));
        }
        for child in node.children {
            let allowed = if group == "PP_NONLOCAL" {
                child.name.starts_with("PP_BETA.") || child.name == "PP_DIJ"
            } else {
                child.name.starts_with("PP_CHI.")
            };
            if !allowed {
                return Err(invalid(format!(
                    "unsupported physical section {}",
                    child.name
                )));
            }
            insert(ctx, &mut arrays, child)?;
        }
    }
    if let Some(node) = sections.remove("PP_SPIN_ORB") {
        relativistic_labels(&mut arrays, node)?;
    }
    for (_, node) in sections {
        insert(ctx, &mut arrays, node)?;
    }
    let payload = Payload {
        schema: SCHEMA.into(),
        header: header.attributes,
        mesh_attributes: mesh.attributes,
        info: info.text.into(),
        arrays,
        provenance,
    };
    Loaded::stamped(ctx, payload, memory)
}

/// Keep the attribute-only `PP_RELBETA.i` / `PP_RELWFC.i` labels of a fully
/// relativistic file as sample-free arrays; their physics is checked by
/// [`validate`].
fn relativistic_labels(arrays: &mut BTreeMap<String, Array>, node: Node<'_>) -> Result<()> {
    if !node.attributes.is_empty() || !node.text.trim().is_empty() {
        return Err(invalid("unsupported PP_SPIN_ORB attributes/text"));
    }
    for child in node.children {
        if !(child.name.starts_with("PP_RELBETA.") || child.name.starts_with("PP_RELWFC.")) {
            return Err(invalid(format!(
                "unsupported spin-orbit section {}",
                child.name
            )));
        }
        if !child.children.is_empty() || !child.text.trim().is_empty() {
            return Err(invalid("spin-orbit labels carry attributes only"));
        }
        let label = Array {
            attributes: child.attributes,
            values: Vec::new(),
        };
        if arrays.insert(child.name.into(), label).is_some() {
            return Err(invalid("duplicate array"));
        }
    }
    Ok(())
}

fn take<'a>(sections: &mut BTreeMap<&str, Node<'a>>, name: &str) -> Result<Node<'a>> {
    sections
        .remove(name)
        .ok_or_else(|| invalid(format!("missing {name}")))
}

fn leaf(node: &Node<'_>) -> Result<()> {
    if !node.children.is_empty() || !node.text.trim().is_empty() {
        return Err(invalid("unexpected header content"));
    }
    Ok(())
}

fn insert(ctx: &Ctx, arrays: &mut BTreeMap<String, Array>, node: Node<'_>) -> Result<()> {
    if !node.children.is_empty() {
        return Err(invalid("array contains nested data"));
    }
    let count = integer(&node.attributes, "size")?;
    if count > 65_536 || attr(&node.attributes, "type")? != "real" {
        return Err(invalid("only bounded real arrays are supported"));
    }
    let mut values = Vec::with_capacity(count);
    for (i, token) in node.text.split_whitespace().enumerate() {
        if i % 256 == 0 {
            ctx.check_cancelled()?;
        }
        if i >= count {
            return Err(invalid("too many array samples"));
        }
        let value = number(token)?;
        let converted = if matches!(node.name, "PP_LOCAL" | "PP_DIJ") {
            value * 0.5
        } else {
            value
        };
        if value != 0.0 && converted == 0.0 {
            return Err(invalid("Rydberg conversion underflow"));
        }
        values.push(converted);
    }
    if values.len() != count {
        return Err(invalid("array size mismatch"));
    }
    if arrays
        .insert(
            node.name.into(),
            Array {
                attributes: node.attributes,
                values,
            },
        )
        .is_some()
    {
        return Err(invalid("duplicate array"));
    }
    Ok(())
}

fn attr<'a>(attrs: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    attrs
        .get(key)
        .map(|s| s.trim())
        .ok_or_else(|| invalid(format!("missing {key}")))
}
fn integer(attrs: &BTreeMap<String, String>, key: &str) -> Result<usize> {
    attr(attrs, key)?
        .parse()
        .map_err(|_| invalid(format!("invalid integer {key}")))
}
fn number(text: &str) -> Result<f64> {
    if text.len() > 128 {
        return Err(invalid("numeric token too long"));
    }
    let value: f64 = text
        .replace(['D', 'd'], "E")
        .parse()
        .map_err(|_| invalid("invalid real number"))?;
    if !value.is_finite() {
        return Err(invalid("nonfinite real number"));
    }
    Ok(value)
}
