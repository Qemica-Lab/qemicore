//! Bounded explicit-topology import, separate from geometry-only readers.
//!
//! Only the first SDF/MOL2 record is used. No bond, aromaticity, formal-charge
//! or stereochemical perception is performed. Unsupported chemical annotations
//! are refused. MOL2 partial charges are never formal charges.

mod mol2;
mod sdf;
#[cfg(test)]
mod tests;

use super::Format;
use crate::{Molecule, topology::Topology};
use qemicore_common::{QError, Result};

/// Maximum input text size for this bounded reference importer.
pub const MAX_INPUT_BYTES: usize = 1 << 20;
/// Maximum line count, keeping the line-index allocation below one MiB.
pub const MAX_INPUT_LINES: usize = 40_000;
/// Maximum bytes per line, bounding token arrays in the shared readers.
pub const MAX_LINE_BYTES: usize = 4096;

/// Geometry and explicit chemical graph, in input atom-record order.
#[derive(Debug, Clone)]
pub struct Structure {
    /// Electronic geometry, identical to the geometry-only reader.
    pub molecule: Molecule,
    /// Canonical explicit bonds and labels; no stereochemistry is represented.
    pub topology: Topology,
}

/// Import an explicit graph from V2000/bounded V3000 SDF or MOL2 text.
///
/// Supplied formal charges/isotopes are assertions against SDF labels. MOL2
/// does not supply these labels, so caller arrays provide them (empty = zero).
/// The molecular charge and multiplicity remain caller-owned. The input is
/// bounded to one MiB, 40000 lines and 4096 bytes per line before parsing,
/// and graphs to 256 atoms. Bounded parser arrays stay below one MiB each.
/// V3000 continuations also obey the 4096-byte logical-record bound. V3000
/// accepts H-Rn, explicit bond orders 1..4 and integer CHG/MASS labels only;
/// nondefault stereochemical, query, radical and other unrepresented chemistry
/// is refused. Isotope labels are not physical masses for nuclear dynamics.
///
/// # Errors
/// Refuses malformed files, label disagreements, unsupported formats or
/// chemical annotations, and input exceeding the reference bounds.
pub fn parse(
    text: &str,
    format: Format,
    charge: i32,
    multiplicity: u32,
    formal_charges: &[i8],
    isotopes: &[u16],
) -> Result<Structure> {
    if text.len() > MAX_INPUT_BYTES
        || text.lines().take(MAX_INPUT_LINES + 1).count() > MAX_INPUT_LINES
    {
        return Err(invalid(0, "topology input exceeds one MiB or 40000 lines"));
    }
    if let Some((i, _)) = text
        .lines()
        .enumerate()
        .find(|(_, line)| line.len() > MAX_LINE_BYTES)
    {
        return Err(invalid(i + 1, "topology line exceeds 4096 bytes"));
    }
    match format {
        Format::Sdf => sdf::parse(text, charge, multiplicity, formal_charges, isotopes),
        Format::Mol2 => mol2::parse(text, charge, multiplicity, formal_charges, isotopes),
        _ => Err(unsupported(
            "explicit topology import requires V2000/bounded V3000 SDF or MOL2",
        )),
    }
}

fn invalid(line: usize, message: &str) -> QError {
    QError::InvalidInput {
        field: if line == 0 {
            "mol.geom.topology".into()
        } else {
            format!("mol.geom.topology:line {line}")
        },
        message: message.into(),
    }
}
fn unsupported(message: &str) -> QError {
    QError::Unsupported { what: message.into(), hint: Some("supply explicit task.resp_topology only when its connectivity-only interpretation is intended".into()) }
}
fn integer<T: std::str::FromStr>(s: &str, line: usize, label: &str) -> Result<T> {
    s.trim()
        .parse()
        .map_err(|_| invalid(line, &format!("invalid {label}: {s:?}")))
}
fn zero(s: &str, line: usize, label: &str) -> Result<()> {
    if s.trim().is_empty() || integer::<i32>(s, line, label)? == 0 {
        Ok(())
    } else {
        Err(unsupported(&format!(
            "{label} at line {line} is not represented by the imported graph"
        )))
    }
}
