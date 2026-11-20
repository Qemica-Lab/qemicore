use super::{Structure, integer, invalid, unsupported};
use crate::topology::{Bond, MAX_ATOMS, Topology};
use qemicore_common::Result;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct Records<'a> {
    atom_ids: BTreeMap<usize, usize>,
    bonds: Vec<(usize, &'a str)>,
    counts: Option<(usize, usize)>,
}

pub(super) fn parse(
    text: &str,
    charge: i32,
    mult: u32,
    charges: &[i8],
    isotopes: &[u16],
) -> Result<Structure> {
    let records = records(text)?;
    let molecule = crate::io::mol2::parse(text, charge, mult)?;
    if records.counts != Some((molecule.atoms.len(), records.bonds.len())) {
        return Err(invalid(
            0,
            "MOL2 requires matching declared atom and bond counts",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut bonds = Vec::new();
    for (number, line) in records.bonds {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(invalid(number, "bond requires id, endpoints and type"));
        }
        let id: usize = integer(fields[0], number, "bond ID")?;
        if id == 0 || !ids.insert(id) {
            return Err(invalid(number, "bond IDs must be positive and unique"));
        }
        let mut atoms = [0; 2];
        for (slot, field) in atoms.iter_mut().zip(&fields[1..3]) {
            let id: usize = integer(field, number, "atom ID")?;
            *slot = *records
                .atom_ids
                .get(&id)
                .ok_or_else(|| invalid(number, "bond references undeclared atom ID"))?;
        }
        let order = match fields[3] {
            "1" | "am" => 1,
            "2" => 2,
            "3" => 3,
            "ar" => 4,
            _ => {
                return Err(unsupported(
                    "MOL2 supports only 1/2/3/ar/am bond types, not query/unknown/dummy bonds",
                ));
            }
        };
        bonds.push(Bond { atoms, order });
    }
    let topology = Topology::new(&molecule, &bonds, charges, isotopes)?;
    Ok(Structure { molecule, topology })
}

fn records(text: &str) -> Result<Records<'_>> {
    let mut records = Records::default();
    let mut section = "";
    let mut header = 0;
    let mut started = false;
    for (i, raw) in text.lines().enumerate() {
        let number = i + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(tag) = line.strip_prefix("@<TRIPOS>") {
            // Keep the first record only, as the geometry reader does.
            if tag.eq_ignore_ascii_case("MOLECULE") {
                if started {
                    break;
                }
                started = true;
                section = "MOLECULE";
            } else if tag.eq_ignore_ascii_case("ATOM") {
                section = "ATOM";
            } else if tag.eq_ignore_ascii_case("BOND") {
                section = "BOND";
            } else if tag.eq_ignore_ascii_case("SUBSTRUCTURE") {
                section = "SUBSTRUCTURE";
            } else {
                return Err(unsupported(&format!(
                    "MOL2 section {tag:?} is not represented by the imported graph"
                )));
            }
            if !started {
                return Err(invalid(number, "MOLECULE section must come first"));
            }
            continue;
        }
        match section {
            "MOLECULE" => {
                header += 1;
                if header == 2 {
                    let fields: Vec<_> = line.split_whitespace().collect();
                    if fields.len() < 2 {
                        return Err(invalid(number, "MOL2 requires atom and bond counts"));
                    }
                    let n: usize = integer(fields[0], number, "atom count")?;
                    let nb: usize = integer(fields[1], number, "bond count")?;
                    if n == 0 || n > MAX_ATOMS || nb > n * (n - 1) / 2 {
                        return Err(invalid(number, "invalid dense-graph counts"));
                    }
                    records.counts = Some((n, nb));
                }
            }
            "ATOM" => {
                if records.atom_ids.len() >= MAX_ATOMS {
                    return Err(invalid(number, "more than 256 atom records"));
                }
                let id: usize = integer(
                    line.split_whitespace().next().unwrap_or(""),
                    number,
                    "atom ID",
                )?;
                let index = records.atom_ids.len();
                if id == 0 || records.atom_ids.insert(id, index).is_some() {
                    return Err(invalid(number, "atom IDs must be positive and unique"));
                }
            }
            "BOND" => {
                if records.bonds.len() >= 32_640 {
                    return Err(invalid(number, "too many bond records"));
                }
                records.bonds.push((number, line));
            }
            "SUBSTRUCTURE" => {} // Residue names/IDs do not label RESP graph orbits.
            _ => return Err(invalid(number, "content before MOLECULE section")),
        }
    }
    Ok(records)
}
