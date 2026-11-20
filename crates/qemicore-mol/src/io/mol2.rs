//! Tripos MOL2 reader.
//!
//! Unlike [`super::pdb`] and [`super::sdf`], MOL2 really is free-format:
//! records are whitespace-separated and sections are introduced by
//! `@<TRIPOS>` tags. So this reader splits on whitespace — and that is a
//! decision about *this* format, not a habit carried over from XYZ.
//!
//! The element comes from the SYBYL atom type (field 6), not the atom name
//! (field 2). The two look interchangeable in most files and are not: names are
//! `C1`, `HN2`, `O5*`, which no element table can read, while the type is
//! `C.3`, `N.am`, `O.co2` — an element symbol, optionally followed by a `.` and
//! a hybridization or environment code. Reading the name instead works on
//! simple files and then quietly mis-assigns elements on real ones.
//!
//! As in [`super::sdf`], the bond block is validated and dropped:
//! [`crate::molecule::Molecule`] has no bond concept, but a bond block naming an
//! atom that does not exist means the file is not the molecule it claims to be.
//! Partial charges (field 9) are dropped without a cross-check — they are
//! fitted electrostatic parameters, not formal charges, so they say nothing
//! about the total charge and there is nothing to check them against.
//!
//! Only the first `@<TRIPOS>MOLECULE` record is read; multi-molecule MOL2 files
//! are a database, not a system.

use qemicore_common::{QError, Result};

use crate::geometry::Point;
use crate::molecule::{Atom, Molecule};

use super::at_line;

/// Fields in an `@<TRIPOS>ATOM` record before the optional ones: id, name, x, y,
/// z, type.
const MIN_ATOM_FIELDS: usize = 6;

/// Which section the reader is in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    Molecule,
    Atom,
    Bond,
}

/// Parse the first molecule of a MOL2 file.
///
/// # Errors
/// Returns [`QError::InvalidInput`], naming the line, for a record with too few
/// fields, a non-numeric coordinate, an atom type with no element symbol, a bond
/// endpoint referencing an undeclared ID, repeated/nonpositive atom IDs, or an atom count that contradicts the
/// `@<TRIPOS>ATOM` section.
pub fn parse(text: &str, charge: i32, multiplicity: u32) -> Result<Molecule> {
    let mut section = Section::None;
    let mut molecule_lines = 0_usize;
    let mut declared_atoms: Option<usize> = None;
    let mut atoms = Vec::new();
    let mut atom_ids = std::collections::BTreeSet::new();
    let mut bonds: Vec<(usize, usize, usize)> = Vec::new();

    for (index, raw) in text.lines().enumerate() {
        let number = index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(tag) = line.strip_prefix("@<TRIPOS>") {
            let next = match tag.trim().to_ascii_uppercase().as_str() {
                "MOLECULE" => Section::Molecule,
                "ATOM" => Section::Atom,
                "BOND" => Section::Bond,
                _ => Section::None,
            };
            // A second MOLECULE tag starts the next record in the database.
            if next == Section::Molecule && !atoms.is_empty() {
                break;
            }
            section = next;
            continue;
        }
        match section {
            Section::Molecule => {
                molecule_lines += 1;
                // Line 1 is the name; line 2 is the counts.
                if molecule_lines == 2 {
                    declared_atoms = Some(parse_counts(line, number)?);
                }
            }
            Section::Atom => {
                let id = line
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&i| i > 0)
                    .ok_or_else(|| QError::InvalidInput {
                        field: format!("mol.geom:line {number}"),
                        message: "atom ID must be a positive integer".into(),
                    })?;
                if !atom_ids.insert(id) {
                    return Err(QError::InvalidInput {
                        field: format!("mol.geom:line {number}"),
                        message: "duplicate MOL2 atom ID".into(),
                    });
                }
                atoms.push(parse_atom(line, number)?);
            }
            Section::Bond => bonds.push(parse_bond(line, number)?),
            Section::None => {}
        }
    }

    if atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "no @<TRIPOS>ATOM records found".into(),
        });
    }
    if let Some(declared) = declared_atoms
        && declared != atoms.len()
    {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: format!(
                "the MOLECULE record declares {declared} atom(s) but the ATOM section \
                 holds {}",
                atoms.len()
            ),
        });
    }
    for (number, a, b) in bonds {
        if !atom_ids.contains(&a) || !atom_ids.contains(&b) || a == b {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!("bond must join distinct declared atom IDs; got {a} and {b}"),
            });
        }
    }
    Molecule::new(atoms, charge, multiplicity)
}

fn parse_counts(line: &str, number: usize) -> Result<usize> {
    let first = line.split_whitespace().next().unwrap_or("");
    first.parse::<usize>().map_err(|_| QError::InvalidInput {
        field: format!("mol.geom:line {number}"),
        message: format!("the second MOLECULE line begins with the atom count; got {first:?}"),
    })
}

fn parse_atom(line: &str, number: usize) -> Result<Atom> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < MIN_ATOM_FIELDS {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!(
                "an ATOM record needs at least {MIN_ATOM_FIELDS} fields \
                 (id name x y z type), got {}: {line:?}",
                fields.len()
            ),
        });
    }
    let coordinate = |i: usize, name: &str| -> Result<f64> {
        fields[i].parse::<f64>().map_err(|_| QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!("{name} is {:?}, not a number", fields[i]),
        })
    };
    let position = Point::angstrom(
        coordinate(2, "x")?,
        coordinate(3, "y")?,
        coordinate(4, "z")?,
    );
    // `C.3` -> `C`, `N.ar` -> `N`, `Cl` -> `Cl`.
    let symbol = fields[5].split('.').next().unwrap_or("");
    if symbol.is_empty() {
        return Err(QError::InvalidInput {
            field: format!("mol.geom.element:line {number}"),
            message: format!("atom type {:?} has no element part", fields[5]),
        });
    }
    Atom::new(symbol, position).map_err(|e| at_line(e, number))
}

/// Returns `(line number, first atom, second atom)`; range checking waits until
/// the atom count is known, because the BOND section may precede the ATOM
/// section in a hand-written file.
fn parse_bond(line: &str, number: usize) -> Result<(usize, usize, usize)> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 4 {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!(
                "a BOND record needs 4 fields (id from to type), got {}: {line:?}",
                fields.len()
            ),
        });
    }
    let endpoint = |i: usize| -> Result<usize> {
        fields[i]
            .parse::<usize>()
            .ok()
            .filter(|v| *v >= 1)
            .ok_or_else(|| QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!("bond endpoint {:?} is not a positive atom index", fields[i]),
            })
    };
    Ok((number, endpoint(1)?, endpoint(2)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;

    const WATER: &str = "\
# written for a test
@<TRIPOS>MOLECULE
water
    3     2     1     0     0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 O1          0.0000    0.0000    0.1173 O.3       1 HOH1       -0.8340
      2 H1          0.0000    0.7572   -0.4692 H         1 HOH1        0.4170
      3 H2          0.0000   -0.7572   -0.4692 H         1 HOH1        0.4170
@<TRIPOS>BOND
     1    1    2 1
     2    1    3 1
";

    #[test]
    fn reads_atoms_and_ignores_the_bond_block() {
        let mol = parse(WATER, 0, 1).expect("water");
        assert_eq!(mol.formula(), "H2O");
        assert!((Length::bohr(mol.atoms[0].position.z).as_angstrom() - 0.1173).abs() < 1e-12);
    }

    /// The element must come from the SYBYL type, not the name. `O1` is not an
    /// element and `C1` would be read as carbon by a name-based reader — here
    /// the type says nitrogen, and only a type-based reader agrees.
    #[test]
    fn the_element_comes_from_the_sybyl_type_not_the_name() {
        let text = "@<TRIPOS>MOLECULE\nx\n 1 0\n@<TRIPOS>ATOM\n\
                    1 C1 0.0 0.0 0.0 N.ar 1 RES 0.0\n";
        let mol = parse(text, 0, 4).expect("typed atom");
        assert_eq!(
            mol.atoms[0].z, 7,
            "atom name C1 must not win over type N.ar"
        );
    }

    #[test]
    fn an_atom_count_that_contradicts_the_atom_section_is_rejected() {
        let text = WATER.replace("    3     2     1", "    4     2     1");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("declares 4 atom"), "{err}");
    }

    #[test]
    fn a_bond_to_a_missing_atom_is_rejected() {
        let text = WATER.replace("     2    1    3 1", "     2    1    9 1");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("declared atom IDs"), "{err}");
        assert!(err.to_string().contains("line 14"), "{err}");
    }

    #[test]
    fn a_short_atom_record_names_its_line() {
        let text = "@<TRIPOS>MOLECULE\nx\n 1 0\n@<TRIPOS>ATOM\n1 C1 0.0 0.0 0.0\n";
        let err = parse(text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("line 5"), "{err}");
        assert!(err.to_string().contains("at least 6 fields"), "{err}");
    }

    #[test]
    fn a_non_numeric_coordinate_is_rejected() {
        let text = "@<TRIPOS>MOLECULE\nx\n 1 0\n@<TRIPOS>ATOM\n\
                    1 C1 0.0 nan-ish 0.0 C.3 1 RES 0.0\n";
        let err = parse(text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("not a number"), "{err}");
    }

    #[test]
    fn a_second_molecule_record_is_not_appended() {
        let text = format!(
            "{WATER}@<TRIPOS>MOLECULE\nmethane\n 1 0\n@<TRIPOS>ATOM\n\
                            1 C1 0.0 0.0 0.0 C.3 1 RES 0.0\n"
        );
        let mol = parse(&text, 0, 1).expect("first record only");
        assert_eq!(mol.len(), 3);
    }

    #[test]
    fn a_file_with_no_atom_section_is_rejected() {
        let err = parse("@<TRIPOS>MOLECULE\nx\n 0 0\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("no @<TRIPOS>ATOM"), "{err}");
    }
}
