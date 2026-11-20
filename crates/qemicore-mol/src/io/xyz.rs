//! XYZ reader and writer.
//!
//! Positional `El X Y Z` columns — the one place where key names would be noise.
//! XYZ files are in Angstrom by convention; conversion to Bohr
//! happens here and nowhere else.

use std::fmt::Write as _;

use qemicore_common::units::Length;
use qemicore_common::{QError, Result};

use crate::geometry::Point;
use crate::molecule::{Atom, Molecule};

use super::at_line;

/// Parse an XYZ block or file body.
///
/// Accepts both the standard form (count line, comment line, atoms) and a bare
/// list of atom lines, because inline `geom = """..."""` blocks in a job file
/// carry neither header.
///
/// # Errors
/// Returns [`QError::InvalidInput`] with the offending line number.
pub fn parse(text: &str, charge: i32, multiplicity: u32) -> Result<Molecule> {
    let lines: Vec<&str> = text.lines().collect();

    // A leading bare integer means the standard header is present — and the
    // header is a promise, not decoration. Its count used to be discarded after
    // selecting the skip, so a file declaring 2 atoms with 4 bodies parsed as
    // H₃O, and one truncated from 40 atoms to 25 parsed as the fragment — both
    // silently, which is the exact failure the module contract in `io/mod.rs`
    // forbids and which the mol2 and SDF readers already refuse.
    let declared = lines.first().and_then(|l| l.trim().parse::<usize>().ok());
    let start = if declared.is_some() { 2 } else { 0 };

    let mut atoms = Vec::new();
    for (offset, raw) in lines.iter().enumerate().skip(start) {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {}", offset + 1),
                message: format!(
                    "expected `El X Y Z`, got {} field(s): {line:?}",
                    fields.len()
                ),
            });
        }
        let coord = |i: usize| -> Result<f64> {
            // `parse::<f64>` accepts "nan" and "inf", and a NaN coordinate
            // poisons every distance and integral downstream while passing
            // every `<`/`>` comparison on the way. Not a number for our
            // purposes means finite.
            fields[i]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| QError::InvalidInput {
                    field: format!("mol.geom:line {}", offset + 1),
                    message: format!("coordinate {:?} is not a finite number", fields[i]),
                })
        };
        atoms.push(
            Atom::new(fields[0], Point::angstrom(coord(1)?, coord(2)?, coord(3)?))
                .map_err(|e| at_line(e, offset + 1))?,
        );
    }

    if let Some(declared) = declared
        && atoms.len() != declared
    {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: format!(
                "the header declares {declared} atom(s) but the file contains {}; \
                 the file is truncated, over-long, or the header is wrong",
                atoms.len()
            ),
        });
    }

    if atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "no atoms found".into(),
        });
    }
    Molecule::new(atoms, charge, multiplicity)
}

/// Render as a standard XYZ file, in Angstrom.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if an atomic number has no symbol.
pub fn write(mol: &Molecule, comment: &str) -> Result<String> {
    let mut out = format!("{}\n{comment}\n", mol.len());
    for atom in &mol.atoms {
        let _ = writeln!(
            out,
            "{:<3} {:>14.8} {:>14.8} {:>14.8}",
            atom.symbol()?,
            Length::bohr(atom.position.x).as_angstrom(),
            Length::bohr(atom.position.y).as_angstrom(),
            Length::bohr(atom.position.z).as_angstrom(),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER: &str = "3\nwater\nO 0.00000 0.00000 0.11730\nH 0.00000 0.75720 -0.46920\nH 0.00000 -0.75720 -0.46920\n";

    #[test]
    fn parses_standard_form() {
        let m = parse(WATER, 0, 1).expect("water");
        assert_eq!(m.len(), 3);
        assert_eq!(m.formula(), "H2O");
        assert_eq!(m.n_electrons().expect("n"), 10);
    }

    #[test]
    fn parses_headerless_block() {
        let m = parse("H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).expect("h2");
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn converts_angstrom_to_bohr() {
        let m = parse("H 0.0 0.0 0.0\nH 0.0 0.0 1.0\n", 0, 1).expect("h2");
        assert!((m.atoms[1].position.z - 1.889_726_124_6).abs() < 1e-9);
    }

    #[test]
    fn round_trips() {
        let a = parse(WATER, 0, 1).expect("parse");
        let b = parse(&write(&a, "round trip").expect("write"), 0, 1).expect("reparse");
        for (x, y) in a.atoms.iter().zip(&b.atoms) {
            assert_eq!(x.z, y.z);
            assert!(x.position.distance(&y.position) < 1e-7);
        }
    }

    #[test]
    fn malformed_line_reports_its_number() {
        let err = parse("H 0.0 0.0 0.0\nH 0.0 0.0\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("line 2"), "message: {err}");
    }

    /// An unknown element is located like any other malformed line.
    #[test]
    fn an_unknown_element_reports_its_number() {
        let err = parse("H 0.0 0.0 0.0\nXx 0.0 0.0 0.74\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("line 2"), "message: {err}");
    }

    #[test]
    fn non_numeric_coordinate_is_rejected() {
        let err = parse("H 0.0 0.0 abc\n", 0, 2).expect_err("must fail");
        assert!(
            err.to_string().contains("not a finite number"),
            "message: {err}"
        );
    }

    /// "nan" and "inf" parse as `f64` and must be refused anyway.
    ///
    /// A NaN coordinate passes every comparison on its way into the integrals
    /// and comes out as a NaN energy — or, worse, a finite one. `parse::<f64>`
    /// accepting the spellings is a fact about Rust, not about geometry.
    #[test]
    fn non_finite_coordinates_are_rejected() {
        for bad in ["nan", "NaN", "inf", "-inf", "infinity"] {
            let err = parse(&format!("H 0.0 0.0 {bad}\n"), 0, 2)
                .err()
                .unwrap_or_else(|| panic!("{bad} must be refused"));
            assert_eq!(err.code(), "INVALID_INPUT", "{bad}");
        }
    }

    /// The header's count is enforced, not decorative.
    ///
    /// The audit's demonstration: a file declaring 2 atoms with 4 bodies parsed
    /// as H₃O; a truncated file parsed as the surviving fragment. Both are the
    /// "quietly not the molecule in the file" failure the module contract
    /// forbids, and both must now refuse — naming both numbers, so the caller
    /// can see which end of the file is wrong.
    #[test]
    fn a_header_count_mismatch_is_refused() {
        // More bodies than declared.
        let over = parse(
            "2\nwater?\nO 0 0 0\nH 0 0 0.95\nH 0 0.95 0\nH 0.95 0 0\n",
            0,
            2,
        )
        .expect_err("over-long body must be refused");
        assert_eq!(over.code(), "INVALID_INPUT");
        let message = over.to_string();
        assert!(
            message.contains('2') && message.contains('4'),
            "must name declared and found: {message}"
        );

        // Fewer bodies than declared: a truncated download.
        let truncated = parse("3\n\nO 0 0 0\nH 0 0 0.95\n", 0, 1)
            .expect_err("a truncated file must be refused");
        assert_eq!(truncated.code(), "INVALID_INPUT");
    }

    /// Comments and blank lines inside the body do not count as atoms.
    #[test]
    fn the_count_check_ignores_comments_and_blanks() {
        let mol = parse("2\ncomment\nH 0 0 0\n\n# note\nH 0 0 0.74\n", 0, 1)
            .expect("blanks and comments are not atoms");
        assert_eq!(mol.formula(), "H2");
    }

    /// The headerless form is still accepted unchanged: no count, no check.
    #[test]
    fn a_headerless_file_still_parses() {
        let mol = parse("H 0 0 0\nH 0 0 0.74\n", 0, 1).expect("headerless");
        assert_eq!(mol.formula(), "H2");
    }
}
