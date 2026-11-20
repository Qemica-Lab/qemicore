//! Protein Data Bank reader (`ATOM` / `HETATM`).
//!
//! **PDB is column-positional, not whitespace-delimited.** Splitting on
//! whitespace is the classic PDB bug and it does not fail loudly: it works on
//! every well-spaced file and then reads garbage the first time two fields touch.
//! They touch often — the coordinate fields are `Real(8.3)`, so a molecule
//! extending past 1000 Angstrom, or any negative coordinate below -99.999,
//! butts straight up against its neighbour with no separator at all. Everything
//! below therefore slices by column, and `parses_fields_that_touch` is the test
//! that a whitespace reader cannot pass.
//!
//! Columns used, from the PDB v3.3 format specification (1-based, inclusive):
//!
//! | Columns | Field |
//! |---------|-------|
//! | 1-6     | record name (`ATOM  `, `HETATM`) |
//! | 17      | alternate location indicator |
//! | 13-16   | atom name |
//! | 31-38   | x, Angstrom |
//! | 39-46   | y, Angstrom |
//! | 47-54   | z, Angstrom |
//! | 77-78   | element symbol, right-justified |
//!
//! Three documented policies, each of which is a place where a reader can be
//! silently wrong:
//!
//! * **Element symbol** comes from columns 77-78 when they are present. When
//!   they are not — files written before v2.0, and plenty of tool output since —
//!   it falls back to the atom name using the naming rule the format itself
//!   defines: a one-letter symbol is right-justified into column 14, leaving
//!   column 13 blank or holding a branch digit, so column 13 being blank or
//!   numeric means the element is the single character in column 14, and column
//!   13 holding a letter means the element is the two letters in columns 13-14.
//!   This is exactly what disambiguates ` CA ` (an alpha carbon) from `CA  `
//!   (a calcium ion), which is the reason the rule exists. It is a heuristic
//!   only in that it trusts the writer to have followed the convention. The
//!   one name the rule cannot read is refused: a four-character name starting
//!   with `H` and a second letter fills all four columns whether it is a
//!   hydrogen (`HE21` in glutamine) or a two-letter element with a two-digit
//!   suffix, and `HE` is a supported symbol.
//! * **Alternate conformations.** Only altLoc blank or `A` is read. Taking all
//!   of them would place two atoms a fraction of an Angstrom apart and quietly
//!   double the electron count; taking none would drop atoms. `A` is the
//!   universal convention for the primary conformer.
//! * **Only the first `MODEL`** is read. An NMR ensemble holds tens of complete
//!   copies of the same molecule; concatenating them is never what the caller
//!   meant.
//!
//! Charge is *not* taken from columns 79-80: the job specification states the
//! total charge, and per-atom formal charges do not determine it. There is no
//! writer — [`crate::molecule::Molecule`] holds no residue, chain or B-factor
//! information, so anything written here would be invented. Write XYZ instead.

use qemicore_common::{QError, Result};

use crate::geometry::Point;
use crate::molecule::{Atom, Molecule};

use super::{at_line, column, require_ascii};

/// Last column of the `z` field. A shorter `ATOM` line has no coordinates.
const COORDINATE_END: usize = 54;

/// Parse a PDB file body.
///
/// # Errors
/// Returns [`QError::InvalidInput`], naming the line and the column range, for a
/// non-ASCII line, an `ATOM`/`HETATM` record too short to hold coordinates, a
/// coordinate field that is not a number, an unrecognized element, or — with
/// columns 77-78 blank — a four-character atom name starting with `H` and a
/// second letter, which the name alone cannot place as hydrogen or helium.
pub fn parse(text: &str, charge: i32, multiplicity: u32) -> Result<Molecule> {
    let mut atoms = Vec::new();
    let mut models_seen = 0_u32;

    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        require_ascii(line, number, "PDB")?;
        match column(line, 1, 6).trim_end() {
            "ATOM" | "HETATM" => {}
            "MODEL" => {
                models_seen += 1;
                if models_seen > 1 {
                    break;
                }
                continue;
            }
            "ENDMDL" | "END" => break,
            _ => continue,
        }
        if let Some(atom) = parse_atom(line, number)? {
            atoms.push(atom);
        }
    }

    if atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "no ATOM or HETATM records found".into(),
        });
    }
    Molecule::new(atoms, charge, multiplicity)
}

/// `None` for an alternate conformer that is deliberately skipped.
fn parse_atom(line: &str, number: usize) -> Result<Option<Atom>> {
    let alternate = column(line, 17, 17);
    if !matches!(alternate, "" | " " | "A") {
        return Ok(None);
    }
    if line.len() < COORDINATE_END {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!(
                "record is {} characters; coordinates live in columns 31-{COORDINATE_END}",
                line.len()
            ),
        });
    }
    let coordinate = |first: usize, last: usize, name: &str| -> Result<f64> {
        let field = column(line, first, last);
        field
            .trim()
            .parse::<f64>()
            .map_err(|_| QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!("{name} (columns {first}-{last}) is {field:?}, not a number"),
            })
    };
    let position = Point::angstrom(
        coordinate(31, 38, "x")?,
        coordinate(39, 46, "y")?,
        coordinate(47, COORDINATE_END, "z")?,
    );
    let symbol = element_symbol(line, number)?;
    Atom::new(&symbol, position)
        .map(Some)
        .map_err(|e| at_line(e, number))
}

/// Columns 77-78, or the atom-name fallback described in the module docs.
fn element_symbol(line: &str, number: usize) -> Result<String> {
    let declared = column(line, 77, 78).trim();
    if !declared.is_empty() {
        return Ok(declared.to_string());
    }
    let name = column(line, 13, 16);
    let mut chars = name.chars();
    let first = chars.next().unwrap_or(' ');
    let second = chars.next().unwrap_or(' ');
    // A four-character hydrogen name has no column to be right-justified into,
    // so it starts in column 13 too: glutamine's `HE21` would read as helium,
    // and with two of them the electron count keeps its parity and nothing
    // downstream objects. The name cannot say which was meant.
    if first.eq_ignore_ascii_case(&'H')
        && second.is_ascii_alphabetic()
        && name.len() == 4
        && !name.contains(' ')
    {
        return Err(QError::InvalidInput {
            field: format!("mol.geom.element:line {number}"),
            message: format!(
                "columns 77-78 are blank and the atom name (columns 13-16) {name:?} is \
                 either a four-character hydrogen name or a two-letter element followed \
                 by digits; fill columns 77-78 to say which"
            ),
        });
    }
    let symbol: String = if first == ' ' || first.is_ascii_digit() {
        second.to_string()
    } else {
        [first, second]
            .iter()
            .filter(|c| c.is_ascii_alphabetic())
            .collect()
    };
    let symbol = symbol.trim().to_string();
    if symbol.is_empty() {
        return Err(QError::InvalidInput {
            field: format!("mol.geom.element:line {number}"),
            message: format!(
                "no element symbol: columns 77-78 are blank and the atom name \
                 (columns 13-16) {name:?} has no letters"
            ),
        });
    }
    Ok(symbol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;

    fn angstrom(mol: &Molecule, i: usize) -> [f64; 3] {
        let p = mol.atoms[i].position;
        [
            Length::bohr(p.x).as_angstrom(),
            Length::bohr(p.y).as_angstrom(),
            Length::bohr(p.z).as_angstrom(),
        ]
    }

    /// Water written the way a real program writes it, with an element column.
    const WATER: &str = "\
REMARK    generated for a test
HETATM    1  O   HOH A   1       0.000   0.000   0.117  1.00  0.00           O
HETATM    2  H1  HOH A   1       0.000   0.757  -0.469  1.00  0.00           H
HETATM    3  H2  HOH A   1       0.000  -0.757  -0.469  1.00  0.00           H
END
";

    #[test]
    fn reads_atom_and_hetatm_records_and_ignores_the_rest() {
        let mol = parse(WATER, 0, 1).expect("water");
        assert_eq!(mol.formula(), "H2O");
        let o = angstrom(&mol, 0);
        assert!((o[2] - 0.117).abs() < 1e-12, "{o:?}");
    }

    /// The column test. Columns 31-54 here are `1234.567-123.456-999.999`: three
    /// `Real(8.3)` fields with no separator anywhere, which `split_whitespace`
    /// sees as a single token. A reader off by one column reads `1234.56` or
    /// fails to parse `234.567-`; only exact column arithmetic recovers the
    /// three values. The record also stops at column 54, which is legal.
    ///
    /// Measured error after the Angstrom/Bohr round trip at this magnitude: 0.
    /// The tolerance is 1e-9 rather than exact equality because that round trip
    /// is a multiply and a divide by the same constant, which is not required to
    /// be exact at every magnitude.
    #[test]
    fn parses_fields_that_touch() {
        let line = "ATOM      2  C   UNK A   1    1234.567-123.456-999.999";
        assert_eq!(
            line.split_whitespace().count(),
            7,
            "the three coordinates must be a single whitespace token for this test \
             to mean anything"
        );
        let mol = parse(line, 0, 1).expect("touching fields");
        let p = angstrom(&mol, 0);
        assert!((p[0] - 1234.567).abs() < 1e-9, "{p:?}");
        assert!((p[1] + 123.456).abs() < 1e-9, "{p:?}");
        assert!((p[2] + 999.999).abs() < 1e-9, "{p:?}");
        assert_eq!(mol.atoms[0].z, 6);
    }

    /// ` NA ` and `NA  ` are different elements and differ only in which column
    /// the letters start in — the whole reason the naming convention exists.
    ///
    /// This test used to assert that the sodium spelling *failed*, because the
    /// element table stopped at neon and the column arithmetic could only be
    /// observed through the error it produced. Now that the table reaches past neon
    /// the same two lines assert the thing the convention is actually for: both
    /// parse, and they parse to different elements. Reading the sodium line as
    /// nitrogen would be a silently wrong molecule, which is why the discipline
    /// is exact columns rather than `split_whitespace`.
    #[test]
    fn atom_name_fallback_distinguishes_nitrogen_from_sodium() {
        let nitrogen = "ATOM      1  NA  UNK A   1       0.000   0.000   0.000";
        let mol = parse(nitrogen, 0, 4).expect("column 13 blank means one-letter symbol");
        assert_eq!(mol.atoms[0].z, 7, "` NA ` is a nitrogen named NA");

        let sodium = "ATOM      1 NA   UNK A   1       0.000   0.000   0.000";
        let mol = parse(sodium, 0, 2).expect("column 13 occupied means a two-letter symbol");
        assert_eq!(mol.atoms[0].z, 11, "`NA  ` is sodium");
    }

    /// Columns 77-78 outrank the name. Same name as the sodium case above, so if
    /// precedence were reversed this would fail with an unknown element rather
    /// than quietly returning the wrong one.
    #[test]
    fn declared_element_outranks_the_atom_name() {
        let line = "ATOM      1 NA   UNK A   1       0.000   0.000   0.000  1.00  0.00           N";
        let mol = parse(line, 0, 4).expect("declared element");
        assert_eq!(mol.atoms[0].z, 7);
    }

    /// `HE21` is a glutamine hydrogen, and the two leading letters are also
    /// helium. Read by the column rule, a Gln side chain swaps two H for two He,
    /// which keeps the electron parity and so passes every later check. Without
    /// the element columns the name is refused; with them it is hydrogen.
    #[test]
    fn a_four_character_hydrogen_name_is_not_read_as_helium() {
        let bare = "ATOM      1 HE21 GLN A   1       0.000   0.000   0.000";
        let err = parse(bare, 0, 1).expect_err("the name alone is ambiguous");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("line 1"), "{err}");
        assert!(err.to_string().contains("columns 77-78"), "{err}");

        let declared =
            "ATOM      1 HE21 GLN A   1       0.000   0.000   0.000  1.00  0.00           H";
        let mol = parse(declared, 0, 2).expect("declared element");
        assert_eq!(mol.atoms[0].z, 1);

        // A helium that does not fill the four columns is still helium.
        let helium = "ATOM      1 HE   UNK A   1       0.000   0.000   0.000";
        let mol = parse(helium, 0, 1).expect("`HE  ` is helium");
        assert_eq!(mol.atoms[0].z, 2);
    }

    /// Two conformers of the same atom, 0.3 Angstrom apart. Reading both would
    /// double the electron count and leave a pair of near-coincident nuclei.
    #[test]
    fn only_the_primary_alternate_conformer_is_read() {
        let text = "\
ATOM      1  O  AHOH A   1       0.000   0.000   0.000  0.60  0.00           O
ATOM      2  O  BHOH A   1       0.300   0.000   0.000  0.40  0.00           O
";
        let mol = parse(text, 0, 1).expect("altloc A only");
        assert_eq!(mol.len(), 1);
        assert!(angstrom(&mol, 0)[0].abs() < 1e-12);
    }

    #[test]
    fn only_the_first_model_is_read() {
        let text = "\
MODEL        1
ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O
ENDMDL
MODEL        2
ATOM      1  O   HOH A   1       9.000   9.000   9.000  1.00  0.00           O
ENDMDL
";
        let mol = parse(text, 0, 1).expect("first model");
        assert_eq!(mol.len(), 1);
        assert!(angstrom(&mol, 0)[0].abs() < 1e-12);
    }

    #[test]
    fn a_record_too_short_for_coordinates_is_rejected() {
        let err = parse("ATOM      1  O   HOH A   1    ", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("columns 31-54"), "{err}");
    }

    #[test]
    fn a_non_numeric_coordinate_names_its_columns() {
        let line = "ATOM      1  O   HOH A   1        abc    0.000   0.000";
        let err = parse(line, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("columns 31-38"), "{err}");
        assert!(err.to_string().contains("line 1"), "{err}");
    }

    #[test]
    fn a_non_ascii_line_is_rejected_rather_than_mis_sliced() {
        let line = "ATOM      1  Ø   HOH A   1       0.000   0.000   0.000";
        let err = parse(line, 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("ASCII"), "{err}");
    }

    #[test]
    fn a_file_with_no_atom_records_is_rejected() {
        let err = parse("HEADER    NOTHING\nEND\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("no ATOM"), "{err}");
    }
}
