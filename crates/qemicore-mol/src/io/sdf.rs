//! MDL molfile / structure-data file reader, V2000 and bounded V3000.
//!
//! Like [`super::pdb`] the connection table is column-positional, and for the
//! same reason: the coordinate fields are `F10.4`, so any coordinate at or below
//! -1000 fills its field completely and touches its neighbour. The counts,
//! atom and bond blocks are therefore sliced by column. The `M  ...` property
//! lines are not — those are defined as space-separated groups after a fixed
//! six-character tag, and every writer emits them that way.
//!
//! Three decisions worth stating, because each is a place a reader can lose
//! information without saying so:
//!
//! * **Bonds are validated and discarded.** [`crate::molecule::Molecule`] has no
//!   bond concept — bonding is an output of a calculation here, not an input to
//!   one — so a bond block cannot be represented. Refusing the format outright
//!   would be worse: the atoms and coordinates *are* representable and are what
//!   the caller asked for. So the block is parsed far enough to prove it is
//!   well formed (indices in range, endpoints distinct) and then dropped. A file
//!   whose bond block is corrupt is rejected rather than silently truncated.
//! * **`M  CHG` is cross-checked, not applied.** The job specification is
//!   authoritative about total charge (see [`super::parse`]). But a file that
//!   declares formal charges summing to something else is describing a different
//!   species, and accepting it quietly is exactly the plausible-wrong-answer
//!   failure this codebase is built against — so it is an error.
//! * **The deprecated atom-block charge column (37-39) is refused when
//!   non-zero without `M  CHG`.** An explicit `M  CHG` supersedes atom codes;
//!   otherwise a nonzero legacy code is not interpreted here;
//!   ignoring it would silently drop the only charge information such a file
//!   carries. Files written since the early 1990s set it to zero.
//!
//! Only the first record of a multi-record SDF is read. V3000 dispatches to the
//! shared bounded geometry/topology reader before allocating a line index:
//! 256 H-Rn atoms, one MiB, 40000 lines, 4096 bytes per physical/logical record.
//! Its complete explicit graph and labels are validated; geometry-only results
//! discard bonds/isotope labels, and isotope labels never set dynamics masses.
//! Use [`super::topology::parse`] to retain the graph. Unrepresented V3000
//! chemical annotations are refused, not discarded.

use qemicore_common::{QError, Result};

use crate::geometry::Point;
use crate::molecule::{Atom, Molecule};

use super::{at_line, column, require_ascii};

/// Header lines before the counts line: title, program, comment.
const HEADER_LINES: usize = 3;

/// Parse a molfile or the first record of an SDF.
///
/// # Errors
/// Returns [`QError::InvalidInput`], naming the line, for a truncated file, an
/// unparsable count, an atom or bond block shorter than its declared size, a
/// bond referring to an atom that does not exist, a `M  CHG` total that
/// contradicts `charge`, or a non-zero deprecated charge column without M CHG. Returns
/// [`QError::Unsupported`] for unrepresented V3000 chemistry or unknown versions.
pub fn parse(text: &str, charge: i32, multiplicity: u32) -> Result<Molecule> {
    if super::v3000::has_version(text) {
        return super::v3000::parse(text, charge, multiplicity, &[], &[])
            .map(|structure| structure.molecule);
    }
    let lines: Vec<&str> = text.lines().collect();
    for (index, line) in lines.iter().enumerate() {
        require_ascii(line, index + 1, "molfile")?;
        if line.trim_end() == "M  END" {
            break;
        }
    }
    let counts = lines
        .get(HEADER_LINES)
        .ok_or_else(|| QError::InvalidInput {
            field: "mol.geom".into(),
            message: format!(
                "a molfile begins with {HEADER_LINES} header lines and a counts line; \
             this file has {} line(s)",
                lines.len()
            ),
        })?;
    check_version(counts)?;

    let n_atoms = count_field(counts, 1, 3, "atom")?;
    let n_bonds = count_field(counts, 4, 6, "bond")?;
    if n_atoms == 0 {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {}", HEADER_LINES + 1),
            message: "counts line declares zero atoms".into(),
        });
    }

    let atom_start = HEADER_LINES + 1;
    let charge_property = lines
        .iter()
        .skip(atom_start + n_atoms + n_bonds)
        .take_while(|line| !matches!(line.trim_end(), "M  END" | "$$$$"))
        .any(|line| column(line, 1, 6) == "M  CHG");
    let atoms = parse_atoms(&lines, atom_start, n_atoms, charge_property)?;
    check_bonds(&lines, atom_start + n_atoms, n_bonds, n_atoms)?;
    check_formal_charges(&lines, atom_start + n_atoms + n_bonds, charge)?;

    Molecule::new(atoms, charge, multiplicity)
}

/// The version tag sits in columns 34-39 of the counts line. Blank means a file
/// old enough to predate the tag, which is V2000 by definition.
fn check_version(counts: &str) -> Result<()> {
    let version = column(counts, 34, 39).trim().to_ascii_uppercase();
    if version.is_empty() || version == "V2000" {
        return Ok(());
    }
    Err(QError::Unsupported {
        what: format!("molfile {version} connection table"),
        hint: Some(
            "provide V2000 or an explicit connectivity-only V3000 table within the native bounds"
                .into(),
        ),
    })
}

fn count_field(counts: &str, first: usize, last: usize, what: &str) -> Result<usize> {
    let field = column(counts, first, last);
    field
        .trim()
        .parse::<usize>()
        .map_err(|_| QError::InvalidInput {
            field: format!("mol.geom:line {}", HEADER_LINES + 1),
            message: format!("{what} count (columns {first}-{last}) is {field:?}, not a number"),
        })
}

fn parse_atoms(
    lines: &[&str],
    start: usize,
    n_atoms: usize,
    charge_property: bool,
) -> Result<Vec<Atom>> {
    let mut atoms = Vec::with_capacity(n_atoms);
    for offset in 0..n_atoms {
        let number = start + offset + 1;
        let line = lines
            .get(start + offset)
            .ok_or_else(|| QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!(
                    "counts line declares {n_atoms} atoms; the file ends after {offset}"
                ),
            })?;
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
            coordinate(1, 10, "x")?,
            coordinate(11, 20, "y")?,
            coordinate(21, 30, "z")?,
        );
        check_deprecated_charge(line, number, charge_property)?;
        let symbol = column(line, 32, 34).trim();
        if symbol.is_empty() {
            return Err(QError::InvalidInput {
                field: format!("mol.geom.element:line {number}"),
                message: "atom symbol (columns 32-34) is blank".into(),
            });
        }
        atoms.push(Atom::new(symbol, position).map_err(|e| at_line(e, number))?);
    }
    Ok(atoms)
}

fn check_deprecated_charge(line: &str, number: usize, charge_property: bool) -> Result<()> {
    let field = column(line, 37, 39).trim();
    if field.is_empty() || field == "0" {
        return Ok(());
    }
    if charge_property && field.parse::<u8>().is_ok_and(|v| v <= 7) {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: format!("mol.geom.charge:line {number}"),
        message: format!(
            "atom-block charge code {field:?} (columns 37-39) is the encoding deprecated \
             in favour of `M  CHG` and is not interpreted here; ignoring it would drop \
             the file's only statement of charge. Rewrite the file with `M  CHG`."
        ),
    })
}

/// Bonds cannot be represented, but a corrupt bond block still means the file is
/// not the molecule it claims to be, so it is checked before being dropped.
fn check_bonds(lines: &[&str], start: usize, n_bonds: usize, n_atoms: usize) -> Result<()> {
    for offset in 0..n_bonds {
        let number = start + offset + 1;
        let line = lines
            .get(start + offset)
            .ok_or_else(|| QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!(
                    "counts line declares {n_bonds} bonds; the file ends after {offset}"
                ),
            })?;
        let endpoint = |first: usize, last: usize| -> Result<usize> {
            let field = column(line, first, last);
            let value = field.trim().parse::<usize>().ok().filter(|v| *v >= 1);
            value
                .filter(|v| *v <= n_atoms)
                .ok_or_else(|| QError::InvalidInput {
                    field: format!("mol.geom:line {number}"),
                    message: format!(
                        "bond endpoint (columns {first}-{last}) is {field:?}; expected an \
                         atom index in 1..={n_atoms}"
                    ),
                })
        };
        let (a, b) = (endpoint(1, 3)?, endpoint(4, 6)?);
        if a == b {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!("bond joins atom {a} to itself"),
            });
        }
    }
    Ok(())
}

/// Sum every `M  CHG` entry and require it to agree with the declared charge.
fn check_formal_charges(lines: &[&str], start: usize, charge: i32) -> Result<()> {
    let mut total = 0_i32;
    let mut seen = false;
    for (offset, line) in lines.iter().skip(start).enumerate() {
        let tag = column(line, 1, 6);
        if tag.starts_with("$$$$") || tag.trim_end() == "M  END" {
            break;
        }
        // A radical record changes the spin state, and this reader takes the
        // multiplicity from the caller. Honouring the record would silently
        // override an explicit input; ignoring it — what this used to do —
        // silently runs a radical as a closed shell. Refusing is the only
        // reading that cannot be quietly wrong.
        if tag == "M  RAD" {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {}", start + offset + 1),
                message: "this SDF carries an `M  RAD` radical record, which this \
                          reader does not interpret; set the multiplicity \
                          explicitly and remove the record"
                    .into(),
            });
        }
        if tag != "M  CHG" {
            continue;
        }
        seen = true;
        let number = start + offset + 1;
        // `M  CHG` is `nn8` followed by that many `aaa vvv` pairs, space
        // separated — the one part of a molfile that is not column-positional.
        let fields: Vec<&str> = line[6..].split_whitespace().collect();
        let declared = fields.first().and_then(|f| f.parse::<usize>().ok());
        let Some(declared) = declared
            .filter(|d| d.checked_mul(2).and_then(|v| v.checked_add(1)) == Some(fields.len()))
        else {
            return Err(QError::InvalidInput {
                field: format!("mol.geom.charge:line {number}"),
                message: format!(
                    "`M  CHG` must be a count followed by that many index/charge pairs, \
                     got {} field(s): {line:?}",
                    fields.len()
                ),
            });
        };
        for pair in 0..declared {
            let value = fields[2 + 2 * pair]
                .parse::<i32>()
                .map_err(|_| QError::InvalidInput {
                    field: format!("mol.geom.charge:line {number}"),
                    message: format!("formal charge {:?} is not an integer", fields[2 + 2 * pair]),
                })?;
            total = total
                .checked_add(value)
                .ok_or_else(|| QError::InvalidInput {
                    field: format!("mol.geom.charge:line {number}"),
                    message: "formal-charge total overflows its integer representation".into(),
                })?;
        }
    }
    if seen && total != charge {
        return Err(QError::InvalidInput {
            field: "mol.charge".into(),
            message: format!(
                "the file's `M  CHG` records sum to {total} but the job declares charge \
                 {charge}; these describe different species"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;

    /// Water, as a molfile writer emits it.
    const WATER: &str = "\
water
  qemicore test
comment
  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
M  END
$$$$
";

    fn angstrom_z(mol: &Molecule, i: usize) -> f64 {
        Length::bohr(mol.atoms[i].position.z).as_angstrom()
    }

    #[test]
    fn reads_the_connection_table() {
        let mol = parse(WATER, 0, 1).expect("water");
        assert_eq!(mol.formula(), "H2O");
        assert!((angstrom_z(&mol, 0) - 0.1173).abs() < 1e-12);
        assert!((angstrom_z(&mol, 1) + 0.4692).abs() < 1e-12);
    }

    /// The column test, as for PDB: three `F10.4` fields with no separator. A
    /// whitespace reader sees one token and would take the symbol column as a
    /// coordinate.
    #[test]
    fn parses_coordinate_fields_that_touch() {
        let text = "t\np\nc\n  1  0  0  0  0  0  0  0  0  0999 V2000\n\
                    -1234.5678-1234.5678 1234.5678 C   0  0\n";
        let atom_line = text.lines().nth(4).expect("atom line");
        assert_eq!(
            atom_line.split_whitespace().next().expect("token"),
            "-1234.5678-1234.5678",
            "the first two coordinates must be one whitespace token here"
        );
        let mol = parse(text, 0, 1).expect("touching fields");
        let p = mol.atoms[0].position;
        assert!((Length::bohr(p.x).as_angstrom() + 1234.5678).abs() < 1e-8);
        assert!((Length::bohr(p.z).as_angstrom() - 1234.5678).abs() < 1e-8);
        assert_eq!(mol.atoms[0].z, 6);
    }

    #[test]
    fn formal_charges_that_contradict_the_declared_charge_are_rejected() {
        let text = WATER.replace("M  END", "M  CHG  1   1   1\nM  END");
        let err = parse(&text, 0, 1).expect_err("charge disagreement must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("different species"), "{err}");
        // The same file *is* accepted when the caller agrees with it. Without
        // this half, the test above would pass for a reader that rejects every
        // `M  CHG` line.
        parse(&text, 1, 2).expect("agreeing charge is accepted");
    }

    #[test]
    fn a_bond_referring_to_a_missing_atom_is_rejected() {
        let text = WATER.replace("  1  3  1  0", "  1  9  1  0");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("1..=3"), "{err}");
        assert!(err.to_string().contains("line 9"), "{err}");
    }

    #[test]
    fn a_truncated_atom_block_is_rejected() {
        // Coordinates in columns 1-30, symbol in 32-34.
        const OXYGEN: &str = "    0.0000    0.0000    0.0000 O   0  0";
        let text = format!("t\np\nc\n  3  0  0  0  0  0  0  0  0  0999 V2000\n{OXYGEN}\n");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("declares 3 atoms"), "{err}");
    }

    #[test]
    fn relabelling_a_v2000_body_does_not_make_a_v3000_table() {
        let text = WATER.replace("V2000", "V3000");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("M  V30 record prefix"), "{err}");
    }

    #[test]
    fn the_deprecated_charge_column_is_refused_when_used() {
        // Columns 37-39 of the oxygen line hold the charge code.
        let text = WATER.replace(
            "    0.0000    0.0000    0.1173 O   0  0  0",
            "    0.0000    0.0000    0.1173 O   0  3  0",
        );
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("deprecated"), "{err}");
    }

    #[test]
    fn a_file_shorter_than_its_header_is_rejected() {
        let err = parse("only\ntwo\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("header lines"), "{err}");
    }

    #[test]
    fn a_non_numeric_count_names_its_columns() {
        let text = WATER.replace("  3  2  0", "  x  2  0");
        let err = parse(&text, 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("columns 1-3"), "{err}");
    }

    /// Only the first record of a multi-record file is read; the second record
    /// here is a different molecule entirely.
    #[test]
    fn a_second_record_is_not_appended() {
        let text = format!("{WATER}methane\n p\nc\n  1  0  0  0  0  0  0  0  0  0999 V2000\n");
        let mol = parse(&text, 0, 1).expect("first record only");
        assert_eq!(mol.len(), 3);
    }

    /// An `M  RAD` record is refused, never silently ignored.
    ///
    /// The record changes the spin state; this reader takes multiplicity from
    /// the caller. Ignoring it — the old behaviour — ran radicals as closed
    /// shells with no outward sign, while `M  CHG` in the same block was
    /// faithfully cross-checked.
    #[test]
    fn a_radical_record_is_refused() {
        let radical = WATER.replace("M  END", "M  RAD  1   1   2\nM  END");
        let err = parse(&radical, 0, 1).expect_err("must refuse M  RAD");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("M  RAD"), "{err}");
    }
}
