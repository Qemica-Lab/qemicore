//! Structure I/O.
//!
//! `El X Y Z` positional columns are the one place where key names would be
//! noise; everything else is keyed. Files are in Angstrom by
//! convention and convert to Bohr here — the only place conversion happens.
//!
//! Every reader ends at [`crate::molecule::Molecule::new`], which validates, so
//! no format can construct a molecule that skips the invariants. Beyond that,
//! two rules hold across all of them:
//!
//! * A malformed file produces [`QError::InvalidInput`] naming the field and the
//!   line. Never a panic, and never a molecule that is quietly not the one in
//!   the file — a plausible wrong structure is the failure mode this codebase
//!   exists to avoid.
//! * Information the formats carry but [`crate::molecule::Molecule`] cannot hold
//!   — bond blocks, residues, partial charges — is either checked and dropped
//!   with that fact documented on the reader, or refused. It is never ignored
//!   silently.

pub mod mol2;
pub mod pdb;
pub mod sdf;
pub mod topology;
mod v3000;
pub mod xyz;
pub mod zmatrix;

use qemicore_common::{QError, Result};

use crate::molecule::Molecule;

/// One-based, inclusive column range, clipped to the length of the line.
///
/// Shared by the two column-positional readers, [`pdb`] and [`sdf`]. Real files
/// are routinely truncated after the last non-blank column, so a missing tail is
/// normal input rather than an error; readers check the ranges they actually
/// require.
///
/// Callers must have established that `line` is ASCII — [`require_ascii`] — or
/// the column indices do not correspond to characters. `str::get` still cannot
/// panic on a non-boundary index, but it would return `None` and the field would
/// read as empty, which is the silent misparse this is designed to avoid.
pub(crate) fn column(line: &str, first: usize, last: usize) -> &str {
    let (start, end) = (first - 1, last.min(line.len()));
    if start >= end {
        return "";
    }
    line.get(start..end).unwrap_or("")
}

/// Refuse a non-ASCII line in a column-positional format.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the line.
pub(crate) fn require_ascii(line: &str, number: usize, format: &str) -> Result<()> {
    if line.is_ascii() {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: format!("mol.geom:line {number}"),
        message: format!(
            "{format} records are ASCII and column-positional; this line is not ASCII, \
             so its columns cannot be located"
        ),
    })
}

/// Attach a source line to an error raised by a helper that does not know one.
///
/// [`crate::molecule::Atom::new`] reports an unknown element against
/// `mol.geom.element` with no location, which for a 5000-line PDB is useless.
/// Readers funnel such errors through here so every message points at a line.
/// Errors that already carry a location pass through untouched.
pub(crate) fn at_line(err: QError, line: usize) -> QError {
    match err {
        QError::InvalidInput { field, message } if !field.contains(":line") => {
            QError::InvalidInput {
                field: format!("{field}:line {line}"),
                message,
            }
        }
        other => other,
    }
}

/// A structure file format.
///
/// Exists so that a caller holding a path can dispatch without re-implementing
/// the extension table, and so that adding a format is a change in one place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Format {
    /// [`xyz`] — Cartesian, Angstrom.
    Xyz,
    /// [`zmatrix`] — internal coordinates.
    ZMatrix,
    /// [`pdb`] — column-positional Protein Data Bank.
    Pdb,
    /// [`sdf`] — MDL molfile / structure-data file, V2000 or bounded V3000.
    Sdf,
    /// [`mol2`] — Tripos MOL2.
    Mol2,
}

impl Format {
    /// Recognize a format from a file extension, case-insensitively and with or
    /// without a leading dot.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for an extension this build does not
    /// read.
    ///
    /// This is the preferred route when a name is available, because a name is
    /// a statement of intent and the contents are only evidence. See
    /// [`Format::classify`] for what happens when there is no name, and why
    /// that is a different mechanism from guessing.
    pub fn from_extension(extension: &str) -> Result<Self> {
        match extension
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "xyz" => Ok(Self::Xyz),
            "zmat" | "zmatrix" | "gzmat" => Ok(Self::ZMatrix),
            "pdb" | "ent" => Ok(Self::Pdb),
            "sdf" | "sd" | "mol" => Ok(Self::Sdf),
            "mol2" => Ok(Self::Mol2),
            other => Err(QError::Unsupported {
                what: format!("structure format {other:?}"),
                hint: Some("supported: xyz, zmat, pdb, sdf/mol, mol2".into()),
            }),
        }
    }

    /// Recognize a format from a name a caller wrote down, e.g. a job
    /// specification's `mol.format`.
    ///
    /// The same table as [`Format::from_extension`], under the name that says
    /// what the caller is doing: a job document names a format, it does not have
    /// a file extension.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for a name this build does not read.
    pub fn from_name(name: &str) -> Result<Self> {
        Self::from_extension(name)
    }

    /// Recognize a format from the text itself, refusing anything ambiguous.
    ///
    /// # This is not guessing
    ///
    /// The distinction matters enough to state precisely, because
    /// [`Format::from_extension`] argues against guessing and this function has
    /// to be a different thing rather than a quiet exception to that.
    ///
    /// A guess picks a winner. This collects the set of formats whose
    /// **structural signature** the text matches and returns a format only when
    /// that set has exactly one member; zero and two or more are both errors
    /// naming what was found. It never tries a parser and keeps whichever did
    /// not fail, which is the tempting implementation and the wrong one:
    /// [`xyz::parse`] requires only four whitespace-separated fields and ignores
    /// the rest, so a Z-matrix line like `H 1 1.09 2 109.5` reads as a perfectly
    /// valid XYZ atom at `(1, 1.09, 2)`. That molecule would converge. Nothing
    /// downstream could tell.
    ///
    /// So a caller that names its format is always better off than one that does
    /// not, and this exists for the case where no name is available — a job
    /// document with a geometry block and no `mol.format` — where the honest
    /// alternatives are this or refusing every format but one.
    ///
    /// # The signatures
    ///
    /// | Format | Signature |
    /// |---|---|
    /// | mol2 | a line beginning `@<TRIPOS>` |
    /// | pdb | a line beginning `ATOM`, `HETATM`, `MODEL` or `HEADER` |
    /// | sdf | an `M  END` or `$$$$` line, or `V2000`/`V3000` on the counts line |
    /// | xyz | a leading bare integer, or every line holding a known element and three numbers |
    /// | z-matrix | a first line of exactly one known element symbol |
    ///
    /// The last two are the pair that could collide and do not: an XYZ atom line
    /// carries four fields and a Z-matrix's first line carries one, and no
    /// Z-matrix begins with a bare integer.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] when no signature matches, and when more
    /// than one does — naming the candidates and telling the caller to say which
    /// it meant.
    pub fn classify(text: &str) -> Result<Self> {
        let mut matched: Vec<Self> = Vec::new();
        if looks_like_mol2(text) {
            matched.push(Self::Mol2);
        }
        if looks_like_pdb(text) {
            matched.push(Self::Pdb);
        }
        if looks_like_sdf(text) {
            matched.push(Self::Sdf);
        }
        if looks_like_xyz(text) {
            matched.push(Self::Xyz);
        }
        if looks_like_zmatrix(text) {
            matched.push(Self::ZMatrix);
        }

        match matched.as_slice() {
            [only] => Ok(*only),
            [] => Err(QError::InvalidInput {
                field: "mol.geom".into(),
                message: "the geometry matches no supported structure format \
                          (xyz, zmat, pdb, sdf, mol2); set `mol.format` to say \
                          which it is, or check the text is not truncated"
                    .into(),
            }),
            several => Err(QError::InvalidInput {
                field: "mol.geom".into(),
                message: format!(
                    "the geometry matches {} structure formats at once ({}); \
                     set `mol.format` to say which it is. Choosing one here \
                     would be a guess, and reading a structure in the wrong \
                     format produces a different molecule rather than an error",
                    several.len(),
                    several
                        .iter()
                        .map(|f| format!("{f:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        }
    }
}

/// Lines that carry content: neither blank nor a `#` comment.
fn content_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
}

fn looks_like_mol2(text: &str) -> bool {
    text.lines()
        .any(|l| l.trim_start().starts_with("@<TRIPOS>"))
}

fn looks_like_pdb(text: &str) -> bool {
    text.lines().any(|l| {
        let tag = l.get(..6).unwrap_or(l).trim_end();
        matches!(tag, "ATOM" | "HETATM" | "MODEL" | "HEADER")
    })
}

fn looks_like_sdf(text: &str) -> bool {
    if text
        .lines()
        .any(|l| l.trim_end() == "M  END" || l.trim_end() == "$$$$")
    {
        return true;
    }
    // The counts line is the fourth, and names the molfile version.
    // Match the shared V3000 reader's case-insensitive version dispatch even
    // when its record markers (including M END) are lowercase as well.
    v3000::has_version(text)
        || text
            .lines()
            .nth(3)
            .is_some_and(|l| l.contains("V2000") || l.contains("V3000"))
}

fn looks_like_xyz(text: &str) -> bool {
    let mut lines = content_lines(text);
    let Some(first) = lines.next() else {
        return false;
    };
    // Headered form: a bare atom count on its own line. No other format here
    // opens with a bare integer.
    if first.trim().parse::<usize>().is_ok() {
        return true;
    }
    // Headerless form: every line is `symbol x y z`, with extra columns
    // tolerated the way `xyz::parse` tolerates them.
    std::iter::once(first)
        .chain(lines)
        .all(is_cartesian_atom_line)
}

fn is_cartesian_atom_line(line: &str) -> bool {
    let fields: Vec<&str> = line.split_whitespace().collect();
    fields.len() >= 4
        && crate::element::atomic_number(fields[0]).is_ok()
        && fields[1..4].iter().all(|f| f.parse::<f64>().is_ok())
}

fn looks_like_zmatrix(text: &str) -> bool {
    // The first atom of a Z-matrix has no internal coordinates at all: one
    // field, an element symbol. That is what an XYZ line can never be.
    content_lines(text).next().is_some_and(|first| {
        let fields: Vec<&str> = first.split_whitespace().collect();
        fields.len() == 1 && crate::element::atomic_number(fields[0]).is_ok()
    })
}

/// Parse `text` in the named format.
///
/// `charge` and `multiplicity` are supplied by the caller for every format,
/// including the ones that can encode charge themselves. The job specification
/// is authoritative about the electronic state; a file that disagrees is a
/// mistake worth reporting, which is why [`sdf`] cross-checks its `M  CHG`
/// records against this argument rather than overriding it.
///
/// # Errors
/// Whatever the individual reader returns — [`QError::InvalidInput`] for a
/// malformed file, [`QError::Unsupported`] for a well-formed file this build
/// cannot represent.
pub fn parse(text: &str, format: Format, charge: i32, multiplicity: u32) -> Result<Molecule> {
    match format {
        Format::Xyz => xyz::parse(text, charge, multiplicity),
        Format::ZMatrix => zmatrix::parse(text, charge, multiplicity),
        Format::Pdb => pdb::parse(text, charge, multiplicity),
        Format::Sdf => sdf::parse(text, charge, multiplicity),
        Format::Mol2 => mol2::parse(text, charge, multiplicity),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One fixture per format, each in the shape a job document would carry.
    fn fixtures() -> Vec<(Format, &'static str)> {
        vec![
            (
                Format::Xyz,
                "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.76 0.59\nH 0.0 -0.76 0.59\n",
            ),
            (Format::ZMatrix, "O\nH 1 0.96\nH 1 0.96 2 104.5\n"),
            // Column-positional for the same reason as the molfile above.
            (
                Format::Pdb,
                concat!(
                    "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n",
                    "ATOM      2  H   HOH A   1       0.000   0.760   0.590  1.00  0.00           H\n",
                    "ATOM      3  H   HOH A   1       0.000  -0.760   0.590  1.00  0.00           H\n",
                ),
            ),
            // Column-positional, so this is one flat string: Rust's `\`
            // line-continuation strips the next line's leading whitespace, and
            // in a molfile that whitespace *is* the coordinate field.
            (
                Format::Sdf,
                concat!(
                    "water\n",
                    "  qemicore\n",
                    "\n",
                    "  3  2  0  0  0  0  0  0  0  0999 V2000\n",
                    "    0.0000    0.0000    0.0000 O   0  0\n",
                    "    0.0000    0.7600    0.5900 H   0  0\n",
                    "    0.0000   -0.7600    0.5900 H   0  0\n",
                    "  1  2  1  0\n",
                    "  1  3  1  0\n",
                    "M  END\n",
                ),
            ),
            (
                Format::Mol2,
                concat!(
                    "@<TRIPOS>MOLECULE\n",
                    "water\n",
                    " 3 2\n",
                    "@<TRIPOS>ATOM\n",
                    "1 O 0.0000 0.0000 0.0000 O.3\n",
                    "2 H 0.0000 0.7600 0.5900 H\n",
                    "3 H 0.0000 -0.7600 0.5900 H\n",
                ),
            ),
        ]
    }

    /// Each fixture classifies as itself, and — the part that matters — as
    /// nothing else. A classifier that matched two formats would refuse, so a
    /// test that only checked the positive would pass on a broken one.
    #[test]
    fn every_format_classifies_as_exactly_itself() {
        for (want, text) in fixtures() {
            let got = Format::classify(text)
                .unwrap_or_else(|e| panic!("{want:?} fixture did not classify: {e}"));
            assert_eq!(got, want, "fixture for {want:?} classified as {got:?}");
        }
    }

    /// Every fixture also *parses* in the format it classified as, into the
    /// same molecule.
    ///
    /// Classification and parsing are separate mechanisms — the classifier reads
    /// signatures, the parsers read content — so agreeing is a real check rather
    /// than a tautology. Every fixture is the same water, so the check is that
    /// five formats reach one molecule: three atoms, O then H then H.
    ///
    /// Coordinates are deliberately not compared. The Z-matrix reader builds its
    /// own frame from internal coordinates, so it produces the same molecule at
    /// a different orientation, and asserting positions would be asserting a
    /// convention about where the reader puts the first atom rather than
    /// anything about the formats.
    #[test]
    fn a_classified_format_is_one_the_reader_accepts() {
        for (want, text) in fixtures() {
            let mol = parse(text, want, 0, 1)
                .unwrap_or_else(|e| panic!("{want:?} fixture classified but did not parse: {e}"));
            let elements: Vec<u32> = mol.atoms.iter().map(|a| a.z).collect();
            assert_eq!(
                elements,
                vec![8, 1, 1],
                "{want:?} gave a different molecule"
            );
        }
    }

    /// **The collision this classifier exists for.**
    ///
    /// A Z-matrix line reads as a valid XYZ atom: `xyz::parse` needs four
    /// whitespace fields and ignores the rest, so `H 1 0.96 2 104.5` becomes an
    /// atom at `(1, 0.96, 2)`. A try-each-parser classifier would accept a
    /// Z-matrix as XYZ and return a *different molecule*, converged and
    /// undetectable. This pins that the two are told apart by signature.
    #[test]
    fn a_zmatrix_is_not_read_as_a_cartesian_file() {
        let zmat = "O\nH 1 0.96\nH 1 0.96 2 104.5\n";
        assert_eq!(Format::classify(zmat).expect("classifies"), Format::ZMatrix);

        // ...and the trap is real: the body of that Z-matrix does parse as XYZ.
        let body = "H 1 0.96 2 104.5\n";
        assert!(
            is_cartesian_atom_line(body.trim()),
            "the premise of this test has changed: a z-matrix line no longer \
             looks like a cartesian one, so the signature check may be redundant"
        );
    }

    /// Ambiguity is refused, and the message names the candidates.
    #[test]
    fn text_matching_two_formats_is_refused() {
        // A PDB whose fourth line carries a molfile version marker: genuinely
        // both signatures, so genuinely not this function's call to make.
        let both = "ATOM      1  O   HOH A   1       0.000   0.000   0.000\n\
                    ATOM      2  H   HOH A   1       0.000   0.760   0.590\n\
                    x\n  2  1  0  0  0  0  0  0  0  0999 V2000\n";
        let err = Format::classify(both).expect_err("two signatures must be refused");
        assert_eq!(err.code(), "INVALID_INPUT");
        let message = err.to_string();
        assert!(message.contains("Pdb"), "{message}");
        assert!(message.contains("Sdf"), "{message}");
        assert!(message.contains("mol.format"), "{message}");
    }

    /// Text matching nothing is refused, and says so.
    #[test]
    fn unrecognizable_text_is_refused() {
        for text in [
            "",
            "   \n\n",
            "this is not a molecule\n",
            "{\"json\": true}\n",
        ] {
            let err =
                Format::classify(text).expect_err("unrecognizable text must be refused: {text:?}");
            assert_eq!(err.code(), "INVALID_INPUT", "{text:?}");
            assert!(
                err.to_string().contains("no supported structure format"),
                "{text:?}"
            );
        }
    }

    /// A named format is authoritative: `from_name` never consults the text.
    ///
    /// This is what lets a caller override the classifier when it is wrong, and
    /// the reason a name is always preferable to a signature.
    #[test]
    fn a_named_format_does_not_depend_on_the_text() {
        for (name, want) in [
            ("xyz", Format::Xyz),
            ("zmat", Format::ZMatrix),
            ("PDB", Format::Pdb),
            ("mol", Format::Sdf),
            ("mol2", Format::Mol2),
        ] {
            assert_eq!(Format::from_name(name).expect(name), want);
        }
        assert_eq!(
            Format::from_name("cif").expect_err("unsupported").code(),
            "UNSUPPORTED"
        );
    }

    #[test]
    fn extensions_map_case_insensitively_and_with_or_without_a_dot() {
        assert_eq!(Format::from_extension("XYZ").expect("xyz"), Format::Xyz);
        assert_eq!(Format::from_extension(".pdb").expect("pdb"), Format::Pdb);
        assert_eq!(Format::from_extension("Mol").expect("mol"), Format::Sdf);
    }

    #[test]
    fn an_unknown_extension_is_refused_rather_than_guessed() {
        let err = Format::from_extension("cif").expect_err("must fail");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("cif"), "{err}");
    }

    /// The dispatcher must reach the right reader, not just any reader: the same
    /// text is a valid molecule in exactly one of these two formats.
    #[test]
    fn dispatch_selects_the_named_reader() {
        let zmat = "O\nH 1 0.96\nH 1 0.96 2 104.5\n";
        let mol = parse(zmat, Format::ZMatrix, 0, 1).expect("z-matrix");
        assert_eq!(mol.formula(), "H2O");
        assert!(
            parse(zmat, Format::Xyz, 0, 1).is_err(),
            "an XYZ reader must not accept a z-matrix"
        );
    }
}
