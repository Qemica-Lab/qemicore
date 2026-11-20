//! Loading verified basis files into [`BasisSet`].
//!
//! The rule this module exists to enforce: **no basis data reaches [`Shell`]
//! without its content hash checked first.** Silent basis-set corruption is the
//! worst failure available to this code — it produces a converged energy that
//! is wrong by an amount indistinguishable from a method error, on every job
//! that ran since the corruption, with no diagnostic anywhere. So verification
//! is not a flag: there is no entry point here that skips it. The unverified
//! parser lives in [`crate::format::parse_unverified`] under a name that says
//! what it is, for the one caller that legitimately needs it — a tool stamping
//! a freshly converted file.
//!
//! This **is** the energy path. [`crate::library::BasisSet::build`] resolves a
//! basis-set name to one of the vendored `.qbas` files and loads it through
//! here, so every number in every result came through [`load_str`] and had its
//! content hash checked first. The inline table in [`crate::library`] is no
//! longer a source: it is retained as the second, independent transcription
//! that the tests below check the vendored file against.

use std::path::Path;

use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

use crate::format::{self, BasisFile};
use crate::library::BasisSet;
use crate::shell::Shell;

/// Path of the vendored STO-3G file, relative to the workspace root.
///
/// Quoted in error messages so a failure names the file a human must look at.
pub const STO3G_PATH: &str = "data/basis/sto-3g.qbas";

/// The vendored STO-3G file, compiled in.
///
/// Embedded rather than read at runtime because a basis set is not
/// configuration: a binary that finds no `data/` directory must still be able
/// to reproduce a published number, and a `data/` directory that has drifted
/// from the binary must not be able to change one silently. `include_str!` also
/// means editing the file triggers a rebuild, so the tests below cannot go
/// stale against it.
pub const STO3G_TEXT: &str = include_str!("../../../data/basis/sto-3g.qbas");

/// Parse and verify basis-file text.
///
/// `source` names the origin in error messages; pass the path when there is
/// one.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a malformed file or a content-hash
/// mismatch, and [`QError::Unsupported`] for an unreadable format version.
pub fn load_str(source: &str, text: &str) -> Result<BasisFile> {
    let file = format::parse_unverified(source, text)?;
    file.verify(source)?;
    Ok(file)
}

/// Read, parse and verify a basis file from disk.
///
/// # Errors
/// Returns [`QError::Io`] if the file cannot be read, plus everything
/// [`load_str`] returns.
pub fn load_path(path: &Path) -> Result<BasisFile> {
    let source = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| QError::io(&source, &e))?;
    load_str(&source, &text)
}

/// The compiled-in STO-3G basis file, hash-verified.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the vendored file fails verification,
/// which means the repository is corrupt.
pub fn builtin_sto3g() -> Result<BasisFile> {
    load_str(STO3G_PATH, STO3G_TEXT)
}

impl BasisFile {
    /// Apply this basis to a molecule.
    ///
    /// Shells come out in atom order, and within an atom in the order the file
    /// lists them — the same convention [`BasisSet::build`] uses, and the one
    /// [`crate::ordering`] documents. Changing either would silently reindex
    /// every matrix downstream.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] if the file does not cover an element of
    /// `mol` — never a substitution, never a skipped atom — and
    /// [`QError::InvalidInput`] if a shell is degenerate (see [`Shell::new`]).
    pub fn instantiate(&self, mol: &Molecule) -> Result<BasisSet> {
        let mut shells = Vec::new();
        for (atom_index, atom) in mol.atoms.iter().enumerate() {
            let block = self.element(atom.z).ok_or_else(|| QError::Unsupported {
                what: format!("element Z = {} in basis {:?}", atom.z, self.name),
                hint: Some(format!(
                    "the file covers Z = {:?}; extend it from the upstream source \
                     rather than substituting a nearby element",
                    self.covered_elements()
                )),
            })?;
            self.append_shells(block, atom_index, atom.position, &mut shells)?;
        }
        Ok(BasisSet {
            shells,
            name: self.name.clone(),
        })
    }

    /// Append one atom's shells from `block`, in file order, under this file's
    /// harmonic convention.
    ///
    /// The one place a `.qbas` shell becomes a [`Shell`], shared by
    /// [`Self::instantiate`] and the library's multi-file families so the two
    /// cannot disagree about which constructor a convention selects.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] if a shell is degenerate (see [`Shell::new`]).
    pub(crate) fn append_shells(
        &self,
        block: &crate::format::ElementBlock,
        atom_index: usize,
        position: qemicore_mol::Point,
        shells: &mut Vec<Shell>,
    ) -> Result<()> {
        // The file's declared convention decides, and nothing else can: the
        // exponents and coefficients are identical either way, which is exactly
        // why running the wrong one is invisible in the data.
        let build = match self.harmonic {
            crate::format::Harmonic::Spherical => Shell::new_pure,
            crate::format::Harmonic::Cartesian => Shell::new,
        };
        for spec in &block.shells {
            shells.push(build(
                spec.l,
                spec.exponents.clone(),
                &spec.coefficients,
                position,
                atom_index,
            )?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// Every element **both** transcriptions cover, on one molecule, at
    /// distinct positions. 55 electrons, hence the doublet.
    ///
    /// H-Ne rather than H-Ar: the vendored file reaches argon, the inline
    /// cross-check does not, and this molecule exists to compare them.
    fn every_element() -> Molecule {
        let atoms = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"]
            .iter()
            .enumerate()
            .map(|(i, s)| {
                Atom::new(s, Point::bohr(0.0, 0.0, 3.0 * i as f64)).expect("known element")
            })
            .collect();
        Molecule::new(atoms, 0, 2).expect("doublet")
    }

    fn workspace_file() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/basis/sto-3g.qbas")
    }

    /// Largest relative difference tolerated between the two transcriptions.
    ///
    /// The inline table is a *rounded* copy of the published data, and not
    /// uniformly so: across its 69 numbers the rounding runs from nine
    /// significant figures (hydrogen's `3.425_250_91` for `3.425250914`) down
    /// to six (beryllium's `0.099_370_7` for `0.0993707456`). The measured
    /// worst case is a relative deviation of `4.59e-7`, so `1e-6` is the
    /// smallest round number that admits the rounding and nothing else.
    ///
    /// It is still four orders of magnitude tighter than any real error this
    /// test is for: a transposed exponent and coefficient, a shell in the wrong
    /// order, or one element's data under another's all differ by tens of
    /// percent at least.
    const TRANSCRIPTION_TOLERANCE: f64 = 1e-6;

    /// **The two-source check.**
    ///
    /// `data/basis/sto-3g.qbas` is what the engine computes with; the inline
    /// table in [`crate::library`] is an independent transcription of the same
    /// published basis. Checking one against the other is the only thing in
    /// this crate that can catch a converter that mangled the data, because a
    /// file checked only against its own hash is self-consistent by
    /// construction.
    ///
    /// This was a *bitwise* comparison while the inline table was the source of
    /// truth and the file was transcribed from it. Re-vendoring from the Basis
    /// Set Exchange broke that, and correctly: the inline table is short a
    /// digit (see [`the_inline_transcription_is_short_by_a_digit`]). So the
    /// comparison is now a tight relative tolerance, which still fails if the
    /// file dropped a digit, if `render`'s float formatting were not
    /// round-tripping, if an exponent and a coefficient were transposed, if a
    /// shell order differed, or if the 2s node's minus sign were lost.
    #[test]
    fn the_vendored_file_agrees_with_the_inline_transcription() {
        let mol = every_element();
        let inline = crate::library::sto3g_inline(&mol).expect("inline table");
        let loaded = builtin_sto3g()
            .expect("vendored file verifies")
            .instantiate(&mol)
            .expect("instantiate");

        assert_eq!(inline.n_shells(), loaded.n_shells(), "shell count");
        assert_eq!(inline.n_functions(), loaded.n_functions(), "function count");
        assert_eq!(inline.shell_offsets(), loaded.shell_offsets());
        // The molecule spans 1s through 2p on ten elements: 2 + 8*3 = 26 shells.
        assert_eq!(inline.n_shells(), 26, "guard against comparing two empties");

        let close =
            |x: f64, y: f64| (x - y).abs() <= TRANSCRIPTION_TOLERANCE * x.abs().max(y.abs());
        for (i, (a, b)) in inline.shells.iter().zip(&loaded.shells).enumerate() {
            assert_eq!(a.l, b.l, "shell {i}: angular momentum");
            assert_eq!(a.atom, b.atom, "shell {i}: atom index");
            assert_eq!(a.center, b.center, "shell {i}: centre");
            assert_eq!(a.n_primitives(), b.n_primitives(), "shell {i}: primitives");
            for (p, (x, y)) in a.exponents.iter().zip(&b.exponents).enumerate() {
                assert!(close(*x, *y), "shell {i} exponent {p}: {x} vs {y}");
            }
            for (p, (x, y)) in a.coefficients.iter().zip(&b.coefficients).enumerate() {
                // Sign as well as magnitude: the 2s node's minus sign is the one
                // thing a relative tolerance on `abs` would let through.
                assert!(
                    x.is_sign_negative() == y.is_sign_negative(),
                    "shell {i} coefficient {p}: sign differs, {x} vs {y}"
                );
                assert!(close(*x, *y), "shell {i} coefficient {p}: {x} vs {y}");
            }
        }
    }

    /// The finding, pinned: the two transcriptions are *not* bitwise equal.
    ///
    /// `data/basis/manifest.toml` predicted this check's outcome either way —
    /// "Re-vendoring STO-3G from BSE should reproduce the same numbers; if it
    /// does not, the discrepancy is the finding." It did not, and this is the
    /// finding: the inline table is the published STO-3G rounded to nine
    /// significant figures.
    ///
    /// Written as a test rather than a comment so that re-transcribing the
    /// inline table at full precision fails here, loudly, with a message saying
    /// what to do — instead of silently making
    /// [`the_vendored_file_agrees_with_the_inline_transcription`] a tautology
    /// against a tolerance nothing needs any more.
    #[test]
    fn the_inline_transcription_is_short_by_a_digit() {
        let hydrogen = Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H")],
            0,
            2,
        )
        .expect("hydrogen atom");
        let inline = crate::library::sto3g_inline(&hydrogen).expect("inline");
        let vendored = builtin_sto3g()
            .expect("verifies")
            .instantiate(&hydrogen)
            .expect("instantiate");

        let (a, b) = (
            inline.shells[0].exponents[0],
            vendored.shells[0].exponents[0],
        );
        assert_ne!(
            a.to_bits(),
            b.to_bits(),
            "the inline table now matches the vendored file bitwise. If the \
             inline table was re-transcribed at full precision, that is an \
             improvement: delete this test, and tighten \
             TRANSCRIPTION_TOLERANCE to a bitwise comparison"
        );
        // 3.425_250_91 against the published 3.425_250_914 — the ten-digit
        // value rounded to nine, which is the pattern across the whole table.
        assert!(
            (a - 3.425_250_91).abs() < 1e-12,
            "inline hydrogen exponent moved: {a}"
        );
        assert!(
            (b - 3.425_250_914).abs() < 1e-12,
            "vendored hydrogen exponent moved: {b}"
        );
    }

    /// The file on disk is the file compiled in, and it verifies when read
    /// through the filesystem path a user would use.
    ///
    /// Still H-Ar: STO-3G's fourth period is a second file
    /// (`sto-3g-row4.qbas`), so this one, and its hash, did not move when the
    /// family reached krypton. The family's coverage is pinned in
    /// `library::tests`.
    #[test]
    fn the_file_on_disk_loads_and_verifies() {
        let path = workspace_file();
        let from_disk = load_path(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(from_disk, builtin_sto3g().expect("embedded"));
        assert_eq!(from_disk.name, "STO-3G");
        assert_eq!(from_disk.covered_elements(), (1..=18).collect::<Vec<u32>>());
    }

    /// Negative control, and the point of the exercise: a file whose data no
    /// longer matches its recorded hash is refused rather than used.
    ///
    /// The mutation is one ulp on one exponent of one element — the smallest
    /// corruption the format can express. It changes water's energy in the
    /// twelfth decimal, which no test downstream would ever notice; the hash
    /// notices.
    #[test]
    fn corrupted_data_is_refused() {
        assert!(
            STO3G_TEXT.contains("3.42525091"),
            "fixture drift: hydrogen's leading exponent moved"
        );
        let corrupted = STO3G_TEXT.replacen("3.42525091", "3.4252509100000005", 1);
        let err = load_str(STO3G_PATH, &corrupted).expect_err("corruption must be refused");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("content hash mismatch"), "{err}");

        // ...and the corrupted text is otherwise perfectly well formed, so it
        // is the hash doing the work and not the parser.
        format::parse_unverified(STO3G_PATH, &corrupted).expect("mutant is syntactically valid");
    }

    /// The mirror image: intact data with a wrong recorded hash is also
    /// refused. Together with the test above this pins both directions, so a
    /// `verify` that compared a value to itself would fail one of them.
    #[test]
    fn a_wrong_recorded_hash_is_refused() {
        let file = builtin_sto3g().expect("verifies");
        let stamp = file.provenance.recorded_hash.clone();
        // Flip the last hex digit.
        let last = stamp.chars().next_back().expect("non-empty");
        let flipped = format!(
            "{}{}",
            &stamp[..stamp.len() - 1],
            if last == '0' { '1' } else { '0' }
        );
        let err = load_str(STO3G_PATH, &STO3G_TEXT.replacen(&stamp, &flipped, 1))
            .expect_err("a wrong stamp must be refused");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains(&stamp), "{err}");
    }

    /// The manifest is the human-facing index of `data/basis`; the files are
    /// the machine-checked truth. They drift the moment someone re-stamps a file
    /// and forgets the manifest, so every manifest hash is checked against its
    /// file's here rather than trusted.
    ///
    /// Every vendored basis, not just STO-3G: an index that is right about one
    /// entry and stale about three is worse than no index, because it reads as
    /// maintained.
    #[test]
    fn the_manifest_records_every_hash() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/basis/manifest.toml");
        let text = std::fs::read_to_string(&manifest).expect("manifest is readable");
        let files = crate::library::vendored_files();
        assert!(!files.is_empty(), "guard against checking nothing");
        for (path, contents) in files {
            let stamp = load_str(path, contents)
                .unwrap_or_else(|e| panic!("{path}: {e}"))
                .stamp()
                .expect("stamp");
            assert!(
                text.contains(&stamp),
                "data/basis/manifest.toml does not record {stamp} for {path}"
            );
        }
    }

    /// Each manifest entry's `elements` is its file's coverage, written as the
    /// refusal messages write it (`K-Ca, Ga-Kr`), and every vendored file has
    /// exactly one entry. The coverage table at the top of the manifest is
    /// prose; this pins the per-file records it summarizes.
    #[test]
    fn the_manifest_records_every_files_elements() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/basis/manifest.toml");
        let text = std::fs::read_to_string(&manifest).expect("manifest is readable");
        let value = |entry: &str, key: &str| -> Option<String> {
            entry.lines().find_map(|line| {
                let (k, v) = line.split_once('=')?;
                (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
            })
        };
        let entries: Vec<(String, String)> = text
            // Table headers only; comments mention `[[basis]]` too.
            .split("\n[[basis]]\n")
            .skip(1)
            .map(|e| {
                (
                    value(e, "file").expect("file key"),
                    value(e, "elements").expect("elements key"),
                )
            })
            .collect();
        let files = crate::library::vendored_files();
        assert_eq!(entries.len(), files.len(), "one manifest entry per file");
        for (path, contents) in files {
            let name = path.trim_start_matches("data/basis/");
            let recorded: Vec<&String> = entries
                .iter()
                .filter(|(f, _)| f == name)
                .map(|(_, e)| e)
                .collect();
            assert_eq!(recorded.len(), 1, "{name}: manifest entries");
            let covered = load_str(path, contents).expect(path).covered_elements();
            assert_eq!(
                recorded[0],
                &crate::library::show_elements(&covered),
                "{name}: manifest `elements`"
            );
        }
    }

    /// Every vendored file parses, verifies, and is what it says it is.
    ///
    /// `BasisSet::build` reaches these through a name lookup, so a file that was
    /// added to `data/basis` and named in `VENDORED` but is corrupt would only
    /// fail for whoever first asked for that basis by name. This fails in CI
    /// instead.
    #[test]
    fn every_vendored_file_verifies() {
        for (path, contents) in crate::library::vendored_files() {
            let file = load_str(path, contents).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert!(!file.elements.is_empty(), "{path}: no elements");
            assert!(!file.provenance.citation.is_empty(), "{path}: no citation");
            for block in &file.elements {
                assert!(
                    !block.shells.is_empty(),
                    "{path}: element {} has no shells",
                    block.symbol
                );
            }
        }
    }

    /// An element the file does not cover fails loudly at instantiation, not at
    /// parse: a basis file may legitimately describe elements this build cannot
    /// compute on, and the two are different questions.
    #[test]
    fn an_uncovered_element_fails_at_instantiation() {
        let mut file = builtin_sto3g().expect("verifies");
        file.elements.retain(|e| e.z != 2);
        let helium = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He")],
            0,
            1,
        )
        .expect("helium");
        let err = file.instantiate(&helium).expect_err("must refuse");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("Z = 2"), "{err}");

        // The same molecule works before the element is removed, so the test
        // cannot pass by the loader refusing everything.
        builtin_sto3g()
            .expect("verifies")
            .instantiate(&helium)
            .expect("helium is covered by the intact file");
    }

    #[test]
    fn a_missing_file_is_an_io_error() {
        let err = load_path(Path::new("data/basis/does-not-exist.qbas")).expect_err("must fail");
        assert_eq!(err.code(), "IO");
    }

    /// Water through the file path has the layout every downstream index
    /// assumes: O's 1s, 2s, 2p then one function per hydrogen.
    #[test]
    fn water_has_the_expected_layout_through_the_file() {
        let water = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.4, 1.1)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.4, 1.1)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = builtin_sto3g()
            .expect("verifies")
            .instantiate(&water)
            .expect("instantiate");
        assert_eq!(basis.name, "STO-3G");
        assert_eq!(basis.n_functions(), 7);
        assert_eq!(basis.shell_offsets(), vec![0, 1, 2, 5, 6]);
        assert_eq!(basis.shells[2].l, 1, "oxygen's third shell is p");
        assert!(
            basis.shells[1].coefficients[0] < 0.0,
            "the 2s radial node must survive the file round trip"
        );
    }

    /// Re-rendering the vendored file reproduces its recorded hash, which is
    /// what makes `render` the supported way to produce a new basis file: the
    /// text a converter writes hashes to the value it stamps.
    #[test]
    fn the_vendored_file_survives_a_render_round_trip() {
        let file = builtin_sto3g().expect("verifies");
        let rendered = format::render(&file);
        let back = load_str("rendered", &rendered).expect("rendered text verifies unchanged");
        assert_eq!(file, back);
    }
}
