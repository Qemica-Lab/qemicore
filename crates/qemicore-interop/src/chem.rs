//! The chemistry migration layer: other programs' input decks and output
//! logs, read into neutral structures.
//!
//! # Conventions
//!
//! A deck reader returns a [`ForeignJob`]; a log reader returns the record of
//! its own program. Four rules hold across all of them.
//!
//! **Nothing is executed and no file is opened.** Every reader is a function
//! of the text it is given. A deck that points at another file (`*xyzfile`,
//! `Geom=Check`) is refused by name, because resolving it is not a property
//! of the text.
//!
//! **Nothing that was not understood is dropped.** A keyword this layer
//! cannot place goes, verbatim, into [`ForeignJob::unmapped`]. A job is a
//! faithful translation only when that list is empty, and a caller that runs
//! a job with a non-empty list is running a different calculation from the
//! one the deck describes; the list is how it finds out. What changes the
//! *meaning of the geometry* — its units, a Z-matrix, a dummy atom — is never
//! merely listed: it is understood or the deck is refused.
//!
//! **Method and basis are the deck's own names**, lower-cased, and not
//! translated to this workspace's. The same name is not the same method
//! everywhere: `B3LYP` is built on VWN functional III in Gaussian and on
//! VWN5 in ORCA, and a neutral structure that erased the program would erase
//! that. [`ForeignJob::program`] is what a consumer resolves the name with.
//! The names are recognised from tables in this module; a token in neither
//! table is unmapped, never guessed to be one or the other.
//!
//! **Coordinates are stored in bohr**, converted where they are read, with
//! the conversion of `qemicore_common::units` (CODATA 2018). Elements are
//! those `qemicore_mol` knows, H–Rn; a deck or log with another
//! element is refused at the line that names it.
//!
//! # How far the readers were tested
//!
//! Two of these programs have since been run, once each, offline: `PySCF`
//! 2.13.0 and ORCA 6.1.1 (2026-10-15; `tests/pyscf_files.rs`,
//! `tests/orca_files.rs`). The ORCA deck reader, translation and log reader
//! were held to what ORCA printed on five small jobs. Gaussian has not been
//! run, and nothing Gaussian wrote has been read. On 2026-10-14 the deck readers
//! were compared with the programs' public manuals — the Gaussian 16 Users
//! Reference, the ORCA 6.0 manual, and for `PySCF` the package's own
//! sources — and each module records what was read and what changed:
//! comments and option syntax in [`gaussian_input`], the priority of a
//! second basis set in [`orca_input`]. [`translate`] holds what a name
//! means in each program and maps a deck onto a native job only where the
//! meaning is the same.
//!
//! The **log** readers could not be checked that way: the printed output of
//! a program has no specification, and its manual does not describe line
//! layouts. They rest on the layout of the output as the author knows it
//! and on fixtures written by hand in those layouts, not on a corpus of
//! real logs. A layout detail that differs between program versions is the
//! likeliest place for one to be wrong, and the first thing to check
//! against real files. The same holds for every deck reader in one respect:
//! no deck written by another person or program was read.

use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point, element};

use crate::text::{decimal, invalid, unsupported};

pub mod gaussian_input;
pub mod gaussian_log;
pub mod orca_input;
pub mod orca_log;
pub mod pyscf_input;
pub mod translate;

/// The program a deck or log belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Program {
    /// Gaussian (`.gjf`, `.com`, `.log`).
    Gaussian,
    /// ORCA (`.inp`, `.out`).
    Orca,
    /// A `PySCF` script (`.py`).
    Pyscf,
}

/// What a job computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// An energy at the given geometry.
    SinglePoint,
    /// An energy and its nuclear gradient.
    Gradient,
    /// A geometry optimisation.
    Optimize,
    /// Harmonic frequencies at the given geometry.
    Frequencies,
    /// An optimisation followed by frequencies at its result.
    OptimizeThenFrequencies,
}

/// The spin restriction a deck asks for explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// `R…`: restricted closed-shell.
    Restricted,
    /// `U…`: unrestricted.
    Unrestricted,
    /// `RO…`: restricted open-shell.
    RestrictedOpen,
}

/// A job definition read from another program's input deck.
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignJob {
    /// The program whose deck this was.
    pub program: Program,
    /// The deck's title, where its format has one.
    pub title: Option<String>,
    /// The structure, with the deck's charge and multiplicity.
    pub molecule: Molecule,
    /// The method as the deck names it, lower-cased; `None` when the deck
    /// names none this layer recognises.
    pub method: Option<String>,
    /// The spin restriction, when the deck states one.
    pub reference: Option<Reference>,
    /// The orbital basis as the deck names it, lower-cased.
    pub basis: Option<String>,
    /// The task. A task keyword with options this layer does not read sets
    /// the task and is also listed in [`ForeignJob::unmapped`].
    pub task: Task,
    /// Total charge; equal to `molecule.charge`.
    pub charge: i32,
    /// Spin multiplicity `2S + 1`; equal to `molecule.multiplicity`.
    pub multiplicity: u32,
    /// Resource and file directives, captured and not interpreted: Gaussian
    /// Link 0 lines (`chk`, `mem`, `nprocshared`), ORCA `%maxcore`, `%pal`
    /// and `%base`. Key lower-cased, value as written.
    pub resources: Vec<(String, String)>,
    /// ORCA `%name … end` blocks, captured verbatim: name lower-cased, body
    /// as written. Each is also listed in [`ForeignJob::unmapped`].
    pub blocks: Vec<(String, String)>,
    /// Everything in the deck that was not understood, verbatim, in deck
    /// order. Empty for a deck this layer translated completely.
    pub unmapped: Vec<String>,
}

/// Task keywords seen while reading a deck, resolved once at the end.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct TaskFlags {
    pub(crate) optimize: bool,
    pub(crate) frequencies: bool,
    pub(crate) gradient: bool,
}

impl TaskFlags {
    pub(crate) fn task(self) -> Task {
        match (self.optimize, self.frequencies, self.gradient) {
            (true, true, _) => Task::OptimizeThenFrequencies,
            (true, false, _) => Task::Optimize,
            (false, true, _) => Task::Frequencies,
            (false, false, true) => Task::Gradient,
            (false, false, false) => Task::SinglePoint,
        }
    }
}

/// Method names this layer recognises as methods, in the spellings of the
/// three programs. Recognition only: nothing here says what a name means.
const METHODS: &[&str] = &[
    "hf",
    "mp2",
    "mp3",
    "mp4",
    "ri-mp2",
    "dlpno-mp2",
    "cisd",
    "ccsd",
    "ccsd(t)",
    "dlpno-ccsd",
    "dlpno-ccsd(t)",
    "qcisd",
    "qcisd(t)",
    "lda",
    "lsda",
    "svwn",
    "svwn5",
    "blyp",
    "bp86",
    "pbe",
    "pbepbe",
    "revpbe",
    "rpbe",
    "pw91",
    "pw91pw91",
    "bpw91",
    "tpss",
    "tpsstpss",
    "scan",
    "r2scan",
    "m06l",
    "m06-l",
    "b3lyp",
    "b3lyp/g",
    "b3pw91",
    "b3p86",
    "pbe0",
    "pbe1pbe",
    "bhandhlyp",
    "bhlyp",
    "tpssh",
    "m06",
    "m062x",
    "m06-2x",
    "m06hf",
    "m06-hf",
    "cam-b3lyp",
    "wb97",
    "wb97x",
    "wb97xd",
    "wb97x-d",
    "wb97x-d3",
    "wb97x-d3bj",
    "wb97x-v",
    "wb97m-v",
    "lc-wpbe",
    "hse06",
    "hseh1pbe",
    "b97d",
    "b97-d",
    "b97d3",
    "b2plyp",
];

/// Whether `name` (lower-case) is a recognised method name.
pub(crate) fn is_method(name: &str) -> bool {
    METHODS.contains(&name)
}

/// Basis-set names that are not caught by a family pattern.
const BASES: &[&str] = &[
    "sto-3g", "sto-6g", "lanl2dz", "lanl2mb", "sdd", "sddall", "minix", "midi!", "midix", "d95",
    "d95v", "svp", "tzvp", "tzvpp", "qzvp", "qzvpp", "epr-ii", "epr-iii", "ano-rcc", "gen",
    "genecp", "cbsb7",
];

/// Pople split-valence names: `6-31G`, `6-31+G*`, `6-311++G(2d,2p)`.
fn is_pople(name: &str) -> bool {
    let Some(rest) = ["6-311", "6-31", "6-21", "4-31", "3-21"]
        .iter()
        .find_map(|stem| name.strip_prefix(stem))
    else {
        return false;
    };
    let rest = rest
        .strip_prefix("++")
        .or_else(|| rest.strip_prefix('+'))
        .unwrap_or(rest);
    let Some(polarisation) = rest.strip_prefix('g') else {
        return false;
    };
    match polarisation {
        "" | "*" | "**" => true,
        other => other
            .strip_prefix('(')
            .and_then(|inner| inner.strip_suffix(')'))
            .is_some_and(|inner| {
                !inner.is_empty()
                    && inner
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'd' | b'f' | b'p' | b','))
            }),
    }
}

/// Correlation-consistent names: `cc-pVDZ`, `aug-cc-pCVTZ`, `cc-pwCVQZ-DK`.
fn is_dunning(name: &str) -> bool {
    let rest = ["d-aug-", "aug-", "jul-", "jun-", "may-", "apr-"]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
        .unwrap_or(name);
    let Some(rest) = rest.strip_prefix("cc-p") else {
        return false;
    };
    let rest = rest
        .strip_prefix("wc")
        .or_else(|| rest.strip_prefix('c'))
        .unwrap_or(rest);
    let Some(rest) = rest.strip_prefix('v') else {
        return false;
    };
    let mut chars = rest.chars();
    matches!(chars.next(), Some('d' | 't' | 'q' | '5' | '6'))
        && matches!(chars.as_str(), "z" | "z-dk" | "z-pp" | "z-f12")
}

/// Karlsruhe names: `def2-SVP`, `ma-def2-TZVPP`, and Gaussian's `def2TZVP`.
fn is_karlsruhe(name: &str) -> bool {
    let rest = name.strip_prefix("ma-").unwrap_or(name);
    let Some(rest) = rest.strip_prefix("def2") else {
        return false;
    };
    let rest = rest.strip_prefix('-').unwrap_or(rest);
    matches!(
        rest,
        "sv(p)"
            | "svp"
            | "svpd"
            | "tzvp"
            | "tzvpp"
            | "tzvpd"
            | "tzvppd"
            | "qzvp"
            | "qzvpp"
            | "qzvpd"
            | "qzvppd"
    )
}

/// Jensen names: `pc-2`, `aug-pcseg-1`.
fn is_jensen(name: &str) -> bool {
    let rest = name.strip_prefix("aug-").unwrap_or(name);
    ["pcseg-", "pc-"]
        .iter()
        .find_map(|stem| rest.strip_prefix(stem))
        .is_some_and(|level| matches!(level, "0" | "1" | "2" | "3" | "4"))
}

/// Whether `name` (lower-case) is a recognised orbital basis-set name.
pub(crate) fn is_basis(name: &str) -> bool {
    BASES.contains(&name)
        || is_pople(name)
        || is_dunning(name)
        || is_karlsruhe(name)
        || is_jensen(name)
}

/// One Cartesian atom from `symbol x y z` fields.
///
/// `symbol` is an element symbol in any letter case or an atomic number.
/// `bohr` says which unit the three numbers are in.
pub(crate) fn cartesian_atom(
    format: &str,
    line: usize,
    symbol: &str,
    xyz: [&str; 3],
    bohr: bool,
) -> Result<Atom> {
    let mut coordinates = [0.0; 3];
    for (slot, field) in coordinates.iter_mut().zip(xyz) {
        *slot = decimal(field).ok_or_else(|| {
            invalid(
                format,
                line,
                format!("coordinate {field:?} is not a finite number"),
            )
        })?;
    }
    let [x, y, z] = coordinates;
    let position = if bohr {
        Point::bohr(x, y, z)
    } else {
        Point::angstrom(x, y, z)
    };
    atom_at(format, line, symbol, position)
}

/// An atom from a symbol or atomic number and a position already in bohr.
pub(crate) fn atom_at(format: &str, line: usize, symbol: &str, position: Point) -> Result<Atom> {
    if !symbol.is_empty() && symbol.bytes().all(|b| b.is_ascii_digit()) {
        let z = symbol
            .parse::<u32>()
            .ok()
            .filter(|z| *z > 0)
            .ok_or_else(|| invalid(format, line, format!("{symbol:?} is not an atomic number")))?;
        element::symbol(z).map_err(|e| crate::text::at_line(format, line, e))?;
        return Ok(Atom { z, position });
    }
    if !symbol.chars().all(|c| c.is_ascii_alphabetic()) || symbol.is_empty() {
        return Err(unsupported(
            format,
            line,
            &format!("the atom label {symbol:?}"),
            "an element symbol or an atomic number is read; labels, ghost and dummy atoms, \
             isotopes and per-atom options are not",
        ));
    }
    if matches!(
        symbol.to_ascii_lowercase().as_str(),
        "x" | "bq" | "tv" | "da" | "q" | "ghost"
    ) {
        return Err(unsupported(
            format,
            line,
            &format!("the dummy, ghost, point-charge or translation-vector centre {symbol:?}"),
            "only atoms are read",
        ));
    }
    Atom::new(symbol, position).map_err(|e| crate::text::at_line(format, line, e))
}

/// Build the molecule, naming the format when the electron count and the
/// multiplicity disagree.
pub(crate) fn molecule(
    format: &str,
    atoms: Vec<Atom>,
    charge: i32,
    multiplicity: u32,
) -> Result<Molecule> {
    Molecule::new(atoms, charge, multiplicity).map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: format!("{format}.{field}"),
            message,
        },
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_families_are_recognised_by_their_shape() {
        for name in [
            "sto-3g",
            "3-21g",
            "6-31g",
            "6-31g*",
            "6-31g**",
            "6-31g(d)",
            "6-31+g(d,p)",
            "6-311++g(2d,2p)",
            "6-311++g(3df,3pd)",
            "cc-pvdz",
            "aug-cc-pvtz",
            "cc-pcvqz",
            "aug-cc-pwcv5z",
            "cc-pvtz-dk",
            "d-aug-cc-pvdz",
            "jun-cc-pvtz",
            "def2-svp",
            "def2-tzvpp",
            "def2-sv(p)",
            "ma-def2-tzvp",
            "def2tzvp",
            "def2qzvpp",
            "pc-2",
            "aug-pcseg-1",
            "lanl2dz",
            "gen",
        ] {
            assert!(is_basis(name), "{name}");
            assert!(!is_method(name), "{name}");
        }
        for name in [
            "b3lyp",
            "hf",
            "opt",
            "6-31",
            "6-31g(",
            "6-31g()",
            "6-31g(x)",
            "6-31+++g",
            "cc-pvz",
            "cc-pv7z",
            "cc-pvdzz",
            "def2",
            "def2-",
            "def2/j",
            "def2-tzvp/c",
            "pc-9",
            "tightscf",
            "d3bj",
            "",
            "g",
        ] {
            assert!(!is_basis(name), "{name}");
        }
    }

    #[test]
    fn the_method_table_holds_methods_and_no_basis() {
        let mut seen = std::collections::BTreeSet::new();
        for &name in METHODS {
            assert!(seen.insert(name), "{name} is listed twice");
            assert_eq!(name, name.to_ascii_lowercase());
            assert!(!is_basis(name), "{name}");
        }
        for &name in BASES {
            assert!(seen.insert(name), "{name} is in both tables");
        }
    }

    #[test]
    fn tasks_resolve_from_the_keywords_seen() {
        let flags = |optimize, frequencies, gradient| TaskFlags {
            optimize,
            frequencies,
            gradient,
        };
        assert_eq!(flags(false, false, false).task(), Task::SinglePoint);
        assert_eq!(flags(false, false, true).task(), Task::Gradient);
        assert_eq!(flags(true, false, true).task(), Task::Optimize);
        assert_eq!(flags(false, true, false).task(), Task::Frequencies);
        assert_eq!(
            flags(true, true, false).task(),
            Task::OptimizeThenFrequencies
        );
    }

    #[test]
    fn atoms_read_by_symbol_or_number_and_in_either_unit() {
        let angstrom = cartesian_atom("x", 1, "o", ["0.0", "0.0", "1.0"], false).unwrap();
        assert_eq!(angstrom.z, 8);
        // 1 angstrom is 1/0.529177210903 bohr (CODATA 2018).
        assert!((angstrom.position.z - 1.0 / 0.529_177_210_903).abs() < 1e-12);
        let bohr = cartesian_atom("x", 1, "8", ["0.0", "0.0", "1.0"], true).unwrap();
        assert_eq!(bohr.z, 8);
        assert_eq!(bohr.position.z.to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            cartesian_atom("x", 1, "FE", ["0", "0", "0"], true)
                .unwrap()
                .z,
            26
        );
        for bad in ["C1", "H(Iso=2)", "X", "Bq", "Tv", "Xx", "0", "99", "", "O:"] {
            assert!(
                cartesian_atom("x", 4, bad, ["0", "0", "0"], true).is_err(),
                "{bad}"
            );
        }
        assert!(cartesian_atom("x", 4, "H", ["0", "nan", "0"], true).is_err());
    }
}
