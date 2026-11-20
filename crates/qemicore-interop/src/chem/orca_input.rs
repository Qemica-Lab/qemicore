//! ORCA input decks (`.inp`).
//!
//! # Conventions
//!
//! A deck is a sequence of: keyword lines starting with `!`, blocks
//! `%name … end`, and one geometry `* xyz charge multiplicity … *`. A `#`
//! starts a comment that runs to the end of the line or to a second `#`.
//! Keywords are not case-sensitive.
//!
//! Each `!` keyword is placed by the tables of [`crate::chem`]: a method, an
//! orbital basis, a task (`SP`, `Opt`, `Freq`, `EnGrad`), the unit keywords
//! `Angs` and `Bohrs`, or a spin restriction (`RHF`, `UHF`, `ROHF`, which
//! also name Hartree–Fock, and `RKS`, `UKS`, `ROKS`, which do not name a
//! method). Everything else — auxiliary basis sets, `RIJCOSX`, `D3BJ`,
//! `TightSCF` — is listed in `unmapped`. A task keyword that says more than
//! its task (`NumFreq`, `TightOpt`, `OptTS`) sets the task and is listed too.
//!
//! Coordinates are in angstrom unless a `!` line says `Bohrs`, wherever in
//! the deck that line is.
//!
//! When the keyword lines name two orbital basis sets the later one is the
//! deck's, as in ORCA, and the earlier is listed in `unmapped` as
//! superseded. Two methods are refused: ORCA resolves them in an order of
//! its own that the manual does not give.
//!
//! Blocks are captured, name and body, and listed in `unmapped`, since
//! nothing in them is applied; `%maxcore`, `%pal` and `%base` are captured as
//! resources instead. A block ends at the first `end`. A block that nests
//! another (`%basis` with `NewGTO … end`) therefore leaves a line this reader
//! cannot place, and the deck is refused there instead of being split at the
//! wrong `end`.
//!
//! # What is refused
//!
//! `*xyzfile` and `%coords` (the geometry is elsewhere, or in a form not
//! read), `* int` and `* gzmt` (internal coordinates), any atom line that is
//! not exactly `symbol x y z` (point charges, dummy and ghost atoms, per-atom
//! basis sets, fragments, isotopes), a second geometry, and `$new_job`.
//!
//! # Checked against the manual
//!
//! Read on 2026-10-14: the ORCA 6.0 manual at faccts.de, chapter 4 "General
//! Structure of the Input File".
//!
//! - **The three elements** (opening of the chapter): keyword lines that
//!   start with `!`, blocks "enclosed between an `%` sign and `end`", and
//!   coordinates with charge and multiplicity "enclosed within two `*`
//!   symbols" or in a `%coords` block. Input "is not case sensitive".
//! - **Comments**: they "start by a `#`" and run to the end of the line, and
//!   "can also be closed by a second `#`". As read here.
//! - **Keywords** (§4.2, Table 4.1): `HF`, `ENERGY` or `SP`, `OPT`,
//!   `ENGRAD`, `NUMFREQ`, `RHF`/`RKS`, `UHF`/`UKS`, `ROHF`/`ROKS`, `ANGS`
//!   and `BOHRS` are in the table with the meanings given to them here.
//! - **Two basis sets** (§4.5, "Input priority and processing order"): "if
//!   two different orbital basis sets ... are given, the latter takes
//!   priority". An earlier version of this reader refused such a deck as
//!   malformed; it now keeps the later one and lists the earlier.
//! - **Single-line commands**: `%maxcore 4000` and `%moinp "file"` appear
//!   in the manual without an `end`. `%base` is in the same chapter. `%id`
//!   was not found in the pages read and is kept as it was.
//!
//! Not checked: a block that nests another (`%basis` with `NewGTO … end`)
//! is refused here though ORCA reads it; no deck written by another person
//! or program was read.
//!
//! # Checked against ORCA itself
//!
//! On 2026-10-15 ORCA 6.1.1 ran five decks under `tests/fixtures/orca/decks`
//! (keyword lines, `%maxcore`, `%pal`, `Bohrs` and ångström geometries, an
//! open shell), and each reads to the charge, multiplicity, electron count,
//! atoms to the printed `1e-6` bohr, basis, spin treatment and task that
//! ORCA printed it ran (`tests/orca_files.rs`). The decks were written for
//! the run, not taken from a project.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::chem::{
    ForeignJob, Program, Reference, TaskFlags, cartesian_atom, is_basis, is_method, molecule,
};
use crate::text::{self, excerpt, invalid, invalid_whole, unsupported};

const FORMAT: &str = "orca_input";

/// Bytes the reader may build per byte of source: blocks are kept verbatim
/// and an atom line of ten bytes becomes an atom of under forty.
const BYTES_PER_SOURCE_BYTE: u64 = 8;

/// `%` commands that take the rest of their line and no `end`.
pub const SINGLE_LINE_COMMANDS: [&str; 4] = ["maxcore", "base", "moinp", "id"];

/// Remove `#…#` and `#…end-of-line` comments from one line.
fn strip_comments(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut inside = false;
    for c in line.chars() {
        match (c, inside) {
            ('#', _) => inside = !inside,
            (_, false) => out.push(c),
            (_, true) => {}
        }
    }
    out
}

#[derive(Default)]
struct Deck {
    method: Option<String>,
    reference: Option<Reference>,
    basis: Option<String>,
    flags: TaskFlags,
    bohr: bool,
    resources: Vec<(String, String)>,
    blocks: Vec<(String, String)>,
    unmapped: Vec<String>,
    /// Charge, multiplicity, and atoms as `(line, symbol, x, y, z)`.
    geometry: Option<(i32, u32, Vec<(usize, String, [String; 3])>)>,
}

impl Deck {
    fn set_method(&mut self, name: &str, line: usize) -> Result<()> {
        match &self.method {
            Some(first) if first != name => Err(invalid(
                FORMAT,
                line,
                format!("the deck names two methods, `{first}` and `{name}`"),
            )),
            _ => {
                self.method = Some(name.to_owned());
                Ok(())
            }
        }
    }

    fn keyword(&mut self, written: &str, line: usize) -> Result<()> {
        let lower = written.to_ascii_lowercase();
        match lower.as_str() {
            "sp" | "energy" => {}
            "opt" => self.flags.optimize = true,
            "freq" | "anfreq" => self.flags.frequencies = true,
            "engrad" => self.flags.gradient = true,
            "numfreq" => {
                self.flags.frequencies = true;
                self.unmapped.push(written.to_owned());
            }
            "tightopt" | "verytightopt" | "looseopt" | "normalopt" | "optts" | "copt"
            | "gdiis-copt" => {
                self.flags.optimize = true;
                self.unmapped.push(written.to_owned());
            }
            "angs" => self.bohr = false,
            "bohrs" => self.bohr = true,
            "rhf" | "uhf" | "rohf" => {
                self.set_method("hf", line)?;
                self.reference = Some(match lower.as_str() {
                    "rhf" => Reference::Restricted,
                    "uhf" => Reference::Unrestricted,
                    _ => Reference::RestrictedOpen,
                });
            }
            "rks" => self.reference = Some(Reference::Restricted),
            "uks" => self.reference = Some(Reference::Unrestricted),
            "roks" => self.reference = Some(Reference::RestrictedOpen),
            name if is_method(name) => self.set_method(name, line)?,
            name if is_basis(name) => {
                // "If two different orbital basis sets are given, the latter
                // takes priority." The one it replaces is not dropped unseen.
                if let Some(first) = self.basis.replace(name.to_owned())
                    && first != name
                {
                    self.unmapped
                        .push(format!("orbital basis `{first}`, superseded by `{name}`"));
                }
            }
            _ => self.unmapped.push(written.to_owned()),
        }
        Ok(())
    }

    /// A `%` line and, for a block, the lines up to its `end`. Returns the
    /// index of the next unread line.
    fn percent(&mut self, lines: &[String], at: usize) -> Result<usize> {
        let line = at + 1;
        let content = lines[at].trim().trim_start_matches('%').trim();
        let (name, rest) = content
            .split_once(char::is_whitespace)
            .unwrap_or((content, ""));
        let name = name.to_ascii_lowercase();
        if name.is_empty() {
            return Err(invalid(FORMAT, line, "a `%` with no block name"));
        }
        if name == "coords" {
            return Err(unsupported(
                FORMAT,
                line,
                "a `%coords` block",
                "the geometry is read from `* xyz … *` only",
            ));
        }
        if SINGLE_LINE_COMMANDS.contains(&name.as_str()) {
            if name == "moinp" {
                self.unmapped.push(lines[at].trim().to_owned());
            } else {
                self.resources.push((name, rest.trim().to_owned()));
            }
            return Ok(at + 1);
        }
        // The body runs to the first standalone `end`, on this line or a later one.
        let mut body: Vec<String> = Vec::new();
        let mut next = at;
        let mut current = rest.to_owned();
        loop {
            let words: Vec<&str> = current.split_whitespace().collect();
            if let Some(position) = words.iter().position(|w| w.eq_ignore_ascii_case("end")) {
                if position + 1 != words.len() {
                    return Err(unsupported(
                        FORMAT,
                        next + 1,
                        &format!("text after the `end` of `%{name}`"),
                        "a block that nests another block is not read",
                    ));
                }
                let kept = words[..position].join(" ");
                if !kept.is_empty() {
                    body.push(kept);
                }
                break;
            }
            if !current.trim().is_empty() {
                body.push(current.trim().to_owned());
            }
            next += 1;
            let Some(following) = lines.get(next) else {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("the block `%{name}` is never closed by `end`"),
                ));
            };
            current.clone_from(following);
        }
        let body = body.join("\n");
        if name == "pal" {
            self.resources.push((name, body));
        } else {
            self.unmapped.push(format!("%{name} block"));
            self.blocks.push((name, body));
        }
        Ok(next + 1)
    }

    /// A `*` geometry header and its atom lines. Returns the index of the
    /// next unread line.
    fn star(&mut self, lines: &[String], at: usize) -> Result<usize> {
        let line = at + 1;
        let header: Vec<&str> = lines[at]
            .trim()
            .trim_start_matches('*')
            .split_whitespace()
            .collect();
        let kind = header
            .first()
            .map(|k| k.to_ascii_lowercase())
            .unwrap_or_default();
        match kind.as_str() {
            "xyz" => {}
            "xyzfile" => {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "`*xyzfile`",
                    "the geometry is in another file, which is not opened",
                ));
            }
            "int" | "internal" | "gzmt" => {
                return Err(unsupported(
                    FORMAT,
                    line,
                    &format!("a geometry in internal coordinates (`* {kind}`)"),
                    "only `* xyz` is read; convert the geometry first",
                ));
            }
            _ => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "expected `* xyz charge multiplicity`, found {:?}",
                        excerpt(&lines[at], 40)
                    ),
                ));
            }
        }
        if self.geometry.is_some() {
            return Err(unsupported(
                FORMAT,
                line,
                "a second geometry",
                "one structure per deck is read",
            ));
        }
        let bad = || invalid(FORMAT, line, "expected `* xyz charge multiplicity`");
        let [_, charge, multiplicity] = header.as_slice() else {
            return Err(bad());
        };
        let charge = charge.parse::<i32>().map_err(|_| bad())?;
        let multiplicity = multiplicity.parse::<u32>().map_err(|_| bad())?;

        let mut atoms = Vec::new();
        let mut next = at + 1;
        loop {
            let Some(raw) = lines.get(next) else {
                return Err(invalid(FORMAT, line, "the geometry is never closed by `*`"));
            };
            let trimmed = raw.trim();
            next += 1;
            if trimmed == "*" {
                break;
            }
            if trimmed.is_empty() {
                continue;
            }
            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            let [symbol, x, y, z] = fields.as_slice() else {
                return Err(unsupported(
                    FORMAT,
                    next,
                    &format!("the atom line {:?}", excerpt(trimmed, 40)),
                    "an atom is `symbol x y z`; point charges, per-atom basis sets, fragments, \
                     isotopes and constraints are not read",
                ));
            };
            atoms.push((
                next,
                (*symbol).to_owned(),
                [(*x).to_owned(), (*y).to_owned(), (*z).to_owned()],
            ));
        }
        self.geometry = Some((charge, multiplicity, atoms));
        Ok(next)
    }
}

/// Read an ORCA input deck.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a line number for a line that is not a
/// keyword line, a block or a geometry, a block or geometry that is never
/// closed, two methods or two basis sets, a coordinate that is not a finite
/// number, an unknown element, or a charge and multiplicity the electron
/// count cannot have; without a line number for a deck with no geometry.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) with a line number for what the module
/// documentation lists as refused, and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the context.
pub fn run(ctx: &Ctx, text: &str) -> Result<ForeignJob> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let lines: Vec<String> = text.lines().map(strip_comments).collect();
    let mut deck = Deck::default();
    let mut at = 0;
    while at < lines.len() {
        if at.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let line = at + 1;
        let trimmed = lines[at].trim();
        if trimmed.is_empty() {
            at += 1;
        } else if let Some(keywords) = trimmed.strip_prefix('!') {
            for keyword in keywords.split_whitespace() {
                deck.keyword(keyword, line)?;
            }
            at += 1;
        } else if trimmed.starts_with('%') {
            at = deck.percent(&lines, at)?;
        } else if trimmed.starts_with('*') {
            at = deck.star(&lines, at)?;
        } else if trimmed.to_ascii_lowercase().starts_with("$new_job") {
            return Err(unsupported(
                FORMAT,
                line,
                "a multi-job deck (`$new_job`)",
                "split it into one deck per job",
            ));
        } else if trimmed.eq_ignore_ascii_case("end") {
            return Err(unsupported(
                FORMAT,
                line,
                "an `end` that closes no block",
                "a block that nests another block is not read",
            ));
        } else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "{:?} is not a `!` line, a `%` block or a `*` geometry",
                    excerpt(trimmed, 40)
                ),
            ));
        }
    }

    let Some((charge, multiplicity, raw_atoms)) = deck.geometry else {
        return Err(invalid_whole(
            FORMAT,
            "the deck has no `* xyz … *` geometry",
        ));
    };
    if raw_atoms.is_empty() {
        return Err(invalid_whole(FORMAT, "the geometry has no atoms"));
    }
    let atoms = raw_atoms
        .iter()
        .map(|(line, symbol, [x, y, z])| {
            cartesian_atom(
                FORMAT,
                *line,
                symbol,
                [x.as_str(), y.as_str(), z.as_str()],
                deck.bohr,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let molecule = molecule(FORMAT, atoms, charge, multiplicity)?;
    Ok(ForeignJob {
        program: Program::Orca,
        title: None,
        molecule,
        method: deck.method,
        reference: deck.reference,
        basis: deck.basis,
        task: deck.flags.task(),
        charge,
        multiplicity,
        resources: deck.resources,
        blocks: deck.blocks,
        unmapped: deck.unmapped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_end_at_the_line_or_at_a_second_hash() {
        assert_eq!(strip_comments("! B3LYP # the functional"), "! B3LYP ");
        assert_eq!(
            strip_comments("TolE 1e-8 #energy# TolMaxP 1e-6 #density"),
            "TolE 1e-8  TolMaxP 1e-6 "
        );
        assert_eq!(strip_comments("# whole line"), "");
        assert_eq!(strip_comments("no comment"), "no comment");
    }
}
