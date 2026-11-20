//! Gaussian input decks (`.gjf`, `.com`).
//!
//! # Conventions
//!
//! A deck is, in order: Link 0 lines (`%chk=…`), a route section starting
//! with `#` and ending at a blank line, a title section ending at a blank
//! line, a `charge multiplicity` line, and the molecule specification ending
//! at a blank line or the end of the file. A `!` starts a comment that runs
//! to the end of its line; a line that is only a comment is not a blank line
//! and ends no section.
//!
//! The route is split into keywords at spaces and commas outside
//! parentheses, after the blanks around each `=` are removed, so
//! `opt = (ts, calcfc)` and `B3LYP/6-31G(d)` are one keyword each.
//! `method/basis` is read by position: what precedes the slash is the
//! method and what follows it the basis, whether or not this layer knows the
//! names. A leading `R`, `U` or `RO` on a *recognised* method is read as the
//! spin restriction. Without a slash, a keyword is a method or a basis only
//! if the tables of [`crate::chem`] recognise it.
//!
//! Coordinates are Cartesian and in angstrom unless the route says
//! `Units=Bohr` or `Units=AU`. An atom is `symbol x y z`, with an atomic
//! number accepted for the symbol, or `symbol code x y z` where `code` is
//! the freeze code `0` or a negative integer; a non-zero code is listed in
//! `unmapped`.
//!
//! # What is refused
//!
//! By name, because each changes what the geometry is: a Z-matrix (a
//! first atom with no coordinates, or a line with a positive reference
//! where a freeze code would be), `Geom=Check` and `Geom=AllCheck` (the
//! structure is in a checkpoint file), a `Units` option that is not
//! understood, atom labels carrying properties or molecular-mechanics types,
//! dummy and ghost atoms and translation vectors, several charge and
//! multiplicity pairs (fragments, ONIOM layers), and a multi-step deck
//! (`--Link1--`).
//!
//! Sections after the molecule specification — a `Gen` basis, `ModRedundant`
//! coordinates, connectivity — are not read; each is listed in `unmapped` by
//! its first line.
//!
//! # Checked against the manual
//!
//! Read on 2026-10-14: the Gaussian 16 Users Reference at gaussian.com, pages
//! "Gaussian 16 Input Overview" (`/input/`, section "Syntax Rules"), "Route
//! Section" (`/route/`), "Molecule Specifications" (`/molspec/`), "Link 0
//! Commands" (`/link0/`) and the keyword `Units` (`/units/`).
//!
//! - **Comments.** "Comments begin with an exclamation point (!), which may
//!   appear anywhere on a line." An earlier version of this reader took a
//!   `!` only at the start of a line, so a comment after the route's
//!   keywords was read as keywords and one after an atom's coordinates
//!   refused the deck.
//! - **Options.** `keyword = option`, `keyword(option)`,
//!   `keyword=(a, b)`, `keyword(a, b)`, and "spaces may optionally be
//!   included before and/or after" the equals sign. An earlier version split
//!   `opt = tight` into three keywords, the first of which set the task
//!   without its option.
//! - **Separators.** "Spaces, tabs, commas, or forward slashes can be used
//!   in any combination to separate items within a line." The charge and
//!   multiplicity line and the atom lines are split at all four. In the
//!   route the slash of `method/basis` is that separator too; reading the two
//!   sides by position takes more than the manual requires, never less.
//! - **The route.** Starts at a `#` that is the first non-blank character of
//!   a line, may continue on lines that "may but need not begin with a #",
//!   and ends at a blank line. With no keywords "the calculation defaults to
//!   HF/STO-3G SP"; this reader returns no method and no basis for such a
//!   route and leaves the default to whoever resolves the job.
//! - **Atoms.** `Element-label [freeze-code] x y z`, the label an element
//!   symbol or atomic number. The manual lets a symbol carry further
//!   characters as a label (`C1`, `C2`); this reader refuses such a label
//!   by name rather than decide where a symbol ends in `Ca1`.
//! - **Units.** The documented options are `Ang`, `AU`, `Deg` and `Rad`.
//!   `Angstrom` and `Bohr` are read as the only thing they can mean.
//!
//! Not checked against the manual: the shortest-unique-abbreviation rule
//! ("all keywords and options may be shortened") is not implemented — an
//! abbreviated keyword is unmapped, never guessed — and `@filename`
//! includes are not followed: one is left where it stands and fails as
//! whatever it is not. No deck written by another person or program was
//! read.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Atom;

use crate::chem::{
    ForeignJob, Program, Reference, TaskFlags, cartesian_atom, is_basis, is_method, molecule,
};
use crate::text::{self, excerpt, invalid, invalid_whole, unsupported};

const FORMAT: &str = "gaussian_input";

/// Bytes the reader may build per byte of source: an atom line of ten bytes
/// becomes an atom of under forty.
const BYTES_PER_SOURCE_BYTE: u64 = 8;

/// Longest excerpt of an unread section kept in `unmapped`.
pub const SECTION_EXCERPT_CHARS: usize = 60;

/// Split a route into keywords at whitespace and commas outside parentheses.
fn route_keywords(route: &str, line: usize) -> Result<Vec<String>> {
    let mut keywords = Vec::new();
    let mut current = String::new();
    let mut depth = 0_usize;
    for c in route.chars() {
        match c {
            '(' => {
                depth += 1;
                current.push(c);
            }
            ')' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| invalid(FORMAT, line, "a `)` in the route closes nothing"))?;
                current.push(c);
            }
            c if depth == 0 && (c.is_whitespace() || c == ',') => {
                if !current.is_empty() {
                    keywords.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if depth != 0 {
        return Err(invalid(FORMAT, line, "a `(` in the route is never closed"));
    }
    if !current.is_empty() {
        keywords.push(current);
    }
    Ok(keywords)
}

/// Split `a/b/c` at slashes outside parentheses.
fn slash_parts(keyword: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0_i32, 0);
    for (at, c) in keyword.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '/' if depth == 0 => {
                parts.push(&keyword[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&keyword[start..]);
    parts
}

/// A method name, with the spin restriction a recognised name's prefix states.
fn method_and_reference(name: &str) -> Option<(String, Option<Reference>)> {
    if is_method(name) {
        return Some((name.to_owned(), None));
    }
    for (prefix, reference) in [
        ("ro", Reference::RestrictedOpen),
        ("r", Reference::Restricted),
        ("u", Reference::Unrestricted),
    ] {
        if let Some(rest) = name.strip_prefix(prefix)
            && is_method(rest)
        {
            return Some((rest.to_owned(), Some(reference)));
        }
    }
    None
}

/// The options of `name=value`, `name=(a,b)` or `name(a,b)`, lower-case.
fn options(keyword: &str) -> (&str, Vec<&str>) {
    let split = keyword.find(['=', '(']).unwrap_or(keyword.len());
    let (name, rest) = keyword.split_at(split);
    let rest = rest.strip_prefix('=').unwrap_or(rest);
    let rest = rest
        .strip_prefix('(')
        .and_then(|inner| inner.strip_suffix(')'))
        .unwrap_or(rest);
    let list = rest
        .split(',')
        .map(str::trim)
        .filter(|o| !o.is_empty())
        .collect();
    (name, list)
}

#[derive(Default)]
struct Route {
    method: Option<String>,
    reference: Option<Reference>,
    basis: Option<String>,
    flags: TaskFlags,
    bohr: bool,
    unmapped: Vec<String>,
}

impl Route {
    fn set_method(&mut self, name: &str, line: usize) -> Result<()> {
        if let Some(first) = &self.method {
            return Err(invalid(
                FORMAT,
                line,
                format!("the route names two methods, `{first}` and `{name}`"),
            ));
        }
        match method_and_reference(name) {
            Some((method, reference)) => {
                self.method = Some(method);
                self.reference = reference;
            }
            // Named by its position before a slash, and not in the table: kept
            // as written, with no prefix read off a name that is not known.
            None => self.method = Some(name.to_owned()),
        }
        Ok(())
    }

    fn set_basis(&mut self, name: &str, line: usize) -> Result<()> {
        if let Some(first) = &self.basis {
            return Err(invalid(
                FORMAT,
                line,
                format!("the route names two basis sets, `{first}` and `{name}`"),
            ));
        }
        self.basis = Some(name.to_owned());
        Ok(())
    }

    fn units(&mut self, written: &str, list: &[&str], line: usize) -> Result<()> {
        for option in list {
            match *option {
                "ang" | "angstrom" => self.bohr = false,
                "bohr" | "au" => self.bohr = true,
                "deg" | "rad" => self.unmapped.push(written.to_owned()),
                other => {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("the option `{other}` of `Units`"),
                        "the unit of the geometry must be understood to read it",
                    ));
                }
            }
        }
        Ok(())
    }

    fn keyword(&mut self, written: &str, line: usize) -> Result<()> {
        let lower = written.to_ascii_lowercase();
        let parts = slash_parts(&lower);
        if parts.len() > 1 {
            if parts.iter().any(|p| p.is_empty()) {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("`{written}` has an empty side of a `/`"),
                ));
            }
            self.set_method(parts[0], line)?;
            self.set_basis(parts[1], line)?;
            for fitting in &parts[2..] {
                self.unmapped
                    .push(format!("density-fitting basis `{fitting}`"));
            }
            return Ok(());
        }
        // Whole-keyword names first: `ccsd(t)` and `6-31g(d)` carry
        // parentheses that are part of the name, not options.
        if method_and_reference(&lower).is_some() {
            return self.set_method(&lower, line);
        }
        if is_basis(&lower) {
            return self.set_basis(&lower, line);
        }
        let (name, list) = options(&lower);
        let plain = list.is_empty();
        match name {
            "sp" if plain => {}
            "opt" | "freq" | "force" => {
                match name {
                    "opt" => self.flags.optimize = true,
                    "freq" => self.flags.frequencies = true,
                    _ => self.flags.gradient = true,
                }
                if !plain {
                    self.unmapped.push(written.to_owned());
                }
            }
            "units" => self.units(written, &list, line)?,
            "geom" | "geometry" => {
                if list.iter().any(|o| {
                    matches!(
                        *o,
                        "check" | "checkpoint" | "allcheck" | "allcheckpoint" | "step" | "ngeom"
                    )
                }) {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("`{written}`"),
                        "the geometry is in a checkpoint file, which is not opened",
                    ));
                }
                self.unmapped.push(written.to_owned());
            }
            _ => self.unmapped.push(written.to_owned()),
        }
        Ok(())
    }
}

/// The deck's lines with their comments removed, each with its one-based
/// number in the file.
///
/// A comment starts at an exclamation point anywhere on a line. A line that
/// holds nothing else is dropped, so that it does not read as the blank line
/// that ends a section.
fn uncommented(text: &str) -> Vec<(usize, &str)> {
    text.lines()
        .enumerate()
        .filter_map(|(index, raw)| match raw.split_once('!') {
            Some((before, _)) if before.trim().is_empty() => None,
            Some((before, _)) => Some((index + 1, before)),
            None => Some((index + 1, raw)),
        })
        .collect()
}

/// A cursor over the deck's lines that knows what a section is.
struct Deck<'a> {
    lines: Vec<(usize, &'a str)>,
    at: usize,
}

impl<'a> Deck<'a> {
    fn peek(&self) -> Option<&'a str> {
        self.lines.get(self.at).map(|(_, raw)| *raw)
    }

    /// One-based number, in the file, of the line at the cursor; past the
    /// last line, the number after it.
    fn line(&self) -> usize {
        match self.lines.get(self.at) {
            Some((number, _)) => *number,
            None => self.lines.last().map_or(1, |(number, _)| number + 1),
        }
    }

    fn skip_blank(&mut self) {
        while self.peek().is_some_and(|l| l.trim().is_empty()) {
            self.at += 1;
        }
    }

    /// The lines up to the next blank line, with their numbers; the cursor
    /// ends after that blank line.
    fn section(&mut self) -> Vec<(usize, &'a str)> {
        let mut section = Vec::new();
        while let Some((number, raw)) = self.lines.get(self.at).copied() {
            self.at += 1;
            if raw.trim().is_empty() {
                break;
            }
            section.push((number, raw));
        }
        section
    }
}

/// The separators of items within a line: "spaces, tabs, commas, or forward
/// slashes can be used in any combination".
const SEPARATORS: [char; 4] = [' ', '\t', ',', '/'];

/// A route with the blanks around each `=` removed: `opt = (ts, calcfc)` is
/// `opt=(ts, calcfc)`, one keyword.
fn close_up_equals(route: &str) -> String {
    let mut out = String::with_capacity(route.len());
    let mut after_equals = false;
    for c in route.chars() {
        if c == '=' {
            out.truncate(out.trim_end().len());
            out.push('=');
            after_equals = true;
        } else if !(after_equals && c.is_whitespace()) {
            out.push(c);
            after_equals = false;
        }
    }
    out
}

fn link1(line: usize) -> qemicore_common::QError {
    unsupported(
        FORMAT,
        line,
        "a multi-step deck (`--Link1--`)",
        "split it into one deck per step",
    )
}

fn charge_and_multiplicity(raw: &str, line: usize) -> Result<(i32, u32)> {
    let fields: Vec<&str> = raw.split(SEPARATORS).filter(|f| !f.is_empty()).collect();
    if fields.len() > 2
        && fields.len().is_multiple_of(2)
        && fields.iter().all(|f| f.parse::<i64>().is_ok())
    {
        return Err(unsupported(
            FORMAT,
            line,
            "several charge and multiplicity pairs",
            "fragment and ONIOM-layer specifications are not read",
        ));
    }
    let bad = || {
        invalid(
            FORMAT,
            line,
            format!(
                "expected `charge multiplicity`, found {:?}",
                excerpt(raw, 40)
            ),
        )
    };
    let [charge, multiplicity] = fields.as_slice() else {
        return Err(bad());
    };
    Ok((
        charge.parse::<i32>().map_err(|_| bad())?,
        multiplicity.parse::<u32>().map_err(|_| bad())?,
    ))
}

fn z_matrix(line: usize) -> qemicore_common::QError {
    unsupported(
        FORMAT,
        line,
        "a Z-matrix molecule specification",
        "only Cartesian coordinates are read; convert the geometry first",
    )
}

/// The Link 0 lines and comments before the route; the cursor ends on the
/// route's first line.
fn link0(deck: &mut Deck<'_>) -> Result<Vec<(String, String)>> {
    let mut resources = Vec::new();
    loop {
        deck.skip_blank();
        let Some(raw) = deck.peek() else {
            return Err(invalid_whole(
                FORMAT,
                "the deck has no route section (a line starting with `#`)",
            ));
        };
        let trimmed = raw.trim();
        if let Some(directive) = trimmed.strip_prefix('%') {
            let (key, value) = directive.split_once('=').unwrap_or((directive, ""));
            resources.push((key.trim().to_ascii_lowercase(), value.trim().to_owned()));
        } else if trimmed.starts_with('#') {
            return Ok(resources);
        } else {
            return Err(invalid(
                FORMAT,
                deck.line(),
                format!(
                    "expected a `%` line or the route, found {:?}",
                    excerpt(trimmed, 40)
                ),
            ));
        }
        deck.at += 1;
    }
}

/// The route section: every line up to the first blank one.
fn route(deck: &mut Deck<'_>) -> Result<Route> {
    let route_line = deck.line();
    // A continuation line may repeat the `#`; it is not a keyword.
    let joined = deck
        .section()
        .iter()
        .map(|(_, raw)| raw.trim())
        .enumerate()
        .map(|(i, l)| {
            if i == 0 {
                l
            } else {
                l.strip_prefix('#').unwrap_or(l)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let joined = close_up_equals(&joined);
    let body = joined.strip_prefix('#').unwrap_or(&joined);
    // `#P`, `#N`, `#T` set the print level when they stand alone.
    let mut chars = body.chars();
    let body = match (chars.next(), chars.next()) {
        (Some('n' | 'N' | 'p' | 'P' | 't' | 'T'), None) => "",
        (Some('n' | 'N' | 'p' | 'P' | 't' | 'T'), Some(c)) if c.is_whitespace() => &body[1..],
        _ => body,
    };
    let mut route = Route::default();
    for keyword in route_keywords(body, route_line)? {
        route.keyword(&keyword, route_line)?;
    }
    Ok(route)
}

/// The atoms of the molecule specification; freeze codes go to `unmapped`.
fn atoms(ctx: &Ctx, atom_lines: &[(usize, &str)], route: &mut Route) -> Result<Vec<Atom>> {
    let mut atoms = Vec::with_capacity(atom_lines.len());
    for (index, (line, raw)) in atom_lines.iter().enumerate() {
        if index.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let fields: Vec<&str> = raw.split(SEPARATORS).filter(|f| !f.is_empty()).collect();
        let (symbol, xyz) = match fields.as_slice() {
            [symbol, x, y, z] => (*symbol, [*x, *y, *z]),
            [symbol, code, x, y, z] => match code.parse::<i64>() {
                Ok(0) => (*symbol, [*x, *y, *z]),
                Ok(frozen) if frozen < 0 => {
                    route
                        .unmapped
                        .push(format!("freeze code {frozen} on atom {}", index + 1));
                    (*symbol, [*x, *y, *z])
                }
                _ => return Err(z_matrix(*line)),
            },
            [_] | [_, _, _] | [_, _, _, _, _, _, ..] => return Err(z_matrix(*line)),
            _ => {
                return Err(invalid(
                    FORMAT,
                    *line,
                    format!("expected `symbol x y z`, found {:?}", excerpt(raw, 40)),
                ));
            }
        };
        atoms.push(cartesian_atom(FORMAT, *line, symbol, xyz, route.bohr)?);
    }
    Ok(atoms)
}

/// Read a Gaussian input deck.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for a deck whose sections are missing or malformed: no route,
/// unbalanced parentheses in it, two methods or two basis sets, a charge and
/// multiplicity line that is not two integers, a coordinate that is not a
/// finite number, an unknown element, or a charge and multiplicity the
/// electron count cannot have.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) with a line
/// number for what the module documentation lists as refused, and for a
/// source above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context.
pub fn run(ctx: &Ctx, text: &str) -> Result<ForeignJob> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut deck = Deck {
        lines: uncommented(text),
        at: 0,
    };
    if let Some((number, _)) = deck
        .lines
        .iter()
        .find(|(_, l)| l.trim().to_ascii_lowercase().starts_with("--link1--"))
    {
        return Err(link1(*number));
    }
    let resources = link0(&mut deck)?;
    let mut route = route(&mut deck)?;

    deck.skip_blank();
    let title_section = deck.section();
    if title_section.is_empty() {
        return Err(invalid_whole(
            FORMAT,
            "the deck ends before its title section",
        ));
    }
    let title = title_section
        .iter()
        .map(|(_, raw)| raw.trim())
        .collect::<Vec<_>>()
        .join(" ");

    deck.skip_blank();
    let specification = deck.section();
    let Some(((charge_line, charge_raw), atom_lines)) = specification.split_first() else {
        return Err(invalid_whole(
            FORMAT,
            "the deck ends before its charge and multiplicity line",
        ));
    };
    let (charge, multiplicity) = charge_and_multiplicity(charge_raw, *charge_line)?;
    let atoms = atoms(ctx, atom_lines, &mut route)?;
    if atoms.is_empty() {
        return Err(invalid(
            FORMAT,
            *charge_line,
            "no atoms follow the charge and multiplicity line",
        ));
    }

    // Whatever follows the molecule specification is not read; say so.
    loop {
        deck.skip_blank();
        let section = deck.section();
        let Some((line, first)) = section.first() else {
            break;
        };
        route.unmapped.push(format!(
            "section at line {line}: {}",
            excerpt(first, SECTION_EXCERPT_CHARS)
        ));
    }

    let molecule = molecule(FORMAT, atoms, charge, multiplicity)?;
    Ok(ForeignJob {
        program: Program::Gaussian,
        title: Some(title),
        molecule,
        method: route.method,
        reference: route.reference,
        basis: route.basis,
        task: route.flags.task(),
        charge,
        multiplicity,
        resources,
        blocks: Vec::new(),
        unmapped: route.unmapped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_splits_outside_parentheses_only() {
        let keywords =
            route_keywords("B3LYP/6-31G(d,p) opt=(ts, calcfc),freq  iop(3/33=1)", 1).unwrap();
        assert_eq!(
            keywords,
            [
                "B3LYP/6-31G(d,p)",
                "opt=(ts, calcfc)",
                "freq",
                "iop(3/33=1)"
            ]
        );
        assert!(route_keywords("opt=(ts", 1).is_err());
        assert!(route_keywords("opt)", 1).is_err());
        assert_eq!(slash_parts("ccsd(t)/cc-pvtz"), ["ccsd(t)", "cc-pvtz"]);
        assert_eq!(slash_parts("iop(3/33=1)"), ["iop(3/33=1)"]);
        assert_eq!(
            slash_parts("blyp/tzvp/tzvpfit"),
            ["blyp", "tzvp", "tzvpfit"]
        );
    }

    #[test]
    fn options_read_in_all_three_spellings() {
        assert_eq!(options("opt"), ("opt", vec![]));
        assert_eq!(options("opt=tight"), ("opt", vec!["tight"]));
        assert_eq!(options("opt=(ts, calcfc)"), ("opt", vec!["ts", "calcfc"]));
        assert_eq!(options("opt(ts,calcfc)"), ("opt", vec!["ts", "calcfc"]));
        assert_eq!(
            options("scrf=(pcm,solvent=water)"),
            ("scrf", vec!["pcm", "solvent=water"])
        );
    }

    #[test]
    fn a_prefix_is_a_spin_restriction_only_on_a_known_method() {
        assert_eq!(method_and_reference("b3lyp"), Some(("b3lyp".into(), None)));
        assert_eq!(
            method_and_reference("ub3lyp"),
            Some(("b3lyp".into(), Some(Reference::Unrestricted)))
        );
        assert_eq!(
            method_and_reference("rohf"),
            Some(("hf".into(), Some(Reference::RestrictedOpen)))
        );
        assert_eq!(
            method_and_reference("rhf"),
            Some(("hf".into(), Some(Reference::Restricted)))
        );
        // Names that begin with r or u in their own right.
        assert_eq!(
            method_and_reference("revpbe"),
            Some(("revpbe".into(), None))
        );
        assert_eq!(
            method_and_reference("r2scan"),
            Some(("r2scan".into(), None))
        );
        assert_eq!(method_and_reference("rpbe"), Some(("rpbe".into(), None)));
        assert_eq!(method_and_reference("ufoo"), None);
    }
}
