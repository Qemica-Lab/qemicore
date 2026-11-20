//! `PySCF` scripts, read without running them.
//!
//! # Conventions
//!
//! A `PySCF` input is a Python program, and this reader does not execute
//! Python. It reads one deliberately narrow shape of script — the shape of
//! the examples in the package's own documentation — statement by statement,
//! and takes only **literals**:
//!
//! ```text
//! from pyscf import gto, scf
//! mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
//!             basis='cc-pvdz', charge=0, spin=0)
//! mf = scf.RHF(mol)
//! mf.kernel()
//! ```
//!
//! - **The molecule** is one `gto.M(…)` or `gto.Mole(…)` call (also written
//!   `pyscf.gto.M`, `pyscf.M`), keyword arguments only, optionally followed
//!   by `.build(…)`, by `name.atom = …` style assignments, and by
//!   `name.build(…)`. `atom` is a string of `symbol x y z` entries separated
//!   by `;` or line breaks, or a list of `[symbol, (x, y, z)]` or
//!   `[symbol, x, y, z]` entries, with an atomic number accepted for the
//!   symbol. `basis` is one string. `charge` and `spin` are integers; `spin`
//!   is `2S`, the number of unpaired electrons, so the multiplicity is
//!   `spin + 1`. `unit` starting with `B` or equal to `AU`, in any case,
//!   means bohr, as in `PySCF`; `A…` means angstrom, which is the default.
//! - **The method** is one mean-field constructor on that molecule:
//!   `scf.RHF(mol)`, `scf.UHF`, `scf.ROHF`, `scf.HF`, `dft.RKS`, `dft.UKS`,
//!   `dft.ROKS`, `dft.KS` (also under `pyscf.` and as `mol.RHF()`), with
//!   `.run()` or `.kernel()` chained or called later. For Kohn–Sham the
//!   method is the `xc` string, given as a keyword or as `mf.xc = '…'`; when
//!   the script gives none it is `lda,vwn`, the package's default. The
//!   `R`/`U`/`RO` of the class name is the spin restriction.
//! - **The task** is a single point: nothing else is recognised.
//!
//! Every other simple statement — a convergence threshold, a `print`, a
//! post-Hartree–Fock object — is listed in `unmapped`, verbatim. The
//! exceptions are imports and a statement that is only string literals: the
//! module docstring each example in the package opens with is evaluated and
//! discarded by Python, and is skipped like a comment. Until 2026-10-15 it
//! was listed, which blocked the translation of every script written in that
//! shape — found by reading such scripts beside what `PySCF` built from them
//! (`tests/pyscf_files.rs`).
//!
//! # Checked against `PySCF` itself
//!
//! `tests/pyscf_files.rs` holds six scripts in the shape of the package's
//! examples — a docstring, `gto.M` with a multi-line atom string, a
//! `gto.Mole()` built attribute by attribute in bohr, list atoms, chained
//! `.run()`, `xc` set, unset and named `b3lyp` — beside what `PySCF` 2.13.0
//! built when it ran them on 2026-10-15: each reads to `PySCF`'s atoms,
//! unit, charge, `2S`, basis name and class.
//!
//! # What is refused
//!
//! Anything that makes the job depend on running code: control flow and
//! definitions (`for`, `if`, `def`, `class`, `with`, …), an indented
//! statement, an f-string, and a value for `atom`, `basis`, `charge`, `spin`,
//! `unit` or `xc` that is not a literal — a variable, a formatted or
//! concatenated string, arithmetic. Also a per-element basis dictionary, an
//! atom entry that is not `symbol x y z` (Z-matrix entries, labelled and
//! ghost atoms), `spin=None`, and a script that defines its molecule or its
//! mean-field object more than once. A script that builds no molecule in the
//! shape above is refused as a whole.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Point};

use crate::chem::{ForeignJob, Program, Reference, Task, atom_at, cartesian_atom, molecule};
use crate::text::{self, excerpt, invalid, invalid_whole, unsupported};

const FORMAT: &str = "pyscf_input";

/// Deepest nesting of brackets a literal may have; the literal reader
/// recurses once per level.
pub const MAX_NESTING: usize = 32;

/// The exchange–correlation functional a Kohn–Sham object uses when the
/// script sets none.
pub const DEFAULT_XC: &str = "lda,vwn";

/// Longest excerpt of an unrecognised statement kept in `unmapped`.
pub const STATEMENT_EXCERPT_CHARS: usize = 120;

/// Bytes the reader may build per byte of source: tokens of a statement
/// while it is read, and atoms.
const BYTES_PER_SOURCE_BYTE: u64 = 48;

// ───────────────────────────── statements ─────────────────────────────

/// One logical line: a statement with its comments removed.
struct Statement {
    line: usize,
    indented: bool,
    text: String,
}

/// The quote that opens a string at `rest`, if one does: `'`, `"`, `'''`, `"""`.
fn opening_quote(rest: &str) -> Option<&'static str> {
    ["'''", "\"\"\"", "'", "\""]
        .into_iter()
        .find(|q| rest.starts_with(q))
}

/// Split a script into logical lines: a statement ends at a line break or a
/// `;` outside every bracket and string.
fn statements(src: &str) -> Result<Vec<Statement>> {
    let mut out = Vec::new();
    let mut current = String::new();
    let (mut line, mut start_line) = (1_usize, 1_usize);
    let mut depth = 0_usize;
    let mut at = 0;
    // Whether the cursor is still in the leading whitespace of a physical
    // line, whether that whitespace is non-empty, and what that said about
    // the statement being collected.
    let (mut line_start, mut indent_seen, mut indented) = (true, false, false);
    let mut flush = |current: &mut String, start_line: usize, indented: bool| {
        if !current.trim().is_empty() {
            out.push(Statement {
                line: start_line,
                indented,
                text: current.trim().to_owned(),
            });
        }
        current.clear();
    };
    while at < src.len() {
        let rest = &src[at..];
        let Some(c) = rest.chars().next() else { break };
        if current.is_empty() {
            if c == ' ' || c == '\t' {
                indent_seen |= line_start;
                at += 1;
                continue;
            }
            if c != '\n' && c != '#' && c != ';' {
                start_line = line;
                indented = line_start && indent_seen;
                line_start = false;
            }
        }
        if let Some(quote) = opening_quote(rest) {
            let opened = line;
            let body = &rest[quote.len()..];
            let mut end = None;
            let mut escaped = false;
            for (offset, ch) in body.char_indices() {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if body[offset..].starts_with(quote) {
                    end = Some(offset);
                    break;
                } else if ch == '\n' && quote.len() == 1 {
                    break;
                }
            }
            let Some(end) = end else {
                return Err(invalid(FORMAT, opened, "this string is never closed"));
            };
            let whole = &rest[..quote.len() + end + quote.len()];
            line += whole.bytes().filter(|b| *b == b'\n').count();
            current.push_str(whole);
            at += whole.len();
            continue;
        }
        match c {
            '#' => {
                at += rest.find('\n').unwrap_or(rest.len());
                continue;
            }
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| invalid(FORMAT, line, format!("a `{c}` closes nothing")))?;
            }
            '\\' if rest[1..].starts_with('\n') || rest[1..].starts_with("\r\n") => {
                // An explicit line continuation: the break is not a break.
                line += 1;
                current.push(' ');
                at += if rest[1..].starts_with('\n') { 2 } else { 3 };
                continue;
            }
            '\n' => {
                line += 1;
                if depth == 0 {
                    flush(&mut current, start_line, indented);
                    (line_start, indent_seen) = (true, false);
                    at += 1;
                    continue;
                }
            }
            ';' if depth == 0 => {
                flush(&mut current, start_line, indented);
                (line_start, indent_seen) = (false, false);
                at += 1;
                continue;
            }
            _ => {}
        }
        current.push(c);
        at += c.len_utf8();
    }
    if depth != 0 {
        return Err(invalid(FORMAT, start_line, "a bracket is never closed"));
    }
    flush(&mut current, start_line, indented);
    Ok(out)
}

// ───────────────────────────── tokens ─────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Name(String),
    Int(i64),
    Float(f64),
    Str(String),
    Op(char),
}

fn dynamic(line: usize, what: &str) -> qemicore_common::QError {
    unsupported(
        FORMAT,
        line,
        what,
        "the script is not executed; only literal values are read",
    )
}

/// Decode the body of a string literal.
fn unescape(body: &str, raw: bool, line: usize) -> Result<String> {
    if raw {
        return Ok(body.to_owned());
    }
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('\'') => out.push('\''),
            Some('"') => out.push('"'),
            Some('\n') => {}
            other => {
                return Err(dynamic(
                    line,
                    &format!(
                        "the string escape `\\{}`",
                        other.map(String::from).unwrap_or_default()
                    ),
                ));
            }
        }
    }
    Ok(out)
}

/// The tokens of a statement, each with the line it starts on.
fn tokens(statement: &Statement) -> Result<(Vec<Tok>, Vec<usize>)> {
    let src = statement.text.as_str();
    let (mut out, mut lines) = (Vec::new(), Vec::new());
    let (mut at, mut counted, mut line) = (0, 0, statement.line);
    while at < src.len() {
        line += src[counted..at].bytes().filter(|b| *b == b'\n').count();
        counted = at;
        let rest = &src[at..];
        let Some(c) = rest.chars().next() else { break };
        if c.is_whitespace() {
            at += c.len_utf8();
            continue;
        }
        let (tok, consumed) = if let Some(quote) = opening_quote(rest) {
            string(rest, quote, false, line)?
        } else if c.is_alphabetic() || c == '_' {
            let end = rest
                .find(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
                .unwrap_or(rest.len());
            let word = &rest[..end];
            if let Some(quote) = opening_quote(&rest[end..]) {
                // A string prefix: r'…' is read, anything else is not a literal.
                let raw = match word.to_ascii_lowercase().as_str() {
                    "r" => true,
                    "u" => false,
                    _ => {
                        return Err(dynamic(line, &format!("a `{word}`-prefixed string")));
                    }
                };
                let (tok, consumed) = string(&rest[end..], quote, raw, line)?;
                (tok, end + consumed)
            } else {
                (Tok::Name(word.to_owned()), end)
            }
        } else if c.is_ascii_digit()
            || (c == '.' && rest[1..].starts_with(|d: char| d.is_ascii_digit()))
        {
            let end = number_end(rest);
            let word = &rest[..end];
            let tok = if let Ok(int) = word.parse::<i64>() {
                Tok::Int(int)
            } else {
                Tok::Float(text::decimal(word).ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        format!("`{word}` is not a number this reader takes"),
                    )
                })?)
            };
            (tok, end)
        } else {
            (Tok::Op(c), c.len_utf8())
        };
        out.push(tok);
        lines.push(line);
        at += consumed;
    }
    Ok((out, lines))
}

/// Read one string literal at the start of `rest`; returns it and the bytes consumed.
fn string(rest: &str, quote: &str, raw: bool, line: usize) -> Result<(Tok, usize)> {
    let body = &rest[quote.len()..];
    let mut escaped = false;
    for (offset, ch) in body.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if body[offset..].starts_with(quote) {
            let tok = Tok::Str(unescape(&body[..offset], raw, line)?);
            return Ok((tok, quote.len() + offset + quote.len()));
        }
    }
    Err(invalid(FORMAT, line, "this string is never closed"))
}

/// Length of the number at the start of `rest`: digits, a point, an exponent.
fn number_end(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    let mut end = 0;
    while end < bytes.len() {
        let b = bytes[end];
        let exponent_sign =
            matches!(b, b'+' | b'-') && end > 0 && matches!(bytes[end - 1], b'e' | b'E');
        if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || exponent_sign {
            end += 1;
        } else {
            break;
        }
    }
    end
}

// ───────────────────────────── literals ─────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Py {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    None,
    /// A list or a tuple.
    Seq(Vec<Py>),
}

struct Cursor<'a> {
    toks: &'a [Tok],
    /// The line each token starts on.
    lines: &'a [usize],
    at: usize,
    /// The line of the statement, for errors about the statement as a whole.
    line: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }

    fn eat(&mut self, op: char) -> bool {
        if self.peek() == Some(&Tok::Op(op)) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn done(&self) -> bool {
        self.at >= self.toks.len()
    }

    /// The line of the token at the cursor.
    fn here(&self) -> usize {
        self.lines.get(self.at).copied().unwrap_or(self.line)
    }

    /// A literal value for `what`; anything else is the script being dynamic.
    fn literal(&mut self, what: &str, depth: usize) -> Result<Py> {
        if depth > MAX_NESTING {
            return Err(unsupported(
                FORMAT,
                self.line,
                &format!("a value for `{what}` nested this deeply"),
                &format!("literals stop at {MAX_NESTING} levels"),
            ));
        }
        let not_literal =
            |line: usize| dynamic(line, &format!("a value for `{what}` that is not a literal"));
        let Some(tok) = self.peek().cloned() else {
            return Err(not_literal(self.line));
        };
        self.at += 1;
        let value = match tok {
            Tok::Str(s) => {
                if matches!(self.peek(), Some(Tok::Str(_))) {
                    return Err(dynamic(
                        self.line,
                        &format!("adjacent string literals in `{what}`"),
                    ));
                }
                Py::Str(s)
            }
            Tok::Int(v) => Py::Int(v),
            Tok::Float(v) => Py::Float(v),
            Tok::Op('-' | '+') => {
                let negative = tok == Tok::Op('-');
                match self.literal(what, depth + 1)? {
                    Py::Int(v) if negative => {
                        Py::Int(v.checked_neg().ok_or_else(|| not_literal(self.line))?)
                    }
                    Py::Float(v) if negative => Py::Float(-v),
                    number @ (Py::Int(_) | Py::Float(_)) => number,
                    _ => return Err(not_literal(self.line)),
                }
            }
            Tok::Name(name) => match name.as_str() {
                "True" => Py::Bool(true),
                "False" => Py::Bool(false),
                "None" => Py::None,
                _ => return Err(not_literal(self.line)),
            },
            Tok::Op(open @ ('[' | '(')) => {
                let close = if open == '[' { ']' } else { ')' };
                let mut items = Vec::new();
                while !self.eat(close) {
                    items.push(self.literal(what, depth + 1)?);
                    if !self.eat(',') && self.peek() != Some(&Tok::Op(close)) {
                        return Err(not_literal(self.line));
                    }
                }
                Py::Seq(items)
            }
            Tok::Op('{') => {
                return Err(unsupported(
                    FORMAT,
                    self.line,
                    &format!("a dictionary for `{what}`"),
                    "per-element settings are not read",
                ));
            }
            Tok::Op(_) => return Err(not_literal(self.line)),
        };
        Ok(value)
    }

    /// The value of one setting: a literal, and nothing after it but `stop`.
    fn value(&mut self, what: &str, stops: &[char]) -> Result<Py> {
        let value = self.literal(what, 0)?;
        match self.peek() {
            None => Ok(value),
            Some(Tok::Op(c)) if stops.contains(c) => Ok(value),
            Some(_) => Err(dynamic(
                self.line,
                &format!("a value for `{what}` that is not a literal"),
            )),
        }
    }

    /// `(name=literal, …)` after the opening parenthesis has been eaten.
    fn keyword_arguments(&mut self) -> Result<Vec<(String, Py, usize)>> {
        let mut arguments = Vec::new();
        while !self.eat(')') {
            let (Some(Tok::Name(name)), Some(Tok::Op('='))) =
                (self.peek().cloned(), self.toks.get(self.at + 1))
            else {
                return Err(dynamic(self.line, "a positional or computed argument"));
            };
            self.at += 2;
            let line = self.here();
            arguments.push((name.clone(), self.value(&name, &[',', ')'])?, line));
            if !self.eat(',') && self.peek() != Some(&Tok::Op(')')) {
                return Err(invalid(
                    FORMAT,
                    self.line,
                    "expected `,` or `)` in an argument list",
                ));
            }
        }
        Ok(arguments)
    }

    /// A dotted name, `a.b.c`.
    fn dotted(&mut self) -> Option<Vec<String>> {
        let mut path = Vec::new();
        loop {
            let Some(Tok::Name(name)) = self.peek() else {
                return None;
            };
            path.push(name.clone());
            self.at += 1;
            if !(self.peek() == Some(&Tok::Op('.'))
                && matches!(self.toks.get(self.at + 1), Some(Tok::Name(_))))
            {
                return Some(path);
            }
            self.at += 1;
        }
    }
}

// ───────────────────────────── the script ─────────────────────────────

#[derive(Default)]
struct Script {
    molecule_name: Option<String>,
    atom: Option<(usize, Py)>,
    basis: Option<String>,
    charge: i32,
    spin: u32,
    bohr: bool,
    field_name: Option<String>,
    kohn_sham: bool,
    reference: Option<Reference>,
    xc: Option<String>,
    ran: bool,
    unmapped: Vec<String>,
}

fn setting_error(line: usize, key: &str, expected: &str) -> qemicore_common::QError {
    invalid(FORMAT, line, format!("`{key}` must be {expected}"))
}

impl Script {
    /// Apply one molecule setting; `false` when the key is not one this
    /// reader interprets.
    fn molecule_setting(&mut self, key: &str, value: Py, line: usize) -> Result<bool> {
        match key {
            "atom" => {
                if self.atom.is_some() {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        "a second `atom` setting",
                        "the molecule is defined once",
                    ));
                }
                self.atom = Some((line, value));
            }
            "basis" => {
                let Py::Str(name) = value else {
                    return Err(setting_error(line, key, "one string"));
                };
                self.basis = Some(name.trim().to_ascii_lowercase());
            }
            "charge" => {
                let Py::Int(charge) = value else {
                    return Err(setting_error(line, key, "an integer"));
                };
                self.charge =
                    i32::try_from(charge).map_err(|_| setting_error(line, key, "an integer"))?;
            }
            "spin" => {
                let Py::Int(spin) = value else {
                    return Err(setting_error(
                        line,
                        key,
                        "a non-negative integer (the number of unpaired electrons; `None` is not read)",
                    ));
                };
                self.spin = u32::try_from(spin)
                    .ok()
                    .filter(|s| *s < u32::MAX)
                    .ok_or_else(|| setting_error(line, key, "a non-negative integer"))?;
            }
            "unit" => {
                let Py::Str(unit) = value else {
                    return Err(setting_error(line, key, "a string"));
                };
                let upper = unit.trim().to_ascii_uppercase();
                if upper.starts_with('B') || upper == "AU" {
                    self.bohr = true;
                } else if upper.starts_with('A') {
                    self.bohr = false;
                } else {
                    return Err(setting_error(
                        line,
                        key,
                        "a unit of length: angstrom or bohr",
                    ));
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn molecule_settings(&mut self, arguments: Vec<(String, Py, usize)>) -> Result<()> {
        for (key, value, line) in arguments {
            if !self.molecule_setting(&key, value, line)? {
                self.unmapped
                    .push(format!("molecule setting `{key}` (line {line})"));
            }
        }
        Ok(())
    }

    /// The `.run()`, `.kernel()` and `.build(…)` calls chained on a
    /// constructor; `false` if anything else follows.
    fn chain(&mut self, cursor: &mut Cursor<'_>, molecule: bool) -> Result<bool> {
        while cursor.eat('.') {
            let Some(Tok::Name(method)) = cursor.peek().cloned() else {
                return Ok(false);
            };
            cursor.at += 1;
            if !cursor.eat('(') {
                return Ok(false);
            }
            match (method.as_str(), molecule) {
                ("build", true) => {
                    let arguments = cursor.keyword_arguments()?;
                    self.molecule_settings(arguments)?;
                }
                ("run" | "kernel" | "scf", false) => {
                    if !cursor.eat(')') {
                        return Ok(false);
                    }
                    self.ran = true;
                }
                _ => return Ok(false),
            }
        }
        Ok(cursor.done())
    }

    /// A mean-field class name: Hartree–Fock or Kohn–Sham, and its restriction.
    fn mean_field_class(name: &str) -> Option<(bool, Option<Reference>)> {
        let (prefix, kohn_sham) = match name.strip_suffix("HF") {
            Some(prefix) => (prefix, false),
            None => (name.strip_suffix("KS")?, true),
        };
        let reference = match prefix {
            "" => None,
            "R" => Some(Reference::Restricted),
            "U" => Some(Reference::Unrestricted),
            "RO" => Some(Reference::RestrictedOpen),
            _ => return None,
        };
        Some((kohn_sham, reference))
    }

    /// `target = path(…)…`: a molecule or a mean-field constructor. `false`
    /// when it is neither.
    fn constructor(
        &mut self,
        target: &str,
        cursor: &mut Cursor<'_>,
        statement: &Statement,
    ) -> Result<bool> {
        let Some(path) = cursor.dotted() else {
            return Ok(false);
        };
        if !cursor.eat('(') {
            return Ok(false);
        }
        let joined = path.join(".");
        let line = statement.line;
        if matches!(
            joined.as_str(),
            "gto.M" | "gto.Mole" | "pyscf.gto.M" | "pyscf.gto.Mole" | "pyscf.M"
        ) {
            if self.molecule_name.is_some() {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "a second molecule",
                    "one molecule per script is read",
                ));
            }
            self.molecule_name = Some(target.to_owned());
            let arguments = cursor.keyword_arguments()?;
            self.molecule_settings(arguments)?;
            if !self.chain(cursor, true)? {
                return Err(dynamic(
                    line,
                    "a call chained on the molecule other than `.build(…)`",
                ));
            }
            return Ok(true);
        }
        let Some((class, owner)) = path.split_last() else {
            return Ok(false);
        };
        let Some((kohn_sham, reference)) = Self::mean_field_class(class) else {
            return Ok(false);
        };
        let on_molecule = owner.len() == 1 && Some(&owner[0]) == self.molecule_name.as_ref();
        let from_module = matches!(
            owner.join(".").as_str(),
            "scf" | "dft" | "pyscf.scf" | "pyscf.dft"
        );
        if !(on_molecule || from_module) {
            return Ok(false);
        }
        if self.field_name.is_some() {
            return Err(unsupported(
                FORMAT,
                line,
                "a second mean-field object",
                "one calculation per script is read",
            ));
        }
        if from_module {
            // The one positional argument is the molecule.
            match (cursor.peek().cloned(), &self.molecule_name) {
                (Some(Tok::Name(argument)), Some(name)) if argument == *name => cursor.at += 1,
                _ => {
                    return Err(dynamic(
                        line,
                        "a mean-field object on something other than the molecule",
                    ));
                }
            }
            cursor.eat(',');
        }
        for (key, value, _) in cursor.keyword_arguments()? {
            match (key.as_str(), value) {
                ("xc", Py::Str(xc)) => self.xc = Some(xc.trim().to_ascii_lowercase()),
                ("xc", _) => return Err(setting_error(line, "xc", "a string")),
                _ => self
                    .unmapped
                    .push(excerpt(&statement.text, STATEMENT_EXCERPT_CHARS)),
            }
        }
        self.field_name = Some(target.to_owned());
        self.kohn_sham = kohn_sham;
        self.reference = reference;
        if !self.chain(cursor, false)? {
            self.unmapped
                .push(excerpt(&statement.text, STATEMENT_EXCERPT_CHARS));
        }
        Ok(true)
    }

    /// `name.attribute = value` on the molecule or the mean-field object.
    fn attribute(
        &mut self,
        owner: &str,
        key: &str,
        cursor: &mut Cursor<'_>,
        statement: &Statement,
    ) -> Result<bool> {
        let line = statement.line;
        if Some(owner) == self.molecule_name.as_deref() {
            if matches!(key, "atom" | "basis" | "charge" | "spin" | "unit") {
                let at = cursor.here();
                let value = cursor.value(key, &[])?;
                self.molecule_setting(key, value, at)?;
                return Ok(true);
            }
            return Ok(false);
        }
        if Some(owner) == self.field_name.as_deref() && key == "xc" {
            let Py::Str(xc) = cursor.value(key, &[])? else {
                return Err(setting_error(line, key, "a string"));
            };
            self.xc = Some(xc.trim().to_ascii_lowercase());
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether the statement was understood.
    fn statement(&mut self, statement: &Statement, toks: &[Tok], lines: &[usize]) -> Result<bool> {
        let mut cursor = Cursor {
            toks,
            lines,
            at: 0,
            line: statement.line,
        };
        let Some(path) = cursor.dotted() else {
            return Ok(false);
        };
        match (path.as_slice(), cursor.peek()) {
            // target = constructor(…)
            ([target], Some(Tok::Op('='))) if toks.get(2) != Some(&Tok::Op('=')) => {
                cursor.at += 1;
                let start = cursor.at;
                if self.constructor(target, &mut cursor, statement)? {
                    return Ok(true);
                }
                // `e = mf.kernel()`
                cursor.at = start;
                Ok(self.call(&mut cursor))
            }
            // owner.attribute = value
            ([owner, key], Some(Tok::Op('='))) if toks.get(4) != Some(&Tok::Op('=')) => {
                cursor.at += 1;
                self.attribute(owner, key, &mut cursor, statement)
            }
            // owner.method(…)
            ([_, _], Some(Tok::Op('('))) => {
                cursor.at = 0;
                self.call_or_build(&mut cursor)
            }
            _ => Ok(false),
        }
    }

    /// `mf.kernel()`, `mf.run()`, `mf.scf()` as a whole expression.
    fn call(&mut self, cursor: &mut Cursor<'_>) -> bool {
        let Some(path) = cursor.dotted() else {
            return false;
        };
        let [owner, method] = path.as_slice() else {
            return false;
        };
        let runs = Some(owner) == self.field_name.as_ref()
            && matches!(method.as_str(), "kernel" | "run" | "scf");
        if runs && cursor.eat('(') && cursor.eat(')') && cursor.done() {
            self.ran = true;
            return true;
        }
        false
    }

    fn call_or_build(&mut self, cursor: &mut Cursor<'_>) -> Result<bool> {
        let start = cursor.at;
        if self.call(cursor) {
            return Ok(true);
        }
        cursor.at = start;
        let Some(path) = cursor.dotted() else {
            return Ok(false);
        };
        if let [owner, method] = path.as_slice()
            && Some(owner) == self.molecule_name.as_ref()
            && method == "build"
            && cursor.eat('(')
        {
            let arguments = cursor.keyword_arguments()?;
            self.molecule_settings(arguments)?;
            return Ok(cursor.done());
        }
        Ok(false)
    }
}

/// Statement keywords that make a script something to run, not to read.
const DYNAMIC_KEYWORDS: [&str; 18] = [
    "for", "while", "if", "elif", "else", "def", "class", "with", "try", "except", "finally",
    "lambda", "return", "yield", "async", "await", "match", "global",
];

fn number(value: &Py) -> Option<f64> {
    match value {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a coordinate written as an integer"
        )]
        Py::Int(v) => Some(*v as f64),
        Py::Float(v) => Some(*v),
        _ => None,
    }
}

fn atoms_from_text(spec: &str, first_line: usize, bohr: bool) -> Result<Vec<Atom>> {
    let mut atoms = Vec::new();
    for (line, physical) in (first_line..).zip(spec.split('\n')) {
        for entry in physical.split(';') {
            let fields: Vec<&str> = entry
                .split([' ', '\t', ',', '\r'])
                .filter(|f| !f.is_empty())
                .collect();
            match fields.as_slice() {
                [] => {}
                [symbol, x, y, z] => {
                    atoms.push(cartesian_atom(FORMAT, line, symbol, [*x, *y, *z], bohr)?);
                }
                _ => {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("the atom entry {:?}", excerpt(entry, 40)),
                        "an atom is `symbol x y z`; Z-matrix entries are not read",
                    ));
                }
            }
        }
    }
    Ok(atoms)
}

fn atoms_from_list(items: &[Py], line: usize, bohr: bool) -> Result<Vec<Atom>> {
    let bad = || {
        invalid(
            FORMAT,
            line,
            "an `atom` list entry must be `[symbol, (x, y, z)]` or `[symbol, x, y, z]`",
        )
    };
    let mut atoms = Vec::with_capacity(items.len());
    for item in items {
        let Py::Seq(parts) = item else {
            return Err(bad());
        };
        let (symbol, coordinates) = match parts.as_slice() {
            [symbol, Py::Seq(xyz)] => (symbol, xyz.as_slice()),
            [symbol, rest @ ..] => (symbol, rest),
            [] => return Err(bad()),
        };
        let symbol = match symbol {
            Py::Str(s) => s.trim().to_owned(),
            Py::Int(z) => z.to_string(),
            _ => return Err(bad()),
        };
        let [x, y, z] = coordinates else {
            return Err(bad());
        };
        let (Some(x), Some(y), Some(z)) = (number(x), number(y), number(z)) else {
            return Err(bad());
        };
        if ![x, y, z].iter().all(|v| v.is_finite()) {
            return Err(bad());
        }
        let position = if bohr {
            Point::bohr(x, y, z)
        } else {
            Point::angstrom(x, y, z)
        };
        atoms.push(atom_at(FORMAT, line, &symbol, position)?);
    }
    Ok(atoms)
}

/// Read a `PySCF` script in the narrow literal shape the module
/// documentation states.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for an unclosed string or bracket, a setting of the wrong
/// type, a malformed `atom` entry, an unknown element, or a charge and spin
/// the electron count cannot have; without a line number for a script that
/// builds no molecule.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) with a line
/// number for everything the module documentation lists as refused, and for
/// a source above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context.
pub fn run(ctx: &Ctx, text: &str) -> Result<ForeignJob> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut script = Script::default();
    for (index, statement) in statements(text)?.iter().enumerate() {
        if index.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let (toks, lines) = tokens(statement)?;
        let first = match toks.first() {
            Some(Tok::Name(name)) => name.as_str(),
            _ => "",
        };
        if matches!(first, "import" | "from") && !statement.indented {
            continue;
        }
        // A statement that is nothing but string literals — the docstring
        // every script in the package's examples opens with — is evaluated
        // and discarded by Python, so it is a comment here.
        if !statement.indented && toks.iter().all(|t| matches!(t, Tok::Str(_))) {
            continue;
        }
        if DYNAMIC_KEYWORDS.contains(&first) {
            return Err(dynamic(statement.line, &format!("a `{first}` statement")));
        }
        if statement.indented {
            return Err(dynamic(statement.line, "an indented statement"));
        }
        if !script.statement(statement, &toks, &lines)? {
            script
                .unmapped
                .push(excerpt(&statement.text, STATEMENT_EXCERPT_CHARS));
        }
    }

    let Some((atom_line, atom)) = script.atom.take() else {
        return Err(invalid_whole(
            FORMAT,
            "the script builds no molecule this reader recognises: expected `gto.M(atom=…)` \
             or `gto.Mole()` with an `atom` setting",
        ));
    };
    let atoms = match &atom {
        Py::Str(spec) => atoms_from_text(spec, atom_line, script.bohr)?,
        Py::Seq(items) => atoms_from_list(items, atom_line, script.bohr)?,
        _ => return Err(setting_error(atom_line, "atom", "a string or a list")),
    };
    if atoms.is_empty() {
        return Err(invalid(FORMAT, atom_line, "`atom` names no atoms"));
    }
    let multiplicity = script.spin + 1;
    let molecule = molecule(FORMAT, atoms, script.charge, multiplicity)?;
    let method = script.field_name.as_ref().map(|_| {
        if script.kohn_sham {
            script.xc.clone().unwrap_or_else(|| DEFAULT_XC.to_owned())
        } else {
            "hf".to_owned()
        }
    });
    if script.field_name.is_some() && !script.ran {
        script
            .unmapped
            .push("no kernel() or run() call on the mean-field object".to_owned());
    }
    Ok(ForeignJob {
        program: Program::Pyscf,
        title: None,
        molecule,
        method,
        reference: script.reference,
        basis: script.basis,
        task: Task::SinglePoint,
        charge: script.charge,
        multiplicity,
        resources: Vec::new(),
        blocks: Vec::new(),
        unmapped: script.unmapped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(src: &str) -> Vec<(usize, bool, String)> {
        statements(src)
            .unwrap()
            .into_iter()
            .map(|s| (s.line, s.indented, s.text))
            .collect()
    }

    #[test]
    fn statements_end_outside_brackets_and_strings_only() {
        let src = "a = 1  # note\nmol = gto.M(\n    atom='H 0 0 0; H 0 0 1',  # inner\n    basis='sto-3g')\nx = '''one\ntwo'''; y = 2\n  z = 3\nlong = 1 + \\\n  2\n";
        assert_eq!(
            texts(src),
            [
                (1, false, "a = 1".to_owned()),
                (
                    2,
                    false,
                    "mol = gto.M(\n    atom='H 0 0 0; H 0 0 1',  \n    basis='sto-3g')".to_owned()
                ),
                (5, false, "x = '''one\ntwo'''".to_owned()),
                (6, false, "y = 2".to_owned()),
                (7, true, "z = 3".to_owned()),
                (8, false, "long = 1 +    2".to_owned()),
            ]
        );
        assert!(statements("a = (1,\n").is_err());
        assert!(statements("a = 1)\n").is_err());
        assert!(statements("a = 'open\n").is_err());
        assert!(statements("a = '''open\n").is_err());
        // A hash inside a string is not a comment.
        assert_eq!(texts("a = '#'")[0].2, "a = '#'");
    }

    fn toks(src: &str) -> Result<Vec<Tok>> {
        tokens(&Statement {
            line: 1,
            indented: false,
            text: src.to_owned(),
        })
        .map(|(toks, _)| toks)
    }

    #[test]
    fn tokens_know_the_line_they_start_on() {
        let statement = Statement {
            line: 4,
            indented: false,
            text: "m = gto.M(\n  atom=\'\'\'\nH 0 0 0\n\'\'\',\n  spin=0)".to_owned(),
        };
        let (toks, lines) = tokens(&statement).unwrap();
        let line_of = |wanted: &Tok| lines[toks.iter().position(|t| t == wanted).unwrap()];
        assert_eq!(line_of(&Tok::Name("m".into())), 4);
        assert_eq!(line_of(&Tok::Name("atom".into())), 5);
        assert_eq!(line_of(&Tok::Str("\nH 0 0 0\n".into())), 5);
        assert_eq!(line_of(&Tok::Name("spin".into())), 8);
    }

    #[test]
    fn tokens_separate_names_numbers_strings_and_operators() {
        assert_eq!(
            toks("mol.spin = -2e-1 + r'a\\n' \"b\\n\" 0.5 .5 7").unwrap(),
            [
                Tok::Name("mol".into()),
                Tok::Op('.'),
                Tok::Name("spin".into()),
                Tok::Op('='),
                Tok::Op('-'),
                Tok::Float(0.2),
                Tok::Op('+'),
                Tok::Str("a\\n".into()),
                Tok::Str("b\n".into()),
                Tok::Float(0.5),
                Tok::Float(0.5),
                Tok::Int(7),
            ]
        );
        assert!(toks("f'{x}'").is_err());
        assert!(toks("b'x'").is_err());
        assert!(toks("'\\x41'").is_err());
        assert!(toks("1_000").is_err());
        assert!(toks("0x10").is_err());
        assert!(toks("1e").is_err());
    }

    fn literal(src: &str) -> Result<Py> {
        let toks = toks(src)?;
        let mut cursor = Cursor {
            toks: &toks,
            lines: &[],
            at: 0,
            line: 1,
        };
        cursor.value("x", &[])
    }

    #[test]
    fn only_literals_are_values() {
        assert_eq!(literal("'a'").unwrap(), Py::Str("a".into()));
        assert_eq!(literal("-3").unwrap(), Py::Int(-3));
        assert_eq!(literal("+2.5").unwrap(), Py::Float(2.5));
        assert_eq!(literal("True").unwrap(), Py::Bool(true));
        assert_eq!(literal("None").unwrap(), Py::None);
        assert_eq!(
            literal("[['H', (0, 0, 0.5)], ('O', [1, 2, 3],),]").unwrap(),
            Py::Seq(vec![
                Py::Seq(vec![
                    Py::Str("H".into()),
                    Py::Seq(vec![Py::Int(0), Py::Int(0), Py::Float(0.5)])
                ]),
                Py::Seq(vec![
                    Py::Str("O".into()),
                    Py::Seq(vec![Py::Int(1), Py::Int(2), Py::Int(3)])
                ]),
            ])
        );
        for dynamic in [
            "geom",
            "'a' + 'b'",
            "'a' 'b'",
            "'%s' % x",
            "'{}'.format(1)",
            "1 + 2",
            "-'a'",
            "[1 2]",
            "[1,",
            "{'H': 'sto-3g'}",
            "f(1)",
            "",
        ] {
            assert!(literal(dynamic).is_err(), "{dynamic}");
        }
        let deep = format!(
            "{}1{}",
            "[".repeat(MAX_NESTING + 2),
            "]".repeat(MAX_NESTING + 2)
        );
        assert!(literal(&deep).is_err());
    }

    #[test]
    fn mean_field_classes_carry_their_restriction() {
        assert_eq!(
            Script::mean_field_class("RHF"),
            Some((false, Some(Reference::Restricted)))
        );
        assert_eq!(
            Script::mean_field_class("UKS"),
            Some((true, Some(Reference::Unrestricted)))
        );
        assert_eq!(
            Script::mean_field_class("ROHF"),
            Some((false, Some(Reference::RestrictedOpen)))
        );
        assert_eq!(Script::mean_field_class("KS"), Some((true, None)));
        assert_eq!(Script::mean_field_class("GHF"), None);
        assert_eq!(Script::mean_field_class("CCSD"), None);
    }
}
