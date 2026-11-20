//! `seedname.win`: the system part of the Wannier90 master input, read and
//! written.
//!
//! # Syntax
//!
//! From the Wannier90 user guide, `parameters.md`, section "`seedname.win`
//! File" (see the [parent module](super) for the revision and date): "The
//! ordering of the keywords is not significant. Case is ignored (so
//! `num_bands` is the same as `Num_Bands`). Characters after !, or # are
//! treated as comments", and a keyword is set in any of three ways,
//! `num_wann 4`, `num_wann = 4`, `num_wann : 4`. Multi-line input is a block,
//! `begin name` … `end name`, as every block of the chapter is shown.
//!
//! # What is read
//!
//! | keyword | section of `parameters.md` | read as |
//! |---------|----------------------------|---------|
//! | `num_wann` | "`num_wann`": no default | a positive integer, required |
//! | `num_bands` | "`num_bands`": default `num_wann` | a positive integer, `None` when absent |
//! | `mp_grid` | "`mp_grid(3)`": no default | three positive integers, required |
//! | `unit_cell_cart` | "Cell Lattice Vectors" | an optional first line `Ang` or `Bohr` (default `Ang`), then three rows of three reals, `A1`, `A2`, `A3` |
//! | `atoms_cart` | "Ionic Positions" | an optional first line `ang` or `bohr` (default `ang`), then `symbol x y z` |
//! | `atoms_frac` | "Ionic Positions" | `symbol f1 f2 f3`, no unit line |
//! | `kpoints` | "K-points": no default | rows of three reals, fractions of the reciprocal lattice vectors; position is the k-point's number; required |
//! | `projections` | "Projection" | kept verbatim as text, not interpreted |
//!
//! Atomic symbols are kept as written and not looked up. The default of
//! `num_bands` is not applied: the record says what the file says.
//!
//! # Everything else
//!
//! Wannier90 has some hundred and fifty keywords and this module reads eight.
//! **None of the others is dropped**: each goes, with its line and its value
//! as written, into [`Win::unread`], and a block that is not one of the five
//! above goes there whole. That list is not a formality. `exclude_bands`
//! changes which bands the other files number, `spinors` and `gamma_only`
//! change what the overlaps are, and the disentanglement windows change the
//! result; a consumer that uses a record whose `unread` is not empty without
//! looking at it is running a different calculation from the file's, and the
//! list is how it finds out. [`export`] refuses such a record for the same
//! reason: writing the eight without the rest writes a different input, and
//! writing the rest back verbatim beside fields a caller may have changed
//! would assert that text this module did not understand is still right.
//!
//! # What is refused
//!
//! What the guide does not settle is refused rather than decided here: a
//! keyword or block of the eight given twice; a line that is neither
//! `keyword value` nor `begin`/`end` with one name; a keyword with no value;
//! a unit line other than `ang` or `bohr`; a row with the wrong number of
//! fields; a block still open at the end of the file. `atoms_cart` together
//! with `atoms_frac` is refused because the guide forbids it. Not checked,
//! because the sections read do not state them: that `kpoints` has as many
//! rows as `mp_grid` has points, and that `num_bands` is at least `num_wann`.

use std::fmt::Write as _;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use super::{LengthUnit, count, fields, is_one_line, misshapen, real, unwritable};
use crate::text::{self, excerpt, invalid, invalid_whole, shortest};

const FORMAT: &str = "win";

/// Bytes the reader builds per byte of source.
///
/// The densest input is a run of four-byte lines `a 1`, each of which becomes
/// an [`Unread`] of two strings and a line number, about a hundred and sixty
/// bytes with the slack of a growing vector. Verbatim blocks cost a byte per
/// byte and the numeric rows less.
const BYTES_PER_SOURCE_BYTE: u64 = 48;

/// The system part of a `.win` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Win {
    /// `num_wann`: the number of Wannier functions.
    pub num_wann: usize,
    /// `num_bands`: the number of bands in the `.mmn` file. `None` when the
    /// file does not give it, in which case the guide's default is
    /// `num_wann`.
    pub num_bands: Option<usize>,
    /// `mp_grid`: the dimensions of the k-point mesh.
    pub mp_grid: [usize; 3],
    /// `unit_cell_cart`, when the file has the block.
    pub unit_cell: Option<UnitCell>,
    /// `atoms_frac` or `atoms_cart`, when the file has one of them.
    pub atoms: Option<Atoms>,
    /// `kpoints`: each k-point as fractions of the reciprocal lattice
    /// vectors. The position in this list, from zero, is the k-point index of
    /// every other record of the set.
    pub kpoints: Vec<[f64; 3]>,
    /// The `projections` block, when the file has one: its lines exactly as
    /// written, comments included, each closed by a line feed. Not
    /// interpreted; its optional first line is a unit and belongs to it.
    pub projections: Option<String>,
    /// Every keyword and block this module does not read, in file order.
    /// **A consumer must look at this list**: see the module documentation.
    pub unread: Vec<Unread>,
}

/// The lattice vectors of the cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitCell {
    /// The unit the vectors are written in.
    pub unit: LengthUnit,
    /// `vectors[i]` is the Cartesian lattice vector `A_{i+1}`.
    pub vectors: [[f64; 3]; 3],
}

/// How the positions of an atoms block are expressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coordinates {
    /// `atoms_frac`: fractions of the lattice vectors.
    Fractional,
    /// `atoms_cart`: Cartesian, in the unit given.
    Cartesian(LengthUnit),
}

/// The ionic positions.
#[derive(Debug, Clone, PartialEq)]
pub struct Atoms {
    /// Which of the two blocks the file has, and its unit.
    pub coordinates: Coordinates,
    /// The atoms, in file order.
    pub sites: Vec<Site>,
}

/// One atom.
#[derive(Debug, Clone, PartialEq)]
pub struct Site {
    /// The atomic symbol, as written.
    pub symbol: String,
    /// The position, in the coordinates of the block.
    pub position: [f64; 3],
}

/// A keyword or block of the file that this module does not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unread {
    /// The line of the keyword, or of the `begin` of the block.
    pub line: usize,
    /// The keyword or block name, lower-cased: the format ignores case.
    pub keyword: String,
    /// For a keyword, its value as written, without the comment. For a
    /// block, its lines exactly as written, each closed by a line feed.
    pub value: String,
    /// Whether this was a `begin` … `end` block.
    pub block: bool,
}

// ───────────────────────────── syntax ─────────────────────────────

/// The text of a line before its comment.
fn code(raw: &str) -> &str {
    raw.split(['!', '#']).next().unwrap_or(raw).trim()
}

/// Whether `word` has the shape of every keyword in the guide: letters,
/// digits and underscores.
fn is_name(word: &str) -> bool {
    !word.is_empty()
        && word
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// What a line is, outside a block.
#[derive(Debug, PartialEq, Eq)]
enum Statement<'a> {
    Blank,
    Begin(&'a str),
    End(&'a str),
    Keyword(&'a str, &'a str),
}

fn statement(raw: &str, line: usize) -> Result<Statement<'_>> {
    let code = code(raw);
    if code.is_empty() {
        return Ok(Statement::Blank);
    }
    let end = code
        .find(|c: char| c.is_whitespace() || c == '=' || c == ':')
        .unwrap_or(code.len());
    let (word, rest) = code.split_at(end);
    if !is_name(word) {
        return Err(invalid(
            FORMAT,
            line,
            format!(
                "{:?} is neither `keyword value` nor the `begin` of a block",
                excerpt(code, 60)
            ),
        ));
    }
    let delimiter = word.eq_ignore_ascii_case("begin") || word.eq_ignore_ascii_case("end");
    if delimiter {
        let name = rest.trim();
        if !is_name(name) {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{}` takes the name of one block, found {:?}",
                    word.to_ascii_lowercase(),
                    excerpt(rest, 60)
                ),
            ));
        }
        return Ok(if word.eq_ignore_ascii_case("begin") {
            Statement::Begin(name)
        } else {
            Statement::End(name)
        });
    }
    let rest = rest.trim_start();
    let value = rest.strip_prefix(['=', ':']).unwrap_or(rest).trim();
    if value.is_empty() {
        return Err(invalid(
            FORMAT,
            line,
            format!("the keyword `{}` has no value", word.to_ascii_lowercase()),
        ));
    }
    Ok(Statement::Keyword(word, value))
}

/// Whether a line inside a block is a block delimiter: its first word, with
/// the comment removed, is `begin` or `end`. A verbatim block may not hold
/// such a line, which is what lets it be found again when written.
fn delimiter(raw: &str) -> Option<&str> {
    let first = code(raw).split_whitespace().next()?;
    (first.eq_ignore_ascii_case("begin") || first.eq_ignore_ascii_case("end")).then_some(first)
}

fn unit(line: usize, word: &str) -> Result<LengthUnit> {
    if word.eq_ignore_ascii_case("ang") {
        Ok(LengthUnit::Angstrom)
    } else if word.eq_ignore_ascii_case("bohr") {
        Ok(LengthUnit::Bohr)
    } else {
        Err(invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not a unit: the first line of the block may be `ang` or `bohr`",
                excerpt(word, 40)
            ),
        ))
    }
}

fn triple(line: usize, words: [&str; 3]) -> Result<[f64; 3]> {
    Ok([
        real(FORMAT, line, words[0])?,
        real(FORMAT, line, words[1])?,
        real(FORMAT, line, words[2])?,
    ])
}

// ───────────────────────────── blocks ─────────────────────────────

/// The five blocks that are read, and every other block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    UnitCell,
    AtomsFrac,
    AtomsCart,
    Kpoints,
    Projections,
    Other,
}

impl Kind {
    fn of(name: &str) -> Self {
        match name {
            "unit_cell_cart" => Self::UnitCell,
            "atoms_frac" => Self::AtomsFrac,
            "atoms_cart" => Self::AtomsCart,
            "kpoints" => Self::Kpoints,
            "projections" => Self::Projections,
            _ => Self::Other,
        }
    }
}

/// A block being read.
struct Open {
    kind: Kind,
    name: String,
    line: usize,
    /// Whether a row of the block has been read: a unit may only come first.
    started: bool,
    unit: LengthUnit,
    rows: Vec<[f64; 3]>,
    sites: Vec<Site>,
    verbatim: String,
}

impl Open {
    fn new(kind: Kind, name: String, line: usize) -> Self {
        Self {
            kind,
            name,
            line,
            started: false,
            unit: LengthUnit::Angstrom,
            rows: Vec::new(),
            sites: Vec::new(),
            verbatim: String::new(),
        }
    }

    /// Take one line of the block's body.
    fn row(&mut self, raw: &str, line: usize) -> Result<()> {
        if matches!(self.kind, Kind::Projections | Kind::Other) {
            self.verbatim.push_str(raw);
            self.verbatim.push('\n');
            return Ok(());
        }
        let code = code(raw);
        if code.is_empty() {
            return Ok(());
        }
        let first = !self.started;
        self.started = true;
        if first
            && matches!(self.kind, Kind::UnitCell | Kind::AtomsCart)
            && let Some([word]) = fields(code)
        {
            self.unit = unit(line, word)?;
            return Ok(());
        }
        if matches!(self.kind, Kind::AtomsFrac | Kind::AtomsCart) {
            let [symbol, x, y, z] =
                fields(code).ok_or_else(|| misshapen(FORMAT, line, "symbol x y z", code))?;
            self.sites.push(Site {
                symbol: symbol.to_owned(),
                position: triple(line, [x, y, z])?,
            });
            return Ok(());
        }
        let words = fields(code).ok_or_else(|| misshapen(FORMAT, line, "x y z", code))?;
        if self.kind == Kind::UnitCell && self.rows.len() == 3 {
            return Err(invalid(
                FORMAT,
                line,
                "a fourth lattice vector: `unit_cell_cart` holds three",
            ));
        }
        self.rows.push(triple(line, words)?);
        Ok(())
    }
}

/// What has been read so far.
#[derive(Default)]
struct Draft {
    num_wann: Option<usize>,
    num_bands: Option<usize>,
    mp_grid: Option<[usize; 3]>,
    unit_cell: Option<UnitCell>,
    atoms: Option<Atoms>,
    kpoints: Option<Vec<[f64; 3]>>,
    projections: Option<String>,
    unread: Vec<Unread>,
}

fn once<T>(slot: &mut Option<T>, value: T, name: &str, line: usize) -> Result<()> {
    if slot.is_some() {
        return Err(invalid(FORMAT, line, format!("`{name}` is given twice")));
    }
    *slot = Some(value);
    Ok(())
}

impl Draft {
    fn keyword(&mut self, word: &str, value: &str, line: usize) -> Result<()> {
        let name = word.to_ascii_lowercase();
        match name.as_str() {
            "num_wann" => once(
                &mut self.num_wann,
                count(FORMAT, line, value, "num_wann")?,
                &name,
                line,
            ),
            "num_bands" => once(
                &mut self.num_bands,
                count(FORMAT, line, value, "num_bands")?,
                &name,
                line,
            ),
            "mp_grid" => {
                let [a, b, c] = fields(value)
                    .ok_or_else(|| misshapen(FORMAT, line, "mp_grid n1 n2 n3", value))?;
                let grid = [
                    count(FORMAT, line, a, "mp_grid")?,
                    count(FORMAT, line, b, "mp_grid")?,
                    count(FORMAT, line, c, "mp_grid")?,
                ];
                once(&mut self.mp_grid, grid, &name, line)
            }
            _ if Kind::of(&name) != Kind::Other => Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is a block: `begin {name}` … `end {name}`"),
            )),
            _ => {
                self.unread.push(Unread {
                    line,
                    keyword: name,
                    value: value.to_owned(),
                    block: false,
                });
                Ok(())
            }
        }
    }

    /// Refuse the `begin` of a block that may not be opened here.
    fn admit_block(&self, kind: Kind, name: &str, line: usize) -> Result<()> {
        let twice = match kind {
            Kind::UnitCell => self.unit_cell.is_some(),
            Kind::Kpoints => self.kpoints.is_some(),
            Kind::Projections => self.projections.is_some(),
            Kind::AtomsFrac | Kind::AtomsCart => {
                if let Some(atoms) = &self.atoms {
                    let fractional = atoms.coordinates == Coordinates::Fractional;
                    if fractional != (kind == Kind::AtomsFrac) {
                        return Err(invalid(
                            FORMAT,
                            line,
                            "`atoms_cart` and `atoms_frac` may not both be given",
                        ));
                    }
                }
                self.atoms.is_some()
            }
            Kind::Other => false,
        };
        if twice {
            return Err(invalid(FORMAT, line, format!("`{name}` is given twice")));
        }
        if matches!(name, "num_wann" | "num_bands" | "mp_grid") {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is a keyword with a value on its line, not a block"),
            ));
        }
        Ok(())
    }

    /// Store a block at its `end`, which stands on `line`.
    fn close(&mut self, open: Open, line: usize) -> Result<()> {
        match open.kind {
            Kind::UnitCell => {
                let Ok(vectors) = <[[f64; 3]; 3]>::try_from(open.rows.as_slice()) else {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!(
                            "`unit_cell_cart` closes with {} lattice vectors, not three",
                            open.rows.len()
                        ),
                    ));
                };
                self.unit_cell = Some(UnitCell {
                    unit: open.unit,
                    vectors,
                });
            }
            Kind::AtomsFrac | Kind::AtomsCart => {
                self.atoms = Some(Atoms {
                    coordinates: if open.kind == Kind::AtomsFrac {
                        Coordinates::Fractional
                    } else {
                        Coordinates::Cartesian(open.unit)
                    },
                    sites: open.sites,
                });
            }
            Kind::Kpoints => self.kpoints = Some(open.rows),
            Kind::Projections => self.projections = Some(open.verbatim),
            Kind::Other => self.unread.push(Unread {
                line: open.line,
                keyword: open.name,
                value: open.verbatim,
                block: true,
            }),
        }
        Ok(())
    }

    fn finish(self) -> Result<Win> {
        let missing = |what: &str| {
            invalid_whole(
                FORMAT,
                format!("the file has no `{what}`, which has no default"),
            )
        };
        let num_wann = self.num_wann.ok_or_else(|| missing("num_wann"))?;
        let mp_grid = self.mp_grid.ok_or_else(|| missing("mp_grid"))?;
        let kpoints = self.kpoints.ok_or_else(|| missing("kpoints"))?;
        if kpoints.is_empty() {
            return Err(invalid_whole(FORMAT, "the `kpoints` block is empty"));
        }
        Ok(Win {
            num_wann,
            num_bands: self.num_bands,
            mp_grid,
            unit_cell: self.unit_cell,
            atoms: self.atoms,
            kpoints,
            projections: self.projections,
            unread: self.unread,
        })
    }
}

/// Read the system part of a `.win` file.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with the
/// line for a line that is neither `keyword value` nor a block delimiter, a
/// keyword without a value, one of the eight keywords and blocks given twice
/// or in the wrong form, a count that is not a positive integer, a number that
/// is not finite, a row with the wrong number of fields, a unit that is not
/// `ang` or `bohr`, a cell without exactly three vectors, both atoms blocks,
/// an `end` that closes nothing or names another block, and a block never
/// closed (at its `begin`); without a line for a file with no `num_wann`,
/// `mp_grid` or `kpoints`.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a source
/// above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) when
/// the record does not fit the budget of `ctx`, and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled).
pub fn run(ctx: &Ctx, text: &str) -> Result<Win> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut draft = Draft::default();
    let mut open: Option<Open> = None;
    for (index, raw) in text.lines().enumerate() {
        if index.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let line = index.saturating_add(1);
        let Some(mut block) = open.take() else {
            match statement(raw, line)? {
                Statement::Blank => {}
                Statement::Keyword(word, value) => draft.keyword(word, value, line)?,
                Statement::Begin(name) => {
                    let name = name.to_ascii_lowercase();
                    let kind = Kind::of(&name);
                    draft.admit_block(kind, &name, line)?;
                    open = Some(Open::new(kind, name, line));
                }
                Statement::End(name) => {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!("`end {}` closes no open block", name.to_ascii_lowercase()),
                    ));
                }
            }
            continue;
        };
        if delimiter(raw).is_none() {
            block.row(raw, line)?;
            open = Some(block);
            continue;
        }
        match statement(raw, line)? {
            Statement::End(name) if name.eq_ignore_ascii_case(&block.name) => {
                draft.close(block, line)?;
            }
            Statement::End(name) => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "`end {}` where the block `{}` opened at line {} is to be closed",
                        name.to_ascii_lowercase(),
                        block.name,
                        block.line
                    ),
                ));
            }
            _ => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "`begin` inside the block `{}` opened at line {}",
                        block.name, block.line
                    ),
                ));
            }
        }
    }
    if let Some(block) = open {
        return Err(invalid(
            FORMAT,
            block.line,
            format!("the block `{}` opened here is never closed", block.name),
        ));
    }
    draft.finish()
}

// ───────────────────────────── writer ─────────────────────────────

fn unit_word(unit: LengthUnit) -> &'static str {
    match unit {
        LengthUnit::Angstrom => "ang",
        LengthUnit::Bohr => "bohr",
    }
}

fn finite(part: &str, values: &[f64; 3]) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(unwritable(FORMAT, part, "a value is not finite"))
    }
}

fn push_triple(out: &mut String, values: &[f64; 3]) {
    let _ = writeln!(
        out,
        "{}  {}  {}",
        shortest(values[0]),
        shortest(values[1]),
        shortest(values[2])
    );
}

/// Whether `symbol` reads back as the first field of an atom's line.
fn is_symbol(symbol: &str) -> bool {
    !symbol.is_empty()
        && !symbol
            .chars()
            .any(|c| c.is_whitespace() || c == '!' || c == '#')
        && delimiter(symbol).is_none()
}

/// Check a record before it is written.
fn validate(win: &Win) -> Result<()> {
    if let Some(first) = win.unread.first() {
        return Err(unwritable(
            FORMAT,
            "unread",
            format!(
                "the record holds {} keyword(s) or block(s) this module did not read, the first \
                 `{}` from line {}; written without them it would be a different input",
                win.unread.len(),
                first.keyword,
                first.line
            ),
        ));
    }
    if win.num_wann == 0 || win.num_bands == Some(0) || win.mp_grid.contains(&0) {
        return Err(unwritable(
            FORMAT,
            "counts",
            "num_wann, num_bands and every entry of mp_grid are at least one",
        ));
    }
    if win.kpoints.is_empty() {
        return Err(unwritable(FORMAT, "kpoints", "there is no k-point"));
    }
    for kpoint in &win.kpoints {
        finite("kpoints", kpoint)?;
    }
    if let Some(cell) = &win.unit_cell {
        for vector in &cell.vectors {
            finite("unit_cell", vector)?;
        }
    }
    for site in win.atoms.iter().flat_map(|atoms| &atoms.sites) {
        finite("atoms", &site.position)?;
        if !is_symbol(&site.symbol) {
            return Err(unwritable(
                FORMAT,
                "atoms",
                format!(
                    "{:?} cannot be written as an atomic symbol",
                    excerpt(&site.symbol, 40)
                ),
            ));
        }
    }
    if let Some(body) = &win.projections {
        let closed = body.is_empty() || body.ends_with('\n');
        let lines = || body.split_terminator('\n');
        if !closed || lines().any(|line| !is_one_line(line) || delimiter(line).is_some()) {
            return Err(unwritable(
                FORMAT,
                "projections",
                "the block is whole lines, each closed by a line feed, none ending in a carriage \
                 return and none beginning with `begin` or `end`",
            ));
        }
    }
    Ok(())
}

/// Write the system part of a `.win` file.
///
/// The eight keywords and blocks are written in a fixed order, units stated
/// explicitly, every number in the shortest decimal form that reads back to
/// the same bits, and the `projections` block as it is held. [`run`] reads
/// the result back to an equal [`Win`].
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) when
/// [`Win::unread`] is not empty — the record stands for more than this writer
/// emits, see the module documentation — and when a count is zero, there is no
/// k-point, a value is not finite, an atomic symbol would not read back as one
/// field, or the `projections` text is not whole lines free of block
/// delimiters.
pub fn export(win: &Win) -> Result<String> {
    validate(win)?;
    let mut out = String::new();
    let _ = writeln!(out, "num_wann = {}", win.num_wann);
    if let Some(bands) = win.num_bands {
        let _ = writeln!(out, "num_bands = {bands}");
    }
    let [n1, n2, n3] = win.mp_grid;
    let _ = writeln!(out, "mp_grid = {n1} {n2} {n3}");
    if let Some(cell) = &win.unit_cell {
        let _ = writeln!(out, "\nbegin unit_cell_cart\n{}", unit_word(cell.unit));
        for vector in &cell.vectors {
            push_triple(&mut out, vector);
        }
        out.push_str("end unit_cell_cart\n");
    }
    if let Some(atoms) = &win.atoms {
        let name = match atoms.coordinates {
            Coordinates::Fractional => {
                out.push_str("\nbegin atoms_frac\n");
                "atoms_frac"
            }
            Coordinates::Cartesian(unit) => {
                let _ = writeln!(out, "\nbegin atoms_cart\n{}", unit_word(unit));
                "atoms_cart"
            }
        };
        for site in &atoms.sites {
            let _ = write!(out, "{}  ", site.symbol);
            push_triple(&mut out, &site.position);
        }
        let _ = writeln!(out, "end {name}");
    }
    if let Some(body) = &win.projections {
        let _ = writeln!(out, "\nbegin projections\n{body}end projections");
    }
    out.push_str("\nbegin kpoints\n");
    for kpoint in &win.kpoints {
        push_triple(&mut out, kpoint);
    }
    out.push_str("end kpoints\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keyword_is_set_in_the_three_ways_of_the_guide() {
        for spelling in [
            "num_wann 4",
            "num_wann = 4",
            "num_wann : 4",
            "num_wann=4",
            "num_wann:4",
            "  Num_Wann\t=  4   ! four",
            "NUM_WANN 4 # four",
        ] {
            let Statement::Keyword(word, value) = statement(spelling, 1).unwrap() else {
                panic!("{spelling}");
            };
            assert!(word.eq_ignore_ascii_case("num_wann"), "{spelling}");
            assert_eq!(value, "4", "{spelling}");
        }
        // Only one separator is taken: the rest is the value, and is refused
        // where it is read as a number.
        assert_eq!(
            statement("num_wann = = 4", 1).unwrap(),
            Statement::Keyword("num_wann", "= 4")
        );
    }

    #[test]
    fn lines_are_classified_or_refused() {
        assert_eq!(statement("", 1).unwrap(), Statement::Blank);
        assert_eq!(
            statement("   ! only a comment", 1).unwrap(),
            Statement::Blank
        );
        assert_eq!(statement("# another", 1).unwrap(), Statement::Blank);
        assert_eq!(
            statement("Begin Projections", 1).unwrap(),
            Statement::Begin("Projections")
        );
        assert_eq!(
            statement(" END  kpoints ! done", 1).unwrap(),
            Statement::End("kpoints")
        );
        for bad in [
            "begin",
            "begin two names",
            "end",
            "begin = kpoints",
            "num_wann",
            "num_wann =",
            "num_wann : ! 4",
            "= 4",
            "0.0 0.0 0.0",
            "dis-win 3",
        ] {
            assert!(statement(bad, 1).is_err(), "{bad}");
        }
        // A line of a projections block outside its block has the form of
        // the third way to set a keyword, and is kept as one: it reaches the
        // caller in `unread` rather than being taken for a projection.
        assert_eq!(
            statement("C:l=0", 1).unwrap(),
            Statement::Keyword("C", "l=0")
        );
    }

    #[test]
    fn delimiters_are_found_by_their_first_word_only() {
        assert_eq!(delimiter("  End projections"), Some("End"));
        assert_eq!(delimiter("begin x"), Some("begin"));
        assert_eq!(delimiter("end"), Some("end"));
        assert_eq!(delimiter("ending 1"), None);
        assert_eq!(delimiter("C:l=0 ! end"), None);
        assert_eq!(delimiter("! end projections"), None);
        assert_eq!(delimiter(""), None);
    }

    #[test]
    fn symbols_that_would_not_read_back_are_not_written() {
        for good in ["H", "Fe", "C1", "X_a"] {
            assert!(is_symbol(good), "{good}");
        }
        for bad in ["", "H e", "H!", "#", "end", "Begin", "a\tb"] {
            assert!(!is_symbol(bad), "{bad}");
        }
    }
}
