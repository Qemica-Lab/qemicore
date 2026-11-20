//! VASP `CHGCAR`: the structure and the charge density on the fine FFT grid.
//!
//! # Conventions
//!
//! The file is read as the VASP wiki lays it out, and only as far as the wiki
//! lays it out. Every statement below was read in the wiki's own text on
//! 2026-10-14; the page and section are named beside it.
//!
//! | block                         | read into                              | documented in                              |
//! |-------------------------------|----------------------------------------|--------------------------------------------|
//! | structure in `POSCAR` format  | `comment` … `positions_as_written`     | `POSCAR`, "Full format specification"      |
//! | `NGXF NGYF NGZF`              | `grid`                                 | `CHGCAR`, "Format"                         |
//! | `NGXF·NGYF·NGZF` real numbers | `density_times_volume`                 | `CHGCAR`, "Format"                         |
//! | augmentation occupancies      | not read: `unread_tail`                | named in `CHGCAR`, "Format"; layout absent |
//! | further data sets             | refused                                | `CHGCAR`, "Magnetic calculations"          |
//!
//! **The numbers are the density times the cell volume.** The page gives
//! `n(r) = data(r) / V_cell` with `V_cell = |a·(b×c)|` and `n(r)` in 1/Å³, and
//! as its sanity check `NELECT = Σ data / (NGXF·NGYF·NGZF)`. The values are
//! kept as written in [`Chgcar::density_times_volume`]; [`Chgcar::density`]
//! divides by the volume and [`Chgcar::electrons`] is the page's sum. (The
//! prose of the same section calls the numbers "charge times FFT-grid volume"
//! and says they "must be divided by the FFT-grid volume and the cell
//! volume"; the two displayed equations are the ones that agree with each
//! other and with the sanity check, and they are what is implemented. The
//! page states the unit as 1/Å³, not e/Å³, with `e = 1`: the numbers are the
//! same.)
//!
//! **x runs fastest.** The page gives the statement that writes the block,
//! `WRITE(IU,FORM) (((C(NX,NY,NZ),NX=1,NGXF),NY=1,NGYF),NZ=1,NGZF)`, and says
//! "the data runs fastest over NX and slowest over NZ". So the value at
//! `(ix, iy, iz)`, counted from zero, is at `ix + nx·(iy + ny·iz)`
//! ([`Chgcar::index`]), and it sits at the point
//! `ix/nx·a + iy/ny·b + iz/nz·c` of the cell.
//!
//! **How many numbers a line holds is not relied on.** The page says only
//! that the block "is written with multiple real numbers per line until all
//! `NGXF*NGYF*NGZF` values of the block are written". Numbers are read
//! across lines, separated by white space, until the declared count is met;
//! the line that completes the count may hold nothing after it.
//!
//! **The structure block** follows the `POSCAR` page: a comment line; one
//! scaling number (positive: a factor on the lattice; negative: the wanted
//! cell volume, from which the factor follows) or three positive ones (one
//! per Cartesian component); three lattice vectors, in Å once scaled; an
//! optional line of species names; a line of ions per species; an optional
//! `Selective dynamics` line; a line whose first character selects
//! Cartesian (`C`, `c`, `K`, `k`) or direct coordinates; and one position per
//! ion. The record keeps the lines as written — the scaling as given, the
//! vectors and positions unscaled, the species as the file's strings — and
//! [`Chgcar::lattice_angstrom`], [`Chgcar::cell_volume_angstrom3`] and
//! [`Chgcar::cartesian_positions_angstrom`] apply the page's rules. Species
//! names are not checked against any table of elements: the format takes its
//! species from another file and calls this line "a helpful comment".
//!
//! # What is not read
//!
//! - **Augmentation occupancies.** The wiki names the block and its place
//!   after the density (`CHGCAR`, "Format"; also `PARCHG`, `TAUCAR`, `POT`,
//!   `LMAXMIX`) and nowhere gives the layout of its lines, so its lines are
//!   not interpreted. Whatever follows the density is counted and reported
//!   in [`Chgcar::unread_tail`]; no number of it is read, and for that reason
//!   text that is not an augmentation block cannot be told from one that is.
//! - **Magnetisation.** A spin-polarised or noncollinear file holds further
//!   data sets, each begun by a line of the grid dimensions (`CHGCAR`,
//!   "Magnetic calculations"), and they lie beyond augmentation blocks this
//!   reader cannot step over by their structure. A line after the density
//!   that repeats the grid dimensions is therefore a refusal by name. The
//!   scan exists only to refuse: nothing found by it is ever read as data.
//!   A further set whose dimension line is written otherwise than the first
//!   would not be seen, and the file would read as its total density with
//!   an unread tail.
//! - **Velocities and predictor-corrector sections** of the `POSCAR` layout:
//!   the line after the positions must be the grid dimensions.
//! - **Annotations.** A trailing comment or a species label after a number is
//!   refused, not passed over, although VASP's own reader tolerates both.
//! - **Files over the crate's source ceiling.** The 64 MiB of
//!   [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES) applies here as to
//!   every reader, and a density file reaches it sooner than a deck does: at
//!   eighteen bytes a value, a width the wiki does not state and this is only
//!   arithmetic on, it is a grid of about 3.7 million points, some 155³.
//!   [`MAX_GRID_POINTS`] is the bound that holds at any width.
//!
//! No file written by VASP was read in the tests; the fixtures are written by
//! hand to the documentation.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::text::{self, excerpt, fortran_decimal, invalid, invalid_whole, unsupported};

const FORMAT: &str = "chgcar";

/// Bytes the reader builds per byte of source, apart from the two arrays
/// admitted from their declared sizes: the comment and the species names are
/// copies of their lines.
const BYTES_PER_SOURCE_BYTE: u64 = 1;

/// Most species the structure block may name.
///
/// A real file names a handful; the ceiling is what stops a megabyte of
/// words on the sixth line from becoming a megabyte of strings.
pub const MAX_SPECIES: usize = 256;

/// Most grid points a file may declare.
///
/// A value and the white space after it take at least two bytes, so no source
/// under the ceiling of the crate holds more; a header that declares more is
/// refused where it is read. At the ceiling the array is 256 MiB of doubles,
/// admitted against the memory budget like any other size.
pub const MAX_GRID_POINTS: usize = text::MAX_SOURCE_BYTES / 2;

/// The second line of the structure block, as given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scaling {
    /// One positive number: the factor every lattice component, and every
    /// Cartesian position, is multiplied by.
    Uniform(f64),
    /// One negative number: its magnitude, held here, is the cell volume in
    /// Å³ the lattice is scaled to.
    TargetVolume(f64),
    /// Three positive numbers: one factor for each Cartesian component of
    /// the lattice vectors and of Cartesian positions.
    PerAxis([f64; 3]),
}

/// How the position lines are to be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinateMode {
    /// Fractions of the three lattice vectors.
    Direct,
    /// Cartesian components, to be multiplied by the scaling.
    Cartesian,
}

/// Where the text after the density begins and how much of it there is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnreadTail {
    /// The line, counted from one, of the first text after the density.
    pub first_line: usize,
    /// How many lines from there to the end hold any text.
    pub lines: usize,
}

/// The contents of a `CHGCAR`, in the file's own terms.
#[derive(Debug, Clone, PartialEq)]
pub struct Chgcar {
    /// The first line, as written.
    pub comment: String,
    /// The second line.
    pub scaling: Scaling,
    /// The three lattice vectors as written, before the scaling: row `i` is
    /// vector `i`. See [`Chgcar::lattice_angstrom`].
    pub lattice_as_written: [[f64; 3]; 3],
    /// The species names, as the file spells them; empty when the file has
    /// no such line, which the format allows.
    pub species: Vec<String>,
    /// The number of ions of each species, in file order.
    pub counts: Vec<usize>,
    /// Whether the positions are direct or Cartesian.
    pub coordinate_mode: CoordinateMode,
    /// One position per ion as written: fractions in direct mode, unscaled
    /// Cartesian components otherwise. See
    /// [`Chgcar::cartesian_positions_angstrom`].
    pub positions_as_written: Vec<[f64; 3]>,
    /// The three `T`/`F` flags of each ion, when the file has a
    /// `Selective dynamics` line.
    pub selective_dynamics: Option<Vec<[bool; 3]>>,
    /// `NGXF`, `NGYF`, `NGZF`: the points of the fine FFT grid along the
    /// three lattice vectors.
    pub grid: [usize; 3],
    /// The density block as written: `n(r)·V_cell`, dimensionless, with x
    /// the fastest index. See [`Chgcar::index`] and [`Chgcar::density`].
    pub density_times_volume: Vec<f64>,
    /// The text after the density, which is not read: where the wiki places
    /// the augmentation occupancies. `None` when the file ends with the
    /// density.
    pub unread_tail: Option<UnreadTail>,
}

/// `a·(b×c)` of the rows of `m`.
fn triple_product(m: &[[f64; 3]; 3]) -> f64 {
    let [a, b, c] = m;
    a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// The factor on each Cartesian component that `scaling` stands for.
fn scale_factors(scaling: Scaling, lattice: &[[f64; 3]; 3]) -> [f64; 3] {
    match scaling {
        Scaling::Uniform(s) => [s; 3],
        Scaling::PerAxis(s) => s,
        // s³·|det| is the wanted volume.
        Scaling::TargetVolume(volume) => [(volume / triple_product(lattice).abs()).cbrt(); 3],
    }
}

fn scaled(lattice: &[[f64; 3]; 3], factors: [f64; 3]) -> [[f64; 3]; 3] {
    lattice.map(|vector| std::array::from_fn(|axis| vector[axis] * factors[axis]))
}

fn cartesian(
    mode: CoordinateMode,
    position: [f64; 3],
    lattice: &[[f64; 3]; 3],
    factors: [f64; 3],
) -> [f64; 3] {
    match mode {
        CoordinateMode::Cartesian => std::array::from_fn(|axis| position[axis] * factors[axis]),
        CoordinateMode::Direct => std::array::from_fn(|axis| {
            position[0] * lattice[0][axis]
                + position[1] * lattice[1][axis]
                + position[2] * lattice[2][axis]
        }),
    }
}

impl Chgcar {
    /// The lattice vectors in Å: the vectors as written with the scaling
    /// applied, row `i` being vector `i`.
    #[must_use]
    pub fn lattice_angstrom(&self) -> [[f64; 3]; 3] {
        scaled(
            &self.lattice_as_written,
            scale_factors(self.scaling, &self.lattice_as_written),
        )
    }

    /// The cell volume `|a·(b×c)|` in Å³.
    #[must_use]
    pub fn cell_volume_angstrom3(&self) -> f64 {
        triple_product(&self.lattice_angstrom()).abs()
    }

    /// The position of each ion in Cartesian Å: `x₁a₁ + x₂a₂ + x₃a₃` in
    /// direct mode, the written components times the scaling otherwise.
    #[must_use]
    pub fn cartesian_positions_angstrom(&self) -> Vec<[f64; 3]> {
        let factors = scale_factors(self.scaling, &self.lattice_as_written);
        let lattice = scaled(&self.lattice_as_written, factors);
        self.positions_as_written
            .iter()
            .map(|position| cartesian(self.coordinate_mode, *position, &lattice, factors))
            .collect()
    }

    /// Where the value at grid point `(ix, iy, iz)`, each counted from zero,
    /// sits in [`Chgcar::density_times_volume`]: `ix + nx·(iy + ny·iz)`, x
    /// fastest. `None` when an index is outside the grid.
    #[must_use]
    pub fn index(&self, ix: usize, iy: usize, iz: usize) -> Option<usize> {
        let [nx, ny, nz] = self.grid;
        if ix >= nx || iy >= ny || iz >= nz {
            return None;
        }
        iz.checked_mul(ny)?
            .checked_add(iy)?
            .checked_mul(nx)?
            .checked_add(ix)
    }

    /// The electron density `n(r) = data(r) / V_cell` at a grid point, in
    /// electrons per Å³ (the wiki's 1/Å³). `None` when an index is outside
    /// the grid.
    #[must_use]
    pub fn density(&self, ix: usize, iy: usize, iz: usize) -> Option<f64> {
        let value = self.density_times_volume.get(self.index(ix, iy, iz)?)?;
        Some(value / self.cell_volume_angstrom3())
    }

    /// The number of electrons the density integrates to:
    /// `Σ data / (NGXF·NGYF·NGZF)`, which the wiki gives as `NELECT`, the
    /// valence electrons of the run.
    #[must_use]
    pub fn electrons(&self) -> f64 {
        let mut sum = 0.0;
        for value in &self.density_times_volume {
            sum += value;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "a grid has at most 2^25 points, far inside the exact range"
        )]
        let points = self.density_times_volume.len() as f64;
        sum / points
    }
}

// ───────────────────────────── lines ─────────────────────────────

/// The lines of the source with their numbers, polled for cancellation.
struct Cursor<'a> {
    ctx: &'a Ctx,
    lines: std::str::Lines<'a>,
    /// Number of the line last returned, counted from one; zero before it.
    line: usize,
}

impl<'a> Cursor<'a> {
    fn next(&mut self) -> Result<Option<&'a str>> {
        if self.line.is_multiple_of(text::CANCEL_STRIDE) {
            self.ctx.check_cancelled()?;
        }
        let Some(raw) = self.lines.next() else {
            return Ok(None);
        };
        self.line += 1;
        Ok(Some(raw))
    }

    /// The next line, which the structure block must have.
    fn required(&mut self, what: &str) -> Result<&'a str> {
        match self.next()? {
            Some(raw) => Ok(raw),
            None if self.line == 0 => Err(invalid_whole(FORMAT, "the file is empty")),
            None => Err(invalid(
                FORMAT,
                self.line,
                format!("the file ends after this line, before {what}"),
            )),
        }
    }
}

/// The fields of a line when there are exactly `N` of them.
fn exactly<const N: usize>(raw: &str) -> Option<[&str; N]> {
    let mut fields = raw.split_whitespace();
    let mut out = [""; N];
    for slot in &mut out {
        *slot = fields.next()?;
    }
    fields.next().is_none().then_some(out)
}

/// A count as the format writes one: digits and nothing else.
fn unsigned(token: &str) -> Option<usize> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    token.parse::<usize>().ok()
}

// ───────────────────────────── structure ─────────────────────────────

fn scaling(raw: &str, line: usize) -> Result<Scaling> {
    let bad = || {
        invalid(
            FORMAT,
            line,
            format!(
                "the scaling line holds one nonzero number or three positive ones, found {:?}",
                excerpt(raw, 60)
            ),
        )
    };
    let number = |token: &str| fortran_decimal(token).ok_or_else(bad);
    if let Some([s]) = exactly::<1>(raw) {
        let s = number(s)?;
        if s > 0.0 {
            return Ok(Scaling::Uniform(s));
        }
        if s < 0.0 {
            return Ok(Scaling::TargetVolume(-s));
        }
    } else if let Some([x, y, z]) = exactly::<3>(raw) {
        let factors = [number(x)?, number(y)?, number(z)?];
        if factors.iter().all(|s| *s > 0.0) {
            return Ok(Scaling::PerAxis(factors));
        }
    }
    Err(bad())
}

fn triple(fields: [&str; 3], line: usize, what: &str) -> Result<[f64; 3]> {
    let mut out = [0.0; 3];
    for (slot, field) in out.iter_mut().zip(fields) {
        *slot = fortran_decimal(field).ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!("{what}: {:?} is not a finite number", excerpt(field, 30)),
            )
        })?;
    }
    Ok(out)
}

fn flag(field: &str, line: usize) -> Result<bool> {
    match field {
        "T" => Ok(true),
        "F" => Ok(false),
        _ => Err(invalid(
            FORMAT,
            line,
            format!(
                "a selective-dynamics flag is `T` or `F`, found {:?}",
                excerpt(field, 30)
            ),
        )),
    }
}

/// The species names (if the file has the line) and the ions per species.
fn species(cursor: &mut Cursor<'_>) -> Result<(Vec<String>, Vec<usize>, usize)> {
    let first = cursor.required("the ions per species")?;
    let numeric = |raw: &str| raw.split_whitespace().all(|t| unsigned(t).is_some());
    let mut names = Vec::new();
    // An empty line has no names; it falls through to the count check below.
    let counts_line = if numeric(first) {
        first
    } else {
        let line = cursor.line;
        for token in first.split_whitespace() {
            if token.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid(
                    FORMAT,
                    line,
                    "this line mixes species names and numbers: it is neither the names nor \
                     the ions per species",
                ));
            }
            if names.len() == MAX_SPECIES {
                return Err(unsupported(
                    FORMAT,
                    line,
                    &format!("more than {MAX_SPECIES} species names"),
                    "",
                ));
            }
            names.push(token.to_owned());
        }
        cursor.required("the ions per species")?
    };
    let line = cursor.line;
    let mut counts = Vec::new();
    let mut total = 0usize;
    for token in counts_line.split_whitespace() {
        let count = unsigned(token).ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!(
                    "ions per species: {:?} is not a count in range",
                    excerpt(token, 30)
                ),
            )
        })?;
        if counts.len() == MAX_SPECIES {
            return Err(unsupported(
                FORMAT,
                line,
                &format!("more than {MAX_SPECIES} species"),
                "",
            ));
        }
        total = total
            .checked_add(count)
            .ok_or_else(|| invalid(FORMAT, line, "the ions per species overflow when summed"))?;
        counts.push(count);
    }
    if total == 0 {
        return Err(invalid(
            FORMAT,
            line,
            "the ions per species name no ion at all",
        ));
    }
    if !names.is_empty() && names.len() != counts.len() {
        return Err(invalid(
            FORMAT,
            line,
            format!("{} species names and {} counts", names.len(), counts.len()),
        ));
    }
    Ok((names, counts, total))
}

/// `Selective dynamics` if the file has it, then the coordinate mode.
fn mode(cursor: &mut Cursor<'_>) -> Result<(bool, CoordinateMode)> {
    let mut raw = cursor.required("the coordinate mode")?;
    let selective = raw.trim_start().starts_with(['S', 's']);
    if selective {
        raw = cursor.required("the coordinate mode")?;
    }
    let mode = match raw.trim_start().chars().next() {
        Some('C' | 'c' | 'K' | 'k') => CoordinateMode::Cartesian,
        Some('D' | 'd') => CoordinateMode::Direct,
        _ => {
            return Err(invalid(
                FORMAT,
                cursor.line,
                format!(
                    "expected the coordinate mode, a line beginning `D` or `C` (or `K`), found \
                     {:?}; the format reads any other line as direct, and this reader does not \
                     take that on trust",
                    excerpt(raw, 40)
                ),
            ));
        }
    };
    Ok((selective, mode))
}

struct Structure {
    comment: String,
    scaling: Scaling,
    lattice: [[f64; 3]; 3],
    species: Vec<String>,
    counts: Vec<usize>,
    mode: CoordinateMode,
    positions: Vec<[f64; 3]>,
    selective: Option<Vec<[bool; 3]>>,
    /// Bytes admitted for the two per-ion arrays.
    bytes: u64,
}

fn structure(cursor: &mut Cursor<'_>, source_bytes: usize) -> Result<Structure> {
    let comment = cursor.required("the comment line")?.to_owned();
    let scaling_line = cursor.required("the scaling line")?;
    let scaling = scaling(scaling_line, cursor.line)?;
    let mut lattice = [[0.0; 3]; 3];
    for vector in &mut lattice {
        let raw = cursor.required("the three lattice vectors")?;
        let line = cursor.line;
        let fields = exactly::<3>(raw).ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!(
                    "a lattice vector is three numbers, found {:?}",
                    excerpt(raw, 60)
                ),
            )
        })?;
        *vector = triple(fields, line, "a lattice vector")?;
    }
    let factors = scale_factors(scaling, &lattice);
    let cell = scaled(&lattice, factors);
    let volume = triple_product(&cell).abs();
    if !(factors.iter().all(|s| s.is_finite() && *s > 0.0)
        && cell.iter().flatten().all(|x| x.is_finite())
        && volume.is_finite()
        && volume > 0.0)
    {
        return Err(invalid(
            FORMAT,
            cursor.line,
            "the lattice vectors, with the scaling given, span no finite nonzero volume",
        ));
    }

    let (species, counts, total) = species(cursor)?;
    let counts_line = cursor.line;
    let (selective, mode) = mode(cursor)?;

    // Admitted from the declared count before either array exists. The
    // count is not yet backed by text: a position line is at least six
    // bytes, so the source bounds what is reserved ahead of reading.
    let per_ion: u64 = if selective { 24 + 3 } else { 24 };
    let bytes = u64::try_from(total)
        .ok()
        .and_then(|n| n.checked_mul(per_ion))
        .ok_or_else(|| invalid(FORMAT, counts_line, "the ion count is out of range"))?;
    cursor.ctx.memory().check(bytes)?;
    let reserve = total.min(source_bytes / 6);
    let mut positions = Vec::with_capacity(reserve);
    let mut flags = Vec::with_capacity(if selective { reserve } else { 0 });
    for ion in 0..total {
        let raw = cursor.required(&format!("position {} of {total}", ion + 1))?;
        let line = cursor.line;
        let position = if selective {
            let [x, y, z, a, b, c] = exactly::<6>(raw).ok_or_else(|| {
                invalid(
                    FORMAT,
                    line,
                    format!(
                        "position {} of {total} is three numbers and three `T`/`F` flags, found \
                         {:?}",
                        ion + 1,
                        excerpt(raw, 60)
                    ),
                )
            })?;
            flags.push([flag(a, line)?, flag(b, line)?, flag(c, line)?]);
            triple([x, y, z], line, "a position")?
        } else {
            let fields = exactly::<3>(raw).ok_or_else(|| {
                invalid(
                    FORMAT,
                    line,
                    format!(
                        "position {} of {total} is three numbers, found {:?}",
                        ion + 1,
                        excerpt(raw, 60)
                    ),
                )
            })?;
            triple(fields, line, "a position")?
        };
        if !cartesian(mode, position, &cell, factors)
            .iter()
            .all(|x| x.is_finite())
        {
            return Err(invalid(
                FORMAT,
                line,
                "this position, in Cartesian ångström, is not finite",
            ));
        }
        positions.push(position);
    }
    Ok(Structure {
        comment,
        scaling,
        lattice,
        species,
        counts,
        mode,
        positions,
        selective: selective.then_some(flags),
        bytes,
    })
}

// ───────────────────────────── density ─────────────────────────────

/// The grid dimensions and their product, admitted before anything is
/// allocated for them.
fn dimensions(cursor: &mut Cursor<'_>, held_bytes: u64) -> Result<([usize; 3], usize)> {
    let raw = loop {
        match cursor.next()? {
            None => {
                return Err(invalid_whole(
                    FORMAT,
                    "the file ends with the structure: it has no FFT-grid dimensions and no \
                     density",
                ));
            }
            Some(raw) if raw.trim().is_empty() => {}
            Some(raw) => break raw,
        }
    };
    let line = cursor.line;
    let fields = exactly::<3>(raw).ok_or_else(|| {
        invalid(
            FORMAT,
            line,
            format!(
                "expected the FFT-grid dimensions `NGXF NGYF NGZF` after the positions, found \
                 {:?}; velocities and other sections of a POSCAR are not read here",
                excerpt(raw, 60)
            ),
        )
    })?;
    let mut grid = [0usize; 3];
    for (slot, field) in grid.iter_mut().zip(fields) {
        *slot = unsigned(field).filter(|n| *n > 0).ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!(
                    "grid dimension {:?} is not a positive integer in range",
                    excerpt(field, 30)
                ),
            )
        })?;
    }
    let [nx, ny, nz] = grid;
    let overflow = || {
        invalid(
            FORMAT,
            line,
            format!("the grid {nx} x {ny} x {nz} has more points than can be counted"),
        )
    };
    let points = nx
        .checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .ok_or_else(overflow)?;
    let bytes = u64::try_from(points)
        .ok()
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(overflow)?;
    if points > MAX_GRID_POINTS {
        return Err(unsupported(
            FORMAT,
            line,
            &format!("a grid of {points} points"),
            &format!(
                "no source under the {} byte ceiling of this crate holds more than \
                 {MAX_GRID_POINTS} values",
                text::MAX_SOURCE_BYTES
            ),
        ));
    }
    let budget = cursor.ctx.memory();
    budget.check(bytes.saturating_add(held_bytes))?;
    Ok((grid, points))
}

/// `points` numbers, read across lines.
fn values(
    cursor: &mut Cursor<'_>,
    points: usize,
    grid_line: usize,
    source_bytes: usize,
) -> Result<Vec<f64>> {
    // The declared count is admitted but not yet backed by text: a value and
    // its separator are at least two bytes, so the source bounds the reserve.
    let mut values = Vec::with_capacity(points.min(source_bytes / 2));
    let mut last = grid_line;
    while values.len() < points {
        let Some(raw) = cursor.next()? else {
            return Err(invalid(
                FORMAT,
                last,
                format!(
                    "the grid declares {points} values and the file holds {}: the data end on \
                     this line",
                    values.len()
                ),
            ));
        };
        let line = cursor.line;
        for token in raw.split_whitespace() {
            if values.len() == points {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "the grid declares {points} values and this line goes on past the last \
                         of them with {:?}",
                        excerpt(token, 30)
                    ),
                ));
            }
            let Some(value) = fortran_decimal(token) else {
                let at = values.len() + 1;
                return Err(invalid(
                    FORMAT,
                    line,
                    if token.contains('*') {
                        format!(
                            "value {at} of {points} is a field that overflowed to asterisks, \
                             {:?}: the number was never written",
                            excerpt(token, 30)
                        )
                    } else {
                        format!(
                            "value {at} of {points} does not read: {:?} is not a finite number",
                            excerpt(token, 30)
                        )
                    },
                ));
            };
            values.push(value);
            last = line;
        }
    }
    Ok(values)
}

/// What follows the density: nothing, text that is not read, or — refused —
/// a line repeating the grid dimensions, which begins a further data set.
fn tail(cursor: &mut Cursor<'_>, grid: [usize; 3]) -> Result<Option<UnreadTail>> {
    let mut unread: Option<UnreadTail> = None;
    while let Some(raw) = cursor.next()? {
        if raw.trim().is_empty() {
            continue;
        }
        let line = cursor.line;
        if let Some(fields) = exactly::<3>(raw)
            && fields.map(unsigned) == grid.map(Some)
        {
            return Err(unsupported(
                FORMAT,
                line,
                "a further data set after the charge density (the grid dimensions are given \
                 again)",
                "the magnetisation density of a spin-polarised or noncollinear run is not \
                 read: it lies beyond augmentation occupancies whose layout the VASP wiki \
                 does not give",
            ));
        }
        match &mut unread {
            Some(tail) => tail.lines += 1,
            None => {
                unread = Some(UnreadTail {
                    first_line: line,
                    lines: 1,
                });
            }
        }
    }
    Ok(unread)
}

/// Read a `CHGCAR`.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for a structure block that does not follow the `POSCAR`
/// layout, grid dimensions that are not three positive integers or whose
/// product overflows, a value that is not a finite number (a field of
/// asterisks among them), a line that runs past the last declared value, and
/// a file that ends before the declared count is met — at the line where the
/// data ended.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a
/// further data set after the density (the magnetisation of a spin-polarised
/// or noncollinear run), a grid above [`MAX_GRID_POINTS`], more than
/// [`MAX_SPECIES`] species, and a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) when
/// the positions and the density, sized from the counts the file declares,
/// do not fit the budget — before either is allocated — and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context.
pub fn run(ctx: &Ctx, text: &str) -> Result<Chgcar> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut cursor = Cursor {
        ctx,
        lines: text.lines(),
        line: 0,
    };
    let structure = structure(&mut cursor, text.len())?;
    let (grid, points) = dimensions(&mut cursor, structure.bytes)?;
    let grid_line = cursor.line;
    let density_times_volume = values(&mut cursor, points, grid_line, text.len())?;
    let unread_tail = tail(&mut cursor, grid)?;
    Ok(Chgcar {
        comment: structure.comment,
        scaling: structure.scaling,
        lattice_as_written: structure.lattice,
        species: structure.species,
        counts: structure.counts,
        coordinate_mode: structure.mode,
        positions_as_written: structure.positions,
        selective_dynamics: structure.selective,
        grid,
        density_times_volume,
        unread_tail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scaling_line_is_one_nonzero_number_or_three_positive_ones() {
        assert_eq!(scaling(" 3.57", 2).unwrap(), Scaling::Uniform(3.57));
        assert_eq!(scaling("-40.5", 2).unwrap(), Scaling::TargetVolume(40.5));
        assert_eq!(
            scaling("1.0 2.0 0.5", 2).unwrap(),
            Scaling::PerAxis([1.0, 2.0, 0.5])
        );
        for bad in [
            "", "0", "0.0", "1 2", "1 2 3 4", "1 -2 3", "1 0 3", "nan", "x",
        ] {
            assert!(scaling(bad, 2).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_target_volume_fixes_the_factor_by_its_cube_root() {
        // A 1 x 2 x 4 box has volume 8; scaled to 64 the factor is 2.
        let lattice = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0]];
        let factors = scale_factors(Scaling::TargetVolume(64.0), &lattice);
        for factor in factors {
            assert!((factor - 2.0).abs() < 1e-15, "{factor}");
        }
        let cell = scaled(&lattice, factors);
        assert!((triple_product(&cell) - 64.0).abs() < 1e-12);
        // A left-handed cell has the same volume and the same factor.
        let left = [[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        assert!(triple_product(&left) < 0.0);
        for (mirrored, factor) in scale_factors(Scaling::TargetVolume(64.0), &left)
            .iter()
            .zip(factors)
        {
            assert_eq!(mirrored.to_bits(), factor.to_bits());
        }
    }

    #[test]
    fn counts_are_digits_and_nothing_else() {
        assert_eq!(unsigned("12"), Some(12));
        assert_eq!(unsigned("0"), Some(0));
        for bad in [
            "",
            "+3",
            "-1",
            "1.0",
            "1e3",
            " 4",
            "99999999999999999999999",
        ] {
            assert_eq!(unsigned(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_line_has_exactly_the_fields_asked_for_or_none() {
        assert_eq!(exactly::<3>("  a b\tc "), Some(["a", "b", "c"]));
        assert_eq!(exactly::<3>("a b"), None);
        assert_eq!(exactly::<3>("a b c d"), None);
        assert_eq!(exactly::<1>(""), None);
    }
}
