//! `seedname_hr.dat`: the Hamiltonian between Wannier functions, read and
//! written.
//!
//! # Layout
//!
//! From the Wannier90 user guide, `files.md`, section "`seedname_hr.dat`"
//! (see the [parent module](super) for the revision and date):
//!
//! - first line, the date and time the file was written: a comment;
//! - second line, the number of Wannier functions `num_wann`;
//! - third line, the number of Wigner–Seitz grid points `nrpts`;
//! - "the next block of `nrpts` integers gives the degeneracy of each
//!   Wigner-Seitz grid point, with 15 entries per line";
//! - "the remaining `num_wann`² × `nrpts` lines each contain, respectively,
//!   the components of the vector R in terms of the lattice vectors {A_i},
//!   the indices m and n, and the real and imaginary parts of the Hamiltonian
//!   matrix element H_mn^(R) in the WF basis".
//!
//! The record stores a lattice vector's matrix row-major,
//! `hoppings_ev[r][m * num_wann + n]`, with `m` the first index of the line
//! and `n` the second.
//!
//! # The degeneracies are not applied
//!
//! The matrix elements are kept as written and the degeneracies beside them.
//! The same section gives the sum they enter: of a file written with
//! `write_ndegen_applied` it says "every matrix element has already been
//! divided by its degeneracy weights, so that
//! `H_mn(k) = Σ_R exp(i k·R) H_mn^(R)`", with the degeneracy block "still
//! present, written as all `1`s, so a reader that divides by it is
//! unaffected". A consumer therefore forms
//! `H_mn(k) = Σ_R exp(i k·R) H_mn^(R) / degeneracy(R)` in every case.
//!
//! # What the section leaves unsaid, and what is done about it
//!
//! - **The unit.** The section names none. Electronvolts is taken from the
//!   "Units" section of the same file ("Energy is always in eV") and from
//!   the eigenvalues the Hamiltonian is built from being in eV; the field is
//!   named for it. A consumer with a file from a program that writes another
//!   unit must convert.
//! - **The order of the lines.** The prose gives none; the example keeps `R`
//!   fixed while the first index runs fastest. What the layout itself fixes
//!   is that the i-th degeneracy belongs to the i-th lattice vector, so the
//!   reader requires the lines in `nrpts` runs of `num_wann²`, one `R` per
//!   run and no `R` in two runs, and inside a run places each line by its
//!   own `m` and `n`, each given once. [`export`] writes the order of the
//!   example.
//! - **How the degeneracy list is broken into lines.** The guide says fifteen
//!   to a line and [`export`] writes that. The reader takes the `nrpts`
//!   integers however the lines divide them: the count, not the line
//!   length, is what delimits the list, and a line that runs past the count
//!   is refused.
//!
//! # Size
//!
//! The record is `nrpts × num_wann²` complex numbers of sixteen bytes,
//! computed from the header before anything is allocated: counts whose
//! product overflows are refused, a text with fewer lines than the header
//! promises is refused, and the bytes are admitted against the budget of the
//! context. The text is at most
//! [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES) and the shortest
//! matrix line, `0 0 0 1 1 0 0`, is fourteen bytes, so no record exceeds
//! about 4.8 million elements, 77 MiB.

use std::collections::HashSet;
use std::fmt::Write as _;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::workspace::Reservation;

use super::{
    Records, check_comment, check_finite, count, fields, integer, misshapen, ordinal, overflowing,
    real, truncated, unwritable,
};
use crate::text::{self, excerpt, invalid, shortest};

const FORMAT: &str = "hr";

/// Degeneracies [`export`] writes on a line, as the guide describes the
/// file.
pub const DEGENERACIES_PER_LINE: usize = 15;

/// Bytes the reader builds per byte of source: none. Everything it builds is
/// sized from the header and admitted from there.
const BYTES_PER_SOURCE_BYTE: u64 = 0;

/// Bytes of record per matrix element: a real and an imaginary double.
const ELEMENT_BYTES: u64 = 16;

/// Bytes of record per lattice vector beyond its elements: the vector, its
/// degeneracy and the vector that owns the elements.
const VECTOR_BYTES: u64 = 40;

/// Bytes held per lattice vector while reading, for the set that catches a
/// vector given twice.
const VECTOR_WORKING_BYTES: u64 = 48;

/// The contents of a `_hr.dat` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Hr {
    /// The first line, as written.
    pub comment: String,
    /// Number of Wannier functions: the side of every matrix.
    pub num_wann: usize,
    /// The lattice vectors `R`, in units of the lattice vectors, in the
    /// order of the file.
    pub vectors: Vec<[i32; 3]>,
    /// The degeneracy of every lattice vector: `H(R)` enters a sum over `R`
    /// divided by it.
    pub degeneracy: Vec<u32>,
    /// `hoppings_ev[r][m * num_wann + n]` is `H_mn(R_r)` as `[re, im]` in
    /// electronvolts, as written: not divided by the degeneracy.
    pub hoppings_ev: Vec<Vec<[f64; 2]>>,
}

/// What a header asks for, computed with checked arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Size {
    /// Elements per lattice vector, `num_wann²`.
    elements: usize,
    /// Matrix lines, `elements * nrpts`.
    lines: usize,
    /// Bytes of the record.
    record_bytes: u64,
    /// Bytes held only while reading.
    working_bytes: u64,
}

impl Size {
    fn of(num_wann: usize, nrpts: usize) -> Option<Self> {
        let elements = num_wann.checked_mul(num_wann)?;
        let lines = elements.checked_mul(nrpts)?;
        let vectors = u64::try_from(nrpts).ok()?;
        let per_vector = u64::try_from(elements)
            .ok()?
            .checked_mul(ELEMENT_BYTES)?
            .checked_add(VECTOR_BYTES)?;
        Some(Self {
            elements,
            lines,
            record_bytes: per_vector.checked_mul(vectors)?,
            working_bytes: vectors
                .checked_mul(VECTOR_WORKING_BYTES)?
                .checked_add(u64::try_from(elements).ok()?)?,
        })
    }
}

/// A line holding one count and nothing else.
fn single_count(records: &mut Records<'_>, what: &str) -> Result<(usize, usize)> {
    let (line, raw) = records.expect(FORMAT, &format!("the line holding {what}"))?;
    let [token] = fields(raw).ok_or_else(|| misshapen(FORMAT, line, what, raw))?;
    Ok((count(FORMAT, line, token, what)?, line))
}

/// Read the two count lines and size the file from them.
fn header(records: &mut Records<'_>) -> Result<(usize, usize, Size)> {
    let (num_wann, _) = single_count(records, "num_wann")?;
    let (nrpts, line) = single_count(records, "nrpts")?;
    let size = Size::of(num_wann, nrpts).ok_or_else(|| {
        overflowing(
            FORMAT,
            line,
            &format!("num_wann = {num_wann}, nrpts = {nrpts}"),
        )
    })?;
    // At least one line of degeneracies stands before the matrix lines.
    let need = size.lines.saturating_add(1);
    let (have, last) = records.remaining();
    if have < need {
        return Err(truncated(
            FORMAT,
            last,
            have,
            need,
            &format!(
                "the degeneracies and {nrpts} lattice vectors of {} elements",
                size.elements
            ),
        ));
    }
    Ok((num_wann, nrpts, size))
}

/// Read the `nrpts` degeneracies, however the lines divide them.
fn degeneracies(records: &mut Records<'_>, nrpts: usize) -> Result<Vec<u32>> {
    let mut degeneracy = Vec::with_capacity(nrpts);
    while degeneracy.len() < nrpts {
        let (line, raw) = records.expect(FORMAT, "a line of degeneracies")?;
        for token in raw.split_whitespace() {
            if degeneracy.len() == nrpts {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("the degeneracy list runs past nrpts = {nrpts} on this line"),
                ));
            }
            let value = token
                .parse::<u32>()
                .ok()
                .filter(|value| *value >= 1)
                .ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        format!(
                            "{:?} is not a degeneracy, a positive integer; {} of the {nrpts} \
                             have been read",
                            excerpt(token, 40),
                            degeneracy.len()
                        ),
                    )
                })?;
            degeneracy.push(value);
        }
    }
    Ok(degeneracy)
}

/// Read a `_hr.dat` file.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with the
/// line for a count line that is not one positive integer, counts that
/// overflow, a text with fewer lines than the header promises (at its last
/// line) or more (at the first extra one), a degeneracy that is not a positive
/// integer, a degeneracy list that runs past `nrpts`, a matrix line that is
/// not `R1 R2 R3 m n Re Im` with `m` and `n` in `1..=num_wann`, a lattice
/// vector that changes inside a run of `num_wann²` lines or returns in a later
/// run, an element given twice, and a value that is not finite; without a line
/// for an empty file.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a source
/// above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) when
/// the matrices do not fit the budget of `ctx`, and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled).
pub fn run(ctx: &Ctx, text: &str) -> Result<Hr> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut records = Records::new(ctx, text);
    let comment = records.comment(FORMAT)?.to_owned();
    let (num_wann, nrpts, size) = header(&mut records)?;

    // The matrices are returned, so they are admitted; the set of vectors
    // and the mask of one run live for this call and are reserved.
    ctx.memory().check(size.record_bytes)?;
    let _working = Reservation::new(ctx, size.working_bytes)?;
    let degeneracy = degeneracies(&mut records, nrpts)?;

    let mut vectors: Vec<[i32; 3]> = Vec::with_capacity(nrpts);
    let mut seen: HashSet<[i32; 3]> = HashSet::with_capacity(nrpts);
    let mut hoppings_ev = Vec::with_capacity(nrpts);
    let mut given = vec![false; size.elements];
    for _ in 0..nrpts {
        given.fill(false);
        let mut matrix = vec![[0.0_f64; 2]; size.elements];
        let mut vector: Option<[i32; 3]> = None;
        for filled in 0..size.elements {
            let (line, raw) = records.expect(FORMAT, "a line `R1 R2 R3 m n Re Im`")?;
            let [r1, r2, r3, m, n, re, im] =
                fields(raw).ok_or_else(|| misshapen(FORMAT, line, "R1 R2 R3 m n Re Im", raw))?;
            let r = [
                integer(FORMAT, line, r1, "R1")?,
                integer(FORMAT, line, r2, "R2")?,
                integer(FORMAT, line, r3, "R3")?,
            ];
            let m = ordinal(FORMAT, line, m, "the index m", num_wann)?;
            let n = ordinal(FORMAT, line, n, "the index n", num_wann)?;
            let value = [real(FORMAT, line, re)?, real(FORMAT, line, im)?];
            match vector {
                None => {
                    if !seen.insert(r) {
                        return Err(invalid(
                            FORMAT,
                            line,
                            format!(
                                "R = {} {} {} opens a second run of lines: a lattice vector \
                                 has one run of num_wann² = {}",
                                r[0], r[1], r[2], size.elements
                            ),
                        ));
                    }
                    vector = Some(r);
                }
                Some(open) if open != r => {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!(
                            "R = {} {} {} interrupts the run of R = {} {} {}, which has {filled} \
                             of its {} elements",
                            r[0], r[1], r[2], open[0], open[1], open[2], size.elements
                        ),
                    ));
                }
                Some(_) => {}
            }
            let at = m * num_wann + n;
            if let (Some(slot), Some(mark)) = (matrix.get_mut(at), given.get_mut(at)) {
                if *mark {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!(
                            "H({},{}) at R = {} {} {} is given twice",
                            m.saturating_add(1),
                            n.saturating_add(1),
                            r[0],
                            r[1],
                            r[2]
                        ),
                    ));
                }
                *mark = true;
                *slot = value;
            }
        }
        // `elements` is at least one, so a run always names its vector.
        vectors.extend(vector);
        hoppings_ev.push(matrix);
    }
    if let Some((line, _)) = records.next()? {
        return Err(invalid(
            FORMAT,
            line,
            format!("a line after the last of the {nrpts} lattice vectors the header promises"),
        ));
    }
    Ok(Hr {
        comment,
        num_wann,
        vectors,
        degeneracy,
        hoppings_ev,
    })
}

/// Check a record against its own counts before it is written.
fn validate(hr: &Hr) -> Result<()> {
    check_comment(FORMAT, &hr.comment)?;
    let nrpts = hr.vectors.len();
    if hr.num_wann == 0 || nrpts == 0 {
        return Err(unwritable(
            FORMAT,
            "counts",
            "a file holds at least one Wannier function and one lattice vector",
        ));
    }
    let size = Size::of(hr.num_wann, nrpts)
        .ok_or_else(|| unwritable(FORMAT, "counts", "the counts overflow"))?;
    if hr.degeneracy.len() != nrpts || hr.hoppings_ev.len() != nrpts {
        return Err(unwritable(
            FORMAT,
            "vectors",
            format!(
                "{nrpts} lattice vectors with {} degeneracies and {} matrices",
                hr.degeneracy.len(),
                hr.hoppings_ev.len()
            ),
        ));
    }
    if hr.degeneracy.contains(&0) {
        return Err(unwritable(
            FORMAT,
            "degeneracy",
            "a degeneracy is zero: the matrix is divided by it",
        ));
    }
    let mut seen = HashSet::with_capacity(nrpts);
    for (at, (vector, matrix)) in hr.vectors.iter().zip(&hr.hoppings_ev).enumerate() {
        if !seen.insert(*vector) {
            return Err(unwritable(
                FORMAT,
                "vectors",
                format!("lattice vector {at} repeats an earlier one"),
            ));
        }
        if matrix.len() != size.elements {
            return Err(unwritable(
                FORMAT,
                "hoppings_ev",
                format!(
                    "lattice vector {at} has {} elements for num_wann² = {}",
                    matrix.len(),
                    size.elements
                ),
            ));
        }
        check_finite(FORMAT, "hoppings_ev", matrix)?;
    }
    Ok(())
}

/// Write a `_hr.dat` file.
///
/// The degeneracies are written fifteen to a line, then one line per matrix
/// element, `R1 R2 R3 m n Re Im`, lattice vectors in the order of the record
/// and the first index fastest within each, every number in the shortest
/// decimal form that reads back to the same bits. [`run`] reads the result
/// back to an equal [`Hr`].
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) when there
/// is no Wannier function or no lattice vector, the counts overflow, the
/// vectors, degeneracies and matrices are not equally many, a degeneracy is
/// zero, a lattice vector is given twice, a matrix is not `num_wann²` long, a
/// value is not finite, or the comment is not one line.
pub fn export(hr: &Hr) -> Result<String> {
    validate(hr)?;
    let n = hr.num_wann;
    let mut out = String::new();
    let _ = writeln!(out, "{}", hr.comment);
    let _ = writeln!(out, "{n:>12}");
    let _ = writeln!(out, "{:>12}", hr.vectors.len());
    for line in hr.degeneracy.chunks(DEGENERACIES_PER_LINE) {
        for degeneracy in line {
            let _ = write!(out, " {degeneracy:>4}");
        }
        out.push('\n');
    }
    for (vector, matrix) in hr.vectors.iter().zip(&hr.hoppings_ev) {
        for column in 0..n {
            let elements = matrix.iter().skip(column).step_by(n);
            for (row, [re, im]) in elements.enumerate() {
                let _ = writeln!(
                    out,
                    "{:>5} {:>5} {:>5} {:>5} {:>5}  {}  {}",
                    vector[0],
                    vector[1],
                    vector[2],
                    row.saturating_add(1),
                    column.saturating_add(1),
                    shortest(*re),
                    shortest(*im)
                );
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_computed_or_refused_and_never_wrap() {
        // 3 Wannier functions, 5 lattice vectors.
        let size = Size::of(3, 5).unwrap();
        assert_eq!((size.elements, size.lines), (9, 45));
        assert_eq!(size.record_bytes, 5 * (9 * 16 + 40));
        assert_eq!(size.working_bytes, 5 * 48 + 9);
        assert!(Size::of(usize::MAX, 1).is_none());
        assert!(Size::of(1 << 20, 1 << 30).is_none());
        // The byte count overflows where the line count does not.
        assert!(Size::of(1 << 30, 1).is_none());
    }

    #[test]
    fn degeneracies_are_written_fifteen_to_a_line() {
        // 32 lattice vectors along a line: 15 + 15 + 2.
        let hr = Hr {
            comment: "hand".into(),
            num_wann: 1,
            vectors: (0..32).map(|x| [x, 0, 0]).collect(),
            degeneracy: (1..=32).collect(),
            hoppings_ev: vec![vec![[0.5, 0.0]]; 32],
        };
        let text = export(&hr).unwrap();
        let widths: Vec<usize> = text
            .lines()
            .skip(3)
            .take(3)
            .map(|line| line.split_whitespace().count())
            .collect();
        assert_eq!(widths, [15, 15, 2]);
        assert_eq!(text.lines().count(), 3 + 3 + 32);
    }
}
