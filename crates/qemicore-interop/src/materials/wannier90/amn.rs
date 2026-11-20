//! `seedname.amn`: the projections of the bands on trial functions, read and
//! written.
//!
//! # Layout
//!
//! From the Wannier90 user guide, `postproc.md`, section "`seedname.amn`
//! file" (see the [parent module](super) for the revision and date):
//!
//! - first line, a comment;
//! - second line, three integers `num_bands num_kpts num_wann`;
//! - then `num_bands × num_wann × num_kpts` lines of three integers and two
//!   real numbers: "the first two integers are the band index m and the
//!   projection index n, respectively. The third integer specifies the k by
//!   giving the ordinal corresponding to its position in the list of
//!   k-points in `seedname.win`. The real numbers are the real and imaginary
//!   parts, respectively, of the actual A_mn^(k)."
//!
//! `A_mn^(k) = ⟨ψ_mk|g_n⟩` is Eq. (62) of Marzari and Vanderbilt and Eq. (22)
//! of Souza, Marzari and Vanderbilt, to which the guide refers. The record
//! stores each k-point row-major, `projections[k][m * num_wann + n]`: bands
//! are rows and trial functions are columns.
//!
//! # The order of the lines
//!
//! The section states none and shows no example, and every line names its
//! own three indices. The reader therefore places a line by its indices
//! wherever it stands, and holds the file to what the section does state:
//! exactly `num_bands × num_wann × num_kpts` lines, each index in range, and
//! no element given twice — which together leave none missing. [`export`]
//! writes the band index fastest, then the projection, then the k-point; that
//! order is this module's choice and is not taken from the guide.
//!
//! # Size
//!
//! The record is `num_kpts × num_bands × num_wann` complex numbers of sixteen
//! bytes, computed from the header before anything is allocated: counts whose
//! product overflows are refused, a text with fewer lines than the header
//! promises is refused, and the bytes are admitted against the budget of the
//! context. The text is at most
//! [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES) and the shortest line,
//! `1 1 1 0 0`, is ten bytes, so no record exceeds about 6.7 million
//! elements, 107 MiB.

use std::fmt::Write as _;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::workspace::Reservation;

use super::{
    Records, check_comment, check_finite, count, fields, misshapen, ordinal, overflowing, real,
    truncated, unwritable,
};
use crate::text::{self, invalid, invalid_whole, shortest};

const FORMAT: &str = "amn";

/// Bytes the reader builds per byte of source: none. Everything it builds is
/// sized from the header and admitted from there.
const BYTES_PER_SOURCE_BYTE: u64 = 0;

/// Bytes of record per projection: a real and an imaginary double.
const ELEMENT_BYTES: u64 = 16;

/// Bytes of record per k-point beyond its elements: the vector that owns
/// them.
const KPOINT_BYTES: u64 = 24;

/// The contents of a `.amn` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Amn {
    /// The first line, as written.
    pub comment: String,
    /// Number of bands: the rows of every matrix.
    pub num_bands: usize,
    /// Number of k-points.
    pub num_kpts: usize,
    /// Number of trial functions, one per Wannier function: the columns of
    /// every matrix.
    pub num_wann: usize,
    /// `projections[k][m * num_wann + n]` is `A_mn^(k) = ⟨ψ_mk|g_n⟩` as
    /// `[re, im]`, with the k-point, the band `m` and the trial function `n`
    /// counted from zero.
    pub projections: Vec<Vec<[f64; 2]>>,
}

/// What a header asks for, computed with checked arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Size {
    /// Elements per k-point, `num_bands * num_wann`.
    elements: usize,
    /// Lines after the header, `elements * num_kpts`.
    lines: usize,
    /// Bytes of the record.
    record_bytes: u64,
}

impl Size {
    fn of(num_bands: usize, num_kpts: usize, num_wann: usize) -> Option<Self> {
        let elements = num_bands.checked_mul(num_wann)?;
        let lines = elements.checked_mul(num_kpts)?;
        let per_kpoint = u64::try_from(elements)
            .ok()?
            .checked_mul(ELEMENT_BYTES)?
            .checked_add(KPOINT_BYTES)?;
        Some(Self {
            elements,
            lines,
            record_bytes: per_kpoint.checked_mul(u64::try_from(num_kpts).ok()?)?,
        })
    }
}

/// Read the header line and size the file from it.
fn header(records: &mut Records<'_>) -> Result<(usize, usize, usize, Size)> {
    let (line, raw) = records.expect(FORMAT, "the line `num_bands num_kpts num_wann`")?;
    let [bands, kpts, wann] =
        fields(raw).ok_or_else(|| misshapen(FORMAT, line, "num_bands num_kpts num_wann", raw))?;
    let num_bands = count(FORMAT, line, bands, "num_bands")?;
    let num_kpts = count(FORMAT, line, kpts, "num_kpts")?;
    let num_wann = count(FORMAT, line, wann, "num_wann")?;
    let size = Size::of(num_bands, num_kpts, num_wann).ok_or_else(|| {
        overflowing(
            FORMAT,
            line,
            &format!("num_bands = {num_bands}, num_kpts = {num_kpts}, num_wann = {num_wann}"),
        )
    })?;
    let (have, last) = records.remaining();
    if have < size.lines {
        return Err(truncated(
            FORMAT,
            last,
            have,
            size.lines,
            "one line for every band, projection and k-point",
        ));
    }
    Ok((num_bands, num_kpts, num_wann, size))
}

/// Read a `.amn` file.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with the
/// line for a header that is not three positive integers or whose counts
/// overflow, a text with fewer lines than the header promises (at its last
/// line) or more (at the first extra one), a line that is not `m n k Re Im`
/// with every index in its range, an element given twice, and a value that is
/// not finite; without a line for an empty file.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a source
/// above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) when
/// the matrices do not fit the budget of `ctx`, and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled).
pub fn run(ctx: &Ctx, text: &str) -> Result<Amn> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut records = Records::new(ctx, text);
    let comment = records.comment(FORMAT)?.to_owned();
    let (num_bands, num_kpts, num_wann, size) = header(&mut records)?;

    // The matrices are returned, so they are admitted; the byte per element
    // that marks which have been given lives for this call and is reserved.
    ctx.memory().check(size.record_bytes)?;
    let _mask = Reservation::new(ctx, u64::try_from(size.lines).unwrap_or(u64::MAX))?;
    let mut projections = vec![vec![[0.0_f64; 2]; size.elements]; num_kpts];
    let mut given = vec![false; size.lines];
    let mut read = 0_usize;
    while let Some((line, raw)) = records.next()? {
        if read == size.lines {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "a line after the last of the {} the header promises",
                    size.lines
                ),
            ));
        }
        read += 1;
        let [m, n, k, re, im] =
            fields(raw).ok_or_else(|| misshapen(FORMAT, line, "m n k Re Im", raw))?;
        let m = ordinal(FORMAT, line, m, "the band index", num_bands)?;
        let n = ordinal(FORMAT, line, n, "the projection index", num_wann)?;
        let k = ordinal(FORMAT, line, k, "the k-point", num_kpts)?;
        let value = [real(FORMAT, line, re)?, real(FORMAT, line, im)?];
        let at = m * num_wann + n;
        let slot = projections.get_mut(k).and_then(|matrix| matrix.get_mut(at));
        let mark = given.get_mut(k * size.elements + at);
        if let (Some(slot), Some(mark)) = (slot, mark) {
            if *mark {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "A({},{}) at k-point {} is given twice",
                        m.saturating_add(1),
                        n.saturating_add(1),
                        k.saturating_add(1)
                    ),
                ));
            }
            *mark = true;
            *slot = value;
        }
    }
    // As many lines as elements and none twice leaves none missing; the
    // check is kept so that a slip in the counting above cannot return zeros.
    if read != size.lines || given.iter().any(|mark| !mark) {
        return Err(invalid_whole(
            FORMAT,
            "not every projection the header promises is given",
        ));
    }
    Ok(Amn {
        comment,
        num_bands,
        num_kpts,
        num_wann,
        projections,
    })
}

/// Check a record against its own counts before it is written.
fn validate(amn: &Amn) -> Result<()> {
    check_comment(FORMAT, &amn.comment)?;
    if amn.num_bands == 0 || amn.num_kpts == 0 || amn.num_wann == 0 {
        return Err(unwritable(
            FORMAT,
            "counts",
            "num_bands, num_kpts and num_wann are at least one",
        ));
    }
    let size = Size::of(amn.num_bands, amn.num_kpts, amn.num_wann)
        .ok_or_else(|| unwritable(FORMAT, "counts", "the counts overflow"))?;
    if amn.projections.len() != amn.num_kpts {
        return Err(unwritable(
            FORMAT,
            "projections",
            format!(
                "{} matrices for num_kpts = {}",
                amn.projections.len(),
                amn.num_kpts
            ),
        ));
    }
    for (k, matrix) in amn.projections.iter().enumerate() {
        if matrix.len() != size.elements {
            return Err(unwritable(
                FORMAT,
                "projections",
                format!(
                    "k-point {k} has {} elements for num_bands * num_wann = {}",
                    matrix.len(),
                    size.elements
                ),
            ));
        }
        check_finite(FORMAT, "projections", matrix)?;
    }
    Ok(())
}

/// Write a `.amn` file.
///
/// One line per projection, `m n k Re Im`, with the band index fastest, then
/// the projection, then the k-point, and every number in the shortest
/// decimal form that reads back to the same bits. [`run`] reads the result
/// back to an equal [`Amn`].
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) when a
/// count is zero or the counts overflow, the number of matrices is not
/// `num_kpts`, a matrix is not `num_bands * num_wann` long, a value is not
/// finite, or the comment is not one line.
pub fn export(amn: &Amn) -> Result<String> {
    validate(amn)?;
    let mut out = String::new();
    let _ = writeln!(out, "{}", amn.comment);
    let _ = writeln!(
        out,
        "{:>5} {:>5} {:>5}",
        amn.num_bands, amn.num_kpts, amn.num_wann
    );
    for (k, matrix) in amn.projections.iter().enumerate() {
        for n in 0..amn.num_wann {
            let column = matrix.iter().skip(n).step_by(amn.num_wann);
            for (m, [re, im]) in column.enumerate() {
                let _ = writeln!(
                    out,
                    "{:>5} {:>5} {:>5}  {}  {}",
                    m.saturating_add(1),
                    n.saturating_add(1),
                    k.saturating_add(1),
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
        // 3 bands, 4 k-points, 2 Wannier functions: 6 elements a k-point.
        let size = Size::of(3, 4, 2).unwrap();
        assert_eq!((size.elements, size.lines), (6, 24));
        assert_eq!(size.record_bytes, 4 * (6 * 16 + 24));
        assert!(Size::of(usize::MAX, 1, 2).is_none());
        assert!(Size::of(1 << 40, 1 << 40, 1).is_none());
        // The byte count overflows where the line count does not.
        assert!(Size::of(1 << 30, 1, 1 << 30).is_none());
    }

    #[test]
    fn the_writer_names_rows_and_columns_as_the_reader_places_them() {
        // Two bands by three trial functions, [m][n] = 10*m + n.
        let matrix: Vec<[f64; 2]> = (0..6_u8)
            .map(|at| [f64::from(10 * (at / 3) + at % 3), 0.0])
            .collect();
        let amn = Amn {
            comment: String::new(),
            num_bands: 2,
            num_kpts: 1,
            num_wann: 3,
            projections: vec![matrix],
        };
        let text = export(&amn).unwrap();
        let lines: Vec<&str> = text.lines().skip(2).collect();
        assert_eq!(lines.len(), 6);
        // Band fastest: (1,1) (2,1) (1,2) (2,2) (1,3) (2,3).
        assert_eq!(
            lines[1].split_whitespace().collect::<Vec<_>>()[..4],
            ["2", "1", "1", "10.0"]
        );
        assert_eq!(
            lines[4].split_whitespace().collect::<Vec<_>>()[..4],
            ["1", "3", "1", "2.0"]
        );
    }
}
