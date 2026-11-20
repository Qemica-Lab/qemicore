//! `seedname.mmn`: the overlaps between neighbouring k-points, read and
//! written.
//!
//! # Layout
//!
//! From the Wannier90 user guide, `postproc.md`, section "`seedname.mmn`
//! file" (see the [parent module](super) for the revision and date):
//!
//! - first line, a comment;
//! - second line, three integers `num_bands num_kpts nntot`;
//! - then `num_kpts * nntot` blocks. The first line of a block is five
//!   integers: the k-point `k`, the k-point of the list that is the periodic
//!   image of `k + b`, and the reciprocal lattice vector `G`, in units of the
//!   reciprocal lattice vectors, that brings that image to the actual
//!   `k + b`. The next `num_bands * num_bands` lines hold two real numbers
//!   each, the real and imaginary parts of `M_mn^(k,b)`, and "the order of
//!   these elements is such that the first index m is fastest".
//!
//! `M_mn^(k,b) = ⟨u_mk|u_n,k+b⟩` is Eq. (25) of Marzari and Vanderbilt, to
//! which the guide refers. The record stores a block row-major,
//! `overlap[m * num_bands + n]`, so the element at position `p` of a block
//! of the file, counted from zero, lands at `m = p mod num_bands`,
//! `n = p / num_bands`.
//!
//! # The order of the blocks
//!
//! The section does not say in what order the blocks come, only how many
//! there are and that each names its own `k` and `k + b`. They are kept in
//! the order of the file, which [`export`] writes back. What is checked is
//! what `nntot` means — "the number of nearest neighbours belonging to each
//! k-point" in the `nnkpts` section of the same chapter — so every k-point
//! has exactly `nntot` blocks, and no block names the same `k`, image and
//! `G` as an earlier one, since two overlaps for one pair have no single
//! meaning.
//!
//! # Size
//!
//! The record is `num_kpts * nntot * num_bands²` complex numbers of sixteen
//! bytes. The reader computes that from the header before it allocates
//! anything: counts whose product overflows are refused, a text with fewer
//! lines than the header promises is refused, and the bytes are admitted
//! against the budget of the context. Since the text is at most
//! [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES) and the shortest
//! element line is four bytes, no record exceeds 2²⁴ elements, 256 MiB; a
//! production `.mmn` of a dense mesh is larger than that ceiling and is
//! refused by size.

use std::collections::HashSet;
use std::fmt::Write as _;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::workspace::Reservation;

use super::{
    Records, check_comment, check_finite, count, fields, integer, misshapen, ordinal, overflowing,
    real, truncated, unwritable,
};
use crate::text::{self, invalid, shortest};

const FORMAT: &str = "mmn";

/// Bytes the reader builds per byte of source: none. Everything it builds is
/// sized from the header and admitted from there.
const BYTES_PER_SOURCE_BYTE: u64 = 0;

/// Bytes of record per overlap element: a real and an imaginary double.
const ELEMENT_BYTES: u64 = 16;

/// Bytes of record per block beyond its elements: the indices, the `G`
/// vector and the vector that owns the elements.
const BLOCK_BYTES: u64 = 64;

/// Bytes held per block while reading, for the set that catches a block
/// given twice and the count of blocks per k-point.
const BLOCK_WORKING_BYTES: u64 = 96;

/// The contents of a `.mmn` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Mmn {
    /// The first line, as written.
    pub comment: String,
    /// Number of bands: the side of every overlap matrix.
    pub num_bands: usize,
    /// Number of k-points.
    pub num_kpts: usize,
    /// Number of neighbours `k + b` of each k-point.
    pub nntot: usize,
    /// The `num_kpts * nntot` blocks, in the order of the file.
    pub blocks: Vec<Block>,
}

/// One overlap matrix `M^(k,b)` and the pair of k-points it belongs to.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// The k-point `k`: its position in the `kpoints` list, from zero.
    pub k: usize,
    /// The k-point of the list that is the periodic image of `k + b`, from
    /// zero.
    pub neighbour: usize,
    /// The reciprocal lattice vector, in units of the reciprocal lattice
    /// vectors, that takes `neighbour` to the actual `k + b`.
    pub g: [i32; 3],
    /// `overlap[m * num_bands + n]` is `M_mn^(k,b) = ⟨u_mk|u_n,k+b⟩` as
    /// `[re, im]`, bands counted from zero.
    pub overlap: Vec<[f64; 2]>,
}

impl Mmn {
    /// The blocks of k-point `k`, counted from zero, in the order of the
    /// file.
    pub fn of(&self, k: usize) -> impl Iterator<Item = &Block> {
        self.blocks.iter().filter(move |block| block.k == k)
    }
}

/// What a header asks for, computed with checked arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Size {
    /// Elements per block, `num_bands²`.
    elements: usize,
    /// Number of blocks, `num_kpts * nntot`.
    blocks: usize,
    /// Lines after the header, `blocks * (1 + elements)`.
    lines: usize,
    /// Bytes of the record.
    record_bytes: u64,
    /// Bytes held only while reading.
    working_bytes: u64,
}

impl Size {
    fn of(num_bands: usize, num_kpts: usize, nntot: usize) -> Option<Self> {
        let elements = num_bands.checked_mul(num_bands)?;
        let blocks = num_kpts.checked_mul(nntot)?;
        let lines = elements.checked_add(1)?.checked_mul(blocks)?;
        let per_block = u64::try_from(elements)
            .ok()?
            .checked_mul(ELEMENT_BYTES)?
            .checked_add(BLOCK_BYTES)?;
        let block_count = u64::try_from(blocks).ok()?;
        Some(Self {
            elements,
            blocks,
            lines,
            record_bytes: per_block.checked_mul(block_count)?,
            working_bytes: block_count.checked_mul(BLOCK_WORKING_BYTES)?,
        })
    }
}

/// Read the header line and size the file from it.
fn header(records: &mut Records<'_>) -> Result<(usize, usize, usize, Size)> {
    let (line, raw) = records.expect(FORMAT, "the line `num_bands num_kpts nntot`")?;
    let [bands, kpts, neighbours] =
        fields(raw).ok_or_else(|| misshapen(FORMAT, line, "num_bands num_kpts nntot", raw))?;
    let num_bands = count(FORMAT, line, bands, "num_bands")?;
    let num_kpts = count(FORMAT, line, kpts, "num_kpts")?;
    let nntot = count(FORMAT, line, neighbours, "nntot")?;
    let size = Size::of(num_bands, num_kpts, nntot).ok_or_else(|| {
        overflowing(
            FORMAT,
            line,
            &format!("num_bands = {num_bands}, num_kpts = {num_kpts}, nntot = {nntot}"),
        )
    })?;
    let (have, last) = records.remaining();
    if have < size.lines {
        return Err(truncated(
            FORMAT,
            last,
            have,
            size.lines,
            &format!(
                "{} blocks of one line and {} elements",
                size.blocks, size.elements
            ),
        ));
    }
    Ok((num_bands, num_kpts, nntot, size))
}

/// Read a `.mmn` file.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with the
/// line for a header that is not three positive integers or whose counts
/// overflow, a text with fewer lines than the header promises (at its last
/// line) or more (at the first extra one), a block header that is not
/// `k k+b G1 G2 G3` with both k-points in `1..=num_kpts`, a k-point with more
/// than `nntot` blocks, a block given twice, and an element that is not two
/// finite numbers; without a line for an empty file.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a source
/// above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) when
/// the matrices do not fit the budget of `ctx`, and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled).
pub fn run(ctx: &Ctx, text: &str) -> Result<Mmn> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut records = Records::new(ctx, text);
    let comment = records.comment(FORMAT)?.to_owned();
    let (num_bands, num_kpts, nntot, size) = header(&mut records)?;

    // The matrices are returned, so they are admitted; the set and the
    // counters live for this call and are reserved.
    ctx.memory().check(size.record_bytes)?;
    let _working = Reservation::new(ctx, size.working_bytes)?;
    let mut per_kpoint = vec![0_usize; num_kpts];
    let mut seen: HashSet<(usize, usize, [i32; 3])> = HashSet::with_capacity(size.blocks);
    let mut blocks = Vec::with_capacity(size.blocks);
    for _ in 0..size.blocks {
        let (line, raw) = records.expect(FORMAT, "a block header `k k+b G1 G2 G3`")?;
        let [k, neighbour, g1, g2, g3] =
            fields(raw).ok_or_else(|| misshapen(FORMAT, line, "k k+b G1 G2 G3", raw))?;
        let k = ordinal(FORMAT, line, k, "the k-point", num_kpts)?;
        let neighbour = ordinal(FORMAT, line, neighbour, "the k-point of k+b", num_kpts)?;
        let g = [
            integer(FORMAT, line, g1, "G1")?,
            integer(FORMAT, line, g2, "G2")?,
            integer(FORMAT, line, g3, "G3")?,
        ];
        if let Some(blocks_of_k) = per_kpoint.get_mut(k) {
            if *blocks_of_k == nntot {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "k-point {} already has its nntot = {nntot} blocks",
                        k.saturating_add(1)
                    ),
                ));
            }
            *blocks_of_k += 1;
        }
        if !seen.insert((k, neighbour, g)) {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "the block of k-point {} with neighbour {} and G = {} {} {} is given twice",
                    k.saturating_add(1),
                    neighbour.saturating_add(1),
                    g[0],
                    g[1],
                    g[2]
                ),
            ));
        }
        let mut overlap = vec![[0.0_f64; 2]; size.elements];
        for position in 0..size.elements {
            let (line, raw) = records.expect(FORMAT, "an element `Re Im`")?;
            let [re, im] = fields(raw).ok_or_else(|| misshapen(FORMAT, line, "Re Im", raw))?;
            // The first index is fastest in the file; the record is row-major.
            let (m, n) = (position % num_bands, position / num_bands);
            if let Some(slot) = overlap.get_mut(m * num_bands + n) {
                *slot = [real(FORMAT, line, re)?, real(FORMAT, line, im)?];
            }
        }
        blocks.push(Block {
            k,
            neighbour,
            g,
            overlap,
        });
    }
    if let Some((line, _)) = records.next()? {
        return Err(invalid(
            FORMAT,
            line,
            format!(
                "a line after the last of the {} blocks the header promises",
                size.blocks
            ),
        ));
    }
    Ok(Mmn {
        comment,
        num_bands,
        num_kpts,
        nntot,
        blocks,
    })
}

/// Check a record against its own counts before it is written.
fn validate(mmn: &Mmn) -> Result<Size> {
    check_comment(FORMAT, &mmn.comment)?;
    if mmn.num_bands == 0 || mmn.num_kpts == 0 || mmn.nntot == 0 {
        return Err(unwritable(
            FORMAT,
            "counts",
            "num_bands, num_kpts and nntot are at least one",
        ));
    }
    let size = Size::of(mmn.num_bands, mmn.num_kpts, mmn.nntot)
        .ok_or_else(|| unwritable(FORMAT, "counts", "the counts overflow"))?;
    if mmn.blocks.len() != size.blocks {
        return Err(unwritable(
            FORMAT,
            "blocks",
            format!(
                "{} blocks for num_kpts * nntot = {}",
                mmn.blocks.len(),
                size.blocks
            ),
        ));
    }
    let mut per_kpoint = vec![0_usize; mmn.num_kpts];
    let mut seen = HashSet::with_capacity(mmn.blocks.len());
    for (at, block) in mmn.blocks.iter().enumerate() {
        if block.neighbour >= mmn.num_kpts {
            return Err(unwritable(
                FORMAT,
                "blocks",
                format!("block {at} names a neighbour outside the k-points"),
            ));
        }
        let Some(blocks_of_k) = per_kpoint.get_mut(block.k) else {
            return Err(unwritable(
                FORMAT,
                "blocks",
                format!("block {at} names a k-point outside the k-points"),
            ));
        };
        *blocks_of_k += 1;
        if *blocks_of_k > mmn.nntot {
            return Err(unwritable(
                FORMAT,
                "blocks",
                format!("k-point {} has more than nntot blocks", block.k),
            ));
        }
        if !seen.insert((block.k, block.neighbour, block.g)) {
            return Err(unwritable(
                FORMAT,
                "blocks",
                format!("block {at} repeats the pair and G of an earlier block"),
            ));
        }
        if block.overlap.len() != size.elements {
            return Err(unwritable(
                FORMAT,
                "overlap",
                format!(
                    "block {at} has {} elements for num_bands² = {}",
                    block.overlap.len(),
                    size.elements
                ),
            ));
        }
        check_finite(FORMAT, "overlap", &block.overlap)?;
    }
    Ok(size)
}

/// Write a `.mmn` file.
///
/// The blocks are written in the order of the record, each with its elements
/// in the order of the guide, first index fastest, and every number in the
/// shortest decimal form that reads back to the same bits. [`run`] reads the
/// result back to an equal [`Mmn`].
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) when a
/// count is zero or the counts overflow, the number of blocks is not
/// `num_kpts * nntot`, a block names a k-point outside the list, a k-point
/// has more than `nntot` blocks, a block repeats an earlier one, a matrix is
/// not `num_bands²` long, a value is not finite, or the comment is not one
/// line.
pub fn export(mmn: &Mmn) -> Result<String> {
    validate(mmn)?;
    let n = mmn.num_bands;
    let mut out = String::new();
    let _ = writeln!(out, "{}", mmn.comment);
    let _ = writeln!(out, "{:>5} {:>5} {:>5}", n, mmn.num_kpts, mmn.nntot);
    for block in &mmn.blocks {
        let _ = writeln!(
            out,
            "{:>5} {:>5} {:>5} {:>5} {:>5}",
            block.k.saturating_add(1),
            block.neighbour.saturating_add(1),
            block.g[0],
            block.g[1],
            block.g[2]
        );
        for column in 0..n {
            for [re, im] in block.overlap.iter().skip(column).step_by(n) {
                let _ = writeln!(out, "  {}  {}", shortest(*re), shortest(*im));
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
        // 3 bands, 4 k-points, 2 neighbours: 8 blocks of 1 + 9 lines.
        let size = Size::of(3, 4, 2).unwrap();
        assert_eq!((size.elements, size.blocks, size.lines), (9, 8, 80));
        assert_eq!(size.record_bytes, 8 * (9 * 16 + 64));
        assert_eq!(size.working_bytes, 8 * 96);
        assert!(Size::of(usize::MAX, 1, 1).is_none());
        assert!(Size::of(1, usize::MAX, 2).is_none());
        assert!(Size::of(1 << 31, 1 << 20, 1 << 20).is_none());
        // The byte count overflows where the line count does not.
        assert!(Size::of(1 << 30, 1, 1).is_none());
    }

    #[test]
    fn the_writer_walks_a_block_first_index_fastest() {
        // Row-major [m][n] = 10*m + n for three bands; the file order is
        // (0,0) (1,0) (2,0) (0,1) ... so the real parts read 0 10 20 1 11 ...
        let overlap: Vec<[f64; 2]> = (0..9_u8)
            .map(|at| [f64::from(10 * (at / 3) + at % 3), 0.0])
            .collect();
        let mmn = Mmn {
            comment: String::new(),
            num_bands: 3,
            num_kpts: 1,
            nntot: 1,
            blocks: vec![Block {
                k: 0,
                neighbour: 0,
                g: [0; 3],
                overlap,
            }],
        };
        let text = export(&mmn).unwrap();
        let reals: Vec<&str> = text
            .lines()
            .skip(3)
            .filter_map(|line| line.split_whitespace().next())
            .collect();
        assert_eq!(
            reals,
            [
                "0.0", "10.0", "20.0", "1.0", "11.0", "21.0", "2.0", "12.0", "22.0"
            ]
        );
    }
}
