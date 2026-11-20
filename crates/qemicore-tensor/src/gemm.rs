//! Deterministic single-core `f64` matrix multiply (GEMM), and a parallel
//! driver that is bitwise identical to it.
//!
//! [`crate::dense::Matrix::matmul`] is a row-by-column loop over
//! [`crate::reduce::dot_real`]: correct and deterministic, but every output
//! element re-streams a whole column of the right operand, so it runs at a few
//! hundred MFLOP/s. The exchange-correlation quadrature (grid points x basis
//! functions) and the MP2 integral transforms are GEMMs at heart and need an
//! order of magnitude more. No BLAS is linked (the `faer` feature is the
//! pure-Rust reference and pulls in nothing), `unsafe` is forbidden
//! workspace-wide and `std::simd` is not stable, so this kernel is written as
//! safe Rust the compiler can vectorise: packed contiguous panels, a fixed-size
//! register tile held in a local `[[f64; NR]; MR]` array, and slices whose
//! lengths are visible at compile time so the bounds checks fold away.
//!
//! # The determinism argument
//!
//! Every output element is computed by **one fixed arithmetic chain over `k`
//! in ascending order**, starting from a value that depends only on the mode
//! (`+0.0`, or the existing element of `C`). Cache blocking over `m`, `n` and
//! `k` only decides *when* each link of that chain is evaluated, never which
//! links or in what order: blocking over `m` and `n` splits the work between
//! independent chains, and blocking over `k` stores the partial accumulator to
//! memory and reloads it, which is exact for an `f64`. Zero padding of edge
//! panels only feeds padded rows and columns of the register tile, which are
//! never written back. Parallelism splits the *output* into fixed tiles (a
//! constant size, never a function of the thread count), each owned by one
//! task, so no two tasks ever combine values. The result is therefore the same
//! to the bit for any thread count, any blocking constant and any machine load:
//! none of the patterns banned in [`crate::reduce`] (work-stealing reductions,
//! atomics, multithreaded BLAS, reassociation) can occur.
//!
//! Rust never contracts `a * b + c` into a fused multiply-add on its own (it
//! emits no fast-math or `contract` flags), so the chain written in the source
//! is the chain executed, including after vectorisation: a vector `fmul`,
//! `fadd` or `fmla` lane rounds exactly as its scalar counterpart.
//!
//! # Two summation orders
//!
//! - [`Order::Serial`] is `acc = acc + a * b`, a separate multiply then add.
//!   For `k <= reduce::TILE` it is exactly the arithmetic of
//!   [`crate::reduce::dot_real`]; for longer `k` it reproduces `dot_real`'s
//!   tiling too (one serial partial per [`crate::reduce::TILE`]-chunk of `k`,
//!   combined by the same midpoint binary tree). An existing product written
//!   through `dot_real` can therefore move onto this kernel without changing
//!   a single bit of any result.
//! - [`Order::Fused`] is `acc = a.mul_add(b, acc)`, one rounding per term, in a
//!   single chain over all of `k`. Roughly twice the throughput and slightly
//!   more accurate; it is a *new* reference, for new code, and will not match
//!   older results to the last bit.
//!
//! # Layout
//!
//! Operands are **row-major strided views** ([`MatRef`], [`MatMut`]): element
//! `(i, j)` lives at `data[i * ld + j]`. The crate's [`crate::dense::Matrix`] is
//! column-major; a column-major `X` is the row-major view of `Xᵀ`, so a
//! column-major product `C = A·B` is the row-major call `Cᵀ = Bᵀ·Aᵀ`, i.e. the
//! same buffers with the operands swapped. That swap is bitwise safe: each term
//! is `a * b` or `b * a`, and IEEE multiplication is commutative exactly.

use qemicore_common::{QError, Result};
use rayon::prelude::*;

use crate::reduce::TILE;

/// Whether an operand is used as stored or transposed.
///
/// `op(X)` is `X` for [`Op::N`] and `Xᵀ` for [`Op::T`]. Transposition is folded
/// into the packing step, so it costs nothing in the inner loop and does not
/// change the arithmetic chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Use the operand as stored.
    N,
    /// Use the transpose of the stored operand.
    T,
}

/// The summation order of each output element's chain over `k`.
///
/// Part of the reproducibility identity: the two orders give different last
/// bits, so a caller picks one and records it, exactly like
/// [`crate::reduce::TILE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// `acc = acc + a * b` (multiply, round, add, round), `k` ascending. Bitwise
    /// equal to [`crate::reduce::dot_real`], including its tree combination of
    /// [`crate::reduce::TILE`]-sized partials when `k > TILE`.
    Serial,
    /// `acc = a.mul_add(b, acc)` (one rounding per term), `k` ascending, one
    /// chain over all of `k`. Faster; a new reference for new code.
    Fused,
}

/// Whether the product overwrites `C` or is added to it.
///
/// There is deliberately no `alpha`/`beta` scaling: a scale is one more
/// rounding whose placement in the chain would have to be specified and
/// tested, and every planned caller either overwrites or accumulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `C = op(A)·op(B)`; each chain starts at `+0.0` (the same signed-zero
    /// convention as [`crate::reduce::dot_real`]).
    Overwrite,
    /// `C += op(A)·op(B)`. With [`Order::Fused`], and with [`Order::Serial`]
    /// for `k <= TILE`, the chain starts *from the existing element* of `C`
    /// (one chain, no separate final add). With [`Order::Serial`] and
    /// `k > TILE` the result is `c + dot_real(row, column)`: the tree of
    /// partials is formed first and added to `c` last, which is what an
    /// existing `c += dot_real(..)` loop computes.
    Accumulate,
}

/// A read-only row-major strided view of an `f64` matrix.
///
/// Element `(i, j)` is `data[i * ld + j]`; `ld >= cols` lets the view be a
/// sub-block of a larger matrix (slice `data` from the block's first element).
#[derive(Debug, Clone, Copy)]
pub struct MatRef<'a> {
    data: &'a [f64],
    rows: usize,
    cols: usize,
    ld: usize,
}

impl<'a> MatRef<'a> {
    /// A `rows x cols` view with leading dimension (row stride) `ld`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `ld < cols`, if the extent overflows, or
    /// if `data` is too short to hold the last row.
    pub fn new(data: &'a [f64], rows: usize, cols: usize, ld: usize) -> Result<Self> {
        check_view("gemm view", data.len(), rows, cols, ld)?;
        Ok(Self {
            data,
            rows,
            cols,
            ld,
        })
    }

    /// Stored rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Stored columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Leading dimension (row stride).
    #[must_use]
    pub fn ld(&self) -> usize {
        self.ld
    }
}

/// A mutable row-major strided view of an `f64` matrix; the output of a GEMM.
///
/// Same layout as [`MatRef`]. Elements of `data` between the end of one row and
/// the start of the next (when `ld > cols`) are never read or written.
#[derive(Debug)]
pub struct MatMut<'a> {
    data: &'a mut [f64],
    rows: usize,
    cols: usize,
    ld: usize,
}

impl<'a> MatMut<'a> {
    /// A `rows x cols` mutable view with leading dimension `ld`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `ld < cols`, if the extent overflows, or
    /// if `data` is too short to hold the last row.
    pub fn new(data: &'a mut [f64], rows: usize, cols: usize, ld: usize) -> Result<Self> {
        check_view("gemm output view", data.len(), rows, cols, ld)?;
        Ok(Self {
            data,
            rows,
            cols,
            ld,
        })
    }

    /// Stored rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Stored columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Leading dimension (row stride).
    #[must_use]
    pub fn ld(&self) -> usize {
        self.ld
    }
}

fn numeric(operation: &str, message: String) -> QError {
    QError::Numeric {
        operation: operation.into(),
        message,
    }
}

fn check_view(operation: &str, len: usize, rows: usize, cols: usize, ld: usize) -> Result<()> {
    if ld < cols {
        return Err(numeric(
            operation,
            format!("leading dimension {ld} is smaller than the column count {cols}"),
        ));
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let needed = (rows - 1)
        .checked_mul(ld)
        .and_then(|x| x.checked_add(cols))
        .ok_or_else(|| {
            numeric(
                operation,
                format!("extent of {rows}x{cols} (ld {ld}) overflows"),
            )
        })?;
    if len < needed {
        return Err(numeric(
            operation,
            format!("{rows}x{cols} view with ld {ld} needs {needed} elements, slice has {len}"),
        ));
    }
    Ok(())
}

/// Register tile rows (of `op(A)`) held by the micro-kernel.
const MR: usize = 4;
/// Register tile columns (of `op(B)`); the vectorised dimension.
const NR: usize = 8;
/// `k`-block length: one packed panel's depth. Divides [`TILE`], so a `k`-block
/// never straddles a `reduce` tile boundary and the [`Order::Serial`] partials
/// for `k > TILE` fall out of whole blocks.
const KC: usize = 256;
/// Output rows owned by one work unit (the parallel task granularity).
const TILE_M: usize = 96;
/// Output columns owned by one work unit.
const TILE_N: usize = 128;

const _: () = assert!(
    TILE.is_multiple_of(KC),
    "a k-block must never straddle a reduce tile"
);
const _: () = assert!(TILE_M.is_multiple_of(MR) && TILE_N.is_multiple_of(NR));

/// `C = op(A)·op(B)` or `C += op(A)·op(B)` on the calling thread.
///
/// `op(A)` is `m x k`, `op(B)` is `k x n` and `C` is `m x n`. See the module
/// documentation for the arithmetic chain each element follows; it does not
/// depend on any blocking constant.
///
/// # Errors
/// Returns [`QError::Numeric`] if the operand shapes do not conform.
pub fn gemm(
    order: Order,
    mode: Mode,
    op_a: Op,
    a: MatRef<'_>,
    op_b: Op,
    b: MatRef<'_>,
    c: MatMut<'_>,
) -> Result<()> {
    let Some((spec, c)) = prepare(order, mode, op_a, a, op_b, b, c)? else {
        return Ok(());
    };
    let mut scratch = Scratch::default();
    for unit in units(c, spec.m, spec.n) {
        run_unit(&spec, unit, &mut scratch);
    }
    Ok(())
}

/// [`gemm`] with the output split into fixed tiles executed on the rayon pool.
///
/// The tile size is a constant, never a function of the thread count, and each
/// tile is written by exactly one task with no cross-task combination, so the
/// result is bitwise identical to [`gemm`] for every pool size (and the tile
/// size would not matter even if it varied: blocking over the output never
/// touches an element's chain). Parallelism is over output tiles only, so a
/// product with a small output and a long `k` (e.g. `72 x 72` over `10^5` grid
/// points) gets little speed-up: splitting `k` across threads would need a
/// combination step and change the bits.
///
/// # Errors
/// Returns [`QError::Numeric`] if the operand shapes do not conform.
pub fn gemm_par(
    order: Order,
    mode: Mode,
    op_a: Op,
    a: MatRef<'_>,
    op_b: Op,
    b: MatRef<'_>,
    c: MatMut<'_>,
) -> Result<()> {
    let Some((spec, c)) = prepare(order, mode, op_a, a, op_b, b, c)? else {
        return Ok(());
    };
    units(c, spec.m, spec.n)
        .into_par_iter()
        // Scratch is per worker only to avoid re-allocating; its contents never
        // reach a result (every panel and tile buffer is fully rewritten
        // before it is read), so which worker reuses which buffer is
        // irrelevant to the bits.
        .for_each_init(Scratch::default, |scratch, unit| {
            run_unit(&spec, unit, scratch);
        });
    Ok(())
}

/// Everything a work unit needs to know about the product.
struct Spec<'a> {
    order: Order,
    mode: Mode,
    op_a: Op,
    a: MatRef<'a>,
    op_b: Op,
    b: MatRef<'a>,
    m: usize,
    n: usize,
    k: usize,
}

impl Spec<'_> {
    /// `op(A)(i, p)`.
    fn a_index(&self, i: usize, p: usize) -> usize {
        match self.op_a {
            Op::N => i * self.a.ld + p,
            Op::T => p * self.a.ld + i,
        }
    }

    /// `op(B)(p, j)`.
    fn b_index(&self, p: usize, j: usize) -> usize {
        match self.op_b {
            Op::N => p * self.b.ld + j,
            Op::T => j * self.b.ld + p,
        }
    }
}

fn op_shape(op: Op, x: &MatRef<'_>) -> (usize, usize) {
    match op {
        Op::N => (x.rows, x.cols),
        Op::T => (x.cols, x.rows),
    }
}

type Prepared<'s, 'c> = Option<(Spec<'s>, MatMut<'c>)>;

/// Shape checks; `None` when the output is empty and there is nothing to do.
fn prepare<'s, 'c>(
    order: Order,
    mode: Mode,
    op_a: Op,
    a: MatRef<'s>,
    op_b: Op,
    b: MatRef<'s>,
    c: MatMut<'c>,
) -> Result<Prepared<'s, 'c>> {
    let (m, ka) = op_shape(op_a, &a);
    let (kb, n) = op_shape(op_b, &b);
    if ka != kb || c.rows != m || c.cols != n {
        return Err(numeric(
            "gemm",
            format!(
                "shape mismatch: op(A) {m}x{ka} * op(B) {kb}x{n} into C {}x{}",
                c.rows, c.cols
            ),
        ));
    }
    if m == 0 || n == 0 {
        return Ok(None);
    }
    let spec = Spec {
        order,
        mode,
        op_a,
        a,
        op_b,
        b,
        m,
        n,
        k: ka,
    };
    Ok(Some((spec, c)))
}

/// One output tile: rows `i0..i0 + rows.len()`, columns `j0..j0 + rows[0].len()`,
/// handed over as disjoint mutable row slices so tiles that share rows can be
/// owned by different tasks without `unsafe`.
struct Unit<'c> {
    i0: usize,
    j0: usize,
    rows: Vec<&'c mut [f64]>,
}

/// Split the output into [`TILE_M`] x [`TILE_N`] units, in index order.
fn units<'c>(c: MatMut<'c>, m: usize, n: usize) -> Vec<Unit<'c>> {
    let col_tiles = n.div_ceil(TILE_N);
    let mut out: Vec<Unit<'_>> = (0..m.div_ceil(TILE_M) * col_tiles)
        .map(|t| Unit {
            i0: (t / col_tiles) * TILE_M,
            j0: (t % col_tiles) * TILE_N,
            rows: Vec::with_capacity(TILE_M),
        })
        .collect();
    let MatMut { data, ld, .. } = c;
    let mut rest: &'c mut [f64] = data;
    for r in 0..m {
        // The last row may end exactly at `cols` (no trailing stride padding).
        let take = if r + 1 < m { ld } else { n };
        let (row, tail) = std::mem::take(&mut rest).split_at_mut(take);
        rest = tail;
        for (jt, chunk) in row[..n].chunks_mut(TILE_N).enumerate() {
            out[(r / TILE_M) * col_tiles + jt].rows.push(chunk);
        }
    }
    out
}

/// Reusable buffers. Contents never influence a result.
#[derive(Default)]
struct Scratch {
    /// Packed `op(A)` block: `mp / MR` micro-panels of `kc x MR`.
    a_pack: Vec<f64>,
    /// Packed `op(B)` block: `np / NR` micro-panels of `kc x NR`.
    b_pack: Vec<f64>,
    /// Row-major `mp x np` accumulator tiles; more than one only for the
    /// [`Order::Serial`] tree when `k > TILE`.
    tiles: Vec<Vec<f64>>,
}

fn run_unit(spec: &Spec<'_>, mut unit: Unit<'_>, scratch: &mut Scratch) {
    let mt = unit.rows.len();
    let nt = unit.rows[0].len();
    let mp = mt.next_multiple_of(MR);
    let np = nt.next_multiple_of(NR);
    let geom = Geom {
        i0: unit.i0,
        j0: unit.j0,
        mt,
        nt,
        mp,
        np,
    };
    let Scratch {
        a_pack,
        b_pack,
        tiles,
    } = scratch;
    let mut packs = Packs { a_pack, b_pack };

    if spec.order == Order::Serial && spec.k > TILE {
        // `dot_real`'s algorithm: one serial partial per TILE-chunk of k, each
        // from +0.0, combined by the midpoint tree of `reduce::tree_fold`.
        let chunks = spec.k.div_ceil(TILE);
        let mut depth = 1;
        while (1usize << (depth - 1)) < chunks {
            depth += 1;
        }
        size_tiles(tiles, depth, mp * np);
        tree(spec, &geom, &mut packs, 0, chunks, &mut tiles[..depth]);
        let result = &tiles[0];
        for (i, row) in unit.rows.iter_mut().enumerate() {
            let src = &result[i * np..i * np + nt];
            match spec.mode {
                Mode::Overwrite => row.copy_from_slice(src),
                Mode::Accumulate => {
                    for (c, &s) in row.iter_mut().zip(src) {
                        *c += s;
                    }
                }
            }
        }
        return;
    }

    size_tiles(tiles, 1, mp * np);
    let tile = &mut tiles[0];
    tile.fill(0.0);
    if spec.mode == Mode::Accumulate {
        for (i, row) in unit.rows.iter().enumerate() {
            tile[i * np..i * np + nt].copy_from_slice(row);
        }
    }
    chain(spec, &geom, &mut packs, 0, spec.k, tile);
    for (i, row) in unit.rows.iter_mut().enumerate() {
        row.copy_from_slice(&tile[i * np..i * np + nt]);
    }
}

fn size_tiles(tiles: &mut Vec<Vec<f64>>, count: usize, len: usize) {
    if tiles.len() < count {
        tiles.resize_with(count, Vec::new);
    }
    for t in &mut tiles[..count] {
        t.resize(len, 0.0);
    }
}

/// Geometry of one work unit, padded to whole register tiles.
struct Geom {
    i0: usize,
    j0: usize,
    mt: usize,
    nt: usize,
    mp: usize,
    np: usize,
}

struct Packs<'s> {
    a_pack: &'s mut Vec<f64>,
    b_pack: &'s mut Vec<f64>,
}

/// Serial-order partial over reduce tiles `lo..hi` into `bufs[0]`, combined
/// exactly as `reduce::tree_fold` combines them: `left + right`, split at
/// `lo + (hi - lo) / 2`. `bufs[1..]` is scratch for the right-hand subtrees.
fn tree(
    spec: &Spec<'_>,
    geom: &Geom,
    packs: &mut Packs<'_>,
    lo: usize,
    hi: usize,
    bufs: &mut [Vec<f64>],
) {
    if hi - lo == 1 {
        let cur = &mut bufs[0];
        cur.fill(0.0);
        chain(
            spec,
            geom,
            packs,
            lo * TILE,
            ((lo + 1) * TILE).min(spec.k),
            cur,
        );
        return;
    }
    let mid = lo + (hi - lo) / 2;
    tree(spec, geom, packs, lo, mid, bufs);
    let (cur, rest) = bufs.split_at_mut(1);
    tree(spec, geom, packs, mid, hi, rest);
    for (l, &r) in cur[0].iter_mut().zip(&rest[0]) {
        *l += r;
    }
}

/// Continue every element's chain over `k0..k1`, ascending, in `tile`
/// (row-major `mp x np`, already holding each chain's starting value).
fn chain(
    spec: &Spec<'_>,
    geom: &Geom,
    packs: &mut Packs<'_>,
    k0: usize,
    k1: usize,
    tile: &mut [f64],
) {
    let np = geom.np;
    let mut pc = k0;
    while pc < k1 {
        let kc = KC.min(k1 - pc);
        pack_a(spec, geom, pc, kc, packs.a_pack);
        pack_b(spec, geom, pc, kc, packs.b_pack);
        for (jr, b_panel) in packs.b_pack.chunks_exact(kc * NR).enumerate() {
            let (b_panel, _) = b_panel.as_chunks::<NR>();
            for (ir, a_panel) in packs.a_pack.chunks_exact(kc * MR).enumerate() {
                let (a_panel, _) = a_panel.as_chunks::<MR>();
                let c = &mut tile[ir * MR * np + jr * NR..];
                match spec.order {
                    Order::Serial => micro_serial(a_panel, b_panel, c, np),
                    Order::Fused => micro_fused(a_panel, b_panel, c, np),
                }
            }
        }
        pc += kc;
    }
}

/// Pack `op(A)[i0..i0+mt, pc..pc+kc]` as micro-panels of `kc x MR`, rows past
/// `mt` zero-padded. Every element of the used length is rewritten.
fn pack_a(spec: &Spec<'_>, geom: &Geom, pc: usize, kc: usize, pack: &mut Vec<f64>) {
    pack.clear();
    pack.resize(geom.mp * kc, 0.0);
    let data = spec.a.data;
    for (ir, panel) in pack.chunks_exact_mut(kc * MR).enumerate() {
        let rows = MR.min(geom.mt - ir * MR);
        for r in 0..rows {
            let i = geom.i0 + ir * MR + r;
            match spec.op_a {
                Op::N => {
                    let src = &data[spec.a_index(i, pc)..][..kc];
                    for (dst, &s) in panel.chunks_exact_mut(MR).zip(src) {
                        dst[r] = s;
                    }
                }
                Op::T => {
                    for (p, dst) in panel.chunks_exact_mut(MR).enumerate() {
                        dst[r] = data[spec.a_index(i, pc + p)];
                    }
                }
            }
        }
    }
}

/// Pack `op(B)[pc..pc+kc, j0..j0+nt]` as micro-panels of `kc x NR`, columns
/// past `nt` zero-padded.
fn pack_b(spec: &Spec<'_>, geom: &Geom, pc: usize, kc: usize, pack: &mut Vec<f64>) {
    pack.clear();
    pack.resize(geom.np * kc, 0.0);
    let data = spec.b.data;
    for (jr, panel) in pack.chunks_exact_mut(kc * NR).enumerate() {
        let j = geom.j0 + jr * NR;
        let cols = NR.min(geom.nt - jr * NR);
        match spec.op_b {
            Op::N => {
                for (p, dst) in panel.chunks_exact_mut(NR).enumerate() {
                    let start = spec.b_index(pc + p, j);
                    dst[..cols].copy_from_slice(&data[start..start + cols]);
                }
            }
            Op::T => {
                for col in 0..cols {
                    let src = &data[spec.b_index(pc, j + col)..][..kc];
                    for (dst, &s) in panel.chunks_exact_mut(NR).zip(src) {
                        dst[col] = s;
                    }
                }
            }
        }
    }
}

fn load_tile(c: &[f64], ldc: usize) -> [[f64; NR]; MR] {
    let mut acc = [[0.0; NR]; MR];
    for (i, row) in acc.iter_mut().enumerate() {
        row.copy_from_slice(&c[i * ldc..i * ldc + NR]);
    }
    acc
}

fn store_tile(acc: &[[f64; NR]; MR], c: &mut [f64], ldc: usize) {
    for (i, row) in acc.iter().enumerate() {
        c[i * ldc..i * ldc + NR].copy_from_slice(row);
    }
}

/// Register-tile kernel, [`Order::Serial`]: `acc = acc + a * b` per term.
#[inline(never)]
fn micro_serial(a: &[[f64; MR]], b: &[[f64; NR]], c: &mut [f64], ldc: usize) {
    let mut acc = load_tile(c, ldc);
    for (ap, bp) in a.iter().zip(b) {
        for (row, &ai) in acc.iter_mut().zip(ap) {
            for (x, &bj) in row.iter_mut().zip(bp) {
                *x += ai * bj;
            }
        }
    }
    store_tile(&acc, c, ldc);
}

/// Register-tile kernel, [`Order::Fused`]: `acc = a.mul_add(b, acc)` per term.
#[inline(never)]
fn micro_fused(a: &[[f64; MR]], b: &[[f64; NR]], c: &mut [f64], ldc: usize) {
    let mut acc = load_tile(c, ldc);
    for (ap, bp) in a.iter().zip(b) {
        for (row, &ai) in acc.iter_mut().zip(ap) {
            for (x, &bj) in row.iter_mut().zip(bp) {
                *x = ai.mul_add(bj, *x);
            }
        }
    }
    store_tile(&acc, c, ldc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::dot_real;

    /// Deterministic values spanning many decades with both signs, so that any
    /// change of summation order changes the last bits.
    fn data(len: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let mantissa = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                let exponent = i32::try_from((s >> 3) % 17).expect("small") - 8;
                mantissa * 10f64.powi(exponent)
            })
            .collect()
    }

    /// Stored operand of `op(X)` = `rows x cols`, with an `ld` padded by `pad`.
    struct Operand {
        data: Vec<f64>,
        stored_rows: usize,
        stored_cols: usize,
        ld: usize,
        op: Op,
    }

    impl Operand {
        fn new(op: Op, rows: usize, cols: usize, pad: usize, seed: u64) -> Self {
            let (stored_rows, stored_cols) = match op {
                Op::N => (rows, cols),
                Op::T => (cols, rows),
            };
            let ld = stored_cols + pad;
            Self {
                data: data(stored_rows * ld, seed),
                stored_rows,
                stored_cols,
                ld,
                op,
            }
        }

        fn view(&self) -> MatRef<'_> {
            MatRef::new(&self.data, self.stored_rows, self.stored_cols, self.ld).expect("view")
        }

        /// `op(X)(i, j)`.
        fn at(&self, i: usize, j: usize) -> f64 {
            match self.op {
                Op::N => self.data[i * self.ld + j],
                Op::T => self.data[j * self.ld + i],
            }
        }
    }

    /// Naive triple loop following the documented chain for `k <= TILE`.
    fn reference(
        order: Order,
        mode: Mode,
        a: &Operand,
        b: &Operand,
        c: &mut [f64],
        (m, n, k, ldc): (usize, usize, usize, usize),
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut acc = match mode {
                    Mode::Overwrite => 0.0,
                    Mode::Accumulate => c[i * ldc + j],
                };
                for p in 0..k {
                    acc = match order {
                        Order::Serial => acc + a.at(i, p) * b.at(p, j),
                        Order::Fused => a.at(i, p).mul_add(b.at(p, j), acc),
                    };
                }
                c[i * ldc + j] = acc;
            }
        }
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn run(
        par: bool,
        order: Order,
        mode: Mode,
        a: &Operand,
        b: &Operand,
        c: &mut [f64],
        (m, n, ldc): (usize, usize, usize),
    ) {
        let cv = MatMut::new(c, m, n, ldc).expect("c view");
        let f = if par { gemm_par } else { gemm };
        f(order, mode, a.op, a.view(), b.op, b.view(), cv).expect("gemm");
    }

    const OPS: [(Op, Op); 4] = [
        (Op::N, Op::N),
        (Op::N, Op::T),
        (Op::T, Op::N),
        (Op::T, Op::T),
    ];

    #[test]
    fn matches_naive_chain_bitwise_for_both_orders_ops_shapes_strides_and_modes() {
        let shapes = [
            (1, 1, 1),
            (1, 1, 0),
            (0, 3, 2),
            (3, 0, 2),
            (5, 7, 0),
            (3, 5, 7),
            (MR + 1, NR + 1, 3),
            (MR - 1, NR - 1, KC + 1),
            (TILE_M + 3, TILE_N + 5, 9),
            (17, 29, 2 * KC + 13),
        ];
        let mut case = 0u64;
        for &(m, n, k) in &shapes {
            for &(op_a, op_b) in &OPS {
                for pad in [0, 3] {
                    for order in [Order::Serial, Order::Fused] {
                        for mode in [Mode::Overwrite, Mode::Accumulate] {
                            case += 1;
                            let a = Operand::new(op_a, m, k, pad, case);
                            let b = Operand::new(op_b, k, n, pad, case + 1000);
                            let ldc = n + pad;
                            let len = if m == 0 { 0 } else { (m - 1) * ldc + n };
                            let init = data(len, case + 2000);
                            let mut want = init.clone();
                            reference(order, mode, &a, &b, &mut want, (m, n, k, ldc));
                            let mut got = init.clone();
                            run(false, order, mode, &a, &b, &mut got, (m, n, ldc));
                            assert_eq!(
                                bits(&got),
                                bits(&want),
                                "m={m} n={n} k={k} {op_a:?}{op_b:?} pad={pad} {order:?} {mode:?}"
                            );
                            // Stride padding between rows is untouched.
                            for i in 0..m.saturating_sub(1) {
                                for j in n..ldc {
                                    let x = i * ldc + j;
                                    assert_eq!(got[x].to_bits(), init[x].to_bits());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn orders_really_differ_and_overwrite_starts_at_positive_zero() {
        // A guard that the reference comparison can tell the orders apart, i.e.
        // nothing contracted the serial chain into fused multiply-adds.
        let (m, n, k) = (9, 11, 40);
        let a = Operand::new(Op::N, m, k, 0, 1);
        let b = Operand::new(Op::N, k, n, 0, 2);
        let mut serial = vec![0.0; m * n];
        let mut fused = vec![0.0; m * n];
        run(
            false,
            Order::Serial,
            Mode::Overwrite,
            &a,
            &b,
            &mut serial,
            (m, n, n),
        );
        run(
            false,
            Order::Fused,
            Mode::Overwrite,
            &a,
            &b,
            &mut fused,
            (m, n, n),
        );
        assert_ne!(bits(&serial), bits(&fused));

        // 0.0 + (-0.0) = +0.0, as in `dot_real`.
        let neg = MatRef::new(&[-1.0], 1, 1, 1).expect("view");
        let zero = MatRef::new(&[0.0], 1, 1, 1).expect("view");
        for order in [Order::Serial, Order::Fused] {
            let mut c = [f64::NAN];
            gemm(
                order,
                Mode::Overwrite,
                Op::N,
                neg,
                Op::N,
                zero,
                MatMut::new(&mut c, 1, 1, 1).expect("view"),
            )
            .expect("gemm");
            assert_eq!(c[0].to_bits(), 0.0f64.to_bits(), "{order:?}");
        }
    }

    #[test]
    fn serial_matches_dot_real_bitwise_within_and_across_reduce_tiles() {
        for (m, n, k) in [
            (3, 5, 1),
            (4, 9, 1000),
            (5, 3, TILE),
            (6, 10, TILE + 1),
            (5, 7, 2500),
        ] {
            for &(op_a, op_b) in &OPS {
                let a = Operand::new(op_a, m, k, 2, (m * k) as u64);
                let b = Operand::new(op_b, k, n, 1, (n * k + 7) as u64);
                let init = data(m * n, 99);
                for mode in [Mode::Overwrite, Mode::Accumulate] {
                    let mut got = init.clone();
                    run(false, Order::Serial, mode, &a, &b, &mut got, (m, n, n));
                    for i in 0..m {
                        let row: Vec<f64> = (0..k).map(|p| a.at(i, p)).collect();
                        for j in 0..n {
                            let col: Vec<f64> = (0..k).map(|p| b.at(p, j)).collect();
                            let d = dot_real(&row, &col);
                            let want = match mode {
                                Mode::Overwrite => d,
                                // For k <= TILE the chain starts at c; beyond,
                                // the tree is formed first and added last.
                                Mode::Accumulate if k <= TILE => {
                                    let mut acc = init[i * n + j];
                                    for p in 0..k {
                                        acc += row[p] * col[p];
                                    }
                                    acc
                                }
                                Mode::Accumulate => init[i * n + j] + d,
                            };
                            assert_eq!(
                                got[i * n + j].to_bits(),
                                want.to_bits(),
                                "m={m} n={n} k={k} {op_a:?}{op_b:?} {mode:?} ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_is_bitwise_identical_to_serial_for_any_pool_size() {
        // Several units in both directions, plus a k > TILE serial tree.
        for (m, n, k) in [
            (2 * TILE_M + 5, TILE_N + 9, 70),
            (13, 2 * TILE_N + 3, TILE + 300),
        ] {
            for &(op_a, op_b) in &[(Op::N, Op::N), (Op::T, Op::T)] {
                let a = Operand::new(op_a, m, k, 1, 5);
                let b = Operand::new(op_b, k, n, 2, 6);
                let ldc = n + 1;
                let init = data((m - 1) * ldc + n, 7);
                for order in [Order::Serial, Order::Fused] {
                    for mode in [Mode::Overwrite, Mode::Accumulate] {
                        let mut want = init.clone();
                        run(false, order, mode, &a, &b, &mut want, (m, n, ldc));
                        for threads in [1, 2, 3, 8] {
                            let pool = rayon::ThreadPoolBuilder::new()
                                .num_threads(threads)
                                .build()
                                .expect("pool");
                            let mut got = init.clone();
                            pool.install(|| run(true, order, mode, &a, &b, &mut got, (m, n, ldc)));
                            assert_eq!(
                                bits(&got),
                                bits(&want),
                                "m={m} n={n} k={k} {order:?} {mode:?} threads={threads}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shape_and_stride_errors_are_numeric() {
        let buf = vec![0.0; 12];
        assert!(matches!(
            MatRef::new(&buf, 3, 4, 3),
            Err(QError::Numeric { .. })
        ));
        assert!(matches!(
            MatRef::new(&buf, 4, 4, 4),
            Err(QError::Numeric { .. })
        ));
        assert!(MatRef::new(&buf, 3, 4, 4).is_ok());
        assert!(MatRef::new(&buf, 2, 3, 5).is_ok());
        assert!(MatRef::new(&[], 0, 5, 5).is_ok());
        assert!(matches!(
            MatRef::new(&buf, usize::MAX, 2, usize::MAX),
            Err(QError::Numeric { .. })
        ));
        let a = MatRef::new(&buf, 3, 4, 4).expect("a");
        let mut out = vec![0.0; 9];
        let c = MatMut::new(&mut out, 3, 3, 3).expect("c");
        // op(A) 3x4 * op(A) 3x4: inner dimensions disagree.
        assert!(matches!(
            gemm(Order::Fused, Mode::Overwrite, Op::N, a, Op::N, a, c),
            Err(QError::Numeric { .. })
        ));
        let c = MatMut::new(&mut out, 3, 3, 3).expect("c");
        assert!(gemm(Order::Fused, Mode::Overwrite, Op::N, a, Op::T, a, c).is_ok());
        let c = MatMut::new(&mut out, 3, 2, 3).expect("c");
        assert!(matches!(
            gemm_par(Order::Serial, Mode::Accumulate, Op::N, a, Op::T, a, c),
            Err(QError::Numeric { .. })
        ));
    }
}
