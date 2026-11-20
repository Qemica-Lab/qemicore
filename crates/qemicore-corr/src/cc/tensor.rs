//! A dense tensor and the one contraction every coupled-cluster term is written in.
//!
//! The amplitude equations are some sixty contractions of two tensors each.
//! Written as loops they are sixty chances to transpose an index; written as
//! labelled contractions — `contract(L, "kcld", tau, "ilcd", "ki")` — each
//! line can be read against the equation it implements, and the index
//! bookkeeping is done once, here.
//!
//! # How a contraction is evaluated
//!
//! Labels that appear in both operands are summed; the rest must appear
//! exactly once in the output. The first operand is brought to the layout
//! `[free…, summed…]`, the second to `[summed…, free…]`, and the two are
//! multiplied as matrices by the tensor crate's blocked kernel
//! ([`qemicore_tensor::gemm`]). A permutation that is the identity is not
//! copied, which is what lets the `v⁴` particle block be contracted in place:
//! it is stored in the layout its one contraction wants.
//!
//! # Determinism
//!
//! Every element of a product is one chain over the contracted index in
//! ascending order, in the order [`ORDER`] names. The kernel
//! splits the output into tiles of a fixed size, each written by one task,
//! so every element is the same sequence of operations whatever the thread
//! count; the row blocks this module cuts a large product into, and the
//! size below which it stays on the calling thread, decide only where the
//! cancellation checks fall.
//!
//! Until 2026-11 the product was a row-by-row loop, `acc += a·b` with a
//! separate multiply and add. It is kept as `reference::product` for the
//! tests, which hold the kernel to it term by term.

use std::borrow::Cow;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};

/// The summation order of every coupled-cluster matrix product: one fused
/// multiply-add per term, the contracted index ascending.
///
/// Part of the reproducibility identity of every coupled-cluster energy, as
/// [`qemicore_tensor::reduce::TILE`] is of a reduction: changing it moves
/// the last bits of all of them.
pub(super) const ORDER: Order = Order::Fused;

/// Products of fewer multiply-adds than this run on the calling thread:
/// below it the hand-off to the pool costs more than the product. The
/// result is the same either way.
const SERIAL_BELOW: usize = 1 << 16;

/// Multiply-adds between two cancellation checks of one large product.
const CHECK_EVERY: usize = 1 << 30;

/// Output rows per kernel work unit: row blocks are cut at multiples of it
/// so that a block is whole units.
const UNIT_ROWS: usize = 96;

/// A dense real tensor in row-major order: the last index runs fastest.
#[derive(Debug, Clone)]
pub(super) struct Tensor {
    dims: Vec<usize>,
    data: Vec<f64>,
}

/// A label mismatch is a programming error in this crate, never bad input.
fn bug(message: String) -> QError {
    QError::Internal {
        location: "corr/cc/tensor".into(),
        message,
    }
}

impl Tensor {
    /// A tensor of zeros.
    pub(super) fn zeros(dims: &[usize]) -> Self {
        Self {
            dims: dims.to_vec(),
            data: vec![0.0; dims.iter().product()],
        }
    }

    /// Wrap existing storage.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the storage does not match the shape.
    pub(super) fn from_data(dims: &[usize], data: Vec<f64>) -> Result<Self> {
        if dims.iter().product::<usize>() != data.len() {
            return Err(bug(format!("{} elements for shape {dims:?}", data.len())));
        }
        Ok(Self {
            dims: dims.to_vec(),
            data,
        })
    }

    /// The elements, row-major.
    pub(super) fn data(&self) -> &[f64] {
        &self.data
    }

    /// The elements, row-major, mutably.
    pub(super) fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Element of a two-index tensor.
    #[cfg(test)]
    pub(super) fn at2(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.dims[1] + j]
    }

    /// Element of a four-index tensor.
    pub(super) fn at4(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        self.data[((i * self.dims[1] + j) * self.dims[2] + k) * self.dims[3] + l]
    }

    /// Largest magnitude, zero for an empty tensor.
    pub(super) fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
    }

    /// `self += factor · other`, elementwise, for two tensors of one layout.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the shapes differ.
    pub(super) fn add(&mut self, factor: f64, other: &Self) -> Result<()> {
        if self.dims != other.dims {
            return Err(bug(format!(
                "adding shape {:?} to shape {:?}",
                other.dims, self.dims
            )));
        }
        for (acc, x) in self.data.iter_mut().zip(&other.data) {
            *acc += factor * x;
        }
        Ok(())
    }

    /// The same tensor with its axes reordered: `from` names the axes as
    /// stored, `to` the order wanted, so `t.permuted("iajb", "ijab")` returns
    /// `out[i,j,a,b] = t[i,a,j,b]`.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the labels are not a permutation of
    /// one another or do not match the rank.
    pub(super) fn permuted(&self, from: &str, to: &str) -> Result<Self> {
        let axes = axes_of(from.as_bytes(), to.as_bytes(), self.dims.len())?;
        Ok(permute(self, &axes))
    }
}

/// For each label of `to`, its position in `from`.
fn axes_of(from: &[u8], to: &[u8], rank: usize) -> Result<Vec<usize>> {
    let describe = || {
        format!(
            "labels {:?} -> {:?} for rank {rank}",
            String::from_utf8_lossy(from),
            String::from_utf8_lossy(to)
        )
    };
    if from.len() != rank || to.len() != rank {
        return Err(bug(describe()));
    }
    let mut seen = vec![false; rank];
    let mut axes = Vec::with_capacity(rank);
    for label in to {
        let Some(axis) = from.iter().position(|l| l == label) else {
            return Err(bug(describe()));
        };
        if std::mem::replace(&mut seen[axis], true) {
            return Err(bug(describe()));
        }
        axes.push(axis);
    }
    Ok(axes)
}

/// Reorder axes: output axis `d` is source axis `axes[d]`.
fn permute(source: &Tensor, axes: &[usize]) -> Tensor {
    let rank = axes.len();
    let dims: Vec<usize> = axes.iter().map(|&axis| source.dims[axis]).collect();
    let mut out = Tensor::zeros(&dims);
    if out.data.is_empty() || rank == 0 {
        out.data.clone_from(&source.data);
        return out;
    }
    // Row-major strides of the source, then the stride each *output* axis
    // takes through the source.
    let mut strides = vec![1; rank];
    for axis in (0..rank - 1).rev() {
        strides[axis] = strides[axis + 1] * source.dims[axis + 1];
    }
    let step: Vec<usize> = axes.iter().map(|&axis| strides[axis]).collect();
    let last = rank - 1;
    let mut index = vec![0_usize; rank];
    let mut base = 0_usize;
    for row in out.data.chunks_mut(dims[last]) {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = source.data[base + j * step[last]];
        }
        // Odometer over the leading axes.
        let mut axis = last;
        while axis > 0 {
            axis -= 1;
            index[axis] += 1;
            base += step[axis];
            if index[axis] < dims[axis] {
                break;
            }
            base -= step[axis] * dims[axis];
            index[axis] = 0;
        }
    }
    out
}

/// `out[m × n] = a[m × k] · b[k × n]` by the blocked kernel, in [`ORDER`].
///
/// A large product is cut into blocks of output rows with a cancellation
/// check before each; the cut does not touch any element's chain.
///
/// # Errors
/// Propagates cancellation.
pub(super) fn product(
    ctx: &Ctx,
    m: usize,
    k: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    #[cfg(test)]
    {
        if reference::active() {
            return reference::product(ctx, m, k, n, a, b);
        }
    }
    let mut out = vec![0.0; m * n];
    if out.is_empty() || k == 0 {
        return Ok(out);
    }
    let right = MatRef::new(b, k, n, n)?;
    if m.saturating_mul(k).saturating_mul(n) < SERIAL_BELOW {
        let left = MatRef::new(a, m, k, k)?;
        let target = MatMut::new(&mut out, m, n, n)?;
        gemm::gemm(ORDER, Mode::Overwrite, Op::N, left, Op::N, right, target)?;
        return Ok(out);
    }
    let rows = (CHECK_EVERY / k.saturating_mul(n))
        .max(1)
        .next_multiple_of(UNIT_ROWS);
    in_row_blocks(ctx, [k, n], a, right, rows, &mut out)?;
    Ok(out)
}

/// `out = a · right` on the pool, `rows` output rows at a time with a
/// cancellation check before each block. `a` is `[rows of out] × k` and
/// `right` is `k × n`; neither extent is zero.
fn in_row_blocks(
    ctx: &Ctx,
    [k, n]: [usize; 2],
    a: &[f64],
    right: MatRef<'_>,
    rows: usize,
    out: &mut [f64],
) -> Result<()> {
    for (block, target) in out.chunks_mut(rows * n).enumerate() {
        ctx.check_cancelled()?;
        let count = target.len() / n;
        let left = MatRef::new(&a[block * rows * k..], count, k, k)?;
        let target = MatMut::new(target, count, n, n)?;
        gemm::gemm_par(ORDER, Mode::Overwrite, Op::N, left, Op::N, right, target)?;
    }
    Ok(())
}

/// The kernels as they were before they moved onto the blocked product, and
/// the switch that makes a whole calculation run on them.
///
/// The switch is a thread-local that only the workers of a pool built by
/// [`run`] have set, so a calculation inside `run` is on the former kernels
/// from end to end while every other test in the process is untouched.
#[cfg(test)]
pub(in crate::cc) mod reference {
    use std::cell::Cell;

    use qemicore_common::Result;
    use qemicore_common::ctx::Ctx;
    use rayon::prelude::*;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether the calling thread is to use the former kernels.
    pub(in crate::cc) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }

    /// Run `work` on a pool of `threads` workers that all use the former
    /// kernels.
    pub(in crate::cc) fn run<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(|_| ACTIVE.with(|active| active.set(true)))
            .build()
            .expect("pool")
            .install(work)
    }

    /// A stream of numbers in `(−1, 1)`, the same for the same seed: the
    /// random tensors the kernels are compared on.
    pub(in crate::cc) fn noise(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// `count` numbers from `next`.
    pub(in crate::cc) fn draw(next: &mut impl FnMut() -> f64, count: usize) -> Vec<f64> {
        (0..count).map(|_| next()).collect()
    }

    /// The largest difference between two arrays of one length, relative to
    /// the largest magnitude in `former`; zero for two empty arrays.
    pub(in crate::cc) fn gap(blocked: &[f64], former: &[f64]) -> f64 {
        assert_eq!(blocked.len(), former.len());
        let scale = former.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = blocked
            .iter()
            .zip(former)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        if scale > 0.0 { worst / scale } else { worst }
    }

    /// Largest [`gap`] a blocked kernel may show against the loop it
    /// replaced: the two differ by the rounding of at most a few thousand
    /// terms of one sign-mixed sum.
    pub(in crate::cc) const KERNEL_AGREEMENT: f64 = 1e-12;

    /// `out[m × n] = a[m × k] · b[k × n]`, one task per output row, the
    /// contracted index summed in ascending order with a separate multiply
    /// and add: the product every contraction used until 2026-11.
    pub(in crate::cc) fn product(
        ctx: &Ctx,
        m: usize,
        k: usize,
        n: usize,
        a: &[f64],
        b: &[f64],
    ) -> Result<Vec<f64>> {
        ctx.check_cancelled()?;
        let mut out = vec![0.0; m * n];
        if out.is_empty() || k == 0 {
            return Ok(out);
        }
        out.par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(row, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                for (kk, &x) in a[row * k..(row + 1) * k].iter().enumerate() {
                    for (acc, y) in slab.iter_mut().zip(&b[kk * n..(kk + 1) * n]) {
                        *acc += x * y;
                    }
                }
                Ok(())
            })?;
        Ok(out)
    }
}

/// `out[labels_out] = Σ a[labels_a] · b[labels_b]`, summed over the labels the
/// two operands share.
///
/// Every shared label is summed and must be absent from the output; every
/// other label must appear in the output exactly once. That is a tensor
/// contraction in the strict sense — no traces, no elementwise products — and
/// it is all the amplitude equations need.
///
/// # Errors
/// Returns [`QError::Internal`] for labels that do not describe such a
/// contraction or disagree with the operands' shapes, and
/// [`QError::Cancelled`] on cancellation.
pub(super) fn contract(
    ctx: &Ctx,
    a: &Tensor,
    labels_a: &str,
    b: &Tensor,
    labels_b: &str,
    labels_out: &str,
) -> Result<Tensor> {
    let (la, lb, lo) = (
        labels_a.as_bytes(),
        labels_b.as_bytes(),
        labels_out.as_bytes(),
    );
    let describe = || format!("contraction {labels_a},{labels_b}->{labels_out}");
    if la.len() != a.dims.len() || lb.len() != b.dims.len() || lo.is_empty() {
        return Err(bug(describe()));
    }
    let summed: Vec<u8> = la.iter().copied().filter(|l| lb.contains(l)).collect();
    let free_a: Vec<u8> = la.iter().copied().filter(|l| !lb.contains(l)).collect();
    let free_b: Vec<u8> = lb.iter().copied().filter(|l| !la.contains(l)).collect();
    if summed.iter().any(|l| lo.contains(l)) || lo.len() != free_a.len() + free_b.len() {
        return Err(bug(describe()));
    }

    let order_a: Vec<u8> = free_a.iter().chain(&summed).copied().collect();
    let order_b: Vec<u8> = summed.iter().chain(&free_b).copied().collect();
    let left = arranged(a, la, &order_a)?;
    let right = arranged(b, lb, &order_b)?;
    let extent =
        |dims: &[usize], range: std::ops::Range<usize>| -> usize { dims[range].iter().product() };
    let m = extent(&left.dims, 0..free_a.len());
    let k = extent(&left.dims, free_a.len()..la.len());
    let n = extent(&right.dims, summed.len()..lb.len());
    if left.dims[free_a.len()..] != right.dims[..summed.len()] {
        return Err(bug(format!(
            "{}: summed extents {:?} and {:?} disagree",
            describe(),
            &left.dims[free_a.len()..],
            &right.dims[..summed.len()]
        )));
    }

    let product = product(ctx, m, k, n, &left.data, &right.data)?;
    let dims: Vec<usize> = left.dims[..free_a.len()]
        .iter()
        .chain(&right.dims[summed.len()..])
        .copied()
        .collect();
    let result = Tensor::from_data(&dims, product)?;
    let natural: Vec<u8> = free_a.iter().chain(&free_b).copied().collect();
    if natural == lo {
        return Ok(result);
    }
    let axes = axes_of(&natural, lo, natural.len())?;
    Ok(permute(&result, &axes))
}

/// The tensor in the axis order `to`, borrowed when it is already there.
fn arranged<'a>(tensor: &'a Tensor, from: &[u8], to: &[u8]) -> Result<Cow<'a, Tensor>> {
    if from == to {
        return Ok(Cow::Borrowed(tensor));
    }
    let axes = axes_of(from, to, tensor.dims.len())?;
    Ok(Cow::Owned(permute(tensor, &axes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tensor whose elements are all distinct and none a simple function of
    /// another, so a transposed index cannot hide.
    fn filled(dims: &[usize], seed: f64) -> Tensor {
        let mut t = Tensor::zeros(dims);
        for (n, x) in t.data_mut().iter_mut().enumerate() {
            *x = (seed + 0.37 * n as f64).sin();
        }
        t
    }

    #[test]
    fn a_permutation_moves_each_element_to_the_named_place() {
        let t = filled(&[2, 3, 4, 5], 0.1);
        let p = t.permuted("iajb", "bjia").expect("permutation");
        assert_eq!(p.dims, vec![5, 4, 2, 3]);
        for i in 0..2 {
            for a in 0..3 {
                for j in 0..4 {
                    for b in 0..5 {
                        assert_eq!(p.at4(b, j, i, a).to_bits(), t.at4(i, a, j, b).to_bits());
                    }
                }
            }
        }
        let back = p.permuted("bjia", "iajb").expect("inverse");
        assert_eq!(back.data, t.data);
    }

    /// The contraction against the sum it abbreviates, written out as loops
    /// over every index with no reordering at all.
    #[test]
    fn a_contraction_is_the_sum_over_the_shared_labels() {
        let ctx = Ctx::new();
        let (o, v) = (2, 3);
        let g = filled(&[o, v, o, v], 0.3);
        let t = filled(&[o, o, v, v], 1.7);
        let got = contract(&ctx, &g, "kcld", &t, "ilcd", "ki").expect("contraction");
        assert_eq!(got.dims, vec![o, o]);
        for k in 0..o {
            for i in 0..o {
                let mut want = 0.0;
                for c in 0..v {
                    for l in 0..o {
                        for d in 0..v {
                            want += g.at4(k, c, l, d) * t.at4(i, l, c, d);
                        }
                    }
                }
                assert!((got.at2(k, i) - want).abs() < 1e-14, "k={k} i={i}");
            }
        }

        // Free labels on both sides, output order unlike either operand's.
        let w = filled(&[o, v, o, v], 2.9);
        let got = contract(&ctx, &w, "iakc", &t, "kjcb", "ijab").expect("contraction");
        assert_eq!(got.dims, vec![o, o, v, v]);
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let mut want = 0.0;
                        for k in 0..o {
                            for c in 0..v {
                                want += w.at4(i, a, k, c) * t.at4(k, j, c, b);
                            }
                        }
                        assert!((got.at4(i, j, a, b) - want).abs() < 1e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn a_matrix_times_a_tensor_keeps_the_tensor_s_other_axes() {
        let ctx = Ctx::new();
        let (o, v) = (2, 3);
        let f = filled(&[v, v], 0.5);
        let t = filled(&[o, o, v, v], 0.9);
        let got = contract(&ctx, &f, "ac", &t, "ijcb", "ijab").expect("contraction");
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let mut want = 0.0;
                        for c in 0..v {
                            want += f.at2(a, c) * t.at4(i, j, c, b);
                        }
                        assert!((got.at4(i, j, a, b) - want).abs() < 1e-14);
                    }
                }
            }
        }
    }

    /// The blocked product against the row loop it replaced, on shapes on
    /// both sides of every switch: one row, one column, a sum longer than a
    /// reduction tile, products below and above the size that goes to the
    /// pool, and outputs of more than one kernel tile each way.
    #[test]
    fn the_blocked_product_agrees_with_the_loop_it_replaced() {
        let ctx = Ctx::new();
        let mut next = reference::noise(7);
        for (m, k, n) in [
            (1, 1, 1),
            (3, 5, 1),
            (1, 7, 4),
            (5, 4, 9),
            (16, 1100, 16),
            (40, 37, 53),
            (130, 20, 150),
        ] {
            let a = reference::draw(&mut next, m * k);
            let b = reference::draw(&mut next, k * n);
            let blocked = product(&ctx, m, k, n, &a, &b).expect("blocked");
            let former = reference::product(&ctx, m, k, n, &a, &b).expect("former");
            let gap = reference::gap(&blocked, &former);
            assert!(gap <= reference::KERNEL_AGREEMENT, "{m}x{k}x{n}: {gap:e}");
            assert!(former.iter().any(|x| *x != 0.0));
        }
    }

    /// A whole contraction on a pool of the former kernels is the same
    /// contraction, to rounding: the switch reaches the product.
    #[test]
    fn a_contraction_on_the_former_kernels_agrees_to_rounding() {
        let ctx = Ctx::new();
        let (o, v) = (3, 7);
        let g = filled(&[o, v, v, v], 0.3);
        let t = filled(&[o, o, v, v], 1.7);
        let blocked = contract(&ctx, &g, "kcbd", &t, "ijcd", "kbij").expect("blocked");
        let former =
            reference::run(2, || contract(&ctx, &g, "kcbd", &t, "ijcd", "kbij")).expect("former");
        let gap = reference::gap(blocked.data(), former.data());
        assert!(gap <= reference::KERNEL_AGREEMENT, "{gap:e}");
        // The two are different arithmetic, not one code path run twice.
        assert!(
            blocked
                .data()
                .iter()
                .zip(former.data())
                .any(|(x, y)| x.to_bits() != y.to_bits())
        );
    }

    #[test]
    fn a_product_is_the_same_bits_on_one_two_and_eight_threads() {
        let ctx = Ctx::new();
        let mut next = reference::noise(11);
        // Several kernel tiles each way and a sum longer than one panel.
        let (m, k, n) = (210, 300, 270);
        let a = reference::draw(&mut next, m * k);
        let b = reference::draw(&mut next, k * n);
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| product(&ctx, m, k, n, &a, &b).expect("product"))
        };
        let one = on(1);
        for threads in [2, 8] {
            let many = on(threads);
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{threads} threads"
            );
        }
        // And the same again: nothing in it depends on the run.
        assert!(
            one.iter()
                .zip(&on(1))
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }

    /// A product cut into several row blocks, the last one short, is the
    /// product in one block to the bit: the cut decides where cancellation
    /// is checked and nothing else. The blocks a real product is cut into
    /// hold 2³⁰ multiply-adds each; here they are a kernel tile of rows.
    #[test]
    fn row_blocks_do_not_change_a_product() {
        let ctx = Ctx::new();
        let mut next = reference::noise(31);
        let (m, k, n) = (250, 41, 37);
        let a = reference::draw(&mut next, m * k);
        let b = reference::draw(&mut next, k * n);
        let whole = product(&ctx, m, k, n, &a, &b).expect("one block");
        let right = MatRef::new(&b, k, n, n).expect("view");
        for rows in [UNIT_ROWS, 2 * UNIT_ROWS, 7] {
            let mut cut = vec![f64::NAN; m * n];
            in_row_blocks(&ctx, [k, n], &a, right, rows, &mut cut).expect("blocks");
            assert!(
                whole
                    .iter()
                    .zip(&cut)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{rows} rows per block"
            );
        }
        // A cancelled context stops at the first block.
        ctx.cancel_token().cancel();
        let mut cut = vec![0.0; m * n];
        assert_eq!(
            in_row_blocks(&ctx, [k, n], &a, right, UNIT_ROWS, &mut cut)
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn a_product_with_an_empty_extent_is_empty_or_zero() {
        let ctx = Ctx::new();
        assert!(
            product(&ctx, 0, 3, 2, &[], &[0.5; 6])
                .expect("no rows")
                .is_empty()
        );
        assert!(
            product(&ctx, 2, 3, 0, &[0.5; 6], &[])
                .expect("no columns")
                .is_empty()
        );
        let nothing_summed = product(&ctx, 2, 0, 3, &[], &[]).expect("no terms");
        assert_eq!(nothing_summed, vec![0.0; 6]);
    }

    #[test]
    fn labels_that_are_not_a_contraction_are_an_internal_error() {
        let ctx = Ctx::new();
        let a = filled(&[2, 3], 0.0);
        let b = filled(&[3, 2], 1.0);
        for (la, lb, lo) in [
            ("ia", "aj", "iaj"), // a summed label in the output
            ("ia", "aj", "i"),   // a free label missing
            ("iab", "aj", "ij"), // rank mismatch
            ("ia", "ij", "aj"),  // extents of the summed label disagree
        ] {
            assert_eq!(
                contract(&ctx, &a, la, &b, lb, lo)
                    .expect_err("refused")
                    .code(),
                "INTERNAL",
                "{la},{lb}->{lo}"
            );
        }
        assert_eq!(
            a.permuted("ia", "ii").expect_err("refused").code(),
            "INTERNAL"
        );
    }

    #[test]
    fn a_cancelled_contraction_stops() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let a = filled(&[2, 3], 0.0);
        let b = filled(&[3, 2], 1.0);
        assert_eq!(
            contract(&ctx, &a, "ia", &b, "aj", "ij")
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }
}
