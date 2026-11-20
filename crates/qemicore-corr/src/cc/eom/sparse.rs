//! The labelled contraction of the ground-state code, for tensors that are
//! mostly zero.
//!
//! A closed-shell quantity written over spin orbitals vanishes wherever its
//! indices do not conserve spin: ten of the sixteen spin blocks of an
//! antisymmetrised four-index array are identically zero. The dense
//! contraction in `cc::tensor` multiplies them anyway. This one evaluates
//! the same sum and skips them — every zero element of the first operand,
//! and, when the second operand is sparse enough to be worth indexing,
//! every zero element of that too.
//!
//! The labels follow the equations: `i j k l m n` run over the occupied
//! spin orbitals and `a b c d e f` over the virtual ones, which is how the
//! extent of every index is known here without asking the tensors.
//!
//! # Determinism
//!
//! Each output row is one task and sums over the contracted index in
//! ascending order. Leaving a term out because one of its
//! factors is exactly zero does not change what the others add up to, so
//! the result is the same on every thread count.

use std::borrow::Cow;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use crate::cc::tensor::Tensor;

/// Fraction of non-zero elements below which the second operand is indexed
/// by its non-zeros instead of being read densely.
const SPARSE_BELOW: f64 = 0.6;

fn bug(message: String) -> QError {
    QError::Internal {
        location: "corr/cc/eom/sparse".into(),
        message,
    }
}

/// The second operand by rows, non-zero elements only.
struct Rows {
    /// `starts[k]..starts[k + 1]` indexes row `k`'s entries.
    starts: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
}

impl Rows {
    fn new(data: &[f64], k: usize, n: usize) -> Self {
        let mut starts = Vec::with_capacity(k + 1);
        let mut columns = Vec::new();
        let mut values = Vec::new();
        starts.push(0);
        for row in data.chunks(n.max(1)).take(k) {
            for (column, value) in row.iter().enumerate() {
                if *value != 0.0 {
                    columns.push(column);
                    values.push(*value);
                }
            }
            starts.push(columns.len());
        }
        Self {
            starts,
            columns,
            values,
        }
    }
}

/// `tensor` with its axes in the order `to`, borrowed when already there.
fn arranged<'a>(tensor: &'a Tensor, from: &[u8], to: &[u8]) -> Result<Cow<'a, Tensor>> {
    if from == to {
        return Ok(Cow::Borrowed(tensor));
    }
    let (from, to) = (
        std::str::from_utf8(from).map_err(|_| bug("labels are not ASCII".into()))?,
        std::str::from_utf8(to).map_err(|_| bug("labels are not ASCII".into()))?,
    );
    Ok(Cow::Owned(tensor.permuted(from, to)?))
}

/// `out[labels_out] = Σ a[labels_a] · b[labels_b]` over the labels the two
/// operands share, for `o` occupied and `v` virtual spin orbitals: the
/// contraction of `cc::tensor::contract`, with the zeros skipped.
///
/// # Errors
/// Returns [`QError::Internal`] for labels that do not describe a
/// contraction or disagree with the operands' sizes, and
/// [`QError::Cancelled`] on cancellation.
#[allow(
    clippy::too_many_arguments,
    reason = "two operands, their labels, the output's, and the two extents the labels refer to"
)]
pub(super) fn contract(
    ctx: &Ctx,
    o: usize,
    v: usize,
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
    let extent = |label: u8| -> Result<usize> {
        match label {
            b'i'..=b'n' => Ok(o),
            b'a'..=b'f' => Ok(v),
            _ => Err(bug(format!(
                "{}: label {:?} names no space",
                describe(),
                label as char
            ))),
        }
    };
    let size = |labels: &[u8]| -> Result<usize> {
        let mut product = 1;
        for label in labels {
            product *= extent(*label)?;
        }
        Ok(product)
    };
    let summed: Vec<u8> = la.iter().copied().filter(|l| lb.contains(l)).collect();
    let free_a: Vec<u8> = la.iter().copied().filter(|l| !lb.contains(l)).collect();
    let free_b: Vec<u8> = lb.iter().copied().filter(|l| !la.contains(l)).collect();
    if lo.is_empty()
        || summed.iter().any(|l| lo.contains(l))
        || lo.len() != free_a.len() + free_b.len()
        || a.data().len() != size(la)?
        || b.data().len() != size(lb)?
    {
        return Err(bug(describe()));
    }
    let order_a: Vec<u8> = free_a.iter().chain(&summed).copied().collect();
    let order_b: Vec<u8> = summed.iter().chain(&free_b).copied().collect();
    let left = arranged(a, la, &order_a)?;
    let right = arranged(b, lb, &order_b)?;
    let (m, k, n) = (size(&free_a)?, size(&summed)?, size(&free_b)?);

    ctx.check_cancelled()?;
    let mut product = vec![0.0; m * n];
    if !product.is_empty() && k > 0 {
        let (left, right) = (left.data(), right.data());
        let mut filled = 0_usize;
        for value in right {
            filled += usize::from(*value != 0.0);
        }
        // Counts far below 2⁵³: the ratio is exact enough to compare.
        let sparse = (filled as f64) < SPARSE_BELOW * right.len() as f64;
        let rows = sparse.then(|| Rows::new(right, k, n));
        product
            .par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(row, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                for (kk, &x) in left[row * k..(row + 1) * k].iter().enumerate() {
                    if x == 0.0 {
                        continue;
                    }
                    match &rows {
                        Some(rows) => {
                            let range = rows.starts[kk]..rows.starts[kk + 1];
                            for (column, y) in
                                rows.columns[range.clone()].iter().zip(&rows.values[range])
                            {
                                slab[*column] += x * y;
                            }
                        }
                        None => {
                            for (acc, y) in slab.iter_mut().zip(&right[kk * n..(kk + 1) * n]) {
                                *acc += x * y;
                            }
                        }
                    }
                }
                Ok(())
            })?;
    }

    let natural: Vec<u8> = free_a.iter().chain(&free_b).copied().collect();
    let mut dims = Vec::with_capacity(natural.len());
    for label in &natural {
        dims.push(extent(*label)?);
    }
    let result = Tensor::from_data(&dims, product)?;
    Ok(arranged(&result, &natural, lo)?.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::tensor;

    /// A tensor that is dense, or zero outside a pattern of its flat index.
    fn filled(dims: &[usize], seed: f64, keep_every: usize) -> Tensor {
        let mut t = Tensor::zeros(dims);
        for (n, x) in t.data_mut().iter_mut().enumerate() {
            if n % keep_every == 0 {
                *x = (seed + 0.37 * n as f64).sin();
            }
        }
        t
    }

    /// Dense and sparse operands in every combination, against the dense
    /// contraction, for contractions of each shape the equations use.
    #[test]
    fn the_sum_is_the_dense_contraction_s_whatever_is_zero() {
        let ctx = Ctx::new();
        let (o, v) = (3, 4);
        let extent = |label: u8| if (b'i'..=b'n').contains(&label) { o } else { v };
        for (la, lb, out) in [
            ("mnef", "ijef", "mnij"),
            ("abef", "ijef", "ijab"),
            ("imae", "mbej", "ijab"),
            ("ijae", "be", "ijab"),
            ("me", "imae", "ia"),
            ("maef", "imef", "ia"),
            ("ia", "jb", "ijab"),
            ("ma", "mbij", "abij"),
        ] {
            let dims = |labels: &str| -> Vec<usize> { labels.bytes().map(extent).collect() };
            for (every_a, every_b) in [(1, 1), (3, 1), (1, 4), (3, 4), (7, 5)] {
                let a = filled(&dims(la), 0.3, every_a);
                let b = filled(&dims(lb), 1.7, every_b);
                let got = contract(&ctx, o, v, &a, la, &b, lb, out).expect("sparse");
                let want = tensor::contract(&ctx, &a, la, &b, lb, out).expect("dense");
                assert_eq!(got.data().len(), want.data().len());
                assert!(want.max_abs() > 1e-3, "{la},{lb}->{out}: a trivial case");
                for (x, y) in got.data().iter().zip(want.data()) {
                    assert!((x - y).abs() < 1e-14, "{la},{lb}->{out}");
                }
            }
        }
    }

    #[test]
    fn labels_that_do_not_fit_are_an_internal_error_and_cancellation_stops() {
        let ctx = Ctx::new();
        let (o, v) = (2, 3);
        let a = filled(&[o, v], 0.0, 1);
        let b = filled(&[v, o], 1.0, 1);
        for (la, lb, out) in [
            ("ia", "aj", "iaj"), // a summed label in the output
            ("ia", "aj", "i"),   // a free label missing
            ("ij", "aj", "ia"),  // the labels claim another shape
            ("ix", "xj", "ij"),  // a label that names no space
        ] {
            assert_eq!(
                contract(&ctx, o, v, &a, la, &b, lb, out)
                    .expect_err("refused")
                    .code(),
                "INTERNAL",
                "{la},{lb}->{out}"
            );
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            contract(&ctx, o, v, &a, "ia", &b, "aj", "ij")
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }
}
