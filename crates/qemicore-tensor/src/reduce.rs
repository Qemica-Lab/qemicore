//! Deterministic reduction — the **only** sanctioned way to sum floats.
//!
//! This is rewrite-class if deferred. The engine promises bitwise-identical
//! results across thread counts, and that property cannot be tested in after the
//! fact: the patterns that break it all produce *plausible* numbers, so the
//! failure is silent until a determinism gate exists — by which time the pattern
//! is spread across every kernel.
//!
//! What is banned workspace-wide, and why:
//!
//! | Pattern | Why it breaks the contract |
//! |---|---|
//! | `par_iter().sum()` / `reduce()` | split tree varies with thread count and load |
//! | atomic float accumulation (CPU and GPU) | order depends on scheduling |
//! | multithreaded BLAS under the task layer | GEMM blocking order varies |
//! | fast-math / reassociation | reorders by definition |
//! | GPU `atomicAdd`; heuristic cuBLAS algorithm choice | non-deterministic selection |
//!
//! The replacement is here: partition into **fixed-size tiles whose count is a
//! pure function of the input length**, never of thread count or available
//! resources; accumulate each tile independently into an index-keyed slot; then
//! combine slots with a deterministic binary tree. Threads may execute tiles in
//! any order and the result is identical, because the *arithmetic* order is
//! fixed by index rather than by completion.

use rayon::prelude::*;

use crate::dual::Real;

/// Fallible, allocation-free sum in the iterator's exact order.
///
/// For streaming contractions whose established arithmetic is a serial fold,
/// not the tiled/tree algorithm of [`sum`]. The caller supplies a deterministic
/// iterator and the initial accumulator (including its signed-zero convention).
/// This never partitions or reassociates terms. Complex and dual scalars retain
/// all components; errors stop evaluation before later terms are requested.
///
/// # Errors
/// Returns the first error produced by the iterator.
pub fn try_sum_in_order<T, E>(
    initial: T,
    terms: impl IntoIterator<Item = Result<T, E>>,
) -> Result<T, E>
where
    T: crate::scalar::Scalar + std::ops::Add<Output = T>,
{
    let mut total = initial;
    for term in terms {
        total = total + term?;
    }
    Ok(total)
}

/// Elements per tile.
///
/// Fixed, and deliberately not tunable at runtime: making it depend on thread
/// count or cache size would make results resource-dependent, which is exactly
/// what the determinism contract forbids. Changing this constant changes the last bits of
/// every result, so it is part of the reproducibility identity and a change to
/// it is a major schema event.
pub const TILE: usize = 1024;

/// Tile count from which the tiles are handed to the thread pool.
///
/// Below it the same tiles are summed on the calling thread, in the same order
/// and folded by the same tree, so the result is the bits the parallel route
/// gives: this constant chooses who runs a tile and never what a tile is. It
/// exists because a reduction just over one tile used to cost a pool dispatch
/// for a few hundred nanoseconds of arithmetic; a matrix product of order
/// 1242 made 1.5 million of them, twenty seconds of scheduling around one
/// second of multiplication.
const PARALLEL_TILES: usize = 64;

/// Deterministic sum of a slice.
///
/// Identical to the bit for any thread count. This is the function every kernel
/// calls; a bare `iter().sum()` over a large slice is also deterministic but is
/// not parallel, and `par_iter().sum()` is parallel but not deterministic.
#[must_use]
pub fn sum(values: &[f64]) -> f64 {
    sum_real(values)
}

/// Scalar-generic deterministic sum, including both channels of a dual number.
/// Uses exactly the same tiles and operation order as [`sum`].
#[must_use]
pub fn sum_real<T: Real>(values: &[T]) -> T {
    if values.len() <= TILE {
        return sum_serial(values);
    }
    // Tile count depends only on input length.
    if values.len() < PARALLEL_TILES * TILE {
        let mut partials = [T::ZERO; PARALLEL_TILES];
        let mut count = 0;
        for tile in values.chunks(TILE) {
            partials[count] = sum_serial(tile);
            count += 1;
        }
        return tree_fold(&partials[..count]);
    }
    let partials: Vec<T> = values.par_chunks(TILE).map(sum_serial).collect();
    // `partials` is index-ordered regardless of completion order; fold it with a
    // fixed binary tree rather than a left fold, for numerical quality and to
    // keep the shape independent of length parity.
    tree_fold(&partials)
}

/// Deterministic dot product, tiled identically to [`sum`].
///
/// # Panics
/// Panics if the slices differ in length.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    dot_real(a, b)
}

/// Scalar-generic deterministic dot product, tiled identically to [`dot`].
/// Differentiates products before accumulation, using the same fixed tree.
///
/// # Panics
/// Panics if the slices differ in length.
#[must_use]
pub fn dot_real<T: Real>(a: &[T], b: &[T]) -> T {
    assert_eq!(
        a.len(),
        b.len(),
        "dot: length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    if a.len() <= TILE {
        return dot_serial(a, b);
    }
    if a.len() < PARALLEL_TILES * TILE {
        let mut partials = [T::ZERO; PARALLEL_TILES];
        let mut count = 0;
        for (x, y) in a.chunks(TILE).zip(b.chunks(TILE)) {
            partials[count] = dot_serial(x, y);
            count += 1;
        }
        return tree_fold(&partials[..count]);
    }
    let partials: Vec<T> = a
        .par_chunks(TILE)
        .zip(b.par_chunks(TILE))
        .map(|(x, y)| dot_serial(x, y))
        .collect();
    tree_fold(&partials)
}

/// Strictly ordered serial sum. The innermost arithmetic, fixed by index.
#[must_use]
fn sum_serial<T: Real>(values: &[T]) -> T {
    let mut acc = T::ZERO;
    for &v in values {
        acc += v;
    }
    acc
}

#[must_use]
fn dot_serial<T: Real>(a: &[T], b: &[T]) -> T {
    let mut acc = T::ZERO;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Pairwise (binary-tree) fold over an index-ordered slice.
///
/// Depends only on `values.len()` and the values themselves, so it is stable
/// across machines and thread counts.
#[must_use]
fn tree_fold<T: Real>(values: &[T]) -> T {
    match values.len() {
        0 => T::ZERO,
        1 => values[0],
        n => {
            let mid = n / 2;
            tree_fold(&values[..mid]) + tree_fold(&values[mid..])
        }
    }
}

/// Index-keyed accumulator for scatter-style reductions (Fock builds, gradient
/// assembly) where contributions arrive in arbitrary order.
///
/// Contributions land in a slot chosen by *index*, never by arrival, so the
/// final combination order is fixed. This is the sanctioned replacement for an
/// atomic-add accumulator.
/// Different slots may be visited in any order. Repeated additions to the same
/// slot and calls to `merge` must retain their order; floating-point addition
/// within a slot is not associative. All channels of a dual scalar are retained.
#[derive(Debug)]
pub struct SlotAccumulator<T: Real = f64> {
    slots: Vec<T>,
}

impl<T: Real> SlotAccumulator<T> {
    /// A zeroed accumulator with `n` slots.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            slots: vec![T::ZERO; n],
        }
    }

    /// Add into a slot.
    pub fn add(&mut self, index: usize, value: T) {
        self.slots[index] += value;
    }

    /// Merge another accumulator of equal length, elementwise by index.
    ///
    /// # Panics
    /// Panics if the accumulators differ in length.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(
            self.slots.len(),
            other.slots.len(),
            "merge: slot count mismatch"
        );
        for (a, b) in self.slots.iter_mut().zip(&other.slots) {
            *a += *b;
        }
    }

    /// Deterministic total across slots.
    #[must_use]
    pub fn total(&self) -> T {
        sum_real(&self.slots)
    }

    /// The underlying slots.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::Dual;

    #[test]
    fn dual_reductions_preserve_both_channels_across_threads_and_tiles() {
        for n in [0, 1, TILE - 1, TILE, TILE + 1, 3 * TILE + 7] {
            let values = order_sensitive(n);
            let derivatives: Vec<f64> = values.iter().rev().copied().collect();
            let a: Vec<Dual> = values
                .iter()
                .zip(&derivatives)
                .map(|(&value, &derivative)| Dual { value, derivative })
                .collect();
            let b: Vec<Dual> = a
                .iter()
                .map(|x| Dual {
                    value: 1.0 / x.value,
                    derivative: 0.25,
                })
                .collect();
            let products: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x.value * y.value).collect();
            let product_derivatives: Vec<f64> = a
                .iter()
                .zip(&b)
                .map(|(x, y)| x.derivative * y.value + x.value * y.derivative)
                .collect();
            let expected_sum = (
                sum_serial_tiled_reference(&values),
                sum_serial_tiled_reference(&derivatives),
            );
            let expected_dot = (
                sum_serial_tiled_reference(&products),
                sum_serial_tiled_reference(&product_derivatives),
            );
            for threads in [1, 2, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let (s, d) = pool.install(|| (sum_real(&a), dot_real(&a, &b)));
                assert_eq!(
                    (s.value.to_bits(), s.derivative.to_bits()),
                    (expected_sum.0.to_bits(), expected_sum.1.to_bits()),
                    "n={n}, threads={threads}"
                );
                assert_eq!(
                    (d.value.to_bits(), d.derivative.to_bits()),
                    (expected_dot.0.to_bits(), expected_dot.1.to_bits()),
                    "n={n}, threads={threads}"
                );
            }
        }
    }

    /// Values chosen so that summation order genuinely matters: a large value
    /// interleaved with many small ones loses the small ones under one ordering
    /// and keeps them under another.
    fn order_sensitive(n: usize) -> Vec<f64> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(if i % 997 == 0 { 1e16 } else { 1.0 });
        }
        v
    }

    #[test]
    fn sum_is_independent_of_thread_count() {
        let data = order_sensitive(200_003);
        let reference = {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool");
            pool.install(|| sum(&data))
        };
        for threads in [2usize, 3, 8, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let got = pool.install(|| sum(&data));
            assert_eq!(
                got.to_bits(),
                reference.to_bits(),
                "sum differs at {threads} threads: this is the determinism contract failing"
            );
        }
    }

    #[test]
    fn dot_is_independent_of_thread_count() {
        let a = order_sensitive(100_001);
        let b: Vec<f64> = a.iter().map(|x| 1.0 / x).collect();
        let reference = {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool");
            pool.install(|| dot(&a, &b))
        };
        for threads in [4usize, 9] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            assert_eq!(pool.install(|| dot(&a, &b)).to_bits(), reference.to_bits());
        }
    }

    /// The tiles summed on the calling thread and the tiles handed to the pool
    /// are the same tiles: either side of the hand-over the sum and the dot
    /// product are the bits of the independent tiled reference.
    #[test]
    fn the_serial_and_pooled_routes_agree_at_the_hand_over() {
        let edge = PARALLEL_TILES * TILE;
        for n in [edge - TILE - 3, edge - 1, edge, edge + 1, edge + TILE + 5] {
            let a = order_sensitive(n);
            let b: Vec<f64> = (0..n).map(|i| 1.0 + (i % 13) as f64 * 0.125).collect();
            let products: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            assert_eq!(
                sum(&a).to_bits(),
                sum_serial_tiled_reference(&a).to_bits(),
                "sum, n = {n}"
            );
            assert_eq!(
                dot(&a, &b).to_bits(),
                sum_serial_tiled_reference(&products).to_bits(),
                "dot, n = {n}"
            );
        }
    }

    #[test]
    fn tile_boundaries_are_handled() {
        for n in [0usize, 1, TILE - 1, TILE, TILE + 1, 3 * TILE + 7] {
            let v = vec![0.1; n];
            let expected = sum_serial_tiled_reference(&v);
            assert_eq!(sum(&v).to_bits(), expected.to_bits(), "n = {n}");
        }
    }

    /// Independent reimplementation of the tiling contract, so the test does not
    /// merely restate the implementation.
    fn sum_serial_tiled_reference(values: &[f64]) -> f64 {
        if values.len() <= TILE {
            return values.iter().fold(0.0, |a, b| a + b);
        }
        let partials: Vec<f64> = values
            .chunks(TILE)
            .map(|c| c.iter().fold(0.0, |a, b| a + b))
            .collect();
        tree_fold(&partials)
    }

    #[test]
    fn slot_accumulator_is_order_independent() {
        let mut forward = SlotAccumulator::new(64);
        for i in 0..64 {
            forward.add(i, i as f64);
        }
        let mut backward = SlotAccumulator::new(64);
        for i in (0..64).rev() {
            backward.add(i, i as f64);
        }
        assert_eq!(forward.total().to_bits(), backward.total().to_bits());
    }
}
