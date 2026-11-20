//! Three-dimensional transforms on the grid of the Born–von Kármán supercell,
//! beyond the 2^24-point ceiling of one `qemicore_tensor::fft::Plan`.
//!
//! The supercell grid is the cell grid times the mesh divisions, and a dense
//! mesh at a converged cutoff passes 2^24 points (graphene at 37 Ha on a
//! `16 × 16 × 1` mesh is `432 × 432 × 120`, 22.4 million). The transform is
//! separable, so it is done in two passes of smaller plans: for every index
//! `i` of the first axis the two-dimensional transform of the plane
//! `[1, n₂, n₃]`, then for every `(j, l)` the one-dimensional transform of
//! the column `[n₁, 1, 1]`.
//!
//! **Bit for bit the single plan's.** `qemicore_tensor::fft` transforms
//! every line of an axis on its own, axis 2, then 1, then 0, multiplying by
//! `1/n` after each axis of the inverse; a plane plan runs exactly those line
//! transforms of axes 2 and 1, a column plan those of axis 0, and a singleton
//! axis multiplies by exactly one. Every value therefore goes through the same
//! arithmetic in the same order as in the single plan wherever that plan
//! exists (tested), and every line is written to its own place, so the result
//! is also independent of the thread count.
//!
//! The ceiling is [`MAX_POINTS`] points and, below it, the memory budget: a
//! transform holds its output and one transposed copy of the columns,
//! `32` bytes per point, admitted against `ctx.memory()` before anything is
//! allocated.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::fft::{Direction, Plan};
use rayon::prelude::*;

use crate::linear::unsupported;

/// Largest supercell grid accepted, in points (2^30: 16 GiB per complex
/// field); the memory budget usually binds first.
pub const MAX_POINTS: usize = 1 << 30;

/// Bytes a transform holds besides its input: the output and the transposed
/// columns, one complex value each per point.
pub const BYTES_PER_POINT: u64 = 32;

/// The transform of one supercell grid.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Grid {
    dims: [usize; 3],
    plane: Plan,
    column: Plan,
}

impl Grid {
    /// The transform of a grid of `dims` points, third axis fastest.
    ///
    /// # Errors
    /// Refuses, by name, an axis with a prime factor beyond 5 or beyond the
    /// per-axis limit of the transform, a plane of more than 2^24 points and
    /// a grid of more than [`MAX_POINTS`].
    pub(crate) fn new(dims: [usize; 3]) -> Result<Self> {
        let refuse = |why: &str| {
            unsupported(
                format!("a real-space supercell grid of {dims:?} points"),
                &format!(
                    "{why}; use mesh divisions whose prime factors are 2, 3 and 5, or a smaller mesh or cutoff"
                ),
            )
        };
        let total = dims
            .iter()
            .try_fold(1_usize, |acc, &n| acc.checked_mul(n))
            .filter(|&n| n <= MAX_POINTS)
            .ok_or_else(|| refuse("the grid exceeds 2^30 points"))?;
        if total == 0 {
            return Err(refuse("an axis has no point"));
        }
        let plane = Plan::new([1, dims[1], dims[2]]).map_err(|_| {
            refuse("a plane of the second and third axes needs prime factors 2, 3 and 5 only and at most 2^24 points")
        })?;
        let column = Plan::new([dims[0], 1, 1])
            .map_err(|_| refuse("the first axis needs prime factors 2, 3 and 5 only"))?;
        Ok(Self {
            dims,
            plane,
            column,
        })
    }

    /// Number of grid points.
    pub(crate) fn point_count(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// The transform of `input` in the convention of
    /// `qemicore_tensor::fft` (forward unnormalised, inverse divided by the
    /// point count), bit for bit the single plan's.
    ///
    /// # Errors
    /// Refuses an input of the wrong length or with nonfinite values;
    /// propagates memory exhaustion (refused before allocating) and
    /// cancellation.
    pub(crate) fn transform(
        &self,
        ctx: &Ctx,
        input: &[[f64; 2]],
        direction: Direction,
    ) -> Result<Vec<[f64; 2]>> {
        ctx.check_cancelled()?;
        let points = self.point_count();
        if input.len() != points {
            return Err(crate::linear::invalid(
                "wannier.grid",
                "a field needs one value per point of the supercell grid",
            ));
        }
        ctx.memory().check(points as u64 * BYTES_PER_POINT)?;
        let [rows, _, _] = self.dims;
        let plane = self.dims[1] * self.dims[2];
        let mut values = vec![[0.0; 2]; points];
        values
            .par_chunks_mut(plane)
            .zip(input.par_chunks(plane))
            .try_for_each(|(out, slab)| -> Result<()> {
                let transformed = self.plane.transform(ctx, slab, direction)?;
                out.copy_from_slice(transformed.values());
                Ok(())
            })?;
        if rows == 1 {
            return Ok(values);
        }
        // Column c of the planes, transformed, stored contiguously; then
        // written back plane by plane.
        let mut columns = vec![[0.0; 2]; points];
        columns
            .par_chunks_mut(rows)
            .enumerate()
            .try_for_each(|(c, out)| -> Result<()> {
                let line: Vec<[f64; 2]> = (0..rows).map(|i| values[i * plane + c]).collect();
                let transformed = self.column.transform(ctx, &line, direction)?;
                out.copy_from_slice(transformed.values());
                Ok(())
            })?;
        values
            .par_chunks_mut(plane)
            .enumerate()
            .for_each(|(i, out)| {
                for (c, value) in out.iter_mut().enumerate() {
                    *value = columns[c * rows + i];
                }
            });
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(points: usize) -> Vec<[f64; 2]> {
        (0..points)
            .map(|i| {
                let x = i as f64;
                [(0.37 * x).sin() + 0.1, (0.11 * x * x).cos() - 0.2]
            })
            .collect()
    }

    #[test]
    fn the_two_pass_transform_is_the_single_plan_bit_for_bit() {
        let ctx = Ctx::new();
        for dims in [[6, 10, 15], [1, 8, 9], [12, 1, 5], [5, 4, 1], [2, 3, 2]] {
            let grid = Grid::new(dims).unwrap();
            let plan = Plan::new(dims).unwrap();
            let input = field(grid.point_count());
            for direction in [Direction::Forward, Direction::Inverse] {
                let ours = grid.transform(&ctx, &input, direction).unwrap();
                let reference = plan.transform(&ctx, &input, direction).unwrap();
                assert_eq!(ours.as_slice(), reference.values(), "{dims:?}");
            }
        }
    }

    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let ctx = Ctx::new();
        let grid = Grid::new([10, 12, 9]).unwrap();
        let input = field(grid.point_count());
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| grid.transform(&ctx, &input, Direction::Forward).unwrap())
        };
        let one = run(1);
        for threads in [2, 8] {
            assert_eq!(run(threads), one);
        }
    }

    #[test]
    fn grids_past_the_ceilings_and_the_budget_are_refused_by_name() {
        // 2^31 points: past MAX_POINTS, refused before anything is allocated.
        let error = Grid::new([2048, 1024, 1024]).unwrap_err().to_string();
        assert!(error.contains("2^30"), "{error}");
        // A plane of 2^26 points: past one plan.
        let error = Grid::new([2, 8192, 8192]).unwrap_err().to_string();
        assert!(error.contains("plane"), "{error}");
        // A prime factor of 7.
        assert!(Grid::new([7, 8, 8]).is_err());
        // 2^25 points, past one plan, is a valid grid.
        assert_eq!(Grid::new([32, 1024, 1024]).unwrap().point_count(), 1 << 25);
        // A field of the wrong length, and a budget below the 32 bytes per
        // point the transform holds, are refused before anything is computed.
        let small = Grid::new([8, 8, 8]).unwrap();
        assert!(matches!(
            small.transform(&Ctx::new(), &[[0.0; 2]; 3], Direction::Forward),
            Err(qemicore_common::QError::InvalidInput { .. })
        ));
        let ctx = Ctx::new().with_memory_limit(512 * BYTES_PER_POINT - 1);
        assert!(matches!(
            small.transform(&ctx, &field(512), Direction::Forward),
            Err(qemicore_common::QError::MemoryExceeded { .. })
        ));
    }

    #[test]
    fn a_cancelled_context_stops_the_transform() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let grid = Grid::new([4, 4, 4]).unwrap();
        assert!(
            grid.transform(&ctx, &field(64), Direction::Forward)
                .is_err()
        );
    }
}
