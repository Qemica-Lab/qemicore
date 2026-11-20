//! Streaming reduced rational row spaces in primitive integer representation.
use super::{Limits, Work, exhausted, failure};
use crate::symmetry::affine_canonical::math;
use qemicore_common::{Result, ctx::Ctx};

pub(super) struct Space {
    pub(super) columns: usize,
    pub(super) work: Work,
    limits: Limits,
    rows: Vec<Vec<i128>>,
    pivots: Vec<usize>,
}

impl Space {
    pub(super) fn new(columns: usize, limits: Limits) -> Self {
        Self {
            columns,
            work: Work::default(),
            limits,
            rows: Vec::with_capacity(columns),
            pivots: Vec::with_capacity(columns),
        }
    }

    pub(super) fn insert(&mut self, ctx: &Ctx, mut row: Vec<i128>) -> Result<()> {
        ctx.check_cancelled()?;
        if row.len() != self.columns || self.columns < 4 {
            return Err(failure("row width mismatch"));
        }
        charge(
            &mut self.work.rows,
            self.limits.max_rows,
            "generated-row ceiling",
        )?;
        normalize(ctx, &mut row)?;
        for (&pivot, basis) in self.pivots.iter().zip(&self.rows) {
            ctx.check_cancelled()?;
            if row[pivot] != 0 {
                charge(
                    &mut self.work.reductions,
                    self.limits.max_reductions,
                    "pivot-reduction ceiling",
                )?;
                eliminate(ctx, &mut row, basis, pivot)?;
            }
        }
        normalize(ctx, &mut row)?;
        let Some(pivot) = row.iter().position(|&v| v != 0) else {
            ctx.progress(Some(self.work.rows), None, None);
            return ctx.check_cancelled();
        };
        for basis in &mut self.rows {
            ctx.check_cancelled()?;
            if basis[pivot] != 0 {
                charge(
                    &mut self.work.reductions,
                    self.limits.max_reductions,
                    "pivot-reduction ceiling",
                )?;
                eliminate(ctx, basis, &row, pivot)?;
            }
        }
        let position = self.pivots.partition_point(|&p| p < pivot);
        self.pivots.insert(position, pivot);
        self.rows.insert(position, row);
        ctx.progress(Some(self.work.rows), None, None);
        ctx.check_cancelled()
    }

    pub(super) fn finish(mut self, ctx: &Ctx) -> Result<(Vec<Vec<i128>>, usize, Work)> {
        let origin_rank = self.pivots.partition_point(|&p| p < 3);
        self.rows.drain(..origin_rank);
        for row in &mut self.rows {
            ctx.check_cancelled()?;
            if row[..3] != [0; 3] {
                return Err(failure("origin elimination identity"));
            }
            row.drain(..3);
        }
        ctx.check_cancelled()?;
        Ok((self.rows, origin_rank, self.work))
    }
}

fn charge(count: &mut u64, limit: u64, message: &str) -> Result<()> {
    if *count >= limit {
        return Err(exhausted(message));
    }
    *count += 1;
    Ok(())
}

fn absolute(value: i128) -> Result<i128> {
    value
        .checked_abs()
        .ok_or_else(|| exhausted("absolute value overflow"))
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn normalize(ctx: &Ctx, row: &mut [i128]) -> Result<()> {
    let mut divisor = 0;
    for &value in row.iter() {
        ctx.check_cancelled()?;
        divisor = gcd(divisor, absolute(value)?);
    }
    if divisor == 0 {
        return Ok(());
    }
    if row.iter().find(|&&v| v != 0).is_some_and(|&v| v < 0) {
        divisor = -divisor;
    }
    for value in row {
        ctx.check_cancelled()?;
        *value /= divisor;
    }
    Ok(())
}

fn eliminate(ctx: &Ctx, row: &mut [i128], basis: &[i128], pivot: usize) -> Result<()> {
    let divisor = gcd(absolute(row[pivot])?, absolute(basis[pivot])?);
    let left = basis[pivot] / divisor;
    let right = row[pivot] / divisor;
    for (value, &other) in row.iter_mut().zip(basis) {
        ctx.check_cancelled()?;
        *value = math::sub(math::mul(left, *value)?, math::mul(right, other)?)?;
    }
    normalize(ctx, row)
}
