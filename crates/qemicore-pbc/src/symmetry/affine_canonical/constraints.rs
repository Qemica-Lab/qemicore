//! Exact original-site equations after eliminating a common unknown origin.
pub mod projector;
mod rows;
mod space;
#[cfg(test)]
mod tests;

use super::Form;
use crate::{crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Version of the native source-ordered ideal-constraint row-space policy.
pub const METHOD: &str = "native-source-site-row-space/1";

/// Explicit positive work ceilings, without implicit defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Generated scalar equations, including identically zero equations.
    pub max_rows: u64,
    /// Nonzero pivot eliminations, including backward elimination.
    pub max_reductions: u64,
}

/// Actual streamed equations and pivot eliminations, not a fitting certificate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Generated scalar equations, including zero and dependent equations.
    pub rows: u64,
    /// Forward and backward nonzero pivot eliminations.
    pub reductions: u64,
}

/// Canonical rational row space with source lineage and owned memory admission.
#[derive(Debug)]
pub struct Constraints<'form, 'input, 'storage, 'ctx> {
    form: &'form Form<'input, 'storage>,
    rows: Vec<Vec<i128>>,
    origin_rank: usize,
    work: Work,
    _storage: Reservation<'ctx>,
}

impl Constraints<'_, '_, '_, '_> {
    /// Original group and complete ordered source-observation lineage.
    pub fn form(&self) -> &Form<'_, '_> {
        self.form
    }
    /// Primitive integer equations on `[f_0x,f_0y,f_0z,...,f_(N-1)z,1]`.
    /// Pivots increase, are positive and are zero in every other row.
    /// Compare only for the same original source identity/order. Equal rows
    /// establish equal ideal row spaces, not equal floating validation regions.
    pub fn rows(&self) -> &[Vec<i128>] {
        &self.rows
    }
    /// Number of independent origin columns eliminated, from zero through three.
    pub fn origin_rank(&self) -> usize {
        self.origin_rank
    }
    /// Actual work, excluding coefficient construction and normalization scans.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Construct ideal original-observation equations and eliminate a common origin.
///
/// Stream all source-link and action equations, using retained unwrapped lifted
/// translations with their original images. Reduce exact rational row spaces
/// through gcd-reduced checked integer cross multiplication. Retain primitive
/// integer rows with positive pivots, then discard origin-pivot rows and columns.
/// The final column multiplies one, not another unknown. A constant-only row
/// denotes inconsistent ideal equations, not numerical fitting infeasibility.
///
/// For N original sites, P representatives and m operations, generate exactly
/// `3*N+3*m*P` rows. With `C=3*N+4`, admit
/// `16*(C*C+8*C+256)+4096` bytes, retained until output is dropped. This bounds
/// C retained rows, one incoming row and vector/pivot headers. Source/form
/// storage is additional. Existing small-reservation policy is unchanged.
/// Normalization and scans are additional O(C) work per row/reduction. No hash,
/// resolver, affine comparison, physical fit or candidate selection is repeated.
///
/// # Errors
/// Invalid controls, size/coefficient overflow, exhausted work/memory and
/// cancellation return no partial rows. Errors are not non-equivalence or
/// physical infeasibility. Equal ideal rows do not authorize discarding an
/// unresolved competitor or reusing a fit without independent source checks.
pub fn run<'form, 'input, 'storage, 'ctx>(
    ctx: &'ctx Ctx,
    form: &'form Form<'input, 'storage>,
    limits: Limits,
) -> Result<Constraints<'form, 'input, 'storage, 'ctx>> {
    if limits.max_reductions == 0 {
        ctx.child("symmetry/site_constraints").check_cancelled()?;
        return Err(failure("work ceilings must be positive"));
    }
    run_remaining(ctx, form, limits)
}

// Family composition may have zero reductions remaining. Space charges before
// every elimination, so only a genuinely zero-reduction tail can succeed.
// The public standalone API above retains positive original-control semantics.
pub(in crate::symmetry) fn run_remaining<'form, 'input, 'storage, 'ctx>(
    ctx: &'ctx Ctx,
    form: &'form Form<'input, 'storage>,
    limits: Limits,
) -> Result<Constraints<'form, 'input, 'storage, 'ctx>> {
    let child = ctx.child("symmetry/site_constraints");
    child.check_cancelled()?;
    let (columns, equations, units) = plan(form, limits)?;
    let storage = admit(ctx, units, 16)?;
    let mut space = space::Space::new(columns, limits);
    rows::emit(&child, form, columns, |ctx, row| space.insert(ctx, row))?;
    if space.work.rows != equations {
        return Err(failure("equation count mismatch"));
    }
    let (rows, origin_rank, work) = space.finish(&child)?;
    let out = Constraints {
        form,
        rows,
        origin_rank,
        work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn plan(form: &Form<'_, '_>, limits: Limits) -> Result<(usize, u64, usize)> {
    if limits.max_rows == 0 {
        return Err(failure("work ceilings must be positive"));
    }
    let candidates = form.candidates();
    let n = candidates.mapping().len();
    let p = candidates.representatives().len();
    let m = form.rotations().len();
    let columns = n.checked_mul(3).and_then(|v| v.checked_add(4));
    let equations = m
        .checked_mul(p)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| u64::try_from(v).ok());
    let columns = columns.ok_or_else(|| exhausted("column count overflow"))?;
    let equations = equations.ok_or_else(|| exhausted("equation count overflow"))?;
    if equations > limits.max_rows {
        return Err(exhausted("generated-row ceiling"));
    }
    Ok((columns, equations, storage_units(columns)?))
}

fn storage_units(columns: usize) -> Result<usize> {
    columns
        .checked_mul(columns)
        .and_then(|v| {
            columns
                .checked_mul(8)
                .and_then(|extra| v.checked_add(extra))
        })
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| exhausted("storage size overflow"))
}

fn failure(message: &str) -> QError {
    invalid("cell.symmetry.site_constraints", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("source-site row space: {message}"),
        hint: None,
    }
}
