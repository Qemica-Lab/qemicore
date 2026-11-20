//! Full-rank affine projection of original-site equations in a supplied frame.
mod algebra;
#[cfg(test)]
mod tests;

use super::Constraints;
use crate::{crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Native full-rank, two-pass row projection policy.
pub const METHOD: &str = "native-source-site-projector/1";
/// Conservative domain floor, not a numerical rank-discovery threshold.
const MIN_PIVOT: f64 = 1e-10;
/// Measured algebra residual limit, not a physical tolerance or certificate.
const RESIDUAL: f64 = 1e-10;
/// Every integer in this closed interval converts to binary64 exactly.
const MAX_INTEGER: i128 = 1_i128 << 53;

/// Positive dimension ceilings; construction costs O(rank² * coordinates).
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum number of original source scalar coordinates (three per site).
    pub max_coordinates: usize,
    /// Maximum exact number of constraint rows; no direction may be discarded.
    pub max_rank: usize,
}

/// Source-bound numerical projector, with retained construction admission.
#[derive(Debug)]
pub struct Projector<'rows, 'form, 'input, 'storage, 'ctx> {
    constraints: &'rows Constraints<'form, 'input, 'storage, 'ctx>,
    source_from_working: [[f64; 3]; 3],
    basis: Basis,
    _storage: Reservation<'ctx>,
}

#[derive(Debug)]
struct Basis {
    coordinates: usize,
    // Each row is [coefficients..., right-hand side].
    equations: Vec<Vec<f64>>,
    orthogonal: Vec<Vec<f64>>,
}

impl Projector<'_, '_, '_, '_, '_> {
    /// Original exact constraints, including complete source/form lineage.
    pub fn constraints(&self) -> &Constraints<'_, '_, '_, '_> {
        self.constraints
    }
    /// Fixed coordinate convention: original fractional f_i = T * y_i.
    pub fn source_from_working(&self) -> [[f64; 3]; 3] {
        self.source_from_working
    }
    /// Retained rank, equal to the number of exact input rows.
    pub fn rank(&self) -> usize {
        self.basis.orthogonal.len()
    }
    /// Project source-ordered working coordinates into a caller-owned buffer.
    ///
    /// All overlaps use the original input. Independently recheck every stored
    /// transformed equation before publishing. No physical fit is certified.
    /// Scratch admission is `8*(2*d+64)+4096` bytes; input/output are additional.
    ///
    /// # Errors
    /// Wrong sizes, nonfinite arithmetic, failed measured residuals, admission
    /// failure and cancellation leave the entire output buffer unchanged.
    pub fn project_into(&self, ctx: &Ctx, input: &[f64], output: &mut [f64]) -> Result<()> {
        self.basis.project_into(ctx, input, output)
    }
}

/// Build a full-rank projector in the supplied Euclidean working frame.
///
/// T maps working coordinates to original fractional coordinates, separately
/// for every original site. Transform and normalize exact rows, then apply two
/// fixed-order modified Gram–Schmidt passes to coefficients AND constants.
/// Keep every exact direction or fail; never discover a smaller numerical rank.
/// Validate orthonormality and original-row reconstruction independently.
///
/// Construction admits and retains `8*(2*r*(d+4)+8*d+8*r+128)+4096` bytes,
/// d=3N and r=input row count. Constraints and caller buffers are additional.
/// Uses no external solver and does not construct an invariant working frame.
///
/// # Errors
/// Invalid dimensions/limits, integers outside [-2^53,2^53], constant-only
/// equations, singular/poorly scaled frames, collapsed pivots, failed residuals,
/// overflow, memory exhaustion and cancellation return no projector. These
/// failures are unresolved, not physical infeasibility or non-equivalence.
pub fn run<'rows, 'form, 'input, 'storage, 'ctx>(
    ctx: &'ctx Ctx,
    constraints: &'rows Constraints<'form, 'input, 'storage, 'ctx>,
    source_from_working: [[f64; 3]; 3],
    limits: Limits,
) -> Result<Projector<'rows, 'form, 'input, 'storage, 'ctx>> {
    let child = ctx.child("symmetry/site_projector");
    child.check_cancelled()?;
    let d = constraints
        .form()
        .candidates()
        .mapping()
        .len()
        .checked_mul(3)
        .ok_or_else(|| unresolved("coordinate count overflow"))?;
    let units = plan(d, constraints.rows().len(), limits)?;
    let storage = admit(ctx, units, 8)?;
    let basis = Basis::build(&child, constraints.rows(), d, source_from_working)?;
    let out = Projector {
        constraints,
        source_from_working,
        basis,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn plan(d: usize, r: usize, limits: Limits) -> Result<usize> {
    if limits.max_coordinates == 0 || limits.max_rank == 0 {
        return Err(invalid(
            "cell.symmetry.site_projector",
            "dimension ceilings must be positive",
        ));
    }
    if d == 0 || !d.is_multiple_of(3) || r > d {
        return Err(unresolved("coordinate/rank domain"));
    }
    if d > limits.max_coordinates || r > limits.max_rank {
        return Err(unresolved("dimension ceiling"));
    }
    storage_units(d, r)
}

fn storage_units(d: usize, r: usize) -> Result<usize> {
    d.checked_add(4)
        .and_then(|v| v.checked_mul(r))
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| d.checked_mul(8).and_then(|extra| v.checked_add(extra)))
        .and_then(|v| r.checked_mul(8).and_then(|extra| v.checked_add(extra)))
        .and_then(|v| v.checked_add(128))
        .ok_or_else(|| unresolved("storage size overflow"))
}

fn unresolved(message: &str) -> QError {
    QError::Unsupported {
        what: format!("source-site projector: {message}"),
        hint: None,
    }
}
