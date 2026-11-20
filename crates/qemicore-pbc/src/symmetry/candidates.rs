//! Conservative integer rotation candidates for a bounded lattice strain.
//!
//! A candidate pool is not a group or a physical symmetry claim. No sites,
//! translations, primitive cell, origin or fitted metric are selected here.
mod bounds;
#[cfg(test)]
mod tests;

use super::enclosure as interval;
use crate::{Lattice, crystal::admit, lattice::invalid};
use bounds::{Column, Geometry};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Version of the guarded strain-compatible candidate policy.
pub const METHOD: &str = "native-guarded-rotation-candidates/1";
/// Largest supported absolute principal strain (dimensionless).
pub const MAX_STRAIN: f64 = 0.25;

/// Explicit complete-enumeration work ceilings; no implicit defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Sum of the sizes of the three integer column boxes, including rejections.
    pub vector_trials: u64,
    /// Product of the retained column counts, including rejected triples.
    pub rotation_trials: u64,
}

/// Complete conservative pool with retained worst-case output admission.
/// Candidates need not be closed, finite-order or jointly realizable.
#[derive(Debug)]
pub struct Candidates<'ctx> {
    rotations: Vec<[[i32; 3]; 3]>,
    column_bounds: [[i32; 3]; 3],
    vector_trials: u64,
    rotation_trials: u64,
    _storage: Reservation<'ctx>,
}

impl Candidates<'_> {
    /// Distinct unimodular candidates in lexicographic matrix order.
    pub fn rotations(&self) -> &[[[i32; 3]; 3]] {
        &self.rotations
    }
    /// Inclusive absolute component bounds, indexed `[column][component]`.
    pub fn column_bounds(&self) -> [[i32; 3]; 3] {
        self.column_bounds
    }
    /// Number of vectors visited in all three complete boxes.
    pub fn vector_trials(&self) -> u64 {
        self.vector_trials
    }
    /// Number of column triples visited, including rejected determinants/Grams.
    pub fn rotation_trials(&self) -> u64 {
        self.rotation_trials
    }
}

/// Enumerate a conservative rotation pool before noisy-site/group fitting.
///
/// Enclose necessary length and Gram bounds for exact isometries of any metric
/// obtained by positive Cartesian strain with principal strains at most `strain`.
/// Bounds refer to the stored binary64 lattice, not an uncertain measured cell.
/// Each operation uses adjacent-number endpoints; the inverse is enclosed from
/// stored components. Reject only disjoint necessary intervals and nonunimodular
/// integer triples. False positives require downstream group/geometry checks.
///
/// Requires Rust's default IEEE rounding/gradual-underflow environment, without
/// fast-math or concurrent changes to floating-point controls. Representative
/// runtime rounding/subnormal guards reject observed violations of that domain.
/// No approximate-metric tolerance or source lattice is modified.
///
/// Scratch admits `128*vector_trials+4096` bytes before vector enumeration;
/// retained output admits `64*rotation_trials+4096` before triple enumeration.
/// Existing sub-1-MiB reservation exemptions apply. Limits count vector/triple
/// visits, not constant-size bound construction or final deterministic sorting.
///
/// # Errors
/// Refuses strain outside `0..=MAX_STRAIN`, zero limits, unresolved determinant
/// enclosures, nonfinite arithmetic, possible coefficients above 1024, work or
/// memory exhaustion and cancellation. No partial pool or identity fallback.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    lattice: &Lattice,
    strain: f64,
    limits: Limits,
) -> Result<Candidates<'ctx>> {
    run_with(ctx, strain, limits, || {
        Geometry::new(lattice.vectors_bohr(), strain)
    })
}

pub(super) fn run_enclosed<'ctx>(
    ctx: &'ctx Ctx,
    frame: &interval::Frame,
    strain: f64,
    limits: Limits,
) -> Result<Candidates<'ctx>> {
    run_with(ctx, strain, limits, || Geometry::from_frame(frame, strain))
}

fn run_with(
    ctx: &Ctx,
    strain: f64,
    limits: Limits,
    prepare: impl FnOnce() -> Result<Geometry>,
) -> Result<Candidates<'_>> {
    let child = ctx.child("symmetry/candidates");
    child.check_cancelled()?;
    if !strain.is_finite() || !(0.0..=MAX_STRAIN).contains(&strain) {
        return Err(invalid("symmetry.candidates", "strain must be in 0..=0.25"));
    }
    if limits.vector_trials == 0 || limits.rotation_trials == 0 {
        return Err(invalid(
            "symmetry.candidates",
            "work ceilings must be positive",
        ));
    }
    interval::check_environment()?;
    let geometry = prepare()?;
    let vector_trials = bounds::vector_trials(geometry.boxes)?;
    if vector_trials > limits.vector_trials {
        return Err(refused("integer-vector work ceiling exceeded"));
    }
    let _scratch = admit(ctx, platform_count(vector_trials)?, 128)?;
    let columns = enumerate_columns(&child, &geometry)?;
    child.progress(Some(1), None, None);
    child.check_cancelled()?;
    let rotation_trials = columns.iter().try_fold(1_u64, |n, column| {
        n.checked_mul(u64::try_from(column.len()).map_err(|_| refused("column count overflow"))?)
            .ok_or_else(|| refused("rotation trial count overflow"))
    })?;
    if rotation_trials > limits.rotation_trials {
        return Err(refused("rotation-triple work ceiling exceeded"));
    }
    let capacity = platform_count(rotation_trials)?;
    let storage = admit(ctx, capacity, 64)?;
    let mut rotations = Vec::with_capacity(capacity);
    for a in &columns[0] {
        for b in &columns[1] {
            for c in &columns[2] {
                child.check_cancelled()?;
                let rotation = std::array::from_fn(|i| [a.integer[i], b.integer[i], c.integer[i]]);
                if unimodular(rotation) && geometry.accepts_gram([a, b, c])? {
                    rotations.push(rotation);
                }
            }
        }
    }
    rotations.sort_unstable();
    child.progress(Some(2), None, Some(1.));
    child.check_cancelled()?;
    Ok(Candidates {
        rotations,
        column_bounds: geometry.boxes,
        vector_trials,
        rotation_trials,
        _storage: storage,
    })
}

fn enumerate_columns(ctx: &Ctx, geometry: &Geometry) -> Result<[Vec<Column>; 3]> {
    let mut columns: [Vec<Column>; 3] = std::array::from_fn(|_| Vec::new());
    for (j, column) in columns.iter_mut().enumerate() {
        let [bx, by, bz] = geometry.boxes[j];
        for x in -bx..=bx {
            for y in -by..=by {
                for z in -bz..=bz {
                    ctx.check_cancelled()?;
                    if let Some(candidate) = geometry.column(j, [x, y, z])? {
                        column.push(candidate);
                    }
                }
            }
        }
    }
    Ok(columns)
}

// Coefficients are bounded by 1024 before enumeration: every determinant term
// fits i64 exactly, without floating conversion or saturating arithmetic.
fn unimodular(r: [[i32; 3]; 3]) -> bool {
    let r = r.map(|v| v.map(i64::from));
    let determinant = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    determinant.abs() == 1
}

fn platform_count(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| refused("candidate count exceeds this platform"))
}

fn refused(what: &str) -> QError {
    QError::Unsupported {
        what: format!("guarded rotation candidates: {what}"),
        hint: Some("Use a better-conditioned cell or explicit sufficient work/memory ceilings; no partial search is returned.".into()),
    }
}
