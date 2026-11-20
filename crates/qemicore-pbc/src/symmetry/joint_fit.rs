//! Bounded joint metric/site/origin fitting for one supplied lifted action.
//! No candidate discovery, primitive reduction, closest-fit or accuracy claim.
mod attempts;
mod math;
mod observations;
pub mod primitive;
mod projection;
pub mod source;
#[cfg(test)]
mod tests;
mod witness;

use super::lifted::{self, SiteImage};
use crate::{Crystal, crystal::admit, lattice::invalid};
pub use attempts::{Attempt, IterationExhaustion};
use math::{Block, combine};
pub use observations::Observation;
use projection::Frame;
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Native product-space corrected-projection and independent-witness policy.
pub const METHOD: &str = "native-joint-inverse-metric-fit/1";
/// Relative orthogonal-frame and physical metric residual guard.
pub const FRAME_RESIDUAL: f64 = 1e-10;

/// Explicit fitting bounds; no default search or numerical acceptance policy.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Maximum absolute principal strain, finite in `0..=0.25`.
    pub max_principal_strain: f64,
    /// Maximum internal site movement in the fitted lattice, excluding strain.
    pub max_site_displacement: Length,
    /// Positive Cartesian limit for final site and translation-product residuals.
    /// This does not increase either requested strain or displacement bound.
    pub validation_tolerance: Length,
}

/// Whole-call controls; iteration exhaustion is unresolved, not infeasible.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Positive number of affine/positive-semidefinite projection cycles.
    pub iterations: u32,
    /// Exact lifted-action admission, `m*m*(2*n+1)` pair/site/cochain visits.
    pub products: u64,
}

/// Measured diagnostics, not outward numerical or physical certificates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Affine candidate number at which the independent witness passed.
    pub iterations: u32,
    /// Exact initial action-validation work.
    pub products: u64,
    /// Actual stored-lattice principal strain.
    pub principal_strain: f64,
    /// Largest actual movement across original sites and additional observations.
    pub max_site_displacement: Length,
    /// Largest final supplied-image site residual in Bohr.
    pub site_residual: Length,
    /// Largest final translation-product residual in Bohr.
    pub product_residual: Length,
}

/// Separate fitted geometry preserving original species, order and image gauge.
#[derive(Debug)]
pub struct Fitted<'ctx> {
    crystal: Crystal,
    translations: Vec<[f64; 3]>,
    corrections: Vec<[f64; 3]>,
    additional_corrections: Vec<[f64; 3]>,
    origin: [f64; 3],
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Fitted<'_> {
    /// Fitted copy; no original calculation geometry or point charge is changed.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Unwrapped translations in supplied operation order and original basis.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }
    /// Actual stored fractional output-minus-source corrections, without wrapping.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Actual output-minus-observation corrections in additional caller order.
    /// Empty for [`run`]; these observations do not replace original-site bounds.
    pub fn additional_corrections(&self) -> &[[f64; 3]] {
        &self.additional_corrections
    }
    /// Free uniform origin relative to the exact carry-average translation cochain.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }
    /// Independent measured output checks and bounded iteration work.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// Fit a bulk crystal to one complete supplied rotation/permutation/image group.
///
/// Resolve exact carries; orthogonalize the finite action with its invariant
/// reference metric. In inverse-metric/site product space, use two-set Dykstra
/// corrections between the affine action constraints and small PSD cones.
/// Test every affine iterate by independently realizing and validating its
/// actual stored lattice, unwrapped sites, translations and image products.
/// Return the first passing witness, not an asserted nearest or optimal fit.
/// Neither a small step nor iteration exhaustion establishes feasibility or
/// infeasibility. Exact-boundary and ill-conditioned cases may remain unresolved.
/// Positive displacement blocks are normalized to unit bottom-right entry.
/// Search subtracts the validation tolerance from displacement and the relative
/// frame guard from strain when each subtraction remains positive; final witness
/// acceptance always uses the original bounds. This explicit interior-search
/// policy may leave feasible boundary cases unresolved, not proven infeasible.
///
/// Scratch separately admits `2048*(n+m+1)+4096` and `16*m*n+4096` bytes; output retains
/// `128*(n+m+1)+4096`. Exact lifted resolution retains its own admissions.
/// Fixed-order reductions and native 3x3/4x4 eigensolvers add no dependency.
/// Each of at most `limits.iterations` cycles performs O(m*n+m*m+n) bounded
/// work, including final checks; native fixed-size eigensolver limits also apply.
/// No job dispatch, physical-group selection, primitive discovery or energy change.
///
/// # Errors
/// Refuses invalid controls/nonbulk input, malformed or species-changing actions,
/// duplicate affine operations, exact-product/iteration/memory exhaustion,
/// cancellation, nonfinite/unresolved numerical frames and unvalidated witnesses.
/// Never returns a best-so-far or partial fitted geometry on refusal.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<Fitted<'ctx>> {
    run_observed(ctx, crystal, rotations, images, &[], settings, limits)
}

/// Attempt a supplied-action fit without treating iteration exhaustion as infeasible.
///
/// Reuses the exact evaluation, physical bounds, arithmetic and admissions of
/// [`run`]. Only fall-through of its bounded iteration loop yields
/// [`Attempt::Unresolved`]; all other failures remain errors. No best-so-far
/// geometry, hidden retry, changed bound or physical-group selection is returned.
///
/// # Errors
/// All input, action, numerical/domain, product, memory and cancellation errors
/// propagate unchanged. Entry and final cancellation checks guard either outcome.
pub fn attempt<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'ctx>> {
    attempt_observed(ctx, crystal, rotations, images, &[], settings, limits)
}

/// Attempt fitting with every original/additional observation separately bounded.
///
/// Uses the unchanged evaluator of [`run_observed`]. Exact loop exhaustion
/// retains actual affine-candidate and lifted-product counts, never a partial
/// witness or infeasibility certificate. The successful header is boxed within
/// the existing retained allowance. Exhaustion owns no large storage. Separate
/// final attempt-stage progress means execution finished, not that a fit exists.
/// The legacy APIs stay unboxed and preserve their original exhaustion error.
///
/// # Errors
/// Every error other than exact iteration-loop exhaustion remains an outer error.
/// No broad error filtering, tolerance inflation or per-observation relaxation.
pub fn attempt_observed<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    observations: &[Observation],
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'ctx>> {
    attempts::run(
        ctx,
        crystal,
        rotations,
        images,
        observations,
        settings,
        limits,
    )
}

/// Fit with separately bounded additional observations of existing variable sites.
///
/// Every original crystal site remains an implicit observation. Additional
/// unwrapped fractional observations use the same source lattice and displacement
/// bound. Require their total counts per variable to be invariant under every
/// supplied permutation. Preserve one PSD cone per observation; weighted affine
/// means never replace individual physical checks. An empty additional list uses
/// exactly the original [`run`] projection and admission path.
///
/// For `q` additional observations, scratch/output admissions become
/// `2048*(n+q+m+1)+4096` and `128*(n+q+m+1)+4096`; the separate `16*m*n+4096`
/// mapping admission and lifted product ceiling are unchanged. Each iteration
/// costs O(m*n+m*m+n+q). All original bounds, finite-iteration limitations and
/// independent witness checks of [`run`] apply, including every extra movement.
/// No primitive-frame realization, automatic discovery or source-frame
/// transformation-error allowance is implied by accepting these observations.
///
/// # Errors
/// In addition to [`run`]'s refusals, rejects invalid observation indices or
/// coordinates, count overflow and noninvariant observation weights. No partial
/// fit or mean-only witness is returned.
pub fn run_observed<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    observations: &[Observation],
    settings: Settings,
    limits: Limits,
) -> Result<Fitted<'ctx>> {
    evaluate(
        ctx,
        crystal,
        rotations,
        images,
        observations,
        settings,
        limits,
    )?
    .map_err(attempts::legacy_error)
}

fn evaluate<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    observations: &[Observation],
    settings: Settings,
    limits: Limits,
) -> Result<std::result::Result<Fitted<'ctx>, IterationExhaustion>> {
    let child = ctx.child("symmetry/joint_fit");
    child.check_cancelled()?;
    validate(crystal, settings, limits)?;
    let n = crystal.sites().len();
    let m = rotations.len();
    let observed = n
        .checked_add(observations.len())
        .filter(|&v| v.checked_add(2).is_some_and(|c| u32::try_from(c).is_ok()))
        .ok_or_else(|| unresolved("observation count domain"))?;
    let count = observed
        .checked_add(m)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| unresolved("storage size overflow"))?;
    let _scratch = admit(ctx, count, 2048)?;
    let _maps = admit(ctx, images.len(), 16)?;
    let storage = admit(ctx, count, 128)?;
    let resolution = lifted::run(&child, rotations, images, n, limits.products)?;
    check_action(&child, crystal, rotations, images, &resolution)?;
    let mut frame = Frame::new(&child, crystal, rotations, images, &resolution, settings)?;
    frame.observe(&child, crystal, observations)?;
    let mut state = frame.embed(&child, frame.initial, &frame.source)?;
    let mut affine_correction = vec![[[0.; 4]; 4]; state.len()];
    let mut cone_correction = affine_correction.clone();
    for iteration in 1..=limits.iterations {
        child.check_cancelled()?;
        let shifted = combine(&child, &state, &affine_correction, 1.)?;
        let projected = frame.project(&child, &shifted)?;
        affine_correction = combine(&child, &shifted, &projected.blocks, -1.)?;
        if let Some(witness) =
            witness::check(&child, crystal, &frame, &resolution, &projected, settings)?
        {
            child.progress(Some(u64::from(iteration)), None, Some(1.));
            child.check_cancelled()?;
            return Ok(Ok(Fitted {
                crystal: witness.crystal,
                translations: witness.translations,
                corrections: witness.corrections,
                additional_corrections: witness.additional_corrections,
                origin: projected.origin,
                diagnostics: Diagnostics {
                    iterations: iteration,
                    products: resolution.product_tests(),
                    principal_strain: witness.strain,
                    max_site_displacement: Length::bohr(witness.displacement),
                    site_residual: Length::bohr(witness.site_residual),
                    product_residual: Length::bohr(witness.product_residual),
                },
                _storage: storage,
            }));
        }
        let shifted = combine(&child, &projected.blocks, &cone_correction, 1.)?;
        state = cones(&child, &shifted)?;
        cone_correction = combine(&child, &shifted, &state, -1.)?;
        child.progress(Some(u64::from(iteration)), None, None);
        child.check_cancelled()?;
    }
    Ok(Err(IterationExhaustion {
        iterations: limits.iterations,
        products: resolution.product_tests(),
    }))
}

fn cones(ctx: &Ctx, input: &[Block]) -> Result<Vec<Block>> {
    input
        .iter()
        .map(|&block| {
            ctx.check_cancelled()?;
            math::psd(ctx, block)
        })
        .collect()
}

fn validate(crystal: &Crystal, settings: Settings, limits: Limits) -> Result<()> {
    let s = settings.max_principal_strain;
    let d = settings.max_site_displacement.as_bohr();
    let t = settings.validation_tolerance.as_bohr();
    if crystal.periodic() != [true; 3]
        || !s.is_finite()
        || !(0. ..=super::candidates::MAX_STRAIN).contains(&s)
        || !d.is_finite()
        || d < 0.
        || !t.is_finite()
        || t <= 0.
        || limits.iterations == 0
        || limits.products == 0
        || u32::try_from(crystal.sites().len().saturating_add(2)).is_err()
    {
        return Err(invalid(
            "symmetry.joint_fit",
            "invalid bulk fitting controls",
        ));
    }
    Ok(())
}

fn check_action(
    ctx: &Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    resolution: &lifted::Resolution<'_>,
) -> Result<()> {
    let n = crystal.sites().len();
    let denominator = i64::from(resolution.denominator());
    for (g, rotation) in rotations.iter().enumerate() {
        for i in 0..n {
            ctx.check_cancelled()?;
            if crystal.sites()[i].z != crystal.sites()[images[g * n + i].target].z {
                return Err(invalid("symmetry.joint_fit", "action changes species"));
            }
        }
        for (h, previous) in rotations.iter().enumerate().take(g) {
            ctx.check_cancelled()?;
            if rotation == previous
                && (0..3).all(|a| {
                    resolution.translation_numerators()[g][a].rem_euclid(denominator)
                        == resolution.translation_numerators()[h][a].rem_euclid(denominator)
                })
            {
                return Err(invalid(
                    "symmetry.joint_fit",
                    "distinct permutations have identical affine operations",
                ));
            }
        }
    }
    Ok(())
}

fn unresolved(message: &str) -> QError {
    QError::Unsupported { what: format!("symmetry.joint_fit: {message}"),
        hint: Some("inspect conditioning, supplied action and explicit limits; refusal is not proof of infeasibility".into()) }
}
