//! Conservative anchored site/image alternatives, not a bijection or group.
mod geometry;
#[cfg(test)]
mod tests;

use super::{
    candidates::MAX_STRAIN,
    enclosure,
    lifted::{self, SiteImage},
    search_geometry::Input,
};
use crate::{Crystal, crystal::admit, lattice::invalid};
pub(super) use geometry::GaugedSite;
use geometry::Geometry;
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Version of the complete anchored edge-pool policy.
pub const METHOD: &str = "native-guarded-site-candidates/1";

/// One explicit rotation, anchor and prospective total fitting bounds.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Unimodular fractional rotation, coefficients bounded by 1024.
    pub rotation: [[i32; 3]; 3],
    /// `[source, target]` site indices; same species, pinned to zero image lift.
    pub anchor: [usize; 2],
    /// Finite positive-Cartesian-strain bound in `0..=0.25`.
    pub max_principal_strain: f64,
    /// Finite nonnegative site correction bound in the eventual fitted metric.
    pub max_site_displacement: Length,
}

/// Explicit complete-search ceilings; neither has an implicit default.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Two ordered site-pair passes, `2*N*N`, including rejected pairs.
    pub site_pairs: u64,
    /// All integer-image box visits in the second pass, including rejections.
    pub image_trials: u64,
}

/// Complete conservative alternatives in source/target/integer-image order.
/// Empty rows and mutually incompatible alternatives are permitted.
#[derive(Debug)]
pub struct Candidates<'ctx> {
    settings: Settings,
    offsets: Vec<usize>,
    images: Vec<SiteImage>,
    radius_upper: f64,
    site_pairs: u64,
    image_trials: u64,
    _storage: Reservation<'ctx>,
}

impl Candidates<'_> {
    /// Exact request, not an inferred operation or chosen fit.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Alternatives for a source index, or `None` for an out-of-range index.
    pub fn site_images(&self, source: usize) -> Option<&[SiteImage]> {
        let end = *self.offsets.get(source.checked_add(1)?)?;
        Some(&self.images[self.offsets[source]..end])
    }
    /// Enclosed upper endpoint of `4*d/(1-s)`, in original-metric Bohr.
    pub fn radius_upper_bohr(&self) -> f64 {
        self.radius_upper
    }
    /// Actual ordered pair visits, `2*N*N`.
    pub fn site_pairs(&self) -> u64 {
        self.site_pairs
    }
    /// Complete image-box visits, including rejected images.
    pub fn image_trials(&self) -> u64 {
        self.image_trials
    }
}

/// Enumerate all necessary site/image alternatives for one rotation and anchor.
///
/// Enclose `R*(f_i-f_a)+f_b-f_j-n` on the stored coordinates, using exact floor
/// gauges on periodic axes. Keep every same-species alternative whose enclosed
/// Cartesian norm can meet `4*d/(1-s)`. Enumerate all images, not just nearest
/// ones; pin `a -> b` to image zero and reserve target `b` for that anchor.
/// Output lifts refer to the original unwrapped coordinates and can be supplied
/// to the lifted-action solver after a compatible group/bijection is selected.
///
/// The rotation need not preserve the input metric. No physical admissibility,
/// bijection, closure, common fitted metric, origin or primitive cell is claimed.
/// Source geometry and old detection tolerances are unchanged. The shared
/// enclosure's default IEEE rounding/gradual-underflow contract applies.
///
/// Scratch reserves `128*N+4096` bytes; retained output reserves
/// `64*(image_trials+N+1)+4096`. Existing sub-1-MiB exemptions apply. Pair/image
/// limits exclude fixed-size geometry, coordinate preparation and bookkeeping.
///
/// # Errors
/// Refuses invalid controls/anchors/rotations, mixed periodic rotation blocks,
/// periodic coordinates with magnitude at least `2^52`, unresolved arithmetic,
/// image boxes or transported lifts outside i32, checked integer overflow,
/// exhausted work/memory ceilings and cancellation. Never returns partial rows.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    settings: Settings,
    limits: Limits,
) -> Result<Candidates<'ctx>> {
    run_input(ctx, Input::Stored(crystal), settings, limits)
}

pub(super) fn run_input<'ctx>(
    ctx: &'ctx Ctx,
    input: Input<'_>,
    settings: Settings,
    limits: Limits,
) -> Result<Candidates<'ctx>> {
    let child = ctx.child("symmetry/site_candidates");
    child.check_cancelled()?;
    validate(input, settings, limits)?;
    enclosure::check_environment()?;
    let n = input.len();
    let site_pairs = pair_work(n)?;
    if site_pairs > limits.site_pairs {
        return Err(refused("site-pair ceiling exceeded"));
    }
    let _scratch = admit(ctx, n, 128)?;
    let sites = input.sites(&child)?;
    let geometry = Geometry::from_frame(input.frame()?, settings)?;
    let mut image_trials = 0_u64;
    for i in 0..n {
        for j in 0..n {
            child.check_cancelled()?;
            if let Some(pair) = geometry.pair(input, &sites, i, j)? {
                image_trials = image_trials
                    .checked_add(pair.trials()?)
                    .ok_or_else(|| refused("image trial count overflow"))?;
                if image_trials > limits.image_trials {
                    return Err(refused("integer-image ceiling exceeded"));
                }
            }
        }
    }
    child.progress(Some(1), None, None);
    child.check_cancelled()?;
    let capacity =
        usize::try_from(image_trials).map_err(|_| refused("image count exceeds platform"))?;
    let count = capacity
        .checked_add(n)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| refused("output size overflow"))?;
    let storage = admit(ctx, count, 64)?;
    let mut offsets = Vec::with_capacity(n + 1);
    let mut images = Vec::with_capacity(capacity);
    for i in 0..n {
        offsets.push(images.len());
        for j in 0..n {
            child.check_cancelled()?;
            if let Some(pair) = geometry.pair(input, &sites, i, j)? {
                for x in pair.bounds[0][0]..=pair.bounds[0][1] {
                    for y in pair.bounds[1][0]..=pair.bounds[1][1] {
                        for z in pair.bounds[2][0]..=pair.bounds[2][1] {
                            child.check_cancelled()?;
                            if let Some(shift) = geometry.image(&pair, [x, y, z])? {
                                images.push(SiteImage { target: j, shift });
                            }
                        }
                    }
                }
            }
        }
    }
    offsets.push(images.len());
    child.progress(Some(2), None, Some(1.));
    child.check_cancelled()?;
    Ok(Candidates {
        settings,
        offsets,
        images,
        radius_upper: geometry.radius_upper(),
        site_pairs,
        image_trials,
        _storage: storage,
    })
}

fn validate(input: Input<'_>, settings: Settings, limits: Limits) -> Result<()> {
    let s = settings.max_principal_strain;
    let d = settings.max_site_displacement.as_bohr();
    if !s.is_finite()
        || !(0.0..=MAX_STRAIN).contains(&s)
        || !d.is_finite()
        || d < 0.
        || limits.site_pairs == 0
        || limits.image_trials == 0
    {
        return Err(invalid(
            "symmetry.site_candidates",
            "invalid strain, displacement or positive work ceilings",
        ));
    }
    let [a, b] = settings.anchor;
    if a >= input.len() || b >= input.len() || input.species(a) != input.species(b) {
        return Err(invalid(
            "symmetry.site_candidates",
            "anchor indices must name sites of the same species",
        ));
    }
    lifted::validate_rotation(settings.rotation)?;
    for (i, row) in settings.rotation.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if input.periodic()[i] != input.periodic()[j] && value != 0 {
                return Err(invalid(
                    "symmetry.site_candidates",
                    "rotation mixes periodic and nonperiodic directions",
                ));
            }
        }
    }
    Ok(())
}

fn pair_work(n: usize) -> Result<u64> {
    u64::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(n))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| refused("site-pair count overflow"))
}

fn refused(what: &str) -> QError {
    QError::Unsupported { what: format!("guarded site candidates: {what}"),
        hint: Some("Use a resolvable representation and sufficient explicit search/memory ceilings; no partial pool is returned.".into()) }
}
