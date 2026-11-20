//! Native point classification in an explicitly supplied Hall reference frame.
//!
//! For an idempotent affine coordinate map P, y is in its image exactly when
//! P(y)=y. A point belongs to a Wyckoff orbit when some group image satisfies
//! that condition and its actual orbit multiplicity matches the reference.
//! This elementary orbit/fixed-point construction is native code; only the
//! separately license-reviewed, attributed BSD-3-Clause reference data is used.

mod orbit;

use super::{Catalogue, Position};
use crate::{crystal::admit, hall, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Versioned reference-frame point classification convention.
pub const METHOD: &str = "native-wyckoff-site/1";

/// Explicit fractional tolerance and whole-call deterministic work ceilings.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Componentwise fractional tolerance, 1e-12 through 1e-6 inclusive.
    /// Pair separations in (tolerance, 2*tolerance] are refused as unresolved.
    pub fractional_tolerance: f64,
    /// Maximum unordered pairs of group images tested, across the whole call.
    pub max_pair_tests: u64,
    /// Maximum candidate-projector/image fixed-point tests across the whole call.
    pub max_projector_tests: u64,
}

/// One tolerance-resolved reference label, not a crystal symmetry certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Assignment {
    /// The caller's explicit reference setting, never inferred from a point.
    pub hall_index: u16,
    /// Case-sensitive reference letter, including uppercase A where applicable.
    pub letter: char,
    /// Actual distinct orbit size after tolerance-resolved image partitioning.
    pub multiplicity: u16,
    /// Number of group operations per orbit point; group order / multiplicity.
    pub stabilizer_order: u16,
    /// Retained reference site-symmetry label, not an independently derived class.
    pub site_symmetry: &'static str,
    /// Number of free parameters in this reference position's coordinate map.
    pub rank: u8,
    /// First lexicographically ordered group image passing the coordinate map.
    /// All components lie in [0,1); this is not an idealized/snapped coordinate.
    /// It also supplies a redundant parameter vector for the idempotent map,
    /// to within `max_projector_residual`, not a minimal parameter basis.
    pub representative: [f64; 3],
    /// Largest within-class componentwise image residual on the fractional torus.
    pub max_orbit_residual: f64,
    /// Componentwise fixed-point residual of the returned representative.
    pub max_projector_residual: f64,
    /// Actual unordered image-pair comparisons.
    pub pair_tests: u64,
    /// Actual projector/image comparisons, including rejected candidate letters.
    pub projector_tests: u64,
}

/// Classify one point under a chosen Hall setting, without changing its frame.
///
/// The fractional point must already use the selected reference basis and origin.
/// All reference group images are wrapped, sorted and partitioned. Near-boundary
/// pair separations, non-equivalence or unequal class sizes are refused. Only
/// positions with the resulting actual multiplicity are considered; each is
/// tested against every group image using its affine projector's fixed points.
/// Exactly one letter must pass, with no competing letter within twice tolerance.
/// Special parameter values therefore select their smaller actual orbit rather
/// than inheriting the multiplicity of a generating general-position map.
///
/// Cancellation and both work ceilings apply throughout; no partial result is
/// returned. Scratch is bounded by 192 images and their pair relation, with a
/// conservative reservation of at most 319,488 bytes, below the unchanged 1 MiB
/// uncharged-small-allocation threshold. No retained dynamic output/global cache.
///
/// This is fractional reference-point classification, not metric/site-species
/// validation, full crystal group detection, automatic Hall assignment, origin
/// fitting or a physical error certificate. No coordinates are snapped. No new
/// external code, reference data, dependency, process or runtime download is used.
///
/// # Errors
/// Refuses invalid settings/index, nonfinite coordinates or magnitudes >= 2^52,
/// ambiguous/inconsistent image classes or labels, unresolved projector matches,
/// exhausted work, admission failure and cancellation, including the final event.
pub fn run(
    ctx: &Ctx,
    hall: &hall::Catalogue<'_>,
    catalogue: &Catalogue<'_>,
    hall_index: u16,
    fractional: [f64; 3],
    settings: Settings,
) -> Result<Assignment> {
    ctx.check_cancelled()?;
    validate(fractional, settings)?;
    let group = hall.entry(hall_index)?;
    let positions = catalogue.setting(hall_index)?;
    let n = group.operations().len();
    let _storage = admit(ctx, n * n + 16 * n, 8)?;
    let child = ctx.child("wyckoff-site");
    let mut work = Work {
        ctx: &child,
        settings,
        pair_tests: 0,
        projector_tests: 0,
    };
    let images = orbit::images(group, fractional);
    let partition = orbit::partition(&mut work, &images)?;
    child.progress(Some(1), None, Some(0.5));
    let (position, representative, residual) =
        select(&mut work, positions, &images, partition.count)?;
    child.progress(Some(2), None, Some(1.));
    child.check_cancelled()?;
    Ok(Assignment {
        hall_index,
        letter: position.letter,
        multiplicity: position.multiplicity,
        stabilizer_order: u16::try_from(n / partition.count)
            .map_err(|_| invalid("wyckoff.site", "stabilizer overflow"))?,
        site_symmetry: position.site_symmetry,
        rank: position.rank,
        representative,
        max_orbit_residual: partition.residual,
        max_projector_residual: residual,
        pair_tests: work.pair_tests,
        projector_tests: work.projector_tests,
    })
}

fn validate(fractional: [f64; 3], s: Settings) -> Result<()> {
    if !s.fractional_tolerance.is_finite()
        || !(1e-12..=1e-6).contains(&s.fractional_tolerance)
        || s.max_pair_tests == 0
        || s.max_projector_tests == 0
    {
        return Err(invalid(
            "wyckoff.site.settings",
            "invalid tolerance or zero work ceiling",
        ));
    }
    if fractional
        .iter()
        .any(|v| !v.is_finite() || v.abs() >= 4_503_599_627_370_496.)
    {
        return Err(invalid(
            "wyckoff.site.fractional",
            "expected finite magnitudes below 2^52",
        ));
    }
    Ok(())
}

struct Work<'a> {
    ctx: &'a Ctx,
    settings: Settings,
    pair_tests: u64,
    projector_tests: u64,
}

impl Work<'_> {
    fn pair(&mut self) -> Result<()> {
        self.ctx.check_cancelled()?;
        if self.pair_tests == self.settings.max_pair_tests {
            return Err(exhausted("image pair"));
        }
        self.pair_tests += 1;
        Ok(())
    }
    fn projector(&mut self) -> Result<()> {
        self.ctx.check_cancelled()?;
        if self.projector_tests == self.settings.max_projector_tests {
            return Err(exhausted("projector"));
        }
        self.projector_tests += 1;
        Ok(())
    }
}

fn exhausted(kind: &str) -> QError {
    QError::Unsupported {
        what: format!("native Wyckoff site: {kind} work ceiling reached"),
        hint: None,
    }
}

type Selected = (Position<'static>, [f64; 3], f64);

fn select(
    work: &mut Work<'_>,
    positions: &[Position<'static>],
    images: &[[f64; 3]],
    count: usize,
) -> Result<Selected> {
    let mut selected = None;
    let mut possible_letters = 0;
    for &p in positions {
        if usize::from(p.multiplicity) != count {
            continue;
        }
        let mut first = None;
        let mut possible = false;
        for &image in images {
            work.projector()?;
            let mapped = std::array::from_fn(|i| {
                (f64::from(p.coefficients[i][0]) * image[0]
                    + f64::from(p.coefficients[i][1]) * image[1])
                    + f64::from(p.coefficients[i][2]) * image[2]
                    + f64::from(p.translation_twenty_fourths[i]) / 24.
            });
            let residual = orbit::distance(mapped, image);
            possible |= residual <= 2. * work.settings.fractional_tolerance;
            if residual <= work.settings.fractional_tolerance && first.is_none() {
                first = Some((p, image, residual));
            }
        }
        possible_letters += usize::from(possible);
        if first.is_some() {
            if selected.is_some() {
                return Err(invalid(
                    "wyckoff.site.label",
                    "multiple reference letters pass tolerance",
                ));
            }
            selected = first;
        }
    }
    if possible_letters != 1 {
        return Err(invalid(
            "wyckoff.site.label",
            "ambiguous or unresolved reference letter",
        ));
    }
    selected.ok_or_else(|| invalid("wyckoff.site.label", "no coordinate map passes tolerance"))
}
