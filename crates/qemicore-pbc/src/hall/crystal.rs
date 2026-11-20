//! Physical Hall/Wyckoff assignment from a completed native conventional conversion.
//!
//! Native algebra and the existing license-reviewed reference data are composed;
//! no external implementation, dependency, service or download is introduced.

pub(super) mod action;
mod basis;

use super::{Catalogue, matching};
use crate::{
    Crystal, Lattice, Site, conventional, crystal::admit, lattice::invalid, origin, symmetry,
    wyckoff,
};
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Versioned conventional-crystal assignment policy.
pub const METHOD: &str = "native-conventional-hall-assignment/3";
/// Fixed complete proper signed-axis search, identity first; not arbitrary basis search.
pub const MAX_BASIS_TRIALS: usize = 24;

/// Explicit setting choice, tolerances and separate aggregate work ceilings.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// None selects the smallest compatible Hall index in the first passing basis.
    /// Some(index) searches for that exact setting across proper signed-axis bases.
    pub preferred_hall_index: Option<u16>,
    /// Origin-search tolerance and work ceilings shared across every basis/catalogue.
    pub origin: origin::Settings,
    /// Point-classification tolerance; both counters are shared across all sites.
    pub points: wyckoff::site::Settings,
    /// Physical reference-operation/site tolerance after the origin shift.
    pub cartesian_tolerance: Length,
    /// Upper bound m*n²*(n+1) for the shared whole-group site validator.
    pub max_validation_steps: u64,
    /// Maximum m*n² operation/source/target visits for unique site permutations.
    pub max_site_tests: u64,
    /// Maximum m²*n exact permutation/image-lift composition checks.
    pub max_permutation_products: u64,
}

/// Reference label and source lineage for one conventional site, in original order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteLabel {
    /// Point classification in the selected reference frame.
    pub point: wyckoff::site::Assignment,
    /// Minimal independent coordinates of the same classified representative.
    /// The input/reference site itself is never replaced by its reconstruction.
    pub parameterization: wyckoff::parameters::Parameterization,
    /// Smallest conventional/reference site index in the same element orbit.
    pub equivalent_site: usize,
    /// Primitive site index in the caller's native conversion.
    pub primitive_source: usize,
    /// Centering coset index in the caller's native conversion.
    pub centering_coset: usize,
}

/// Aggregate basis/origin search and bounded physical-validation/classification work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Proper signed-axis bases tried, including the identity-first attempt.
    pub basis_trials: usize,
    /// Full reference origin searches across every attempted basis.
    pub origin_searches: usize,
    /// Origin candidates across every basis, including all input self-validations.
    pub origin_candidates: u64,
    /// Operation-pair tests across every attempted basis/catalogue.
    pub origin_pair_tests: u64,
    /// Admitted validator work bound, not a runtime measurement.
    pub validation_steps_bound: u64,
    /// Operation/source/target visits including unlike-element candidates.
    pub site_tests: u64,
    /// Exact site-permutation and integer-image composition checks.
    pub permutation_products: u64,
    /// Aggregate point image-pair tests, without per-site ceiling resets.
    pub point_pair_tests: u64,
    /// Aggregate coordinate-projector tests, including rejected letters.
    pub projector_tests: u64,
    /// Largest Cartesian residual in the selected unique site permutations.
    pub max_site_residual: Length,
}

/// A selected physical reference representation and all algebraic alternatives.
#[derive(Debug)]
pub struct Assignment<'ctx> {
    crystal: Crystal,
    basis: conventional::Basis,
    reference_transform: [[i32; 3]; 3],
    number: u16,
    selected: matching::SettingMatch,
    matches: matching::Matches<'ctx>,
    sites: Vec<SiteLabel>,
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Assignment<'_> {
    /// Reference crystal: properly permuted lattice, same species/site order.
    /// Fractional sites are P*f_conventional minus the selected reference origin.
    /// The caller's crystal, charges and ordinary calculation remain untouched.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Source conventional basis relative to the primitive input, before reference P.
    pub fn basis(&self) -> &conventional::Basis {
        &self.basis
    }
    /// Proper signed permutation P: reference lattice rows = P*conventional rows.
    /// Reference fractional sites = P*f_conventional - selected().origin.
    pub fn reference_transform(&self) -> [[i32; 3]; 3] {
        self.reference_transform
    }
    /// Unique international number shared by all origin-compatible settings.
    pub fn international_number(&self) -> u16 {
        self.number
    }
    /// Chosen setting and origin measured after reference_transform(), revalidated physically.
    pub fn selected(&self) -> matching::SettingMatch {
        self.selected
    }
    /// Algebraic alternatives and origin counts for the selected basis only.
    /// Total search work is in diagnostics(); only selected() is physically labeled.
    pub fn matches(&self) -> &matching::Matches<'_> {
        &self.matches
    }
    /// One label per output/conventional site, with source and element-orbit lineage.
    pub fn sites(&self) -> &[SiteLabel] {
        &self.sites
    }
    /// Work and measured Cartesian reconstruction diagnostics.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// Assign a Hall type and Wyckoff/site orbits to a native conventional crystal.
///
/// Requiring a `Conversion` carries completed primitive detection and conventional
/// group transport into this API. Try the unchanged basis first, then the other
/// 23 proper signed-axis permutations in lexicographic matrix order if needed.
/// Each attempt searches all references with globally shared origin ceilings.
/// Choose the requested setting, or the smallest compatible Hall index in the
/// first passing basis, requiring one international type among its matches.
/// Transform/shift a copy of the motif, revalidate the selected exact reference group
/// against its metric/sites, and establish unique element-preserving permutations.
/// Their full composition law, including integer periodic-image lifts and the
/// reference representatives' lattice-translation carry, is checked before
/// deriving site orbits. Every point
/// label must agree with its physical orbit size and all other members' labels.
///
/// Origin, point, physical matching and permutation work limits are explicit;
/// the point ceilings are aggregate over the crystal. Large variable-sized storage
/// uses retained/scratch reservations. Final progress cancellation returns no output.
/// No geometry idealization, charge transformation or ordinary-job mutation occurs.
///
/// No arbitrary shear, rescaling, reflection or universal basis search is supplied.
/// A missing match is unsupported, never proof that the crystal has no space group.
/// Choosing a Hall index/origin is a recorded representation policy, not uniqueness
/// under all possible settings. This does not provide periodic job dispatch or
/// outward-rounded physical symmetry certification.
///
/// # Errors
/// Refuses missing/mixed-type matches, unavailable choices, invalid or ambiguous
/// physical site maps, inconsistent group actions/orbit labels, work exhaustion,
/// memory failure and cancellation. No partial labels or matches are exposed.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    conversion: &conventional::crystal::Conversion<'_>,
    hall: &Catalogue<'_>,
    wyckoff: &wyckoff::Catalogue<'_>,
    settings: Settings,
) -> Result<Assignment<'ctx>> {
    ctx.check_cancelled()?;
    if let Some(index) = settings.preferred_hall_index {
        hall.entry(index)?;
    }
    let search = basis::run(ctx, hall, conversion.operations(), settings)?;
    let selected = search.selected;
    let reference = hall.entry(selected.hall_index)?;
    let n = conversion.crystal().sites().len();
    let bound = validation_bound(n, reference.operations().len())?;
    if bound > settings.max_validation_steps {
        return Err(exhausted("physical validation"));
    }
    let storage = admit(ctx, n, 512)?;
    let _group_storage = admit(ctx, reference.operations().len(), 256)?;
    let child = ctx.child("hall-crystal");
    let crystal = shifted(
        &child,
        conversion.crystal(),
        search.transform,
        selected.transformation.origin,
    )?;
    let operations: Vec<_> = reference
        .operations()
        .iter()
        .map(|op| op.fractional())
        .collect();
    symmetry::validate_group(&child, &crystal, &operations, settings.cartesian_tolerance)?;
    let action = action::run(&child, &crystal, reference, settings)?;
    let (sites, pair_tests, projector_tests) = labels(
        &child,
        conversion,
        (hall, wyckoff),
        &crystal,
        selected.hall_index,
        &action,
        settings.points,
    )?;
    child.check_cancelled()?;
    Ok(Assignment {
        crystal,
        basis: *conversion.basis(),
        reference_transform: search.transform,
        number: search.number,
        selected,
        matches: search.matches,
        sites,
        diagnostics: Diagnostics {
            basis_trials: search.trials,
            origin_searches: search.origin_searches,
            origin_candidates: search.candidates,
            origin_pair_tests: search.pair_tests,
            validation_steps_bound: bound,
            site_tests: action.site_tests,
            permutation_products: action.products,
            point_pair_tests: pair_tests,
            projector_tests,
            max_site_residual: Length::bohr(action.residual),
        },
        _storage: storage,
    })
}

fn select(
    hall: &Catalogue<'_>,
    matches: &matching::Matches<'_>,
) -> Result<(matching::SettingMatch, u16)> {
    let first = matches
        .entries()
        .first()
        .ok_or_else(|| exhausted("no compatible reference in this basis"))?;
    let number = hall
        .entry(first.hall_index)?
        .metadata()
        .international_number;
    for found in matches.entries() {
        if hall
            .entry(found.hall_index)?
            .metadata()
            .international_number
            != number
        {
            return Err(invalid(
                "hall.crystal.type",
                "compatible settings disagree on international number",
            ));
        }
    }
    Ok((*first, number))
}

fn shifted(
    ctx: &Ctx,
    source: &Crystal,
    transform: [[i32; 3]; 3],
    origin: [f64; 3],
) -> Result<Crystal> {
    let mut sites = Vec::with_capacity(source.sites().len());
    for site in source.sites() {
        ctx.check_cancelled()?;
        let mapped = basis::coordinate(transform, site.fractional);
        let fractional = std::array::from_fn(|i| mapped[i] - origin[i]);
        if fractional
            .iter()
            .any(|v| !v.is_finite() || v.abs() >= 4_503_599_627_370_496.)
        {
            return Err(invalid(
                "hall.crystal.fractional",
                "shifted magnitudes must remain below 2^52",
            ));
        }
        sites.push(Site {
            z: site.z,
            fractional,
        });
    }
    let lattice = if transform == symmetry::Operation::IDENTITY.rotation {
        *source.lattice()
    } else {
        Lattice::new(
            basis::lattice(transform, source.lattice().vectors_bohr()).map(|r| r.map(Length::bohr)),
        )?
    };
    Crystal::new(ctx, lattice, source.periodic(), sites)
}

fn labels(
    ctx: &Ctx,
    conversion: &conventional::crystal::Conversion<'_>,
    (hall, wyckoff): (&Catalogue<'_>, &wyckoff::Catalogue<'_>),
    crystal: &Crystal,
    index: u16,
    action: &action::Action<'_>,
    settings: wyckoff::site::Settings,
) -> Result<(Vec<SiteLabel>, u64, u64)> {
    let mut labels: Vec<SiteLabel> = Vec::with_capacity(crystal.sites().len());
    let mut pair_tests = 0;
    let mut projector_tests = 0;
    for (i, site) in crystal.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let remaining = wyckoff::site::Settings {
            max_pair_tests: settings.max_pair_tests - pair_tests,
            max_projector_tests: settings.max_projector_tests - projector_tests,
            ..settings
        };
        if remaining.max_pair_tests == 0 || remaining.max_projector_tests == 0 {
            return Err(exhausted("aggregate point classification"));
        }
        let parameterization =
            wyckoff::parameters::run(ctx, hall, wyckoff, index, site.fractional, remaining)?;
        let point = *parameterization.assignment();
        pair_tests += point.pair_tests;
        projector_tests += point.projector_tests;
        let orbit = &action.orbits[i];
        if usize::from(point.multiplicity) != orbit.size {
            return Err(invalid(
                "hall.crystal.orbit",
                "physical and reference orbit sizes disagree",
            ));
        }
        if orbit.representative != i {
            let first = labels.get(orbit.representative).ok_or_else(|| {
                invalid("hall.crystal.orbit", "noncanonical orbit representative")
            })?;
            if first.point.letter != point.letter
                || first.point.rank != point.rank
                || first.point.site_symmetry != point.site_symmetry
            {
                return Err(invalid(
                    "hall.crystal.orbit",
                    "equivalent sites have inconsistent reference labels",
                ));
            }
        }
        let (primitive_source, centering_coset) = conversion
            .source(i)
            .ok_or_else(|| invalid("hall.crystal.source", "missing source lineage"))?;
        labels.push(SiteLabel {
            point,
            parameterization,
            equivalent_site: orbit.representative,
            primitive_source,
            centering_coset,
        });
        ctx.progress(
            Some(i as u64 + 1),
            None,
            Some((i + 1) as f64 / crystal.sites().len() as f64),
        );
    }
    Ok((labels, pair_tests, projector_tests))
}

fn validation_bound(n: usize, m: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| exhausted("site count overflow"))?;
    u64::try_from(m)
        .ok()
        .and_then(|m| m.checked_mul(n))
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| n.checked_add(1).and_then(|n| v.checked_mul(n)))
        .ok_or_else(|| exhausted("physical validation bound overflow"))
}

fn exhausted(what: &str) -> QError {
    QError::Unsupported {
        what: format!("native crystal Hall assignment: {what}"),
        hint: None,
    }
}
