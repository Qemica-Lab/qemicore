//! Explicit-reference-frame lattice and site fitting; never implicit idealization.
//!
//! Native finite-group averages with the existing license-reviewed Hall data.
//! Automatic setting/basis/origin discovery is separate and is not supplied here.

mod metric;
mod sites;
#[cfg(test)]
mod tests;

use super::{Entry, crystal::action};
use crate::{Crystal, crystal::admit, lattice::invalid, symmetry};
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Versioned metric/coordinate projection policy in a caller-supplied Hall frame.
pub const METHOD: &str = "native-hall-frame-fit/1";
/// Supported principal-strain ceiling; callers must explicitly choose their bound.
pub const MAX_ALLOWED_STRAIN: f64 = 0.25;

/// No default tolerance, reference-frame inference or automatic geometry mutation.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Initial Cartesian map tolerance; must resolve unique periodic images.
    pub matching_tolerance: Length,
    /// Final Cartesian residual limit, no larger than the initial tolerance.
    pub validation_tolerance: Length,
    /// Maximum absolute principal strain, in `0..=MAX_ALLOWED_STRAIN`.
    pub max_principal_strain: f64,
    /// Largest internal-coordinate correction measured with the fitted lattice.
    /// This excludes the separately reported homogeneous lattice strain.
    pub max_site_displacement: Length,
    /// Whole-call ceiling for both site-map passes: 2*m*n^2 target visits.
    pub max_site_tests: u64,
    /// Whole-call ceiling for both lifted actions: 2*m^2*n products.
    pub max_permutation_products: u64,
}

/// Measured changes and residuals, not an outward-rounded physical certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Largest original operation/site residual in Bohr.
    pub input_residual: Length,
    /// Largest final operation/site residual in Bohr.
    pub output_residual: Length,
    /// max |lambda(F)-1| of the positive Cartesian strain F.
    pub principal_strain: f64,
    /// Largest relative difference between realized and averaged metric entries.
    pub metric_residual: f64,
    /// Largest actual internal-coordinate displacement, using the fitted lattice.
    pub max_site_displacement: Length,
    /// Total operation/source/target visits across both map passes.
    pub site_tests: u64,
    /// Total exact permutation/image-lift products across both passes.
    pub permutation_products: u64,
}

/// Separate fitted structure, retaining input species/order and unwrapped images.
#[derive(Debug)]
pub struct Fitted<'ctx> {
    crystal: Crystal,
    hall_index: u16,
    corrections: Vec<[f64; 3]>,
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Fitted<'_> {
    /// New structure; the caller's original crystal is never modified.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Caller-selected reference setting. Not a detected maximal space group.
    pub fn hall_index(&self) -> u16 {
        self.hall_index
    }
    /// Actual output-minus-input fractional corrections, in original site order.
    /// Lattice strain is separate and is not included in these corrections.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Measured original/final residuals, displacement, strain and bounded work.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// Fit both lattice and motif to an explicitly supplied Hall reference frame.
///
/// Average R^T G R over the complete reference, then realize the averaged metric
/// with the positive symmetric Cartesian strain. Average the validated lifted
/// affine action to project coordinates in its fixed periodic-image branch.
/// This is not a global closest-crystal search over settings, origins or images.
/// The metric average defines the policy; it is not a least-strain optimizer.
///
/// Only bulk cells are supported. Preserve handedness, species, site order and
/// input unwrapped images. Report actual coordinate changes separately from
/// homogeneous strain. Validate every final rotation and every unique site map,
/// its permutation products and its image lifts, including representative-wrap
/// gauge changes. No energy, charge, ordinary-job or input-geometry mutation.
///
/// Retain 128*n bytes for output and coordinate scratch under the shared small-
/// allocation policy; initial and final actions each admit 32*(m*n+16*n) bytes.
/// Fixed-size metric work uses the existing native 3x3 eigensolver. All work
/// ceilings are whole-call, both map passes included; cancellation discards output.
///
/// # Errors
/// Refuses invalid bounds, nonbulk cells, ambiguous/inconsistent initial maps,
/// excessive strain/displacements, unrepresentable or numerically inconsistent
/// metrics/coordinates, changed image branches, final residual failures, work or
/// memory exhaustion and cancellation. No partial fitted crystal is returned.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    reference: &Entry<'_>,
    settings: Settings,
) -> Result<Fitted<'ctx>> {
    ctx.check_cancelled()?;
    validate(crystal, settings)?;
    let n = crystal.sites().len();
    let m = reference.operations().len();
    let site_bound = whole_bound(m, n, n)?;
    let product_bound = whole_bound(m, m, n)?;
    if site_bound > settings.max_site_tests || product_bound > settings.max_permutation_products {
        return Err(QError::Unsupported {
            what: "hall.fit whole-call work ceiling".into(),
            hint: Some("increase the explicit whole-call site/product limits".into()),
        });
    }
    let storage = admit(ctx, n, 128)?;
    let child = ctx.child("hall-fit");
    let initial = action::build(
        &child,
        crystal,
        reference,
        action::Limits {
            tolerance: settings.matching_tolerance,
            max_site_tests: settings.max_site_tests,
            max_permutation_products: settings.max_permutation_products,
        },
    )?;
    let (lattice, strain, metric_residual) = metric::run(
        &child,
        crystal.lattice(),
        reference,
        settings.max_principal_strain,
    )?;
    let (fitted, corrections, displacement) = sites::project(
        &child,
        crystal,
        reference,
        lattice,
        &initial,
        settings.max_site_displacement,
    )?;
    for op in reference.operations() {
        child.check_cancelled()?;
        symmetry::validate_rotation(&fitted, op.rotation)?;
    }
    let final_action = action::build(
        &child,
        &fitted,
        reference,
        action::Limits {
            tolerance: settings.validation_tolerance,
            max_site_tests: settings.max_site_tests - initial.site_tests,
            max_permutation_products: settings.max_permutation_products - initial.products,
        },
    )?;
    sites::check_branch(
        &child,
        crystal,
        &fitted,
        &corrections,
        reference,
        &initial,
        &final_action,
    )?;
    let diagnostics = Diagnostics {
        input_residual: Length::bohr(initial.residual),
        output_residual: Length::bohr(final_action.residual),
        principal_strain: strain,
        metric_residual,
        max_site_displacement: Length::bohr(displacement),
        site_tests: initial.site_tests + final_action.site_tests,
        permutation_products: initial.products + final_action.products,
    };
    child.progress(Some(1), Some(strain), Some(1.));
    child.check_cancelled()?;
    Ok(Fitted {
        crystal: fitted,
        hall_index: reference.metadata().hall_index,
        corrections,
        diagnostics,
        _storage: storage,
    })
}

fn validate(crystal: &Crystal, settings: Settings) -> Result<()> {
    let initial = settings.matching_tolerance.as_bohr();
    let final_tol = settings.validation_tolerance.as_bohr();
    let displacement = settings.max_site_displacement.as_bohr();
    if crystal.periodic() != [true; 3]
        || !initial.is_finite()
        || initial <= 0.
        || !final_tol.is_finite()
        || final_tol <= 0.
        || final_tol > initial
        || !settings.max_principal_strain.is_finite()
        || !(0.0..=MAX_ALLOWED_STRAIN).contains(&settings.max_principal_strain)
        || !displacement.is_finite()
        || displacement < 0.
    {
        return Err(invalid(
            "hall.fit",
            "expected bulk crystal and valid explicit fitting bounds",
        ));
    }
    Ok(())
}

fn whole_bound(a: usize, b: usize, c: usize) -> Result<u64> {
    u64::try_from(a)
        .ok()
        .and_then(|a| u64::try_from(b).ok().and_then(|b| a.checked_mul(b)))
        .and_then(|ab| u64::try_from(c).ok().and_then(|c| ab.checked_mul(c)))
        .and_then(|abc| abc.checked_mul(2))
        .ok_or_else(|| invalid("hall.fit", "whole-call work bound overflow"))
}
