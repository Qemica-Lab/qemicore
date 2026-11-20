//! Conventional motif expansion and exact affine-operation basis conjugation.
//!
//! With ordered lattice rows transformed by M, fractional columns transform by
//! Q=M^-T and affine operations by (Q W Q^-1, Q t). Each centering coset must
//! then be added to both the motif and the transformed operation translations.
//! See Togo et al., <https://arxiv.org/abs/1808.01590>, appendix C. No external
//! code, symmetry database, coordinate idealization or origin shift is used.

mod transform;

use super::Basis;
use crate::{
    Crystal, Site,
    crystal::admit,
    lattice::invalid,
    primitive,
    symmetry::{self, Operation},
};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Identity of conventional motif/operation transport without geometry fitting.
pub const METHOD: &str = "native-conventional-crystal/1";

/// Explicit basis, reconstruction and whole-group validation limits.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Conventional lattice-basis work and numerical controls.
    pub basis: super::Settings,
    /// Positive Cartesian tolerance for site reconstruction and group validation.
    /// It does not change the primitive search that the caller already completed.
    pub site_tolerance: Length,
    /// Upper bound on m*n²*(n+1) adjacency/matching target visits for m operations
    /// and n output sites, checked before site allocation or group validation.
    /// The finite group's separate closure work is bounded by its operation cap.
    pub max_matching_steps: u64,
}

/// Expanded conventional motif and a revalidated complete affine group.
#[derive(Debug)]
pub struct Conversion<'ctx> {
    crystal: Crystal,
    basis: Basis,
    operations: Vec<Operation>,
    max_residual: Length,
    tolerance: Length,
    matching_steps_bound: u64,
    _sites_storage: Reservation<'ctx>,
    _group_storage: Reservation<'ctx>,
}

impl Conversion<'_> {
    /// Conventional crystal, preserving primitive-site-major/coset-minor order.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Exact input-relative lattice relation, centering and basis work diagnostics.
    pub fn basis(&self) -> &Basis {
        &self.basis
    }
    /// Canonically ordered affine group, validated against the expanded motif.
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    /// Primitive source index and centering-coset index for an output site.
    /// Returns None for an index outside the output crystal.
    pub fn source(&self, output_site: usize) -> Option<(usize, usize)> {
        let count = self.basis.index as usize;
        (output_site < self.crystal.sites().len())
            .then_some((output_site / count, output_site % count))
    }
    /// Largest measured site displacement from old Cartesian position plus its
    /// specified new-lattice centering translation, without wrapping either side.
    pub fn max_cartesian_residual(&self) -> Length {
        self.max_residual
    }
    /// Explicit caller reconstruction and group-validation tolerance.
    pub fn tolerance(&self) -> Length {
        self.tolerance
    }
    /// Admitted upper bound on matching target visits, not measured runtime.
    pub fn matching_steps_bound(&self) -> u64 {
        self.matching_steps_bound
    }
}

/// Expand a native primitive motif into its symmetry-oriented conventional cell.
///
/// Every primitive site produces `basis.index` same-element sites using the exact
/// centering quotient. Source coordinates remain unwrapped; no atom averaging,
/// origin shift, body rotation or electronic/point-charge assignment occurs.
/// Affine rotations are conjugated with exact integer numerator arithmetic and
/// must divide exactly. Translations and all centering copies are independently
/// validated as one complete group against the returned metric and sites.
/// Large retained storage follows the shared 1 MiB reservation policy until drop.
///
/// This does not assign a Hall setting, international space-group number or
/// Wyckoff label, nor alter an ordinary calculation's input geometry or charges.
///
/// # Errors
/// Propagates native basis refusals. Refuses invalid tolerance, excessive matching
/// work, count/integer overflow, fractional magnitudes at least 2^52, reconstruction
/// loss, nonintegral rotations, invalid transformed groups, memory exhaustion and
/// cancellation. No partially transformed crystal or operation set is returned.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    primitive: &primitive::Reduction<'_>,
    settings: Settings,
) -> Result<Conversion<'ctx>> {
    ctx.check_cancelled()?;
    if !settings.site_tolerance.as_bohr().is_finite() || settings.site_tolerance.as_bohr() <= 0. {
        return Err(invalid(
            "conventional.site_tolerance",
            "expected a positive finite length",
        ));
    }
    let basis = super::run(ctx, primitive, settings.basis)?;
    let count = primitive
        .crystal()
        .sites()
        .len()
        .checked_mul(basis.index as usize)
        .ok_or_else(|| invalid("conventional.sites", "site count overflow"))?;
    let group_count = primitive
        .symmetry()
        .operations()
        .len()
        .checked_mul(basis.index as usize)
        .ok_or_else(|| invalid("conventional.operations", "operation count overflow"))?;
    let matching_steps_bound = work_bound(count, group_count)?;
    if matching_steps_bound > settings.max_matching_steps {
        return Err(invalid(
            "conventional.max_matching_steps",
            "whole-group matching work exceeds limit",
        ));
    }
    let sites_storage = admit(ctx, count, 128)?;
    let group_storage = admit(ctx, group_count, 1024)?;
    let transform = transform::Transform::new(basis.transform)?;
    let (crystal, max_residual) = expand(
        ctx,
        primitive.crystal(),
        &basis,
        &transform,
        settings.site_tolerance,
    )?;
    let mut operations = Vec::with_capacity(group_count);
    for &op in primitive.symmetry().operations() {
        ctx.check_cancelled()?;
        let rotation = transform.rotation(op.rotation)?;
        let translation = transform.fractional(op.translation)?;
        for t in &basis.translation_numerators[..basis.index as usize] {
            let translation =
                std::array::from_fn(|i| translation[i] + t[i] as f64 / f64::from(basis.index));
            operations.push(Operation {
                rotation,
                translation,
            });
        }
    }
    let validated = symmetry::validate_group(ctx, &crystal, &operations, settings.site_tolerance)?;
    if validated.operations.len() != group_count {
        return Err(invalid(
            "conventional.operations",
            "transformed group lost distinct operations",
        ));
    }
    let class = crate::point_group::from_validated(ctx, &validated)?;
    if class != basis.point_group {
        return Err(invalid(
            "conventional.operations",
            "transformed point group changed",
        ));
    }
    ctx.check_cancelled()?;
    Ok(Conversion {
        crystal,
        basis,
        operations: validated.operations,
        max_residual,
        tolerance: settings.site_tolerance,
        matching_steps_bound,
        _sites_storage: sites_storage,
        _group_storage: group_storage,
    })
}

fn work_bound(n: usize, m: usize) -> Result<u64> {
    if m == 0 || m > 384 {
        return Err(invalid(
            "conventional.operations",
            "expected one through 384 operations",
        ));
    }
    let n = u64::try_from(n).map_err(|_| invalid("conventional.sites", "site count overflow"))?;
    u64::try_from(m)
        .ok()
        .and_then(|m| m.checked_mul(n))
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| n.checked_add(1).and_then(|n| v.checked_mul(n)))
        .ok_or_else(|| {
            invalid(
                "conventional.max_matching_steps",
                "matching work bound overflow",
            )
        })
}

fn expand(
    ctx: &Ctx,
    original: &Crystal,
    basis: &Basis,
    transform: &transform::Transform,
    tolerance: Length,
) -> Result<(Crystal, Length)> {
    let mut sites = Vec::with_capacity(original.sites().len() * basis.index as usize);
    let mut max_residual = 0.0_f64;
    for site in original.sites() {
        ctx.check_cancelled()?;
        let base = transform.fractional(site.fractional)?;
        let old = original.lattice().cartesian(site.fractional)?;
        for t in &basis.translation_numerators[..basis.index as usize] {
            let shift = t.map(|x| x as f64 / f64::from(basis.index));
            let fractional = std::array::from_fn(|i| base[i] + shift[i]);
            transform::check_fractional(fractional)?;
            let new = basis.lattice.cartesian(fractional)?;
            let offset = basis.lattice.cartesian(shift)?;
            let residual = (new.x - (old.x + offset.x))
                .hypot(new.y - (old.y + offset.y))
                .hypot(new.z - (old.z + offset.z));
            if !residual.is_finite() || residual > tolerance.as_bohr() {
                return Err(invalid(
                    "conventional.sites",
                    "Cartesian reconstruction exceeds site tolerance",
                ));
            }
            max_residual = max_residual.max(residual);
            sites.push(Site {
                z: site.z,
                fractional,
            });
        }
    }
    Ok((
        Crystal::new(ctx, basis.lattice, [true; 3], sites)?,
        Length::bohr(max_residual),
    ))
}

#[cfg(test)]
mod tests {
    use super::work_bound;

    #[test]
    fn matching_work_counts_include_adjacency_and_augmenting_search() {
        assert_eq!(work_bound(8, 192).unwrap(), 192 * 64 * 9);
        assert!(work_bound(usize::MAX, 48).is_err());
        assert!(work_bound(1, 385).is_err());
        assert!(work_bound(1, 0).is_err());
    }
}
