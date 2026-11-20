//! Fixed records and selected geometry; no search, refit or wrapping.
use super::{count, failure};
use crate::{
    Crystal,
    symmetry::{
        joint_fit::source::{self, family::cross, validation},
        primitive_fits::AffineCollision,
        primitive_search, translation_frame,
    },
};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{automatic_symmetry::report as wire, cell::CellSite},
    units::Length,
};

pub(super) fn index(value: cross::Index) -> Result<wire::Index> {
    Ok(wire::Index {
        frame: count(value.frame)?,
        group: count(value.group)?,
    })
}

pub(super) fn frame(value: &primitive_search::Candidates<'_>) -> wire::FrameBasis {
    wire::FrameBasis {
        numerator: value.numerator(),
        multiplicity: value.multiplicity(),
        coordinate_transform: value.coordinate_transform(),
    }
}

pub(super) fn rejection(value: translation_frame::Rejection) -> Result<wire::FrameRejection> {
    Ok(match value {
        translation_frame::Rejection::SiteCount {
            site_count,
            translation_order,
        } => wire::FrameRejection::SiteCount {
            site_count: count(site_count)?,
            translation_order: count(translation_order)?,
        },
        translation_frame::Rejection::DuplicateTranslation {
            first_operation,
            second_operation,
            residue,
            denominator,
        } => wire::FrameRejection::DuplicateTranslation {
            first_operation: count(first_operation)?,
            second_operation: count(second_operation)?,
            residue,
            denominator,
        },
    })
}

pub(super) fn collision(value: AffineCollision) -> Result<wire::AffineCollision> {
    Ok(wire::AffineCollision {
        first_operation: count(value.first)?,
        second_operation: count(value.second)?,
        residue: value.residue,
        denominator: value.denominator,
    })
}

pub(super) fn physical(value: validation::Diagnostics) -> wire::PhysicalDiagnostics {
    wire::PhysicalDiagnostics {
        products: value.products,
        principal_strain: value.principal_strain,
        max_site_displacement_bohr: value.max_site_displacement,
        transport_residual_bohr: value.transport_residual,
        site_residual_bohr: value.site_residual,
        product_residual_bohr: value.product_residual,
    }
}

pub(super) fn fitting(value: source::Diagnostics) -> wire::FitDiagnostics {
    wire::FitDiagnostics {
        iterations: value.iterations,
        physical: wire::PhysicalDiagnostics {
            products: value.products,
            principal_strain: value.principal_strain,
            max_site_displacement_bohr: value.max_site_displacement,
            transport_residual_bohr: value.transport_residual,
            site_residual_bohr: value.site_residual,
            product_residual_bohr: value.product_residual,
        },
    }
}

pub(super) fn geometry(ctx: &Ctx, crystal: &Crystal) -> Result<wire::Geometry> {
    let crystal_hash = crystal.content_hash(ctx)?.to_hex();
    let mut sites = Vec::with_capacity(crystal.sites().len());
    for site in crystal.sites() {
        ctx.check_cancelled()?;
        sites.push(CellSite {
            z: site.z,
            fractional: site.fractional,
        });
    }
    Ok(wire::Geometry {
        crystal_hash,
        vectors_bohr: crystal
            .lattice()
            .vectors_bohr()
            .map(|row| row.map(Length::bohr)),
        periodic: crystal.periodic(),
        sites,
    })
}

pub(super) fn selected(
    ctx: &Ctx,
    value: &cross::Witness<'_, '_>,
    candidates: &primitive_search::Candidates<'_>,
) -> Result<wire::Selected> {
    use qemicore_common::schema::cell::CellOperation;
    let target = value.target();
    let members = candidates
        .groups()
        .group(target.group)
        .ok_or_else(|| failure("selected target group is missing"))?;
    if members.len() != value.translations().len() {
        return Err(failure("selected operation/translation lengths disagree"));
    }
    let mut operations = Vec::with_capacity(members.len());
    for (&member, &translation) in members.iter().zip(value.translations()) {
        ctx.check_cancelled()?;
        let action = candidates
            .groups()
            .action(member)
            .ok_or_else(|| failure("selected target action is missing"))?;
        operations.push(CellOperation {
            rotation: *action.rotation,
            translation,
        });
    }
    let supplied_primitive = geometry(ctx, value.primitive())?;
    let operation_geometry_hash = supplied_primitive.crystal_hash.clone();
    let mut fractional_corrections = Vec::with_capacity(value.fractional_corrections().len());
    for &correction in value.fractional_corrections() {
        ctx.check_cancelled()?;
        fractional_corrections.push(correction);
    }
    let mut representatives = Vec::with_capacity(candidates.representatives().len());
    for &site in candidates.representatives() {
        ctx.check_cancelled()?;
        representatives.push(count(site)?);
    }
    if candidates.mapping().len() != candidates.primitive_images().len() {
        return Err(failure("selected mapping/image lengths disagree"));
    }
    let mut mapping = Vec::with_capacity(candidates.mapping().len());
    let mut images = Vec::with_capacity(candidates.primitive_images().len());
    for (&site, &image) in candidates
        .mapping()
        .iter()
        .zip(candidates.primitive_images())
    {
        ctx.check_cancelled()?;
        mapping.push(count(site)?);
        images.push(image);
    }
    Ok(wire::Selected {
        target: index(target)?,
        donor: index(value.donor())?,
        fitted_source: geometry(ctx, value.crystal())?,
        supplied_primitive,
        fractional_corrections,
        frame: wire::FrameTransport {
            basis: frame(candidates),
            representatives,
            mapping,
            images,
        },
        operations,
        operation_basis: wire::OperationBasis::SelectedSuppliedPrimitive,
        operation_geometry_hash,
        origin: value.origin(),
        diagnostics: physical(value.diagnostics()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_frame_and_affine_rejections_preserve_original_witness_indices_and_residues() {
        let first = usize::MAX - 1;
        let second = usize::MAX;
        let residue = [i64::from(u32::MAX) - 1, 0, 1];
        let denominator = u32::MAX;
        assert_eq!(
            rejection(translation_frame::Rejection::SiteCount {
                site_count: first,
                translation_order: second
            })
            .unwrap(),
            wire::FrameRejection::SiteCount {
                site_count: u64::try_from(first).unwrap(),
                translation_order: u64::try_from(second).unwrap(),
            }
        );
        assert_eq!(
            rejection(translation_frame::Rejection::DuplicateTranslation {
                first_operation: first,
                second_operation: second,
                residue,
                denominator
            })
            .unwrap(),
            wire::FrameRejection::DuplicateTranslation {
                first_operation: u64::try_from(first).unwrap(),
                second_operation: u64::try_from(second).unwrap(),
                residue,
                denominator,
            }
        );
        assert_eq!(
            collision(AffineCollision {
                first,
                second,
                residue,
                denominator
            })
            .unwrap(),
            wire::AffineCollision {
                first_operation: u64::try_from(first).unwrap(),
                second_operation: u64::try_from(second).unwrap(),
                residue,
                denominator,
            }
        );
    }
}
