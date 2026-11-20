//! Existing native fit composed before detection, with explicit source lineage.
use crate::periodic::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::CellSite,
        cell_fit::{CellFitResult, CellFitSpec},
    },
    units::Length,
};
use qemicore_pbc::{
    Crystal,
    hall::{self, fit},
    point_group,
};

pub(super) fn validate(s: CellFitSpec) -> Result<()> {
    let initial = s.matching_tolerance_bohr.as_bohr();
    let final_tol = s.validation_tolerance_bohr.as_bohr();
    let displacement = s.max_site_displacement_bohr.as_bohr();
    if !(1..=530).contains(&s.hall_index)
        || !initial.is_finite()
        || initial <= 0.
        || !final_tol.is_finite()
        || final_tol <= 0.
        || final_tol > initial
        || !s.max_principal_strain.is_finite()
        || !(0.0..=fit::MAX_ALLOWED_STRAIN).contains(&s.max_principal_strain)
        || !displacement.is_finite()
        || displacement < 0.
        || s.max_site_tests == 0
        || s.max_permutation_products == 0
    {
        return Err(invalid(
            "cell.symmetry.fit",
            "requires Hall index 1..=530, positive finite initial/final tolerances with final <= initial, strain in 0..=0.25, nonnegative displacement and positive aggregate work ceilings",
        ));
    }
    Ok(())
}

pub(super) fn validate_geometry(ctx: &Ctx, crystal: &Crystal, s: CellFitSpec) -> Result<()> {
    validate(s)?;
    point_group::classify(ctx, crystal, &[], s.matching_tolerance_bohr)?;
    Ok(())
}

/// Owned diagnostic sites/corrections, metadata and serialization allowance.
pub(super) fn retained_bytes(n: u64) -> u64 {
    n.saturating_mul(4096).saturating_add(65_536)
}

/// Two simultaneous 32*(192*n+16*n) native actions, output, hashing and
/// catalogue storage. Also covers the retained native fit during later searches.
pub(super) fn scratch_bytes(n: u64) -> u64 {
    n.saturating_mul(16_384).saturating_add(2_097_152)
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    s: CellFitSpec,
) -> Result<(fit::Fitted<'ctx>, CellFitResult)> {
    validate(s)?;
    let catalogue = hall::run(ctx)?;
    let fitted = fit::run(
        ctx,
        crystal,
        catalogue.entry(s.hall_index)?,
        fit::Settings {
            matching_tolerance: s.matching_tolerance_bohr,
            validation_tolerance: s.validation_tolerance_bohr,
            max_principal_strain: s.max_principal_strain,
            max_site_displacement: s.max_site_displacement_bohr,
            max_site_tests: s.max_site_tests,
            max_permutation_products: s.max_permutation_products,
        },
    )?;
    let d = fitted.diagnostics();
    let result = CellFitResult {
        method: fit::METHOD.into(),
        source_crystal_hash: crystal.content_hash(ctx)?.to_string(),
        crystal_hash: fitted.crystal().content_hash(ctx)?.to_string(),
        hall_index: fitted.hall_index(),
        vectors_bohr: fitted
            .crystal()
            .lattice()
            .vectors_bohr()
            .map(|r| r.map(Length::bohr)),
        sites: fitted
            .crystal()
            .sites()
            .iter()
            .map(|s| {
                ctx.check_cancelled()?;
                Ok(CellSite {
                    z: s.z,
                    fractional: s.fractional,
                })
            })
            .collect::<Result<_>>()?,
        fractional_corrections: fitted.fractional_corrections().to_vec(),
        input_residual_bohr: d.input_residual,
        output_residual_bohr: d.output_residual,
        principal_strain: d.principal_strain,
        metric_residual: d.metric_residual,
        max_site_displacement_bohr: d.max_site_displacement,
        site_tests: d.site_tests,
        permutation_products: d.permutation_products,
        source_commit: hall::SOURCE_COMMIT.into(),
        hall_data_blake3: hall::DATA_BLAKE3.into(),
    };
    ctx.check_cancelled()?;
    Ok((fitted, result))
}
