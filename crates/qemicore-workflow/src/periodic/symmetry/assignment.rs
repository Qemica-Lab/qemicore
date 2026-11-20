//! Native Hall/Wyckoff job adapter; reference labels never change point charges.
use crate::periodic::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{CellOperation, CellSite, ConventionalSiteSource},
        space_group::{
            HallSettingMatch, SpaceGroupResult, SpaceGroupSpec, SpaceGroupWork, WyckoffParameter,
            WyckoffParameterization, WyckoffSiteResult,
        },
    },
    units::Length,
};
use qemicore_pbc::{conventional, hall, origin, wyckoff};

pub(super) fn validate(s: SpaceGroupSpec) -> Result<()> {
    let fractional = |v: f64| v.is_finite() && (1e-12..=1e-6).contains(&v);
    if !fractional(s.origin_tolerance_fractional)
        || !fractional(s.point_tolerance_fractional)
        || !s.cartesian_tolerance_bohr.as_bohr().is_finite()
        || s.cartesian_tolerance_bohr.as_bohr() <= 0.
        || s.preferred_hall_index
            .is_some_and(|i| !(1..=530).contains(&i))
        || [
            s.max_origin_candidates,
            s.max_origin_pair_tests,
            s.max_point_pair_tests,
            s.max_projector_tests,
            s.max_validation_steps,
            s.max_site_tests,
            s.max_permutation_products,
        ]
        .contains(&0)
    {
        return Err(invalid(
            "cell.symmetry.space_group",
            "fractional tolerances must lie in 1e-12..=1e-6, Cartesian tolerance and work ceilings must be positive, and requested Hall indices must lie in 1..=530",
        ));
    }
    Ok(())
}

/// Additional retained result/label storage, separate from native scratch:
/// 2048 bytes per possible index-four output site, including parameter metadata,
/// plus fixed space for 530
/// owned setting labels, the selected group and provenance. The workflow holds
/// this allowance while constructing and returning its nested result document.
pub(super) fn retained_bytes(original_sites: u64) -> u64 {
    original_sites.saturating_mul(8192).saturating_add(524_288)
}

/// Maximum index-four expansion, concurrent catalogues/group action, output
/// conversion and hash serialization. Saturation is refused by memory admission.
pub(super) fn scratch_bytes(original_sites: u64) -> u64 {
    let n = original_sites.saturating_mul(4);
    n.saturating_mul(n)
        .saturating_add(n.saturating_mul(16_384))
        .saturating_add(4_194_304)
}

fn native(s: SpaceGroupSpec) -> hall::crystal::Settings {
    hall::crystal::Settings {
        preferred_hall_index: s.preferred_hall_index,
        origin: origin::Settings {
            fractional_tolerance: s.origin_tolerance_fractional,
            max_candidates: s.max_origin_candidates,
            max_pair_tests: s.max_origin_pair_tests,
        },
        points: wyckoff::site::Settings {
            fractional_tolerance: s.point_tolerance_fractional,
            max_pair_tests: s.max_point_pair_tests,
            max_projector_tests: s.max_projector_tests,
        },
        cartesian_tolerance: s.cartesian_tolerance_bohr,
        max_validation_steps: s.max_validation_steps,
        max_site_tests: s.max_site_tests,
        max_permutation_products: s.max_permutation_products,
    }
}

pub(super) fn run(
    ctx: &Ctx,
    conversion: &conventional::crystal::Conversion<'_>,
    settings: SpaceGroupSpec,
) -> Result<SpaceGroupResult> {
    validate(settings)?;
    let hall = hall::run(ctx)?;
    let wyckoff = wyckoff::run(ctx, &hall)?;
    let assigned = hall::crystal::run(ctx, conversion, &hall, &wyckoff, native(settings))?;
    let diagnostics = assigned.diagnostics();
    let selected = setting(&hall, assigned.selected())?;
    let matches = assigned
        .matches()
        .entries()
        .iter()
        .map(|&m| {
            ctx.check_cancelled()?;
            setting(&hall, m)
        })
        .collect::<Result<_>>()?;
    let sites = assigned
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
        .collect::<Result<_>>()?;
    let labels = assigned
        .sites()
        .iter()
        .map(|s| {
            ctx.check_cancelled()?;
            Ok(label(s))
        })
        .collect::<Result<_>>()?;
    let operations = hall
        .entry(selected.hall_index)?
        .operations()
        .iter()
        .map(|op| {
            let op = op.fractional();
            CellOperation {
                rotation: op.rotation,
                translation: op.translation,
            }
        })
        .collect();
    let result = SpaceGroupResult {
        method: hall::crystal::METHOD.into(),
        source_conventional_hash: conversion.crystal().content_hash(ctx)?.to_string(),
        crystal_hash: assigned.crystal().content_hash(ctx)?.to_string(),
        reference_basis_transform: assigned.reference_transform(),
        vectors_bohr: assigned
            .crystal()
            .lattice()
            .vectors_bohr()
            .map(|v| v.map(Length::bohr)),
        sites,
        international_number: assigned.international_number(),
        selected,
        matches,
        operations,
        wyckoff: labels,
        work: SpaceGroupWork {
            basis_trials: Some(diagnostics.basis_trials),
            origin_searches: diagnostics.origin_searches,
            origin_candidates: diagnostics.origin_candidates,
            origin_pair_tests: diagnostics.origin_pair_tests,
            validation_steps_bound: diagnostics.validation_steps_bound,
            site_tests: diagnostics.site_tests,
            permutation_products: diagnostics.permutation_products,
            point_pair_tests: diagnostics.point_pair_tests,
            projector_tests: diagnostics.projector_tests,
            max_site_residual_bohr: diagnostics.max_site_residual,
        },
        source_commit: hall::SOURCE_COMMIT.into(),
        hall_data_blake3: hall::DATA_BLAKE3.into(),
        wyckoff_data_blake3: wyckoff::DATA_BLAKE3.into(),
    };
    ctx.check_cancelled()?;
    Ok(result)
}

fn setting(
    hall: &hall::Catalogue<'_>,
    m: hall::matching::SettingMatch,
) -> Result<HallSettingMatch> {
    let metadata = hall.entry(m.hall_index)?.metadata();
    Ok(HallSettingMatch {
        hall_index: m.hall_index,
        hall_symbol: metadata.hall_symbol.into(),
        choice: metadata.choice.into(),
        international_short: metadata.international_short.into(),
        international_full: metadata.international_full.into(),
        origin: m.transformation.origin,
        max_fractional_residual: m.transformation.max_fractional_residual,
    })
}

fn label(s: &hall::crystal::SiteLabel) -> WyckoffSiteResult {
    WyckoffSiteResult {
        letter: s.point.letter,
        multiplicity: s.point.multiplicity,
        stabilizer_order: s.point.stabilizer_order,
        site_symmetry: s.point.site_symmetry.into(),
        rank: s.point.rank,
        representative: s.point.representative,
        parameterization: Some(WyckoffParameterization {
            method: wyckoff::parameters::METHOD.into(),
            parameters: s
                .parameterization
                .parameters()
                .iter()
                .map(|p| WyckoffParameter {
                    axis: p.axis,
                    direction: p.direction,
                    value: p.value,
                })
                .collect(),
            offset_twenty_fourths: s.parameterization.offset_twenty_fourths(),
            reconstructed: s.parameterization.reconstructed(),
            max_residual: s.parameterization.max_residual(),
        }),
        equivalent_site: s.equivalent_site,
        source: ConventionalSiteSource {
            primitive_site: s.primitive_source,
            centering_index: s.centering_coset,
        },
        max_orbit_residual: s.point.max_orbit_residual,
        max_projector_residual: s.point.max_projector_residual,
        pair_tests: s.point.pair_tests,
        projector_tests: s.point.projector_tests,
    }
}
