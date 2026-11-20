//! Exact wire-to-native policy translation; numerical guards remain shared.
use super::{Limits, Settings, action_groups, cross, family, selection};
use super::{primitive_searches, translation_frames, translation_search};
use crate::symmetry::{affine_canonical::containment, candidates};
use qemicore_common::{QError, Result, schema::automatic_symmetry as wire};

pub(super) fn convert(p: &wire::Policy) -> Result<(Settings, Limits)> {
    let settings = Settings {
        bounds: action_groups::Settings {
            max_principal_strain: p.max_principal_strain,
            max_site_displacement: p.max_site_displacement_bohr,
        },
        validation_tolerance: p.validation_tolerance_bohr,
    };
    let limits = Limits {
        translations: translations(&p.translations)?,
        frames: translation_frames::Limits {
            max_groups: size(p.frames.max_groups, "frames.max_groups")?,
            max_products: p.frames.max_products,
        },
        searches: primitive_searches::Limits {
            max_frames: size(p.searches.max_frames, "searches.max_frames")?,
            search: actions(&p.searches.search)?,
        },
        fitting: fitting(&p.fitting)?,
        cross_validation: evidence(&p.cross_validation)?,
        selection: selection(&p.selection)?,
    };
    Ok((settings, limits))
}

fn translations(p: &wire::TranslationLimits) -> Result<translation_search::Limits> {
    Ok(translation_search::Limits {
        site_pairs: p.site_pairs,
        image_trials: p.image_trials,
        bijection_trials: p.bijection_trials,
        actions: size(p.actions, "translations.actions")?,
        extension_trials: p.extension_trials,
        product_work: p.product_work,
        groups: size(p.groups, "translations.groups")?,
    })
}

fn actions(p: &wire::ActionLimits) -> Result<action_groups::Limits> {
    Ok(action_groups::Limits {
        rotations: candidates::Limits {
            vector_trials: p.rotations.vector_trials,
            rotation_trials: p.rotations.rotation_trials,
        },
        site_pairs: p.site_pairs,
        image_trials: p.image_trials,
        bijection_trials: p.bijection_trials,
        actions: size(p.actions, "searches.search.actions")?,
        extension_trials: p.extension_trials,
        product_work: p.product_work,
        groups: size(p.groups, "searches.search.groups")?,
    })
}

fn fitting(p: &wire::FittingLimits) -> Result<family::Limits> {
    Ok(family::Limits {
        max_frames: size(p.max_frames, "fitting.max_frames")?,
        max_groups: size(p.max_groups, "fitting.max_groups")?,
        iterations_per_group: p.iterations_per_group,
        max_iterations: p.max_iterations,
        max_products: p.max_products,
        max_pair_tests: p.max_pair_tests,
        max_rows: p.max_rows,
        max_reductions: p.max_reductions,
        projector: crate::symmetry::affine_canonical::constraints::projector::Limits {
            max_coordinates: size(
                p.projector.max_coordinates,
                "fitting.projector.max_coordinates",
            )?,
            max_rank: size(p.projector.max_rank, "fitting.projector.max_rank")?,
        },
    })
}

fn evidence(p: &wire::CrossLimits) -> Result<cross::Limits> {
    Ok(cross::Limits {
        max_frames: size(p.max_frames, "cross_validation.max_frames")?,
        max_groups: size(p.max_groups, "cross_validation.max_groups")?,
        max_donors: size(p.max_donors, "cross_validation.max_donors")?,
        max_checks: p.max_checks,
        max_products: p.max_products,
        max_pair_tests: p.max_pair_tests,
    })
}

fn selection(p: &wire::SelectionLimits) -> Result<selection::Limits> {
    Ok(selection::Limits {
        max_frames: size(p.max_frames, "selection.max_frames")?,
        max_groups: size(p.max_groups, "selection.max_groups")?,
        max_products: p.max_products,
        max_pair_tests: p.max_pair_tests,
        max_comparisons: p.max_comparisons,
        per_comparison: containment(&p.per_comparison)?,
    })
}

fn containment(p: &wire::ContainmentLimits) -> Result<containment::Limits> {
    Ok(containment::Limits {
        max_rotation_tests: p.max_rotation_tests,
        max_cosets: p.max_cosets,
        max_coset_pair_tests: p.max_coset_pair_tests,
        max_expanded_operations: p.max_expanded_operations,
        origin: crate::origin::exact::inclusion::Limits {
            max_source_operations: size(
                p.origin.max_source_operations,
                "selection.per_comparison.origin.max_source_operations",
            )?,
            max_target_operations: size(
                p.origin.max_target_operations,
                "selection.per_comparison.origin.max_target_operations",
            )?,
            max_candidates: p.origin.max_candidates,
            max_pair_tests: p.origin.max_pair_tests,
        },
    })
}

// Generic only to exercise the narrower-platform branch without pretending a
// 64-bit test process is a 32-bit target. Production results infer usize.
fn size<T: TryFrom<u64>>(value: u64, field: &str) -> Result<T> {
    T::try_from(value).map_err(|_| QError::Unsupported {
        what: format!("automatic symmetry {field} exceeds the native size domain"),
        hint: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_size_conversion_preserves_boundaries_and_names_narrow_domain_failures() {
        let largest = u64::from(u32::MAX);
        assert_eq!(size::<u32>(largest, "example").unwrap(), u32::MAX);
        assert!(matches!(
            size::<u32>(largest + 1, "example"),
            Err(QError::Unsupported { what, .. }) if what.contains("example")
        ));
        assert_eq!(size::<u64>(u64::MAX, "example").unwrap(), u64::MAX);
        match usize::try_from(u64::MAX) {
            Ok(expected) => assert_eq!(size::<usize>(u64::MAX, "native").unwrap(), expected),
            Err(_) => assert_eq!(
                size::<usize>(u64::MAX, "native").unwrap_err().code(),
                "UNSUPPORTED"
            ),
        }
    }
}
