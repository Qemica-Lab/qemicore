use super::*;
use qemicore_common::schema::automatic_symmetry::Policy;
use serde_json::{Value, json};

// Independent native-field observation, not a call to the production converter.
pub(super) fn observed(settings: Settings, l: &Limits) -> Value {
    json!({
        "max_principal_strain": settings.bounds.max_principal_strain,
        "max_site_displacement_bohr": settings.bounds.max_site_displacement,
        "validation_tolerance_bohr": settings.validation_tolerance,
        "translations": {
            "site_pairs": l.translations.site_pairs,
            "image_trials": l.translations.image_trials,
            "bijection_trials": l.translations.bijection_trials,
            "actions": l.translations.actions,
            "extension_trials": l.translations.extension_trials,
            "product_work": l.translations.product_work,
            "groups": l.translations.groups
        },
        "frames": { "max_groups": l.frames.max_groups, "max_products": l.frames.max_products },
        "searches": {
            "max_frames": l.searches.max_frames,
            "search": {
                "rotations": {
                    "vector_trials": l.searches.search.rotations.vector_trials,
                    "rotation_trials": l.searches.search.rotations.rotation_trials
                },
                "site_pairs": l.searches.search.site_pairs,
                "image_trials": l.searches.search.image_trials,
                "bijection_trials": l.searches.search.bijection_trials,
                "actions": l.searches.search.actions,
                "extension_trials": l.searches.search.extension_trials,
                "product_work": l.searches.search.product_work,
                "groups": l.searches.search.groups
            }
        },
        "fitting": {
            "max_frames": l.fitting.max_frames, "max_groups": l.fitting.max_groups,
            "iterations_per_group": l.fitting.iterations_per_group,
            "max_iterations": l.fitting.max_iterations, "max_products": l.fitting.max_products,
            "max_pair_tests": l.fitting.max_pair_tests, "max_rows": l.fitting.max_rows,
            "max_reductions": l.fitting.max_reductions,
            "projector": {
                "max_coordinates": l.fitting.projector.max_coordinates,
                "max_rank": l.fitting.projector.max_rank
            }
        },
        "cross_validation": {
            "max_frames": l.cross_validation.max_frames, "max_groups": l.cross_validation.max_groups,
            "max_donors": l.cross_validation.max_donors, "max_checks": l.cross_validation.max_checks,
            "max_products": l.cross_validation.max_products, "max_pair_tests": l.cross_validation.max_pair_tests
        },
        "selection": {
            "max_frames": l.selection.max_frames, "max_groups": l.selection.max_groups,
            "max_products": l.selection.max_products, "max_pair_tests": l.selection.max_pair_tests,
            "max_comparisons": l.selection.max_comparisons,
            "per_comparison": {
                "max_rotation_tests": l.selection.per_comparison.max_rotation_tests,
                "max_cosets": l.selection.per_comparison.max_cosets,
                "max_coset_pair_tests": l.selection.per_comparison.max_coset_pair_tests,
                "max_expanded_operations": l.selection.per_comparison.max_expanded_operations,
                "origin": {
                    "max_source_operations": l.selection.per_comparison.origin.max_source_operations,
                    "max_target_operations": l.selection.per_comparison.origin.max_target_operations,
                    "max_candidates": l.selection.per_comparison.origin.max_candidates,
                    "max_pair_tests": l.selection.per_comparison.origin.max_pair_tests
                }
            }
        }
    })
}

pub(super) fn original_policy() -> Policy {
    serde_json::from_value(observed(SETTINGS, &LIMITS)).unwrap()
}

fn integer_paths(value: &Value, path: &str, out: &mut Vec<String>) {
    if let Some(object) = value.as_object() {
        for (key, value) in object {
            integer_paths(value, &format!("{path}/{key}"), out);
        }
    } else if value.as_u64().is_some() {
        out.push(path.into());
    }
}

#[test]
fn every_supplied_policy_field_reaches_native_controls_without_mutating_the_request() {
    let mut expected = observed(SETTINGS, &LIMITS);
    let mut paths = Vec::new();
    integer_paths(&expected, "", &mut paths);
    assert_eq!(paths.len(), 48);
    for (i, path) in paths.iter().enumerate() {
        *expected.pointer_mut(path).unwrap() = json!(100 + u64::try_from(i).unwrap());
    }
    let policy: Policy = serde_json::from_value(expected.clone()).unwrap();
    let (settings, limits) = controls(&policy).unwrap();
    assert_eq!(observed(settings, &limits), expected);
    assert_eq!(serde_json::to_value(policy).unwrap(), expected);
}

#[test]
fn every_zero_wire_ceiling_is_rejected_by_the_same_native_validation() {
    let original = observed(SETTINGS, &LIMITS);
    let mut paths = Vec::new();
    integer_paths(&original, "", &mut paths);
    assert_eq!(paths.len(), 48);
    for path in paths {
        let mut zero = original.clone();
        *zero.pointer_mut(&path).unwrap() = json!(0);
        let policy = serde_json::from_value(zero).unwrap();
        assert_eq!(
            controls(&policy).unwrap_err().code(),
            "INVALID_INPUT",
            "{path}"
        );
    }
}

#[test]
fn original_physical_boundaries_nonfinite_refusals_and_signed_zero_are_preserved() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
        let mut policy = original_policy();
        policy.max_principal_strain = bad;
        assert_eq!(controls(&policy).unwrap_err().code(), "INVALID_INPUT");
        policy = original_policy();
        policy.max_site_displacement_bohr = Length::bohr(bad);
        assert_eq!(controls(&policy).unwrap_err().code(), "INVALID_INPUT");
        policy = original_policy();
        policy.validation_tolerance_bohr = Length::bohr(bad);
        assert_eq!(controls(&policy).unwrap_err().code(), "INVALID_INPUT");
    }
    let mut policy = original_policy();
    policy.max_principal_strain = 0.250_001;
    assert_eq!(controls(&policy).unwrap_err().code(), "INVALID_INPUT");
    policy.max_principal_strain = 0.25;
    controls(&policy).unwrap();
    policy.validation_tolerance_bohr = Length::bohr(0.);
    assert_eq!(controls(&policy).unwrap_err().code(), "INVALID_INPUT");
    policy = original_policy();
    policy.max_principal_strain = -0.;
    policy.max_site_displacement_bohr = Length::bohr(-0.);
    let (settings, _) = controls(&policy).unwrap();
    assert_eq!(
        settings.bounds.max_principal_strain.to_bits(),
        (-0_f64).to_bits()
    );
    assert_eq!(
        settings.bounds.max_site_displacement.as_bohr().to_bits(),
        (-0_f64).to_bits()
    );
}

#[test]
fn wide_counters_are_never_rounded_and_native_metadata_overflow_stays_an_error() {
    let mut policy = original_policy();
    policy.translations.site_pairs = u64::MAX;
    policy.fitting.max_iterations = (1_u64 << 53) + 1;
    policy.selection.per_comparison.max_cosets = u64::MAX;
    policy.translations.actions = u64::try_from(usize::MAX).unwrap();
    let (_, limits) = controls(&policy).unwrap();
    assert_eq!(limits.translations.site_pairs, u64::MAX);
    assert_eq!(limits.fitting.max_iterations, (1_u64 << 53) + 1);
    assert_eq!(limits.selection.per_comparison.max_cosets, u64::MAX);
    assert_eq!(limits.translations.actions, usize::MAX);
    policy = original_policy();
    policy.selection.max_groups = u64::MAX;
    assert_eq!(controls(&policy).unwrap_err().code(), "UNSUPPORTED");
    policy = original_policy();
    policy.cross_validation.max_checks = u64::MAX;
    assert_eq!(controls(&policy).unwrap_err().code(), "UNSUPPORTED");
}

#[test]
fn converted_controls_reproduce_the_complete_direct_native_pipeline() {
    let ctx = Ctx::new();
    let source = small([true; 3]);
    let hash = source.content_hash(&ctx).unwrap();
    let expected = direct(&ctx, &source);
    let (settings, limits) = controls(&original_policy()).unwrap();
    let actual = run(&ctx, &source, settings, &limits, |selected| {
        Ok(snapshot(&ctx, selected))
    })
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(source.content_hash(&ctx).unwrap(), hash);
    assert_eq!(ctx.memory().used(), 0);
}
