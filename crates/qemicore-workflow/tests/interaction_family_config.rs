//! Actual family-control validation before ordinary request dispatch is wired.
#[path = "../src/interaction/family_config.rs"]
mod family_config;

use qemicore_common::{
    hash::content_hash,
    schema::{
        interaction::InteractionSpec,
        interaction_family::{Candidate, FitObjective, MAX_CANDIDATES, Spec, ThcSettings},
    },
    units::Energy,
};
use qemicore_resource::thc;
use serde_json::json;

fn request() -> Spec {
    serde_json::from_value(json!({
        "cholesky_threshold":1e-12,"replacement_target_ha":0.01,"objective":"logical_toffolis",
        "candidates":[{"kind":"spectral","spectral_threshold":0.}, {"kind":"thc","rank":3}]
    }))
    .unwrap()
}

#[test]
fn nonrecursive_wire_rejects_unknown_controls_and_objectives() {
    let original = request();
    let value = serde_json::to_value(&original).unwrap();
    assert_eq!(
        serde_json::from_value::<Spec>(value.clone()).unwrap(),
        original
    );
    let mut bad = value.clone();
    bad["objective"] = json!("runtime");
    assert!(serde_json::from_value::<Spec>(bad).is_err());
    let mut bad = value.clone();
    bad["external_engine"] = json!("pyscf");
    assert!(serde_json::from_value::<Spec>(bad).is_err());
    for candidate in [
        json!({"kind":"auto","candidates":[]}),
        json!({"kind":"thc","rank":3,"replacement_target_ha":0.1}),
        json!({"kind":"spectral","spectral_threshold":0.,"rank":3}),
        json!({"kind":"thc","rank":-1}),
    ] {
        let mut bad = value.clone();
        bad["candidates"] = json!([candidate]);
        assert!(serde_json::from_value::<Spec>(bad).is_err());
    }
    let mut bad = value;
    bad["thc"] = json!({"objective":"unknown"});
    assert!(serde_json::from_value::<Spec>(bad).is_err());
}

#[test]
fn omitted_null_empty_and_explicit_native_defaults_have_one_canonical_identity() {
    let base = request();
    let first = family_config::resolve(&base).unwrap();
    let hash = content_hash(first.spec(), "family-control-test/1").unwrap();
    let wire = serde_json::to_value(&base).unwrap();
    for settings in [
        serde_json::Value::Null,
        json!({}),
        serde_json::to_value(first.spec().thc.as_ref().unwrap()).unwrap(),
    ] {
        let mut value = wire.clone();
        value["thc"] = settings;
        let input = serde_json::from_value::<Spec>(value).unwrap();
        let resolved = family_config::resolve(&input).unwrap();
        assert_eq!(resolved.spec(), first.spec());
        assert_eq!(
            content_hash(resolved.spec(), "family-control-test/1").unwrap(),
            hash
        );
        assert_eq!(resolved.fit(), Some(thc::Settings::default()));
        assert_eq!(
            family_config::resolve(resolved.spec()).unwrap().spec(),
            first.spec()
        );
    }
    let mut different = base;
    different.thc = Some(ThcSettings {
        max_iterations: Some(0),
        ..ThcSettings::default()
    });
    assert_ne!(
        family_config::resolve(&different).unwrap().spec(),
        first.spec()
    );
}

#[test]
fn canonical_zeros_duplicates_and_input_order_are_explicit() {
    let base = request();
    let mut negative_zero = base.clone();
    negative_zero.candidates[0] = Candidate::Spectral {
        spectral_threshold: -0.,
    };
    assert_eq!(
        family_config::resolve(&negative_zero).unwrap().spec(),
        family_config::resolve(&base).unwrap().spec()
    );
    negative_zero.candidates.push(Candidate::Spectral {
        spectral_threshold: 0.,
    });
    assert!(family_config::resolve(&negative_zero).is_err());
    let mut duplicate = base.clone();
    duplicate.candidates.push(Candidate::Thc { rank: 3 });
    assert!(family_config::resolve(&duplicate).is_err());
    let mut reordered = base.clone();
    reordered.candidates.reverse();
    let reordered = family_config::resolve(&reordered).unwrap();
    assert_eq!(reordered.spec().candidates[0], Candidate::Thc { rank: 3 });
    assert_ne!(
        reordered.spec(),
        family_config::resolve(&base).unwrap().spec()
    );
    let mut controls = base;
    controls.thc = Some(ThcSettings {
        residual_target: Some(-0.),
        ..ThcSettings::default()
    });
    assert_eq!(
        family_config::resolve(&controls)
            .unwrap()
            .fit()
            .unwrap()
            .residual_target
            .to_bits(),
        0_f64.to_bits()
    );
}

#[test]
fn candidate_count_and_unused_settings_are_refused_without_source_work() {
    let mut spec = request();
    spec.candidates.clear();
    assert!(family_config::resolve(&spec).is_err());
    spec.candidates = (0..MAX_CANDIDATES)
        .map(|i| Candidate::Spectral {
            spectral_threshold: i as f64,
        })
        .collect();
    let resolved = family_config::resolve(&spec).unwrap();
    assert!(resolved.fit().is_none());
    assert!(resolved.spec().thc.is_none());
    assert_eq!(resolved.spec().candidates.len(), MAX_CANDIDATES);
    resolved.check_shape(2).unwrap();
    spec.candidates.push(Candidate::Spectral {
        spectral_threshold: 128.,
    });
    assert!(family_config::resolve(&spec).is_err());
    spec.candidates.pop();
    spec.thc = Some(ThcSettings::default());
    assert!(family_config::resolve(&spec).is_err());
}

#[test]
fn invalid_scalar_controls_and_actual_basis_rank_ranges_are_rejected() {
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        let mut spec = request();
        spec.cholesky_threshold = value;
        assert!(family_config::resolve(&spec).is_err());
        let mut spec = request();
        spec.replacement_target_ha = Energy::hartree(value);
        assert!(family_config::resolve(&spec).is_err());
    }
    for value in [-1., f64::NAN, f64::INFINITY] {
        let mut spec = request();
        spec.candidates[0] = Candidate::Spectral {
            spectral_threshold: value,
        };
        assert!(family_config::resolve(&spec).is_err());
    }
    for rank in [0, 8257, usize::MAX] {
        let mut spec = request();
        spec.candidates[1] = Candidate::Thc { rank };
        assert!(family_config::resolve(&spec).is_err());
    }
    let resolved = family_config::resolve(&request()).unwrap();
    for n in [0, 1, 129, usize::MAX] {
        assert!(resolved.check_shape(n).is_err());
    }
    for (n, rank, valid) in [
        (2, 1, false),
        (2, 2, true),
        (2, 3, true),
        (2, 4, false),
        (3, 2, false),
        (3, 3, true),
        (3, 6, true),
        (3, 7, false),
        (128, 8256, true),
    ] {
        let mut spec = request();
        spec.candidates[1] = Candidate::Thc { rank };
        assert_eq!(
            family_config::resolve(&spec)
                .unwrap()
                .check_shape(n)
                .is_ok(),
            valid,
            "n={n},rank={rank}"
        );
    }
    for settings in [
        ThcSettings {
            max_iterations: Some(10001),
            ..ThcSettings::default()
        },
        ThcSettings {
            residual_target: Some(1.),
            ..ThcSettings::default()
        },
        ThcSettings {
            residual_target: Some(f64::NAN),
            ..ThcSettings::default()
        },
        ThcSettings {
            gradient_tolerance: Some(0.),
            ..ThcSettings::default()
        },
        ThcSettings {
            metric_cutoff: Some(1e-20),
            ..ThcSettings::default()
        },
    ] {
        let mut spec = request();
        spec.thc = Some(settings);
        assert!(family_config::resolve(&spec).is_err());
    }
}

#[test]
fn fixed_candidate_records_use_shared_controls_without_nested_rank_searches() {
    let mut spec = request();
    spec.thc = Some(ThcSettings {
        objective: Some(FitObjective::Integrals),
        max_iterations: Some(0),
        ..ThcSettings::default()
    });
    let resolved = family_config::resolve(&spec).unwrap();
    resolved.check_shape(2).unwrap();
    assert_eq!(
        resolved.request(0).unwrap(),
        InteractionSpec::Spectral {
            cholesky_threshold: 1e-12,
            spectral_threshold: 0.
        }
    );
    let candidate = resolved.request(1).unwrap();
    let InteractionSpec::Thc {
        rank,
        replacement_target_ha,
        objective,
        max_iterations,
        ..
    } = &candidate
    else {
        panic!("THC candidate")
    };
    assert_eq!(*rank, 3);
    assert!(replacement_target_ha.is_none());
    assert_eq!(objective.as_deref(), Some("integrals"));
    assert_eq!(*max_iterations, Some(0));
    assert_eq!(resolved.fit().unwrap().objective, thc::Objective::Integrals);
    assert!(resolved.request(2).is_err());
    let encoded = serde_json::to_value(candidate).unwrap();
    assert!(encoded.get("replacement_target_ha").is_none());
}
