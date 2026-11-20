use super::*;
#[path = "ionic_tests.rs"]
mod ionic_tests;
#[path = "localization_tests.rs"]
mod localization_tests;
#[path = "stockholder_cm5_tests.rs"]
mod stockholder_cm5_tests;
#[path = "stockholder_tests.rs"]
mod stockholder_tests;
use crate::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};

fn fixture(ctx: &Ctx) -> (JobSpec, CalcResult) {
    let raw = JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"HF","basis":"STO-3G"},
        "task":{"prop":"energy"},
        "engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02},"stability":{"mode":"off"}}
    }).to_string()).unwrap();
    let spec = crate::settings::canonical_spec(&raw).unwrap();
    let result = crate::execute(ctx, &spec).unwrap();
    assert_ne!(
        result.status,
        qemicore_common::schema::result::Status::Fail,
        "{:?}",
        result.error
    );
    (spec, result)
}

#[test]
fn population_contraction_admission_and_cancellation_are_not_scientific_omissions() {
    let ctx = Ctx::new();
    let (spec, _) = fixture(&ctx);
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    let identity = Matrix::identity(input.basis.n_functions());
    let mut failures = Vec::new();
    let small = Ctx::new().with_memory_limit(1);
    assert_eq!(
        produce(&small, &input, &identity, &identity, None, &mut failures)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(failures.is_empty());
    assert_eq!(small.memory().used(), 0);
    small.cancel_token().cancel();
    assert_eq!(
        produce(
            &small,
            &input,
            &identity,
            &identity,
            Some((&identity, &identity)),
            &mut failures
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert!(failures.is_empty());
    assert_eq!(small.memory().used(), 0);
}

fn charge_spec(scheme: &str) -> JobSpec {
    let controls = if scheme == "resp-two-stage" {
        serde_json::json!({"stage_two_free":[0,1]})
    } else {
        serde_json::Value::Null
    };
    crate::settings::canonical_spec(&JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":"He 0 0 0\nH 0 0 0.77","charge":1},
        "method":{"method":"HF","basis":"STO-3G"},
        "task":{"charges":scheme,"resp":controls},
        "engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02},"stability":{"mode":"off"}}
    }).to_string()).unwrap()).unwrap()
}

fn rebind(ctx: &Ctx, result: &mut CalcResult) {
    let source = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .clone();
    let binding = result
        .factorization
        .as_mut()
        .unwrap()
        .interaction
        .as_mut()
        .unwrap()
        .properties
        .as_mut()
        .unwrap();
    binding.report_hash =
        report_hash(ctx, &source, binding, result.props.as_ref().unwrap()).unwrap();
}

#[test]
fn partition_domain_checks_reject_rebound_shape_grid_and_count_corruption() {
    use qemicore_common::schema::result::BeckeResult;
    let ctx = Ctx::new();
    let spec = charge_spec("becke");
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    for variant in 0..6 {
        let mut corrupt = base.clone();
        let Some(BeckeResult::Computed { data }) = &mut corrupt.props.as_mut().unwrap().becke
        else {
            panic!("Becke");
        };
        match variant {
            0 => data.points = usize::MAX,
            1 => data.charges.clear(),
            2 => data.populations[0] += 0.25,
            3 => data.electrons += 0.25,
            4 => data.grid.radial = Some(1),
            _ => data.expected_spin = Some(0.),
        }
        rebind(&ctx, &mut corrupt);
        assert!(!cache::current(
            &ctx,
            &corrupt,
            &spec,
            corrupt
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
        ));
    }
}

#[test]
fn scientifically_rebound_partitions_require_and_fail_complete_native_audit() {
    use qemicore_common::schema::{bader::BaderResult, result::BeckeResult};
    for scheme in ["becke", "bader"] {
        let ctx = Ctx::new();
        let mut spec = charge_spec(scheme);
        if scheme == "bader" {
            spec.task.bader = Some(
                serde_json::from_value(serde_json::json!({
                "spacing":0.8, "padding":2.4, "association_radius":1.0
                }))
                .unwrap(),
            );
            spec = crate::settings::canonical_spec(&spec).unwrap();
        }
        let mut result = Box::new(crate::execute(&ctx, &spec).unwrap());
        let props = result.props.as_mut().unwrap();
        if let Some(BeckeResult::Computed { data }) = &mut props.becke {
            data.populations[0] += 0.125;
            data.populations[1] -= 0.125;
            data.charges[0] = 2. - data.populations[0];
            data.charges[1] = 1. - data.populations[1];
        } else if let Some(BaderResult::Computed { data }) = &mut props.bader {
            data.basins[0].maximum_density *= 1.125;
        } else {
            panic!("computed partition");
        }
        rebind(&ctx, &mut result);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &result, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audited.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn partition_resource_errors_propagate_but_invalid_densities_are_named_failures() {
    for scheme in ["becke", "bader"] {
        let ctx = Ctx::new();
        let spec = charge_spec(scheme);
        let (_, base) = fixture(&ctx);
        let mut props = base.props.unwrap();
        let input = crate::interaction::load(&ctx, &spec).unwrap();
        let mut density = Matrix::zeros(input.basis.n_functions(), input.basis.n_functions());
        let mut failures = Vec::new();
        let small = Ctx::new().with_memory_limit(0);
        assert_eq!(
            partitions::attach(&small, &input, &density, None, &mut props, &mut failures)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        small.cancel_token().cancel();
        assert_eq!(
            partitions::attach(&small, &input, &density, None, &mut props, &mut failures)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert!(failures.is_empty());
        density.set(0, 0, f64::NAN);
        partitions::attach(&ctx, &input, &density, None, &mut props, &mut failures).unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].property, scheme);
        assert!(props.becke.is_none() && props.bader.is_none());
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn self_consistent_fit_diagnostic_tampering_requires_and_fails_native_audit() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let ctx = Ctx::new();
        let spec = charge_spec(scheme);
        let mut result = Box::new(crate::execute(&ctx, &spec).unwrap());
        let props = result.props.as_mut().unwrap();
        if scheme == "chelpg" {
            props.esp.as_mut().unwrap().rms += 0.125;
        } else if let Some(qemicore_common::schema::result::RespResult::Computed { data }) =
            &mut props.resp
        {
            data.stage_two.rms += 0.125;
        }
        rebind(&ctx, &mut result);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &result, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audited.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ensemble_cache_replays_even_self_consistently_rebound_conformer_provenance() {
    let ctx = Ctx::new();
    let mut spec = charge_spec("resp-two-stage");
    spec.task.resp_ensemble = Some(
        serde_json::from_value(serde_json::json!({
            "conformers":[{"geom":"He 0 0 0\nH 0 0 0.9"}],"weights":[1.,3.]
        }))
        .unwrap(),
    );
    let spec = crate::settings::canonical_spec(&spec).unwrap();
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    let mut corrupt = base.clone();
    let Some(qemicore_common::schema::result::RespResult::Computed { data }) =
        &mut corrupt.props.as_mut().unwrap().resp
    else {
        panic!("computed retained ensemble");
    };
    data.ensemble
        .as_mut()
        .unwrap()
        .retained
        .as_mut()
        .unwrap()
        .references[1]
        .density_hash = "0".repeat(64);
    rebind(&ctx, &mut corrupt);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &corrupt, None).unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.props, base.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rebound_esp_domain_corruption_is_still_not_a_current_cache_entry() {
    let ctx = Ctx::new();
    let spec = charge_spec("chelpg");
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    for variant in 0..5 {
        let mut corrupt = base.clone();
        let esp = corrupt.props.as_mut().unwrap().esp.as_mut().unwrap();
        match variant {
            0 => esp.points = 1 << 21,
            1 => esp.scheme = "mk".into(),
            2 => esp.charges[0] += 0.5,
            3 => esp.charges.clear(),
            _ => esp.conditioning = 0.5,
        }
        rebind(&ctx, &mut corrupt);
        assert!(!cache::current(
            &ctx,
            &corrupt,
            &spec,
            corrupt
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
        ));
    }
}

#[test]
fn native_fit_resource_errors_escape_the_unavailable_property_wrapper() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let ctx = Ctx::new();
        let spec = charge_spec(scheme);
        let (_, base) = fixture(&ctx);
        let mut props = base.props.unwrap();
        let input = crate::interaction::load(&ctx, &spec).unwrap();
        let density = Matrix::zeros(input.basis.n_functions(), input.basis.n_functions());
        let mut failures = Vec::new();
        let small = Ctx::new().with_memory_limit(0);
        assert_eq!(
            charges::attach(&small, &input, &density, &mut props, &mut failures)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        small.cancel_token().cancel();
        assert_eq!(
            charges::attach(&small, &input, &density, &mut props, &mut failures)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert!(failures.is_empty());
        assert!(props.esp.is_none() && props.resp.is_none());
        assert_eq!(small.memory().used(), 0);
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn diagnostic_failures_preserve_typed_errors_but_memory_and_cancellation_propagate() {
    let ctx = Ctx::new();
    let mut failures = Vec::new();
    let error = QError::Numeric {
        operation: "fixture".into(),
        message: "unavailable".into(),
    };
    assert!(
        diagnostic::<()>(&ctx, &mut failures, "dipole", Err(error.clone()))
            .unwrap()
            .is_none()
    );
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].error, error);
    for error in [
        QError::MemoryExceeded {
            requested_bytes: 1,
            available_bytes: 0,
        },
        QError::Cancelled {
            stage: "fixture".into(),
        },
    ] {
        assert_eq!(
            diagnostic::<()>(&ctx, &mut failures, "quadrupole", Err(error.clone())).unwrap_err(),
            error
        );
        assert_eq!(failures.len(), 1);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        diagnostic(&ctx, &mut failures, "dipole", Ok(1.0))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn nonfinite_higher_moment_does_not_erase_available_lower_properties() {
    let ctx = Ctx::new();
    let (_, result) = fixture(&ctx);
    let mut props = result.props.unwrap();
    let mut expected = props.clone();
    props.hexadecapole.as_mut().unwrap().au[0][0][0][0] = f64::NAN;
    expected.hexadecapole = None;
    let mut failures = Vec::new();
    cache::sanitize(&mut props, &mut failures);
    assert_eq!(props, expected);
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "hexadecapole");
    assert_eq!(failures[0].error.code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn self_consistent_property_corruption_is_caught_by_full_cache_audit() {
    let ctx = Ctx::new();
    let (spec, mut result) = fixture(&ctx);
    let props = result.props.as_mut().unwrap();
    props.mulliken[0] += 0.25;
    props.mulliken[1] -= 0.25;
    let source = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .clone();
    let binding = result
        .factorization
        .as_mut()
        .unwrap()
        .interaction
        .as_mut()
        .unwrap()
        .properties
        .as_mut()
        .unwrap();
    binding.report_hash =
        report_hash(&ctx, &source, binding, result.props.as_ref().unwrap()).unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &result, None).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audited.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Mismatch
    );
    assert_eq!(ctx.memory().used(), 0);
}
