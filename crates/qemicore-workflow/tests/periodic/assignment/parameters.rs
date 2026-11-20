//! Minimal parameter metadata, historical absence and full cache recomputation.
use super::*;
use qemicore_common::schema::space_group::SpaceGroupResult;
use std::collections::BTreeSet;

fn group(result: &CalcResult) -> &SpaceGroupResult {
    result
        .cell
        .as_ref()
        .unwrap()
        .symmetry
        .as_ref()
        .unwrap()
        .space_group
        .as_ref()
        .unwrap()
}

fn check(sg: &SpaceGroupResult) {
    assert_eq!(sg.method, hall::crystal::METHOD);
    for label in &sg.wyckoff {
        let p = label.parameterization.as_ref().unwrap();
        assert_eq!(p.method, wyckoff::parameters::METHOD);
        assert_eq!(p.parameters.len(), usize::from(label.rank));
        assert!(p.parameters.windows(2).all(|w| w[0].axis < w[1].axis));
        for u in &p.parameters {
            assert!(u.axis < 3);
            assert_eq!(u.value.to_bits(), label.representative[u.axis].to_bits());
            assert_eq!(p.offset_twenty_fourths[u.axis], 0);
            for v in &p.parameters {
                assert_eq!(v.direction[u.axis], i32::from(u.axis == v.axis));
            }
        }
        let mut measured = 0_f64;
        for i in 0..3 {
            let value = p
                .parameters
                .iter()
                .map(|u| f64::from(u.direction[i]) * u.value)
                .sum::<f64>()
                + f64::from(p.offset_twenty_fourths[i]) / 24.;
            assert!((value - p.reconstructed[i]).abs() < 1e-14);
            let d = value - label.representative[i];
            measured = measured.max((d - d.round()).abs());
        }
        assert!(measured <= 1e-10);
        assert!(p.max_residual <= 1e-10);
        assert!(serde_json::to_vec(label).unwrap().len() < 2048);
    }
}

#[test]
fn job_parameters_cover_all_ranks_and_preserve_original_calculation() {
    let mut ranks = BTreeSet::new();
    for value in [
        assignment_document(),
        basis::basis_document(3),
        basis::basis_document(18),
    ] {
        let result = run(&value);
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let sg = group(&result);
        check(sg);
        ranks.extend(sg.wyckoff.iter().map(|s| s.rank));
        let mut baseline = value.clone();
        baseline["cell"]["symmetry"]
            .as_object_mut()
            .unwrap()
            .remove("space_group");
        let ordinary = run(&baseline);
        assert_eq!(
            result.cell.as_ref().unwrap().ewald,
            ordinary.cell.as_ref().unwrap().ewald
        );
        assert_eq!(
            result.cell.as_ref().unwrap().sites,
            ordinary.cell.as_ref().unwrap().sites
        );
        assert_eq!(
            result.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(result.unc, ordinary.unc);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Independent parameters (axis=value)"));
        assert!(report.contains("not fitted calculation sites"));
        if sg.wyckoff.iter().any(|p| p.rank == 0) {
            assert!(report.contains("fixed (0)"));
        }
    }
    assert_eq!(ranks, BTreeSet::from([0, 1, 2, 3]));
}

fn mutate(document: &mut Value, mutation: usize, site: usize) {
    let sg = &mut document["cell"]["symmetry"]["space_group"];
    if mutation == 0 {
        sg["method"] = json!("native-conventional-hall-assignment/2");
        for label in sg["wyckoff"].as_array_mut().unwrap() {
            label.as_object_mut().unwrap().remove("parameterization");
        }
        return;
    }
    let label = &mut sg["wyckoff"][site];
    let p = &mut label["parameterization"];
    match mutation {
        1 => p["method"] = json!("obsolete"),
        2 => p["parameters"] = json!([]),
        3 => p["parameters"][0]["axis"] = json!(3),
        4 => p["parameters"][0]["direction"][0] = json!(7),
        5 => p["parameters"][0]["value"] = json!(0.875),
        6 => p["offset_twenty_fourths"][0] = json!(23),
        7 => p["reconstructed"][0] = json!(0.875),
        8 => p["max_residual"] = json!(0.125),
        _ => {
            let change = 0.03125;
            p["parameters"][0]["value"] =
                json!(p["parameters"][0]["value"].as_f64().unwrap() + change);
            for i in 0..3 {
                let delta = p["parameters"][0]["direction"][i].as_i64().unwrap() as f64 * change;
                p["reconstructed"][i] = json!(p["reconstructed"][i].as_f64().unwrap() + delta);
            }
            let shifted = p["reconstructed"].clone();
            label["representative"] = shifted;
        }
    }
}

#[test]
fn historical_and_coherently_tampered_parameters_are_recomputed() {
    let value = basis::basis_document(3);
    let s = spec(&value);
    let fresh = run(&value);
    assert_eq!(fresh.status, Status::Warn);
    let index = group(&fresh)
        .wyckoff
        .iter()
        .position(|p| p.rank > 0)
        .unwrap();
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..10 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        mutate(&mut old, mutation, index);
        let old: CalcResult = serde_json::from_value(old).unwrap();
        if mutation == 0 {
            assert!(
                group(&old)
                    .wyckoff
                    .iter()
                    .all(|p| p.parameterization.is_none())
            );
            let report = qemicore_common::report::markdown::render(&old).unwrap();
            assert!(report.contains("parameters were not recorded"));
            assert!(!report.contains("fixed (0)"));
        }
        store.record(&key, &old, None).unwrap();
        let result = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!result.run.cached, "mutation {mutation}");
        assert_eq!(result.cell, fresh.cell);
    }
    assert!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn parameter_results_are_additive_and_bit_identical_across_threads() {
    let value = basis::basis_document(18);
    let mut previous = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&value));
        assert_eq!(result.status, Status::Warn);
        check(group(&result));
        let mut extended = serde_json::to_value(&result).unwrap();
        for p in extended["cell"]["symmetry"]["space_group"]["wyckoff"]
            .as_array_mut()
            .unwrap()
        {
            let a = &mut p["parameterization"];
            a["future_parameter_field"] = json!(true);
            for u in a["parameters"].as_array_mut().unwrap() {
                u["future_parameter_field"] = json!(true);
            }
        }
        let roundtrip: CalcResult = serde_json::from_value(extended).unwrap();
        assert_eq!(roundtrip.cell, result.cell);
        if let Some(old) = previous.replace(result.cell.clone()) {
            assert_eq!(old, result.cell);
        }
    }
}

struct CancelParameter(Ctx);
impl ProgressSink for CancelParameter {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("wyckoff-parameters") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn parameter_output_obeys_declared_admission_and_final_cancel() {
    let s = spec(&basis::basis_document(3));
    let p = plan(&s, 1 << 28).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let fresh = execute(&ctx, &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    check(group(&fresh));
    assert_eq!(ctx.memory().used(), 0);
    assert!(plan(&s, p.memory.required_bytes - 1).is_err());
    let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&low, &s, None).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let token = Ctx::new();
    let child = token
        .child("job")
        .with_progress(Arc::new(CancelParameter(token.child("cancel"))));
    let cancelled = execute(&child, &s).unwrap();
    assert_eq!(cancelled.status, Status::Fail);
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(cancelled.cell.unwrap().symmetry.is_none());
    assert_eq!(child.memory().used(), 0);
}
