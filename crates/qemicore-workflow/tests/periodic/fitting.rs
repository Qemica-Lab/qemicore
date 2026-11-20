//! Explicit fit-before-detection jobs preserve the original charged calculation.
use super::*;
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    schema::cell::CellSymmetryResult,
};
use qemicore_pbc::{Crystal, Lattice, Site, hall};
use std::sync::Arc;

fn controls() -> Value {
    json!({"hall_index":6,"matching_tolerance_bohr":0.01,
        "validation_tolerance_bohr":1e-9,"max_principal_strain":0.05,
        "max_site_displacement_bohr":0.01,"max_site_tests":16,"max_permutation_products":16})
}

fn fitted_document(primitive: bool) -> Value {
    let mut v = document();
    v["mol"]["geom"] = json!(
        "noisy screw\n1\n2.01 .0015 .01\n.0002 3.01 .0011\n.02 .0013 4.02\nSi\n2\nDirect\n.13701 .233 .419\n.863 .733 .58098\n"
    );
    v["cell"]["symmetry"] = json!({"tolerance_bohr":1e-7,"primitive":primitive,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,
        "max_site_tests":100_000,"fit":controls()});
    v
}

fn diag(result: &CalcResult) -> &CellSymmetryResult {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    result.cell.as_ref().unwrap().symmetry.as_ref().unwrap()
}

#[test]
fn fitting_precedes_detection_and_preserves_every_calculation_quantity() {
    for primitive in [false, true] {
        let v = fitted_document(primitive);
        let mut baseline = v.clone();
        baseline["cell"]["symmetry"]
            .as_object_mut()
            .unwrap()
            .remove("fit");
        let ordinary = run(&baseline);
        assert_eq!(diag(&ordinary).operations.len(), 2);
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&v)).unwrap();
        let s = diag(&result);
        assert_eq!(s.operations.len(), 4);
        let f = s.fit.as_ref().unwrap();
        assert_eq!(f.hall_index, 6);
        assert_eq!(f.method, hall::fit::METHOD);
        assert_eq!(f.source_commit, hall::SOURCE_COMMIT);
        assert_eq!(f.hall_data_blake3, hall::DATA_BLAKE3);
        assert_eq!(f.source_crystal_hash, s.input_crystal_hash);
        assert_ne!(f.crystal_hash, f.source_crystal_hash);
        assert_eq!((f.site_tests, f.permutation_products), (16, 16));
        assert!(f.principal_strain > 0. && f.principal_strain <= 0.05);
        assert!(f.output_residual_bohr.as_bohr() <= 1e-9);
        assert!(f.max_site_displacement_bohr.as_bohr() <= 0.01);
        let cell = result.cell.as_ref().unwrap();
        for (i, site) in f.sites.iter().enumerate() {
            assert_eq!(site.z, cell.sites[i].z);
            for axis in 0..3 {
                assert_eq!(
                    (site.fractional[axis] - cell.sites[i].fractional[axis]).to_bits(),
                    f.fractional_corrections[i][axis].to_bits()
                );
            }
        }
        if let Some(p) = &s.primitive {
            assert_eq!(
                p.source_crystal_hash.as_deref(),
                Some(f.crystal_hash.as_str())
            );
            assert_eq!(s.analyzed_crystal_hash, p.crystal_hash);
        } else {
            assert_eq!(s.analyzed_crystal_hash, f.crystal_hash);
        }
        let mut cell = cell.clone();
        cell.symmetry = ordinary.cell.as_ref().unwrap().symmetry.clone();
        assert_eq!(Some(cell), ordinary.cell); // Includes vectors/sites/hash, all Ewald fields.
        assert_eq!(
            result.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(result.unc, ordinary.unc);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Separate fitted geometry"));
        assert!(report.contains("not a detected maximal space group"));
        assert!(!report.contains("Operations act in the original calculation-cell basis"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn conventional_and_hall_lineage_starts_at_the_separate_fitted_source() {
    let mut v = fitted_document(true);
    v["cell"]["symmetry"]["conventional"] = json!({"relative_metric_tolerance":1e-10,
        "max_niggli_steps":10000,"max_plane_steps":10000,"site_tolerance_bohr":1e-9,
        "max_matching_steps":1_000_000_000});
    v["cell"]["symmetry"]["space_group"] = json!({"origin_tolerance_fractional":1e-10,
        "max_origin_candidates":2_000_000,"max_origin_pair_tests":2_000_000_000_u64,
        "point_tolerance_fractional":1e-10,"max_point_pair_tests":1_000_000,
        "max_projector_tests":100_000,"cartesian_tolerance_bohr":1e-9,
        "max_validation_steps":1_000_000_000,"max_site_tests":1_000_000,"max_permutation_products":10_000_000});
    let result = run(&v);
    let s = diag(&result);
    let f = s.fit.as_ref().unwrap();
    let p = s.primitive.as_ref().unwrap();
    let c = s.conventional.as_ref().unwrap();
    let g = s.space_group.as_ref().unwrap();
    assert_eq!(
        p.source_crystal_hash.as_deref(),
        Some(f.crystal_hash.as_str())
    );
    assert_eq!(c.source_primitive_hash, p.crystal_hash);
    assert_eq!(g.source_conventional_hash, c.crystal_hash);
    assert_ne!(g.selected.hall_index, f.hall_index); // Supplied screw subgroup is not maximal.
    let source = Lattice::new(f.vectors_bohr).unwrap();
    let primitive = Lattice::new(p.vectors_bohr).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = (0..3)
                .map(|k| p.numerator[i][k] as f64 * source.vectors_bohr()[k][j])
                .sum::<f64>()
                / f64::from(p.multiplicity);
            assert!((primitive.vectors_bohr()[i][j] - expected).abs() < 1e-12);
        }
    }
    let crystal = Crystal::new(
        &Ctx::new(),
        source,
        [true; 3],
        f.sites
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(
        crystal.content_hash(&Ctx::new()).unwrap().to_string(),
        f.crystal_hash
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("refer to fitted source")
    );
}

#[test]
fn fit_controls_are_strict_identity_but_results_and_legacy_absence_are_additive() {
    let v = fitted_document(false);
    let s = spec(&v);
    let key = CacheKey::of(&s).unwrap();
    assert_eq!(s, JobSpec::from_toml(&s.to_toml().unwrap()).unwrap());
    for (name, value) in [
        ("hall_index", json!(1)),
        ("matching_tolerance_bohr", json!(0.02)),
        ("validation_tolerance_bohr", json!(2e-9)),
        ("max_principal_strain", json!(0.1)),
        ("max_site_displacement_bohr", json!(0.02)),
        ("max_site_tests", json!(17)),
        ("max_permutation_products", json!(17)),
    ] {
        let mut changed = v.clone();
        changed["cell"]["symmetry"]["fit"][name] = value;
        assert_ne!(key, CacheKey::of(&spec(&changed)).unwrap(), "{name}");
    }
    let mut bad = v.clone();
    bad["cell"]["symmetry"]["fit"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let mut absent = v.clone();
    absent["cell"]["symmetry"]
        .as_object_mut()
        .unwrap()
        .remove("fit");
    let legacy = spec(&absent);
    absent["cell"]["symmetry"]["fit"] = Value::Null;
    assert_eq!(
        CacheKey::of(&legacy).unwrap(),
        CacheKey::of(&spec(&absent)).unwrap()
    );
    assert!(!legacy.to_json().unwrap().contains("\"fit\""));
    let fresh = run(&v);
    let mut value = serde_json::to_value(&fresh).unwrap();
    value["cell"]["symmetry"]["fit"]["future"] = json!(true);
    value["cell"]["symmetry"]["settings"]["fit"]["future"] = json!(true);
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().cell,
        fresh.cell
    );
    let old = run(&absent);
    assert!(diag(&old).fit.is_none());
    assert!(
        !serde_json::to_string(&old.cell)
            .unwrap()
            .contains("\"fit\"")
    );
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    db.claim(id).unwrap();
    db.finish(id, &fresh).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, fresh.cell);
}

#[test]
fn cached_fit_geometry_lineage_corrections_and_diagnostics_are_recomputed() {
    let s = spec(&fitted_document(true));
    let fresh = execute(&Ctx::new(), &s).unwrap();
    diag(&fresh);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..16 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let f = &mut value["cell"]["symmetry"]["fit"];
        match mutation {
            0 => *f = Value::Null,
            1 => f["method"] = json!("obsolete"),
            2 => f["source_crystal_hash"] = json!("wrong"),
            3 => f["crystal_hash"] = json!("wrong"),
            4 => f["hall_index"] = json!(1),
            5 => f["vectors_bohr"][0][0] = json!(5.),
            6 => f["sites"][0]["fractional"][0] = json!(0.25),
            7 => f["fractional_corrections"][0][0] = json!(0.25),
            8 => f["principal_strain"] = json!(0.125),
            9 => f["output_residual_bohr"] = json!(1e-4),
            10 => f["metric_residual"] = json!(1e-4),
            11 => f["site_tests"] = json!(1),
            12 => f["permutation_products"] = json!(1),
            13 => f["hall_data_blake3"] = json!("wrong"),
            14 => f["max_site_displacement_bohr"] = json!(0.125),
            _ => value["cell"]["symmetry"]["primitive"]["source_crystal_hash"] = json!("wrong"),
        }
        store
            .record(&key, &serde_json::from_value(value).unwrap(), None)
            .unwrap();
        let ctx = Ctx::new();
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!result.run.cached, "mutation {mutation}");
        assert_eq!(result.cell, fresh.cell);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

struct CancelFit(Ctx);
impl ProgressSink for CancelFit {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("hall-fit") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn fitting_bounds_admission_and_final_cancellation_return_no_partial_diagnostics() {
    let v = fitted_document(false);
    let s = spec(&v);
    let p = plan(&s, 1 << 28).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    diag(&result);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert!(plan(&s, p.memory.required_bytes - 1).is_err());
    assert_eq!(
        execute_cached(&low, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for (field, value) in [
        ("hall_index", json!(0)),
        ("hall_index", json!(531)),
        ("matching_tolerance_bohr", json!(0.)),
        ("validation_tolerance_bohr", json!(0.02)),
        ("max_principal_strain", json!(0.251)),
        ("max_site_displacement_bohr", json!(-1.)),
        ("max_site_tests", json!(0)),
    ] {
        let mut bad = v.clone();
        bad["cell"]["symmetry"]["fit"][field] = value;
        assert!(plan(&spec(&bad), 1 << 28).is_err(), "{field}");
    }
    for (field, value) in [
        ("max_site_tests", json!(15)),
        ("max_permutation_products", json!(15)),
        ("max_principal_strain", json!(0.)),
        ("max_site_displacement_bohr", json!(0.)),
    ] {
        let mut bad = v.clone();
        bad["cell"]["symmetry"]["fit"][field] = value;
        let result = run(&bad);
        assert_eq!(result.status, Status::Fail, "{field}");
        assert!(result.cell.unwrap().symmetry.is_none());
    }
    let token = Ctx::new();
    let child = token
        .child("job")
        .with_progress(Arc::new(CancelFit(token.child("cancel"))));
    let result = execute(&child, &s).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.cell.unwrap().symmetry.is_none());
    assert_eq!(child.memory().used(), 0);
}

#[test]
fn complete_fitting_documents_are_bit_identical_across_thread_counts() {
    let s = spec(&fitted_document(true));
    let mut previous = None;
    for threads in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let result = execute(&ctx, &s).unwrap();
                diag(&result);
                assert_eq!(ctx.memory().used(), 0);
                serde_json::to_string(&result.cell).unwrap()
            });
        if let Some(old) = previous.replace(value.clone()) {
            assert_eq!(old, value);
        }
    }
}
