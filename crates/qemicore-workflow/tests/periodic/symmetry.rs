use super::*;
use qemicore_pbc::{point_group, primitive, spacegroup};

fn request(primitive: bool) -> Value {
    json!({"tolerance_bohr":1e-7,"primitive":primitive,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000})
}

fn centered() -> Value {
    let mut v = document();
    // Equal elements but opposite point charges: geometric primitive reduction
    // must not be used to reduce the physical Ewald calculation.
    v["mol"]["geom"] = json!(POSCAR.replace("Na Cl\n1 1", "Na\n2"));
    v["cell"]["symmetry"] = request(true);
    v
}

fn conventional_request() -> Value {
    json!({"relative_metric_tolerance":1e-10,"max_niggli_steps":10000,
        "max_plane_steps":10000,"site_tolerance_bohr":1e-9,
        "max_matching_steps":1_000_000_000})
}

fn conventional_document() -> Value {
    let mut v = centered();
    v["cell"]["symmetry"]["conventional"] = conventional_request();
    v
}

#[test]
fn conventional_jobs_reconstruct_sites_and_keep_the_calculation_basis_unchanged() {
    for mut v in [centered(), document(), cif_document()] {
        let ordinary = run(&v);
        v["cell"]["symmetry"] = request(true);
        v["cell"]["symmetry"]["conventional"] = conventional_request();
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&v)).unwrap();
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        let cell = result.cell.as_ref().unwrap();
        assert_eq!(cell.ewald, ordinary.cell.as_ref().unwrap().ewald);
        assert_eq!(cell.sites, ordinary.cell.as_ref().unwrap().sites);
        assert_eq!(
            result.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(result.unc, ordinary.unc);
        let diag = cell.symmetry.as_ref().unwrap();
        let p = diag.primitive.as_ref().unwrap();
        let c = diag.conventional.as_ref().unwrap();
        assert_eq!(c.source_primitive_hash, p.crystal_hash);
        assert_eq!(diag.analyzed_crystal_hash, p.crystal_hash);
        assert_eq!(c.method, qemicore_pbc::conventional::crystal::METHOD);
        assert_eq!(c.basis_method, qemicore_pbc::conventional::METHOD);
        assert_eq!(c.sites.len(), p.sites.len() * c.index as usize);
        assert_eq!(c.sources.len(), c.sites.len());
        assert_eq!(c.translation_numerators.len(), c.index as usize);
        assert_eq!(c.operations.len(), diag.operations.len() * c.index as usize);
        let primitive_lattice = qemicore_pbc::Lattice::new(p.vectors_bohr).unwrap();
        let conventional_lattice = qemicore_pbc::Lattice::new(c.vectors_bohr).unwrap();
        assert!(conventional_lattice.is_right_handed());
        let vectors = primitive_lattice.vectors_bohr();
        for (row, actual) in c.transform.iter().zip(conventional_lattice.vectors_bohr()) {
            for (axis, value) in actual.into_iter().enumerate() {
                let expected = (row[0] as f64 * vectors[0][axis]
                    + row[1] as f64 * vectors[1][axis])
                    + row[2] as f64 * vectors[2][axis];
                assert!((value - expected).abs() < 1e-12);
            }
        }
        let mut residual = 0.0_f64;
        for (i, (site, source)) in c.sites.iter().zip(&c.sources).enumerate() {
            assert_eq!(source.primitive_site, i / c.index as usize);
            assert_eq!(source.centering_index, i % c.index as usize);
            let old = &p.sites[source.primitive_site];
            assert_eq!(site.z, old.z);
            assert_eq!(
                site.z,
                cell.sites[p.representatives[source.primitive_site]].z
            );
            let a = primitive_lattice.cartesian(old.fractional).unwrap();
            let b = conventional_lattice.cartesian(site.fractional).unwrap();
            let t = conventional_lattice
                .cartesian(
                    c.translation_numerators[source.centering_index]
                        .map(|n| n as f64 / f64::from(c.index)),
                )
                .unwrap();
            residual = residual.max(
                (b.x - (a.x + t.x))
                    .hypot(b.y - (a.y + t.y))
                    .hypot(b.z - (a.z + t.z)),
            );
        }
        assert_eq!(
            residual.to_bits(),
            c.max_cartesian_residual_bohr.as_bohr().to_bits()
        );
        assert!(residual < 1e-9);
        let n = c.sites.len() as u64;
        assert_eq!(
            c.matching_steps_bound,
            c.operations.len() as u64 * n * n * (n + 1)
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Separate conventional basis"));
        assert!(report.contains("top-level operations remain in their primitive basis"));
        assert_eq!(ctx.memory().used(), 0);
    }
    let result = run(&conventional_document());
    let c = result.cell.unwrap().symmetry.unwrap().conventional.unwrap();
    assert_eq!(c.centering, "I");
    assert_eq!(c.index, 2);
    assert_eq!(c.operations.len(), 96);
}

#[test]
fn conventional_controls_are_identity_and_input_is_strict_but_results_are_additive() {
    let legacy = spec(&centered());
    assert!(!legacy.to_json().unwrap().contains("conventional"));
    let mut absent = centered();
    absent["cell"]["symmetry"]["conventional"] = Value::Null;
    assert_eq!(
        CacheKey::of(&legacy).unwrap(),
        CacheKey::of(&spec(&absent)).unwrap()
    );
    let v = conventional_document();
    let s = spec(&v);
    let key = CacheKey::of(&s).unwrap();
    assert_ne!(key, CacheKey::of(&legacy).unwrap());
    for (field, value) in [
        ("relative_metric_tolerance", json!(2e-10)),
        ("max_niggli_steps", json!(20000)),
        ("max_plane_steps", json!(20000)),
        ("site_tolerance_bohr", json!(2e-9)),
        ("max_matching_steps", json!(2_000_000_000_u64)),
    ] {
        let mut changed = v.clone();
        changed["cell"]["symmetry"]["conventional"][field] = value;
        assert_ne!(key, CacheKey::of(&spec(&changed)).unwrap(), "{field}");
    }
    assert_eq!(s, JobSpec::from_toml(&s.to_toml().unwrap()).unwrap());
    let mut bad = v;
    bad["cell"]["symmetry"]["conventional"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let result = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(result.status, Status::Warn);
    let mut value = serde_json::to_value(&result).unwrap();
    value["cell"]["symmetry"]["conventional"]["future"] = json!(true);
    value["cell"]["symmetry"]["conventional"]["sources"][0]["future"] = json!(true);
    value["cell"]["symmetry"]["settings"]["conventional"]["future"] = json!(true);
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().cell,
        result.cell
    );
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    db.claim(id).unwrap();
    db.finish(id, &result).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, result.cell);
}

#[test]
fn conventional_cache_refresh_checks_lineage_transforms_and_affine_operations() {
    let s = spec(&conventional_document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..10 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let c = &mut value["cell"]["symmetry"]["conventional"];
        match mutation {
            0 => *c = Value::Null,
            1 => c["source_primitive_hash"] = json!("wrong_basis"),
            2 => c["sources"][0]["primitive_site"] = json!(1),
            3 => c["sources"][0]["centering_index"] = json!(1),
            4 => c["transform"][0][0] = json!(12),
            5 => c["operations"][0]["translation"][0] = json!(0.125),
            6 => c["translation_numerators"][0][0] = json!(1),
            7 => c["matching_steps_bound"] = json!(1),
            8 => c["sites"][0]["fractional"][0] = json!(0.125),
            _ => c["centering"] = json!("F"),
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

#[test]
fn conventional_work_and_memory_limits_apply_to_jobs_and_warm_cache() {
    let mut v = conventional_document();
    let fresh = run(&v);
    assert_eq!(fresh.status, Status::Warn);
    let needed = fresh
        .cell
        .unwrap()
        .symmetry
        .unwrap()
        .conventional
        .unwrap()
        .matching_steps_bound;
    v["cell"]["symmetry"]["conventional"]["max_matching_steps"] = json!(needed);
    let s = spec(&v);
    let p = plan(&s, 1 << 28).unwrap();
    assert!(
        p.memory.required_bytes
            > plan(&spec(&centered()), 1 << 28)
                .unwrap()
                .memory
                .required_bytes
    );
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store)).unwrap().status,
        Status::Warn
    );
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&low, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(plan(&s, p.memory.required_bytes - 1).is_err());
    assert_eq!(low.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    v["cell"]["symmetry"]["conventional"]["max_matching_steps"] = json!(needed - 1);
    let short = run(&v);
    assert_eq!(short.status, Status::Fail);
    assert!(short.cell.unwrap().symmetry.is_none());
    for (field, value) in [
        ("relative_metric_tolerance", json!(0.)),
        ("relative_metric_tolerance", json!(1e-5)),
        ("site_tolerance_bohr", json!(0.)),
        ("max_matching_steps", json!(0)),
    ] {
        let mut bad = conventional_document();
        bad["cell"]["symmetry"]["conventional"][field] = value;
        assert!(settings::canonical_spec(&spec(&bad)).is_err(), "{field}");
    }
    let mut bad = conventional_document();
    bad["cell"]["symmetry"]["primitive"] = json!(false);
    assert!(settings::canonical_spec(&spec(&bad)).is_err());
}

#[test]
fn conventional_job_documents_are_thread_identical() {
    let s = spec(&conventional_document());
    let mut previous = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let result = execute(&ctx, &s).unwrap();
                assert_eq!(result.status, Status::Warn);
                assert_eq!(ctx.memory().used(), 0);
                serde_json::to_string(&result.cell).unwrap()
            });
        if let Some(previous) = previous.replace(result.clone()) {
            assert_eq!(previous, result);
        }
    }
    let c = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        c["periodic"]["symmetry"]["conventional"]["method"],
        qemicore_pbc::conventional::crystal::METHOD
    );
    assert_eq!(
        c["periodic"]["symmetry"]["conventional"]["maximum_volume_index"],
        4
    );
    assert_eq!(c["periodic"]["symmetry"]["space_group_assignment"], true);
}

#[test]
fn original_basis_search_matches_native_without_altering_ewald() {
    for mut v in [document(), cif_document()] {
        let reference = run(&v);
        v["cell"]["symmetry"] = request(false);
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&v)).unwrap();
        assert_eq!(result.status, Status::Warn);
        let cell = result.cell.as_ref().unwrap();
        let diagnostics = cell.symmetry.as_ref().unwrap();
        assert_eq!(diagnostics.method, periodic::SYMMETRY_METHOD);
        assert_eq!(diagnostics.input_crystal_hash, cell.crystal_hash);
        assert_eq!(diagnostics.analyzed_crystal_hash, cell.crystal_hash);
        assert!(diagnostics.primitive.is_none());
        let crystal = poscar::parse(&ctx, POSCAR, [true; 3]).unwrap();
        let native = spacegroup::detect(
            &ctx,
            &crystal,
            Length::bohr(1e-7),
            spacegroup::SearchLimits::default(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&diagnostics.operations).unwrap(),
            serde_json::to_value(native.operations()).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&diagnostics.point_group).unwrap(),
            serde_json::to_value(point_group::from_detection(&ctx, &native).unwrap()).unwrap()
        );
        assert_eq!(diagnostics.work.vector_trials, native.vector_trials());
        assert_eq!(diagnostics.work.rotation_trials, native.rotation_trials());
        assert_eq!(diagnostics.work.site_tests, native.site_tests());
        assert_eq!(diagnostics.point_group.symbol, "m-3m");
        assert_eq!(cell.ewald, reference.cell.as_ref().unwrap().ewald);
        assert_eq!(
            result.energy.total.to_bits(),
            reference.energy.total.to_bits()
        );
        assert_eq!(result.unc, reference.unc);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn primitive_basis_and_mapping_match_native_but_never_reduce_point_charges() {
    let v = centered();
    let result = run(&v);
    assert_eq!(result.status, Status::Warn);
    let cell = result.cell.as_ref().unwrap();
    let diagnostics = cell.symmetry.as_ref().unwrap();
    let reduced = diagnostics.primitive.as_ref().unwrap();
    assert_eq!(cell.sites.len(), 2);
    assert_eq!(cell.ewald.as_ref().unwrap().charges_e.len(), 2);
    assert_eq!(reduced.sites.len(), 1);
    assert_eq!(reduced.multiplicity, 2);
    assert_eq!(reduced.mapping, [0, 0]);
    assert_eq!(reduced.representatives, [0]);
    assert_ne!(diagnostics.analyzed_crystal_hash, cell.crystal_hash);
    assert_eq!(reduced.crystal_hash, diagnostics.analyzed_crystal_hash);
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, v["mol"]["geom"].as_str().unwrap(), [true; 3]).unwrap();
    let native = primitive::run(
        &ctx,
        &crystal,
        Length::bohr(1e-7),
        spacegroup::SearchLimits::default(),
    )
    .unwrap();
    assert_eq!(reduced.numerator, native.numerator());
    assert_eq!(
        reduced.vectors_bohr.map(|v| v.map(Length::as_bohr)),
        native.crystal().lattice().vectors_bohr()
    );
    assert_eq!(
        serde_json::to_value(&diagnostics.operations).unwrap(),
        serde_json::to_value(native.symmetry().operations()).unwrap()
    );
    assert_eq!(reduced.max_site_residual_bohr, native.max_site_residual());
    let mut ordinary = v;
    ordinary["cell"].as_object_mut().unwrap().remove("symmetry");
    let reference = run(&ordinary);
    assert_eq!(cell.ewald, reference.cell.unwrap().ewald);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy.total.to_bits()
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    for phrase in [
        "Crystal geometry diagnostics",
        "separate primitive basis",
        "not point-charge",
        "Ewald cell",
        "not a standardized cell",
    ] {
        assert!(report.contains(phrase), "{phrase}");
    }
}

#[test]
fn diagnostic_controls_are_identity_and_legacy_absence_is_unchanged() {
    let ordinary = spec(&document());
    assert!(!ordinary.to_json().unwrap().contains("symmetry"));
    let mut absent = document();
    absent["cell"]["symmetry"] = Value::Null;
    assert_eq!(
        CacheKey::of(&ordinary).unwrap(),
        CacheKey::of(&spec(&absent)).unwrap()
    );
    let mut v = document();
    v["cell"]["symmetry"] = request(false);
    let s = spec(&v);
    let key = CacheKey::of(&s).unwrap();
    assert_ne!(key, CacheKey::of(&ordinary).unwrap());
    v["cell"]["symmetry"]
        .as_object_mut()
        .unwrap()
        .remove("primitive");
    assert_eq!(key, CacheKey::of(&spec(&v)).unwrap());
    for (field, value) in [
        ("primitive", json!(true)),
        ("tolerance_bohr", json!(2e-7)),
        ("max_vector_trials", json!(2_000_000)),
        ("max_rotation_trials", json!(2_000_000)),
        ("max_site_tests", json!(200_000)),
    ] {
        let mut changed = serde_json::to_value(&s).unwrap();
        changed["cell"]["symmetry"][field] = value;
        assert_ne!(key, CacheKey::of(&spec(&changed)).unwrap(), "{field}");
    }
}

#[test]
fn diagnostics_round_trip_containers_and_additive_results() {
    let s = spec(&centered());
    assert_eq!(s, JobSpec::from_toml(&s.to_toml().unwrap()).unwrap());
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    db.claim(id).unwrap();
    let result = execute(&Ctx::new(), &s).unwrap();
    db.finish(id, &result).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, result.cell);
    let mut value = serde_json::to_value(&result).unwrap();
    value["cell"]["symmetry"]["future_field"] = json!(true);
    value["cell"]["symmetry"]["settings"]["future_field"] = json!(true);
    value["cell"]["symmetry"]["primitive"]["future_field"] = json!(true);
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().cell,
        result.cell
    );
}

#[test]
fn cached_diagnostics_are_recomputed_including_coherent_geometry_tampering() {
    let s = spec(&centered());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..12 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let diag = &mut value["cell"]["symmetry"];
        match mutation {
            0 => *diag = Value::Null,
            1 => diag["method"] = json!("old"),
            2 => diag["operations"][0]["translation"][0] = json!(0.125),
            3 => diag["point_group"]["symbol"] = json!("1"),
            4 => diag["primitive"]["mapping"][0] = json!(1),
            5 => diag["primitive"]["numerator"][0][0] = json!(12),
            6 => diag["primitive"]["sites"][0]["z"] = json!(17),
            7 => diag["work"]["vector_trials"] = json!(1),
            8 => diag["settings"]["tolerance_bohr"] = json!(1e-4),
            9 => {
                diag["analyzed_crystal_hash"] = json!("coherently_changed");
                diag["primitive"]["crystal_hash"] = json!("coherently_changed");
            }
            10 => value["cell"]["crystal_hash"] = json!("wrong_input_basis"),
            _ => value["cell"]["ewald"]["crystal_hash"] = json!("wrong_calculation_basis"),
        }
        store
            .record(&key, &serde_json::from_value(value).unwrap(), None)
            .unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "mutation {mutation}");
        assert_eq!(computed.cell, fresh.cell);
    }
    let ctx = Ctx::new();
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn planning_admits_search_ceiling_and_cache_obeys_memory_and_cancellation() {
    for primitive in [false, true] {
        let mut v = centered();
        v["cell"]["symmetry"]["primitive"] = json!(primitive);
        let s = spec(&v);
        let p = plan(&s, 1 << 28).unwrap();
        assert!(p.memory.required_bytes > 64_000_000);
        let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
        let mut store = SqliteStore::in_memory().unwrap();
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Warn);
        assert_eq!(p.run_id, result.run.id);
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        assert_eq!(ctx.memory().used(), 0);
        let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        assert_eq!(
            execute_cached(&low, &s, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert!(plan(&s, p.memory.required_bytes - 1).is_err());
        assert_eq!(low.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}

#[test]
fn malformed_or_exhausted_requests_refuse_without_partial_diagnostics() {
    for (field, value) in [
        ("tolerance_bohr", json!(0.)),
        ("tolerance_bohr", json!(-1.)),
        ("max_vector_trials", json!(0)),
        ("max_rotation_trials", json!(0)),
        ("max_site_tests", json!(0)),
    ] {
        let mut v = centered();
        v["cell"]["symmetry"][field] = value;
        assert!(settings::canonical_spec(&spec(&v)).is_err(), "{field}");
    }
    let mut bad = centered();
    bad["cell"]["symmetry"]["typo"] = json!(1);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let mut bad = centered();
    bad["cell"]["symmetry"]["tolerance_bohr"] = json!(100.);
    assert!(plan(&spec(&bad), 1 << 28).is_err());
    for field in ["max_vector_trials", "max_rotation_trials", "max_site_tests"] {
        let mut v = centered();
        v["cell"]["symmetry"][field] = json!(1);
        let s = spec(&v);
        // Planning is structural admission, not a completed symmetry search.
        assert!(plan(&s, 1 << 28).is_ok());
        let ctx = Ctx::new();
        let result = execute(&ctx, &s).unwrap();
        assert_eq!(result.status, Status::Fail, "{field}");
        assert_eq!(result.error.as_ref().unwrap().code(), "UNSUPPORTED");
        assert!(result.cell.unwrap().symmetry.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut overflow = centered();
    overflow["cell"]["symmetry"]["max_vector_trials"] = json!(u64::MAX);
    assert!(plan(&spec(&overflow), 1 << 28).is_err());
}

#[test]
fn native_diagnostics_are_thread_identical_and_capabilities_are_explicit() {
    let s = spec(&centered());
    let outputs: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let result = execute(&Ctx::new(), &s).unwrap();
                    assert_eq!(result.status, Status::Warn);
                    serde_json::to_string(&result.cell).unwrap()
                })
        })
        .collect();
    assert!(outputs.windows(2).all(|p| p[0] == p[1]));
    let c = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        c["periodic"]["symmetry"]["method"],
        periodic::SYMMETRY_METHOD
    );
    assert_eq!(c["periodic"]["symmetry"]["space_group_assignment"], true);
    assert!(
        c["periodic"]["symmetry"]["scope"]
            .as_str()
            .unwrap()
            .contains("Ewald cell and charges unchanged")
    );
}
