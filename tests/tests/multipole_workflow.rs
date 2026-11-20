//! Opt-in compact multipoles: standalone job semantics, reports and caches.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, MultipoleBlock, MultipoleResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request() -> Value {
    json!({"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}},
        "task":{"prop":"energy","multipoles":{"ranks":[12,6,5,4]}}})
}
fn spec(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).unwrap()
}
fn data(result: &CalcResult) -> &MultipoleBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    match result.props.as_ref().unwrap().multipoles.as_ref().unwrap() {
        MultipoleResult::Computed { data } => data,
        MultipoleResult::Unavailable { error, .. } => panic!("{error}"),
    }
}
fn plain(value: &Value) -> JobSpec {
    let mut value = value.clone();
    value["task"].as_object_mut().unwrap().remove("multipoles");
    spec(&value)
}
fn assert_old_outputs_unchanged(result: &CalcResult, baseline: &CalcResult) {
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(result.unc, baseline.unc);
    let mut props = result.props.clone().unwrap();
    props.multipoles = None;
    assert_eq!(Some(props), baseline.props);
}

#[test]
fn rank_lists_and_origins_are_canonical_and_old_jobs_stay_sparse() {
    let value = request();
    let original = spec(&value);
    let canonical = canonical_spec(&original).unwrap();
    assert_eq!(
        canonical.task.multipoles.as_ref().unwrap().ranks,
        [4, 5, 6, 12]
    );
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let mut reordered = value.clone();
    reordered["task"]["multipoles"]["ranks"] = json!([5, 4, 12, 6]);
    assert_eq!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&spec(&reordered)).unwrap()
    );
    let mut explicit = value.clone();
    explicit["task"]["multipoles"]["origin_bohr"] = json!([0.0, -0.0, 0.0]);
    let fixed = canonical_spec(&spec(&explicit)).unwrap();
    assert_eq!(
        fixed.task.multipoles.as_ref().unwrap().origin_bohr.unwrap()[1].to_bits(),
        0.0_f64.to_bits()
    );
    assert_ne!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&fixed).unwrap()
    );
    let mut changed = value.clone();
    changed["task"]["multipoles"]["ranks"] = json!([5]);
    assert_ne!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&spec(&changed)).unwrap()
    );
    let baseline = canonical_spec(&plain(&value)).unwrap();
    assert!(
        serde_json::to_value(baseline).unwrap()["task"]
            .get("multipoles")
            .is_none()
    );
    for ranks in [
        json!([]),
        json!([5, 5]),
        json!([0]),
        json!([13]),
        json!([255]),
    ] {
        let mut invalid = value.clone();
        invalid["task"]["multipoles"]["ranks"] = ranks;
        assert_eq!(
            canonical_spec(&spec(&invalid)).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let mut nonfinite = original;
    nonfinite.task.multipoles.as_mut().unwrap().origin_bohr = Some([f64::NAN, 0.0, 0.0]);
    assert_eq!(
        canonical_spec(&nonfinite).unwrap_err().code(),
        "INVALID_INPUT"
    );
    for block in [
        json!({}),
        json!({"ranks":[5],"origin_bohr":[0,0]}),
        json!({"ranks":[5],"unknown":true}),
    ] {
        let mut invalid = value.clone();
        invalid["task"]["multipoles"] = block;
        assert!(JobSpec::from_json(&invalid.to_string()).is_err());
    }
}

#[test]
fn compact_multipoles_reach_dense_direct_fitted_jobs_and_reports() {
    let ctx = Ctx::new();
    for fock in ["dense", "direct", "df"] {
        let mut value = request();
        value["engine"]["fock"] = json!(fock);
        let result = execute(&ctx, &spec(&value)).unwrap();
        let block = data(&result);
        assert_eq!(block.convention, qemicore_props::multipole::CONVENTION);
        assert_eq!(block.density, "scf-spin-summed");
        assert_eq!(block.origin_kind, "centre-of-nuclear-charge");
        assert_eq!(
            block.moments.iter().map(|m| m.rank).collect::<Vec<_>>(),
            [4, 5, 6, 12]
        );
        for moment in &block.moments {
            assert_eq!(
                moment.components.len(),
                (usize::from(moment.rank) + 1) * (usize::from(moment.rank) + 2) / 2
            );
            assert_eq!(moment.unit, format!("e*bohr^{}", moment.rank));
        }
        let legacy = result
            .props
            .as_ref()
            .unwrap()
            .hexadecapole
            .as_ref()
            .unwrap();
        for (a, b) in block.origin_bohr.iter().zip(legacy.origin_bohr) {
            assert!((a - b).abs() < 1e-14);
        }
        for c in &block.moments[0].components {
            let indices: Vec<_> = [0, 1, 2]
                .into_iter()
                .zip(c.powers)
                .flat_map(|(d, n)| std::iter::repeat_n(d, usize::from(n)))
                .collect();
            assert!(
                (c.traceless_au - legacy.au[indices[0]][indices[1]][indices[2]][indices[3]]).abs()
                    < 2e-9
            );
        }
        assert_old_outputs_unchanged(&result, &execute(&ctx, &plain(&value)).unwrap());
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .props,
            result.props
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        for text in [
            "Requested compact multipoles",
            "Rank 12",
            "Buckingham traceless",
            "scf-spin-summed",
            "not certified",
        ] {
            assert!(report.contains(text), "{text}");
        }
        // Preserve the report's monospace numeric-cell contract for the new
        // table, not just the legacy sample exercised by common's renderer.
        for line in report.lines().filter(|s| s.starts_with('|')) {
            for cell in line.split('|').map(str::trim) {
                assert!(
                    !cell
                        .trim_start_matches('-')
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit()),
                    "numeric table cell lacks code formatting: {cell}"
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(caps["multipoles"]["ranks"]["maximum"], 12);
    assert_eq!(caps["multipoles"]["external_resources_required"], false);
}

#[test]
fn spin_and_functional_references_and_correlated_energies_are_labelled_honestly() {
    let ctx = Ctx::new();
    for method in ["UHF", "ROHF", "PBE", "MP2"] {
        let mut value = request();
        value["task"]["multipoles"]["ranks"] = json!([5, 6]);
        value["task"]["multipoles"]["origin_bohr"] = json!([0.1, -0.2, 0.3]);
        if matches!(method, "UHF" | "ROHF") {
            value["method"]["method"] = json!(method);
            value["mol"]["geom"] = json!("O 0 0 0\nH 0 0 0.97");
            value["mol"]["mult"] = json!(2);
        } else if method == "PBE" {
            value["method"]["functional"] = json!("PBE");
            value["engine"]["grid"] = json!({"preset":"coarse"});
        } else {
            value["method"]["method"] = json!(method);
        }
        let result = execute(&ctx, &spec(&value)).unwrap();
        let block = data(&result);
        assert_eq!(block.density, "scf-spin-summed");
        assert_eq!(block.origin_kind, "explicit-bohr");
        assert_eq!(
            block.origin_bohr.map(f64::to_bits),
            [0.1_f64, -0.2, 0.3].map(f64::to_bits)
        );
        assert_old_outputs_unchanged(&result, &execute(&ctx, &plain(&value)).unwrap());
    }
}

#[test]
fn automatic_origin_follows_geometry_and_thread_results_are_bitwise_stable() {
    let mut value = request();
    value["task"]["multipoles"]["ranks"] = json!([5, 6]);
    let job = spec(&value);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &job).unwrap())
    };
    let first = run(1);
    let third = run(3);
    for (a, b) in data(&first).moments.iter().zip(&data(&third).moments) {
        for (a, b) in a.components.iter().zip(&b.components) {
            assert_eq!(a.raw_au.to_bits(), b.raw_au.to_bits());
            assert_eq!(a.traceless_au.to_bits(), b.traceless_au.to_bits());
        }
    }
    value["mol"]["geom"] = json!("O 1 2 3\nH 1 2.757 3.587\nH 1 1.243 3.587");
    let moved = execute(&Ctx::new(), &spec(&value)).unwrap();
    for (d, shift) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        assert!(
            (data(&moved).origin_bohr[d]
                - data(&first).origin_bohr[d]
                - shift * qemicore_common::units::BOHR_PER_ANGSTROM)
                .abs()
                < 2e-14
        );
    }
    for (a, b) in data(&first).moments.iter().zip(&data(&moved).moments) {
        for (a, b) in a.components.iter().zip(&b.components) {
            assert!((a.traceless_au - b.traceless_au).abs() < 2e-8);
        }
    }
    // A charged rank-one moment fixes the origin's sign and bohr units:
    // mu(O_new) = mu(O_old) + Q*(O_old-O_new), with Q=+1 for HeH+.
    value["mol"] = json!({"geom":"He 0 0 0\nH 0 0 0.77","charge":1});
    value["task"]["multipoles"] = json!({"ranks":[1,5],"origin_bohr":[0.1,-0.2,0.3]});
    let charged = execute(&Ctx::new(), &spec(&value)).unwrap();
    let legacy = charged.props.as_ref().unwrap().dipole.as_ref().unwrap();
    for (d, component) in data(&charged).moments[0].components.iter().enumerate() {
        let expected = legacy.au[d] + legacy.origin_bohr[d] - [0.1, -0.2, 0.3][d];
        assert!((component.traceless_au - expected).abs() < 1e-10);
    }
}

#[test]
fn optimization_multipoles_use_the_final_evaluated_geometry() {
    let value = json!({"mol":{"geom":"He 0 0 0\nH 0 0 1.1","charge":1},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"prop":"optimize","multipoles":{"ranks":[5]}}});
    let result = execute(&Ctx::new(), &spec(&value)).unwrap();
    let block = data(&result);
    let opt = result.opt.as_ref().unwrap();
    assert!(opt.converged);
    let expected = [0, 1, 2].map(|d| (2.0 * opt.geometry[0][d] + opt.geometry[1][d]) / 3.0);
    for (a, b) in block.origin_bohr.iter().zip(expected) {
        assert!((a - b).abs() < 2e-13);
    }
    let initial = 1.1 * qemicore_common::units::BOHR_PER_ANGSTROM / 3.0;
    assert!((block.origin_bohr[2] - initial).abs() > 1e-4);
}

#[test]
fn unavailable_multipoles_keep_energy_and_have_typed_json_and_report_diagnostics() {
    let mut value = request();
    value["task"]["multipoles"] = json!({"ranks":[12],"origin_bohr":[1e100,0.0,0.0]});
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let result = execute(&ctx, &spec(&value)).unwrap();
    assert_ne!(result.status, Status::Fail);
    match result.props.as_ref().unwrap().multipoles.as_ref().unwrap() {
        MultipoleResult::Unavailable { ranks, error } => {
            assert_eq!(ranks, &[12]);
            assert_eq!(error.code(), "NUMERIC");
        }
        MultipoleResult::Computed { .. } => panic!("expected refusal"),
    }
    assert_old_outputs_unchanged(&result, &execute(&ctx, &plain(&value)).unwrap());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "MULTIPOLES_UNAVAILABLE")
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .props,
        result.props
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Ranks [12] unavailable: `NUMERIC`")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn caches_refresh_missing_failed_incomplete_and_obsolete_multipoles() {
    let mut value = request();
    value["task"]["multipoles"] = json!({"ranks":[5],"origin_bohr":[0.0,0.0,0.0]});
    let job = spec(&value);
    let fresh = execute(&Ctx::new(), &job).unwrap();
    data(&fresh);
    let path = std::env::temp_dir().join(format!(
        "qemicore-multipoles-cache-{}.qdb",
        std::process::id()
    ));
    let mut store = SqliteStore::open(&path).unwrap();
    let key = CacheKey::of(&job).unwrap();
    for variant in 0..7 {
        let mut old = fresh.clone();
        match variant {
            0 => old.props.as_mut().unwrap().multipoles = None,
            1 => {
                old.props.as_mut().unwrap().multipoles = Some(MultipoleResult::Unavailable {
                    ranks: vec![5],
                    error: qemicore_common::QError::Numeric {
                        operation: "fixture".into(),
                        message: "old failure".into(),
                    },
                });
            }
            _ => {
                if let Some(MultipoleResult::Computed { data }) =
                    &mut old.props.as_mut().unwrap().multipoles
                {
                    match variant {
                        2 => data.convention = "obsolete".into(),
                        3 => {
                            data.moments[0].components.pop();
                        }
                        4 => data.origin_bohr[0] = 1.0,
                        5 => data.density = "correlated".into(),
                        _ => data.moments[0].components[0].powers = [0, 0, 5],
                    }
                }
            }
        }
        store.record(&key, &old, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &job, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, fresh.props);
        assert!(
            execute_cached(&Ctx::new(), &job, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
    let baseline = plain(&value);
    let result = execute_cached(&Ctx::new(), &baseline, Some(&mut store)).unwrap();
    assert!(result.props.as_ref().unwrap().multipoles.is_none());
    assert!(
        execute_cached(&Ctx::new(), &baseline, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    drop(store);
    std::fs::remove_file(path).unwrap();
}
