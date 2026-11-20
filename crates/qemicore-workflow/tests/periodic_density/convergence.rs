use super::*;
use qemicore_common::schema::periodic_bader::convergence::Stop;

fn request() -> Value {
    let mut v = value();
    v["cell"]["bader"]["counts"] = json!([16, 2, 2]);
    v["cell"]["bader"]["association_radius"] = json!(0.9);
    v["cell"]["bader"]["convergence"] = json!({
        "population_tolerance":1e-10,"count_tolerance":1e-10,
        "volume_tolerance_bohr3":1e-10,"max_rounds":2,"consecutive_rounds":2});
    v
}

#[test]
fn strict_explicit_controls_round_trip_identity_and_additive_results() {
    let v = request();
    let s = spec(&v);
    assert_eq!(s, JobSpec::from_toml(&s.to_toml().unwrap()).unwrap());
    let controls = v["cell"]["bader"]["convergence"].as_object().unwrap();
    for field in controls.keys() {
        let mut missing = v.clone();
        missing["cell"]["bader"]["convergence"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(JobSpec::from_json(&missing.to_string()).is_err());
        let mut changed = v.clone();
        changed["cell"]["bader"]["convergence"][field] = match field.as_str() {
            "max_rounds" => json!(3),
            "consecutive_rounds" => json!(1),
            _ => json!(1e-9),
        };
        assert_ne!(
            CacheKey::of(&spec(&changed)).unwrap(),
            CacheKey::of(&s).unwrap()
        );
    }
    let mut unknown = v.clone();
    unknown["cell"]["bader"]["convergence"]["expected_electrons"] = json!(2.);
    assert!(JobSpec::from_json(&unknown.to_string()).is_err());
    let r = run(&s);
    let expected = serde_json::to_value(&r).unwrap();
    let mut extended = expected.clone();
    for pointer in [
        "/cell/bader/convergence",
        "/cell/bader/convergence/settings",
        "/cell/bader/convergence/stop",
        "/cell/bader/convergence/history/0",
        "/cell/bader/convergence/history/0/samples/0",
    ] {
        extended.pointer_mut(pointer).unwrap()["future"] = json!(true);
    }
    let decoded: CalcResult = serde_json::from_value(extended).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), expected);
    let fixed = run(&spec(&value()));
    assert!(
        serde_json::to_value(fixed).unwrap()["cell"]["bader"]
            .get("convergence")
            .is_none()
    );
    assert!(
        serde_json::to_value(spec(&value())).unwrap()["cell"]["bader"]
            .get("convergence")
            .is_none()
    );
}

#[test]
fn full_history_has_analytic_integrals_and_final_grid_matches_direct_fixed_job() {
    let v = request();
    let r = run(&spec(&v));
    let b = r.cell.as_ref().unwrap().bader.as_ref().unwrap();
    let c = b.convergence.as_ref().unwrap();
    assert_eq!(c.stop, Stop::Converged);
    assert_eq!(c.initial_counts, [16, 2, 2]);
    assert_eq!(b.counts, [64, 8, 8]);
    assert_eq!(c.history.len(), 2);
    near(c.expected_electrons, 1.25);
    assert!(c.expected_spin.is_none());
    for (round, h) in c.history.iter().enumerate() {
        assert!(h.passed);
        near(h.charge_range.unwrap(), 0.);
        near(h.volume_range_bohr3.unwrap(), 0.);
        for (i, sample) in h.samples.iter().enumerate() {
            assert_eq!(sample.phase_mask, (i + 1) % 8);
            assert_eq!(sample.refined, i >= 8);
            let factor = 1 << (round + usize::from(i >= 8));
            assert_eq!(sample.counts, [16 * factor, 2 * factor, 2 * factor]);
            assert_eq!(sample.basins, 2);
            assert_eq!(sample.unassigned_basins, 0);
            near(sample.electron_difference, 0.);
            near(sample.partition_difference, 0.);
            for q in &sample.charges {
                near(q.unwrap(), 0.375);
            }
            for vol in &sample.volumes_bohr3 {
                near(vol.unwrap(), std::f64::consts::PI);
            }
            // Independent public fixed-grid execution checks each recorded sample,
            // including actual origins, spacing, spin/nulls and raw conservation.
            let mut fixed = v.clone();
            fixed["cell"]["bader"]
                .as_object_mut()
                .unwrap()
                .remove("convergence");
            fixed["cell"]["bader"]["counts"] = json!(sample.counts);
            fixed["cell"]["bader"]["origin"] = json!(sample.origin);
            let direct = run(&spec(&fixed)).cell.unwrap().bader.unwrap();
            assert_eq!(sample.charges, direct.charges_e);
            assert_eq!(sample.spins, direct.spins);
            assert_eq!(sample.spacing, direct.spacing_bohr);
            near(sample.electron_difference, direct.electron_difference);
            near(sample.partition_difference, direct.partition_difference);
            near(
                sample.volume_difference_bohr3,
                direct.volume_difference_bohr3,
            );
            near(sample.unassigned_electrons, direct.unassigned_electrons);
            if round == 1 && i == 15 {
                let mut final_value = serde_json::to_value(b).unwrap();
                let mut direct_value = serde_json::to_value(direct).unwrap();
                final_value.as_object_mut().unwrap().remove("convergence");
                final_value.as_object_mut().unwrap().remove("density_hash");
                direct_value.as_object_mut().unwrap().remove("density_hash");
                assert_eq!(final_value, direct_value);
            }
        }
    }
    assert!(!r.diag.converged && r.energy.total.is_nan());
    assert!(
        !r.warnings
            .iter()
            .any(|w| w.code == "PERIODIC_DENSITY_GRID_UNCONVERGED")
    );
    let md = qemicore_common::report::markdown::render(&r).unwrap();
    assert!(md.contains("numerical grid stability only"));
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["periodic"]["bader"]["convergence"]["max_rounds"], 8);
}

#[test]
fn spin_integrals_are_derived_from_both_orthonormal_matrix_traces() {
    let mut v = request();
    let alpha = v["cell"]["bader"]["density"]["matrix"].clone();
    let mut beta = alpha.clone();
    for pair in beta.as_array_mut().unwrap() {
        for x in pair.as_array_mut().unwrap() {
            *x = json!(x.as_f64().unwrap() * 0.25);
        }
    }
    v["cell"]["bader"]["density"] = json!({"kind":"collinear","alpha":alpha,"beta":beta});
    let b = run(&spec(&v)).cell.unwrap().bader.unwrap();
    let c = b.convergence.unwrap();
    assert_eq!(c.stop, Stop::Converged);
    near(c.expected_electrons, 1.5625);
    near(c.expected_spin.unwrap(), 0.9375);
    for h in c.history {
        near(h.spin_range.unwrap(), 0.);
        for s in h.samples {
            near(s.spin_difference.unwrap(), 0.);
            near(s.spin_partition_difference.unwrap(), 0.);
            for x in s.spins.unwrap() {
                near(x.unwrap(), 0.46875);
            }
        }
    }
}

#[test]
fn unresolved_round_limit_survives_matching_sqlite_replay_and_audit() {
    let mut v = request();
    v["cell"]["bader"]["association_radius"] = json!(0.01);
    let s = spec(&v);
    let ctx = context(&s);
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    let c = first
        .cell
        .as_ref()
        .unwrap()
        .bader
        .as_ref()
        .unwrap()
        .convergence
        .as_ref()
        .unwrap();
    assert_eq!(c.stop, Stop::RoundLimit);
    assert_eq!(c.history.len(), 2);
    assert!(
        c.history
            .iter()
            .all(|h| !h.passed && h.charge_range.is_none())
    );
    assert!(
        first
            .warnings
            .iter()
            .any(|w| w.code == "PERIODIC_DENSITY_GRID_UNCONVERGED")
    );
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(snapshot(&hit), snapshot(&first));
    let checked = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(
        checked.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Matched
    );
    assert_eq!(snapshot(&checked), snapshot(&first));
    assert!(
        qemicore_common::report::markdown::render(&checked)
            .unwrap()
            .contains("not converged: round limit")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn coordinate_domain_exhaustion_retains_complete_history_not_a_false_success() {
    let mut v = request();
    v["mol"]["geom"] = json!(format!(
        "constant\n{}\n32 0 0\n0 32 0\n0 0 32\nH\n1\nDirect\n0 0 0\n",
        Length::bohr(1.).as_angstrom()
    ));
    v["cell"]["charges_e"] = json!([1.]);
    let b = &mut v["cell"]["bader"];
    b["cutoff"] = json!(0.);
    b["modes"] = json!([[0, 0, 0]]);
    b["density"] = json!({"kind":"total","matrix":[[1.,0.]]});
    b["origin"] = json!([2_f64.powi(52), 0., 0.]);
    b["counts"] = json!([2, 2, 2]);
    b["association_radius"] = json!(1000.);
    b["convergence"]["max_rounds"] = json!(8);
    b["convergence"]["consecutive_rounds"] = json!(8);
    let r = run(&spec(&v));
    let c = r.cell.unwrap().bader.unwrap().convergence.unwrap();
    assert!(matches!(c.stop, Stop::GridLimit(_)));
    assert_eq!(c.history.len(), 3);
    let mut first_bad = v;
    first_bad["cell"]["bader"]["counts"] = json!([32, 2, 2]);
    assert!(plan(&spec(&first_bad), u64::MAX).is_err());
}

#[test]
fn invalid_controls_are_refused_before_execution() {
    for (field, bad) in [
        ("population_tolerance", json!(0.)),
        ("count_tolerance", json!(-1.)),
        ("volume_tolerance_bohr3", json!(0.)),
        ("max_rounds", json!(0)),
        ("max_rounds", json!(9)),
        ("consecutive_rounds", json!(0)),
        ("consecutive_rounds", json!(3)),
    ] {
        let mut v = request();
        v["cell"]["bader"]["convergence"][field] = bad;
        assert!(plan(&spec(&v), u64::MAX).is_err(), "{field}");
    }
}

#[test]
fn negative_sampled_density_does_not_publish_partial_history() {
    let mut v = request();
    // Positive total trace does not imply a nonnegative sampled density.
    v["cell"]["bader"]["density"]["matrix"][0] = json!([-0.5, 0.]);
    let s = spec(&v);
    let ctx = context(&s);
    let mut probe = Probe(std::cell::Cell::new(None));
    let result = execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert!(result.error.is_some());
    assert!(result.cell.is_none_or(|c| c.bader.is_none()));
    assert!(probe.0.get().is_some());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_schedule_admission_cancellation_and_bounded_lookup_release_owners() {
    let s = spec(&request());
    let ctx = context(&s);
    let required = ctx.memory().limit();
    let mut probe = Probe(std::cell::Cell::new(None));
    execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
    assert!(probe.0.get().unwrap() <= 64 << 20);
    for occupied in [false, true] {
        let short = Ctx::new().with_memory_limit(required - u64::from(!occupied));
        let held = occupied.then(|| short.reserve_memory(1).unwrap());
        probe.0.set(None);
        assert_eq!(
            execute_cached(&short, &s, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert!(probe.0.get().is_none());
        drop(held);
        assert_eq!(short.memory().used(), 0);
    }
    for stage in [
        "entry",
        "periodic_convergence_sample",
        "periodic_convergence_round",
        "periodic_convergence_publish",
        "periodic_bader_publish",
    ] {
        let ctx = context(&s);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        probe.0.set(None);
        match execute_cached(&live, &s, Some(&mut probe)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
            Ok(r) => {
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.cell.is_none_or(|c| c.bader.is_none()));
            }
        }
        assert!(probe.0.get().is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nested_history_stop_and_signed_zero_cache_corruption_remain_auditable() {
    let s = spec(&request());
    let ctx = context(&s);
    let fresh = run(&s);
    let key = CacheKey::of(&s).unwrap();
    for (pointer, replacement) in [
        (
            "/cell/bader/convergence/history/0/samples/0/charges/0",
            json!(0.),
        ),
        (
            "/cell/bader/convergence/history/0/samples/0/phase_mask",
            json!(0),
        ),
        (
            "/cell/bader/convergence/history/0/samples/0/unassigned_electrons",
            json!(-0.),
        ),
        ("/cell/bader/convergence/history/0/passed", json!(false)),
        ("/cell/bader/convergence/stop/status", json!("round_limit")),
        ("/cell/bader/convergence/expected_electrons", json!(2.)),
        ("/cell/bader/convergence", Value::Null),
    ] {
        let mut v = serde_json::to_value(&fresh).unwrap();
        *v.pointer_mut(pointer).unwrap() = replacement;
        let corrupt: CalcResult = serde_json::from_value(v).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let r = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(r.status, Status::Fail, "{pointer}");
        assert_eq!(r.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(
            snapshot(&store.lookup(&key).unwrap().unwrap()),
            snapshot(&corrupt)
        );
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(snapshot(&repaired), snapshot(&fresh));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_convergence_results_are_worker_identical() {
    let s = spec(&request());
    let mut expected = None;
    for workers in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| snapshot(&run(&s)));
        if let Some(previous) = &expected {
            assert_eq!(&value, previous);
        } else {
            expected = Some(value);
        }
    }
    eprintln!(
        "periodic convergence workflow witness: {}",
        qemicore_common::hash::content_hash(&expected, "test-periodic-convergence-workflow/1")
            .unwrap()
    );
}

#[test]
fn omitted_controls_keep_published_fixed_grid_and_ewald_identity_and_quotes() {
    for (text, id, required) in [
        (
            include_str!("../../../../doc/examples/periodic-density.toml"),
            "a9cc76f0",
            544_701_824,
        ),
        (
            include_str!("../../../../doc/examples/automatic-symmetry.toml"),
            "0bbb2931",
            100_033_024,
        ),
    ] {
        let s = JobSpec::from_toml(text).unwrap();
        let p = plan(&s, u64::MAX).unwrap();
        assert_eq!(p.run_id, id);
        assert_eq!(p.memory.required_bytes, required);
    }
}
