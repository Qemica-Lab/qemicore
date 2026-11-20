//! Native CPKS Raman: independent fields, diagnostics and resource guards.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, RamanBlock, Status},
    },
};
use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
use serde_json::json;

fn job(open: bool, functional: &str, fock: &str) -> JobSpec {
    JobSpec::from_json(&json!({
        "mol":{"geom":"H 0 0 0\nH 0.2 0.3 0.65","charge":i32::from(open),"mult":if open {2} else {1}},
        "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G","functional":functional},
        "task":{"prop":"frequencies"},
        "engine":{"raman_step":0.005,"fock":fock,"grid":{"radial":35,"angular_degree":17,"prune":true},"convergence":1e-11,"max_iterations":200,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = qemicore_workflow::execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn raman(result: &CalcResult) -> &RamanBlock {
    result.freq.as_ref().unwrap().raman.as_ref().unwrap()
}

fn check_raw_derivative(result: &CalcResult) {
    let block = raman(result);
    let raw = block.kohn_sham.as_ref().unwrap();
    let modes = result.freq.as_ref().unwrap().normal_modes.as_ref().unwrap();
    let mass = modes.modes[0].reduced_mass_u * qemicore_common::units::ELECTRON_MASSES_PER_U;
    let derivative = block.polarizability_derivatives_au[0].unwrap();
    for (i, row) in derivative.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let plus = 0.5 * (raw[0].raw_au[i][j] + raw[0].raw_au[j][i]);
            let minus = 0.5 * (raw[1].raw_au[i][j] + raw[1].raw_au[j][i]);
            let expected = (plus - minus) / (2.0 * block.step_bohr) / mass.sqrt();
            assert!((expected - value).abs() < 1e-12 * (1.0 + value.abs()));
        }
    }
    let mut asymmetry = 0.0_f64;
    for ks in raw {
        for i in 0..3 {
            for j in 0..3 {
                asymmetry = asymmetry.max((ks.raw_au[i][j] - ks.raw_au[j][i]).abs());
            }
        }
    }
    assert_eq!(
        asymmetry.to_bits(),
        block.max_response_asymmetry_au.to_bits()
    );
}

// Fixed before comparisons: absolute 1e-4 + relative 5e-3 in a0²/sqrt(me).
// This is a two-difference numerical-route check, not calibrated activity UQ.
fn compare(a: &RamanBlock, b: &RamanBlock) {
    assert_eq!(
        a.polarizability_derivatives_au.len(),
        b.polarizability_derivatives_au.len()
    );
    for (left, right) in a
        .polarizability_derivatives_au
        .iter()
        .zip(&b.polarizability_derivatives_au)
    {
        let left = left.unwrap();
        let right = right.unwrap();
        for (x, y) in left.iter().flatten().zip(right.iter().flatten()) {
            assert!(
                (x - y).abs() <= 1e-4 + 5e-3 * x.abs(),
                "derivative {x} != {y}"
            );
        }
    }
}

#[test]
fn cpks_raman_matches_independent_fields_and_representations() {
    for open in [false, true] {
        for (functional, fock) in [
            ("SVWN", "dense"),
            ("PBE", "dense"),
            ("PBE0", "dense"),
            ("B3LYP", "dense"),
            ("PBE0", "direct"),
            ("PBE0", "df"),
        ] {
            let spec = job(open, functional, fock);
            let result = run(&Ctx::new(), &spec);
            let block = raman(&result);
            check_raw_derivative(&result);
            assert_eq!(
                block.response,
                if open {
                    "static-uks-cpks"
                } else {
                    "static-rks-cpks"
                }
            );
            assert!(block.field_au.is_none());
            assert_eq!(block.scf_evaluations, Some(2));
            assert_eq!(block.polarizability_evaluations, 2);
            assert!(block.activities_angstrom4_u[0].is_some_and(|v| v > 0.0));
            let raw = block.kohn_sham.as_ref().unwrap();
            assert_eq!(raw.len(), 2);
            for response in raw {
                assert_eq!(response.algorithm, "native-cpks-gmres-fixed-screen-v2");
                assert_eq!(response.reference, if open { "UKS" } else { "RKS" });
                assert!(
                    response.relative_residual.is_finite() && response.relative_residual <= 1e-9
                );
            }
            for field in [2e-5, 1e-5] {
                let mut finite = spec.clone();
                finite.engine.raman_field = Some(field);
                let other = run(&Ctx::new(), &finite);
                assert!(raman(&other).kohn_sham.is_none());
                assert_eq!(raman(&other).scf_evaluations, Some(12));
                compare(block, raman(&other));
                assert_ne!(result.run.id, other.run.id);
                assert_eq!(
                    result.freq.as_ref().unwrap().wavenumbers,
                    other.freq.as_ref().unwrap().wavenumbers
                );
            }
            let roundtrip: CalcResult =
                serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
            assert_eq!(result.freq, roundtrip.freq);
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(report.contains("nuclear mode derivatives remain central differences"));
        }
    }
}

#[test]
fn cpks_raman_step_isotopes_and_thread_bits() {
    for open in [false, true] {
        let spec = job(open, "PBE0", "dense");
        let result = run(&Ctx::new(), &spec);
        let baseline = raman(&result);
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let other = pool.install(|| run(&Ctx::new(), &spec));
            assert_eq!(
                serde_json::to_vec(raman(&other)).unwrap(),
                serde_json::to_vec(baseline).unwrap()
            );
        }
        let mut half_step = spec.clone();
        half_step.engine.raman_step = Some(0.0025);
        compare(baseline, raman(&run(&Ctx::new(), &half_step)));
        let masses = &result
            .freq
            .as_ref()
            .unwrap()
            .normal_modes
            .as_ref()
            .unwrap()
            .masses_u;
        let mut heavy_json = serde_json::to_value(&spec).unwrap();
        heavy_json["engine"]["thermo"] =
            json!({"masses_u":masses.iter().map(|m| 4.0*m).collect::<Vec<_>>()});
        let heavy_spec = JobSpec::from_json(&heavy_json.to_string()).unwrap();
        let heavy = run(&Ctx::new(), &heavy_spec);
        let activity = baseline.activities_angstrom4_u[0].unwrap();
        assert!(
            (raman(&heavy).activities_angstrom4_u[0].unwrap() * 4.0 - activity).abs()
                < 1e-7 * activity
        );
    }
}

#[test]
fn cpks_raman_planning_cache_and_cancellation() {
    let spec = job(false, "PBE0", "direct");
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    let bytes = plan.memory.required_bytes;
    assert!(bytes > 1 << 20);
    let result = run(&Ctx::new().with_memory_limit(bytes), &spec);
    assert_eq!(result.run.id, plan.run_id);
    let low = Ctx::new().with_memory_limit(bytes - 1);
    let refused = qemicore_workflow::execute(&low, &spec).unwrap();
    assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(refused.freq.is_none());
    assert_eq!(low.memory().used(), 0);
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    store.record(&key, &result, None).unwrap();
    // Cache compatibility includes the recorded memory ceiling; keep it fixed
    // so these checks exercise spectral freshness rather than envelope misses.
    let cache_ctx = Ctx::new().with_memory_limit(bytes);
    assert!(
        execute_cached(&cache_ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for old in [true, false] {
        let mut stale = result.clone();
        let block = stale.freq.as_mut().unwrap().raman.as_mut().unwrap();
        if old {
            block.kohn_sham = None;
        } else {
            block.kohn_sham.as_mut().unwrap()[0].algorithm = "native-cpks-gmres-v1".into();
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&cache_ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(raman(&fresh), raman(&result));
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&cancelled, &spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        execute_cached(&low, &spec, Some(&mut store)),
        Err(QError::MemoryExceeded { .. })
    ));
    let mut atom = spec;
    atom.mol.geom = "He 0 0 0".into();
    let result = run(&Ctx::new(), &atom);
    assert_eq!(raman(&result).scf_evaluations, Some(0));
    assert!(raman(&result).kohn_sham.as_ref().unwrap().is_empty());
}

#[test]
fn cpks_raman_mixtures_identity_and_capability_boundaries() {
    let spec = job(false, "PBE0", "dense");
    let result = run(&Ctx::new(), &spec);
    let mut mixed = serde_json::to_value(&spec).unwrap();
    mixed["method"]["functional"] = json!("");
    mixed["method"]["xc"] =
        json!({"label":"native-PBE0-mixture","exact":0.25,"terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]});
    let mixed = JobSpec::from_json(&mixed.to_string()).unwrap();
    let other = run(&Ctx::new(), &mixed);
    compare(raman(&result), raman(&other));
    assert_ne!(result.run.id, other.run.id);
    let canonical = qemicore_workflow::settings::resolve(&mixed).unwrap();
    assert_eq!(
        canonical.spec.content_hash().unwrap(),
        qemicore_workflow::settings::resolve(&canonical.spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap()
    );
    for method in ["ROHF", "MP2", "X2C-RKS"] {
        let mut invalid = spec.clone();
        invalid.method.method = method.into();
        assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    }
    let mut target = spec.clone();
    target.task.target = Some("1 kcal/mol".into());
    assert!(qemicore_workflow::settings::resolve(&target).is_err());
    let mut fine = spec;
    fine.engine.grid.as_mut().unwrap().radial = Some(70);
    assert!(
        qemicore_workflow::plan(&fine, u64::MAX)
            .unwrap()
            .memory
            .required_bytes
            > qemicore_workflow::plan(&mixed, u64::MAX)
                .unwrap()
                .memory
                .required_bytes
    );
    let capabilities = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        capabilities["raman"]["ks_relative_residual_tolerance"],
        1e-9
    );
    assert_eq!(
        capabilities["raman"]["ks_algorithm"],
        "native-cpks-gmres-fixed-screen-v2"
    );
}
