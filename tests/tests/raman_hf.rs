//! Native UHF/ROHF Raman against independent fields and exact HF limits.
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

fn job(method: &str, fock: &str, lithium: bool) -> JobSpec {
    let geom = if lithium {
        "Li 0 0 0\nH 1.13137085 0 1.13137085"
    } else {
        "H 0 0 0\nH 0.2 0.3 0.65"
    };
    JobSpec::from_json(&json!({"mol":{"geom":geom,"charge":1,"mult":2},
        "method":{"method":method,"basis":"6-31G"},"task":{"prop":"frequencies"},
        "engine":{"raman_step":0.005,"fock":fock,"convergence":1e-11,"max_iterations":200,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = qemicore_workflow::execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn block(result: &CalcResult) -> &RamanBlock {
    result.freq.as_ref().unwrap().raman.as_ref().unwrap()
}

// Declared before numerical comparisons, same units/gate as native KS Raman.
// This is route consistency, not a calibrated molecular-activity uncertainty.
fn compare(a: &RamanBlock, b: &RamanBlock) {
    assert_eq!(a.polarizability_derivatives_au.len(), 1);
    let a = a.polarizability_derivatives_au[0].unwrap();
    let b = b.polarizability_derivatives_au[0].unwrap();
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!(
            (x - y).abs() <= 1e-4 + 5e-3 * x.abs(),
            "derivative {x} != {y}"
        );
    }
}

fn check_raw(result: &CalcResult, method: &str) {
    let r = block(result);
    assert_eq!(
        r.response,
        format!("static-{}-cphf", method.to_ascii_lowercase())
    );
    assert_eq!(r.scf_evaluations, Some(2));
    assert_eq!(r.polarizability_evaluations, 2);
    assert!(r.field_au.is_none() && r.kohn_sham.is_none());
    let responses = r.hartree_fock.as_ref().unwrap();
    assert_eq!(responses.len(), 2);
    let mut asymmetry = 0.0_f64;
    for hf in responses {
        assert_eq!(hf.algorithm, "native-open-cphf-cg-v1");
        assert_eq!(hf.reference, method);
        assert_eq!(hf.iterations.len(), 3);
        assert!(hf.iterations.iter().all(|&n| n <= 200));
        assert!(hf.relative_residual.is_finite() && hf.relative_residual <= 1e-9);
        for i in 0..3 {
            for j in 0..3 {
                asymmetry = asymmetry.max((hf.raw_au[i][j] - hf.raw_au[j][i]).abs());
            }
        }
    }
    assert_eq!(asymmetry.to_bits(), r.max_response_asymmetry_au.to_bits());
    let mass = result
        .freq
        .as_ref()
        .unwrap()
        .normal_modes
        .as_ref()
        .unwrap()
        .modes[0]
        .reduced_mass_u
        * qemicore_common::units::ELECTRON_MASSES_PER_U;
    for (i, row) in r.polarizability_derivatives_au[0]
        .unwrap()
        .iter()
        .enumerate()
    {
        for (j, value) in row.iter().enumerate() {
            let sym = |k: usize| 0.5 * (responses[k].raw_au[i][j] + responses[k].raw_au[j][i]);
            let expected = (sym(0) - sym(1)) / (2.0 * r.step_bohr) / mass.sqrt();
            assert!((expected - value).abs() < 1e-12 * (1.0 + value.abs()));
        }
    }
}

#[test]
fn open_hf_raman_matches_native_fields_in_each_representation() {
    for method in ["UHF", "ROHF"] {
        for (fock, lithium) in [
            ("dense", false),
            ("direct", false),
            ("df", false),
            ("dense", true),
        ] {
            let spec = job(method, fock, lithium);
            let result = run(&Ctx::new(), &spec);
            check_raw(&result, method);
            assert!(block(&result).activities_angstrom4_u[0].is_some_and(|a| a > 0.0));
            for field in [2e-5, 1e-5] {
                let mut finite = spec.clone();
                finite.engine.raman_field = Some(field);
                let other = run(&Ctx::new(), &finite);
                compare(block(&result), block(&other));
                assert!(block(&other).hartree_fock.is_none());
                assert_eq!(block(&other).scf_evaluations, Some(12));
                assert_ne!(result.run.id, other.run.id);
                assert_eq!(
                    result.freq.as_ref().unwrap().wavenumbers,
                    other.freq.as_ref().unwrap().wavenumbers
                );
            }
            let roundtrip: CalcResult =
                serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
            assert_eq!(result.freq, roundtrip.freq);
            assert!(
                qemicore_common::report::markdown::render(&result)
                    .unwrap()
                    .contains("CG recurrence relative residual")
            );
        }
    }
}

#[test]
fn open_hf_raman_closed_shell_limit_and_hf_auto_alias() {
    let mut restricted = job("RHF", "dense", false);
    restricted.mol.charge = 0;
    restricted.mol.mult = 1;
    let result = run(&Ctx::new(), &restricted);
    assert!(block(&result).hartree_fock.is_none());
    assert!(block(&result).scf_evaluations.is_none());
    for method in ["UHF", "ROHF"] {
        let mut open = restricted.clone();
        open.method.method = method.into();
        let other = run(&Ctx::new(), &open);
        // A normal mode has arbitrary global phase. Equal-magnitude entries
        // can exchange the canonical phase pivot under tiny RHF/ROHF rounding.
        // Align using the independently reported modes, not tensor magnitudes.
        let modes = |r: &CalcResult| {
            r.freq
                .as_ref()
                .unwrap()
                .normal_modes
                .as_ref()
                .unwrap()
                .modes[0]
                .displacements
                .clone()
        };
        let reference_mode = modes(&result);
        let other_mode = modes(&other);
        let overlap: f64 = reference_mode
            .iter()
            .flatten()
            .zip(other_mode.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        assert!((overlap.abs() - 1.0).abs() < 1e-8, "mode overlap {overlap}");
        let a = block(&result).polarizability_derivatives_au[0].unwrap();
        let b = block(&other).polarizability_derivatives_au[0].unwrap();
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!(
                (x - overlap.signum() * y).abs() < 1e-7,
                "closed-shell limit {x} != {y} with mode overlap {overlap}"
            );
        }
    }
    let auto = job("HF", "dense", false);
    let explicit = job("UHF", "dense", false);
    assert_eq!(
        block(&run(&Ctx::new(), &auto)),
        block(&run(&Ctx::new(), &explicit))
    );
}

#[test]
fn open_hf_raman_steps_isotopes_rigid_motion_and_threads() {
    for method in ["UHF", "ROHF"] {
        let spec = job(method, "dense", false);
        let result = run(&Ctx::new(), &spec);
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let other = pool.install(|| run(&Ctx::new(), &spec));
            assert_eq!(
                serde_json::to_vec(block(&result)).unwrap(),
                serde_json::to_vec(block(&other)).unwrap()
            );
        }
        let mut half = spec.clone();
        half.engine.raman_step = Some(0.0025);
        compare(block(&result), block(&run(&Ctx::new(), &half)));
        let masses = &result
            .freq
            .as_ref()
            .unwrap()
            .normal_modes
            .as_ref()
            .unwrap()
            .masses_u;
        let mut heavy = serde_json::to_value(&spec).unwrap();
        heavy["engine"]["thermo"] =
            json!({"masses_u":masses.iter().map(|m| m*4.0).collect::<Vec<_>>()});
        let heavy = run(
            &Ctx::new(),
            &JobSpec::from_json(&heavy.to_string()).unwrap(),
        );
        let activity = block(&result).activities_angstrom4_u[0].unwrap();
        assert!(
            (4.0 * block(&heavy).activities_angstrom4_u[0].unwrap() - activity).abs()
                < 1e-7 * activity
        );
        let mut moved = spec;
        moved.mol.geom = "H 1 -2 3\nH 0.7 -1.8 3.65".into();
        let moved = run(&Ctx::new(), &moved);
        assert!(
            (block(&moved).activities_angstrom4_u[0].unwrap() - activity).abs() < 1e-6 * activity
        );
    }
}

#[test]
fn open_hf_raman_memory_cache_atomic_cost_and_refusals() {
    for method in ["UHF", "ROHF"] {
        let spec = job(method, "direct", false);
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        let result = run(&Ctx::new().with_memory_limit(bytes), &spec);
        assert_eq!(result.run.id, plan.run_id);
        let low = Ctx::new().with_memory_limit(bytes - 1);
        let failed = qemicore_workflow::execute(&low, &spec).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.freq.is_none());
        assert_eq!(low.memory().used(), 0);
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        store.record(&key, &result, None).unwrap();
        // Hold the memory ceiling fixed to test spectral freshness, not a
        // deliberate reproducibility-envelope cache miss.
        let cache_ctx = Ctx::new().with_memory_limit(bytes);
        assert!(
            execute_cached(&cache_ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for old in [true, false] {
            let mut stale = result.clone();
            let r = stale.freq.as_mut().unwrap().raman.as_mut().unwrap();
            if old {
                r.hartree_fock = None;
            } else {
                r.hartree_fock.as_mut().unwrap()[0].algorithm = "old".into();
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&cache_ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(block(&fresh), block(&result));
        }
        assert!(matches!(
            execute_cached(&low, &spec, Some(&mut store)),
            Err(QError::MemoryExceeded { .. })
        ));
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert!(matches!(
            execute_cached(&cancelled, &spec, Some(&mut store)),
            Err(QError::Cancelled { .. })
        ));
        let mut atom = spec.clone();
        atom.mol.geom = "H 0 0 0".into();
        atom.mol.charge = 0;
        let atom = run(&Ctx::new(), &atom);
        assert_eq!(block(&atom).scf_evaluations, Some(0));
        assert!(block(&atom).hartree_fock.as_ref().unwrap().is_empty());
        let mut target = spec;
        target.task.target = Some("1 kcal/mol".into());
        assert!(qemicore_workflow::settings::resolve(&target).is_err());
    }
}
