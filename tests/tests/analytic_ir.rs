//! End-to-end native nuclear-response IR, legacy identity and cache boundaries.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{AnalyticInfraredBlock, CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::resolve,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

#[path = "analytic_ir/restricted_open.rs"]
mod restricted_open;

#[path = "analytic_ir/ks.rs"]
mod ks;

fn job(geom: &str, charge: i32) -> JobSpec {
    JobSpec::from_json(
        &json!({"mol":{"geom":geom,"charge":charge,"mult":1},
            "method":{"method":"HF","basis":"STO-3G"},"task":{"prop":"frequencies"},
            "engine":{"ir_response":"analytic","fock":"dense","convergence":1e-11,
                "max_iterations":200,"stability":{"mode":"off"}}
        })
        .to_string(),
    )
    .unwrap()
}
fn ion() -> JobSpec {
    job("He 0 0 0\nH 0.8 0.1 -0.05", 1)
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn block(result: &CalcResult) -> &AnalyticInfraredBlock {
    result
        .freq
        .as_ref()
        .unwrap()
        .infrared_analytic
        .as_ref()
        .unwrap()
}
fn check(result: &CalcResult) {
    check_reference(result, "RHF");
}
fn check_reference(result: &CalcResult, reference: &str) {
    let ir = block(result);
    let freq = result.freq.as_ref().unwrap();
    assert!(freq.infrared.is_none());
    let count = freq.wavenumbers.iter().filter(|&&w| w > 0.).count();
    assert_eq!(
        ir.algorithm,
        format!(
            "native-{}-nuclear-cphf-ir-v1",
            reference.to_ascii_lowercase()
        )
    );
    assert_eq!(ir.reference, reference);
    assert_eq!(
        ir.reference_convention.as_deref(),
        (reference == "ROHF").then_some("roothaan")
    );
    if matches!(reference, "UHF" | "ROHF") && count > 0 {
        assert!(ir.primary_density_max_difference.unwrap() <= 2e-7);
        assert!(ir.primary_energy_difference_hartree.unwrap() <= 2e-7);
    } else {
        assert!(ir.primary_density_max_difference.is_none());
        assert!(ir.primary_energy_difference_hartree.is_none());
    }
    assert_eq!(ir.screening_threshold.to_bits(), 0);
    assert_eq!(ir.scf_evaluations, usize::from(count > 0));
    assert_eq!(ir.response_evaluations, count);
    assert_eq!(ir.origin_bohr.map(f64::to_bits), [0; 3]);
    assert_eq!(ir.dipole_derivatives_au.len(), freq.wavenumbers.len());
    for (i, &w) in freq.wavenumbers.iter().enumerate() {
        if w <= 0. {
            assert!(ir.modes[i].is_none());
            continue;
        }
        let raw = ir.modes[i].as_ref().unwrap();
        assert!(raw.relative_residual <= ir.response_tolerance);
        assert!(raw.iterations <= 200);
        let mass = freq.normal_modes.as_ref().unwrap().modes[i].reduced_mass_u
            * qemicore_common::units::ELECTRON_MASSES_PER_U;
        for (a, b) in raw
            .dipole_derivative_au
            .into_iter()
            .zip(ir.dipole_derivatives_au[i].unwrap())
        {
            assert!((a / mass.sqrt() - b).abs() < 1e-12);
        }
    }
}

#[test]
fn native_analytic_ir_matches_two_dipole_difference_steps_for_water_and_ion() {
    compare_difference_routes(
        &vec![job("O 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586", 0), ion()].into_boxed_slice(),
        "RHF",
    );
}

fn compare_difference_routes(specs: &[JobSpec], reference: &str) {
    for spec in specs {
        let a = run(&Ctx::new(), spec);
        check_reference(&a, reference);
        let ir = block(&a);
        for step in [0.001, 0.0005] {
            let mut fd = spec.clone();
            fd.engine.ir_response = None;
            fd.engine.ir_step = Some(step);
            let b = run(&Ctx::new(), &fd);
            assert_eq!(
                a.freq.as_ref().unwrap().wavenumbers,
                b.freq.as_ref().unwrap().wavenumbers
            );
            assert_eq!(
                a.freq.as_ref().unwrap().normal_modes,
                b.freq.as_ref().unwrap().normal_modes
            );
            assert_ne!(a.run.id, b.run.id);
            let numerical = b.freq.as_ref().unwrap().infrared.as_ref().unwrap();
            // Predeclared route-consistency gates, not calibrated physical accuracy:
            // derivative 2e-7 + 2e-4*abs(ref), intensity 1e-3 + 5e-4*abs(ref).
            for (a, b) in ir
                .dipole_derivatives_au
                .iter()
                .zip(&numerical.dipole_derivatives_au)
            {
                match (a, b) {
                    (Some(a), Some(b)) => {
                        for (&a, &b) in a.iter().zip(b) {
                            assert!(
                                (a - b).abs() <= 2e-7 + 2e-4 * b.abs(),
                                "dipole derivative {a} vs {b}"
                            );
                        }
                    }
                    (None, None) => (),
                    _ => panic!("band mismatch"),
                }
            }
            for (a, b) in ir
                .intensities_km_mol
                .iter()
                .flatten()
                .zip(numerical.intensities_km_mol.iter().flatten())
            {
                assert!(
                    (a - b).abs() <= 1e-3 + 5e-4 * b.abs(),
                    "intensity {a} vs {b}"
                );
            }
        }
        let value = serde_json::to_value(&a).unwrap();
        assert!(value["freq"].get("infrared").is_none());
        assert!(
            value["freq"]["infrared_analytic"]
                .get("step_bohr")
                .is_none()
        );
        let roundtrip: CalcResult = serde_json::from_value(value).unwrap();
        assert_eq!(roundtrip.freq, a.freq);
        let report = qemicore_common::report::markdown::render(&a).unwrap();
        assert!(report.contains("Native analytic harmonic IR intensities"));
        assert!(report.contains("No dipole finite-difference step"));
        assert!(report.contains("CG recurrence relative residual"));
        if matches!(reference, "UHF" | "ROHF") {
            assert!(report.contains(&format!("Primary {reference} consistency")));
        }
    }
}

#[test]
fn analytic_ir_is_opt_in_canonical_and_refuses_incompatible_references() {
    let analytic = ion();
    let canonical = resolve(&analytic).unwrap();
    let id = canonical.spec.content_hash().unwrap();
    assert_eq!(
        resolve(&canonical.spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap(),
        id
    );
    assert_eq!(
        qemicore_workflow::plan(&analytic, u64::MAX).unwrap().run_id,
        id.short()
    );
    let mut legacy = analytic.clone();
    legacy.engine.ir_response = None;
    let base = resolve(&legacy).unwrap().spec;
    assert_ne!(base.content_hash().unwrap(), id);
    assert!(
        serde_json::to_value(&base).unwrap()["engine"]
            .get("ir_response")
            .is_none()
    );
    legacy.engine.ir_step = Some(0.005);
    let finite = resolve(&legacy).unwrap().spec.content_hash().unwrap();
    legacy.engine.ir_response = Some("finite-difference".into());
    assert_eq!(
        resolve(&legacy).unwrap().spec.content_hash().unwrap(),
        finite
    );
    for case in 0..13 {
        let mut bad = analytic.clone();
        match case {
            0 => bad.engine.ir_response = Some("unknown".into()),
            1 => bad.task.prop = "energy".into(),
            2 => bad.engine.ir_step = Some(0.005),
            3 => {
                bad.method.method = "UHF".into();
                bad.engine.hessian_response = Some("analytic".into());
                bad.engine.hessian_step = Some(0.001);
            }
            4 => {
                bad.method.method = "ROHF".into();
                bad.method.basis = "cc-pV[DT]Z".into();
            }
            5 => bad.method.method = "MP2".into(),
            6 => {
                bad.method.functional = "PBE".into();
                bad.method.method = "ROHF".into();
                bad.engine.hessian_response = Some("analytic".into());
            }
            7 => {
                bad.method.method = "RHF".into();
                bad.mol.mult = 3;
            }
            8 => bad.engine.fock = Some("df".into()),
            9 => bad.engine.fock = Some("direct".into()),
            10 => bad.engine.ir_response = Some("finite-difference".into()),
            11 => bad.method.method = "X2C-RHF".into(),
            _ => bad.task.target = Some("1 kcal/mol".into()),
        }
        assert!(resolve(&bad).is_err(), "case {case}");
    }
    let mut broad = job("O 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586", 0);
    broad.method.basis = "aug-cc-pVDZ".into();
    assert!(qemicore_workflow::plan(&broad, u64::MAX).is_err());
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["infrared"]["analytic"]["algorithm"],
        "native-rhf-nuclear-cphf-ir-v1"
    );
    assert_eq!(caps["infrared"]["analytic"]["max_aos"], 32);
}

#[test]
fn analytic_ir_isotopes_dark_modes_and_atomic_zero_response_cost() {
    let mut spec = ion();
    let a = run(&Ctx::new(), &spec);
    let masses = &a
        .freq
        .as_ref()
        .unwrap()
        .normal_modes
        .as_ref()
        .unwrap()
        .masses_u;
    spec.engine.thermo = Some(
        serde_json::from_value(json!({"masses_u":masses.iter().map(|m|4.*m).collect::<Vec<_>>()}))
            .unwrap(),
    );
    let heavy = run(&Ctx::new(), &spec);
    for (a, b) in block(&a)
        .intensities_km_mol
        .iter()
        .flatten()
        .zip(block(&heavy).intensities_km_mol.iter().flatten())
    {
        assert!((a - 4. * b).abs() < 1e-8 * a.abs().max(1.));
    }
    let dark = run(&Ctx::new(), &job("H 0 0 0\nH 0 0 0.74", 0));
    assert!(block(&dark).intensities_km_mol[0].unwrap() < 1e-8);
    let atom = run(&Ctx::new(), &job("He 0 0 0", 0));
    check(&atom);
    let ir = block(&atom);
    assert_eq!(ir.scf_evaluations, 0);
    assert_eq!(ir.response_evaluations, 0);
    assert!(ir.reference_iterations.is_none() && ir.reference_energy_hartree.is_none());
    assert!(ir.modes.is_empty() && ir.intensities_km_mol.is_empty());
}

#[test]
fn analytic_ir_plan_memory_cancellation_rank_refusal_and_thread_bits() {
    let spec = ion();
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    assert!(plan.memory.required_bytes >= 32 << 20);
    let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let a = run(&exact, &spec);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let b = pool.install(|| {
            run(
                &Ctx::new().with_memory_limit(plan.memory.required_bytes),
                &spec,
            )
        });
        assert_eq!(
            serde_json::to_string(block(&a)).unwrap(),
            serde_json::to_string(block(&b)).unwrap()
        );
    }
    let short = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    let refused = execute(&short, &spec).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert_eq!(refused.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let result = execute(&cancelled, &spec);
    assert!(result.is_err() || result.unwrap().status == Status::Fail);
    assert_eq!(cancelled.memory().used(), 0);
    let mut rank = spec;
    rank.engine.linear_dependency_threshold = Some(0.99);
    let result = execute(&Ctx::new(), &rank).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert!(
        result
            .error
            .as_ref()
            .unwrap()
            .to_string()
            .contains("projected")
    );
}

#[test]
fn analytic_ir_admission_accounts_for_live_parent_storage() {
    for reference in ["RHF", "UHF", "ROHF", "RKS", "UKS"] {
        let mut spec = if matches!(reference, "RHF" | "RKS") {
            ion()
        } else {
            radical()
        };
        spec.method.method = match reference {
            "RKS" => "RHF",
            "UKS" => "UHF",
            other => other,
        }
        .into();
        if matches!(reference, "RKS" | "UKS") {
            spec.method.functional = "PBE0".into();
        }
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let held = ctx.reserve_memory(1).unwrap();
        let refused = execute(&ctx, &spec).unwrap();
        assert_eq!(refused.status, Status::Fail, "{reference}");
        assert_eq!(refused.run.id, plan.run_id);
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(ctx.memory().used(), 1);
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
        let admitted = run(&ctx, &spec);
        if matches!(reference, "RKS" | "UKS") {
            ks::check_ks(&admitted, reference == "UKS");
        } else {
            check_reference(&admitted, reference);
        }
    }
}

#[test]
fn analytic_ir_cache_rejects_missing_stale_and_inconsistent_metadata() {
    let spec = ion();
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let a = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(a.status, Status::Fail, "{:?}", a.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let key = CacheKey::of(&spec).unwrap();
    for case in 0..12 {
        let mut stale = a.clone();
        let freq = stale.freq.as_mut().unwrap();
        let ir = freq.infrared_analytic.as_mut().unwrap();
        match case {
            0 => ir.algorithm = "old".into(),
            1 => ir.response_evaluations += 1,
            2 => ir.scf_evaluations = 2,
            3 => ir.origin_bohr[0] = 0.1,
            4 => ir.dipole_derivatives_au[0].as_mut().unwrap()[0] += 0.1,
            5 => ir.intensities_km_mol[0] = Some(-1.),
            6 => ir.modes[0].as_mut().unwrap().relative_residual = 0.1,
            7 => ir.modes.clear(),
            8 => ir.reference_iterations = None,
            9 => ir.reference_linear_dependency_threshold = 0.5,
            10 => freq.normal_modes.as_mut().unwrap().masses_u[0] += 1.,
            _ => freq.infrared_analytic = None,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "stale case {case}");
        assert_eq!(block(&fresh), block(&a));
    }
    let required = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let low = Ctx::new().with_memory_limit(required - 1);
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
    assert_eq!(ctx.memory().used(), 0);
}

fn radical() -> JobSpec {
    let mut spec = job("Li 0.1 -0.2 0.3\nH 1.16 0.12 1.31", 1);
    spec.mol.mult = 2;
    spec.method.method = "UHF".into();
    spec
}

#[test]
fn unrestricted_analytic_ir_matches_two_steps_for_radicals_and_one_electron() {
    let mut water = job("O 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6", 1);
    water.mol.mult = 2; // HF alias selects UHF.
    let mut hydrogen = job("H 0 0 0\nH 1.0 0.1 0.05", 1);
    hydrogen.mol.mult = 2;
    let cases = vec![radical(), water, hydrogen].into_boxed_slice();
    compare_difference_routes(&cases, "UHF");
}

#[test]
fn unrestricted_ir_admission_identity_thread_bits_and_atomic_zero_cost() {
    check_open_admission(&radical(), "UHF");
}

fn check_open_admission(spec: &JobSpec, reference: &str) {
    let mut ladder = spec.clone();
    ladder.method.basis = "cc-pV[DT]Z".into();
    assert!(resolve(&ladder).is_err());
    let plan = qemicore_workflow::plan(spec, u64::MAX).unwrap();
    let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let a = run(&exact, spec);
    check_reference(&a, reference);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let b = pool.install(|| {
            run(
                &Ctx::new().with_memory_limit(plan.memory.required_bytes),
                spec,
            )
        });
        assert_eq!(block(&a), block(&b));
        assert_eq!(
            a.freq.as_ref().unwrap().normal_modes,
            b.freq.as_ref().unwrap().normal_modes
        );
    }
    let short = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    let refused = execute(&short, spec).unwrap();
    assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let canonical = resolve(spec).unwrap().spec;
    assert_eq!(
        canonical.content_hash().unwrap(),
        resolve(&canonical).unwrap().spec.content_hash().unwrap()
    );
    let mut numerical = spec.clone();
    numerical.engine.ir_response = None;
    numerical.engine.ir_step = Some(0.001);
    assert_ne!(
        resolve(&numerical).unwrap().spec.content_hash().unwrap(),
        canonical.content_hash().unwrap()
    );
    let mut atom = job("H 0 0 0", 0);
    atom.mol.mult = 2;
    atom.method.method = reference.into();
    let atom = run(&Ctx::new(), &atom);
    check_reference(&atom, reference);
    assert_eq!(block(&atom).scf_evaluations, 0);
    assert_eq!(block(&atom).response_evaluations, 0);
    assert!(block(&atom).reference_iterations.is_none());
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["infrared"]["analytic"]["algorithms"][reference],
        format!(
            "native-{}-nuclear-cphf-ir-v1",
            reference.to_ascii_lowercase()
        )
    );
}

#[test]
fn unrestricted_ir_cache_checks_reference_matching_and_live_cancellation() {
    check_open_cache(&radical(), "UHF");
}

fn check_open_cache(spec: &JobSpec, reference: &str) {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, progress: &Progress) {
            if matches!(progress.detail, Detail::Enter)
                && (progress.stage.ends_with("molecular-uhf-dipole")
                    || progress.stage.ends_with("molecular-rohf-dipole"))
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let a = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    check_reference(&a, reference);
    assert!(
        execute_cached(&ctx, spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let key = CacheKey::of(spec).unwrap();
    for case in 0..8 {
        let mut stale = a.clone();
        let ir = stale
            .freq
            .as_mut()
            .unwrap()
            .infrared_analytic
            .as_mut()
            .unwrap();
        match case {
            0 => ir.reference = "RHF".into(),
            1 => ir.algorithm = "native-rhf-nuclear-cphf-ir-v1".into(),
            2 => ir.primary_density_max_difference = None,
            3 => ir.primary_density_max_difference = Some(0.1),
            4 => ir.primary_energy_difference_hartree = None,
            5 => ir.primary_energy_difference_hartree = Some(0.1),
            6 => ir.reference_convention = Some("davidson".into()),
            _ => ir.reference_energy_hartree = Some(a.energy.scf + 0.01),
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(block(&a), block(&fresh));
    }
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Cancel(base)));
    let result = execute(&cancelled, spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_ir_native_cache_audit_detects_consistent_sign_tampering() {
    check_open_audit(&radical());
}

fn check_open_audit(spec: &JobSpec) {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let key = CacheKey::of(spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let a = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    let verified =
        execute_cached_verified(&ctx, spec, &mut store, Verification::default()).unwrap();
    let audit = verified.cache_audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert_eq!(audit.compared_fields, 51);
    let mut stale = a.clone();
    let ir = stale
        .freq
        .as_mut()
        .unwrap()
        .infrared_analytic
        .as_mut()
        .unwrap();
    let raw = &mut ir.modes[0].as_mut().unwrap().dipole_derivative_au;
    for x in raw {
        *x = -*x;
    }
    for x in ir.dipole_derivatives_au[0].as_mut().unwrap() {
        *x = -*x;
    }
    // Norms/intensities and every structural consistency check still agree.
    store.record(&key, &stale, None).unwrap();
    assert!(
        execute_cached(&ctx, spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let verified =
        execute_cached_verified(&ctx, spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        verified.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert!(
        verified
            .cache_audit
            .as_ref()
            .unwrap()
            .differing_fields
            .contains(&"/freq".into())
    );
    assert_eq!(block(&verified), block(&a));
    assert_eq!(block(&store.lookup(&key).unwrap().unwrap()), block(&stale));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_ir_closed_shell_isotope_scaling_and_projected_primary_refusal() {
    check_open_limits("UHF");
}

fn check_open_limits(reference: &str) {
    let restricted = run(&Ctx::new(), &ion());
    let mut spec = ion();
    spec.method.method = reference.into();
    let unrestricted = run(&Ctx::new(), &spec);
    check_reference(&unrestricted, reference);
    for (r, u) in block(&restricted)
        .intensities_km_mol
        .iter()
        .flatten()
        .zip(block(&unrestricted).intensities_km_mol.iter().flatten())
    {
        assert!((r - u).abs() < 2e-6 * r.abs().max(1.));
    }
    let masses = &unrestricted
        .freq
        .as_ref()
        .unwrap()
        .normal_modes
        .as_ref()
        .unwrap()
        .masses_u;
    spec.engine.thermo = Some(
        serde_json::from_value(json!({
            "masses_u": masses.iter().map(|m| 4.*m).collect::<Vec<_>>()
        }))
        .unwrap(),
    );
    let heavy = run(&Ctx::new(), &spec);
    for (a, b) in block(&unrestricted)
        .intensities_km_mol
        .iter()
        .flatten()
        .zip(block(&heavy).intensities_km_mol.iter().flatten())
    {
        assert!((a - 4. * b).abs() < 1e-8 * a.abs().max(1.));
    }
    spec.engine.linear_dependency_threshold = Some(0.99);
    let ctx = Ctx::new();
    let refused = execute(&ctx, &spec).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert!(refused.error.unwrap().to_string().contains("projected"));
    assert_eq!(ctx.memory().used(), 0);
}
