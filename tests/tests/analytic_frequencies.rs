//! Standalone analytic-frequency workflow: native reference, identity and cache.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::resolve,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

#[path = "analytic_frequencies/restricted_open.rs"]
mod restricted_open;

#[path = "analytic_frequencies/ks.rs"]
mod ks;

fn job(geom: &str, charge: i32) -> JobSpec {
    JobSpec::from_json(&json!({"mol":{"geom":geom,"charge":charge,"mult":1},"method":{"method":"HF","basis":"STO-3G"},"task":{"prop":"frequencies"},"engine":{"hessian_response":"analytic","ir_response":"analytic"}}).to_string()).unwrap()
}
fn ion() -> JobSpec {
    job("He 0 0 0\nH 0.8 0.1 -0.05", 1)
}
fn radical() -> JobSpec {
    let mut spec = job("Li 0 0 0\nH 1.58 0.08 -0.04", 1);
    spec.mol.mult = 2;
    spec
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.freq.is_none());
    assert!(result.freq_analytic.is_some());
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn opt_in_identity_fixed_controls_and_domain_refusals() {
    let spec = ion();
    let canonical = resolve(&spec).unwrap();
    let id = canonical.spec.content_hash().unwrap();
    assert_eq!(
        resolve(&canonical.spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap(),
        id
    );
    assert_eq!(canonical.spec.engine.convergence, Some(1e-11));
    assert_eq!(canonical.spec.engine.max_iterations, Some(200));
    assert_eq!(canonical.spec.engine.guess.as_deref(), Some("core"));
    assert!(canonical.spec.engine.hessian_step.is_none());
    assert!(canonical.spec.task.step.is_none());
    let mut legacy = spec.clone();
    legacy.engine.hessian_response = None;
    let old = resolve(&legacy).unwrap().spec;
    assert_ne!(old.content_hash().unwrap(), id);
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]
            .get("hessian_response")
            .is_none()
    );
    legacy.engine.hessian_response = Some("finite-difference".into());
    assert_eq!(
        resolve(&legacy).unwrap().spec.content_hash().unwrap(),
        old.content_hash().unwrap()
    );
    for case in 0..14 {
        let mut bad = spec.clone();
        match case {
            0 => bad.engine.hessian_response = Some("unknown".into()),
            1 => bad.task.prop = "energy".into(),
            2 => bad.engine.hessian_step = Some(0.001),
            3 => bad.task.step = Some(0.001),
            4 => bad.engine.convergence = Some(1e-8),
            5 => bad.engine.max_iterations = Some(100),
            6 => bad.engine.guess = Some("sad".into()),
            7 => bad.engine.linear_dependency_threshold = Some(0.99),
            8 => bad.engine.fock = Some("direct".into()),
            9 => bad.method.method = "MP2".into(),
            10 => {
                bad.method.method = "ROHF".into();
                bad.method.functional = "PBE".into();
            }
            // X2C-RHF was the unsupported family here until it gained its own
            // analytic frequency jobs on 2026-10-10; coupled cluster has none.
            11 => bad.method.method = "CCSD".into(),
            12 => {
                bad.method.method = "RHF".into();
                bad.mol.mult = 3;
            }
            _ => bad.task.target = Some("1 kcal/mol".into()),
        }
        assert!(
            qemicore_workflow::plan(&bad, u64::MAX).is_err(),
            "case {case}"
        );
    }
    let mut broad = job("O 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586", 0);
    broad.method.basis = "aug-cc-pVDZ".into();
    assert!(qemicore_workflow::plan(&broad, u64::MAX).is_err());
    let capabilities = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(capabilities["analytic_frequencies"]["max_aos"], 32);
    assert_eq!(capabilities["raman"]["analytic_hessian"], true);
    assert!(
        capabilities["raman"]["analytic_hessian_domain"]
            .as_str()
            .unwrap()
            .contains("RHF")
    );
}

#[test]
fn native_reference_matches_energy_hessian_and_two_numerical_frequency_steps() {
    for spec in vec![
        ion(),
        job("O 0 0 0\nH 0.758 0 0.586\nH -0.748 0.03 0.576", 0),
    ]
    .into_boxed_slice()
    {
        let analytic = run(&Ctx::new(), &spec);
        let a = analytic.freq_analytic.as_ref().unwrap();
        let format = qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap();
        let mol = qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
            .unwrap();
        let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let reference =
            qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &mol, &basis).unwrap();
        let hessian = reference.hessian().unwrap();
        assert_eq!(
            analytic.energy.total.to_bits(),
            reference.state().energy_total.to_bits()
        );
        assert_eq!(
            a.reference_energy_hartree.to_bits(),
            analytic.energy.total.to_bits()
        );
        assert_eq!(a.gradient_hartree_per_bohr, hessian.gradient);
        for (i, row) in a.hessian_hartree_per_bohr2.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(v.to_bits(), hessian.matrix.get(i, j).to_bits());
            }
        }
        assert_eq!(a.scf_evaluations, 1);
        assert_eq!(a.response_evaluations, 3 * mol.len());
        for step in [0.0002, 0.0001] {
            let mut fd = resolve(&spec).unwrap().spec;
            fd.engine.hessian_response = None;
            fd.engine.hessian_step = Some(step);
            fd.engine.ir_response = None;
            let numerical = execute(&Ctx::new(), &fd).unwrap();
            assert_ne!(numerical.status, Status::Fail, "{:?}", numerical.error);
            assert!(numerical.freq_analytic.is_none());
            for (&a, &b) in a
                .wavenumbers
                .iter()
                .zip(&numerical.freq.unwrap().wavenumbers)
            {
                // Predeclared frequency consistency gate, not physical accuracy.
                assert!((a - b).abs() < 0.1, "{a} versus {b}, step {step}");
            }
        }
        let value = serde_json::to_value(&analytic).unwrap();
        assert!(value.get("freq").is_none());
        assert!(value["freq_analytic"].get("step").is_none());
        let roundtrip: CalcResult = serde_json::from_value(value).unwrap();
        assert_eq!(roundtrip.freq_analytic, analytic.freq_analytic);
        let report = qemicore_common::report::markdown::render(&analytic).unwrap();
        assert!(report.contains("No Hessian displacement"));
        assert!(report.contains("no additional SCF"));
    }
}

#[test]
fn unrestricted_reference_matches_native_hessian_and_two_frequency_steps() {
    let mut water = job("O 0 0 0\nH 0.758 0 0.586\nH -0.748 0.03 0.576", 1);
    water.mol.mult = 2;
    let mut one = job("H 0 0 0\nH 1.0 0.1 0", 1);
    one.mol.mult = 2;
    for mut spec in vec![radical(), water, one].into_boxed_slice() {
        let alias_spec = resolve(&spec).unwrap().spec;
        assert!(alias_spec.task.step.is_none());
        assert!(alias_spec.engine.hessian_step.is_none());
        assert_eq!(resolve(&alias_spec).unwrap().spec, alias_spec);
        let alias = run(&Ctx::new(), &spec);
        spec.method.method = "UHF".into();
        let analytic = run(&Ctx::new(), &spec);
        // HF dispatches identical UHF science; explicit method spelling keeps
        // its existing canonical identity instead of silently changing it.
        assert_eq!(alias.freq_analytic, analytic.freq_analytic);
        let canonical = resolve(&spec).unwrap().spec;
        assert_eq!(
            canonical.content_hash().unwrap(),
            resolve(&canonical).unwrap().spec.content_hash().unwrap()
        );
        let a = analytic.freq_analytic.as_ref().unwrap();
        assert_eq!(a.algorithm, "native-uhf-hyperdual-cphf-frequencies-v1");
        assert_eq!(a.reference, "UHF");
        assert_eq!(a.scf_evaluations, 1);
        assert!(
            qemicore_common::report::markdown::render(&analytic)
                .unwrap()
                .contains("Native analytic UHF Hessian")
        );
        let format = qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap();
        let mol = qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
            .unwrap();
        let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let reference = qemicore_scf::cphf::directional::unrestricted::molecular::Reference::new(
            &ctx, &mol, &basis,
        )
        .unwrap();
        let hessian = reference.hessian().unwrap();
        assert_eq!(
            analytic.energy.total.to_bits(),
            reference.state().energy_total.to_bits()
        );
        assert_eq!(a.gradient_hartree_per_bohr, hessian.gradient);
        for (i, row) in a.hessian_hartree_per_bohr2.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(v.to_bits(), hessian.matrix.get(i, j).to_bits());
            }
        }
        for step in [0.0002, 0.0001] {
            let mut fd = resolve(&spec).unwrap().spec;
            fd.engine.hessian_response = None;
            fd.engine.hessian_step = Some(step);
            fd.engine.ir_response = None;
            let numerical = execute(&Ctx::new(), &fd).unwrap();
            assert_ne!(numerical.status, Status::Fail, "{:?}", numerical.error);
            for (&a, &b) in a
                .wavenumbers
                .iter()
                .zip(&numerical.freq.unwrap().wavenumbers)
            {
                // Same predeclared 0.1 cm^-1 workflow gate as RHF, at both steps.
                assert!((a - b).abs() < 0.1, "{a} versus {b}, step {step}");
            }
        }
        let serialized = serde_json::to_value(&analytic).unwrap();
        assert!(serialized.get("freq").is_none());
        assert!(serialized["freq_analytic"].get("step").is_none());
        let roundtrip: CalcResult = serde_json::from_value(serialized).unwrap();
        assert_eq!(roundtrip.freq_analytic, analytic.freq_analytic);
    }
    let rhf = run(&Ctx::new(), &ion());
    let mut closed = ion();
    closed.method.method = "UHF".into();
    let uhf = run(&Ctx::new(), &closed);
    for (a, b) in rhf
        .freq_analytic
        .unwrap()
        .hessian_hartree_per_bohr2
        .iter()
        .flatten()
        .zip(
            uhf.freq_analytic
                .unwrap()
                .hessian_hartree_per_bohr2
                .iter()
                .flatten(),
        )
    {
        assert!((a - b).abs() < 2e-8);
    }
}

#[test]
fn unrestricted_domain_controls_and_optional_factorization_preserve_reference() {
    check_open_domain(&radical());
}

fn check_open_domain(spec: &JobSpec) {
    let baseline = run(&Ctx::new(), spec);
    // A parent Cholesky diagnostic must use the retained unscreened ERIs,
    // without changing the reference or building a second screened SCF.
    let mut factors = spec.clone();
    factors.engine.cholesky_threshold = Some(1e-8);
    let required = qemicore_workflow::plan(&factors, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let factorized = run(&Ctx::new().with_memory_limit(required), &factors);
    assert_eq!(
        baseline.energy.total.to_bits(),
        factorized.energy.total.to_bits()
    );
    assert_eq!(baseline.freq_analytic, factorized.freq_analytic);
    let mut no_ir = spec.clone();
    no_ir.engine.ir_response = None;
    let without = run(&Ctx::new(), &no_ir).freq_analytic.unwrap();
    let original = baseline.freq_analytic.as_ref().unwrap();
    assert!(without.infrared.is_none());
    assert_eq!(without.scf_evaluations, 1);
    assert_eq!(
        original.hessian_hartree_per_bohr2,
        without.hessian_hartree_per_bohr2
    );
    for case in 0..11 {
        let mut bad = spec.clone();
        match case {
            0 => bad.method.method = "MP2".into(),
            1 => bad.method.method = "RHF".into(),
            2 => {
                bad.method.method = "ROHF".into();
                bad.method.functional = "PBE".into();
            }
            3 => bad.engine.fock = Some("df".into()),
            4 => bad.engine.fock = Some("direct".into()),
            5 => bad.method.basis = "cc-pV[DTQ]Z".into(),
            6 => bad.engine.hessian_step = Some(0.001),
            7 => bad.task.target = Some("1 kcal/mol".into()),
            8 => bad.engine.convergence = Some(1e-8),
            9 => bad.task.prop = "energy".into(),
            _ => bad.mol.charge = 0, // Even electron count cannot be a doublet.
        }
        assert!(
            qemicore_workflow::plan(&bad, u64::MAX).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn unscreened_ir_raman_isotopes_and_atomic_modes() {
    check_spectroscopy(ion());
}

#[test]
fn unrestricted_unscreened_ir_raman_and_isotope_modes() {
    check_spectroscopy(radical());
    let mut atom = job("H 0 0 0", 0);
    atom.mol.mult = 2;
    let freq = run(&Ctx::new(), &atom).freq_analytic.unwrap();
    assert_eq!(freq.reference, "UHF");
    assert!(freq.wavenumbers.is_empty());
    assert_eq!(freq.scf_evaluations, 1);
    assert_eq!(freq.infrared.unwrap().response_evaluations, 0);
}

fn check_spectroscopy(spec: JobSpec) {
    let base = run(&Ctx::new(), &spec);
    let a = base.freq_analytic.as_ref().unwrap();
    for step in [0.001, 0.0005] {
        let mut fd = spec.clone();
        fd.engine.ir_response = None;
        fd.engine.ir_step = Some(step);
        fd.engine.raman_step = Some(step);
        let data = run(&Ctx::new(), &fd);
        let b = data.freq_analytic.unwrap();
        assert_eq!(a.wavenumbers, b.wavenumbers);
        assert_eq!(b.spectroscopy_screening_threshold, Some(0.));
        for (a, b) in a
            .infrared
            .as_ref()
            .unwrap()
            .dipole_derivatives_au
            .iter()
            .flatten()
            .zip(
                b.infrared_finite_difference
                    .as_ref()
                    .unwrap()
                    .dipole_derivatives_au
                    .iter()
                    .flatten(),
            )
        {
            for (&a, &b) in a.iter().zip(b) {
                assert!((a - b).abs() <= 2e-7 + 2e-4 * b.abs());
            }
        }
        let r = b.raman.unwrap();
        assert_eq!(r.scf_evaluations, Some(2));
        fd.engine.raman_field = Some(0.0001);
        let finite = run(&Ctx::new(), &fd).freq_analytic.unwrap().raman.unwrap();
        assert_eq!(finite.scf_evaluations, Some(12));
        for (a, b) in r
            .activities_angstrom4_u
            .iter()
            .flatten()
            .zip(finite.activities_angstrom4_u.iter().flatten())
        {
            assert!((a - b).abs() <= 0.001 + 0.001 * b.abs(), "Raman {a} vs {b}");
        }
    }
    let mut heavy = spec;
    heavy.engine.thermo=Some(serde_json::from_value(json!({"masses_u":a.normal_modes.masses_u.iter().map(|m|4.*m).collect::<Vec<_>>(),"frequency_scale":0.98})).unwrap());
    let heavy = run(&Ctx::new(), &heavy);
    let b = heavy.freq_analytic.as_ref().unwrap();
    assert!(heavy.thermo.is_some());
    assert_eq!(a.hessian_hartree_per_bohr2, b.hessian_hartree_per_bohr2);
    for (&a, &b) in a.wavenumbers.iter().zip(&b.wavenumbers) {
        assert!((a - 2. * b).abs() < 1e-7);
    }
    for (a, b) in a
        .infrared
        .as_ref()
        .unwrap()
        .intensities_km_mol
        .iter()
        .flatten()
        .zip(
            b.infrared
                .as_ref()
                .unwrap()
                .intensities_km_mol
                .iter()
                .flatten(),
        )
    {
        assert!((a - 4. * b).abs() < 1e-8 * a.abs().max(1.));
    }
    let atom = run(&Ctx::new(), &job("He 0 0 0", 0)).freq_analytic.unwrap();
    assert!(atom.wavenumbers.is_empty());
    assert_eq!(atom.scf_evaluations, 1);
    assert_eq!(atom.infrared.unwrap().response_evaluations, 0);
}

#[test]
fn exact_admission_cancellation_shared_scf_and_thread_bits() {
    check_lifecycle(&ion());
}

#[test]
fn unrestricted_exact_admission_cancellation_shared_scf_and_thread_bits() {
    check_lifecycle(&radical());
}

fn check_lifecycle(spec: &JobSpec) {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        count: AtomicUsize,
        watcher: Ctx,
        cancel: bool,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.count.fetch_add(1, Ordering::Relaxed);
            }
            if self.cancel
                && (p.stage.ends_with("analytic-hessian-integrals")
                    || p.stage.ends_with("analytic-uhf-hessian-integrals")
                    || p.stage.ends_with("analytic-rohf-hessian-integrals")
                    || p.stage.ends_with("analytic-ks-hessian-mixed"))
            {
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let required = qemicore_workflow::plan(spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let base = Ctx::new().with_memory_limit(required);
    let sink = Arc::new(Sink {
        count: AtomicUsize::new(0),
        watcher: base.clone(),
        cancel: false,
    });
    let ctx = base.with_progress(sink.clone());
    let a = run(&ctx, spec);
    assert_eq!(
        sink.count.load(Ordering::Relaxed),
        a.diag.iterations as usize
    );
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let b = pool.install(|| run(&Ctx::new().with_memory_limit(required), spec));
        assert_eq!(
            serde_json::to_vec(&a.freq_analytic).unwrap(),
            serde_json::to_vec(&b.freq_analytic).unwrap()
        );
    }
    let low = Ctx::new().with_memory_limit(required - 1);
    let short_sink = Arc::new(Sink {
        count: AtomicUsize::new(0),
        watcher: low.clone(),
        cancel: false,
    });
    let low = low.with_progress(short_sink.clone());
    let refused = execute(&low, spec);
    assert!(
        matches!(refused, Err(QError::MemoryExceeded { .. }))
            || refused.is_ok_and(|r| r.status == Status::Fail)
    );
    assert_eq!(low.memory().used(), 0);
    assert_eq!(short_sink.count.load(Ordering::Relaxed), 0);
    let base = Ctx::new();
    let sink = Arc::new(Sink {
        count: AtomicUsize::new(0),
        watcher: base.clone(),
        cancel: true,
    });
    let ctx = base.with_progress(sink);
    let cancelled = execute(&ctx, spec);
    assert!(
        matches!(cancelled, Err(QError::Cancelled { .. }))
            || cancelled.is_ok_and(|r| r.status == Status::Fail && r.freq_analytic.is_none())
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_rejects_missing_and_tampered_analytic_frequency_metadata() {
    check_cache(&ion());
}

#[test]
fn unrestricted_cache_checks_reference_identity_and_hessian_metadata() {
    check_cache(&radical());
}

fn check_cache(spec: &JobSpec) {
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let a = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    assert_ne!(a.status, Status::Fail, "{:?}", a.error);
    assert!(
        execute_cached(&ctx, spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let key = CacheKey::of(spec).unwrap();
    for case in 0..14 {
        let mut stale = a.clone();
        let f = stale.freq_analytic.as_mut().unwrap();
        match case {
            0 => f.algorithm = "old".into(),
            1 => f.scf_evaluations = 2,
            2 => f.hessian_hartree_per_bohr2[0][1] += 0.1,
            3 => f.normal_modes.masses_u[0] += 1.,
            4 => f.wavenumbers[0] += 1.,
            5 => f.response_residuals[0] = 1.,
            6 => f.infrared.as_mut().unwrap().intensities_km_mol[0] = Some(-1.),
            7 => {
                f.infrared.as_mut().unwrap().modes[0]
                    .as_mut()
                    .unwrap()
                    .dipole_derivative_au[0] += 0.1;
            }
            8 => f.spectroscopy_screening_threshold = Some(1e-12),
            9 => f.reference_energy_hartree += 0.1,
            10 => f.translational_residual += 0.1,
            11 => f.reference = "incorrect-spin-reference".into(),
            12 => f.reference_convention = Some("davidson".into()),
            _ => stale.freq_analytic = None,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.freq_analytic, a.freq_analytic);
    }
    let required = qemicore_workflow::plan(spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    assert!(matches!(
        execute_cached(
            &Ctx::new().with_memory_limit(required - 1),
            spec,
            Some(&mut store)
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&cancelled, spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_audit_compares_analytic_fields_and_spectroscopy_hits_are_reusable() {
    check_audit(&ion());
}

#[test]
fn unrestricted_native_audit_and_spectroscopy_cache_reuse() {
    check_audit(&radical());
}

fn check_audit(spec: &JobSpec) {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    let matched = execute_cached_verified(&ctx, spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(&matched.cache_audit).unwrap()["outcome"],
        "matched"
    );
    let mut changed = original.clone();
    // A finite gradient change is not detectable by cached-Hessian algebra;
    // actual recomputation must include the new top-level scientific field.
    changed
        .freq_analytic
        .as_mut()
        .unwrap()
        .gradient_hartree_per_bohr[0][0] += 1e-5;
    let key = CacheKey::of(spec).unwrap();
    store.record(&key, &changed, None).unwrap();
    let audit = execute_cached_verified(&ctx, spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(
        audit.cache_audit.unwrap().differing_fields,
        ["/freq_analytic"]
    );
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().freq_analytic,
        changed.freq_analytic
    );
    for finite_field in [false, true] {
        let mut spec = spec.clone();
        spec.engine.ir_response = None;
        spec.engine.ir_step = Some(0.001);
        spec.engine.raman_step = Some(0.001);
        spec.engine.raman_field = finite_field.then_some(0.0001);
        let required = qemicore_workflow::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let ctx = Ctx::new().with_memory_limit(required);
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached,
            "spectroscopy cache miss with finite_field={finite_field}"
        );
        let mut bad = fresh.clone();
        bad.freq_analytic
            .as_mut()
            .unwrap()
            .raman
            .as_mut()
            .unwrap()
            .activities_angstrom4_u[0] = Some(-1.);
        store
            .record(&CacheKey::of(&spec).unwrap(), &bad, None)
            .unwrap();
        assert!(
            !execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
