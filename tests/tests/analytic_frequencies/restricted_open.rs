//! ROHF job integration of the independently verified shared-orbital Hessian.
use super::*;

fn open() -> JobSpec {
    let mut spec = radical();
    spec.method.method = "ROHF".into();
    spec
}

#[test]
fn restricted_open_reference_and_two_numerical_frequency_steps() {
    let mut water = job("O 0 0 0\nH 0.758 0 0.586\nH -0.748 0.03 0.576", 1);
    water.mol.mult = 2;
    let mut one = job("H 0 0 0\nH 1.0 0.1 0", 1);
    one.mol.mult = 2;
    for mut spec in vec![open(), water, one].into_boxed_slice() {
        spec.method.method = "ROHF".into();
        let canonical = resolve(&spec).unwrap().spec;
        assert_eq!(resolve(&canonical).unwrap().spec, canonical);
        assert!(canonical.task.step.is_none());
        assert!(canonical.engine.hessian_step.is_none());
        let analytic = run(&Ctx::new(), &spec);
        let a = analytic.freq_analytic.as_ref().unwrap();
        assert_eq!(a.reference, "ROHF");
        assert_eq!(a.reference_convention.as_deref(), Some("roothaan"));
        assert_eq!(a.algorithm, "native-rohf-hyperdual-cphf-frequencies-v1");
        let format = qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap();
        let mol = qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
            .unwrap();
        let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let reference =
            qemicore_scf::cphf::directional::restricted_open::molecular::Reference::new(
                &ctx,
                &mol,
                &basis,
                qemicore_scf::rohf::Convention::Roothaan,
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
            let mut fd = canonical.clone();
            fd.engine.hessian_response = None;
            fd.engine.ir_response = None;
            fd.engine.hessian_step = Some(step);
            fd.task.step = Some(step);
            let numerical = execute(&Ctx::new(), &fd).unwrap();
            assert_ne!(numerical.status, Status::Fail, "{:?}", numerical.error);
            let waves = numerical.freq.unwrap().wavenumbers;
            assert_eq!(a.wavenumbers.len(), waves.len());
            for (&a, b) in a.wavenumbers.iter().zip(waves) {
                // Predeclared RHF/UHF workflow gate, including the legacy
                // ROHF gradient's nested energy differences at both steps.
                assert!((a - b).abs() < 0.1, "{a} vs {b} at {step}");
            }
        }
        let value = serde_json::to_value(&analytic).unwrap();
        let roundtrip: CalcResult = serde_json::from_value(value).unwrap();
        assert_eq!(roundtrip.freq_analytic, analytic.freq_analytic);
    }
    let rhf = run(&Ctx::new(), &ion()).freq_analytic.unwrap();
    let mut closed = ion();
    closed.method.method = "ROHF".into();
    let rohf = run(&Ctx::new(), &closed).freq_analytic.unwrap();
    for (a, b) in rhf
        .hessian_hartree_per_bohr2
        .iter()
        .flatten()
        .zip(rohf.hessian_hartree_per_bohr2.iter().flatten())
    {
        assert!((a - b).abs() < 2e-8);
    }
}

#[test]
fn restricted_open_domain_and_factorization() {
    check_open_domain(&open());
    let mut legacy = open();
    legacy.engine.hessian_response = None;
    // Analytic IR can also use numerical ROHF modes without opting into the Hessian.
    assert!(qemicore_workflow::plan(&legacy, u64::MAX).is_ok());
    legacy.engine.ir_response = None;
    // The Hessian is still numerical, but its inner exact ROHF gradients are
    // now analytic. Only an explicit gradient displacement opts out.
    let resolved = resolve(&legacy).unwrap();
    assert!(resolved.spec.task.step.is_none());
    assert!(resolved.hessian_step.is_some());
    assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
    legacy.task.step = Some(1e-4);
    let numerical = resolve(&legacy).unwrap();
    assert_eq!(numerical.spec.task.step, Some(1e-4));
    assert_ne!(
        resolved.spec.content_hash().unwrap(),
        numerical.spec.content_hash().unwrap()
    );
    let mut convention = open();
    convention.engine.rohf_convention = Some("davidson".into());
    assert!(qemicore_workflow::plan(&convention, u64::MAX).is_err());
    let capabilities = qemicore_workflow::capabilities_document().unwrap();
    assert!(
        capabilities["analytic_frequencies"]["references"]
            .as_array()
            .unwrap()
            .contains(&json!("ROHF"))
    );
}

#[test]
fn restricted_open_spectroscopy_isotopes_and_atomic_limit() {
    check_spectroscopy(open());
    let mut atom = job("H 0 0 0", 0);
    atom.mol.mult = 2;
    atom.method.method = "ROHF".into();
    let f = run(&Ctx::new(), &atom).freq_analytic.unwrap();
    assert_eq!(f.reference, "ROHF");
    assert!(f.wavenumbers.is_empty());
    assert_eq!(f.infrared.unwrap().response_evaluations, 0);
}

#[test]
fn restricted_open_admission_cancellation_single_scf_and_thread_bits() {
    check_lifecycle(&open());
}

#[test]
fn restricted_open_cache_metadata_and_missing_convention() {
    check_cache(&open());
    let ctx = Ctx::new();
    let spec = open();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut stale = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    stale.freq_analytic.as_mut().unwrap().reference_convention = None;
    store.record(&key, &stale, None).unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(
        fresh.freq_analytic.unwrap().reference_convention.as_deref(),
        Some("roothaan")
    );
}

#[test]
fn restricted_open_audit_and_spectroscopy_cache_reuse() {
    check_audit(&open());
}
