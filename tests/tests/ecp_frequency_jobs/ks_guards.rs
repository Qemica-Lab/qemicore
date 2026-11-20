use super::ks::{atom, job, passed};
use super::*;

#[test]
fn canonical_family_functional_grid_and_shift_are_bound_and_invalid_controls_refused() {
    for restricted in [true, false] {
        let base = atom(restricted);
        let a = canonical_spec(&base).unwrap();
        assert_eq!(a, canonical_spec(&a).unwrap());
        let mut stale = a.clone();
        stale.method.ecp.as_mut().unwrap().convention = "native-paired-valence-ks/1".into();
        assert!(canonical_spec(&stale).is_err());
        let mut alias = base.clone();
        alias.method.method = alias.method.method.to_ascii_lowercase();
        alias.method.functional = "pbe0".into();
        alias.task.prop = "FREQUENCIES".into();
        alias.engine.hessian_response = Some("ANALYTIC".into());
        assert_eq!(a, canonical_spec(&alias).unwrap());
        for change in 0..4 {
            let mut b = base.clone();
            match change {
                0 => b.engine.level_shift = Some(0.2),
                1 => b.engine.grid.as_mut().unwrap().radial = Some(14),
                2 => b.method.functional = "PBE".into(),
                _ => b.method.method = if restricted { "ECP-UKS" } else { "ECP-RKS" }.into(),
            }
            assert_ne!(
                a.content_hash().unwrap(),
                canonical_spec(&b).unwrap().content_hash().unwrap()
            );
        }
        for (field, value) in [
            ("hessian_response", json!("finite-difference")),
            ("convergence", json!(1e-8)),
            ("max_iterations", json!(200)),
            ("linear_dependency_threshold", json!(1e-9)),
            ("ir_response", json!("finite-difference")),
            ("raman_step", json!(0.001)),
            // A temperature now requests thermochemistry; rotor controls stay refused.
            ("thermo", json!({"rotors":[]})),
            ("rohf_convention", json!("roothaan")),
            ("grid", json!({"radial":91})),
            ("level_shift", json!(-0.1)),
        ] {
            let mut v = serde_json::to_value(&base).unwrap();
            v["engine"][field] = value;
            assert!(
                canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
                "{field}"
            );
        }
    }
    let mut fe = job("Fe 0 0 0", 0, 5, false);
    fe.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(vec![56.]),
        ..Default::default()
    });
    assert_eq!(
        plan_with_ctx(&Ctx::new(), &fe).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["frequencies"]["conventions"]["ECP-RKS"],
        "native-paired-rks-frequencies/1"
    );
    assert_eq!(
        caps["ecp"]["frequencies"]["ks"]["actual_functional_grid"],
        true
    );
    assert_eq!(caps["ecp"]["external_runtime"], false);
}

#[test]
fn complete_exact_short_parent_and_hot_cache_admission() {
    for restricted in [true, false] {
        super::guards::check_budgets(&atom(restricted), passed);
    }
}

#[test]
fn one_scf_and_staged_cancellation_never_publish_partial_ks_frequencies() {
    for restricted in [true, false] {
        super::guards::check_cancellation(&atom(restricted), passed);
    }
}

#[test]
fn second_order_grid_plan_is_pre_scf_and_fine_tables_dominate_admission() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    #[derive(Default)]
    struct Events(AtomicUsize);
    impl ProgressSink for Events {
        fn emit(&self, _: &Progress) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let sink = Arc::new(Events::default());
    let ctx = Ctx::new().with_progress(sink.clone());
    let mut spec = job("Na 0 0 0\nCl 2.5 0 0", 0, 1, true);
    let coarse = plan_with_ctx(&ctx, &spec).unwrap();
    spec.engine.grid = Some(serde_json::from_value(json!({"preset":"fine"})).unwrap());
    let fine = plan_with_ctx(&ctx, &spec).unwrap();
    assert!(fine.memory.required_bytes > coarse.memory.required_bytes);
    assert!(
        fine.ecp
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .native_required_bytes
            > coarse
                .ecp
                .as_ref()
                .unwrap()
                .frequencies
                .as_ref()
                .unwrap()
                .native_required_bytes
    );
    let short = plan_with_ctx(&Ctx::new().with_memory_limit(64 << 20), &spec).unwrap();
    assert!(!short.memory.fits);
    assert_eq!(sink.0.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.memory().used(), 0);
}
