use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn canonical_frequency_controls_are_fixed_and_model_specific() {
    let a = canonical_spec(&atom()).unwrap();
    assert_eq!(a.engine.hessian_response.as_deref(), Some("analytic"));
    assert_eq!(
        a.engine.linear_dependency_threshold.unwrap().to_bits(),
        1e-10_f64.to_bits()
    );
    assert_eq!(
        a.method.ecp.as_ref().unwrap().convention,
        "native-paired-uhf-frequencies/1"
    );
    assert_eq!(a, canonical_spec(&a).unwrap());
    let mut b = atom();
    b.method.method = "ecp-uhf".into();
    b.task.prop = "FREQUENCIES".into();
    b.engine.hessian_response = Some("ANALYTIC".into());
    b.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec::default());
    assert_eq!(a, canonical_spec(&b).unwrap());
    b.task.prop = "energy".into();
    b.engine.hessian_response = None;
    b.engine.thermo = None;
    let energy = canonical_spec(&b).unwrap();
    assert_ne!(a.content_hash().unwrap(), energy.content_hash().unwrap());
    assert_eq!(
        energy.method.ecp.as_ref().unwrap().convention,
        "native-paired-hf/1"
    );
}

#[test]
fn unsupported_spin_numerical_spectroscopy_and_thermo_requests_fail_closed() {
    for (section, field, value) in [
        ("method", "method", json!("ECP-RKS")),
        ("method", "method", json!("ECP-UKS")),
        ("method", "functional", json!("PBE")),
        ("engine", "hessian_response", json!("finite-difference")),
        ("engine", "hessian_step", json!(0.001)),
        ("task", "step", json!(0.001)),
        ("engine", "ir_response", json!("finite-difference")),
        ("engine", "raman_step", json!(0.001)),
        ("engine", "convergence", json!(1e-8)),
        ("engine", "max_iterations", json!(255)),
        ("engine", "linear_dependency_threshold", json!(1e-7)),
        ("engine", "diis_space", json!(7)),
        ("engine", "fock", json!("direct")),
        // A temperature now requests thermochemistry; rotor controls stay refused.
        ("engine", "thermo", json!({"rotors":[]})),
        ("engine", "thermo", json!({"masses_u":[]})),
        ("engine", "thermo", json!({"masses_u":[0.]})),
        ("engine", "thermo", json!({"masses_u":[1.,1.,1.,1.,1.]})),
    ] {
        let mut v = serde_json::to_value(atom()).unwrap();
        v[section][field] = value;
        let spec: JobSpec = serde_json::from_value(v).unwrap();
        assert!(canonical_spec(&spec).is_err(), "{section}.{field}");
    }
}

#[derive(Default)]
struct Events(AtomicUsize);
impl ProgressSink for Events {
    fn emit(&self, _: &Progress) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn planning_validates_physical_masses_without_running_scf() {
    let events = Arc::new(Events::default());
    let ctx = Ctx::new().with_progress(events.clone());
    let spec = atom();
    let plan = plan_with_ctx(&ctx, &spec).unwrap();
    let f = plan.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(f.masses_u, [qemicore_mol::element::mass(11).unwrap()]);
    assert_eq!((f.coordinates, f.mixed_pairs), (3, 6));
    assert!(plan.memory.required_bytes >= f.native_required_bytes + (64 << 20));
    let small = plan_with_ctx(&Ctx::new().with_memory_limit(64 << 20), &spec).unwrap();
    assert!(!small.memory.fits);
    // Iron takes the element table's mass (56Fe) since it reached krypton.
    let mut fe = job("Fe 0 0 0", 5);
    assert_eq!(
        plan_with_ctx(&ctx, &fe)
            .unwrap()
            .ecp
            .unwrap()
            .frequencies
            .unwrap()
            .masses_u,
        [qemicore_mol::element::mass(26).unwrap()]
    );
    fe.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(vec![56.]),
        ..qemicore_common::schema::job::ThermoSpec::default()
    });
    let iron = plan_with_ctx(&ctx, &fe).unwrap();
    assert_eq!(iron.ecp.unwrap().frequencies.unwrap().masses_u, [56.]);
    fe.engine.thermo.as_mut().unwrap().masses_u = Some(vec![56., 1.]);
    assert!(plan_with_ctx(&ctx, &fe).is_err());
    assert_eq!(events.0.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn optional_schema_and_capabilities_keep_old_results_and_explicit_scope() {
    let ctx = Ctx::new();
    let result = execute(&ctx, &atom()).unwrap();
    passed(&result);
    let mut v = serde_json::to_value(&result).unwrap();
    v["ecp"]["frequencies"]["future"] = json!(1);
    assert_eq!(serde_json::from_value::<CalcResult>(v).unwrap(), result);
    let mut energy = atom();
    energy.task.prop = "energy".into();
    let legacy = execute(&ctx, &energy).unwrap();
    let v = serde_json::to_value(&legacy).unwrap();
    assert!(v["ecp"].get("frequencies").is_none());
    assert!(v["ecp"]["plan"].get("frequencies").is_none());
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["frequencies"]["methods"],
        json!(["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"])
    );
    assert_eq!(
        caps["ecp"]["frequencies"]["spectroscopy"]["ir_response"],
        "analytic"
    );
    assert_eq!(caps["ecp"]["external_runtime"], false);
}
