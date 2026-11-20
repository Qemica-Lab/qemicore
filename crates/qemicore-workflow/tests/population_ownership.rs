//! Ordinary public jobs retain charge/spin funding through late consumers.
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{job::JobSpec, result::Status},
};
use qemicore_workflow::{execute, resolve};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

fn request(method: &str, functional: &str) -> JobSpec {
    let open = matches!(method, "UHF" | "ROHF");
    JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74", "charge":i32::from(open), "mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G","functional":functional},
        "engine":{"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

#[derive(Clone, Copy)]
enum Action {
    Observe,
    CancelContraction,
    CancelReturn,
    CancelCompactReturn,
    CancelEspReturn,
    Occupy,
}

struct Watch {
    root: Ctx,
    action: Action,
    population: AtomicUsize,
    lowdin: AtomicUsize,
    spin: AtomicUsize,
    late: AtomicBool,
    counterpoise_bytes: Option<u64>,
    compact_bytes: u64,
    compact_ranks: AtomicUsize,
    bond_bytes: u64,
    esp: AtomicUsize,
    held: Mutex<Option<Ctx>>,
}

impl Watch {
    fn new(root: &Ctx, action: Action, counterpoise_bytes: Option<u64>) -> Arc<Self> {
        Arc::new(Self {
            root: root.clone(),
            action,
            population: AtomicUsize::new(0),
            lowdin: AtomicUsize::new(0),
            spin: AtomicUsize::new(0),
            late: AtomicBool::new(false),
            counterpoise_bytes,
            compact_bytes: 0,
            compact_ranks: AtomicUsize::new(0),
            bond_bytes: 0,
            esp: AtomicUsize::new(0),
            held: Mutex::new(None),
        })
    }
}

impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if p.stage.contains("/esp-owned/") {
            assert!(self.root.memory().used() > 16 << 20);
            if matches!(p.detail, Detail::Enter) {
                self.esp.fetch_add(1, Ordering::SeqCst);
            }
            if matches!(self.action, Action::CancelEspReturn)
                && matches!(p.detail, Detail::Leave { .. })
            {
                self.root.cancel_token().cancel();
            }
        }
        if p.stage.contains("multipole-owned/") {
            assert!(self.root.memory().used() > 32_768);
            if matches!(p.detail, Detail::Enter) {
                self.compact_ranks.fetch_add(1, Ordering::SeqCst);
            }
            if matches!(self.action, Action::CancelCompactReturn)
                && p.stage.ends_with("/rank-12")
                && matches!(p.detail, Detail::Leave { .. })
            {
                self.root.cancel_token().cancel();
            }
        }
        if p.stage.ends_with("properties/population") {
            if matches!(p.detail, Detail::Enter) {
                self.population.fetch_add(1, Ordering::SeqCst);
                if matches!(self.action, Action::Occupy) {
                    let remaining = self.root.memory().limit() - self.root.memory().used();
                    *self.held.lock().unwrap() = Some(self.root.reserve_memory(remaining).unwrap());
                }
            } else if matches!(p.detail, Detail::Leave { .. }) {
                self.held.lock().unwrap().take();
                if matches!(self.action, Action::CancelReturn) {
                    self.root.cancel_token().cancel();
                }
            }
        }
        if p.stage.ends_with("population/lowdin") && matches!(p.detail, Detail::Enter) {
            self.lowdin.fetch_add(1, Ordering::SeqCst);
            assert!(self.root.memory().used() > 1 << 20);
            if matches!(self.action, Action::CancelContraction) {
                self.root.cancel_token().cancel();
            }
        }
        if p.stage.ends_with("population/spin") && matches!(p.detail, Detail::Enter) {
            self.spin.fetch_add(1, Ordering::SeqCst);
        }
        if p.stage.split('/').any(|scope| scope == "counterpoise")
            && matches!(p.detail, Detail::ScfIteration { .. })
        {
            let bytes = self.counterpoise_bytes.expect("counterpoise workspace");
            // This runs after execute_identified has returned its Properties.
            // Fragment work is charged to a separate, fully reserved quota.
            // The remaining root charge must be the primary two-atom output.
            assert_eq!(
                self.root.memory().used(),
                bytes + 64 * 2 + 4096 + self.compact_bytes + self.bond_bytes
            );
            self.late.store(true, Ordering::SeqCst);
        }
    }
}

#[test]
fn every_ordinary_reference_uses_funded_population_contractions() {
    for (method, functional) in [
        ("RHF", ""),
        ("UHF", ""),
        ("ROHF", ""),
        ("RHF", "PBE"),
        ("UHF", "PBE"),
        ("MP2", ""),
    ] {
        let spec = request(method, functional);
        let root = Ctx::new().with_memory_limit(64 << 20);
        let watch = Watch::new(&root, Action::Observe, None);
        let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
        assert_ne!(
            result.status,
            Status::Fail,
            "{method}/{functional}: {:?}",
            result.error
        );
        let props = result.props.unwrap();
        for charges in [&props.mulliken, &props.lowdin] {
            assert!((charges.iter().sum::<f64>() - f64::from(spec.mol.charge)).abs() < 1e-10);
        }
        let open = matches!(method, "UHF" | "ROHF");
        assert_eq!(props.spin.is_some(), open);
        if let Some(spin) = props.spin {
            assert!((spin.iter().sum::<f64>() - 1.).abs() < 1e-10);
        }
        assert_eq!(watch.population.load(Ordering::SeqCst), 1);
        assert_eq!(watch.lowdin.load(Ordering::SeqCst), 1);
        assert_eq!(watch.spin.load(Ordering::SeqCst), usize::from(open));
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn analytic_ks_nuclear_references_use_the_same_funded_population_path() {
    for open in [false, true] {
        let mut spec = request(if open { "UHF" } else { "RHF" }, "PBE");
        spec.mol.geom = if open { "H 0 0 0" } else { "He 0 0 0" }.into();
        spec.mol.charge = 0;
        spec.task.prop = "frequencies".into();
        spec.engine.hessian_response = Some("analytic".into());
        // Analytic nuclear references have their own canonical stability check.
        spec.engine.stability = None;
        let root = Ctx::new();
        let watch = Watch::new(&root, Action::Observe, None);
        let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert!(result.props.is_some());
        assert_eq!(watch.population.load(Ordering::SeqCst), 1);
        assert_eq!(watch.lowdin.load(Ordering::SeqCst), 1);
        assert_eq!(watch.spin.load(Ordering::SeqCst), usize::from(open));
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn primary_population_output_remains_funded_through_outer_counterpoise() {
    counterpoise(false, false, None);
}

#[test]
fn compact_multipole_output_remains_funded_through_outer_counterpoise() {
    counterpoise(true, false, None);
}

#[test]
fn bond_indices_and_multipoles_stay_funded_through_outer_counterpoise() {
    counterpoise(true, true, None);
}

#[test]
fn esp_fourth_atomic_vector_stays_funded_alongside_other_late_diagnostics() {
    for scheme in ["chelpg", "mk", "resp"] {
        counterpoise(true, true, Some(scheme));
    }
}

fn counterpoise(compact: bool, bonds: bool, esp: Option<&str>) {
    let mut spec = request("RHF", "");
    spec.task.charges = esp.map(str::to_owned);
    spec.mol.geom = "He 0 0 0\nHe 0 0 2.5".into();
    spec.method.basis = "6-31G".into();
    spec.task.counterpoise = Some(
        serde_json::from_value(serde_json::json!({"fragments":[
            {"atoms":[0],"charge":0,"multiplicity":1}, {"atoms":[1],"charge":0,"multiplicity":1}
        ]}))
        .unwrap(),
    );
    let root = Ctx::new().with_memory_limit(128 << 20);
    let bytes =
        qemicore_workflow::counterpoise::workspace_bytes(&root, &resolve(&spec).unwrap()).unwrap();
    let mut watch = Watch::new(&root, Action::Observe, Some(bytes));
    spec.task.bond_orders = bonds;
    if bonds {
        Arc::get_mut(&mut watch).unwrap().bond_bytes = 128 + 16_384;
    }
    if compact {
        spec.task.multipoles = Some(qemicore_common::schema::job::MultipoleSpec {
            ranks: vec![5, 12],
            origin_bohr: None,
        });
        Arc::get_mut(&mut watch).unwrap().compact_bytes = 32_768;
    }
    let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.props.is_some());
    if esp.is_some() {
        assert!(result.props.as_ref().unwrap().esp.is_some());
        assert_eq!(watch.esp.load(Ordering::SeqCst), 1);
    }
    if bonds {
        assert!(matches!(
            result.props.as_ref().unwrap().bond_orders,
            Some(qemicore_common::schema::bond_order::BondOrderResult::Computed { .. })
        ));
    }
    assert!(matches!(
        result.counterpoise,
        Some(qemicore_common::schema::counterpoise::CounterpoiseResult::Computed { .. })
    ));
    assert!(watch.late.load(Ordering::SeqCst));
    if compact {
        assert_eq!(watch.compact_ranks.load(Ordering::SeqCst), 2);
    }
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn compact_multipole_return_cancellation_fails_the_public_job() {
    let mut spec = request("RHF", "");
    spec.task.multipoles = Some(qemicore_common::schema::job::MultipoleSpec {
        ranks: vec![5, 12],
        origin_bohr: None,
    });
    let root = Ctx::new().with_memory_limit(64 << 20);
    let watch = Watch::new(&root, Action::CancelCompactReturn, None);
    let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert_eq!(watch.compact_ranks.load(Ordering::SeqCst), 2);
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn esp_full_reference_fits_are_funded_and_return_cancellation_is_fatal() {
    for (method, functional) in [
        ("RHF", ""),
        ("UHF", ""),
        ("ROHF", ""),
        ("MP2", ""),
        ("RHF", "PBE"),
        ("UHF", "PBE"),
    ] {
        for scheme in ["chelpg", "mk", "resp"] {
            let mut spec = request(method, functional);
            spec.task.charges = Some(scheme.into());
            for cancel in [false, true] {
                let root = Ctx::new().with_memory_limit(64 << 20);
                let watch = Watch::new(
                    &root,
                    if cancel {
                        Action::CancelEspReturn
                    } else {
                        Action::Observe
                    },
                    None,
                );
                let result = execute(&root.clone().with_progress(watch.clone()), &spec).unwrap();
                assert_eq!(watch.esp.load(Ordering::SeqCst), 1);
                if cancel {
                    assert_eq!(result.status, Status::Fail);
                    assert_eq!(result.error.unwrap().code(), "CANCELLED");
                } else {
                    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
                    let esp = result.props.unwrap().esp.unwrap();
                    assert_eq!(esp.scheme, scheme);
                    assert!(
                        (esp.charges.iter().sum::<f64>() - f64::from(spec.mol.charge)).abs()
                            < 1e-10
                    );
                }
                assert_eq!(root.memory().used(), 0);
            }
        }
    }
}

#[test]
fn cancellation_and_occupied_capacity_are_not_successful_missing_diagnostics() {
    for method in ["RHF", "UHF", "ROHF"] {
        for action in [
            Action::CancelContraction,
            Action::CancelReturn,
            Action::Occupy,
        ] {
            let root = Ctx::new().with_memory_limit(64 << 20);
            let watch = Watch::new(&root, action, None);
            let result = execute(
                &root.clone().with_progress(watch.clone()),
                &request(method, ""),
            )
            .unwrap();
            assert_eq!(result.status, Status::Fail);
            assert!(result.props.is_none());
            assert_eq!(
                result.error.unwrap().code(),
                if matches!(action, Action::Occupy) {
                    "MEM_EXCEEDED"
                } else {
                    "CANCELLED"
                }
            );
            assert_eq!(watch.population.load(Ordering::SeqCst), 1);
            assert_eq!(root.memory().used(), 0);
        }
    }
}
