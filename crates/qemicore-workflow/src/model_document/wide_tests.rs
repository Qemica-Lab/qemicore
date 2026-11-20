use super::tests::{fixture as base_fixture, output, text};
use super::*;

fn fixture() -> Request {
    use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
    let mut r = base_fixture();
    let basis = loader::load_str("embedded test basis", &r.basis_qbas).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                1,
                vec![
                    GaussianTerm::new(0, 0.6, 0.01).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let file = EcpFile::new(
        "synthetic wide model".into(),
        ecp_format::Provenance {
            upstream: "native synthetic fixture".into(),
            upstream_version: "1".into(),
            citation: "algebraic test only".into(),
            license: "synthetic test data".into(),
        },
        model,
        &basis,
    )
    .unwrap();
    r.ecps[0].qecp = file.render().unwrap();
    r
}

fn request() -> Request {
    Request {
        projector: Projector::AnalyticAngularWide,
        ..fixture()
    }
}

fn radial_only(report: &Value) {
    let keys = report.as_object().unwrap();
    assert_eq!(keys.len(), 6);
    for key in [
        "atom",
        "radial_order",
        "radial_comparison_order",
        "radial_change",
        "radial_change_sum",
        "terms",
    ] {
        assert!(keys.contains_key(key), "missing {key}");
    }
    for term in report["terms"].as_array().unwrap() {
        assert_eq!(term.as_object().unwrap().len(), 3);
        for key in ["l", "term_index", "radial_change"] {
            assert!(term.get(key).is_some());
        }
    }
}

#[test]
fn wide_json_matches_native_and_never_fabricates_angular_reports() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let r = request();
    for projector in [Projector::ReferenceQuadrature, Projector::AnalyticAngular] {
        let mut narrow = r.clone();
        narrow.projector = projector;
        let (failed, doc) = output(&ctx, &narrow);
        assert_eq!(failed.exit_code, 2);
        assert_eq!(doc["error_code"], "INVALID_INPUT");
        assert!(doc["data"].is_null());
    }
    let p = resolve(&text(&r)).unwrap();
    let sites: Vec<_> = p
        .models
        .iter()
        .map(|(atom, file)| semilocal::Site {
            atom: *atom,
            potential: file.model(),
        })
        .collect();
    let native = qemicore_scf::grad::autodiff::analytic_model::wide::gradient(
        &ctx,
        &p.molecule,
        &p.basis,
        &sites,
        semilocal::analytic::wide::DirectionalSettings {
            value: semilocal::analytic::wide::Settings {
                max_rounds: 1,
                ..semilocal::analytic::wide::Settings::default()
            },
            ..semilocal::analytic::wide::DirectionalSettings::default()
        },
    )
    .unwrap();
    let (execution, doc) = output(&ctx, &r);
    assert_eq!(execution.exit_code, 0, "{}", execution.document);
    assert_eq!(
        doc["identity"]["algorithm"],
        "native-model-surface/analytic-angular-wide/1"
    );
    assert_eq!(
        doc["data"]["energy_hartree"],
        native.reference.scf.energy_total
    );
    assert_eq!(
        doc["data"]["gradient_hartree_per_bohr"],
        json!(native.gradient)
    );
    assert_eq!(
        doc["data"]["forces_hartree_per_bohr"],
        json!(native.forces())
    );
    assert_eq!(doc["data"]["effective_charges"], json!([1, 1]));
    assert_eq!(doc["data"]["removed_core_electrons"], 10);
    for report in doc["data"]["value_refinement"].as_array().unwrap() {
        radial_only(report);
    }
    for atom in doc["data"]["derivative_refinement"].as_array().unwrap() {
        for axis in atom.as_array().unwrap() {
            for report in axis.as_array().unwrap() {
                radial_only(report);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn selector_preserves_old_identity_separates_routes_and_rejects_unknown_values() {
    let r = fixture();
    let legacy = resolve(&text(&r)).unwrap();
    let mut omitted = serde_json::to_value(&r).unwrap();
    omitted.as_object_mut().unwrap().remove("projector");
    let original = resolve(&omitted.to_string()).unwrap();
    assert_eq!(original.id, legacy.id);
    assert_eq!(original.identity, legacy.identity);
    assert_eq!(legacy.identity["algorithm"], "native-model-surface/4");
    assert!(legacy.identity.get("projector").is_none());
    let analytic = resolve(&text(&request())).unwrap();
    let mut reconstructed_legacy = analytic.identity.clone();
    reconstructed_legacy["algorithm"] = json!("native-model-surface/4");
    assert_eq!(reconstructed_legacy, legacy.identity);
    assert_ne!(analytic.id, legacy.id);
    let mut narrow = fixture();
    narrow.projector = Projector::AnalyticAngular;
    let narrow = resolve(&text(&narrow)).unwrap();
    assert_ne!(analytic.id, narrow.id);
    assert_eq!(
        narrow.identity["algorithm"],
        "native-model-surface/analytic-angular/1"
    );
    for bad in [json!("auto"), json!("pyscf"), json!(null), json!({})] {
        omitted["projector"] = bad;
        assert!(matches!(
            resolve(&omitted.to_string()),
            Err(QError::InvalidInput { .. })
        ));
    }
    let mut r = request();
    r.ecps.reverse();
    r.atoms[0].position[0] = -0.;
    r.basis_qbas = format!("# cosmetic\n{}", r.basis_qbas);
    assert_eq!(resolve(&text(&r)).unwrap().id, analytic.id);
    r.quadrature.max_rounds = 2;
    assert_ne!(resolve(&text(&r)).unwrap().id, analytic.id);
}

#[test]
fn wide_optimization_constraints_cycle_failure_and_restart_are_explicit() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut r = request();
    r.task = Task::Optimize {
        max_cycles: 1,
        constraints: vec![],
    };
    let (limited, doc) = output(&ctx, &r);
    assert_eq!(limited.exit_code, 10, "{}", limited.document);
    assert_eq!(doc["error_code"], "OPT_NO_CONV");
    assert_eq!(doc["data"]["optimization"]["converged"], false);
    let end: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
    for (a, b) in r.atoms.iter_mut().zip(&end.atoms) {
        a.position = [b.position.x, b.position.y, b.position.z];
    }
    r.task = Task::Optimize {
        max_cycles: 64,
        constraints: vec![],
    };
    let (resumed, final_doc) = output(&ctx, &r);
    assert_eq!(resumed.exit_code, 0, "{}", resumed.document);
    assert_eq!(final_doc["data"]["optimization"]["converged"], true);
    assert_ne!(doc["content_hash"], final_doc["content_hash"]);
    r = request();
    r.task = Task::Optimize {
        max_cycles: 64,
        constraints: vec![Held::Bond {
            atoms: [0, 1],
            target: 1.8,
        }],
    };
    let (held, doc) = output(&ctx, &r);
    assert_eq!(held.exit_code, 0, "{}", held.document);
    assert_eq!(doc["data"]["optimization"]["converged"], true);
    let end: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
    assert!(
        (qemicore_opt::Constraint::Bond {
            atoms: [0, 1],
            target: 1.8
        }
        .value(&end)
            - 1.8)
            .abs()
            < 1e-10
    );
    assert!(
        doc["data"]["gradient_hartree_per_bohr"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|v| v.as_array().unwrap())
            .any(|v| v.as_f64().unwrap().abs() > 1e-3)
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_cache_reuses_both_tasks_and_rejects_cross_route_envelopes() {
    struct NoCalculation;
    impl qemicore_common::ctx::ProgressSink for NoCalculation {
        fn emit(&self, _: &qemicore_common::ctx::Progress) {
            panic!("cache hit must not calculate");
        }
    }
    #[derive(Deserialize)]
    struct Raw<'a> {
        #[serde(borrow)]
        data: &'a serde_json::value::RawValue,
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let hit_ctx = ctx
        .clone()
        .with_progress(std::sync::Arc::new(NoCalculation));
    let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
    let mut r = request();
    for optimize in [false, true] {
        if optimize {
            r.task = Task::Optimize {
                max_cycles: 64,
                constraints: vec![Held::Bond {
                    atoms: [0, 1],
                    target: 1.8,
                }],
            };
        }
        let fresh = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(fresh.exit_code, 0, "{}", fresh.document);
        let hit = execute_json_cached(&hit_ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(hit.exit_code, 0, "{}", hit.document);
        assert_eq!(
            serde_json::from_str::<Raw<'_>>(&fresh.document)
                .unwrap()
                .data
                .get(),
            serde_json::from_str::<Raw<'_>>(&hit.document)
                .unwrap()
                .data
                .get()
        );
        assert_eq!(
            serde_json::from_str::<Value>(&hit.document).unwrap()["run"]["cached"],
            true
        );
    }
    assert_eq!(store.len(&ctx).unwrap(), 2);
    let r = request();
    let (_, mut legacy) = output(&ctx, &r);
    let p = resolve(&text(&r)).unwrap();
    // Even otherwise exact matching data and hashes cannot cross algorithms.
    legacy["content_hash"] = json!(p.id);
    legacy["run"]["id"] = json!(p.id);
    for algorithm in [
        "native-model-surface/4",
        "native-model-surface/analytic-angular/1",
    ] {
        legacy["identity"]["algorithm"] = json!(algorithm);
        store
            .record(&ctx, &p.id, &legacy.to_string(), None)
            .unwrap();
        let rejected = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(rejected.exit_code, 2);
        let bad: Value = serde_json::from_str(&rejected.document).unwrap();
        assert_eq!(bad["content_hash"], p.id);
        assert_eq!(bad["error_code"], "INVALID_INPUT");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_worker_identity_and_failures_preserve_hash_and_release_memory() {
    struct Cancel(Ctx);
    impl qemicore_common::ctx::ProgressSink for Cancel {
        fn emit(&self, _: &qemicore_common::ctx::Progress) {
            self.0.cancel_token().cancel();
        }
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut r = request();
    let mut expected = None;
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let (execution, doc) = pool.install(|| output(&ctx, &r));
        assert_eq!(execution.exit_code, 0);
        let data = (doc["content_hash"].clone(), doc["data"].clone());
        if let Some(expected) = &expected {
            assert_eq!(&data, expected);
        } else {
            expected = Some(data);
        }
        r.ecps.reverse();
    }
    r.atoms[1].position[2] = 10000.;
    let (failed, doc) = output(&ctx, &r);
    assert_ne!(failed.exit_code, 0);
    assert_eq!(doc["content_hash"], resolve(&text(&r)).unwrap().id);
    assert!(doc["data"].is_null());
    let limited = Ctx::new().with_memory_limit(64 << 20);
    let (failed, doc) = output(&limited, &request());
    assert_ne!(failed.exit_code, 0);
    assert_eq!(doc["error_code"], "MEM_EXCEEDED");
    assert_eq!(limited.memory().used(), 0);
    let interrupted = Ctx::new().with_memory_limit(128 << 20);
    let cancelled = interrupted
        .clone()
        .with_progress(std::sync::Arc::new(Cancel(interrupted)));
    let (failed, doc) = output(&cancelled, &request());
    assert_eq!(failed.exit_code, 130);
    assert_eq!(doc["error_code"], "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_failures_and_cycle_limits_are_not_cached() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
    let mut r = request();
    r.task = Task::Optimize {
        max_cycles: 1,
        constraints: vec![],
    };
    assert_eq!(
        execute_json_cached(&ctx, &text(&r), &mut store, None)
            .unwrap()
            .exit_code,
        10
    );
    assert!(store.is_empty(&ctx).unwrap());
    r.atoms[1].position[2] = 10000.;
    assert_ne!(
        execute_json_cached(&ctx, &text(&r), &mut store, None)
            .unwrap()
            .exit_code,
        0
    );
    assert!(store.is_empty(&ctx).unwrap());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximal_radial_reports_fit_document_admission_without_json_tree_expansion() {
    use semilocal::analytic::{Changes, TermChange};
    let reports: Vec<_> = (0..97)
        .flat_map(|_| {
            (0..32).map(|atom| {
                SelectedReport::Analytic(projector::RadialReport {
                    atom,
                    radial_order: 4096,
                    comparison_order: 4000,
                    changes: Changes {
                        net: f64::MAX,
                        term_sum: f64::MIN_POSITIVE,
                        terms: (0..48)
                            .map(|t| TermChange {
                                l: u32::try_from(t / 16).unwrap(),
                                term_index: t % 16,
                                change: f64::MAX,
                            })
                            .collect(),
                    },
                })
            })
        })
        .collect();
    let document = serde_json::to_string(&reports).unwrap();
    let retained = reports.capacity() * std::mem::size_of::<SelectedReport>()
        + 97 * 32 * 48 * std::mem::size_of::<TermChange>();
    assert!(
        document.capacity() + retained + (8 << 20)
            < usize::try_from(DOCUMENT_WORKSPACE_BYTES).unwrap()
    );
}
