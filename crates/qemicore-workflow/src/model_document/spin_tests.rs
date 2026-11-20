use super::tests::{fixture as base_fixture, output, text};
use super::*;
use qemicore_basis::{
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
    format,
};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

const REFERENCES: [Reference; 3] = [
    Reference::Uhf,
    Reference::RohfRoothaan,
    Reference::RohfDavidson,
];

pub(super) fn request(reference: Reference) -> Request {
    let mut r = base_fixture();
    let mut basis = loader::load_str("synthetic spin basis", &r.basis_qbas).unwrap();
    for block in &mut basis.elements {
        let exponents = if block.z == 11 {
            vec![0.7, 0.2]
        } else {
            vec![0.8]
        };
        block.shells = exponents
            .into_iter()
            .map(|a| format::ShellSpec {
                l: 0,
                exponents: vec![a],
                coefficients: vec![1.],
            })
            .collect();
    }
    basis.provenance.recorded_hash = basis.stamp().unwrap();
    r.basis_qbas = format::render(&basis);
    r.ecps = [(0, 11, 10), (1, 1, 0)]
        .into_iter()
        .map(|(atom, z, core)| {
            let local = if atom == 0 {
                vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]
            } else {
                vec![]
            };
            let channels = if atom == 0 {
                vec![
                    ProjectorChannel::new(
                        0,
                        vec![
                            GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                            GaussianTerm::new(0, 256., 0.02).unwrap(),
                            GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                        ],
                    )
                    .unwrap(),
                ]
            } else {
                vec![]
            };
            let model =
                SemilocalEcp::new(LocalEcp::new(z, core, local).unwrap(), channels).unwrap();
            let file = EcpFile::new(
                format!("synthetic spin Z{z}"),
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
            Assignment {
                atom,
                qecp: file.render().unwrap(),
            }
        })
        .collect();
    r.atoms[0].position = [0.1, -0.2, 0.3];
    r.atoms[1].position = [1.4, 0.3, -0.2];
    r.charge = -1;
    r.multiplicity = 2;
    r.projector = Projector::AnalyticAngularWide;
    r.reference = reference;
    r.quadrature = Quadrature::default();
    r
}

#[test]
fn explicit_spin_selectors_preserve_all_legacy_identities_and_separate_conventions() {
    for projector in [
        Projector::ReferenceQuadrature,
        Projector::AnalyticAngular,
        Projector::AnalyticAngularWide,
    ] {
        let mut r = base_fixture();
        r.projector = projector;
        let explicit = resolve(&text(&r)).unwrap();
        let mut absent = serde_json::to_value(&r).unwrap();
        absent.as_object_mut().unwrap().remove("reference");
        let legacy = resolve(&absent.to_string()).unwrap();
        assert_eq!(explicit.id, legacy.id);
        assert_eq!(explicit.identity, legacy.identity);
        assert_eq!(explicit.identity["scf"], scf_identity());
        assert_eq!(explicit.identity["algorithm"], projector.algorithm());
        assert!(explicit.identity.get("reference").is_none());
    }
    let mut ids = std::collections::BTreeSet::new();
    for reference in REFERENCES {
        let mut r = request(reference);
        let p = resolve(&text(&r)).unwrap();
        assert_eq!(p.identity["scf"]["max_iterations"], 256);
        assert_eq!(p.identity["scf"]["reference"], json!(reference));
        assert!(ids.insert(p.id.clone()));
        r.ecps.reverse();
        r.basis_qbas = format!("# cosmetic\n{}", r.basis_qbas);
        assert_eq!(resolve(&text(&r)).unwrap().id, p.id);
        for projector in [Projector::ReferenceQuadrature, Projector::AnalyticAngular] {
            r.projector = projector;
            assert!(resolve(&text(&r)).is_err());
        }
    }
    let mut r = serde_json::to_value(request(Reference::Uhf)).unwrap();
    for bad in [
        json!("auto"),
        json!("rohf"),
        json!("pyscf"),
        json!(null),
        json!({}),
    ] {
        r["reference"] = bad;
        assert!(resolve(&r.to_string()).is_err());
    }
}

fn native_expected(ctx: &Ctx, r: &Request) -> (Value, Value, Value, Value, Value) {
    let p = resolve(&text(r)).unwrap();
    let sites: Vec<_> = p
        .models
        .iter()
        .map(|(atom, file)| semilocal::Site {
            atom: *atom,
            potential: file.model(),
        })
        .collect();
    let surface = crate::model::spin::Surface::new(
        ctx,
        &p.molecule,
        &p.basis,
        &sites,
        semilocal::analytic::wide::DirectionalSettings::default(),
        r.reference.family().unwrap(),
    )
    .unwrap();
    let native = surface.evaluate(ctx, &p.molecule).unwrap();
    let (checks, reports) = match &native {
        crate::model::spin::State::Uhf(g) => (
            json!(g.energy_consistency_change),
            &g.reference.model().refinement,
        ),
        crate::model::spin::State::Rohf(g) => (
            json!(g.energy_consistency_change),
            &g.reference.model().refinement,
        ),
    };
    let meshes: Vec<_> = reports
        .iter()
        .map(|r| {
            json!({"atom":r.atom,
        "radial_order":r.radial_order,"radial_comparison_order":r.comparison_order})
        })
        .collect();
    (
        json!(native.energy_total()),
        json!(native.gradient()),
        json!(native.forces()),
        checks,
        json!(meshes),
    )
}

#[test]
fn spin_documents_match_native_gradients_bookkeeping_and_radial_reports() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for reference in REFERENCES {
        let r = request(reference);
        let expected = native_expected(&ctx, &r);
        assert_eq!(ctx.memory().used(), 0);
        let (execution, doc) = output(&ctx, &r);
        assert_eq!(execution.exit_code, 0, "{}", execution.document);
        let data = &doc["data"];
        assert_eq!(data["energy_hartree"], expected.0);
        assert_eq!(data["gradient_hartree_per_bohr"], expected.1);
        assert_eq!(data["forces_hartree_per_bohr"], expected.2);
        assert_eq!(data["energy_consistency_change_hartree"], expected.3);
        assert_eq!(data["valence_occupation"], json!([2, 1]));
        assert_eq!(data["removed_core_electrons"], 10);
        assert_eq!(data["effective_charges"], json!([1, 1]));
        assert!(!data["scf_budget"]["omitted"].as_array().unwrap().is_empty());
        let reports = data["value_refinement"].as_array().unwrap().iter().chain(
            data["derivative_refinement"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|a| a.as_array().unwrap())
                .flat_map(|v| v.as_array().unwrap()),
        );
        for report in reports {
            assert_eq!(report.as_object().unwrap().len(), 6);
            assert!(report.get("angular_change").is_none());
            assert!(report.get("polar_order").is_none());
            let mesh = expected
                .4
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["atom"] == report["atom"])
                .unwrap();
            assert_eq!(report["radial_order"], mesh["radial_order"]);
            assert_eq!(
                report["radial_comparison_order"],
                mesh["radial_comparison_order"]
            );
            for term in report["terms"].as_array().unwrap() {
                assert_eq!(term.as_object().unwrap().len(), 3);
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn spin_jobs_preserve_cycle_failure_restart_and_constraints() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for reference in REFERENCES {
        let mut r = request(reference);
        r.charge = 1;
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
        r = request(reference);
        r.task = held();
        let (held, doc) = output(&ctx, &r);
        assert_eq!(held.exit_code, 0, "{}", held.document);
        assert_eq!(doc["data"]["optimization"]["converged"], true);
        let end: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
        assert!((end.atoms[0].position.distance(&end.atoms[1].position) - 1.8).abs() < 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn held() -> Task {
    Task::Optimize {
        max_cycles: 64,
        constraints: vec![Held::Bond {
            atoms: [0, 1],
            target: 1.8,
        }],
    }
}

#[test]
fn spin_cache_hits_preserve_data_and_cross_family_envelopes_are_refused() {
    struct NoCalculation;
    impl ProgressSink for NoCalculation {
        fn emit(&self, _: &Progress) {
            panic!("cache hit must not calculate");
        }
    }
    #[derive(Deserialize)]
    struct Raw<'a> {
        #[serde(borrow)]
        data: &'a serde_json::value::RawValue,
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let hit_ctx = ctx.clone().with_progress(Arc::new(NoCalculation));
    let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
    let mut documents = Vec::new();
    for reference in REFERENCES {
        for task in [Task::Gradient {}, held()] {
            let mut r = request(reference);
            r.task = task;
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
            let doc: Value = serde_json::from_str(&hit.document).unwrap();
            assert_eq!(doc["run"]["cached"], true);
            documents.push(doc);
        }
    }
    assert_eq!(store.len(&ctx).unwrap(), 6);
    for (index, reference) in REFERENCES.into_iter().enumerate() {
        let r = request(reference);
        let p = resolve(&text(&r)).unwrap();
        let mut foreign = documents[(2 * index + 2) % 6].clone();
        foreign["content_hash"] = json!(p.id);
        foreign["run"]["id"] = json!(p.id);
        store
            .record(&ctx, &p.id, &foreign.to_string(), None)
            .unwrap();
        let bad = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(bad.exit_code, 2);
        let doc: Value = serde_json::from_str(&bad.document).unwrap();
        assert_eq!(doc["content_hash"], p.id);
        assert_eq!(doc["error_code"], "INVALID_INPUT");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn spin_failures_are_hash_correlated_release_memory_and_are_not_cached() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(
                p.detail,
                Detail::GradientComponent {
                    atom: 1,
                    axis: 0,
                    ..
                }
            ) {
                self.0.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for reference in REFERENCES {
        let mut r = request(reference);
        let limited = Ctx::new().with_memory_limit(64 << 20);
        let (_, doc) = output(&limited, &r);
        assert_eq!(doc["error_code"], "MEM_EXCEEDED");
        assert_eq!(doc["content_hash"], resolve(&text(&r)).unwrap().id);
        assert!(doc["data"].is_null());
        assert_eq!(limited.memory().used(), 0);
        let interrupted = Ctx::new().with_memory_limit(128 << 20);
        let cancelled = interrupted
            .clone()
            .with_progress(Arc::new(Cancel(interrupted)));
        let (execution, doc) = output(&cancelled, &r);
        assert_eq!(execution.exit_code, 130);
        assert_eq!(doc["error_code"], "CANCELLED");
        assert!(doc["data"].is_null());
        assert_eq!(cancelled.memory().used(), 0);
        let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
        r.charge = 1;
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
        let bad = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_ne!(bad.exit_code, 0);
        let doc: Value = serde_json::from_str(&bad.document).unwrap();
        assert_eq!(doc["content_hash"], resolve(&text(&r)).unwrap().id);
        assert!(doc["data"].is_null());
        assert!(store.is_empty(&ctx).unwrap());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn spin_document_worker_and_site_order_identity_is_exact() {
    let mut expected = None;
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(128 << 20);
                let mut all = Vec::new();
                for reference in REFERENCES {
                    let mut r = request(reference);
                    if workers != 1 {
                        r.ecps.reverse();
                    }
                    let (execution, doc) = output(&ctx, &r);
                    assert_eq!(execution.exit_code, 0, "{}", execution.document);
                    all.push((doc["content_hash"].clone(), doc["data"].clone()));
                    assert_eq!(ctx.memory().used(), 0);
                }
                if let Some(expected) = &expected {
                    assert_eq!(&all, expected);
                } else {
                    expected = Some(all);
                }
            });
    }
}
