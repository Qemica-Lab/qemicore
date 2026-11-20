use super::tests::{output, text};
use super::*;
use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const FAMILIES: [Reference; 4] = [
    Reference::Rhf,
    Reference::Uhf,
    Reference::RohfRoothaan,
    Reference::RohfDavidson,
];

fn request(reference: Reference) -> Request {
    let mut r = super::spin_tests::request(reference);
    if matches!(reference, Reference::Rhf) {
        r.charge = 0;
        r.multiplicity = 1;
    }
    r.projector = Projector::AnalyticAngularExtended;
    let basis = loader::load_str("extended test basis", &r.basis_qbas).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                    GaussianTerm::new(0, 65536., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.064, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    r.ecps[0].qecp = EcpFile::new(
        "synthetic extended test".into(),
        ecp_format::Provenance {
            upstream: "native synthetic fixture".into(),
            upstream_version: "1".into(),
            citation: "algebraic test only".into(),
            license: "synthetic test data".into(),
        },
        model,
        &basis,
    )
    .unwrap()
    .render()
    .unwrap();
    r
}

fn native(ctx: &Ctx, p: &Prepared) -> Output {
    use qemicore_scf::model::extended::gradient;
    let sites: Vec<_> = p
        .models
        .iter()
        .map(|(atom, file)| semilocal::Site {
            atom: *atom,
            potential: file.model(),
        })
        .collect();
    let controls = p.request.envelope.unwrap().controls(p.request.quadrature);
    let envelope = controls.envelope;
    let result = match extended::family(p.request.reference) {
        crate::model::extended::Family::Rhf => crate::model::extended::State::Rhf(
            gradient::rhf(ctx, &p.molecule, &p.basis, &sites, controls)
                .unwrap()
                .result,
        ),
        crate::model::extended::Family::Uhf => {
            crate::model::extended::State::Spin(crate::model::spin::State::Uhf(
                gradient::uhf(ctx, &p.molecule, &p.basis, &sites, controls)
                    .unwrap()
                    .result,
            ))
        }
        crate::model::extended::Family::Rohf(c) => {
            crate::model::extended::State::Spin(crate::model::spin::State::Rohf(
                gradient::rohf(ctx, &p.molecule, &p.basis, &sites, controls, c)
                    .unwrap()
                    .result,
            ))
        }
    };
    extended::output(
        qemicore_scf::model::extended::Evaluation { envelope, result },
        p.molecule.clone(),
        None,
    )
}

#[test]
fn extended_controls_canonicalize_defaults_preserve_legacy_and_separate_families() {
    let mut hashes = std::collections::BTreeSet::new();
    for family in FAMILIES {
        let r = request(family);
        let p = resolve(&text(&r)).unwrap();
        assert!(hashes.insert(p.id.clone()));
        assert_eq!(
            p.identity["envelope"],
            json!({"exponent_ratio":1_048_576,"scaled_displacement":512})
        );
        let mut v = serde_json::to_value(r).unwrap();
        for defaults in [
            json!({}),
            json!({"exponent_ratio":1_048_576}),
            json!({"scaled_displacement":512}),
            p.identity["envelope"].clone(),
        ] {
            v["envelope"] = defaults;
            assert_eq!(resolve(&v.to_string()).unwrap().id, p.id);
        }
        for valid in [
            json!({"scaled_displacement":1024}),
            json!({"exponent_ratio":65536}),
        ] {
            v["envelope"] = valid;
            assert_ne!(resolve(&v.to_string()).unwrap().id, p.id);
        }
        for bad in [
            json!({"exponent_ratio":0}),
            json!({"exponent_ratio":1_048_577}),
            json!({"scaled_displacement":0}),
            json!({"scaled_displacement":4097}),
            json!({"scaled_displacement":1.5}),
            json!({"exponent_ratio":-1}),
            json!({"unknown":1}),
            json!([]),
            json!("auto"),
            json!(null),
        ] {
            v["envelope"] = bad;
            assert!(
                resolve(&v.to_string()).is_err(),
                "accepted invalid envelope: {}",
                v["envelope"]
            );
        }
    }
    let r = super::tests::fixture();
    let before = resolve(&text(&r)).unwrap();
    assert!(before.identity.get("envelope").is_none());
    let mut v = serde_json::to_value(r).unwrap();
    v["envelope"] = json!({});
    for selector in [
        "reference_quadrature",
        "analytic_angular",
        "analytic_angular_wide",
    ] {
        v["projector"] = json!(selector);
        assert!(resolve(&v.to_string()).is_err());
    }
}

#[test]
fn extended_documents_match_complete_native_outputs_for_every_family() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let r = request(family);
        let p = resolve(&text(&r)).unwrap();
        let expected = serde_json::to_value(native(&ctx, &p)).unwrap();
        let (execution, doc) = output(&ctx, &r);
        assert_eq!(execution.exit_code, 0, "{}", execution.document);
        assert_eq!(doc["data"], expected);
        assert_eq!(doc["data"]["envelope"], doc["identity"]["envelope"]);
        assert_eq!(doc["model_status"], "unvalidated-model");
        let mut old = r;
        old.projector = Projector::AnalyticAngularWide;
        let (execution, doc) = output(&ctx, &old);
        assert_eq!(execution.exit_code, 2);
        assert!(doc["data"].is_null());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn extended_worker_site_identity_preserves_full_scientific_bytes() {
    #[derive(Deserialize)]
    struct Raw<'a> {
        #[serde(borrow)]
        data: &'a serde_json::value::RawValue,
    }
    let mut previous = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut snapshots = Vec::new();
        for family in FAMILIES {
            let mut r = request(family);
            if workers != 1 {
                r.ecps.reverse();
                r.basis_qbas = format!("# cosmetic\n{}", r.basis_qbas);
            }
            let ctx = Ctx::new().with_memory_limit(128 << 20);
            let (execution, doc) = pool.install(|| output(&ctx, &r));
            assert_eq!(execution.exit_code, 0);
            snapshots.push((
                doc["content_hash"].clone(),
                serde_json::from_str::<Raw<'_>>(&execution.document)
                    .unwrap()
                    .data
                    .get()
                    .to_owned(),
            ));
            assert_eq!(ctx.memory().used(), 0);
        }
        if let Some(expected) = &previous {
            assert_eq!(expected, &snapshots);
        }
        previous = Some(snapshots);
    }
}

#[test]
fn extended_owned_surfaces_move_basis_preserve_owners_and_refuse_identity_changes() {
    use crate::model::extended::Surface;
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let p = resolve(&text(&request(family))).unwrap();
        let sites: Vec<_> = p
            .models
            .iter()
            .map(|(atom, file)| semilocal::Site {
                atom: *atom,
                potential: file.model(),
            })
            .collect();
        let controls = p.request.envelope.unwrap().controls(p.request.quadrature);
        let surface = Surface::new(
            &ctx,
            &p.molecule,
            &p.basis,
            &sites,
            controls,
            extended::family(family),
        )
        .unwrap();
        assert_eq!(surface.family(), extended::family(family));
        assert_eq!(surface.controls().envelope, controls.envelope);
        let mut moved = p.molecule.clone();
        moved.atoms[1].position.x += 0.01;
        drop(sites);
        drop(p);
        let state = surface.evaluate(&ctx, &moved).unwrap();
        assert_eq!(state.envelope, controls.envelope);
        assert_eq!(
            ctx.memory().used(),
            if matches!(family, Reference::Rhf) {
                0
            } else {
                16 << 20
            }
        );
        let snapshot = (
            state.result.energy_total(),
            state.result.gradient().to_vec(),
        );
        drop(state);
        let mut displaced = request(family);
        for (atom, coordinate) in displaced.atoms.iter_mut().zip(&moved.atoms) {
            atom.position = [
                coordinate.position.x,
                coordinate.position.y,
                coordinate.position.z,
            ];
        }
        let rebuilt = native(&ctx, &resolve(&text(&displaced)).unwrap());
        assert_eq!(
            snapshot,
            (rebuilt.energy_hartree, rebuilt.gradient_hartree_per_bohr)
        );
        let again = surface.clone().evaluate(&ctx, &moved).unwrap();
        assert_eq!(
            snapshot,
            (
                again.result.energy_total(),
                again.result.gradient().to_vec()
            )
        );
        drop(again);
        for change in 0..4 {
            let mut bad = moved.clone();
            match change {
                0 => bad.charge += 1,
                1 => bad.atoms[0].z = 1,
                2 => bad.atoms[1].position.x = f64::NAN,
                _ => bad.atoms[1].position.x = 10000.,
            }
            assert!(surface.evaluate(&ctx, &bad).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn extended_optimization_constraints_cycle_limits_and_final_reevaluation() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let mut r = request(family);
        r.envelope = Some(extended::Envelope::from_native(
            semilocal::analytic::extended::Envelope {
                scaled_displacement: 1024,
                ..Default::default()
            },
        ));
        r.task = Task::Optimize {
            max_cycles: 1,
            constraints: vec![],
        };
        let (limited, doc) = output(&ctx, &r);
        assert_eq!(limited.exit_code, 10, "{}", limited.document);
        assert_eq!(doc["data"]["optimization"]["converged"], false);
        let end: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
        for (atom, end) in r.atoms.iter_mut().zip(end.atoms) {
            atom.position = [end.position.x, end.position.y, end.position.z];
        }
        r.task = Task::Optimize {
            max_cycles: 64,
            constraints: vec![Held::Bond {
                atoms: [0, 1],
                target: 1.7,
            }],
        };
        let (done, doc) = output(&ctx, &r);
        assert_eq!(done.exit_code, 0, "{}", done.document);
        let end: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
        assert!(
            (qemicore_opt::Constraint::Bond {
                atoms: [0, 1],
                target: 1.7
            }
            .value(&end)
                - 1.7)
                .abs()
                < 1e-10
        );
        for (atom, end) in r.atoms.iter_mut().zip(end.atoms) {
            atom.position = [end.position.x, end.position.y, end.position.z];
        }
        r.task = Task::Gradient {};
        let (fresh, state) = output(&ctx, &r);
        assert_eq!(fresh.exit_code, 0);
        assert_eq!(
            state["data"]["energy_hartree"],
            doc["data"]["energy_hartree"]
        );
        assert_eq!(
            state["data"]["gradient_hartree_per_bohr"],
            doc["data"]["gradient_hartree_per_bohr"]
        );
        assert_eq!(state["data"]["envelope"], doc["data"]["envelope"]);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn extended_cache_keeps_payload_bytes_and_rejects_coverage_family_and_data_forgery() {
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
    for family in FAMILIES {
        let mut r = request(family);
        for optimize in [false, true] {
            if optimize {
                r.task = Task::Optimize {
                    max_cycles: 64,
                    constraints: vec![Held::Bond {
                        atoms: [0, 1],
                        target: 1.7,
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
            let doc: Value = serde_json::from_str(&hit.document).unwrap();
            assert_eq!(doc["run"]["cached"], true);
        }
    }
    assert_eq!(store.len(&ctx).unwrap(), 8);
    let r = request(Reference::Uhf);
    let p = resolve(&text(&r)).unwrap();
    let (_, good) = output(&ctx, &r);
    for change in 0..7 {
        let mut bad = good.clone();
        match change {
            0 => bad["identity"]["envelope"]["scaled_displacement"] = json!(1024),
            1 => bad["identity"]["algorithm"] = json!(Projector::AnalyticAngularWide.algorithm()),
            2 => {
                bad["identity"]["algorithm"] = json!(
                    Reference::RohfDavidson
                        .algorithm(Projector::AnalyticAngularExtended)
                        .unwrap()
                );
            }
            3 => bad["data"]["envelope"]["scaled_displacement"] = json!(1024),
            4 => {
                bad["data"].as_object_mut().unwrap().remove("envelope");
            }
            5 => {
                bad["data"]["envelope"]
                    .as_object_mut()
                    .unwrap()
                    .remove("exponent_ratio");
            }
            _ => bad["data"]["envelope"] = json!([1_048_576, 512]),
        }
        store.record(&ctx, &p.id, &bad.to_string(), None).unwrap();
        let rejected = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(rejected.exit_code, 2, "{}", rejected.document);
        let doc: Value = serde_json::from_str(&rejected.document).unwrap();
        assert_eq!(doc["content_hash"], p.id);
        assert!(doc["data"].is_null());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_failures_and_late_cancellation_release_memory_and_never_cache() {
    struct Cancel {
        ctx: Ctx,
        solved: AtomicBool,
        rhf: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.solved.store(true, Ordering::SeqCst);
            }
            if (self.rhf
                && self.solved.load(Ordering::SeqCst)
                && p.stage.ends_with("ecp_extended_radial_grid"))
                || matches!(
                    p.detail,
                    Detail::GradientComponent {
                        atom: 1,
                        axis: 0,
                        ..
                    }
                )
            {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    for family in FAMILIES {
        let mut r = request(family);
        let low = Ctx::new().with_memory_limit(64 << 20);
        let (_, doc) = output(&low, &r);
        assert_eq!(doc["error_code"], "MEM_EXCEEDED");
        assert_eq!(doc["content_hash"], resolve(&text(&r)).unwrap().id);
        assert_eq!(low.memory().used(), 0);
        let base = Ctx::new().with_memory_limit(128 << 20);
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            solved: AtomicBool::new(false),
            rhf: matches!(family, Reference::Rhf),
        });
        let cancelled = base.with_progress(sink.clone());
        let mut store = crate::model_store::ModelStore::in_memory(&cancelled).unwrap();
        let result = execute_json_cached(&cancelled, &text(&r), &mut store, None).unwrap();
        assert_eq!(result.exit_code, 130, "{}", result.document);
        assert!(sink.solved.load(Ordering::SeqCst));
        assert_eq!(cancelled.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        assert!(store.is_empty(&ctx).unwrap());
        r.task = Task::Optimize {
            max_cycles: 1,
            constraints: vec![],
        };
        let result = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(result.exit_code, 10, "{}", result.document);
        assert!(store.is_empty(&ctx).unwrap());
        r.atoms[1].position[0] = 10000.;
        let result = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_ne!(result.exit_code, 0);
        assert!(store.is_empty(&ctx).unwrap());
        assert_eq!(ctx.memory().used(), 0);
    }
}
