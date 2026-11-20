//! Public full-valence resource jobs, independent native operators and cache evidence.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str) -> JobSpec {
    let open = matches!(family, "ECP-UHF" | "ECP-ROHF" | "ECP-UKS");
    let mut v = json!({"mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05", "charge":if open {-1} else {0}, "mult":if open {2} else {1}},
        "method":{"method":family,"basis":"LANL2DZ+6-31G"},"task":{"prop":"resource"}});
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("PBE0");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(v).unwrap()
}
fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    let e = r.ecp.as_ref().unwrap();
    let p = e.plan.resource.as_ref().unwrap();
    let raw = e.resource.as_ref().unwrap();
    let r = r.resource.as_ref().unwrap();
    assert_eq!(r.precision.to_bits(), p.precision.to_bits());
    assert!(!r.precision_is_dominant && r.active_space.is_none());
    assert_eq!(r.encodings.len(), 2);
    assert!(r.lambda > 0. && r.queries > 0. && raw.rank > 0);
    assert!(raw.metric_residual < 1e-8 && raw.reconstruction_residual < 1e-7);
    assert!(
        r.budget_omits
            .iter()
            .any(|x| x.contains("ECP transferability"))
    );
    for row in &r.encodings {
        assert!(row.toffolis > 0 && row.logical_qubits > 0);
        assert!(row.factory.is_some());
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            raw.ion_repulsion_hartree.to_bits()
        );
        assert_eq!(offset.core_energy.to_bits(), 0.0_f64.to_bits());
        assert!(
            row.budget
                .as_ref()
                .unwrap()
                .omitted
                .iter()
                .any(|x| x.contains("ECP transferability"))
        );
    }
    assert!(r.encodings[0].coefficient_precision.is_some());
    assert!(r.encodings[1].df_coefficient_precision.is_some());
    assert!(serde_json::to_vec(e).unwrap().len() < 4 << 20);
}

#[test]
fn all_families_and_both_rohf_conventions_keep_actual_reference_and_valence_counts() {
    for family in ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"] {
        for convention in if family == "ECP-ROHF" {
            &["roothaan", "davidson"][..]
        } else {
            &[""][..]
        } {
            let mut spec = job(family);
            if !convention.is_empty() {
                spec.engine.rohf_convention = Some((*convention).into());
            }
            let ctx = Ctx::new();
            let r = execute(&ctx, &spec).unwrap();
            assert_eq!(
                r.status,
                Status::Warn,
                "{family}/{convention}: {:?}",
                r.error
            );
            passed(&r);
            let e = r.ecp.as_ref().unwrap();
            assert_eq!(
                e.plan.physical_electrons as usize,
                e.plan.alpha_electrons + e.plan.beta_electrons + 10
            );
            let mut energy = spec.clone();
            energy.task.prop = "energy".into();
            let classical = execute(&ctx, &energy).unwrap();
            assert_eq!(r.energy, classical.energy);
            assert_eq!(r.diag.iterations, classical.diag.iterations);
            assert!(classical.resource.is_none());
            assert!(classical.ecp.as_ref().unwrap().resource.is_none());
            assert_eq!(
                r.ecp.as_ref().unwrap().ks,
                classical.ecp.as_ref().unwrap().ks
            );
            for workers in [1, 2, 8] {
                let repeated = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| execute(&ctx, &spec).unwrap());
                passed(&repeated);
                assert_eq!(repeated.ecp, r.ecp, "{family}/{convention}/{workers}");
                assert_eq!(
                    repeated.resource, r.resource,
                    "{family}/{convention}/{workers}"
                );
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn a_pruned_reference_frame_is_refused_without_partial_resources() {
    let mut spec = job("ECP-RHF");
    spec.mol.geom = "H 0 0 0\nH 0 0 0.001".into();
    spec.engine.linear_dependency_threshold = Some(1e-4);
    let ctx = Ctx::new();
    let r = execute(&ctx, &spec).unwrap();
    assert_eq!(r.status, Status::Fail);
    let error = r.error.unwrap();
    assert!(
        matches!(&error, qemicore_common::QError::InvalidInput {field,..} if field == "ao2mo.ecp"),
        "{error}"
    );
    assert!(r.ecp.is_none() && r.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn independent_native_mo_norm_factorization_and_sf_cost_match_public_report() {
    use qemicore_resource::encoding::{self, BlockEncoding};
    use qemicore_tensor::dense::Matrix;
    let ctx = Ctx::new();
    let spec = job("ECP-RHF");
    let canonical = canonical_spec(&spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let settings = qemicore_scf::model::extended::Settings {
        envelope: qemicore_scf::model::extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: qemicore_scf::model::Settings {
            convergence: canonical.engine.convergence.unwrap(),
            max_iterations: canonical.engine.max_iterations.unwrap(),
            ..Default::default()
        },
    };
    let reference =
        qemicore_scf::model::extended::run_rhf(&ctx, &mol, pair.basis(), &sites, settings)
            .unwrap()
            .result;
    let h = qemicore_corr::ao2mo::ecp::assemble(
        &ctx,
        &pair,
        &reference.model.hamiltonian,
        &reference.scf.coefficients,
    )
    .unwrap();
    let n = h.one_body().rows();
    let lambda = qemicore_resource::hamiltonian::lambda(h.one_body(), h.two_body()).unwrap();
    let factors = qemicore_ints::cholesky::decompose(
        &ctx,
        h.two_body(),
        n,
        canonical.engine.cholesky_threshold.unwrap(),
    )
    .unwrap();
    let mut vectors: Vec<_> = factors
        .vectors
        .chunks_exact(n * n)
        .map(|v| Matrix::from_col_major(n, n, v.to_vec()).unwrap())
        .collect();
    for v in &mut vectors {
        for p in 0..n {
            for q in 0..p {
                let value = 0.5 * v.get(p, q) + 0.5 * v.get(q, p);
                v.set(p, q, value);
                v.set(q, p, value);
            }
        }
    }
    let corrected = encoding::corrected_one_body(h.one_body(), h.two_body()).unwrap();
    let sf = encoding::lambda_single(&corrected, &vectors).unwrap();
    let cost = encoding::SingleFactorization { rank: factors.rank }
        .cost(&encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: sf.total(),
            precision: canonical.task.precision.unwrap(),
            coefficient_bits: 10,
        })
        .unwrap();
    let r = execute(&ctx, &spec).unwrap();
    passed(&r);
    let report = r.resource.as_ref().unwrap();
    assert_eq!(report.lambda.to_bits(), lambda.total().to_bits());
    assert_eq!(report.encodings[0].lambda.to_bits(), sf.total().to_bits());
    assert_eq!(report.encodings[0].toffolis, cost.toffolis);
    assert_eq!(report.encodings[0].logical_qubits, cost.logical_qubits);
    assert_eq!(
        r.ecp.as_ref().unwrap().resource.as_ref().unwrap().rank,
        factors.rank
    );
    assert!((mol.nuclear_repulsion().unwrap() - h.ion_repulsion()).abs() > 1.);
    assert!(
        qemicore_common::report::markdown::render(&r)
            .unwrap()
            .contains("Full-valence resource Hamiltonian")
    );
}

#[test]
fn canonical_controls_are_explicit_distinct_and_unimplemented_controls_refused() {
    let spec = job("ECP-RHF");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let mut provisional = canonical.clone();
    provisional.method.ecp.as_mut().unwrap().convention =
        "native-paired-full-valence-resource/1".into();
    assert!(canonical_spec(&provisional).is_err());
    let key = canonical.content_hash().unwrap();
    for (path, value) in [
        ("/task/precision", json!(0.002)),
        ("/engine/cholesky_threshold", json!(1e-7)),
        ("/task/encoding/coefficient_bits", json!(12)),
        ("/task/encoding/rotation_bits", json!(20)),
    ] {
        let mut v = serde_json::to_value(&canonical).unwrap();
        *v.pointer_mut(path).unwrap() = value;
        let changed: JobSpec = serde_json::from_value(v).unwrap();
        assert_ne!(
            canonical_spec(&changed).unwrap().content_hash().unwrap(),
            key
        );
    }
    for patch in [
        json!({"task":{"encoding":{"coefficient_bits":0}}}),
        json!({"task":{"encoding":{"rotation_bits":2}}}),
        json!({"task":{"encoding":{"joint_allocation":true}}}),
        json!({"task":{"precision":0.}}),
        json!({"engine":{"cholesky_threshold":0.}}),
        json!({"task":{"active_space":{"orbitals":2,"electrons":3}}}),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        for (k, obj) in patch.as_object().unwrap() {
            for (field, value) in obj.as_object().unwrap() {
                v[k][field] = value.clone();
            }
        }
        let bad = serde_json::from_value::<JobSpec>(v);
        assert!(bad.is_err() || canonical_spec(&bad.unwrap()).is_err());
    }
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["ecp"]["resource"]["encodings"], json!(["SF", "DF"]));
}

#[test]
fn exact_short_parent_and_cached_admission_are_complete() {
    use qemicore_workflow::store::{self, SqliteStore};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family);
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&r);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let r = execute(&ctx, &spec).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.resource.is_none() && r.ecp.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(parent.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        let r = execute(&short, &spec).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.resource.is_none() && r.ecp.is_none());
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn mandatory_cache_replay_covers_raw_and_encoding_evidence() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family);
        let ctx = Ctx::new();
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&clean);
        let doc = serde_json::to_value(&clean).unwrap();
        for (path, value) in [
            ("/ecp/resource/operator_hash", json!("wrong")),
            ("/ecp/resource/ion_repulsion_hartree", json!(99.)),
            ("/ecp/resource/frame_hash", json!("wrong")),
            ("/ecp/resource/factors_hash", json!("wrong")),
            ("/ecp/resource/raw_factors_hash", json!("wrong")),
            ("/ecp/resource/factor_symmetry_change", json!(1.)),
            ("/ecp/plan/resource/frame", json!("beta")),
            ("/resource/lambda", json!(99.)),
            ("/resource/encodings/0/toffolis", json!(1)),
            (
                "/resource/encodings/1/energy_offset/nuclear_repulsion",
                json!(99.),
            ),
        ] {
            let mut v = doc.clone();
            *v.pointer_mut(path).unwrap() = value;
            db.record(&key, &serde_json::from_value(v).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&fresh);
            assert!(!fresh.run.cached, "{family}/{path}");
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
        }
        let mut bad = clean.clone();
        bad.resource.as_mut().unwrap().lambda += 1.;
        db.record(&key, &bad, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn entry_exit_cancellation_publishes_no_partial_resource_or_reference() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            let edge = if self.leave {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if p.stage.ends_with("ecp/resource") && edge {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["ECP-RHF", "ECP-RKS"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let r = execute(&ctx, &job(family)).unwrap();
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(watch.fired.load(Ordering::SeqCst));
            assert!(r.ecp.is_none() && r.resource.is_none());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn workers_and_owned_custom_functional_keep_identical_scientific_reports() {
    let mut spec = job("ECP-RKS");
    let mut v = serde_json::to_value(&spec).unwrap();
    v["method"].as_object_mut().unwrap().remove("functional");
    // Reuse the supported public composition syntax through an actual canonical KS request.
    v["method"]["xc"] =
        json!({"label":"custom", "exact":0.23, "terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
    spec = serde_json::from_value(v).unwrap();
    let base = execute(&Ctx::new(), &spec).unwrap();
    passed(&base);
    for n in [1, 2, 8] {
        let r = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &spec).unwrap());
        passed(&r);
        assert_eq!(r.resource, base.resource);
        assert_eq!(r.ecp, base.ecp);
        assert_eq!(r.energy, base.energy);
    }
}

#[test]
fn one_scf_empty_beta_and_requested_widths_are_preserved() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(AtomicUsize);
    impl ProgressSink for Count {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    for family in ["ECP-RHF", "ECP-UKS"] {
        let mut spec = job(family);
        if family == "ECP-UKS" {
            spec.mol.charge = 1;
        }
        spec.task.encoding = Some(qemicore_common::schema::job::EncodingSpec {
            coefficient_bits: Some(12),
            rotation_bits: Some(20),
            ..Default::default()
        });
        let counter = Arc::new(Count(AtomicUsize::new(0)));
        let ctx = Ctx::new().with_progress(counter.clone());
        let r = execute(&ctx, &spec).unwrap();
        passed(&r);
        assert_eq!(counter.0.load(Ordering::SeqCst), r.diag.iterations as usize);
        if family == "ECP-UKS" {
            assert_eq!(r.ecp.as_ref().unwrap().plan.beta_electrons, 0);
        }
        for row in &r.resource.as_ref().unwrap().encodings {
            assert_eq!(row.coefficient_bits, Some(12));
        }
        assert_eq!(
            r.resource.as_ref().unwrap().encodings[1].rotation_bits,
            Some(20)
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn uhf_hamiltonian(ctx: &Ctx, spec: &JobSpec) -> qemicore_corr::ao2mo::ecp::Hamiltonian {
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, -1, 2).unwrap();
    let pair = qemicore_basis::ecp_library::build(ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let settings = qemicore_scf::model::extended::Settings {
        envelope: qemicore_scf::model::extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: qemicore_scf::model::Settings {
            convergence: spec.engine.convergence.unwrap(),
            max_iterations: spec.engine.max_iterations.unwrap(),
            ..Default::default()
        },
    };
    let reference =
        qemicore_scf::model::extended::run_uhf(ctx, &mol, pair.basis(), &sites, settings)
            .unwrap()
            .result;
    qemicore_corr::ao2mo::ecp::assemble(
        ctx,
        &pair,
        &reference.model().hamiltonian,
        &reference.alpha().coefficients,
    )
    .unwrap()
}

#[test]
fn uhf_roundoff_projection_is_explicit_and_in_the_actual_operator_budget() {
    use qemicore_tensor::{dense::Matrix, linalg::eigh};
    let ctx = Ctx::new();
    let spec = canonical_spec(&job("ECP-UHF")).unwrap();
    let h = uhf_hamiltonian(&ctx, &spec);
    let n = h.one_body().rows();
    let factors = qemicore_ints::cholesky::decompose(
        &ctx,
        h.two_body(),
        n,
        spec.engine.cholesky_threshold.unwrap(),
    )
    .unwrap();
    let mut vectors = Vec::new();
    let mut maximum_change = 0.0_f64;
    for (l, values) in factors.vectors.chunks_exact(n * n).enumerate() {
        let raw = Matrix::from_col_major(n, n, values.to_vec()).unwrap();
        let mut symmetric = raw.clone();
        for p in 0..n {
            for q in 0..p {
                let value = 0.5 * raw.get(p, q) + 0.5 * raw.get(q, p);
                maximum_change = maximum_change
                    .max((value - raw.get(p, q)).abs())
                    .max((value - raw.get(q, p)).abs());
                symmetric.set(p, q, value);
                symmetric.set(q, p, value);
            }
        }
        let (eigenvalues, rotation) = eigh(&ctx, &symmetric).unwrap();
        let mut residual = 0.0_f64;
        for p in 0..n {
            for q in 0..n {
                let reconstructed: f64 = (0..n)
                    .map(|k| rotation.get(p, k) * eigenvalues[k] * rotation.get(q, k))
                    .sum();
                residual = residual.max((reconstructed - symmetric.get(p, q)).abs());
            }
        }
        assert!(residual < 1e-11, "factor {l}: {residual}");
        vectors.push(symmetric);
    }
    assert!(maximum_change > 0. && maximum_change < 1e-9);
    let mut reconstructed = Vec::new();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    reconstructed.push(vectors.iter().map(|v| v.get(p, q) * v.get(r, s)).sum());
                }
            }
        }
    }
    let expected =
        qemicore_resource::budget::factorization(h.two_body(), &reconstructed, n).unwrap();
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    let raw = result.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    assert_eq!(
        raw.factor_symmetry_change.to_bits(),
        maximum_change.to_bits()
    );
    assert_ne!(raw.raw_factors_hash, raw.factors_hash);
    assert_eq!(
        result
            .resource
            .as_ref()
            .unwrap()
            .budget
            .as_ref()
            .unwrap()
            .terms
            .iter()
            .find(|t| t.kind == qemicore_common::schema::error_term::TermKind::Factorization)
            .unwrap(),
        &expected
    );
}
