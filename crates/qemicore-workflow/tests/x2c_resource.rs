//! Same native HF/KS reference, explicit full-space operator and resource costs.
#[path = "x2c_resource/active.rs"]
mod active;
#[path = "x2c_resource/correction.rs"]
mod correction;
#[path = "x2c_resource/enclosed.rs"]
mod enclosed;
#[path = "x2c_resource/safety.rs"]
mod safety;
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan_with_ctx, settings::canonical_spec};
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const FAMILIES: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];
fn job(family: &str, finite: bool, direct: bool) -> JobSpec {
    let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
    let mut v = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4","charge":i32::from(!open),"mult":if open {2}else{1}},
        "method":{"method":family,"basis":"STO-3G"},"task":{"prop":"resource"},
        "engine":{"convergence":1e-12,"max_iterations":256,"fock":if direct {"direct"}else{"dense"}}});
    if finite {
        v["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.4,0.7]});
    }
    if family.ends_with("KS") {
        v["method"]["functional"] = json!(if finite { "PBE0" } else { "SVWN" });
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

#[derive(Default)]
struct Count(AtomicUsize);
impl ProgressSink for Count {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::Enter)
            && ["scf/x2c/rhf", "scf/x2c/uhf", "scf/x2c/rohf", "scf/x2c/ks"]
                .iter()
                .any(|s| p.stage.ends_with(s))
        {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}
fn success(ctx: &Ctx, s: &JobSpec) -> CalcResult {
    let count = Arc::new(Count::default());
    let r = execute(&ctx.clone().with_progress(count.clone()), s).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert_eq!(count.0.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
    assert!(r.resource.is_some() && r.x2c.as_ref().unwrap().resource.is_some());
    r
}

#[test]
fn all_families_nuclei_and_builds_match_native_costs_without_changing_classical_outputs() {
    for family in FAMILIES {
        for finite in [false, true] {
            for direct in [false, true] {
                let mut s = job(family, finite, direct);
                let conventions = if family == "X2C-ROHF" {
                    vec![Some("roothaan"), Some("davidson")]
                } else {
                    vec![None]
                };
                for convention in conventions {
                    s.engine.rohf_convention = convention.map(Into::into);
                    let r = success(&Ctx::new(), &s);
                    let mut plain = s.clone();
                    plain.task.prop = "energy".into();
                    let old = execute(&Ctx::new(), &plain).unwrap();
                    assert_eq!(old.status, Status::Warn);
                    assert_eq!(r.energy, old.energy);
                    assert_eq!(r.unc, old.unc);
                    assert_eq!(r.diag, old.diag);
                    let mut x = r.x2c.clone().unwrap();
                    x.resource = None;
                    x.plan.resource = None;
                    assert_eq!(Some(x), old.x2c);
                    assert_ne!(r.run.id, old.run.id);
                    let native = native_h(&Ctx::new(), &s);
                    check_costs(&r, &native);
                    let text = qemicore_common::report::markdown::render(&r).unwrap();
                    assert!(text.contains("X2C full-space resource Hamiltonian"));
                }
            }
        }
    }
}

fn native_h(ctx: &Ctx, s: &JobSpec) -> qemicore_corr::ao2mo::x2c::Hamiltonian {
    use qemicore_common::units::Length;
    use qemicore_scf::x2c as native;
    let m = qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap();
    let b = qemicore_basis::BasisSet::build(&s.method.basis, &m).unwrap();
    let nuclei = if s.method.nuclei.is_some() {
        native::NuclearModel::Gaussian(
            native::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.7)])
                .unwrap(),
        )
    } else {
        native::NuclearModel::Point
    };
    let settings = native::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct: s.engine.fock.as_deref() == Some("direct"),
        ..Default::default()
    };
    let assemble = |c| qemicore_corr::ao2mo::x2c::assemble(ctx, &m, &b, &nuclei, c).unwrap();
    match s.method.method.as_str() {
        "X2C-RHF" => assemble(
            native::run_rhf_with_nuclei(ctx, &m, &b, settings, &nuclei)
                .unwrap()
                .coefficients(),
        ),
        "X2C-UHF" => assemble(
            &native::run_uhf_with_nuclei(ctx, &m, &b, settings, &nuclei)
                .unwrap()
                .alpha()
                .coefficients,
        ),
        "X2C-ROHF" => assemble(
            native::run_rohf_with_nuclei(
                ctx,
                &m,
                &b,
                settings,
                if s.engine.rohf_convention.as_deref() == Some("davidson") {
                    qemicore_scf::rohf::Convention::Davidson
                } else {
                    qemicore_scf::rohf::Convention::Roothaan
                },
                &nuclei,
            )
            .unwrap()
            .coefficients(),
        ),
        _ => {
            let f: Box<dyn qemicore_dft::functional::Functional> = if s.method.nuclei.is_some() {
                Box::new(qemicore_dft::functional::pbe::Pbe0)
            } else {
                Box::new(qemicore_dft::functional::lda::Svwn)
            };
            let r = qemicore_dft::x2c::run_with_nuclei(
                ctx,
                &m,
                &b,
                settings,
                if s.method.method == "X2C-RKS" {
                    native::ks::Spin::Restricted
                } else {
                    native::ks::Spin::Unrestricted
                },
                f,
                qemicore_dft::grid::GridSettings {
                    radial: 12,
                    angular_degree: 9,
                    prune: false,
                },
                &nuclei,
            )
            .unwrap();
            assemble(&r.state.alpha().coefficients)
        }
    }
}

#[test]
fn multi_orbital_lithium_hydride_resources_preserve_full_all_electron_frames() {
    for (family, basis) in [
        ("X2C-RHF", "6-31G"),
        ("X2C-ROHF", "STO-3G"),
        ("X2C-RKS", "STO-3G"),
    ] {
        for finite in [false, true] {
            let mut s = job(family, finite, true);
            s.mol.geom = "Li 0 0 0\nH 0.1 -0.05 1.6".into();
            s.mol.charge = i32::from(family == "X2C-ROHF");
            s.method.basis = basis.into();
            let p = plan_with_ctx(&Ctx::new(), &s).unwrap();
            let r = success(&Ctx::new().with_memory_limit(p.memory.required_bytes), &s);
            let h = native_h(&Ctx::new(), &s);
            assert!(h.one_body().rows() > 2);
            assert_eq!(
                h.occupation().total(),
                if family == "X2C-ROHF" { 3 } else { 4 }
            );
            check_costs(&r, &h);
        }
    }
}

fn check_costs(r: &CalcResult, h: &qemicore_corr::ao2mo::x2c::Hamiltonian) {
    use qemicore_resource::encoding::{self, BlockEncoding};
    use qemicore_tensor::dense::Matrix;
    let ctx = Ctx::new();
    let x = r.x2c.as_ref().unwrap();
    let plan = x.plan.resource.as_ref().unwrap();
    let meta = x.resource.as_ref().unwrap();
    let got = r.resource.as_ref().unwrap();
    let expected = qemicore_resource::hamiltonian::lambda(h.one_body(), h.two_body()).unwrap();
    assert!((got.lambda - expected.total()).abs() < 2e-12);
    assert_eq!(
        meta.nuclear_repulsion_hartree.to_bits(),
        h.nuclear_repulsion().to_bits()
    );
    assert_eq!(meta.alpha_electrons, h.occupation().alpha);
    assert_eq!(meta.beta_electrons, h.occupation().beta);
    assert!(!got.precision_is_dominant);
    assert!(
        got.budget
            .as_ref()
            .unwrap()
            .omitted
            .iter()
            .any(|s| s.contains("SF-X2C-1e"))
    );
    let chol =
        qemicore_ints::cholesky::decompose(&ctx, h.two_body(), h.one_body().rows(), plan.threshold)
            .unwrap();
    let n = h.one_body().rows();
    let vectors: Vec<_> = chol
        .vectors
        .chunks_exact(n * n)
        .map(|v| {
            let mut w = Matrix::square(n);
            for p in 0..n {
                for q in 0..n {
                    w.set(p, q, 0.5 * v[p * n + q] + 0.5 * v[q * n + p]);
                }
            }
            w
        })
        .collect();
    let t = encoding::corrected_one_body(h.one_body(), h.two_body()).unwrap();
    let df = encoding::double_factorize(&ctx, &vectors, plan.threshold).unwrap();
    let norms = [
        encoding::lambda_single(&t, &vectors).unwrap(),
        encoding::lambda_double(&ctx, &t, &df).unwrap(),
    ];
    assert_eq!(got.encodings.len(), 2);
    for (i, norm) in norms.iter().enumerate() {
        let inputs = encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: norm.total(),
            precision: plan.precision,
            coefficient_bits: plan.coefficient_bits,
        };
        let expected = if i == 0 {
            encoding::SingleFactorization { rank: chol.rank }
                .cost(&inputs)
                .unwrap()
        } else {
            encoding::DoubleFactorization {
                rank: df.rank,
                eigenvectors: df.eigenvectors,
                rotation_bits: plan.rotation_bits,
            }
            .cost(&inputs)
            .unwrap()
        };
        let row = &got.encodings[i];
        assert_eq!(row.toffolis, expected.toffolis);
        assert_eq!(row.logical_qubits, expected.logical_qubits);
        assert!((row.lambda - norm.total()).abs() < 2e-12);
        assert_eq!(
            row.energy_offset
                .as_ref()
                .unwrap()
                .nuclear_repulsion
                .to_bits(),
            h.nuclear_repulsion().to_bits()
        );
        assert!(
            row.budget
                .as_ref()
                .unwrap()
                .omitted
                .iter()
                .any(|s| s.contains("SF-X2C-1e"))
        );
    }
    assert!(got.encodings[0].coefficient_precision.is_some());
    assert!(got.encodings[1].df_coefficient_precision.is_some());
    assert_eq!(
        meta.report_hash,
        qemicore_common::hash::content_hash(got, "x2c-resource-report/1")
            .unwrap()
            .to_string()
    );
}

#[test]
fn resource_controls_change_only_resource_identity_and_leave_electronic_hashes_fixed() {
    let s = job("X2C-RHF", false, false);
    let a = success(&Ctx::new(), &s);
    let mut changed = s.clone();
    changed.task.precision = Some(2e-3);
    changed.engine.cholesky_threshold = Some(1e-7);
    changed.task.encoding = Some(qemicore_common::schema::job::EncodingSpec {
        coefficient_bits: Some(12),
        rotation_bits: Some(18),
        ..Default::default()
    });
    let b = success(&Ctx::new(), &changed);
    assert_eq!(a.energy, b.energy);
    assert_eq!(a.unc, b.unc);
    let (ax, bx) = (a.x2c.unwrap(), b.x2c.unwrap());
    assert_eq!(ax.hamiltonian_hash, bx.hamiltonian_hash);
    let (ar, br) = (ax.resource.unwrap(), bx.resource.unwrap());
    assert_eq!(ar.operator_hash, br.operator_hash);
    assert_eq!(ar.frame_hash, br.frame_hash);
    assert_ne!(ar.report_hash, br.report_hash);
    assert_ne!(a.run.id, b.run.id);
    assert_ne!(a.resource, b.resource);
    let mut alias = s.clone();
    alias.task.prop = "RESOURCE".into();
    assert_eq!(canonical_spec(&alias).unwrap(), canonical_spec(&s).unwrap());
    let c = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&c).unwrap(), c);
}

#[test]
fn custom_pruned_ks_empty_beta_and_worker_bits_preserve_actual_reference() {
    for family in FAMILIES {
        let mut s = job(family, true, true);
        if matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS") {
            s.mol.charge = 2;
        }
        if family.ends_with("KS") {
            let mut v = serde_json::to_value(&s).unwrap();
            v["method"]["functional"] = json!("");
            v["method"]["xc"] =
                json!({"label":"PBE0","exact":0.23,"terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
            v["engine"]["grid"]["prune"] = json!(true);
            s = JobSpec::from_json(&v.to_string()).unwrap();
        }
        let mut expected = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let r = pool.install(|| success(&Ctx::new(), &s));
            let bits = serde_json::to_vec(&(&r.energy, &r.x2c, &r.resource, &r.unc)).unwrap();
            if let Some(expected) = &expected {
                assert_eq!(&bits, expected);
            }
            expected = Some(bits);
            let mut plain = s.clone();
            plain.task.prop = "energy".into();
            let old = execute(&Ctx::new(), &plain).unwrap();
            assert_eq!(r.energy, old.energy);
            assert_eq!(r.unc, old.unc);
            if s.mol.charge == 2 {
                assert_eq!(r.x2c.unwrap().resource.unwrap().beta_electrons, 0);
            }
        }
    }
}
