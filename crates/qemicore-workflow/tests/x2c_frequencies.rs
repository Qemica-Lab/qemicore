//! Public scalar-X2C Hessians must be the retained native model, not ordinary HF.
#[path = "x2c_frequencies/infrared.rs"]
mod infrared;
#[path = "x2c_frequencies/infrared_safety.rs"]
mod infrared_safety;
#[path = "x2c_frequencies/on_axis.rs"]
mod on_axis;
#[path = "x2c_frequencies/safety.rs"]
mod safety;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan_with_ctx, settings::canonical_spec};
use serde_json::json;

const FAMILIES: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];
fn job(family: &str, finite: bool, direct: bool) -> JobSpec {
    let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
    let mut v = json!({"mol":{"geom":if open {"Li -0.3175063265418 0.0529177210903 -0.1058354421806\nH 0.8996012585351 -0.1058354421806 0.1587531632709"}else{"He -0.3175063265418 0.0529177210903 -0.1058354421806\nH 0.8996012585351 -0.1058354421806 0.1587531632709"},"charge":1,"mult":if open {2}else{1}},
        "method":{"method":family,"basis":"STO-3G"},"task":{"prop":"frequencies"},
        "engine":{"convergence":1e-12,"max_iterations":256,"fock":if direct {"direct"}else{"dense"}}});
    if finite {
        v["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.1]});
    }
    if family.ends_with("KS") {
        v["method"]["functional"] = json!(if finite { "PBE0" } else { "SVWN" });
        v["engine"]["grid"] = json!({"radial":24,"angular_degree":11,"prune":false});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn success(ctx: &Ctx, s: &JobSpec) -> CalcResult {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count {
        scf: AtomicUsize,
        dipole: AtomicUsize,
    }
    impl ProgressSink for Count {
        fn emit(&self, p: &Progress) {
            if ["scf/x2c/rhf", "scf/x2c/uhf", "scf/x2c/rohf", "scf/x2c/ks"]
                .iter()
                .any(|s| p.stage.ends_with(s))
                && matches!(p.detail, Detail::Enter)
            {
                self.scf.fetch_add(1, Ordering::SeqCst);
            }
            if p.stage.ends_with("x2c-dipole-response/evaluate")
                && matches!(p.detail, Detail::Enter)
            {
                self.dipole.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    let count = Arc::new(Count {
        scf: AtomicUsize::new(0),
        dipole: AtomicUsize::new(0),
    });
    let observed = ctx.clone().with_progress(count.clone());
    let r = execute(&observed, s).unwrap();
    assert_eq!(r.status, Status::Warn, "{}: {:?}", s.method.method, r.error);
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        count.scf.load(Ordering::SeqCst),
        1,
        "one actual SCF, not just a reported count"
    );
    let positive = r
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic
        .wavenumbers
        .iter()
        .filter(|w| **w > 0.)
        .count();
    assert_eq!(
        count.dipole.load(Ordering::SeqCst),
        if s.engine.ir_response.is_some() {
            positive
        } else {
            0
        }
    );
    r
}

#[test]
fn every_family_nucleus_build_and_rohf_convention_matches_its_native_hessian() {
    for family in FAMILIES {
        for finite in [false, true] {
            for direct in [false, true] {
                for convention in ["roothaan", "davidson"]
                    .into_iter()
                    .take(if family == "X2C-ROHF" { 2 } else { 1 })
                {
                    let mut s = job(family, finite, direct);
                    if family == "X2C-ROHF" {
                        s.engine.rohf_convention = Some(convention.into());
                    }
                    let ctx = Ctx::new();
                    let got = success(&ctx, &s);
                    let h = &got
                        .x2c
                        .as_ref()
                        .unwrap()
                        .frequencies
                        .as_ref()
                        .unwrap()
                        .harmonic;
                    compare_native(&ctx, &s, &got, finite, direct);
                    assert_eq!(h.reference, family);
                    assert_eq!(
                        (
                            h.scf_evaluations,
                            h.response_evaluations,
                            h.mixed_evaluations
                        ),
                        (1, 6, 21)
                    );
                    assert_eq!(
                        h.reference_energy_hartree.to_bits(),
                        got.energy.total.to_bits()
                    );
                    assert!(got.warnings.iter().any(|w| w.code == "FREQ_NOT_STATIONARY"));
                    assert!(
                        got.unc
                            .omitted
                            .iter()
                            .any(|s| s.contains("frequency errors"))
                    );
                    assert_eq!(
                        CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                        got.x2c
                    );
                    assert!(
                        qemicore_common::report::markdown::render(&got)
                            .unwrap()
                            .contains("Native X2C analytic harmonic")
                    );
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
    }
}

fn native_inputs(
    s: &JobSpec,
    finite: bool,
    direct: bool,
) -> (
    qemicore_mol::Molecule,
    qemicore_basis::BasisSet,
    qemicore_scf::x2c::NuclearModel,
    qemicore_scf::x2c::Settings,
) {
    use qemicore_scf::x2c;
    let mol = qemicore_mol::io::parse(
        &s.mol.geom,
        qemicore_mol::io::Format::classify(&s.mol.geom).unwrap(),
        s.mol.charge,
        s.mol.mult,
    )
    .unwrap();
    let basis = qemicore_basis::BasisSet::build(&s.method.basis, &mol).unwrap();
    let nuclei = if finite {
        x2c::NuclearModel::Gaussian(
            x2c::GaussianNuclei::from_rms_radii(&[qemicore_common::units::Length::bohr(0.1); 2])
                .unwrap(),
        )
    } else {
        x2c::NuclearModel::Point
    };
    let settings = x2c::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct,
        ..x2c::Settings::default()
    };

    (mol, basis, nuclei, settings)
}
fn compare_native(ctx: &Ctx, s: &JobSpec, got: &CalcResult, finite: bool, direct: bool) {
    use qemicore_scf::x2c::{self, response};
    let family = s.method.method.as_str();
    let h = &got
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let (mol, basis, nuclei, settings) = native_inputs(s, finite, direct);
    macro_rules! check {
        ($r:expr) => {{
            let r = $r.unwrap();
            let native = r.hessian(ctx).unwrap();
            assert_eq!(
                got.energy.total.to_bits(),
                r.state().energy_total().to_bits()
            );
            assert_eq!(h.gradient_hartree_per_bohr, native.gradient);
            assert_eq!(h.response_iterations, native.iterations);
            assert_eq!(h.response_residuals, native.residuals);
            for i in 0..6 {
                for j in 0..6 {
                    assert_eq!(
                        h.hessian_hartree_per_bohr2[i][j].to_bits(),
                        native.matrix.get(i, j).to_bits()
                    );
                }
            }
            let modes = qemicore_opt::vibrations::run(ctx, &mol, &native.matrix).unwrap();
            assert_eq!(h.wavenumbers, modes.wavenumbers);
        }};
    }
    match family {
        "X2C-RHF" => check!(response::Reference::new(
            ctx, &mol, &basis, settings, &nuclei
        )),
        "X2C-UHF" => check!(response::unrestricted::Reference::new(
            ctx, &mol, &basis, settings, &nuclei
        )),
        "X2C-ROHF" => check!(response::restricted_open::Reference::new(
            ctx,
            &mol,
            &basis,
            settings,
            if s.engine.rohf_convention.as_deref() == Some("davidson") {
                qemicore_scf::rohf::Convention::Davidson
            } else {
                qemicore_scf::rohf::Convention::Roothaan
            },
            &nuclei
        )),
        _ => {
            let grid = qemicore_dft::grid::MolecularGrid::build(
                ctx,
                &mol,
                qemicore_dft::grid::GridSettings {
                    radial: 24,
                    angular_degree: 11,
                    prune: false,
                },
            )
            .unwrap();
            let functional: Box<dyn qemicore_dft::functional::Functional> = if finite {
                Box::new(qemicore_dft::functional::pbe::Pbe0)
            } else {
                Box::new(qemicore_dft::functional::lda::Svwn)
            };
            check!(qemicore_dft::x2c::response::Reference::new_second_order(
                ctx,
                &mol,
                &basis,
                settings,
                if family == "X2C-RKS" {
                    x2c::ks::Spin::Restricted
                } else {
                    x2c::ks::Spin::Unrestricted
                },
                functional,
                grid,
                &nuclei
            ));
        }
    }
}

#[test]
fn masses_change_only_modes_and_atomic_cases_have_no_spurious_vibrations() {
    let ctx = Ctx::new();
    let mut s = job("X2C-RHF", true, false);
    let original = success(&ctx, &s);
    let h = &original
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let masses: Vec<_> = h.normal_modes.masses_u.iter().map(|m| 4. * m).collect();
    s.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(masses),
        ..Default::default()
    });
    let scaled = success(&ctx, &s);
    let changed = &scaled
        .x2c
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(
        h.hessian_hartree_per_bohr2,
        changed.hessian_hartree_per_bohr2
    );
    assert_eq!(
        h.gradient_hartree_per_bohr,
        changed.gradient_hartree_per_bohr
    );
    assert_eq!(original.energy, scaled.energy);
    assert_eq!(
        original.x2c.as_ref().unwrap().hamiltonian_hash,
        scaled.x2c.as_ref().unwrap().hamiltonian_hash
    );
    assert!((h.wavenumbers[0] / 2. - changed.wavenumbers[0]).abs() < 1e-8);
    assert_ne!(original.run.id, scaled.run.id);
    for family in FAMILIES {
        let mut s = job(family, false, false);
        s.mol.geom = "He 0.2 -0.1 0.3".into();
        s.mol.charge =
            i32::from(family == "X2C-UHF" || family == "X2C-ROHF" || family == "X2C-UKS");
        let r = success(&ctx, &s);
        let f = r.x2c.unwrap().frequencies.unwrap();
        assert!(f.harmonic.wavenumbers.is_empty());
        assert_eq!(
            f.harmonic.zero_point_energy.abs().to_bits(),
            0_f64.to_bits()
        );
    }
}

#[test]
fn canonical_identity_refuses_ignored_controls_and_preserves_custom_functionals() {
    let s = job("X2C-RHF", false, false);
    let canonical = canonical_spec(&s).unwrap();
    assert_eq!(
        canonical.engine.hessian_response.as_deref(),
        Some("analytic")
    );
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let mut alias = s.clone();
    alias.task.prop = "FREQUENCIES".into();
    alias.engine.hessian_response = Some("ANALYTIC".into());
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(JobSpec::from_toml(&s.to_toml().unwrap()).unwrap(), s);
    for (field, value) in [
        ("hessian_response", json!("finite-difference")),
        ("hessian_step", json!(0.001)),
        ("ir_response", json!("finite-difference")),
        ("raman_step", json!(0.001)),
        // A temperature now requests thermochemistry; rotor controls stay refused.
        ("thermo", json!({"rotors":[]})),
        ("thermo", json!({"masses_u":[0.,1.]})),
    ] {
        let mut v = serde_json::to_value(&s).unwrap();
        v["engine"][field] = value;
        if let Ok(bad) = JobSpec::from_json(&v.to_string()) {
            assert!(canonical_spec(&bad).is_err(), "{field}");
        }
    }
    let mut s = job("X2C-RKS", true, true);
    s.method.functional.clear();
    let mut v = serde_json::to_value(&s).unwrap();
    v["method"]["xc"] = json!({"label":"PBE0","exact":0.2,"terms":[[0.6,"pbe-x"],[0.7,"pbe-c"]]});
    let a = JobSpec::from_json(&v.to_string()).unwrap();
    v["method"]["xc"]["exact"] = json!(0.6);
    let b = JobSpec::from_json(&v.to_string()).unwrap();
    let ra = success(&Ctx::new(), &a);
    let rb = success(&Ctx::new(), &b);
    assert_ne!(ra.run.id, rb.run.id);
    assert_ne!(ra.x2c.unwrap().frequencies, rb.x2c.unwrap().frequencies);
}
