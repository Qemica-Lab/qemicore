use super::*;
use crate::settings::canonical_spec;
use serde_json::json;

fn job() -> JobSpec {
    JobSpec::from_json(&json!({
        "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method":{"method":"RHF","basis":"STO-3G"}, "task":{"prop":"frequencies"},
        "engine":{"thermo":{"temperature":300.0,"rotors":[{
            "mode":0,"inertia_au":1000.0,"offset_hartree":0.003,
            "coefficients_hartree":[],"symmetry":1,"cutoffs":[4,8,16,32],
            "tolerances":{"energy_hartree":1e-10,"entropy_hartree_per_kelvin":1e-12,
                "heat_capacity_hartree_per_kelvin":1e-12,"log_partition":1e-9,"tail_ratio":1e-10}
        }]}}
    }).to_string()).unwrap()
}

#[test]
fn supplied_rotor_electronic_detection_is_admitted_and_cancellation_propagates() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("symmetry/electronic") && matches!(p.detail, Detail::Leave { .. })
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = canonical_spec(&job()).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let work = native_workspace(&Ctx::new(), &spec, &mol).unwrap();
    assert!(work >= symmetry::electronic_workspace_bytes(mol.len()).unwrap());
    let root = Ctx::new().with_memory_limit(OWNED_BYTES + work);
    let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
    assert_eq!(
        evaluate(
            &ctx,
            &spec,
            &mol,
            &[40., 1200., 3100.],
            conditions(&spec).unwrap(),
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
}

fn models(spec: &mut JobSpec) -> &mut Vec<RotorSpec> {
    spec.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotors
        .as_mut()
        .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-14, "{a} vs {b}");
}

#[test]
fn canonical_models_sort_normalize_roundtrip_and_preserve_empty_identity() {
    let mut spec = job();
    let mut second = models(&mut spec)[0].clone();
    second.mode = 1;
    models(&mut spec).insert(0, second);
    models(&mut spec)[1].offset_hartree = -0.;
    models(&mut spec)[1].coefficients_hartree = vec![[-0., 0.], [0., -0.]];
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    let r = request(&canonical).unwrap();
    assert_eq!(r[0].mode, 0);
    assert_eq!(r[0].offset_hartree.to_bits(), 0.0_f64.to_bits());
    assert!(r[0].coefficients_hartree.is_empty());
    models(&mut spec).reverse();
    assert_eq!(canonical_spec(&spec).unwrap(), canonical);
    models(&mut spec).clear();
    let empty = canonical_spec(&spec).unwrap();
    spec.engine.thermo.as_mut().unwrap().rotors = None;
    assert_eq!(canonical_spec(&spec).unwrap(), empty);
    assert!(
        serde_json::to_value(empty).unwrap()["engine"]["thermo"]
            .get("rotors")
            .is_none()
    );
}

#[test]
fn strict_controls_and_domain_errors_are_refused_before_dispatch() {
    let original = job();
    for (pointer, value) in [
        ("/mode", json!(99)),
        ("/inertia_au", json!(0.)),
        ("/symmetry", json!(0)),
        ("/cutoffs", json!([1, 2])),
        ("/cutoffs", json!([4, 4, 8])),
        ("/cutoffs", json!([4, 8, 129])),
        ("/tolerances/tail_ratio", json!(2.)),
        ("/tolerances/energy_hartree", json!(0.)),
    ] {
        let mut wire = serde_json::to_value(request(&original).unwrap()[0].clone()).unwrap();
        *wire.pointer_mut(pointer).unwrap() = value;
        let mut bad = original.clone();
        models(&mut bad)[0] = serde_json::from_value(wire).unwrap();
        assert!(canonical_spec(&bad).is_err(), "{pointer}");
    }
    for pointer in ["/unknown", "/tolerances/unknown"] {
        let mut wire = serde_json::to_value(request(&original).unwrap()[0].clone()).unwrap();
        if pointer == "/unknown" {
            wire["unknown"] = json!(1);
        } else {
            wire["tolerances"]["unknown"] = json!(1);
        }
        assert!(serde_json::from_value::<RotorSpec>(wire).is_err());
    }
    let mut bad = original.clone();
    models(&mut bad).push(request(&original).unwrap()[0].clone());
    assert!(canonical_spec(&bad).is_err());
    models(&mut bad).truncate(1);
    models(&mut bad)[0].inertia_au = f64::NAN;
    assert!(canonical_spec(&bad).is_err());
    bad = original;
    bad.task.prop = "energy".into();
    assert!(canonical_spec(&bad).is_err());
}

#[test]
fn composition_matches_native_sums_scales_entropy_and_remaining_soft_warnings() {
    let ctx = Ctx::new();
    for entropy in ["harmonic", "quasi-rrho"] {
        let mut spec = job();
        let t = spec.engine.thermo.as_mut().unwrap();
        t.entropy = Some(entropy.into());
        t.zpe_scale = Some(0.83);
        t.thermal_scale = Some(1.1);
        t.entropy_scale = Some(0.7);
        let spec = canonical_spec(&spec).unwrap();
        let mol = crate::settings::molecule_of(&spec).unwrap();
        let conditions = conditions(&spec).unwrap();
        let mut warnings = Vec::new();
        let result = evaluate(
            &ctx,
            &spec,
            &mol,
            &[40., 1200., 3100.],
            conditions,
            &mut warnings,
        )
        .unwrap();
        let harmonic = thermo::run(
            &ctx,
            &mol,
            symmetry::detect(&mol).unwrap().group,
            &[0., 1200., 3100.],
            1,
            conditions,
        )
        .unwrap();
        let s = rotor::run(
            &ctx,
            1000.,
            rotor::Fourier {
                offset: Energy::hartree(0.003),
                coefficients: &[],
            },
            32,
            1,
        )
        .unwrap();
        let r = s.thermal(&ctx, 300.).unwrap();
        close(result.zero_point_energy, harmonic.zero_point_energy);
        close(result.enthalpy, harmonic.enthalpy + r.energy);
        close(result.thermal_energy, harmonic.thermal_energy + r.energy);
        close(result.entropy, harmonic.entropy.total() + r.entropy);
        close(result.gibbs, result.enthalpy - 300. * result.entropy);
        assert!(warnings.is_empty());
        assert!(result.low_frequencies.is_empty());
        let block = result.rotors.unwrap();
        close(
            block.ground_energy_correction_hartree,
            harmonic.zero_point_energy + 0.003,
        );
        assert_eq!(block.records[0].history.last().unwrap().stable_intervals, 2);
        let result = evaluate(
            &ctx,
            &spec,
            &mol,
            &[40., 50., 3100.],
            conditions,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(result.low_frequencies.len(), 1);
        assert_eq!(warnings.len(), usize::from(entropy == "harmonic"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn retained_peak_admission_and_refusals_release_owners() {
    let spec = canonical_spec(&job()).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let conditions = conditions(&spec).unwrap();
    let bytes = OWNED_BYTES + native_workspace(&Ctx::new(), &spec, &mol).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let retained = build(
        &ctx,
        &spec,
        &mol,
        &[40., 1200., 3100.],
        conditions,
        &mut vec![],
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert!(matches!(
        build(
            &ctx,
            &spec,
            &mol,
            &[40., 1200., 3100.],
            conditions,
            &mut vec![]
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(retained);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        evaluate(
            &short,
            &spec,
            &mol,
            &[40., 1200., 3100.],
            conditions,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    for waves in [
        vec![],
        vec![0., 1200., 3100.],
        vec![-1., 1200., 3100.],
        vec![f64::NAN, 1200., 3100.],
    ] {
        assert_eq!(
            evaluate(&ctx, &spec, &mol, &waves, conditions, &mut vec![])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut exhausted = spec.clone();
    models(&mut exhausted)[0].inertia_au = 1e12;
    models(&mut exhausted)[0].cutoffs = vec![1, 2, 4];
    assert_eq!(
        evaluate(
            &Ctx::new(),
            &exhausted,
            &mol,
            &[40., 1200., 3100.],
            conditions,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        evaluate(
            &ctx,
            &spec,
            &mol,
            &[40., 1200., 3100.],
            conditions,
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bounded_nested_requests_and_alternate_dispatch_are_refused() {
    for case in 0..9 {
        let mut bad = job();
        match case {
            0 => {
                let model = models(&mut bad)[0].clone();
                *models(&mut bad) = vec![model; 65];
            }
            1 => models(&mut bad)[0].coefficients_hartree = vec![[0., 0.]; 65],
            2 => models(&mut bad)[0].cutoffs = (1..=17).collect(),
            3 => bad.mol.geom = "H 0 0 0\n".repeat(129),
            4 => bad.mol.geom = " ".repeat((1 << 20) + 1),
            5 => bad.method.method = "X2C-RHF".into(),
            6 => bad.mol.format = Some("cif".into()),
            7 => bad.engine.interaction = Some(
                serde_json::from_value(
                    json!({"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":0.0}),
                )
                .unwrap(),
            ),
            _ => {
                models(&mut bad)[0].symmetry = 2;
                models(&mut bad)[0].coefficients_hartree = vec![[0.001, 0.]];
            }
        }
        assert!(validate_request(&bad).is_err(), "case {case}");
        assert!(crate::plan(&bad, u64::MAX).is_err(), "case {case}");
        assert!(crate::execute(&Ctx::new(), &bad).is_err(), "case {case}");
    }
    // The conservative pre-Hessian bound admits index 3 for water, while the
    // actual nonlinear spectrum contains only indices 0..3 (exclusive).
    let mut bad = job();
    models(&mut bad)[0].mode = 3;
    assert!(validate_request(&bad).is_ok());
    let mol = crate::settings::molecule_of(&bad).unwrap();
    assert_eq!(
        evaluate(
            &Ctx::new(),
            &bad,
            &mol,
            &[40., 1200., 3100.],
            conditions(&bad).unwrap(),
            &mut vec![]
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn multiple_models_nonzero_potential_mass_symmetry_and_worker_identity() {
    let mut spec = job();
    spec.engine.thermo.as_mut().unwrap().masses_u = Some(vec![16., 2., 1.]);
    let mut second = models(&mut spec)[0].clone();
    second.mode = 2;
    second.offset_hartree = -0.001;
    second.coefficients_hartree = vec![[0.0002, 0.0001]];
    second.cutoffs = vec![8, 16, 32, 48];
    models(&mut spec).insert(0, second);
    let spec = canonical_spec(&spec).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let mut previous = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let ctx = Ctx::new();
        let result = pool
            .install(|| {
                evaluate(
                    &ctx,
                    &spec,
                    &mol,
                    &[40., 1200., 3100.],
                    conditions(&spec).unwrap(),
                    &mut vec![],
                )
            })
            .unwrap();
        assert_eq!(result.symmetry_number, Some(1));
        let block = result.rotors.as_ref().unwrap();
        assert_eq!(
            block
                .records
                .iter()
                .map(|r| r.model.mode)
                .collect::<Vec<_>>(),
            [0, 2]
        );
        assert!(
            block
                .records
                .iter()
                .all(|r| r.history.last().unwrap().stable_intervals == 2)
        );
        if let Some(old) = previous.replace(result.clone()) {
            assert_eq!(old, result);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
