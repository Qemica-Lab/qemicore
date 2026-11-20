//! Exercise the public adapter against the actual native restricted reference.
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, json, plan_with_ctx};

#[test]
fn native_replay_checks_every_frequency_layer_and_audits_without_overwriting() {
    super::cache::check_native_replay(&atom(), passed);
}

#[test]
fn exact_short_live_and_parent_budgets_cover_compute_and_full_cache_replay() {
    super::guards::check_budgets(&atom(), passed);
}

#[test]
fn one_reference_and_staged_cancellation_publish_no_partial_frequency_results() {
    super::guards::check_cancellation(&atom(), passed);
}

fn job(geometry: &str) -> JobSpec {
    let mut spec = super::job(geometry, 1);
    spec.method.method = "ECP-RHF".into();
    spec
}
fn atom() -> JobSpec {
    let mut spec = job("Na 0 0 0");
    spec.mol.charge = -1;
    spec
}
pub(super) fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    let e = r.ecp.as_ref().unwrap();
    assert!(!e.physical_accuracy_certified && !e.stability_analyzed);
    let h = &e.frequencies.as_ref().unwrap().harmonic;
    assert_eq!(h.reference, "ECP-RHF");
    assert_eq!(h.algorithm, "native-paired-rhf-frequencies/1");
    assert_eq!(h.reference_max_iterations, 200);
    assert_eq!(h.reference_convergence.to_bits(), 1e-11_f64.to_bits());
    assert_eq!(
        h.reference_linear_dependency_threshold.to_bits(),
        1e-10_f64.to_bits()
    );
    assert_eq!(h.scf_evaluations, 1);
    assert_eq!(
        h.reference_energy_hartree.to_bits(),
        r.energy.total.to_bits()
    );
    assert!(h.infrared.is_none() && h.raman.is_none());
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("frozen-core valence RHF Hessian"))
    );
}

#[test]
fn paired_nah_preserves_actual_restricted_reference_and_every_raw_channel() {
    use qemicore_ints::relativistic::semilocal::{Site, analytic};
    use qemicore_scf::model::response::{
        Settings,
        restricted::{Reference, hessian},
    };
    let ctx = Ctx::new();
    let spec = job("Na 0 0 0\nH 1.85 0.1 -0.05");
    let plan = plan_with_ctx(&ctx, &spec).unwrap();
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    assert_eq!(Some(&result.ecp.as_ref().unwrap().plan), plan.ecp.as_ref());
    assert_eq!(ctx.memory().used(), 0);
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let reference = Reference::new(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites,
        Settings {
            envelope: analytic::extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            ..Settings::default()
        },
    )
    .unwrap();
    let expected = reference.hessian(hessian::Settings::default()).unwrap();
    let modes = qemicore_opt::vibrations::run(&ctx, &mol, &expected.matrix).unwrap();
    let got = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        reference.state().scf.energy_total.to_bits()
    );
    assert_eq!(
        got.harmonic.reference_iterations,
        reference.state().scf.iterations
    );
    assert_eq!(got.harmonic.gradient_hartree_per_bohr, expected.gradient);
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(
                got.harmonic.hessian_hartree_per_bohr2[i][j].to_bits(),
                expected.matrix.get(i, j).to_bits()
            );
        }
    }
    assert_eq!(got.harmonic.wavenumbers, modes.wavenumbers);
    assert_eq!(got.harmonic.response_iterations, expected.iterations);
    assert_eq!(got.harmonic.response_residuals, expected.residuals);
    assert_eq!(
        got.harmonic.zero_point_energy.to_bits(),
        modes.zero_point_energy.to_bits()
    );
    assert_eq!(
        got.harmonic.normal_modes.modes.len(),
        modes.normal_modes.len()
    );
    for (g, e) in got
        .harmonic
        .normal_modes
        .modes
        .iter()
        .zip(&modes.normal_modes)
    {
        assert_eq!(g.displacements, e.displacements);
    }
    super::same_radial(got, &expected);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Native analytic ECP-RHF Hessian"));
    assert!(
        report.contains("Frozen-core valence RHF;") && !report.contains("Frozen-core valence UHF;")
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "FREQ_NOT_STATIONARY")
    );
}

#[test]
fn restricted_controls_occupation_and_family_identity_fail_closed() {
    let a = canonical_spec(&atom()).unwrap();
    assert_eq!(a.engine.max_iterations, Some(200));
    assert_eq!(
        a.method.ecp.as_ref().unwrap().convention,
        "native-paired-rhf-frequencies/1"
    );
    assert_eq!(a, canonical_spec(&a).unwrap());
    let mut upper = atom();
    upper.method.method = "ecp-rhf".into();
    upper.task.prop = "FREQUENCIES".into();
    assert_eq!(a, canonical_spec(&upper).unwrap());
    let mut spin = super::atom();
    spin.method.method = "ECP-RHF".into();
    assert!(plan_with_ctx(&Ctx::new(), &spin).is_err());
    for (field, value) in [
        ("max_iterations", json!(256)),
        ("convergence", json!(1e-8)),
        ("hessian_response", json!("finite-difference")),
        ("linear_dependency_threshold", json!(1e-7)),
        // A temperature now requests thermochemistry; rotor controls stay refused.
        ("thermo", json!({"rotors":[]})),
        ("ir_response", json!("finite-difference")),
    ] {
        let mut v = serde_json::to_value(atom()).unwrap();
        v["engine"][field] = value;
        assert!(
            canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
            "{field}"
        );
    }
    let mut uhf = atom();
    uhf.method.method = "ECP-UHF".into();
    let b = canonical_spec(&uhf).unwrap();
    assert_ne!(a.content_hash().unwrap(), b.content_hash().unwrap());
    assert_eq!(b.engine.max_iterations, Some(256));
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["ecp"]["frequencies"]["max_iterations"]["ECP-RHF"], 200);
    assert_eq!(
        caps["ecp"]["frequencies"]["conventions"]["ECP-RHF"],
        a.method.ecp.unwrap().convention
    );
}

#[test]
fn light_only_mass_scaling_and_atomic_worker_bits() {
    let ctx = Ctx::new();
    let mut spec = job("H 0 0 0\nH 0 0 .74");
    let a = execute(&ctx, &spec).unwrap();
    passed(&a);
    let ha = &a
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("6-31G", &mol).unwrap();
    let native =
        qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &mol, &basis).unwrap();
    let hessian = native.hessian().unwrap();
    for i in 0..6 {
        for j in 0..6 {
            assert!((ha.hessian_hartree_per_bohr2[i][j] - hessian.matrix.get(i, j)).abs() < 2e-9);
        }
    }
    drop(hessian);
    drop(native);
    spec.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(ha.normal_modes.masses_u.iter().map(|m| 2. * m).collect()),
        ..qemicore_common::schema::job::ThermoSpec::default()
    });
    let b = execute(&ctx, &spec).unwrap();
    passed(&b);
    let hb = &b
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_ne!(a.run.id, b.run.id);
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
    assert_eq!(ha.hessian_hartree_per_bohr2, hb.hessian_hartree_per_bohr2);
    assert_eq!(ha.wavenumbers.len(), 1);
    assert!((ha.wavenumbers[0] - 2_f64.sqrt() * hb.wavenumbers[0]).abs() < 1e-8);
    let mut baseline = None;
    for workers in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &atom()).unwrap());
        passed(&result);
        let e = result.ecp.as_ref().unwrap();
        let h = &e.frequencies.as_ref().unwrap().harmonic;
        assert!(h.wavenumbers.is_empty() && h.normal_modes.modes.is_empty());
        assert_eq!((h.response_evaluations, h.mixed_evaluations), (3, 6));
        assert!(
            h.hessian_hartree_per_bohr2
                .iter()
                .flatten()
                .all(|v| v.abs() < 1e-10)
        );
        let bytes = serde_json::to_vec(e).unwrap();
        if let Some(base) = &baseline {
            assert_eq!(&bytes, base);
        } else {
            baseline = Some(bytes);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn restricted_planning_has_no_scf_and_requires_explicit_untabulated_masses() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    struct NoEvents;
    impl ProgressSink for NoEvents {
        fn emit(&self, _: &Progress) {
            panic!("planning must not execute a numerical stage");
        }
    }
    let ctx = Ctx::new().with_progress(std::sync::Arc::new(NoEvents));
    let plan = plan_with_ctx(&ctx, &atom()).unwrap();
    let f = plan.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!((f.coordinates, f.mixed_pairs), (3, 6));
    assert_eq!(f.masses_u, [qemicore_mol::element::mass(11).unwrap()]);
    assert!(plan.memory.required_bytes >= f.native_required_bytes + (64 << 20));
    assert!(
        !plan_with_ctx(&Ctx::new().with_memory_limit(64 << 20), &atom())
            .unwrap()
            .memory
            .fits
    );
    // Iron takes the element table's mass (56Fe) since it reached krypton.
    let mut fe = job("Fe 0 0 0");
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
    assert_eq!(
        plan_with_ctx(&ctx, &fe)
            .unwrap()
            .ecp
            .unwrap()
            .frequencies
            .unwrap()
            .masses_u,
        [56.]
    );
    fe.engine.thermo.as_mut().unwrap().masses_u = Some(vec![56., 1.]);
    assert!(plan_with_ctx(&ctx, &fe).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_cache_payload_cannot_impersonate_restricted_frequency() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore};
    let ctx = Ctx::new();
    let spec = atom();
    let key = CacheKey::of(&spec).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    let mut uhf = spec.clone();
    uhf.method.method = "ECP-UHF".into();
    let other = execute(&ctx, &uhf).unwrap();
    assert_ne!(CacheKey::of(&uhf).unwrap(), key);
    let mut forged = clean.clone();
    forged.ecp.as_mut().unwrap().frequencies = other.ecp.unwrap().frequencies;
    db.record(&key, &forged, None).unwrap();
    let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    passed(&fresh);
    assert!(!fresh.run.cached);
    assert_eq!(fresh.ecp, clean.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
