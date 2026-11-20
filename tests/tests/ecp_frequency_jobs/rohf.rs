//! Public shared-orbital frequencies retain their actual native convention.
use qemicore_scf::rohf::Convention;
const CONVENTIONS: [(&str, Convention); 2] = [
    ("roothaan", Convention::Roothaan),
    ("davidson", Convention::Davidson),
];

use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, json, plan_with_ctx};

#[test]
fn native_replay_checks_every_frequency_layer_and_audits_without_overwriting() {
    for (name, _) in CONVENTIONS {
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        super::cache::check_native_replay(&spec, passed);
    }
}

#[test]
fn exact_short_live_and_parent_budgets_cover_compute_and_full_cache_replay() {
    for (name, _) in CONVENTIONS {
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        super::guards::check_budgets(&spec, passed);
    }
}

#[test]
fn one_reference_and_staged_cancellation_publish_no_partial_frequency_results() {
    for (name, _) in CONVENTIONS {
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        super::guards::check_cancellation(&spec, passed);
    }
}

fn job(geometry: &str) -> JobSpec {
    let mut spec = super::job(geometry, 2);
    spec.method.method = "ECP-ROHF".into();
    spec.mol.charge = -1;
    spec.engine.rohf_convention = Some("roothaan".into());
    spec
}
fn atom() -> JobSpec {
    let mut spec = job("Na 0 0 0");
    spec.mol.charge = 0;
    spec
}

#[test]
fn conventions_are_canonical_and_distinct_and_unsupported_controls_fail_closed() {
    let mut implicit = atom();
    implicit.engine.rohf_convention = None;
    assert_eq!(
        canonical_spec(&implicit).unwrap(),
        canonical_spec(&atom()).unwrap()
    );
    let mut hashes = Vec::new();
    for (name, _) in CONVENTIONS {
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        let a = canonical_spec(&spec).unwrap();
        assert_eq!(a.engine.rohf_convention.as_deref(), Some(name));
        assert_eq!(a.engine.max_iterations, Some(256));
        assert_eq!(
            a.method.ecp.as_ref().unwrap().convention,
            "native-paired-rohf-frequencies/1"
        );
        assert_eq!(a, canonical_spec(&a).unwrap());
        spec.method.method = "ecp-rohf".into();
        spec.task.prop = "FREQUENCIES".into();
        spec.engine.rohf_convention = Some(name.to_ascii_uppercase());
        assert_eq!(a, canonical_spec(&spec).unwrap());
        hashes.push(a.content_hash().unwrap());
    }
    assert_ne!(hashes[0], hashes[1]);
    for (field, value) in [
        ("rohf_convention", json!("unknown")),
        ("max_iterations", json!(200)),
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
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["frequencies"]["rohf_conventions"],
        json!(["roothaan", "davidson"])
    );
    assert_eq!(
        caps["ecp"]["frequencies"]["max_iterations"]["ECP-ROHF"],
        256
    );
    assert_eq!(
        caps["ecp"]["frequencies"]["conventions"]["ECP-ROHF"],
        "native-paired-rohf-frequencies/1"
    );
}

#[test]
fn cache_refuses_other_convention_and_missing_or_forged_convention_metadata() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore};
    let ctx = Ctx::new();
    for (name, _) in CONVENTIONS {
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        let other_name = if name == "roothaan" {
            "davidson"
        } else {
            "roothaan"
        };
        let mut other = spec.clone();
        other.engine.rohf_convention = Some(other_name.into());
        assert_ne!(CacheKey::of(&other).unwrap(), key);
        let other = execute(&ctx, &other).unwrap();
        passed(&other);
        for case in 0..3 {
            let mut forged = clean.clone();
            let block = &mut forged.ecp.as_mut().unwrap().frequencies;
            match case {
                0 => *block = other.ecp.as_ref().unwrap().frequencies.clone(),
                1 => block.as_mut().unwrap().harmonic.reference_convention = None,
                _ => block.as_mut().unwrap().harmonic.reference_convention = Some("wrong".into()),
            }
            db.record(&key, &forged, None).unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&fresh);
            assert!(!fresh.run.cached);
            assert_eq!(fresh.ecp, clean.ecp);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}
fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    let e = r.ecp.as_ref().unwrap();
    assert!(!e.physical_accuracy_certified && !e.stability_analyzed);
    let h = &e.frequencies.as_ref().unwrap().harmonic;
    assert_eq!(h.reference, "ECP-ROHF");
    assert_eq!(h.algorithm, "native-paired-rohf-frequencies/1");
    assert_eq!(h.reference_max_iterations, 256);
    assert!(matches!(
        h.reference_convention.as_deref(),
        Some("roothaan" | "davidson")
    ));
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
            .any(|s| s.contains("frozen-core valence ROHF Hessian"))
    );
}

#[test]
fn closed_shell_public_hessian_reduces_to_rhf_without_changing_family_metadata() {
    let ctx = Ctx::new();
    let mut spec = job("H 0 0 0\nH 0 0 .74");
    spec.mol.charge = 0;
    spec.mol.mult = 1;
    let mut rhf = spec.clone();
    rhf.method.method = "ECP-RHF".into();
    rhf.engine.rohf_convention = None;
    let r = execute(&ctx, &rhf).unwrap();
    super::rhf::passed(&r);
    let r = &r
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    for (name, _) in CONVENTIONS {
        spec.engine.rohf_convention = Some(name.into());
        let result = execute(&ctx, &spec).unwrap();
        passed(&result);
        let h = &result
            .ecp
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .harmonic;
        assert_eq!(h.reference_convention.as_deref(), Some(name));
        assert!((h.reference_energy_hartree - r.reference_energy_hartree).abs() < 2e-9);
        for (a, b) in h
            .hessian_hartree_per_bohr2
            .iter()
            .flatten()
            .zip(r.hessian_hartree_per_bohr2.iter().flatten())
        {
            assert!((a - b).abs() < 2e-9);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_nah_preserves_actual_shared_reference_and_every_raw_channel() {
    for (name, convention) in CONVENTIONS {
        use qemicore_ints::relativistic::semilocal::{Site, analytic};
        use qemicore_scf::model::response::{
            Settings,
            restricted_open::{Reference, hessian},
        };
        let ctx = Ctx::new();
        let mut spec = job("Na 0 0 0\nH 1.85 0.1 -0.05");
        spec.engine.rohf_convention = Some(name.into());
        let plan = plan_with_ctx(&ctx, &spec).unwrap();
        let result = execute(&ctx, &spec).unwrap();
        passed(&result);
        assert_eq!(
            result
                .ecp
                .as_ref()
                .unwrap()
                .frequencies
                .as_ref()
                .unwrap()
                .harmonic
                .reference_convention
                .as_deref(),
            Some(name)
        );
        assert_eq!(Some(&result.ecp.as_ref().unwrap().plan), plan.ecp.as_ref());
        assert_eq!(ctx.memory().used(), 0);
        let mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::Xyz,
            spec.mol.charge,
            spec.mol.mult,
        )
        .unwrap();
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
            convention,
        )
        .unwrap();
        let expected = reference.hessian(hessian::Settings::default()).unwrap();
        let modes = qemicore_opt::vibrations::run(&ctx, &mol, &expected.matrix).unwrap();
        let got = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
        assert_eq!(
            result.energy.total.to_bits(),
            reference.state().energy_total().to_bits()
        );
        assert_eq!(
            got.harmonic.reference_iterations,
            reference.state().iterations()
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
        check_report(&result, name);
    }
}

fn check_report(result: &CalcResult, name: &str) {
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Native analytic ECP-ROHF Hessian"));
    assert!(report.contains(&format!("ROHF effective-Fock convention: `{name}`")));
    assert!(
        report.contains("Frozen-core valence ROHF;")
            && !report.contains("Frozen-core valence UHF;")
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "FREQ_NOT_STATIONARY")
    );
}

#[test]
fn light_only_mass_scaling_and_atomic_worker_bits() {
    for (name, convention) in CONVENTIONS {
        let ctx = Ctx::new();
        let mut spec = job("H 0 0 0\nH 0 0 .74");
        spec.mol.charge = 1;
        spec.engine.rohf_convention = Some(name.into());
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
        let mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::Xyz,
            spec.mol.charge,
            spec.mol.mult,
        )
        .unwrap();
        let basis = qemicore_basis::BasisSet::build("6-31G", &mol).unwrap();
        let native = qemicore_scf::cphf::directional::restricted_open::molecular::Reference::new(
            &ctx, &mol, &basis, convention,
        )
        .unwrap();
        let hessian = native.hessian().unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (ha.hessian_hartree_per_bohr2[i][j] - hessian.matrix.get(i, j)).abs() < 2e-9
                );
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
        let mut atom = atom();
        atom.engine.rohf_convention = Some(name.into());
        let mut baseline = None;
        for workers in [1, 2, 8] {
            let result = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &atom).unwrap());
            passed(&result);
            assert_eq!(
                result
                    .ecp
                    .as_ref()
                    .unwrap()
                    .frequencies
                    .as_ref()
                    .unwrap()
                    .harmonic
                    .reference_convention
                    .as_deref(),
                Some(name)
            );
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
}

#[test]
fn shared_planning_has_no_scf_and_requires_explicit_untabulated_masses() {
    for (name, _) in CONVENTIONS {
        use qemicore_common::ctx::{Progress, ProgressSink};
        struct NoEvents;
        impl ProgressSink for NoEvents {
            fn emit(&self, _: &Progress) {
                panic!("planning must not execute a numerical stage");
            }
        }
        let ctx = Ctx::new().with_progress(std::sync::Arc::new(NoEvents));
        let mut atom = atom();
        atom.engine.rohf_convention = Some(name.into());
        let plan = plan_with_ctx(&ctx, &atom).unwrap();
        let f = plan.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
        assert_eq!((f.coordinates, f.mixed_pairs), (3, 6));
        assert_eq!(f.masses_u, [qemicore_mol::element::mass(11).unwrap()]);
        assert!(plan.memory.required_bytes >= f.native_required_bytes + (64 << 20));
        assert!(
            !plan_with_ctx(&Ctx::new().with_memory_limit(64 << 20), &atom)
                .unwrap()
                .memory
                .fits
        );
        let mut fe = job("Fe 0 0 0");
        fe.mol.charge = 0;
        fe.mol.mult = 5;
        fe.engine.rohf_convention = Some(name.into());
        // Iron takes the element table's mass (56Fe) since it reached krypton.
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
}

#[test]
fn unrestricted_cache_payload_cannot_impersonate_shared_frequency() {
    for (name, _) in CONVENTIONS {
        use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore};
        let ctx = Ctx::new();
        let mut spec = atom();
        spec.engine.rohf_convention = Some(name.into());
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        let mut uhf = spec.clone();
        uhf.engine.rohf_convention = None;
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
}
