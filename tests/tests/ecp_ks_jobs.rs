//! Public valence KS jobs must reproduce the actual native model, not HF aliases.
use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::{
    ecp::{self, Spin},
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::Svwn,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::io;
use qemicore_scf::model::{self, extended};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

#[path = "ecp_ks_jobs/guards.rs"]
mod guards;

fn request(restricted: bool, functional: &str) -> JobSpec {
    serde_json::from_value(json!({
        "mol": if restricted { json!({"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"}) } else { json!({"geom":"Na 0 0 0", "mult":2}) },
        "method":{"method":if restricted {"ECP-RKS"} else {"ECP-UKS"},"basis":"LANL2DZ+6-31G","functional":functional},
        "engine":{"convergence":1e-10,"grid":{"preset":"medium"}}
    })).unwrap()
}
fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.error.is_none() && result.diag.converged);
    assert_eq!(result.run.engine, "native-md/paired-ecp-ks");
    let ecp = result.ecp.as_ref().unwrap();
    assert!(ecp.ks.is_some() && ecp.plan.ks.is_some());
    assert!(!ecp.stability_analyzed && !ecp.physical_accuracy_certified);
    assert!(ecp.gradient.is_none() && ecp.optimization.is_none());
    assert!(ecp.dipole.is_none() && ecp.quadrupole.is_none());
    assert!(result.gradient.is_none());
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("core-density corrections"))
    );
}
fn functional(name: &str) -> Box<dyn Functional> {
    match name {
        "SVWN" => Box::new(Svwn),
        "PBE" => Box::new(Pbe),
        "PBE0" => Box::new(Pbe0),
        "B3LYP" => Box::new(B3lyp),
        "BLYP" => Box::new(
            qemicore_dft::functional::mixture::Mixture::new(
                "BLYP",
                0.0,
                &[(1.0, "b88"), (1.0, "lyp")],
            )
            .unwrap(),
        ),
        _ => Box::new(qemicore_dft::functional::lda::Pw92Correlation),
    }
}

#[test]
fn canonical_identity_binds_actual_functional_grid_shift_and_spin() {
    let original = request(true, "LDA");
    let expected = canonical_spec(&original).unwrap();
    let mut alias = request(true, "lsda");
    alias.method.method = "ecp-rks".into();
    alias.method.basis = " lanl2dz+6-31g ".into();
    alias.engine.grid.as_mut().unwrap().preset = Some("MEDIUM".into());
    assert_eq!(canonical_spec(&alias).unwrap(), expected);
    assert_eq!(canonical_spec(&expected).unwrap(), expected);
    assert_eq!(expected.method.functional, "SVWN");
    assert_eq!(
        expected.method.ecp.as_ref().unwrap().convention,
        "native-paired-valence-ks/1"
    );
    assert_eq!(expected.engine.level_shift, Some(0.0));
    assert!(expected.engine.grid.as_ref().unwrap().preset.is_none());
    for change in 0..4 {
        let mut other = original.clone();
        match change {
            0 => other.method.functional = "PBE".into(),
            1 => other.engine.level_shift = Some(0.3),
            2 => other.engine.grid.as_mut().unwrap().preset = Some("fine".into()),
            _ => other.method.method = "ECP-UKS".into(),
        }
        assert_ne!(
            CacheKey::of(&other).unwrap(),
            CacheKey::of(&original).unwrap()
        );
    }
}

#[test]
fn native_lda_gga_hybrids_match_public_jobs_and_valence_diagnostics_bitwise() {
    let ctx = Ctx::new();
    for restricted in [true, false] {
        for name in ["SVWN", "PBE", "PBE0", "B3LYP", "BLYP", "PW92"] {
            let job = request(restricted, name);
            let mol = io::parse(&job.mol.geom, io::Format::Xyz, 0, job.mol.mult).unwrap();
            let pair = ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
            let sites: Vec<_> = pair
                .potentials()
                .iter()
                .enumerate()
                .map(|(atom, potential)| Site { atom, potential })
                .collect();
            let native = ecp::run(
                &ctx,
                &mol,
                pair.basis(),
                &sites,
                ecp::Settings {
                    model: extended::Settings {
                        envelope: extended::Envelope {
                            exponent_ratio: 65536,
                            scaled_displacement: 256,
                        },
                        scf: model::Settings {
                            convergence: 1e-10,
                            max_iterations: 256,
                            ..Default::default()
                        },
                    },
                    level_shift: 0.0,
                    stability: None,
                },
                if restricted {
                    Spin::Restricted
                } else {
                    Spin::Unrestricted
                },
                functional(name),
                GridSettings::medium(),
            )
            .unwrap();
            let got = execute(&ctx, &job).unwrap();
            passed(&got);
            assert_eq!(
                got.energy.total.to_bits(),
                native.state.energy_total().to_bits()
            );
            assert_eq!(
                got.energy.nuclear.to_bits(),
                native.state.energy_ion().to_bits()
            );
            assert_eq!(
                got.diag.residual.to_bits(),
                native.state.residual().to_bits()
            );
            let ecp = got.ecp.as_ref().unwrap();
            let ks = ecp.ks.as_ref().unwrap();
            assert_eq!(ks.grid_points, native.points);
            assert_eq!(ks.xc_energy.to_bits(), native.xc_energy.to_bits());
            assert_eq!(
                ks.integrated_electrons.to_bits(),
                native.integrated_electrons.to_bits()
            );
            assert_eq!(ecp.plan.removed_core_electrons, 10);
            assert_eq!(ecp.plan.ks.as_ref().unwrap().restricted, restricted);
            assert_eq!(ecp.plan, plan_with_ctx(&ctx, &job).unwrap().ecp.unwrap());
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn custom_composition_not_label_controls_identity_and_energy() {
    let mut first = request(true, "");
    first.method.xc = Some(
        serde_json::from_value(
            json!({"label":"same","exact":0.25,"terms":[[0.75,"PBE-X"],[1.0,"PBE-C"]]}),
        )
        .unwrap(),
    );
    let mut second = first.clone();
    second.method.xc.as_mut().unwrap().terms = vec![(0.75, "slater".into()), (1.0, "vwn5".into())];
    let ctx = Ctx::new();
    let a = execute(&ctx, &first).unwrap();
    let b = execute(&ctx, &second).unwrap();
    passed(&a);
    passed(&b);
    let a_plan = a.ecp.as_ref().unwrap().plan.ks.as_ref().unwrap();
    let b_plan = b.ecp.as_ref().unwrap().plan.ks.as_ref().unwrap();
    assert_eq!(a_plan.functional, b_plan.functional);
    assert_ne!(a_plan.functional_hash, b_plan.functional_hash);
    assert!((a.energy.total - b.energy.total).abs() > 1e-3);
    let named = execute(&ctx, &request(true, "PBE0")).unwrap();
    passed(&named);
    assert!((a.energy.total - named.energy.total).abs() < 1e-9);
    let mut reversed = first.clone();
    reversed.method.xc.as_mut().unwrap().terms.reverse();
    assert_ne!(
        CacheKey::of(&first).unwrap(),
        CacheKey::of(&reversed).unwrap()
    );
}

/// Cl SVWN UKS, on which DIIS oscillates, converges without a shift since
/// 2026-11-05 through the route's second-order rescue, and the plan still
/// records no shift: the rescue is not a fallback level shift. An explicit
/// shift reaches the same state, within 1e-8 Eh (the unshifted solve lets
/// the grid split the 3p degeneracy and lies 5.5e-9 Eh lower).
#[test]
fn explicit_cl_svwn_shift_never_becomes_automatic_fallback() {
    let ctx = Ctx::new();
    let mut job = request(false, "SVWN");
    job.mol.geom = "Cl 0 0 0".into();
    let unshifted = execute(&ctx, &job).unwrap();
    passed(&unshifted);
    assert!(unshifted.diag.residual < 1e-10);
    assert_eq!(
        unshifted
            .ecp
            .as_ref()
            .unwrap()
            .plan
            .ks
            .as_ref()
            .unwrap()
            .level_shift
            .to_bits(),
        0f64.to_bits()
    );
    for shift in [0.3, 0.5] {
        job.engine.level_shift = Some(shift);
        let got = execute(&ctx, &job).unwrap();
        passed(&got);
        assert!(got.diag.residual < 1e-10);
        let gap = got.energy.total - unshifted.energy.total;
        assert!((0.0..1e-8).contains(&gap), "{shift}: {gap:e}");
        assert_eq!(
            got.ecp.unwrap().plan.ks.unwrap().level_shift.to_bits(),
            shift.to_bits()
        );
    }
    drop(unshifted);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_cache_replay_attests_every_new_record_and_preserves_audit_evidence() {
    use qemicore_common::schema::cache::AuditOutcome;
    let ctx = Ctx::new();
    let job = request(false, "PBE");
    let key = CacheKey::of(&job).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
    passed(&clean);
    assert!(
        store::execute_cached(&ctx, &job, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let value = serde_json::to_value(&clean).unwrap();
    for (pointer, replacement) in [
        ("/ecp/plan/ks/functional", json!("B3LYP")),
        ("/ecp/plan/ks/functional_hash", json!("0".repeat(64))),
        ("/ecp/plan/ks/exact_exchange", json!(0.25)),
        ("/ecp/plan/ks/grid/radial", json!(61)),
        ("/ecp/plan/ks/restricted", json!(true)),
        ("/ecp/plan/ks/level_shift", json!(0.3)),
        ("/ecp/plan/ks/density_model", json!("all-electron")),
        ("/ecp/ks/grid_points", json!(1)),
        ("/ecp/ks/integrated_electrons", json!(1.000_001)),
        ("/ecp/ks/xc_energy", json!(-42.0)),
        ("/ecp/ks", Value::Null),
        ("/ecp/plan/ks", Value::Null),
    ] {
        let mut altered = value.clone();
        *altered.pointer_mut(pointer).unwrap() = replacement;
        let altered = serde_json::from_value(altered).unwrap();
        db.record(&key, &altered, None).unwrap();
        let fresh = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{pointer}");
        assert_eq!(fresh.ecp, clean.ecp);
    }
    let mut altered = clean.clone();
    altered
        .ecp
        .as_mut()
        .unwrap()
        .ks
        .as_mut()
        .unwrap()
        .integrated_electrons += 1e-6;
    db.record(&key, &altered, None).unwrap();
    let audited =
        store::execute_cached_verified(&ctx, &job, &mut db, Verification::default()).unwrap();
    assert_eq!(audited.status, Status::Fail);
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, altered.ecp);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn reports_capabilities_forward_metadata_and_legacy_hf_absence() {
    let ctx = Ctx::new();
    let result = execute(&ctx, &request(true, "PBE0")).unwrap();
    passed(&result);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    for text in [
        "Valence ECP-DFT",
        "PBE0",
        "Raw valence electrons",
        "No reconstructed core density",
    ] {
        assert!(report.contains(text));
    }
    let mut value = serde_json::to_value(&result).unwrap();
    value["ecp"]["ks"]["future"] = json!(true);
    assert_eq!(serde_json::from_value::<CalcResult>(value).unwrap(), result);
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["ks"]["properties"],
        json!([
            "energy",
            "gradient",
            "dipole",
            "quadrupole",
            "octupole",
            "hexadecapole",
            "optimize",
            "frequencies",
            "resource"
        ])
    );
    assert_eq!(
        caps["ecp"]["ks"]["elements"],
        json!(["H", "He", "Na", "Cl", "Fe"])
    );
    assert_eq!(caps["ecp"]["ks"]["external_runtime"], false);
    let hf: JobSpec = serde_json::from_value(
        json!({"mol":{"geom":"Na 0 0 0","mult":2},"method":{"method":"ECP-UHF","basis":"LANL2DZ"}}),
    )
    .unwrap();
    let result = execute(&ctx, &hf).unwrap();
    assert_eq!(result.status, Status::Warn);
    let value = serde_json::to_value(&result).unwrap();
    assert!(value["ecp"].get("ks").is_none() && value["ecp"]["plan"].get("ks").is_none());
    assert_eq!(
        value["ecp"]["plan"]["identity"]["convention"],
        "native-paired-hf/1"
    );
}
