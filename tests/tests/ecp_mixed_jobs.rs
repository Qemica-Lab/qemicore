//! Explicit embedded mixtures: independent limits, derivatives and replay guards.
use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore},
};
use serde_json::json;

fn job(geom: &str, charge: i32, mult: u32, method: &str, prop: &str) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":geom,"charge":charge,"mult":mult},
        "method":{"method":method,"basis":"LANL2DZ+6-31G"},"task":{"prop":prop}}))
    .unwrap()
}
fn nah(prop: &str) -> JobSpec {
    job("Na 0 0 0\nH 0 0 1.8", 0, 1, "ECP-RHF", prop)
}
fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.diag.converged);
    let ecp = result.ecp.as_ref().unwrap();
    assert_eq!(
        ecp.plan.identity.data_hash,
        ecp_library::entry("LANL2DZ+6-31G").unwrap().data_hash
    );
    assert!(!ecp.physical_accuracy_certified && !ecp.stability_analyzed);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("ECP transferability"))
    );
}

#[test]
fn composite_identity_plans_and_refusals_are_explicit() {
    let ctx = Ctx::new();
    let request = nah("energy");
    let plan = plan_with_ctx(&ctx, &request).unwrap();
    assert_eq!(plan.basis.name, "LANL2DZ+6-31G");
    assert_eq!(plan.basis.functions, 10);
    let ecp = plan.ecp.unwrap();
    assert_eq!(
        (ecp.physical_electrons, ecp.removed_core_electrons),
        (12, 10)
    );
    assert_eq!((ecp.alpha_electrons, ecp.beta_electrons), (1, 1));
    assert_eq!(ecp.effective_charges, [1, 1]);
    assert!(ecp.citations.contains(&"doi:10.1063/1.1674902".into()));
    let canonical = canonical_spec(&request).unwrap();
    let mut alias = request.clone();
    alias.method.basis = " lanl2dz+6-31g ".into();
    assert_eq!(canonical, canonical_spec(&alias).unwrap());
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let mut stale = canonical;
    stale.method.ecp.as_mut().unwrap().data_hash = ecp_library::entries()[0].data_hash.into();
    assert!(canonical_spec(&stale).is_err());
    let mut plain = request;
    plain.method.basis = "LANL2DZ".into();
    assert!(plan_with_ctx(&ctx, &plain).is_err());
    for geom in [
        "Na 0 0 0\nLi 0 0 2",
        "Fe 0 0 0\nFe 0 0 2",
        "Na 0 0 0\nH 0 0 1\nH 0 1 0\nH 1 0 0\nH 1 1 0",
    ] {
        let mult = if geom.lines().count() == 5 { 2 } else { 1 };
        assert!(plan_with_ctx(&ctx, &job(geom, 0, mult, "ECP-UHF", "energy")).is_err());
    }
    let feh = plan_with_ctx(&ctx, &job("Fe 0 0 0\nH 0 0 1.8", 0, 6, "ECP-UHF", "energy")).unwrap();
    assert_eq!(feh.basis.functions, 24);
    assert_eq!(feh.ecp.unwrap().effective_charges, [16, 1]);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn zero_core_light_only_limit_matches_ordinary_all_electron_hf() {
    let ctx = Ctx::new();
    for (geom, charge, mult, method) in [
        ("H 0 0 0\nH 0 0 .74", 0, 1, "RHF"),
        ("He 0 0 0\nH 0 0 .8", 1, 1, "RHF"),
        ("H 0 0 0", 0, 2, "UHF"),
        ("H 0 0 0", 0, 2, "ROHF"),
    ] {
        let mixed = job(geom, charge, mult, &format!("ECP-{method}"), "energy");
        let result = execute(&ctx, &mixed).unwrap();
        passed(&result);
        assert_eq!(result.ecp.as_ref().unwrap().plan.removed_core_electrons, 0);
        let mut ordinary = mixed;
        ordinary.method.method = method.into();
        ordinary.method.basis = "6-31G".into();
        ordinary.engine.convergence = Some(1e-11);
        ordinary.engine.fock = Some("dense".into());
        ordinary.engine.guess = Some("core".into());
        let expected = execute(&ctx, &ordinary).unwrap();
        assert_ne!(expected.status, Status::Fail, "{:?}", expected.error);
        assert!(
            (result.energy.total - expected.energy.total).abs() < 2e-9,
            "{method}"
        );
        assert!((result.energy.nuclear - expected.energy.nuclear).abs() < 1e-12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_gradients_match_two_step_energy_differences_and_atom_reordering() {
    let ctx = Ctx::new();
    let result = execute(&ctx, &nah("gradient")).unwrap();
    passed(&result);
    assert!(
        (result.energy.nuclear - 1. / (1.8 * qemicore_common::units::BOHR_PER_ANGSTROM)).abs()
            < 1e-12
    );
    let g = &result.gradient.as_ref().unwrap().components;
    assert_eq!(g.len(), 2);
    for (a, b) in g[0].iter().zip(&g[1]) {
        assert!((a + b).abs() < 2e-8);
    }
    // Requests are Angstrom, while the analytic derivative is Hartree/Bohr.
    for step in [0.0002, 0.0001] {
        let energy = |z: f64| {
            let r = execute(
                &ctx,
                &job(
                    &format!("Na 0 0 0\nH 0 0 {z:.12}"),
                    0,
                    1,
                    "ECP-RHF",
                    "energy",
                ),
            )
            .unwrap();
            passed(&r);
            r.energy.total
        };
        let fd = (energy(1.8 + step) - energy(1.8 - step))
            / (2. * step)
            / qemicore_common::units::BOHR_PER_ANGSTROM;
        assert!((fd - g[1][2]).abs() < 2e-6, "{step}: {fd} vs {}", g[1][2]);
    }
    let rotated = execute(
        &ctx,
        &job("H 2.8 -2 3\nNa 1 -2 3", 0, 1, "ECP-RHF", "gradient"),
    )
    .unwrap();
    passed(&rotated);
    assert!((rotated.energy.total - result.energy.total).abs() < 2e-9);
    let moved = &rotated.gradient.as_ref().unwrap().components;
    for atom in 0..2 {
        assert!((moved[1 - atom][0] - g[atom][2]).abs() < 2e-8);
        assert!(moved[1 - atom][1].abs() < 2e-8 && moved[1 - atom][2].abs() < 2e-8);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_open_shell_and_electric_moments_keep_charge_and_origin_conventions() {
    let ctx = Ctx::new();
    let mut energies = Vec::new();
    for method in ["ECP-UHF", "ECP-ROHF"] {
        let result = execute(&ctx, &job("Na 0 0 0\nH 0 0 1.8", 1, 2, method, "gradient")).unwrap();
        passed(&result);
        let ecp = result.ecp.as_ref().unwrap();
        assert_eq!((ecp.plan.alpha_electrons, ecp.plan.beta_electrons), (1, 0));
        assert_eq!(ecp.plan.effective_charges, [1, 1]);
        energies.push(result.energy.total);
    }
    assert!((energies[0] - energies[1]).abs() < 2e-9);
    for prop in ["dipole", "quadrupole"] {
        let result = execute(&ctx, &job("Cl 0 0 0\nH 0 0 1.3", 0, 1, "ECP-RHF", prop)).unwrap();
        passed(&result);
        assert!(
            (result.energy.nuclear - 7. / (1.3 * qemicore_common::units::BOHR_PER_ANGSTROM)).abs()
                < 1e-12
        );
        let ecp = result.ecp.unwrap();
        assert_eq!(ecp.plan.effective_charges, [7, 1]);
        let (origin, count) = if prop == "dipole" {
            assert!(ecp.quadrupole.is_none());
            let d = ecp.dipole.unwrap();
            (d.origin_bohr, d.electron_count)
        } else {
            assert!(ecp.dipole.is_none());
            let q = ecp.quadrupole.unwrap();
            assert!(
                (q.traceless_au[0][0] + q.traceless_au[1][1] + q.traceless_au[2][2]).abs() < 1e-10
            );
            (q.origin_bohr, q.electron_count)
        };
        assert!((origin[2] - 1.3 * qemicore_common::units::BOHR_PER_ANGSTROM / 18.).abs() < 1e-12);
        assert!((count - 8.).abs() < 1e-9);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_cache_replays_assignment_and_refunds_exact_and_insufficient_budgets() {
    let request = nah("energy");
    let bytes = plan_with_ctx(&Ctx::new(), &request)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&request).unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    passed(&clean);
    assert!(
        store::execute_cached(&ctx, &request, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    for (pointer, changed) in [
        ("/ecp/plan/removed_core_electrons", json!(2)),
        ("/ecp/plan/effective_charges/1", json!(2)),
        (
            "/ecp/plan/identity/data_hash",
            json!(ecp_library::entries()[0].data_hash),
        ),
    ] {
        let mut value = serde_json::to_value(&clean).unwrap();
        *value.pointer_mut(pointer).unwrap() = changed;
        db.record(&key, &serde_json::from_value(value).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached);
        assert_eq!(fresh.ecp, clean.ecp);
    }
    let held = ctx.reserve_memory(1).unwrap();
    let failed = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute(&short, &request).unwrap().error.unwrap().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    ctx.cancel_token().cancel();
    let cancelled = execute(&ctx, &request).unwrap();
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(cancelled.ecp.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_cartesian_trial_retains_the_final_composite_identity() {
    let mut request = nah("optimize");
    let mut value = serde_json::to_value(request).unwrap();
    value["engine"]["opt"] = json!({"max_cycles":1});
    request = serde_json::from_value(value).unwrap();
    let ctx = Ctx::new();
    let result = execute(&ctx, &request).unwrap();
    assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
    let ecp = result.ecp.unwrap();
    assert_eq!(
        ecp.plan.identity.data_hash,
        ecp_library::entries()[1].data_hash
    );
    assert_eq!(ecp.plan.effective_charges, [1, 1]);
    let journal = ecp.optimization.unwrap();
    assert_eq!(journal.cycles.len(), 1);
    assert_ne!(
        journal.requested_geometry,
        journal.final_evaluation.geometry
    );
    assert_eq!(
        journal.final_evaluation,
        journal.evaluations[journal.cycles[0].accepted]
    );
    assert_eq!(
        journal.final_evaluation.energy.to_bits(),
        result.energy.total.to_bits()
    );
    assert!(!journal.minimum_verified);
    assert_eq!(ctx.memory().used(), 0);
}
