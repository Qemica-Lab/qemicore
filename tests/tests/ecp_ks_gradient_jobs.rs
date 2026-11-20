//! Public paired KS gradients retain native XC/grid response and full cache replay.
use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::{
    ecp::{Spin, gradient},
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
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

#[path = "ecp_ks_gradient_jobs/guards.rs"]
mod guards;

fn request() -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"},
        "method":{"method":"ECP-RKS","basis":"LANL2DZ+6-31G","functional":"PBE0"},
        "task":{"prop":"gradient"}, "engine":{"grid":{"preset":"coarse"}}
    }))
    .unwrap()
}
fn passed(got: &CalcResult) {
    assert_eq!(got.status, Status::Warn, "{:?}", got.error);
    assert!(got.error.is_none() && got.diag.converged);
    let ecp = got.ecp.as_ref().unwrap();
    assert!(ecp.ks.is_some() && ecp.plan.ks.is_some());
    assert_eq!(
        ecp.plan.identity.convention,
        "native-paired-valence-ks-gradient/1"
    );
    assert_eq!(
        ecp.gradient.as_ref().unwrap().convention,
        "native-paired-valence-ks-stationary-finest-mesh/1"
    );
    assert!(!ecp.stability_analyzed && !ecp.physical_accuracy_certified);
    assert!(ecp.dipole.is_none() && ecp.quadrupole.is_none() && ecp.optimization.is_none());
    let g = got.gradient.as_ref().unwrap();
    assert_eq!(g.method, "analytic");
    assert!(g.step.is_none() && g.retained.is_none());
    assert_eq!(g.components.len(), 2);
    assert!(g.net.iter().all(|v| v.abs() < 1e-10));
    assert!(
        got.unc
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
        _ => Box::new(B3lyp),
    }
}

#[test]
fn native_public_references_gradients_and_raw_diagnostics_match_bitwise() {
    let ctx = Ctx::new();
    for (name, charge, mult, spin) in [
        ("SVWN", 0, 1, Spin::Restricted),
        ("PBE", 0, 1, Spin::Restricted),
        ("PBE0", 0, 1, Spin::Restricted),
        ("B3LYP", 0, 1, Spin::Restricted),
        ("PBE", -1, 2, Spin::Unrestricted),
        ("PBE0", 1, 2, Spin::Unrestricted),
    ] {
        let mut job = request();
        job.method.functional = name.into();
        if spin == Spin::Unrestricted {
            job.method.method = "ECP-UKS".into();
        }
        job.mol.charge = charge;
        job.mol.mult = mult;
        let mol = io::parse(&job.mol.geom, io::Format::Xyz, charge, mult).unwrap();
        let pair = ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let mut controls = gradient::Settings::default();
        controls.energy.model.envelope.exponent_ratio = 65536;
        controls.energy.model.envelope.scaled_displacement = 256;
        let native = gradient::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            controls,
            spin,
            functional(name),
            GridSettings::coarse(),
        )
        .unwrap();
        let got = execute(&ctx, &job).unwrap();
        passed(&got);
        assert_eq!(
            got.energy.total.to_bits(),
            native.state.reference.energy_total().to_bits()
        );
        assert_eq!(
            got.diag.residual.to_bits(),
            native.state.reference.residual().to_bits()
        );
        assert_eq!(
            got.gradient.as_ref().unwrap().components,
            native.state.gradient
        );
        let ecp = got.ecp.as_ref().unwrap();
        assert_eq!(ecp.plan, plan_with_ctx(&ctx, &job).unwrap().ecp.unwrap());
        let diagnostics = ecp.ks.as_ref().unwrap();
        assert_eq!(diagnostics.grid_points, native.points);
        assert_eq!(diagnostics.xc_energy.to_bits(), native.xc_energy.to_bits());
        assert_eq!(
            diagnostics.integrated_electrons.to_bits(),
            native.integrated_electrons.to_bits()
        );
        assert_eq!(
            ecp.gradient.as_ref().unwrap().energy_consistency_change,
            native.state.energy_consistency_change
        );
        for (axes, reference) in ecp
            .gradient
            .as_ref()
            .unwrap()
            .refinement
            .iter()
            .zip(&native.state.refinement)
        {
            for axis in 0..3 {
                for (actual, expected) in axes[axis].iter().zip(&reference[axis]) {
                    assert_eq!(actual.radial_order, expected.radial_order);
                    assert_eq!(actual.comparison_order, expected.comparison_order);
                    assert_eq!(actual.changes.net.to_bits(), expected.changes.net.to_bits());
                    assert_eq!(
                        actual.changes.term_sum.to_bits(),
                        expected.changes.term_sum.to_bits()
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn public_gradient_matches_two_independently_reconverged_energy_steps() {
    let ctx = Ctx::new();
    let job = request();
    let got = execute(&ctx, &job).unwrap();
    passed(&got);
    let xyz = [1.85, 0.1, -0.05];
    for axis in 0..3 {
        for step in [2e-4, 1e-4] {
            let energy = |h: f64| {
                let mut m = xyz;
                m[axis] += h / qemicore_common::units::BOHR_PER_ANGSTROM;
                let mut shifted = job.clone();
                shifted.task.prop = "energy".into();
                shifted.mol.geom = format!("Na 0 0 0\nH {} {} {}", m[0], m[1], m[2]);
                let value = execute(&ctx, &shifted).unwrap();
                assert_eq!(value.status, Status::Warn, "{:?}", value.error);
                value.energy.total
            };
            let fd = (energy(step) - energy(-step)) / (2. * step);
            assert!((fd - got.gradient.as_ref().unwrap().components[1][axis]).abs() < 2e-6);
        }
    }
}

#[test]
fn canonical_identity_custom_composition_reports_and_workers_are_bound() {
    let ctx = Ctx::new();
    let job = request();
    let canonical = canonical_spec(&job).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(canonical.engine.convergence, Some(1e-11));
    assert_eq!(canonical.engine.max_iterations, Some(256));
    let mut alias = job.clone();
    alias.method.method = "ecp-rks".into();
    alias.task.prop = "GRADIENT".into();
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    let mut energy = job.clone();
    energy.task.prop = "energy".into();
    assert_eq!(
        canonical_spec(&energy)
            .unwrap()
            .method
            .ecp
            .unwrap()
            .convention,
        "native-paired-valence-ks/1"
    );
    assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
    let mut custom = job.clone();
    custom.method.functional.clear();
    custom.method.xc = Some(
        serde_json::from_value(
            json!({"label":"same","exact":0.37,"terms":[[0.63,"pbe-x"],[0.81,"pbe-c"]]}),
        )
        .unwrap(),
    );
    let a = execute(&ctx, &custom).unwrap();
    passed(&a);
    let mut changed = custom.clone();
    changed.method.xc.as_mut().unwrap().terms[1].0 = 0.62;
    let b = execute(&ctx, &changed).unwrap();
    passed(&b);
    assert_ne!(
        a.ecp
            .as_ref()
            .unwrap()
            .plan
            .ks
            .as_ref()
            .unwrap()
            .functional_hash,
        b.ecp
            .as_ref()
            .unwrap()
            .plan
            .ks
            .as_ref()
            .unwrap()
            .functional_hash
    );
    assert!(
        (a.gradient.as_ref().unwrap().components[1][0]
            - b.gradient.as_ref().unwrap().components[1][0])
            .abs()
            > 1e-5
    );
    let report = qemicore_common::report::markdown::render(&a).unwrap();
    assert!(
        report.contains("Becke-weight response")
            && report.contains("No reconstructed core density")
    );
    for workers in [1, 2, 8] {
        let repeated = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&ctx, &custom).unwrap());
        passed(&repeated);
        assert_eq!(repeated.ecp, a.ecp);
        assert_eq!(repeated.gradient, a.gradient);
        assert_eq!(repeated.energy.total.to_bits(), a.energy.total.to_bits());
    }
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
        caps["ecp"]["ks"]["gradient"]["xc_basis_and_grid_response"],
        true
    );
    assert_eq!(caps["ecp"]["ks"]["gradient"]["numerical_fallback"], false);
}

#[test]
fn full_cache_replay_attests_gradients_xc_and_common_mesh_evidence() {
    use qemicore_common::schema::cache::AuditOutcome;
    let ctx = Ctx::new();
    let job = request();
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
        ("/gradient/components/1/0", json!(42.)),
        ("/gradient/method", json!("numerical")),
        ("/gradient/max_component", json!(42.)),
        ("/gradient/net/0", json!(42.)),
        (
            "/ecp/gradient/convention",
            json!("native-paired-hf-stationary-finest-mesh/1"),
        ),
        ("/ecp/gradient/energy_consistency_change/1/0", json!(0.02)),
        ("/ecp/gradient/refinement/1/0/0/radial_order", json!(1)),
        ("/ecp/ks/xc_energy", json!(42.)),
        ("/ecp/plan/ks/functional_hash", json!("0".repeat(64))),
        ("/ecp/gradient", Value::Null),
        ("/gradient", Value::Null),
    ] {
        let mut altered = value.clone();
        *altered.pointer_mut(pointer).unwrap() = replacement;
        db.record(&key, &serde_json::from_value(altered).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{pointer}");
        assert_eq!(fresh.ecp, clean.ecp);
        assert_eq!(fresh.gradient, clean.gradient);
    }
    let mut altered = clean.clone();
    altered.gradient.as_mut().unwrap().components[1][0] += 1e-3;
    db.record(&key, &altered, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, &job, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(db.lookup(&key).unwrap().unwrap().gradient, altered.gradient);
    assert_eq!(ctx.memory().used(), 0);
}
