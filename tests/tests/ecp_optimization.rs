//! Registered-pair geometry searches retain actual native trials and final states.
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
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

fn job() -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"Na 0 0 0\nCl 0 0 2.6"},
        "method":{"method":"ECP-RHF","basis":"LANL2DZ"},"task":{"prop":"optimize"},
        "engine":{"opt":{"max_cycles":1}}}))
    .unwrap()
}
fn atom(method: &str) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"Na 0 0 0","mult":2},
        "method":{"method":method,"basis":"LANL2DZ"},"task":{"prop":"optimize"}}))
    .unwrap()
}
fn checked(result: &CalcResult) {
    let ecp = result.ecp.as_ref().unwrap();
    let journal = ecp.optimization.as_ref().unwrap();
    let opt = result.opt.as_ref().unwrap();
    assert!(result.diag.converged);
    assert!(!ecp.physical_accuracy_certified && !journal.minimum_verified);
    assert!(opt.verification.is_none());
    let last = journal.cycles.last().map_or(0, |c| c.accepted);
    assert_eq!(last + 1, journal.evaluations.len());
    assert_eq!(journal.final_evaluation, journal.evaluations[last]);
    assert_eq!(journal.final_evaluation.geometry, opt.geometry);
    assert_eq!(
        journal.final_evaluation.energy.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(
        journal.final_evaluation.gradient,
        result.gradient.as_ref().unwrap().components
    );
    assert_eq!(
        opt.initial_energy.to_bits(),
        journal.evaluations[0].energy.to_bits()
    );
    assert_eq!(journal.cycles.len(), opt.cycles);
    for row in &journal.evaluations {
        assert_eq!(row.diagnostics_hash.len(), 64);
    }
    let text = qemicore_common::report::markdown::render(result).unwrap();
    assert!(text.contains("independent exact final-state replay"));
}

#[test]
fn canonical_controls_constraints_aliases_and_legacy_identities_are_stable() {
    let mut request = job();
    request.engine.opt.as_mut().unwrap().constraints =
        Some(vec![qemicore_common::schema::job::ConstraintSpec {
            kind: "BOND".into(),
            atoms: vec![1, 2],
            value: None,
        }]);
    let first = canonical_spec(&request).unwrap();
    assert_eq!(first, canonical_spec(&first).unwrap());
    assert_eq!(first.engine.max_iterations, Some(200));
    assert!(first.task.step.is_none());
    assert!(
        first
            .engine
            .opt
            .as_ref()
            .unwrap()
            .constraints
            .as_ref()
            .unwrap()[0]
            .value
            .is_some()
    );
    let mut alias = first.clone();
    alias.task.prop = "OPTIMIZE".into();
    alias.method.method = "ecp-rhf".into();
    alias.engine.opt.as_mut().unwrap().coordinates = Some("CARTESIAN".into());
    assert_eq!(first, canonical_spec(&alias).unwrap());
    for prop in ["energy", "gradient"] {
        let mut legacy = request.clone();
        legacy.task.prop = prop.into();
        legacy.engine.opt = None;
        let legacy = canonical_spec(&legacy).unwrap();
        assert!(legacy.engine.opt.is_none());
        assert_eq!(legacy, canonical_spec(&legacy).unwrap());
    }
}

#[test]
fn nonzero_native_steps_final_pair_parity_and_restartable_cycle_limit() {
    let request = job();
    let ctx = Ctx::new();
    let plan = plan_with_ctx(&ctx, &request).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let result = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    checked(&result);
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
    assert_eq!(result.opt.as_ref().unwrap().cycles, 1);
    assert_eq!(result.run.id, plan.run_id);
    assert!(
        db.lookup(&CacheKey::of(&request).unwrap())
            .unwrap()
            .is_none()
    );
    let ecp = result.ecp.as_ref().unwrap();
    let journal = ecp.optimization.as_ref().unwrap();
    assert_ne!(
        journal.requested_geometry,
        journal.final_evaluation.geometry
    );
    assert_ne!(plan.ecp.unwrap().basis_hash, ecp.plan.basis_hash);
    assert!(result.energy.total < result.opt.as_ref().unwrap().initial_energy);
    let mut mol =
        qemicore_mol::io::parse(&request.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    for (a, p) in mol.atoms.iter_mut().zip(&journal.final_evaluation.geometry) {
        a.position = qemicore_mol::Point::bohr(p[0], p[1], p[2]);
    }
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let native = qemicore_scf::model::extended::gradient::rhf(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        qemicore_scf::model::extended::gradient::Settings {
            envelope: qemicore_ints::relativistic::semilocal::analytic::extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        native.result.reference.scf.energy_total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(
        native.result.gradient,
        result.gradient.as_ref().unwrap().components
    );
    drop(native);
    drop(pair);
    let mut restart = request.clone();
    let angstrom = |x| qemicore_common::units::Length::bohr(x).as_angstrom();
    restart.mol.geom = format!(
        "Na {:.17} {:.17} {:.17}\nCl {:.17} {:.17} {:.17}",
        angstrom(mol.atoms[0].position.x),
        angstrom(mol.atoms[0].position.y),
        angstrom(mol.atoms[0].position.z),
        angstrom(mol.atoms[1].position.x),
        angstrom(mol.atoms[1].position.y),
        angstrom(mol.atoms[1].position.z)
    );
    restart.engine.opt.as_mut().unwrap().max_cycles = Some(16);
    let resumed = execute(&ctx, &restart).unwrap();
    checked(&resumed);
    assert_eq!(resumed.status, Status::Warn, "{:?}", resumed.error);
    assert!(resumed.opt.as_ref().unwrap().converged);
    assert_ne!(result.run.id, resumed.run.id);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn changed_constraint_target_is_enforced_before_initial_evaluation() {
    let mut request = job();
    request.engine.opt.as_mut().unwrap().constraints =
        Some(vec![qemicore_common::schema::job::ConstraintSpec {
            kind: "bond".into(),
            atoms: vec![1, 2],
            value: Some(2.38),
        }]);
    let ctx = Ctx::new();
    let result = execute(&ctx, &request).unwrap();
    checked(&result);
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let opt = result.opt.as_ref().unwrap();
    assert!(opt.converged);
    assert!((opt.constraints[0].value - 2.38).abs() < 1e-10);
    let journal = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert_ne!(journal.requested_geometry, journal.evaluations[0].geometry);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn atomic_uhf_and_both_rohf_conventions_keep_final_gradient_references() {
    for (method, convention) in [
        ("ECP-UHF", None),
        ("ECP-ROHF", Some("roothaan")),
        ("ECP-ROHF", Some("davidson")),
    ] {
        let mut request = atom(method);
        request.engine.rohf_convention = convention.map(str::to_owned);
        let ctx = Ctx::new();
        let result = execute(&ctx, &request).unwrap();
        checked(&result);
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        assert_eq!(result.opt.as_ref().unwrap().cycles, 0);
        let mut gradient = request.clone();
        gradient.task.prop = "gradient".into();
        gradient.engine.opt = None;
        let reference = execute(&ctx, &gradient).unwrap();
        assert_eq!(result.energy, reference.energy);
        assert_eq!(result.gradient, reference.gradient);
        let mut ecp = result.ecp.clone().unwrap();
        ecp.optimization = None;
        assert_eq!(Some(ecp), reference.ecp);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn molecular_spin_steps_match_the_existing_native_surfaces() {
    use qemicore_workflow::model::extended::{Controls, Family, Surface};
    for (method, convention, family) in [
        ("ECP-UHF", None, Family::Uhf),
        (
            "ECP-ROHF",
            Some("roothaan"),
            Family::Rohf(qemicore_scf::rohf::Convention::Roothaan),
        ),
        (
            "ECP-ROHF",
            Some("davidson"),
            Family::Rohf(qemicore_scf::rohf::Convention::Davidson),
        ),
    ] {
        let mut request = job();
        request.mol.geom = "Na 0 0 0\nCl 0 0 2.38".into();
        request.mol.charge = 1;
        request.mol.mult = 2;
        request.method.method = method.into();
        request.engine.rohf_convention = convention.map(str::to_owned);
        let ctx = Ctx::new();
        let result = execute(&ctx, &request).unwrap();
        checked(&result);
        let molecule =
            qemicore_mol::io::parse(&request.mol.geom, qemicore_mol::io::Format::Xyz, 1, 2)
                .unwrap();
        let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ", &molecule).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(
                |(atom, potential)| qemicore_ints::relativistic::semilocal::Site {
                    atom,
                    potential,
                },
            )
            .collect();
        let surface = Surface::new(
            &ctx,
            &molecule,
            pair.basis(),
            &sites,
            Controls {
                envelope: qemicore_ints::relativistic::semilocal::analytic::extended::Envelope {
                    exponent_ratio: 65536,
                    scaled_displacement: 256,
                },
                ..Controls::default()
            },
            family,
        )
        .unwrap();
        let native = surface
            .optimize(
                &ctx,
                &molecule,
                qemicore_opt::Settings {
                    max_cycles: 1,
                    ..Default::default()
                },
                &[],
            )
            .unwrap();
        assert_eq!(
            result.energy.total.to_bits(),
            native.final_state.result.energy_total().to_bits()
        );
        assert_eq!(
            result.gradient.as_ref().unwrap().components,
            native.final_state.result.gradient()
        );
        let opt = result.opt.as_ref().unwrap();
        assert_eq!(opt.cycles, 1);
        assert_eq!(opt.converged, native.optimization.converged);
        for (p, a) in opt.geometry.iter().zip(&native.optimization.molecule.atoms) {
            assert_eq!(
                p.map(f64::to_bits),
                [a.position.x, a.position.y, a.position.z].map(f64::to_bits)
            );
        }
        drop(native);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_live_parent_cancellation_and_cache_readmission() {
    let request = atom("ECP-UHF");
    let plan = plan_with_ctx(&Ctx::new(), &request).unwrap();
    let bytes = plan.memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    checked(&store::execute_cached(&ctx, &request, Some(&mut db)).unwrap());
    assert!(
        store::execute_cached(&ctx, &request, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let held = ctx.reserve_memory(1).unwrap();
    let failed = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(failed.run.id, plan.run_id);
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute(&short, &request).unwrap().error.unwrap().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        store::execute_cached(&ctx, &request, Some(&mut db))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn trajectory_final_provenance_and_summary_tampering_require_native_replay() {
    let ctx = Ctx::new();
    let request = atom("ECP-UHF");
    let key = CacheKey::of(&request).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    checked(&clean);
    let original = serde_json::to_value(&clean).unwrap();
    for (path, value) in [
        ("/ecp/optimization/evaluations/0/energy", json!(-999.)),
        ("/ecp/optimization/evaluations/0/geometry/0/0", json!(0.1)),
        (
            "/ecp/optimization/final_evaluation/diagnostics_hash",
            json!("0".repeat(64)),
        ),
        ("/ecp/optimization/minimum_verified", json!(true)),
        ("/ecp/optimization", Value::Null),
        ("/opt/initial_energy", json!(-999.)),
        ("/opt/converged", json!(false)),
    ] {
        let mut altered = original.clone();
        *altered.pointer_mut(path).unwrap() = value;
        let altered: CalcResult = serde_json::from_value(altered).unwrap();
        db.record(&key, &altered, None).unwrap();
        let fresh = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        checked(&fresh);
        assert!(!fresh.run.cached, "{path}");
        assert_eq!(fresh.ecp, clean.ecp);
        assert_eq!(fresh.opt, clean.opt);
    }
    let mut changed = clean.clone();
    changed
        .ecp
        .as_mut()
        .unwrap()
        .optimization
        .as_mut()
        .unwrap()
        .minimum_verified = true;
    db.record(&key, &changed, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, &request, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert!(
        audit
            .cache_audit
            .unwrap()
            .differing_fields
            .contains(&"/ecp".into())
    );
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, changed.ecp);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_controls_and_invalid_constraints_fail_before_native_search() {
    let base = serde_json::to_value(job()).unwrap();
    for (field, value) in [
        ("coordinates", json!("internal")),
        ("max_cycles", json!(257)),
        ("max_cycles", json!(0)),
        ("follow", json!(0)),
        ("recompute_hessian", json!(1)),
        ("max_force", json!(-1.)),
        ("constraints", json!([{"kind":"bond","atoms":[0,2]}])),
        (
            "constraints",
            json!([{"kind":"bond","atoms":[1,2],"value":-1.}]),
        ),
    ] {
        let mut value0 = base.clone();
        value0["engine"]["opt"][field] = value;
        let request: JobSpec = serde_json::from_value(value0).unwrap();
        assert!(canonical_spec(&request).is_err(), "{field}");
    }
    let mut request = job();
    request.engine.convergence = Some(1e-8);
    assert!(canonical_spec(&request).is_err());
    request = job();
    request.task.prop = "energy".into();
    assert!(canonical_spec(&request).is_err());
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["ecp"]["optimization"]["minimum_verified"], false);
}

struct CancelCycle(Ctx);

#[test]
fn explicit_and_implicit_angle_dihedral_targets_are_canonical_fixed_points() {
    let mut request = atom("ECP-UHF");
    request.mol.geom = "Na 0 0 0\nCl 1.8 0 0\nNa 1.8 1.8 0\nCl 1.8 1.8 1.8".into();
    request.mol.mult = 1;
    for value in [None, Some(77.123_456_789_123_45)] {
        request.engine.opt = Some(qemicore_common::schema::job::OptSpec {
            constraints: Some(vec![
                qemicore_common::schema::job::ConstraintSpec {
                    kind: "angle".into(),
                    atoms: vec![1, 2, 3],
                    value,
                },
                qemicore_common::schema::job::ConstraintSpec {
                    kind: "dihedral".into(),
                    atoms: vec![1, 2, 3, 4],
                    value,
                },
            ]),
            ..Default::default()
        });
        let mut canonical = canonical_spec(&request).unwrap();
        let hash = canonical.content_hash().unwrap();
        for _ in 0..4 {
            canonical = canonical_spec(&canonical).unwrap();
            assert_eq!(canonical.content_hash().unwrap(), hash);
        }
        if let Some(value) = value {
            for constraint in canonical.engine.opt.unwrap().constraints.unwrap() {
                assert_eq!(constraint.value.unwrap().to_bits(), value.to_bits());
            }
        }
    }
}

impl qemicore_common::ctx::ProgressSink for CancelCycle {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if matches!(event.detail, qemicore_common::ctx::Detail::OptCycle { .. }) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn live_cancellation_after_an_actual_cycle_releases_all_trial_owners() {
    let base = Ctx::new();
    let ctx = base
        .clone()
        .with_progress(std::sync::Arc::new(CancelCycle(base)));
    let request = job();
    let mut db = SqliteStore::in_memory().unwrap();
    let result = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        db.lookup(&CacheKey::of(&request).unwrap())
            .unwrap()
            .is_none()
    );
}

#[test]
fn optimizer_plan_prices_full_callback_history_and_cache_payload() {
    let mut request = atom("ECP-UHF");
    request.engine.opt = Some(qemicore_common::schema::job::OptSpec {
        max_cycles: Some(1),
        ..Default::default()
    });
    let small = plan_with_ctx(&Ctx::new(), &request).unwrap();
    request.engine.opt.as_mut().unwrap().max_cycles = Some(256);
    let large = plan_with_ctx(&Ctx::new(), &request).unwrap();
    let native = qemicore_opt::Settings {
        max_cycles: 256,
        ..Default::default()
    };
    let count = native.maximum_energy_gradient_evaluations().unwrap();
    let small_count = qemicore_opt::Settings {
        max_cycles: 1,
        ..Default::default()
    }
    .maximum_energy_gradient_evaluations()
    .unwrap();
    assert_eq!(
        large.memory.required_bytes - small.memory.required_bytes,
        (count as u64 - small_count as u64) * 4096
    );
    let result = execute(&Ctx::new(), &request).unwrap();
    checked(&result);
    let mut enlarged = result.clone();
    let journal = enlarged
        .ecp
        .as_mut()
        .unwrap()
        .optimization
        .as_mut()
        .unwrap();
    let mut row = journal.evaluations[0].clone();
    row.geometry = vec![[1.234_567_890_123_456e100; 3]; 4];
    row.gradient = vec![[1.234_567_890_123_456e-100; 3]; 4];
    journal.evaluations = vec![row; count];
    journal.cycles = vec![
        qemicore_common::schema::interaction_optimization::Cycle {
            accepted: 1,
            energy: 1.234_567_890_123_456e100,
            energy_change: 1.234_567_890_123_456e100,
            max_force: 1.234_567_890_123_456e100,
            rms_force: 1.234_567_890_123_456e100,
            max_displacement: 1.234_567_890_123_456e100,
            rms_displacement: 1.234_567_890_123_456e100,
            trust_radius: 1.234_567_890_123_456e100,
            rejected: 5,
            hessian_updated: true
        };
        256
    ];
    assert!(enlarged.to_json().unwrap().len() < 4 << 20);
}
