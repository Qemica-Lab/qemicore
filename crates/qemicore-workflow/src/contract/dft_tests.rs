use super::*;
use qemicore_common::schema::job::JobSpec;

#[test]
fn automatic_and_pinned_cache_reports_do_not_leak_between_requests() {
    use crate::store::{SqliteStore, execute_cached};
    let ctx = qemicore_common::ctx::Ctx::new();
    let auto = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"task":{"target":"40 kcal/mol"},"engine":{"grid":{}}}"#).unwrap();
    let pinned = crate::settings::canonical_spec(&auto).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &pinned, Some(&mut store)).unwrap();
    assert!(first.plan.contract.is_none());
    let automatic = execute_cached(&ctx, &auto, Some(&mut store)).unwrap();
    assert!(!automatic.run.cached);
    assert_eq!(automatic.energy, first.energy);
    assert!(automatic.plan.contract.as_ref().unwrap().met);
    assert!(
        execute_cached(&ctx, &auto, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let mut other = auto.clone();
    other.task.target = Some("45 kcal/mol".into());
    let changed = execute_cached(&ctx, &other, Some(&mut store)).unwrap();
    assert!(!changed.run.cached);
    assert_eq!(changed.energy, automatic.energy);
    assert_ne!(
        changed.plan.contract.unwrap().target.to_bits(),
        automatic.plan.contract.unwrap().target.to_bits()
    );
    let again = execute_cached(&ctx, &pinned, Some(&mut store)).unwrap();
    assert!(!again.run.cached);
    assert!(again.plan.contract.is_none());
}

#[test]
fn measured_dft_models_are_selected_by_prediction_not_static_order() {
    assert_eq!(LADDER.len(), 10);
    for rung in LADDER.iter().filter(|r| r.functional.is_some()) {
        let model = dft::CALIBRATION
            .model(rung.model_method(), rung.basis)
            .unwrap();
        assert_eq!(model.residuals.len(), 21);
        assert_eq!(dft::CALIBRATION.engine, env!("CARGO_PKG_VERSION"));
        assert!(effective_error(rung) >= reference_error());
        let predict = |r: &Rung| if r == rung { 1.0 } else { 2.0 };
        let selected = select_within(1.0, None, &predict).unwrap();
        assert_eq!(selected.rung, *rung);
        assert!(selected.rationale.contains(rung.model_method()));
        let term = unverified_contract_term(selected.level);
        assert!(term.coverage.is_none());
        assert_eq!(
            term.calibration.as_ref().unwrap().dataset.as_deref(),
            Some("data/benchmarks/dft-ladder-reactions.json")
        );
        assert!(estimator_is_current(
            &qemicore_common::ctx::Ctx::new(),
            &term,
            None
        ));
        let next = escalate(&selected_with(rung), 0.001, "test", &predict).unwrap();
        assert!(effective_error(&next.rung) < effective_error(rung));
        assert_ne!(next.rung, *rung);
        assert!(next.escalated_from[0].starts_with(rung.model_method()));
    }
    assert!(select_within(1.0, None, &|_| f64::INFINITY).is_err());
    assert!(select_within(1.0, None, &|_| f64::NAN).is_err());
    assert!(select_within(1.0, None, &|_| -1.0).is_err());
}

fn selected_with(rung: &Rung) -> Selection {
    selection_for(*rung, effective_error(rung) + 1e-6, None, &|_| 1.0).unwrap()
}

#[test]
fn automatic_dft_resolution_materializes_grid_before_hashing() {
    // Planning-only cost crossover fixture; no large SCF is executed and no
    // chemical applicability to this separated hydrogen array is asserted.
    // PBE0's per-atom term grows as atoms·n², MP2/cc-pVDZ's dense build as
    // n⁴; at 384 atoms PBE0 is predicted at 3.7e4 s and MP2/cc-pVDZ at
    // 6.7e4 s. (At 128 atoms, since the dense constant became 3.3e-9,
    // MP2/cc-pVDZ is the cheaper of the two.)
    let geom = (0..384)
        .map(|i| format!("H {} 0 0", i * 3))
        .collect::<Vec<_>>()
        .join("\n");
    let pbe0 = LADDER
        .iter()
        .find(|r| r.functional == Some("PBE0"))
        .unwrap();
    // The job is a singlet, so the figure it is selected on is the
    // closed-shell one: the pooled figure is looser and admits cheaper rungs.
    let closed = effective_error_for(pbe0, Some(SpinClass::ClosedShell));
    let target = format!("{} Ha", closed + 1e-6);
    let auto = JobSpec::from_json(&serde_json::json!({"mol":{"geom":geom},"task":{"target":target},"engine":{"fock":"dense"}}).to_string()).unwrap();
    let resolved = crate::settings::resolve(&auto).unwrap();
    assert_eq!(
        resolved.contract.as_ref().unwrap().rung.functional,
        Some("PBE0")
    );
    assert!(resolved.grid.is_some());
    assert!(resolved.spec.engine.grid.is_some());
    let mut pinned = auto.clone();
    pinned.task.target = None;
    pbe0.apply_to(&mut pinned);
    assert_eq!(
        resolved.spec.content_hash().unwrap(),
        crate::settings::canonical_spec(&pinned)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    let plan = crate::plan(&auto, u64::MAX).unwrap();
    assert_eq!(plan.plan.level, "PBE0/6-31G*");
    assert!(!plan.plan.contract.unwrap().coverage_verified);
}

#[test]
fn native_dft_timing_has_explicit_measured_scope() {
    let base = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"6-31G*","functional":"PBE"}}"#).unwrap();
    let canonical = crate::settings::canonical_spec(&base).unwrap();
    let predict = |spec: &JobSpec| crate::settings::predictor(spec)("RHF", &spec.method.basis);
    assert!(predict(&base).is_finite());
    assert_eq!(predict(&base).to_bits(), predict(&canonical).to_bits());
    for mutation in 0..4 {
        let mut other = base.clone();
        match mutation {
            0 => other.method.basis = "STO-3G".into(),
            1 => other.mol.mult = 3,
            2 => {
                other.engine.grid =
                    Some(serde_json::from_value(serde_json::json!({"preset":"coarse"})).unwrap());
            }
            _ => other.method.functional = "unmeasured".into(),
        }
        assert!(!predict(&other).is_finite(), "mutation {mutation}");
    }
    let mut auto = base;
    auto.method = qemicore_common::schema::job::MethodSpec::default();
    auto.task.target = Some("60 kcal/mol".into());
    let resolved = crate::settings::resolve(&auto).unwrap();
    let chosen = resolved.contract.unwrap();
    let predict = crate::settings::rung_predictor(&auto);
    // H2 is a singlet: the rungs that meet the target are the ones whose
    // closed-shell claim does, which is every rung the pooled claim admits
    // and possibly more.
    assert_eq!(chosen.class, Some(SpinClass::ClosedShell));
    for rung in &LADDER {
        if effective_error_for(rung, chosen.class) <= chosen.target {
            assert!(chosen.predicted_seconds <= predict(rung));
        }
    }
}

#[test]
fn explicit_default_grid_keeps_auto_selection_and_escalation_on_dft() {
    let auto = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"task":{"target":"40 kcal/mol"},"engine":{"grid":{}}}"#).unwrap();
    let resolved = crate::settings::resolve(&auto).unwrap();
    let selection = resolved.contract.unwrap();
    assert!(selection.rung.functional.is_some());
    let predict = crate::settings::rung_predictor(&auto);
    for rung in WAVEFUNCTION_LADDER {
        assert!(!predict(&rung).is_finite());
    }
    if let Some(next) = escalate(&selection, 0.002, "test", &predict) {
        assert!(next.rung.functional.is_some());
        assert!(effective_error(&next.rung) < effective_error(&selection.rung));
    }
    let mut tight = auto.clone();
    tight.task.target = Some("1 kcal/mol".into());
    let error = crate::settings::resolve(&tight).err().unwrap();
    for remedy in crate::remediation::for_error(&error, &tight) {
        if let qemicore_common::schema::remediation::Action::Patch { patch } = remedy.action {
            let mut value = serde_json::to_value(&tight).unwrap();
            qemicore_common::schema::remediation::apply(&mut value, &patch).unwrap();
            let fixed = JobSpec::from_json(&value.to_string()).unwrap();
            assert!(crate::settings::resolve(&fixed).is_ok());
        }
    }
}

#[test]
fn full_rung_identity_distinguishes_functionals_and_clears_previous_xc() {
    let mut spec = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"xc":{"exact":0.0,"terms":[[1.0,"slater"]]}}}"#).unwrap();
    let rung = Rung {
        functional: Some("PBE"),
        basis: "6-31G*",
        ..LADDER[0]
    };
    rung.apply_to(&mut spec);
    assert_eq!(rung.model_method(), "PBE");
    assert_eq!(spec.method.method, "RHF");
    assert_eq!(spec.method.functional, "PBE");
    assert!(spec.method.xc.is_none());
    let pbe = crate::settings::resolve(&spec).unwrap();
    assert!(pbe.grid.is_some());
    Rung {
        functional: Some("BLYP"),
        ..rung
    }
    .apply_to(&mut spec);
    let blyp = crate::settings::resolve(&spec).unwrap();
    assert_ne!(
        pbe.spec.content_hash().unwrap(),
        blyp.spec.content_hash().unwrap()
    );
    LADDER[0].apply_to(&mut spec);
    assert!(spec.method.functional.is_empty());
    assert!(crate::settings::resolve(&spec).unwrap().grid.is_none());
}

#[test]
fn pinned_functionals_and_custom_xc_are_not_silently_reinterpreted_as_auto() {
    for method in [
        r#"{"functional":"PBE"}"#,
        r#"{"xc":{"exact":0.0,"terms":[[1.0,"slater"]]}}"#,
    ] {
        let spec = JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{method},"task":{{"target":"25 kcal/mol"}}}}"#)).unwrap();
        let error = crate::settings::resolve(&spec).err().unwrap();
        assert!(matches!(error, QError::InvalidInput { field, .. } if field == "task.target"));
    }
}
