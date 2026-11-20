use super::*;
use qemicore_common::schema::result::Status;

fn request(geometry: &str, method: &str, mult: u32, charge: i32) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": geometry, "charge": charge, "mult": mult},
            "method": {"method": method, "basis": "6-31G"},
            "engine": {"stability": {"mode": "off"}},
            "task": {"charges": "hirshfeld-i"}
        })
        .to_string(),
    )
    .unwrap()
}
fn block(result: &CalcResult) -> &HirshfeldIBlock {
    match result.props.as_ref().unwrap().hirshfeld_i.as_ref().unwrap() {
        HirshfeldIResult::Computed { data } => data,
        HirshfeldIResult::Unavailable { error } => panic!("{error:?}"),
    }
}

#[test]
fn water_is_conserved_symmetric_and_records_native_ionic_references() {
    let spec = request(
        "O 0 0 0\nH 0 0.75716 0.58626\nH 0 -0.75716 0.58626",
        "RHF",
        1,
        0,
    );
    let result = crate::execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.status, Status::Ok, "{:?}", result.warnings);
    let data = block(&result);
    assert!(data.converged, "{data:?}");
    assert!(data.residual <= 1e-6);
    assert!((data.electrons - 10.0).abs() < 1e-4);
    assert!(data.charges.iter().sum::<f64>().abs() < 1e-4);
    assert!((data.charges[1] - data.charges[2]).abs() < 1e-7);
    assert!(data.charges[0] < 0.0 && data.charges[1] > 0.0);
    assert!(data.references.iter().any(|r| r.z == 8 && r.electrons == 9));
    assert!(data.references.iter().any(|r| r.z == 1 && r.electrons == 0));
    assert!(result.props.as_ref().unwrap().hirshfeld.is_none());
    assert!(is_current(&result, &spec));
    let json = result.to_json().unwrap();
    assert_eq!(CalcResult::from_json(&json).unwrap().props, result.props);
}

#[test]
fn iteration_limits_missing_records_and_tampered_cache_records_are_not_current() {
    let mut spec = request("H 0 0 -0.37\nH 0 0 0.37", "RHF", 1, 0);
    let result = crate::execute(&Ctx::new(), &spec).unwrap();
    assert!(is_current(&result, &spec), "{:?}", block(&result));
    for change in 0..10 {
        let mut altered = result.clone();
        let HirshfeldIResult::Computed { data } = altered
            .props
            .as_mut()
            .unwrap()
            .hirshfeld_i
            .as_mut()
            .unwrap()
        else {
            unreachable!()
        };
        match change {
            0 => data.method.push_str("old"),
            1 => data.geometry_hash.clear(),
            2 => data.basis.clear(),
            3 => data.converged = false,
            4 => data.charges[0] += 0.1,
            5 => data.populations[0] = f64::NAN,
            6 => data.residual = -1.0,
            7 => data.references.clear(),
            8 => data.grid.radial = Some(1),
            _ => data.references[0].multiplicity += 1,
        }
        assert!(!is_current(&altered, &spec), "mutation {change}");
    }
    let mut missing = result;
    missing.props.as_mut().unwrap().hirshfeld_i = None;
    assert!(!is_current(&missing, &spec));
    spec.task.hirshfeld_i = Some(HirshfeldISpec {
        max_iterations: Some(1),
        convergence: Some(1e-16),
        mixing: None,
    });
    let limited = crate::execute(&Ctx::new(), &spec).unwrap();
    assert!(!block(&limited).converged);
    assert!(
        limited
            .warnings
            .iter()
            .any(|w| w.code == "HIRSHFELD_I_NOT_CONVERGED")
    );
    assert!(!is_current(&limited, &spec));
}

#[test]
fn controls_grid_identity_and_refusals_are_explicit() {
    let spec = request("H 0 0 0", "UHF", 2, 0);
    let canonical = crate::settings::canonical_spec(&spec).unwrap();
    assert_eq!(
        canonical.task.hirshfeld_i,
        Some(super::canonical(HirshfeldISpec::default()).unwrap())
    );
    let mut explicit = spec.clone();
    explicit.task = canonical.task.clone();
    assert_eq!(
        crate::settings::canonical_spec(&explicit).unwrap(),
        canonical
    );
    let plan = crate::plan(&spec, u64::MAX).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    assert!(
        plan.memory.required_bytes
            >= workspace_bytes(&Ctx::new(), &mol, &basis, GridSettings::default()).unwrap()
    );
    for value in [0.0, -1.0, 1.1, f64::NAN] {
        explicit.task.hirshfeld_i.as_mut().unwrap().mixing = Some(value);
        assert!(crate::settings::canonical_spec(&explicit).is_err());
    }
    explicit = spec.clone();
    explicit.task.budget = Some("1m".into());
    assert!(crate::settings::canonical_spec(&explicit).is_err());
    explicit = spec.clone();
    explicit.task.charges = Some("hirshfeld".into());
    explicit.task.hirshfeld_i = Some(HirshfeldISpec::default());
    assert!(crate::settings::canonical_spec(&explicit).is_err());
    assert!(JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0","mult":2},"task":{"charges":"hirshfeld-i","hirshfeld_i":{"unknown":1}}}"#).is_err());
}

#[test]
fn admitted_workspace_open_shell_and_cancellation() {
    let spec = request("H 0 0 0", "UHF", 2, 0);
    let ctx = Ctx::new();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let scf = qemicore_scf::rohf::run(
        &ctx,
        &mol,
        &basis,
        &qemicore_ints::MdEngine::new(),
        qemicore_scf::driver::ScfSettings::default(),
    )
    .unwrap();
    let density = scf.density_total().unwrap();
    let grid = GridSettings::default();
    let bytes = workspace_bytes(&ctx, &mol, &basis, grid).unwrap();
    let exact = charges(
        &Ctx::new().with_memory_limit(bytes),
        &mol,
        &basis,
        &density,
        grid,
        HirshfeldISpec::default(),
    )
    .unwrap();
    assert!(exact.converged && exact.charges[0].abs() < 1e-5);
    assert!(
        charges(
            &Ctx::new().with_memory_limit(bytes - 1),
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .is_err()
    );
    let mut modified = basis.clone();
    modified.shells[0].exponents[0] *= 1.1;
    assert!(workspace_bytes(&ctx, &mol, &modified, grid).is_err());
    ctx.cancel_token().cancel();
    assert!(
        charges(
            &ctx,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .is_err()
    );
}

#[test]
fn refined_grid_and_damped_iteration_preserve_water_populations() {
    let mol = crate::settings::molecule_of(&request(
        "O 0 0 0\nH 0 0.75716 0.58626\nH 0 -0.75716 0.58626",
        "RHF",
        1,
        0,
    ))
    .unwrap();
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let scf = qemicore_scf::rhf::run(
        &ctx,
        &mol,
        &basis,
        &qemicore_ints::MdEngine::new(),
        qemicore_scf::driver::ScfSettings::default(),
    )
    .unwrap();
    let medium = charges(
        &ctx,
        &mol,
        &basis,
        &scf.density,
        GridSettings::medium(),
        HirshfeldISpec::default(),
    )
    .unwrap();
    let fine = charges(
        &ctx,
        &mol,
        &basis,
        &scf.density,
        GridSettings::fine(),
        HirshfeldISpec {
            mixing: Some(0.5),
            ..HirshfeldISpec::default()
        },
    )
    .unwrap();
    assert!(medium.converged && fine.converged);
    assert!(fine.points > medium.points);
    for (a, b) in medium.charges.iter().zip(&fine.charges) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

#[test]
fn charged_open_shell_and_correlated_jobs_label_the_scf_reference() {
    for (method, mult, charge, expected) in [
        ("UHF", 2, 0, 1.0),
        ("ROHF", 2, 0, 1.0),
        ("RHF", 1, -1, 2.0),
        ("MP2", 1, -1, 2.0),
        ("LDA", 1, -1, 2.0),
    ] {
        let mut spec = request("H 0 0 0", method, mult, charge);
        if method == "LDA" {
            spec.method.method = "HF".into();
            spec.method.functional = "LDA".into();
        }
        let result = crate::execute(&Ctx::new(), &spec).unwrap();
        let data = block(&result);
        assert!(data.converged, "{method}: {data:?}");
        assert_eq!(data.density, "scf-spin-summed");
        assert!((data.electrons - expected).abs() < 1e-5);
        assert!((data.charges[0] - f64::from(charge)).abs() < 1e-5);
        assert!(is_current(&result, &spec));
    }
    let spec = request("H 0 0 0", "UHF", 2, 0);
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let refusal = analyze(
        &Ctx::new().with_memory_limit(1),
        &mol,
        &basis,
        &Matrix::square(basis.n_functions()),
        GridSettings::default(),
        HirshfeldISpec::default(),
    );
    assert!(matches!(refusal, Err(QError::MemoryExceeded { .. })));
}
