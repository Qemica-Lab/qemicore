//! Native molecular populations, public requests, cache and explicit refusals.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        bader::{BaderBlock, BaderResult, BaderSpec},
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::Length,
};
use qemicore_workflow::{
    bader, execute, settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

#[path = "bader_workflow/owned.rs"]
mod owned;

fn request() -> Value {
    json!({"mol":{"geom":"H 0 0 -0.37\nH 0 0 0.37"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"},"fock":"dense"},"task":{"charges":"bader","bader":{"spacing":0.3,"padding":5.0,"association_radius":0.5}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn data(r: &CalcResult) -> &BaderBlock {
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    match r.props.as_ref().unwrap().bader.as_ref().unwrap() {
        BaderResult::Computed { data } => data,
        BaderResult::Unavailable { error } => panic!("{error}"),
    }
}

#[test]
fn job_matches_native_density_and_preserves_energy_and_other_properties() {
    let ctx = Ctx::new();
    let input = spec(&request());
    let result = execute(&ctx, &input).unwrap();
    let block = data(&result);
    assert_eq!(block.method, bader::METHOD);
    assert_eq!(block.basins.len(), 2);
    assert!(block.charges.iter().all(Option::is_some), "{block:?}");
    assert!(block.electron_difference.abs() < 2e-3, "{block:?}");
    assert!(block.partition_difference.abs() < 2e-12);
    assert!(block.unassigned_electrons.abs() < 1e-15);
    let resolved = settings::resolve(&input).unwrap();
    let mol =
        qemicore_mol::io::xyz::parse(&input.mol.geom, input.mol.charge, input.mol.mult).unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let reference =
        qemicore_scf::rhf::run(&ctx, &mol, &basis, &qemicore_ints::MdEngine, resolved.scf).unwrap();
    let native = bader::charges(
        &ctx,
        &mol,
        &basis,
        &reference.density,
        None,
        resolved.spec.task.bader.unwrap(),
    )
    .unwrap();
    assert_eq!(block, &native);
    let mut plain = input;
    plain.task.charges = None;
    plain.task.bader = None;
    let plain = execute(&ctx, &plain).unwrap();
    assert_eq!(plain.energy, result.energy);
    let mut props = result.props.unwrap();
    props.bader = None;
    assert_eq!(Some(props), plain.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn canonical_controls_and_additive_results_preserve_old_identities() {
    let mut value = request();
    value["task"].as_object_mut().unwrap().remove("bader");
    let input = spec(&value);
    let resolved = settings::canonical_spec(&input).unwrap();
    assert_eq!(resolved.task.bader, Some(BaderSpec::default()));
    assert_eq!(resolved, settings::canonical_spec(&resolved).unwrap());
    assert_eq!(
        CacheKey::of(&input).unwrap(),
        CacheKey::of(&resolved).unwrap()
    );
    value["task"]["charges"] = json!(" BADER ");
    value["task"]["bader"] = json!({});
    assert_eq!(
        CacheKey::of(&input).unwrap(),
        CacheKey::of(&spec(&value)).unwrap()
    );
    for (key, val) in [
        ("spacing", 0.25),
        ("padding", 4.0),
        ("association_radius", 0.4),
    ] {
        let mut other = value.clone();
        other["task"]["bader"][key] = json!(val);
        assert_ne!(
            CacheKey::of(&input).unwrap(),
            CacheKey::of(&spec(&other)).unwrap()
        );
    }
    let result = execute(&Ctx::new(), &spec(&request())).unwrap();
    let mut encoded: Value = serde_json::to_value(&result).unwrap();
    encoded["props"]["bader"]["future_diagnostic"] = json!(true);
    encoded["props"]["bader"]["basins"][0]["future_diagnostic"] = json!(true);
    let decoded: CalcResult = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.props, result.props);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Bader attraction-basin populations"));
    assert!(report.contains("unrenormalized"));
    value["task"]["bader"]["unknown"] = json!(true);
    assert!(JobSpec::from_json(&value.to_string()).is_err());
}

#[test]
fn unresolved_atoms_retain_raw_basins_and_emit_an_explicit_warning() {
    let ctx = Ctx::new();
    let mut value = request();
    value["task"]["bader"]["association_radius"] = json!(1e-8);
    let result = execute(&ctx, &spec(&value)).unwrap();
    let block = data(&result);
    assert!(block.charges.iter().any(Option::is_none));
    assert!(block.unassigned_electrons > 0.);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "BADER_ASSIGNMENT_INCOMPLETE")
    );
    assert!(block.basins.iter().any(|b| b.atom.is_none()));
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("unresolved"));
    value["task"]["bader"]["association_radius"] = json!(5.);
    let ambiguous = execute(&ctx, &spec(&value)).unwrap();
    assert!(data(&ambiguous).charges.iter().all(Option::is_none));
    assert!(
        data(&ambiguous)
            .basins
            .iter()
            .all(|b| b.assignment == "ambiguous_plateau")
    );
}

#[test]
fn open_shell_dft_and_correlated_jobs_use_the_scf_reference_density() {
    let ctx = Ctx::new();
    for (method, functional, open) in [
        ("UHF", None, true),
        ("ROHF", None, true),
        ("UHF", Some("PBE"), true),
        ("RHF", Some("PBE"), false),
        ("MP2", None, false),
    ] {
        let mut value = request();
        value["method"]["method"] = json!(method);
        if let Some(f) = functional {
            value["method"]["functional"] = json!(f);
        }
        if open {
            value["mol"] = json!({"geom":"H 0 0 0","mult":2});
        }
        let result = execute(&ctx, &spec(&value)).unwrap();
        let block = data(&result);
        assert_eq!(block.density, "scf-spin-summed");
        assert!(block.charges.iter().all(Option::is_some));
        if open {
            assert!(block.spin.is_some());
            assert!((block.integrated_spin.unwrap() - 1.).abs() < 2e-3);
            assert_eq!(
                block.integrated_spin.map(f64::to_bits),
                Some(block.electrons.to_bits())
            );
        } else {
            assert!(block.spin.is_none());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cache_reuses_valid_results_and_rejects_missing_obsolete_or_inconsistent_blocks() {
    let ctx = Ctx::new();
    let input = spec(&request());
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    data(&first);
    let hit = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.props, first.props);
    let key = CacheKey::of(&input).unwrap();
    for fault in 0..4 {
        let mut broken = first.clone();
        if fault == 0 {
            broken.props.as_mut().unwrap().bader = None;
        } else if let Some(BaderResult::Computed { data }) =
            &mut broken.props.as_mut().unwrap().bader
        {
            match fault {
                1 => data.method = "obsolete".into(),
                2 => data.charges[0] = Some(99.),
                _ => data.basins[0].population += 1.,
            }
        }
        store.record(&key, &broken, None).unwrap();
        let fresh = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.props, first.props);
    }
    let mut open = request();
    open["method"]["method"] = json!("UHF");
    open["mol"] = json!({"geom":"H 0 0 0", "mult":2});
    let input = spec(&open);
    let first = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    let mut broken = first.clone();
    if let Some(BaderResult::Computed { data }) = &mut broken.props.as_mut().unwrap().bader {
        data.spin = None;
        data.integrated_spin = None;
        data.expected_spin = None;
        for basin in &mut data.basins {
            basin.spin = None;
        }
    }
    store
        .record(&CacheKey::of(&input).unwrap(), &broken, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.props, first.props);

    let mut unresolved = request();
    unresolved["task"]["bader"]["association_radius"] = json!(1e-8);
    let input = spec(&unresolved);
    let first = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert!(data(&first).charges.iter().any(Option::is_none));
    let hit = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.props, first.props);
}

#[test]
fn resource_plans_and_refusals_include_the_independent_grid() {
    let ctx = Ctx::new();
    let input = spec(&request());
    let mol =
        qemicore_mol::io::xyz::parse(&input.mol.geom, input.mol.charge, input.mol.mult).unwrap();
    let bytes = bader::workspace_bytes(&ctx, &mol, 2, input.task.bader.unwrap()).unwrap();
    let plan = qemicore_workflow::plan(&input, u64::MAX).unwrap();
    let mut plain = input.clone();
    plain.task.bader = None;
    plain.task.charges = None;
    let baseline = qemicore_workflow::plan(&plain, u64::MAX).unwrap();
    assert_eq!(
        plan.memory.required_bytes,
        baseline.memory.required_bytes
            + bytes
            + (1 << 20)
            + 2 * bader::owned::output_bytes(mol.len(), 0).unwrap()
    );
    assert!(
        serde_json::to_value(plan.cost)
            .unwrap()
            .to_string()
            .contains("uniform-grid")
    );
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let p = qemicore_tensor::dense::Matrix::identity(2);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        bader::charges(&short, &mol, &basis, &p, None, input.task.bader.unwrap())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for key in ["spacing", "padding", "association_radius"] {
        let mut value = request();
        value["task"]["bader"][key] = json!(0.);
        assert!(settings::canonical_spec(&spec(&value)).is_err());
    }
    let mut value = request();
    value["task"]["bader"]["spacing"] = json!(1e-8);
    assert!(settings::canonical_spec(&spec(&value)).is_err());
    let mut value = request();
    value["task"]["charges"] = json!("becke");
    assert!(settings::canonical_spec(&spec(&value)).is_err());
    let mut value = request();
    value["task"]["charge_grid"] = json!({});
    assert!(settings::canonical_spec(&spec(&value)).is_err());
    let mut value = request();
    value["task"]["target"] = json!("1 kcal/mol");
    value["task"]["budget"] = json!("60 s");
    assert!(settings::canonical_spec(&spec(&value)).is_err());
    let invalid = BaderSpec {
        spacing: Length::bohr(f64::NAN),
        ..BaderSpec::default()
    };
    assert!(bader::canonical(invalid).is_err());
    ctx.cancel_token().cancel();
    assert!(bader::charges(&ctx, &mol, &basis, &p, None, input.task.bader.unwrap()).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn thread_counts_preserve_all_bader_result_bits() {
    let input = spec(&request());
    let mut reference = None;
    for n in [1, 2, 8] {
        let block = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                serde_json::to_string(data(&execute(&Ctx::new(), &input).unwrap())).unwrap()
            });
        if let Some(expected) = &reference {
            assert_eq!(&block, expected);
        }
        reference = Some(block);
    }
}

#[test]
fn native_input_refusals_and_live_cancellation_release_all_sampling_storage() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use qemicore_tensor::dense::Matrix;
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    struct CancelOnSampling {
        base: Ctx,
        observed: Arc<AtomicU64>,
    }
    impl ProgressSink for CancelOnSampling {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("population/bader") && matches!(p.detail, Detail::Enter) {
                self.observed
                    .store(self.base.memory().used(), Ordering::SeqCst);
                self.base.cancel_token().cancel();
            }
        }
    }
    let input = spec(&request());
    let mol = qemicore_mol::io::xyz::parse(&input.mol.geom, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let settings = input.task.bader.unwrap();
    let p = Matrix::identity(2);
    let empty = Ctx::new().with_memory_limit(0);
    let mut nonfinite = p.clone();
    nonfinite.set(0, 0, f64::NAN);
    let mut almost_symmetric = p.clone();
    almost_symmetric.set(0, 1, 1e-15);
    for density in [Matrix::identity(1), nonfinite, almost_symmetric] {
        assert_eq!(
            bader::charges(&empty, &mol, &basis, &density, None, settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        bader::charges(&empty, &mol, &basis, &p, Some((&p, &p)), settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut misplaced = basis.clone();
    misplaced.shells[0].center.x += 0.1;
    assert_eq!(
        bader::charges(&empty, &mol, &misplaced, &p, None, settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let ctx = Ctx::new();
    let mut negative = p.clone();
    negative.set(0, 0, -1.);
    negative.set(1, 1, -1.);
    assert_eq!(
        bader::charges(&ctx, &mol, &basis, &negative, None, settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    let base = Ctx::new();
    let observed = Arc::new(AtomicU64::new(0));
    let ctx = base.clone().with_progress(Arc::new(CancelOnSampling {
        base: base.clone(),
        observed: observed.clone(),
    }));
    assert_eq!(
        bader::charges(&ctx, &mol, &basis, &p, None, settings)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(observed.load(Ordering::SeqCst) > 0);
    assert_eq!(base.memory().used(), 0);
}

#[test]
fn bader_memory_failure_is_a_failed_job_not_an_optional_diagnostic() {
    let input = spec(&request());
    let mol = qemicore_mol::io::xyz::parse(&input.mol.geom, 0, 1).unwrap();
    let bytes = bader::workspace_bytes(&Ctx::new(), &mol, 2, input.task.bader.unwrap()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    let result = execute(&ctx, &input).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(result.props.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
