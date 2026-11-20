use super::*;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_tensor::{dense::Matrix, dual::Dual, linalg};

fn request(method: &str) -> JobSpec {
    JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":"He 0 0 0\nHe 0 0 2.5"},
        "method":{"method":method,"basis":"6-31G"},
        "engine":{"convergence":1e-10,"max_iterations":200,"stability":{"mode":"off"}},
        "task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":1},{"atoms":[1],"charge":0,"multiplicity":1}]}}
    }).to_string()).unwrap()
}
fn data(result: &CalcResult) -> &CounterpoiseBlock {
    match result.counterpoise.as_ref().unwrap() {
        CounterpoiseResult::Computed { data } => data,
        CounterpoiseResult::Unavailable { error } => panic!("{error:?}"),
    }
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b}");
}

#[test]
fn ghost_basis_changes_no_nuclear_charge_and_one_electron_energy_matches_independent_engine() {
    let ctx = Ctx::new();
    let mut spec = request("HF");
    spec.mol.geom = "H 0 0 0\nH 0 0 1.5".into();
    spec.method.basis = "STO-3G".into();
    for f in &mut spec.task.counterpoise.as_mut().unwrap().fragments {
        f.multiplicity = 2;
    }
    let resolved = crate::settings::resolve(&spec).unwrap();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let first = molecule(&mol, &spec.task.counterpoise.as_ref().unwrap().fragments[0]).unwrap();
    let second = molecule(&mol, &spec.task.counterpoise.as_ref().unwrap().fragments[1]).unwrap();
    let matrix = |m: &Molecule, op| {
        MdEngine::new()
            .one_electron(&ctx, m, &basis, op, Derivative::Value)
            .unwrap()
    };
    let va = matrix(&first, OneElectronOperator::NuclearAttraction);
    let vb = matrix(&second, OneElectronOperator::NuclearAttraction);
    let whole = matrix(&mol, OneElectronOperator::NuclearAttraction);
    for i in 0..2 {
        for j in 0..2 {
            close(va.get(i, j) + vb.get(i, j), whole.get(i, j), 1e-13);
        }
    }
    assert_eq!(
        matrix(&first, OneElectronOperator::Overlap),
        matrix(&mol, OneElectronOperator::Overlap)
    );
    let independent = qemicore_ints::backend::native::s_only::SOnlyEngine::new();
    let s = independent
        .one_electron(
            &ctx,
            &first,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let t = independent
        .one_electron(
            &ctx,
            &first,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let v = independent
        .one_electron(
            &ctx,
            &first,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    let h = t.axpy(1.0, &v).unwrap();
    let x = linalg::sqrt_inv_sym(&ctx, &s, 1e-7).unwrap();
    let mut projected = Matrix::square(x.cols());
    for p in 0..x.cols() {
        for q in 0..x.cols() {
            let mut value = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    value += x.get(i, p) * h.get(i, j) * x.get(j, q);
                }
            }
            projected.set(p, q, value);
        }
    }
    let eig = linalg::eigh(&ctx, &projected).unwrap();
    let ghost = fragment::energy(&ctx, &resolved, &first, &mol, &basis).unwrap();
    close(ghost.total, eig.0[0], 1e-10);
    assert_eq!(ghost.reference, "UHF");
}

#[test]
fn hf_mp2_and_ks_counterpoise_keep_absolute_energy_and_report_actual_differences() {
    for method in ["HF", "MP2", "LDA"] {
        let mut spec = request(if method == "LDA" { "HF" } else { method });
        if method == "LDA" {
            spec.method.functional = "LDA".into();
        }
        let result = crate::execute(&Ctx::new(), &spec).unwrap();
        let cp = data(&result);
        assert!(is_current(&Ctx::new(), &result, &spec));
        let mut plain = spec.clone();
        plain.task.counterpoise = None;
        let original = crate::execute(&Ctx::new(), &plain).unwrap();
        assert_eq!(result.energy, original.energy);
        assert_eq!(result.unc, original.unc);
        close(cp.fragments[0].own.total, cp.fragments[1].own.total, 1e-10);
        close(
            cp.fragments[0].ghost.total,
            cp.fragments[1].ghost.total,
            1e-9,
        );
        let own: f64 = cp.fragments.iter().map(|f| f.own.total).sum();
        let ghost: f64 = cp.fragments.iter().map(|f| f.ghost.total).sum();
        close(cp.corrected_interaction, result.energy.total - ghost, 1e-13);
        close(cp.uncorrected_interaction, result.energy.total - own, 1e-13);
        close(cp.correction, own - ghost, 1e-13);
        close(
            cp.corrected_total,
            result.energy.total + cp.correction,
            1e-13,
        );
        for f in &cp.fragments {
            assert_eq!(f.own.basis_functions, 2);
            assert_eq!(f.ghost.basis_functions, 4);
            assert!(f.ghost.total <= f.own.total + 1e-8 || method == "MP2");
            for state in [&f.own, &f.ghost] {
                assert_eq!(state.correlation.is_some(), method == "MP2");
                if method == "LDA" {
                    close(state.grid_electrons.unwrap(), 2.0, 1e-4);
                }
            }
        }
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .counterpoise,
            result.counterpoise
        );
        assert!(
            qemicore_common::report::markdown::render(&result)
                .unwrap()
                .contains("Fixed-geometry counterpoise")
        );
    }
}

#[test]
fn partitions_controls_and_memory_are_validated_without_silent_substitution() {
    let spec = request("HF");
    let resolved = crate::settings::resolve(&spec).unwrap();
    for mutation in 0..11 {
        let mut bad = spec.clone();
        let f = &mut bad.task.counterpoise.as_mut().unwrap().fragments;
        match mutation {
            0 => f[1].atoms = vec![0],
            1 => f[1].atoms = vec![2],
            2 => f[1].atoms.clear(),
            3 => f[1].charge = 1,
            4 => f[1].multiplicity = 2,
            5 => bad.task.prop = "gradient".into(),
            6 => bad.engine.fock = Some("df".into()),
            7 => bad.task.target = Some("25 kcal/mol".into()),
            8 => {
                bad.method.method = "MP2".into();
                bad.engine.fock = Some("direct".into());
            }
            9 => {
                bad.method.method = "ROHF".into();
                bad.method.functional = "LDA".into();
            }
            _ => {
                f[0].charge = 2;
                f[1].charge = -2;
            }
        }
        assert!(
            crate::settings::resolve(&bad).is_err(),
            "mutation {mutation}"
        );
    }
    let bytes = workspace_bytes(&Ctx::new(), &resolved).unwrap();
    assert!(run(&Ctx::new().with_memory_limit(bytes - 1), &resolved, -5.0).is_err());
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(run(&ctx, &resolved, -5.0).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(run(&ctx, &resolved, -5.0).is_err());
    let mut limited = resolved;
    limited.scf.max_iterations = 1;
    assert!(run(&Ctx::new(), &limited, -5.0).is_err());
}

#[test]
fn cache_guards_reject_missing_stale_and_inconsistent_corrections() {
    let spec = request("HF");
    let result = crate::execute(&Ctx::new(), &spec).unwrap();
    assert!(is_current(&Ctx::new(), &result, &spec));
    for mutation in 0..7 {
        let mut bad = result.clone();
        let Some(CounterpoiseResult::Computed { data }) = &mut bad.counterpoise else {
            unreachable!()
        };
        match mutation {
            0 => data.method.clear(),
            1 => data.correction += 0.1,
            2 => data.fragments[0].ghost.basis_functions = 2,
            3 => data.fragments[0].ghost.total += 0.1,
            4 => data.geometry_hash.clear(),
            5 => data.fragments[0].fragment.charge += 1,
            _ => data.fragments[0].ghost.residual = 1.0,
        }
        assert!(!is_current(&Ctx::new(), &bad, &spec));
    }
    let mut missing = result;
    missing.counterpoise = None;
    assert!(!is_current(&Ctx::new(), &missing, &spec));
}

#[test]
fn energy_differences_preserve_duals_and_do_not_clamp_negative_corrections() {
    let values = differences(
        Dual::variable(-3.0),
        &[Dual::constant(-2.0)],
        &[Dual::constant(-1.9)],
    );
    close(values[2].value, -0.1, 1e-14);
    close(values[0].derivative, 1.0, 1e-14);
    close(values[2].derivative, 0.0, 1e-14);
    close(values[3].derivative, 1.0, 1e-14);
}

#[test]
fn open_fragments_direct_fock_and_separation_limit() {
    for method in ["HF", "UHF", "ROHF", "MP2"] {
        let mut spec = request(method);
        spec.mol.geom = "H 0 0 0\nH 0 0 1.5".into();
        spec.method.basis = "STO-3G".into();
        for f in &mut spec.task.counterpoise.as_mut().unwrap().fragments {
            f.multiplicity = 2;
        }
        if method == "MP2" {
            let unavailable = crate::execute(&Ctx::new(), &spec).unwrap();
            assert!(matches!(
                unavailable.counterpoise,
                Some(CounterpoiseResult::Unavailable { .. })
            ));
            spec.method.basis = "6-31G".into();
        }
        let result = crate::execute(&Ctx::new(), &spec).unwrap();
        let cp = data(&result);
        assert!(is_current(&Ctx::new(), &result, &spec), "{method}");
        for f in &cp.fragments {
            assert_eq!(
                f.ghost.reference,
                if method == "ROHF" { "ROHF" } else { "UHF" }
            );
            if method == "MP2" {
                close(f.ghost.correlation.unwrap(), 0.0, 1e-12);
                // Native UMP2 records loop denominators even when the
                // one-electron same-spin numerator cancels exactly.
                assert!(f.ghost.smallest_denominator.is_some_and(|v| v > 0.0));
            }
        }
        if method != "MP2" {
            spec.engine.fock = Some("direct".into());
            let direct = crate::execute(&Ctx::new(), &spec).unwrap();
            close(
                data(&direct).corrected_interaction,
                cp.corrected_interaction,
                1e-10,
            );
        }
    }
    let mut spec = request("HF");
    let nearby = crate::execute(&Ctx::new(), &spec).unwrap();
    spec.mol.geom = "He 0 0 0\nHe 0 0 20".into();
    let far = crate::execute(&Ctx::new(), &spec).unwrap();
    assert!(data(&far).correction.abs() < data(&nearby).correction.abs());
    close(data(&far).correction, 0.0, 1e-10);
}

#[test]
fn canonical_identity_planning_and_forward_compatible_results() {
    let mut spec = request("HF");
    spec.mol.geom = "He 0 0 0\nHe 0 0 2.5\nHe 0 0 5".into();
    spec.task.counterpoise.as_mut().unwrap().fragments[0].atoms = vec![2, 0];
    let first = crate::settings::resolve(&spec).unwrap();
    spec.task.counterpoise.as_mut().unwrap().fragments[0].atoms = vec![0, 2];
    let sorted = crate::settings::resolve(&spec).unwrap();
    assert_eq!(
        first.spec.content_hash().unwrap(),
        sorted.spec.content_hash().unwrap()
    );
    spec.task.counterpoise.as_mut().unwrap().fragments.reverse();
    assert_ne!(
        first.spec.content_hash().unwrap(),
        crate::settings::resolve(&spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap()
    );
    let spec = request("HF");
    let cp = crate::plan::plan(&spec, u64::MAX).unwrap();
    let mut plain = spec.clone();
    plain.task.counterpoise = None;
    let original = crate::plan::plan(&plain, u64::MAX).unwrap();
    let resolved = crate::settings::resolve(&spec).unwrap();
    assert_eq!(
        cp.memory.required_bytes,
        original.memory.required_bytes + workspace_bytes(&Ctx::new(), &resolved).unwrap()
    );
    assert!(matches!(
        cp.cost,
        qemicore_common::schema::plan::CostEstimate::NotYet { .. }
    ));
    let result = crate::execute(&Ctx::new(), &spec).unwrap();
    let mut json = serde_json::to_value(&result).unwrap();
    json["counterpoise"]["fragments"][0]["fragment"]["future_metadata"] = true.into();
    assert_eq!(
        serde_json::from_value::<CalcResult>(json)
            .unwrap()
            .counterpoise,
        result.counterpoise
    );
    let mut json = serde_json::to_value(&spec).unwrap();
    json["task"]["counterpoise"]["fragments"][0]["misspelled"] = true.into();
    assert!(serde_json::from_value::<JobSpec>(json).is_err());
}

#[test]
fn unavailable_fragments_retain_energy_and_cancellation_propagates() {
    let spec = request("HF");
    let mut plain = spec.clone();
    plain.task.counterpoise = None;
    let mut result = crate::execute(&Ctx::new(), &plain).unwrap();
    let energy = result.energy.clone();
    let resolved = crate::settings::resolve(&spec).unwrap();
    attach(&Ctx::new().with_memory_limit(0), &resolved, &mut result).unwrap();
    assert_eq!(result.energy, energy);
    assert!(matches!(
        result.counterpoise,
        Some(CounterpoiseResult::Unavailable { .. })
    ));
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "COUNTERPOISE_UNAVAILABLE")
    );
    assert!(!is_current(&Ctx::new(), &result, &spec));
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(attach(&ctx, &resolved, &mut result).is_err());
}

#[test]
fn cached_missing_and_tampered_blocks_are_recomputed() {
    use crate::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
    let spec = request("HF");
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    for missing in [true, false] {
        let mut stale = first.clone();
        if missing {
            stale.counterpoise = None;
        } else if let Some(CounterpoiseResult::Computed { data }) = &mut stale.counterpoise {
            data.fragments[0].ghost.total += 1.0;
        }
        store.record(&key, &stale, None).unwrap();
        let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.counterpoise, first.counterpoise);
    }
}

#[test]
fn ks_grid_refinement_and_charged_fragment_states_are_explicit() {
    let mut spec = request("HF");
    spec.method.functional = "LDA".into();
    let medium = crate::execute(&Ctx::new(), &spec).unwrap();
    let mut json = serde_json::to_value(&spec).unwrap();
    json["engine"]["grid"] = serde_json::json!({"preset":"fine"});
    let fine_spec: JobSpec = serde_json::from_value(json).unwrap();
    let fine = crate::execute(&Ctx::new(), &fine_spec).unwrap();
    close(
        data(&medium).corrected_interaction,
        data(&fine).corrected_interaction,
        1e-6,
    );
    spec.engine.fock = Some("direct".into());
    let direct = crate::execute(&Ctx::new(), &spec).unwrap();
    close(
        data(&direct).corrected_interaction,
        data(&medium).corrected_interaction,
        1e-10,
    );
    let mut charged = request("UHF");
    charged.mol.charge = 1;
    charged.mol.mult = 2;
    let fragment = &mut charged.task.counterpoise.as_mut().unwrap().fragments[0];
    fragment.charge = 1;
    fragment.multiplicity = 2;
    let result = crate::execute(&Ctx::new(), &charged).unwrap();
    assert!(is_current(&Ctx::new(), &result, &charged));
    assert_eq!(data(&result).fragments[0].fragment.charge, 1);
    close(
        data(&result).fragments[0].ghost.s_squared.unwrap(),
        0.75,
        1e-10,
    );
}
