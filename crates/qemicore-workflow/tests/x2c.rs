//! Native X2C jobs share planning, identity, results and optional local storage.
#[path = "x2c/dipole.rs"]
mod dipole;
#[path = "x2c/gradient.rs"]
mod gradient;
#[path = "x2c/ks.rs"]
mod ks;
#[path = "x2c/ks_gradient.rs"]
mod ks_gradient;
#[path = "x2c/nuclei.rs"]
mod nuclei;
#[path = "x2c/quadrupole.rs"]
mod quadrupole;
use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::ConfidenceBasis,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_mol::io;
use qemicore_scf::x2c;
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn document() -> Value {
    json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"X2C-RHF","basis":"STO-3G"}})
}
fn spec(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).unwrap()
}
fn water() -> Value {
    let mut value = document();
    value["mol"]["geom"] = json!("O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043");
    value
}

fn radical() -> Value {
    json!({"mol":{"geom":"C 0 0 0\nH 0 0 1.11","mult":2},"method":{"method":"X2C-UHF","basis":"STO-3G"},"engine":{"max_iterations":256}})
}

fn restricted_radical() -> Value {
    let mut value = radical();
    value["method"]["method"] = json!("X2C-ROHF");
    value
}

#[test]
fn restricted_open_shell_jobs_match_native_states_and_label_effective_spectra() {
    for (name, convention) in [
        ("roothaan", qemicore_scf::rohf::Convention::Roothaan),
        ("davidson", qemicore_scf::rohf::Convention::Davidson),
    ] {
        for direct in [false, true] {
            let ctx = Ctx::new();
            let mut value = restricted_radical();
            value["engine"]["rohf_convention"] = json!(name);
            value["engine"]["fock"] = json!(if direct { "direct" } else { "dense" });
            let job = spec(&value);
            let got = execute(&ctx, &job).unwrap();
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let mol = io::parse(
                &job.mol.geom,
                io::Format::classify(&job.mol.geom).unwrap(),
                0,
                2,
            )
            .unwrap();
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let native = x2c::run_rohf(
                &ctx,
                &mol,
                &basis,
                x2c::Settings {
                    direct,
                    max_iterations: 256,
                    ..x2c::Settings::default()
                },
                convention,
            )
            .unwrap();
            assert_eq!(got.energy.total.to_bits(), native.energy_total().to_bits());
            assert_eq!(got.diag.s_squared, Some(0.75));
            assert!(got.diag.homo.is_none() && got.diag.lumo.is_none());
            let metadata = got.x2c.as_ref().unwrap();
            let spin = metadata.spin.as_ref().unwrap();
            assert_eq!(spin.convention, "two-component-rohf-spin-identity/1");
            assert_eq!((spin.alpha_electrons, spin.beta_electrons), (4, 3));
            let spectrum = metadata.rohf.as_ref().unwrap();
            assert_eq!(spectrum.diagonal_convention, name);
            assert_eq!(
                spectrum.effective_orbital_energies,
                native.effective_orbital_energies()
            );
            assert_eq!(
                spectrum.orbital_energy_interpretation,
                "effective-fock-not-ionization-energies"
            );
            assert_eq!(
                CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                got.x2c
            );
            let report = qemicore_common::report::markdown::render(&got).unwrap();
            assert!(report.contains("ROHF two-component spin identity"));
            assert!(report.contains("not ionization energies"));
            assert!(report.contains(name));
            assert!(got.unc.total().0.is_nan());
            drop(native);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn restricted_open_shell_conventions_are_explicit_canonical_identity() {
    let job = spec(&restricted_radical());
    let canonical = canonical_spec(&job).unwrap();
    assert_eq!(
        canonical.engine.rohf_convention.as_deref(),
        Some("roothaan")
    );
    let mut alias = canonical.clone();
    alias.method.method = "x2c-rohf".into();
    alias.engine.rohf_convention = Some("ROOTHAAN".into());
    alias.task.intent = Some("same calculation".into());
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(CacheKey::of(&job).unwrap(), CacheKey::of(&alias).unwrap());
    let mut other = job.clone();
    other.engine.rohf_convention = Some("DAVIDSON".into());
    assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&other).unwrap());
    assert_eq!(
        canonical_spec(&other)
            .unwrap()
            .engine
            .rohf_convention
            .as_deref(),
        Some("davidson")
    );
    let a = plan(&job, u64::MAX).unwrap();
    let b = plan(&other, u64::MAX).unwrap();
    assert_ne!(
        a.x2c.as_ref().unwrap().convention,
        b.x2c.as_ref().unwrap().convention
    );
    assert_eq!(
        a.x2c.as_ref().unwrap().basis_hash,
        b.x2c.as_ref().unwrap().basis_hash
    );
    let mut unrestricted = job.clone();
    unrestricted.method.method = "X2C-UHF".into();
    assert_ne!(
        CacheKey::of(&job).unwrap(),
        CacheKey::of(&unrestricted).unwrap()
    );
}

#[test]
fn restricted_open_shell_cache_rejects_mislabelled_spectra_and_spin_measurements() {
    let ctx = Ctx::new();
    let job = spec(&restricted_radical());
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let corruptions: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().rohf = None,
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .rohf
                .as_mut()
                .unwrap()
                .diagonal_convention = "davidson".into();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .rohf
                .as_mut()
                .unwrap()
                .orbital_energy_interpretation = "koopmans".into();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .rohf
                .as_mut()
                .unwrap()
                .effective_orbital_energies
                .clear();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .rohf
                .as_mut()
                .unwrap()
                .effective_orbital_energies
                .reverse();
        },
        |r| r.diag.homo = Some(-0.5),
        |r| r.diag.lumo = Some(0.1),
        |r| r.diag.s_squared = Some(0.8),
        |r| {
            r.x2c.as_mut().unwrap().spin.as_mut().unwrap().convention =
                "two-component-collinear-determinant/1".into();
        },
        |r| r.unc.omitted.clear(),
    ];
    for corrupt in corruptions {
        let mut stale = fresh.clone();
        corrupt(&mut stale);
        store.record(&key, &stale, None).unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!got.run.cached);
        assert_eq!(got.x2c, fresh.x2c);
    }
    let mut davidson = job.clone();
    davidson.engine.rohf_convention = Some("davidson".into());
    assert!(
        !execute_cached(&ctx, &davidson, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert!(
        execute_cached(&ctx, &davidson, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn restricted_open_shell_planning_memory_and_failed_documents_are_consistent() {
    for convention in ["roothaan", "davidson"] {
        let mut value = restricted_radical();
        value["engine"]["rohf_convention"] = json!(convention);
        let job = spec(&value);
        let planned = plan(&job, u64::MAX).unwrap();
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        assert_eq!(got.run.id, planned.run_id);
        assert_eq!(got.x2c.unwrap().plan, planned.x2c.unwrap());
        assert_eq!(ctx.memory().used(), 0);
        let low = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        assert_eq!(
            execute(&low, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(low.memory().used(), 0);
        value["engine"]["max_iterations"] = json!(1);
        let failed = execute(&ctx, &spec(&value)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "SCF_NO_CONV");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn rohf_controls_cannot_be_silently_ignored_by_other_methods() {
    for method in ["HF", "ROHF", "X2C-RHF", "X2C-UHF"] {
        let mut value = document();
        value["method"]["method"] = json!(method);
        value["engine"] = json!({"rohf_convention":"davidson"});
        let job = spec(&value);
        assert!(canonical_spec(&job).is_err());
        assert!(plan(&job, u64::MAX).is_err());
        assert!(execute(&Ctx::new(), &job).is_err());
    }
    for task in [
        json!({"prop":"gradient","step":0.001}),
        json!({"target":"1 kcal/mol"}),
        json!({"cubes":["esp"]}),
    ] {
        let mut value = restricted_radical();
        value["task"] = task;
        assert!(canonical_spec(&spec(&value)).is_err());
    }
    let mut value = restricted_radical();
    value["engine"]["rohf_convention"] = json!("unknown");
    assert!(canonical_spec(&spec(&value)).is_err());
    for value in [document(), radical()] {
        let job = spec(&value);
        let result = execute(&Ctx::new(), &job).unwrap();
        assert!(result.x2c.unwrap().rohf.is_none());
        assert!(
            canonical_spec(&job)
                .unwrap()
                .engine
                .rohf_convention
                .is_none()
        );
    }
}

#[test]
fn geometry_layout_is_bounded_before_parser_tables_and_parser_memory_is_admitted() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let mut job = spec(&document());
        job.method.method = method.into();
        if method.ends_with("KS") {
            job.method.functional = "PBE".into();
        }
        let original = job.mol.geom.clone();
        for text in [
            format!("{original}\n{}", "\n".repeat(4095)),
            format!("{original}\n# {}", "x ".repeat(65_536)),
        ] {
            job.mol.geom = text;
            let err = canonical_spec(&job).unwrap_err();
            assert!(err.to_string().contains("before parsing"));
            assert!(plan(&job, u64::MAX).is_err());
        }
        job.mol.geom = format!("{original}\n{}", "# padding\n".repeat(4094));
        assert_eq!(job.mol.geom.lines().count(), 4096);
        let planned = plan(&job, u64::MAX).unwrap();
        let low = Ctx::new().with_memory_limit((4 + 32) * (1 << 20) - 1);
        let refused = execute(&low, &job).unwrap();
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(low.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn unrestricted_jobs_match_native_channels_and_label_spin_diagnostics() {
    let ctx = Ctx::new();
    let job = spec(&radical());
    let result = execute(&ctx, &job).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let mol = io::parse(
        &job.mol.geom,
        io::Format::classify(&job.mol.geom).unwrap(),
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let native = x2c::run_uhf(
        &ctx,
        &mol,
        &basis,
        x2c::Settings {
            max_iterations: 256,
            ..x2c::Settings::default()
        },
    )
    .unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        native.energy_total().to_bits()
    );
    assert_eq!(result.diag.homo, native.homo());
    assert_eq!(result.diag.lumo, native.lumo());
    assert_eq!(result.diag.s_squared, Some(native.s_squared()));
    assert_eq!(result.diag.s_squared_exact, Some(0.75));
    let metadata = result.x2c.as_ref().unwrap();
    assert_eq!(metadata.plan.convention, "sf-x2c-1e-uhf/1");
    let spin = metadata.spin.as_ref().unwrap();
    assert_eq!((spin.alpha_electrons, spin.beta_electrons), (4, 3));
    assert_eq!(spin.convention, "two-component-collinear-determinant/1");
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("not a picture-changed four-component spin observable"));
    assert!(report.contains("contamination"));
    assert!(result.unc.total().0.is_nan());
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .x2c,
        result.x2c
    );
    assert!(result.props.is_none() && result.gradient.is_none());
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_identity_is_separate_and_admission_covers_both_spin_channels() {
    for direct in [false, true] {
        let mut value = radical();
        value["engine"] = json!({"fock":if direct {"direct"} else {"dense"},"max_iterations":256});
        let job = spec(&value);
        let mut alias = job.clone();
        alias.method.method = "x2c-uhf".into();
        alias.method.basis = "sto3g".into();
        alias.task.intent = Some("same Hamiltonian".into());
        let canonical = canonical_spec(&job).unwrap();
        assert_eq!(canonical_spec(&alias).unwrap(), canonical);
        assert_eq!(CacheKey::of(&job).unwrap(), CacheKey::of(&alias).unwrap());
        let planned = plan(&job, u64::MAX).unwrap();
        assert_eq!(planned.x2c.as_ref().unwrap().original_functions, 6);
        assert_eq!(planned.x2c.as_ref().unwrap().primitive_functions, 18);
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        assert_eq!(got.x2c.unwrap().plan, planned.x2c.unwrap());
        assert_eq!(got.run.id, planned.run_id);
        assert_eq!(got.plan, planned.plan);
        assert_eq!(ctx.memory().used(), 0);
        let low = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        assert_eq!(
            execute(&low, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(low.memory().used(), 0);
    }
    let mut restricted = spec(&document());
    let mut unrestricted = restricted.clone();
    unrestricted.method.method = "X2C-UHF".into();
    assert_ne!(
        CacheKey::of(&restricted).unwrap(),
        CacheKey::of(&unrestricted).unwrap()
    );
    restricted.method.method = "UHF".into();
    assert_ne!(
        CacheKey::of(&restricted).unwrap(),
        CacheKey::of(&unrestricted).unwrap()
    );
}

#[test]
fn unrestricted_cache_validates_actual_spin_occupations_and_diagnostic_convention() {
    let ctx = Ctx::new();
    let job = spec(&radical());
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let mut alias = job.clone();
    alias.task.intent = Some("spin cache reader".into());
    let hit = execute_cached(&ctx, &alias, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.run.intent, alias.task.intent);
    assert_eq!(hit.x2c, fresh.x2c);
    let corruptions: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().spin = None,
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .spin
                .as_mut()
                .unwrap()
                .alpha_electrons += 1;
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .spin
                .as_mut()
                .unwrap()
                .beta_electrons -= 1;
        },
        |r| r.x2c.as_mut().unwrap().spin.as_mut().unwrap().convention = "physical-spin".into(),
        |r| r.x2c.as_mut().unwrap().plan.convention = "sf-x2c-1e-rhf/1".into(),
        |r| r.diag.s_squared = None,
        |r| r.diag.s_squared = Some(0.0),
        |r| r.diag.s_squared = Some(1.0), // A contaminated diagnostic needs its warning.
        |r| r.diag.s_squared = Some(4.0),
        |r| r.diag.s_squared_exact = Some(2.0),
        |r| r.unc.omitted.clear(),
    ];
    for corrupt in corruptions {
        let mut stale = fresh.clone();
        corrupt(&mut stale);
        store.record(&key, &stale, None).unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!got.run.cached);
        assert_eq!(got.x2c, fresh.x2c);
        assert_eq!(got.diag.s_squared, fresh.diag.s_squared);
    }
    let required = plan(&job, u64::MAX).unwrap().memory.required_bytes;
    let low = Ctx::new().with_memory_limit(required - 1);
    assert_eq!(
        execute_cached(&low, &job, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_refuses_unsupported_operators_and_reports_spin_or_scf_failures() {
    let ctx = Ctx::new();
    for task in [
        json!({"prop":"gradient","step":0.001}),
        json!({"charges":"mulliken"}),
        json!({"cubes":["esp"]}),
        json!({"target":"1 kcal/mol"}),
    ] {
        let mut value = radical();
        value["task"] = task;
        let job = spec(&value);
        assert!(plan(&job, u64::MAX).is_err());
        assert!(execute(&ctx, &job).is_err());
    }
    for engine in [
        json!({"fock":"df"}),
        json!({"stability":{"mode":"follow"}}),
        json!({"guess":"sad"}),
    ] {
        let mut value = radical();
        value["engine"] = engine;
        assert!(canonical_spec(&spec(&value)).is_err());
    }
    let mut empty = radical();
    empty["mol"] = json!({"geom":"H 0 0 0","charge":1,"mult":1});
    assert!(plan(&spec(&empty), u64::MAX).is_err());
    assert_eq!(execute(&ctx, &spec(&empty)).unwrap().status, Status::Fail);
    let mut unconverged = radical();
    unconverged["engine"] = json!({"max_iterations":1});
    let job = spec(&unconverged);
    let failed = execute(&ctx, &job).unwrap();
    assert_eq!(failed.error.unwrap().code(), "SCF_NO_CONV");
    assert_eq!(failed.run.id, plan(&job, u64::MAX).unwrap().run_id);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ordinary_job_matches_native_state_and_records_actual_hamiltonian() {
    let ctx = Ctx::new();
    let job = spec(&document());
    let result = execute(&ctx, &job).unwrap();
    assert_eq!(result.status, Status::Warn);
    let mol = io::parse(
        &job.mol.geom,
        io::Format::classify(&job.mol.geom).unwrap(),
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let native = x2c::run_rhf(&ctx, &mol, &basis, x2c::Settings::default()).unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        native.energy_total().to_bits()
    );
    assert_eq!(result.energy.scf.to_bits(), native.energy_total().to_bits());
    let x = result.x2c.as_ref().unwrap();
    assert_eq!(x.plan.original_functions, 2);
    assert_eq!(x.plan.primitive_functions, 6);
    assert_eq!(x.hamiltonian_hash.len(), 64);
    assert_eq!(x.plan.basis_hash.len(), 64);
    assert_eq!(
        x.branch_gap.to_bits(),
        native.hamiltonian.primitive.branch_gap.to_bits()
    );
    assert_eq!(
        x.molecular_metric_residual.to_bits(),
        native.hamiltonian.metric_residual.to_bits()
    );
    assert_eq!(
        result.diag.homo.unwrap().to_bits(),
        native.orbital_energies()[0].to_bits()
    );
    assert!(!x.basis_suitability_validated && !x.stability_analyzed);
    assert!(result.props.is_none() && result.gradient.is_none() && result.plan.contract.is_none());
    assert!(result.unc.total().0.is_nan());
    assert_eq!(result.unc.terms[0].basis, ConfidenceBasis::Heuristic);
    assert_eq!(result.unc.omitted.len(), 1);
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn canonical_defaults_aliases_and_provenance_share_identity_but_hamiltonians_do_not() {
    let sparse = spec(&document());
    let canonical = canonical_spec(&sparse).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let mut verbose = canonical.clone();
    verbose.method.method = "x2c-rhf".into();
    verbose.method.basis = "sto3g".into();
    verbose.engine.fock = Some("DENSE".into());
    verbose.engine.guess = Some("CORE".into());
    verbose.task.intent = Some("new caller".into());
    verbose.task.experiment = Some("new campaign".into());
    assert_eq!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&verbose).unwrap()
    );
    let mut ordinary = sparse.clone();
    ordinary.method.method = "RHF".into();
    assert_ne!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&ordinary).unwrap()
    );
    for engine in [
        json!({"convergence":1e-10}),
        json!({"max_iterations":61}),
        json!({"diis_space":9}),
        json!({"linear_dependency_threshold":1e-8}),
        json!({"fock":"direct"}),
    ] {
        let mut changed = document();
        changed["engine"] = engine;
        assert_ne!(
            CacheKey::of(&sparse).unwrap(),
            CacheKey::of(&spec(&changed)).unwrap()
        );
    }
}

#[test]
fn planning_counts_shared_primitives_and_admits_the_same_job_at_its_ceiling() {
    for direct in [false, true] {
        let mut value = water();
        value["engine"] = json!({"fock":if direct { "direct" } else { "dense" }});
        let job = spec(&value);
        let planned = plan(&job, u64::MAX).unwrap();
        let x = planned.x2c.as_ref().unwrap();
        assert_eq!(x.original_functions, 7);
        assert_eq!(x.primitive_functions, 21);
        assert!(planned.memory.required_bytes > (128 << 20));
        assert!(planned.calibration.is_empty());
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let result = execute(&ctx, &job).unwrap();
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        assert_eq!(planned.run_id, result.run.id);
        assert_eq!(planned.plan, result.plan);
        assert_eq!(*x, result.x2c.unwrap().plan);
        assert_eq!(ctx.memory().used(), 0);
        let low = planned.memory.required_bytes - 1;
        assert!(!plan(&job, low).unwrap().memory.fits);
        let ctx = Ctx::new().with_memory_limit(low);
        let refused = execute(&ctx, &job).unwrap();
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn dense_direct_energy_and_hamiltonian_provenance_agree() {
    let value = water();
    let dense = execute(&Ctx::new(), &spec(&value)).unwrap();
    let mut value = value;
    value["engine"] = json!({"fock":"direct"});
    let direct = execute(&Ctx::new(), &spec(&value)).unwrap();
    assert_eq!(dense.status, Status::Warn);
    assert_eq!(direct.status, Status::Warn);
    assert!((dense.energy.total - direct.energy.total).abs() < 1e-10);
    assert_ne!(dense.run.id, direct.run.id);
    assert_eq!(
        dense.x2c.as_ref().unwrap().hamiltonian_hash,
        direct.x2c.as_ref().unwrap().hamiltonian_hash
    );
    assert_eq!(direct.x2c.as_ref().unwrap().fock, "direct");
}

#[test]
fn unsupported_controls_are_refused_by_identity_planning_and_execution() {
    for (pointer, value) in [
        ("/task", json!({"prop":"gradient","step":0.001})),
        ("/task", json!({"prop":"polarizability"})),
        ("/task", json!({"target":"1 kcal/mol"})),
        ("/task", json!({"budget":"60 s"})),
        ("/task", json!({"charges":"becke"})),
        ("/task", json!({"cubes":["esp"]})),
        ("/task", json!({"irreps":true})),
        ("/task", json!({"localize":"boys"})),
        ("/engine", json!({"fock":"df"})),
        ("/engine", json!({"guess":"sad"})),
        ("/engine", json!({"level_shift":0.1})),
        ("/engine", json!({"stability":{"mode":"follow"}})),
        ("/engine", json!({"stability":{"threshold":1e-5}})),
        ("/engine", json!({"second_order":{"mode":"always"}})),
        ("/engine", json!({"diis_space":1})),
        ("/engine", json!({"max_iterations":257})),
        ("/engine", json!({"convergence":0})),
        ("/engine", json!({"response":"analytic"})),
        ("/method", json!({"method":"X2C-RHF","functional":"PBE"})),
        ("/method", json!({"method":"X2C-RHF","solvent":"water"})),
        (
            "/method",
            json!({"method":"X2C-RHF","frozen_core":"conventional"}),
        ),
    ] {
        let mut request = document();
        request[pointer.trim_start_matches('/')] = value;
        let job = spec(&request);
        assert!(canonical_spec(&job).is_err(), "accepted {request}");
        assert!(plan(&job, u64::MAX).is_err(), "planned {request}");
        assert!(execute(&Ctx::new(), &job).is_err(), "ran {request}");
    }
}

#[test]
fn structural_and_numerical_failures_are_typed_and_do_not_leave_reservations() {
    for change in [json!({"mult":3}), json!({"charge":2})] {
        let mut value = document();
        for (key, val) in change.as_object().unwrap() {
            value["mol"][key] = val.clone();
        }
        let job = spec(&value);
        assert!(plan(&job, u64::MAX).is_err());
        let ctx = Ctx::new();
        assert_eq!(execute(&ctx, &job).unwrap().status, Status::Fail);
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut value = water();
    value["engine"] = json!({"max_iterations":1});
    let ctx = Ctx::new();
    let failed = execute(&ctx, &spec(&value)).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert!(matches!(
        failed.error,
        Some(qemicore_common::QError::ScfNoConvergence { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    let mut large = water();
    large["method"]["basis"] = json!("aug-cc-pVDZ");
    assert!(plan(&spec(&large), u64::MAX).is_err());
    let near =
        spec(&json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.000001"},"method":{"method":"X2C-RHF"}}));
    assert!(plan(&near, u64::MAX).is_ok()); // Planning is not a metric certificate.
    assert_eq!(execute(&ctx, &near).unwrap().status, Status::Fail);
    ctx.cancel_token().cancel();
    let cancelled = execute(&ctx, &spec(&document())).unwrap();
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn local_cache_preserves_metadata_refreshes_intent_and_cannot_bypass_admission() {
    let job = spec(&document());
    let mut store = SqliteStore::in_memory().unwrap();
    let ctx = Ctx::new();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    let mut other = job.clone();
    other.task.intent = Some("cache reader".into());
    let cached = execute_cached(&ctx, &other, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    assert_eq!(cached.x2c, fresh.x2c);
    assert_eq!(cached.run.intent.as_deref(), Some("cache reader"));
    let bytes = plan(&job, u64::MAX).unwrap().memory.required_bytes;
    let limited = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&limited, &job, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn incomplete_stale_or_mislabelled_x2c_cache_documents_are_recomputed() {
    let ctx = Ctx::new();
    let job = spec(&document());
    let key = CacheKey::of(&job).unwrap();
    let fresh = execute(&ctx, &job).unwrap();
    let corruptions: &[fn(&mut CalcResult)] = &[
        |r| r.x2c = None,
        |r| r.x2c.as_mut().unwrap().plan.convention = "stale".into(),
        |r| r.x2c.as_mut().unwrap().plan.basis_hash = "0".repeat(64),
        |r| r.x2c.as_mut().unwrap().plan.primitive_functions += 1,
        |r| r.x2c.as_mut().unwrap().hamiltonian_hash.clear(),
        |r| r.x2c.as_mut().unwrap().nuclear_model = "finite".into(),
        |r| r.x2c.as_mut().unwrap().two_electron_model = "picture-changed".into(),
        |r| r.x2c.as_mut().unwrap().basis_suitability_validated = true,
        |r| r.x2c.as_mut().unwrap().speed_of_light_au = 1.0,
        |r| r.x2c.as_mut().unwrap().molecular_metric_residual = 1.0,
        |r| r.x2c.as_mut().unwrap().branch_gap = 0.0,
        |r| r.x2c.as_mut().unwrap().fock = "df".into(),
        |r| r.diag.iterations = 0,
        |r| r.diag.s_squared = Some(0.75), // RHF cannot acquire UHF spin metadata.
        |r| r.run.engine = "native-md".into(),
        |r| r.unc.omitted.clear(),
        |r| r.warnings.clear(),
        |r| r.unc.terms[0].basis = ConfidenceBasis::Bound,
    ];
    let mut store = SqliteStore::in_memory().unwrap();
    for corrupt in corruptions {
        let mut stale = fresh.clone();
        corrupt(&mut stale);
        store.record(&key, &stale, None).unwrap();
        let result = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(result.x2c, fresh.x2c);
        assert_eq!(result.energy.total.to_bits(), fresh.energy.total.to_bits());
    }
}

#[test]
fn metadata_round_trips_reports_omissions_and_does_not_change_ordinary_results() {
    let job = spec(&document());
    let result = execute(&Ctx::new(), &job).unwrap();
    let encoded = result.to_json().unwrap();
    let decoded: CalcResult = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded.x2c, result.x2c);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("### Relativistic Hamiltonian"));
    assert!(report.contains("not estimated"));
    assert!(report.contains(&result.x2c.as_ref().unwrap().hamiltonian_hash));
    assert!(report.contains("no relativistic property or gradient"));
    let mut ordinary = job;
    ordinary.method.method = "RHF".into();
    let old = execute(&Ctx::new(), &ordinary).unwrap();
    assert!(old.x2c.is_none());
    assert!(
        !serde_json::to_value(old)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("x2c")
    );
    assert!(
        !serde_json::to_value(plan(&ordinary, u64::MAX).unwrap())
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("x2c")
    );
    let cap = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(cap["x2c"]["method"], "X2C-RHF");
    assert_eq!(
        cap["x2c"]["properties"],
        json!([
            "energy",
            "dipole",
            "quadrupole",
            "octupole",
            "hexadecapole",
            "gradient",
            "optimize",
            "frequencies",
            "resource"
        ])
    );
}

#[test]
fn cancellation_during_scf_returns_a_failed_document_with_identity_and_no_leak() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct CancelOnIteration(Ctx);
    impl ProgressSink for CancelOnIteration {
        fn emit(&self, progress: &Progress) {
            if matches!(progress.detail, Detail::ScfIteration { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for value in [
        water(),
        radical(),
        restricted_radical(),
        ks::request(false),
        ks::request(true),
    ] {
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(std::sync::Arc::new(CancelOnIteration(base)));
        let job = spec(&value);
        let expected = canonical_spec(&job)
            .unwrap()
            .content_hash()
            .unwrap()
            .short();
        let result = execute(&ctx, &job).unwrap();
        assert_eq!(result.run.id, expected);
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn campaign_submissions_preserve_rows_but_share_computation_identity() {
    for value in [document(), ks::request(false), ks::request(true)] {
        check_campaign_identity(&value);
    }
}

fn check_campaign_identity(value: &Value) {
    let campaign = qemicore_workflow::container::sqlite::Campaign::in_memory().unwrap();
    let job = spec(value);
    let canonical = canonical_spec(&job).unwrap();
    let first = campaign.add(&job).unwrap();
    let second = campaign.add(&canonical).unwrap();
    assert_ne!(first, second); // Campaign rows preserve individual submissions.
    let mut ordinary = job.clone();
    ordinary.method.method = if job.mol.mult == 1 { "RHF" } else { "UHF" }.into();
    ordinary.method.functional.clear();
    ordinary.method.xc = None;
    ordinary.method.nuclei = None;
    ordinary.engine.grid = None;
    assert_ne!(first, campaign.add(&ordinary).unwrap());
    // Row ids differ for any insert; the computation identity is the claim.
    assert_ne!(
        CacheKey::of(&ordinary).unwrap(),
        CacheKey::of(&job).unwrap()
    );
    let stored = campaign.get(first).unwrap().unwrap();
    assert_eq!(
        CacheKey::of(&stored.spec).unwrap(),
        CacheKey::of(&job).unwrap()
    );
    let explicit = campaign.get(second).unwrap().unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&Ctx::new(), &stored.spec, Some(&mut store)).unwrap();
    let hit = execute_cached(&Ctx::new(), &explicit.spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(fresh.x2c, hit.x2c);
}
