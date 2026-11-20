//! Native static first hyperpolarizability: independent energy differences,
//! symmetry, field refinement, canonical jobs and explicit refusal boundaries.

use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::MdEngine;
use qemicore_props::hyperpolarizability::finite_field;
use qemicore_scf::{ScfSettings, rhf};

fn request() -> serde_json::Value {
    serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "task":{"prop":"hyperpolarizability"},
        "engine":{"convergence":1e-11}
    })
}

fn spec(value: &serde_json::Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).unwrap()
}

#[test]
fn native_water_agrees_with_energy_derivatives_and_field_refinement() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(
        "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let evaluate = |f| {
        let settings = ScfSettings {
            electric_field: f,
            convergence: 1e-12,
            ..ScfSettings::default()
        };
        let scf = rhf::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let dipole = qemicore_props::dipole(&ctx, &engine, &mol, &basis, &scf.density).unwrap();
        (scf.energy_total, dipole.au)
    };
    let h = 0.004;
    let coarse = finite_field(&ctx, h, &|f| Ok(evaluate(f).1)).unwrap();
    let fine = finite_field(&ctx, h / 2.0, &|f| Ok(evaluate(f).1)).unwrap();
    // Third energy derivative along z. Independent of dipole contraction.
    let energy_zzz = -(evaluate([0.0, 0.0, 2.0 * h]).0 - 2.0 * evaluate([0.0, 0.0, h]).0
        + 2.0 * evaluate([0.0, 0.0, -h]).0
        - evaluate([0.0, 0.0, -2.0 * h]).0)
        / (2.0 * h.powi(3));
    assert!(
        fine.tensor_au[2][2][2].abs() > 0.1,
        "nonzero polar molecule"
    );
    assert!(
        (energy_zzz - fine.tensor_au[2][2][2]).abs() < 0.02,
        "energy {energy_zzz}, dipole {}",
        fine.tensor_au[2][2][2]
    );
    // Mixed −∂³E/∂Fy²∂Fz from energies at y = 0, ±h and z = ±h.
    let dyy =
        |z| evaluate([0.0, h, z]).0 - 2.0 * evaluate([0.0, 0.0, z]).0 + evaluate([0.0, -h, z]).0;
    let energy_yyz = -(dyy(h) - dyy(-h)) / (2.0 * h.powi(3));
    assert!(fine.tensor_au[1][1][2].abs() > 0.1);
    assert!(
        (energy_yyz - fine.tensor_au[1][1][2]).abs() < 0.02,
        "mixed energy {energy_yyz}, dipole {}",
        fine.tensor_au[1][1][2]
    );
    for (i, plane) in fine.tensor_au.iter().enumerate() {
        for (j, row) in plane.iter().enumerate() {
            for (k, value) in row.iter().enumerate() {
                assert!((value - coarse.tensor_au[i][j][k]).abs() < 0.01);
                // Water's x and y reflection planes force odd x/y counts to zero.
                if [i, j, k].iter().filter(|&&a| a == 0).count() % 2 == 1
                    || [i, j, k].iter().filter(|&&a| a == 1).count() % 2 == 1
                {
                    assert!(value.abs() < 1e-6, "{i}{j}{k}: {value}");
                }
            }
        }
    }
    assert!(fine.asymmetry < 0.01, "{}", fine.asymmetry);
}

#[test]
fn workflow_identity_legacy_json_and_report_remain_consistent() {
    let ctx = Ctx::new();
    let mut json = request();
    let result = qemicore_workflow::execute(&ctx, &spec(&json)).unwrap();
    assert!(matches!(result.status, Status::Ok | Status::Warn));
    let block = result.hyperpolarizability.as_ref().unwrap();
    assert_eq!(block.method, "finite-field");
    assert_eq!(block.field_au.to_bits(), 0.002_f64.to_bits());
    assert_eq!(block.evaluations, 19);
    assert!(
        block.au.iter().flatten().flatten().all(|v| v.abs() < 1e-7),
        "centrosymmetric H2: {block:?}"
    );
    assert!(result.polarizability.is_none());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "BASIS_NOT_DIFFUSE")
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Static first hyperpolarizability"));
    assert!(report.contains("xyz") && report.contains("zzz") && report.contains("1/F²"));
    let mut legacy = serde_json::to_value(&result).unwrap();
    let roundtrip: CalcResult = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(roundtrip.hyperpolarizability, result.hyperpolarizability);
    legacy
        .as_object_mut()
        .unwrap()
        .remove("hyperpolarizability");
    let restored: CalcResult = serde_json::from_value(legacy).unwrap();
    assert!(restored.hyperpolarizability.is_none());
    json["engine"]["response"] = "finite-field".into();
    json["engine"]["field"] = 0.002.into();
    let spelled = qemicore_workflow::execute(&ctx, &spec(&json)).unwrap();
    assert_eq!(result.run.id, spelled.run.id);
    json["engine"]["field"] = 0.004.into();
    let moved = qemicore_workflow::execute(&ctx, &spec(&json)).unwrap();
    assert_ne!(result.run.id, moved.run.id);
    assert_eq!(
        moved.hyperpolarizability.unwrap().field_au.to_bits(),
        0.004_f64.to_bits()
    );
    assert!(qemicore_workflow::execute::PROPERTIES.contains(&"hyperpolarizability"));
}

#[test]
fn unsupported_responses_and_bad_field_steps_are_refused() {
    for (field, value, code) in [
        ("response", serde_json::json!("analytic"), "UNSUPPORTED"),
        ("response", serde_json::json!("unknown"), "INVALID_INPUT"),
        ("field", serde_json::json!(0.0), "INVALID_INPUT"),
        ("field", serde_json::json!(-0.1), "INVALID_INPUT"),
        ("field", serde_json::json!(1e-200), "INVALID_INPUT"),
        ("field", serde_json::json!(1e200), "INVALID_INPUT"),
    ] {
        let mut json = request();
        json["engine"][field] = value;
        assert_eq!(
            qemicore_workflow::execute(&Ctx::new(), &spec(&json))
                .unwrap_err()
                .code(),
            code
        );
    }
    let mut json = request();
    json["method"]["method"] = "MP2".into();
    let error = qemicore_workflow::execute(&Ctx::new(), &spec(&json)).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("correlated density"));
    let mut targeted = request();
    targeted["method"]["method"] = "HF".into();
    targeted["task"]["target"] = "40 kcal/mol".into();
    let error = qemicore_workflow::plan(&spec(&targeted), u64::MAX).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("response tensors"));
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    for (ctx, code) in [
        (ctx, "CANCELLED"),
        (Ctx::new().with_memory_limit(1), "MEM_EXCEEDED"),
    ] {
        // Execution failures are structured failed results, unlike resolution
        // refusals above. Neither path may emit a partial response tensor.
        // Admission tracks allocations at least 1 MiB; H2/STO-3G is below
        // that threshold. Water/cc-pVDZ's dense ERIs cross it.
        let mut json = request();
        json["mol"]["geom"] = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
        json["method"]["basis"] = "cc-pVDZ".into();
        let failed = qemicore_workflow::execute(&ctx, &spec(&json)).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.unwrap().code(), code);
        assert!(failed.hyperpolarizability.is_none());
    }
}

#[test]
fn open_shell_and_functional_callbacks_are_native_and_thread_deterministic() {
    for (method, functional, mult) in [("RHF", "PBE", 1), ("UHF", "", 3), ("ROHF", "", 3)] {
        let mut json = request();
        json["method"]["method"] = method.into();
        json["method"]["functional"] = functional.into();
        json["mol"]["mult"] = mult.into();
        let spec = spec(&json);
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let r = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
                    assert!(
                        matches!(r.status, Status::Ok | Status::Warn),
                        "{method}: {:?}",
                        r.status
                    );
                    r.hyperpolarizability.unwrap()
                })
        };
        let serial = run(1);
        let parallel = run(2);
        assert_eq!(serial, parallel);
        for (a, b) in serial
            .au
            .iter()
            .flatten()
            .flatten()
            .zip(parallel.au.iter().flatten().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(serial.asymmetry.to_bits(), parallel.asymmetry.to_bits());
        assert!(
            serial.au.iter().flatten().flatten().all(|v| v.abs() < 1e-6),
            "{method}/{functional}: {serial:?}"
        );
    }
}

#[test]
fn charged_translation_and_integral_representations_preserve_the_response() {
    let mut json = request();
    json["mol"]["geom"] = "He 0 0 0\nH 0.3 0.4 0.8".into();
    json["mol"]["charge"] = 1.into();
    let run = |json: &serde_json::Value| {
        qemicore_workflow::execute(&Ctx::new(), &spec(json))
            .unwrap()
            .hyperpolarizability
            .unwrap()
    };
    let dense = run(&json);
    assert!(dense.au.iter().flatten().flatten().any(|v| v.abs() > 0.1));
    json["mol"]["geom"] = "He 2 -1 3\nH 2.3 -0.6 3.8".into();
    let shifted = run(&json);
    for (a, b) in dense
        .au
        .iter()
        .flatten()
        .flatten()
        .zip(shifted.au.iter().flatten().flatten())
    {
        assert!((a - b).abs() < 1e-6, "charged translation: {a} vs {b}");
    }
    json["engine"]["fock"] = "direct".into();
    let direct = run(&json);
    for (a, b) in shifted
        .au
        .iter()
        .flatten()
        .flatten()
        .zip(direct.au.iter().flatten().flatten())
    {
        assert!((a - b).abs() < 1e-6, "dense/direct: {a} vs {b}");
    }
    // Fitting is a different approximate Hamiltonian. Compare its workflow
    // tensor with a callback using the same fitted settings, not with dense HF.
    json["engine"]["fock"] = "df".into();
    let fitted = run(&json);
    let job = spec(&json);
    let resolved = qemicore_workflow::resolve(&job).unwrap();
    let mol = qemicore_mol::io::parse(&job.mol.geom, qemicore_mol::io::Format::Xyz, 1, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let callback = finite_field(&ctx, 0.002, &|f| {
        let settings = ScfSettings {
            electric_field: f,
            ..resolved.scf
        };
        let scf = rhf::run(&ctx, &mol, &basis, &engine, settings)?;
        Ok(qemicore_props::dipole(&ctx, &engine, &mol, &basis, &scf.density)?.au)
    })
    .unwrap();
    assert_eq!(fitted.au, callback.tensor_au);
}
