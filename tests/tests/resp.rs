//! Native two-stage RESP against independent scalar minima and molecular jobs.
use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, RespBlock, RespResult},
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::esp::resp::{self, Settings};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn settings(n: usize) -> Settings {
    Settings {
        stage_one_equivalences: vec![],
        stage_two_free: (0..n).collect(),
        stage_two_equivalences: vec![],
    }
}
fn points() -> Vec<[f64; 3]> {
    (0..80)
        .map(|i| {
            let t = f64::from(i) * 0.79;
            [4.0 * t.cos(), 5.0 * t.sin(), 1.5 + f64::from(i % 7) * 0.3]
        })
        .collect()
}
fn potential(mol: &Molecule, points: &[[f64; 3]], q: &[f64]) -> Vec<f64> {
    points
        .iter()
        .map(|p| {
            mol.atoms
                .iter()
                .zip(q)
                .map(|(a, q)| {
                    let r = ((p[0] - a.position.x).powi(2)
                        + (p[1] - a.position.y).powi(2)
                        + (p[2] - a.position.z).powi(2))
                    .sqrt();
                    q / r
                })
                .sum()
        })
        .collect()
}
fn root(f: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (-1.0, 1.0);
    assert!(f(low) < 0.0 && f(high) > 0.0);
    for _ in 0..90 {
        let middle = (low + high) * 0.5;
        if f(middle) > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    (low + high) * 0.5
}

#[test]
fn two_heavy_atoms_match_independent_scalar_minima_in_both_stages() {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(-1.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let points = points();
    let design = potential(&mol, &points, &[1.0, -1.0]);
    let curvature: f64 = design.iter().map(|v| v * v).sum();
    let fit = resp::fit_samples(
        &Ctx::new(),
        &mol,
        &points,
        &potential(&mol, &points, &[0.4, -0.4]),
        &settings(2),
    )
    .unwrap();
    for (stage, strength) in [(&fit.stage_one, 0.0005), (&fit.stage_two, 0.001)] {
        let expected = root(|q| curvature * (q - 0.4) + 2.0 * strength * q / q.hypot(0.1));
        assert!((stage.charges[0] - expected).abs() < 2e-9);
        assert!((stage.charges[1] + expected).abs() < 2e-9);
        assert!(stage.charge_residual.abs() < 1e-12);
        assert!(stage.stationarity < 1e-9);
    }
    assert!(fit.stage_two.charges[0].abs() < fit.stage_one.charges[0].abs());
}

#[test]
fn equivalent_heavy_atoms_weight_restraints_and_charge_constraints_by_multiplicity() {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(-1.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(0.0, 2.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let points = points();
    let design = potential(&mol, &points, &[1.0, 1.0, -2.0]);
    let curvature: f64 = design.iter().map(|v| v * v).sum();
    let mut settings = settings(3);
    settings.stage_one_equivalences = vec![vec![1, 0]];
    settings.stage_two_equivalences = vec![vec![0, 1]];
    let fit = resp::fit_samples(
        &Ctx::new(),
        &mol,
        &points,
        &potential(&mol, &points, &[0.2, 0.2, -0.4]),
        &settings,
    )
    .unwrap();
    for (stage, a) in [(&fit.stage_one, 0.0005), (&fit.stage_two, 0.001)] {
        let expected = root(|q| {
            curvature * (q - 0.2) + 2.0 * a * q / q.hypot(0.1) + 4.0 * a * q / (2.0 * q).hypot(0.1)
        });
        assert!((stage.charges[0] - expected).abs() < 2e-9);
        assert_eq!(stage.charges[0].to_bits(), stage.charges[1].to_bits());
        assert!((stage.charges[2] + 2.0 * expected).abs() < 2e-9);
    }
}

#[test]
fn unrestrained_hydrogens_recover_point_charges_and_rigid_motion() {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-1.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let points = points();
    let v = potential(&mol, &points, &[0.3, -0.3]);
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let fit = resp::fit_samples(&ctx, &mol, &points, &v, &settings(2)).unwrap();
    assert!((fit.stage_two.charges[0] - 0.3).abs() < 1e-11);
    assert!(fit.stage_two.rms < 1e-12);
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        let p = atom.position;
        atom.position = Point::bohr(-p.y + 2.0, p.x - 3.0, p.z + 4.0);
    }
    let moved_points: Vec<_> = points
        .iter()
        .map(|p| [-p[1] + 2.0, p[0] - 3.0, p[2] + 4.0])
        .collect();
    let rotated = resp::fit_samples(&ctx, &moved, &moved_points, &v, &settings(2)).unwrap();
    for (a, b) in fit.stage_two.charges.iter().zip(&rotated.stage_two.charges) {
        assert!((a - b).abs() < 1e-11);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn request() -> Value {
    // Methanol: refit the methyl C/H group, freeze oxygen and hydroxyl hydrogen.
    json!({"mol":{"geom":"C 0 0 0\nO 1.43 0 0\nH -0.36 1.03 0\nH -0.36 -0.515 0.892\nH -0.36 -0.515 -0.892\nH 1.75 0.90 0"},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"prop":"energy","charges":"resp-two-stage","resp":{"stage_two_free":[0,2,3,4],"stage_two_equivalences":[[2,3,4]]}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn block(result: &CalcResult) -> &RespBlock {
    match result.props.as_ref().unwrap().resp.as_ref().unwrap() {
        RespResult::Computed { data } => data,
        RespResult::Unavailable { error } => panic!("{error}"),
        RespResult::ComputedMapped { .. } => panic!("expected legacy shared charges"),
    }
}

#[test]
fn native_methyl_refit_preserves_frozen_charges_and_existing_energy_properties() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let value = request();
    let result = execute(&ctx, &spec(&value)).unwrap();
    let fit = block(&result);
    for i in [1, 5] {
        assert_eq!(
            fit.stage_one.charges[i].to_bits(),
            fit.stage_two.charges[i].to_bits()
        );
    }
    for i in [3, 4] {
        assert_eq!(
            fit.stage_two.charges[2].to_bits(),
            fit.stage_two.charges[i].to_bits()
        );
    }
    assert!((fit.stage_one.charges[0] - fit.stage_two.charges[0]).abs() > 1e-5);
    let mut old = value;
    old["task"] = json!({"prop":"energy","charges":"resp"});
    let old = execute(&ctx, &spec(&old)).unwrap();
    for (q, r) in fit
        .stage_one
        .charges
        .iter()
        .zip(&old.props.as_ref().unwrap().esp.as_ref().unwrap().charges)
    {
        assert!((q - r).abs() < 1e-9);
    }
    assert_eq!(result.energy, old.energy);
    assert_eq!(result.unc, old.unc);
    let mut fresh_props = result.props.clone().unwrap();
    fresh_props.resp = None;
    let mut old_props = old.props.clone().unwrap();
    old_props.esp = None;
    assert_eq!(fresh_props, old_props);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .props,
        result.props
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Explicit two-stage RESP") && report.contains("not inferred"));
    assert!(report.contains("Stage-two charges are final"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn explicit_constraint_identity_is_canonical_and_invalid_choices_are_refused() {
    let value = request();
    let original = spec(&value);
    let canonical = canonical_spec(&original).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let mut permuted = value.clone();
    permuted["task"]["resp"]["stage_two_free"] = json!([4, 3, 0, 2]);
    permuted["task"]["resp"]["stage_two_equivalences"] = json!([[4, 2, 3]]);
    assert_eq!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&spec(&permuted)).unwrap()
    );
    for invalid in [
        json!({"stage_two_free":[]}),
        json!({"stage_two_free":[0,0]}),
        json!({"stage_two_free":[6]}),
        json!({"stage_two_free":[0],"stage_two_equivalences":[[2,3]]}),
        json!({"stage_two_free":[0,1],"stage_two_equivalences":[[0,1]]}),
        json!({"stage_two_free":[2,3,4],"stage_two_equivalences":[[2,3],[3,4]]}),
        json!({"stage_two_free":[0],"stage_one_equivalences":[[2]]}),
    ] {
        let mut v = value.clone();
        v["task"]["resp"] = invalid;
        assert_eq!(
            canonical_spec(&spec(&v)).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let mut absent = value.clone();
    absent["task"].as_object_mut().unwrap().remove("resp");
    assert!(canonical_spec(&spec(&absent)).is_err());
    let mut wrong = value.clone();
    wrong["task"]["charges"] = json!("resp");
    assert!(canonical_spec(&spec(&wrong)).is_err());
    let mut unknown = value;
    unknown["task"]["resp"]["inferred"] = json!(true);
    assert!(JobSpec::from_json(&unknown.to_string()).is_err());
}

#[test]
fn invalid_samples_density_singularity_budget_and_cancellation_are_typed() {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-1.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let p = points();
    let v = potential(&mol, &p, &[0.2, -0.2]);
    let s = settings(2);
    // Z = 0 and Fr (87), past the element table.
    for z in [0, 87] {
        let mut malformed = mol.clone();
        malformed.atoms[0].z = z;
        malformed.multiplicity = 2;
        assert_eq!(s.canonical(&malformed).unwrap_err().code(), "INVALID_INPUT");
    }
    let mut malformed = mol.clone();
    malformed.atoms[0].position.x = f64::NAN;
    assert_eq!(s.canonical(&malformed).unwrap_err().code(), "INVALID_INPUT");
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(
        resp::fit_samples(&ctx, &mol, &p, &v, &s)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    for (points, values) in [
        (vec![], vec![]),
        (vec![[0.0, 0.0, 1.0]], vec![]),
        (vec![[f64::NAN, 0.0, 0.0]], vec![0.0]),
        (vec![[-1.0, 0.0, 0.0]], vec![0.0]),
        (vec![[0.0, 0.0, 1.0]], vec![f64::NAN]),
    ] {
        assert_eq!(
            resp::fit_samples(&ctx, &mol, &points, &values, &s)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        resp::fit_samples(&ctx, &mol, &[[0.0, 0.0, 3.0]], &[0.0], &s)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    assert_eq!(
        resp::fit_resp(&ctx, &mol, &basis, &Matrix::zeros(1, 1), &s)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut density = Matrix::identity(2);
    density.set(0, 1, 0.1);
    assert_eq!(
        resp::fit_resp(&ctx, &mol, &basis, &density, &s)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        resp::fit_samples(&ctx, &mol, &p, &v, &s)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn workflows_are_bitwise_stable_across_threads_and_label_correlated_reference_density() {
    let mut value = request();
    value["method"]["method"] = json!("MP2");
    let job = spec(&value);
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &job).unwrap())
    };
    let one = run(1);
    let three = run(3);
    assert_eq!(block(&one).density, "scf-spin-summed");
    assert_eq!(one.props, three.props);
    for (a, b) in block(&one)
        .stage_two
        .charges
        .iter()
        .zip(&block(&three).stage_two.charges)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn cache_refreshes_missing_obsolete_incomplete_or_constraint_violating_fits() {
    let job = spec(&request());
    let ctx = Ctx::new();
    let fresh = execute(&ctx, &job).unwrap();
    let path = std::env::temp_dir().join(format!("qemicore-resp-cache-{}.qdb", std::process::id()));
    let mut store = SqliteStore::open(&path).unwrap();
    let key = CacheKey::of(&job).unwrap();
    for variant in 0..8 {
        let mut old = fresh.clone();
        let result = &mut old.props.as_mut().unwrap().resp;
        if variant == 0 {
            *result = None;
        } else if variant == 7 {
            *result = Some(RespResult::Unavailable {
                error: qemicore_common::QError::Numeric {
                    operation: "fixture".into(),
                    message: "old failure".into(),
                },
            });
        } else if let Some(RespResult::Computed { data }) = result {
            match variant {
                1 => data.method = "old".into(),
                2 => {
                    data.stage_two.charges.pop();
                }
                3 => data.stage_two.charges[1] += 0.01,
                4 => data.stage_two.charges[3] += 0.01,
                5 => data.stage_two.stationarity = 1.0,
                _ => data.density = "correlated".into(),
            }
        }
        store.record(&key, &old, None).unwrap();
        let refreshed = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, fresh.props);
        assert!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_resp_memory_refusal_fails_the_requested_job() {
    let job = spec(&request());
    let ctx = Ctx::new().with_memory_limit(8 << 20);
    let result = execute(&ctx, &job).unwrap();
    assert_eq!(result.status, qemicore_common::schema::result::Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert!(result.props.is_none());
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .props,
        result.props
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn charged_open_shell_and_functional_references_are_supported() {
    for (method, geometry, charge, mult) in [
        ("RHF", "He 0 0 0\nH 0 0 0.77", 1, 1),
        ("UHF", "O 0 0 0\nH 0 0 0.97", 0, 2),
        ("ROHF", "O 0 0 0\nH 0 0 0.97", 0, 2),
        ("PBE", "H 0 0 0\nH 0 0 0.74", 0, 1),
    ] {
        let mut value = request();
        value["mol"] = json!({"geom":geometry,"charge":charge,"mult":mult});
        value["task"]["resp"] = json!({"stage_two_free":[0,1]});
        if method == "PBE" {
            value["method"]["functional"] = json!("PBE");
            value["engine"]["grid"] = json!({"preset":"coarse"});
        } else {
            value["method"]["method"] = json!(method);
        }
        let result = execute(&Ctx::new(), &spec(&value)).unwrap();
        let data = block(&result);
        assert!((data.stage_two.charges.iter().sum::<f64>() - f64::from(charge)).abs() < 1e-9);
        assert_eq!(data.density, "scf-spin-summed");
    }
}
