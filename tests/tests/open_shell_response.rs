//! Native static UHF/ROHF response: exact limits and independent field solves.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::Repulsion;
use qemicore_scf::cphf::{self, open_shell};
use qemicore_tensor::dense::Matrix;
use serde_json::json;

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(values.len());
    for (i, &v) in values.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}
fn perturbation() -> Matrix<f64> {
    let mut m = Matrix::square(3);
    for (i, j, v) in [(0, 1, 0.3), (0, 2, 0.7), (1, 2, -0.4)] {
        m.set(i, j, v);
        m.set(j, i, v);
    }
    m
}

#[test]
fn uncoupled_spin_factors_and_shared_orbital_constraint() {
    let ctx = Ctx::new();
    let c = diagonal(&[1.; 3]);
    let fa = diagonal(&[-3., -1., 2.]);
    let fb = diagonal(&[-2., 0., 4.]);
    let eri = Repulsion::Dense(vec![0.; 81]);
    let v = [perturbation()];
    let uhf = open_shell::solve_uhf(&ctx, [&fa, &fb], [&c; 2], [2, 1], &eri, &v).unwrap();
    let rohf = open_shell::solve_rohf(&ctx, [&fa, &fb], &c, [2, 1], &eri, &v).unwrap();
    let expected_uhf = 2.
        * (0.7_f64.powi(2) / 5.
            + 0.4_f64.powi(2) / 3.
            + 0.3_f64.powi(2) / 2.
            + 0.7_f64.powi(2) / 6.);
    // Closed/virtual rotations are shared: their Hessian is 2*(gap_a+gap_b).
    let expected_rohf =
        2. * 0.3_f64.powi(2) / 2. + 8. * 0.7_f64.powi(2) / 11. + 2. * 0.4_f64.powi(2) / 3.;
    assert!((uhf.tensor[0][0] - expected_uhf).abs() < 1e-13);
    assert!((rohf.tensor[0][0] - expected_rohf).abs() < 1e-13);
    assert!((uhf.tensor[0][0] - rohf.tensor[0][0]).abs() > 1e-3);
    let swapped = open_shell::solve_uhf(&ctx, [&fb, &fa], [&c; 2], [1, 2], &eri, &v).unwrap();
    assert!((swapped.tensor[0][0] - uhf.tensor[0][0]).abs() < 1e-13);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn stationary_rohf_retains_nonzero_opposing_spin_gradients() {
    let ctx = Ctx::new();
    let c = diagonal(&[1.; 3]);
    let mut fa = diagonal(&[-3., -1., 2.]);
    let mut fb = diagonal(&[-2., 0., 4.]);
    for (f, value) in [(&mut fa, 0.4), (&mut fb, -0.4)] {
        f.set(2, 0, value);
        f.set(0, 2, value);
    }
    let eri = Repulsion::Dense(vec![0.; 81]);
    let response =
        open_shell::solve_rohf(&ctx, [&fa, &fb], &c, [2, 1], &eri, &[perturbation()]).unwrap();
    // Exact Hessian in (co,cv,ov): [[4,0,-0.8],[0,22,0],[-0.8,0,6]].
    // Independent inverse of the 2x2 co/ov block, plus the separate cv block.
    let expected = (6. * 0.6_f64.powi(2) + 1.6 * 0.6 * (-0.8) + 4. * 0.8_f64.powi(2))
        / (24. - 0.64)
        + 2.8_f64.powi(2) / 22.;
    assert!((response.tensor[0][0] - expected).abs() < 1e-12);
}

#[test]
fn rohf_curvature_matches_full_spatial_rotations_even_away_from_stationarity() {
    use qemicore_scf::soscf::{self, SecondOrder};
    let ctx = Ctx::new();
    let c = diagonal(&[1.; 3]);
    let eri = Repulsion::Dense(vec![0.; 81]);
    let kappa = vec![diagonal(&[0.2]), diagonal(&[-0.3]), diagonal(&[0.4])];
    let other = vec![diagonal(&[-0.1]), diagonal(&[0.35]), diagonal(&[0.6])];
    for stationary in [true, false] {
        let mut fa = diagonal(&[-3., -1., 2.]);
        let mut fb = diagonal(&[-2., 0., 4.]);
        for (f, v) in [(&mut fa, 0.4), (&mut fb, -0.4)] {
            f.set(0, 2, v);
            f.set(2, 0, v);
        }
        if !stationary {
            for (i, j, a, b) in [(0, 1, 0.5, 0.2), (1, 2, 0.3, 0.6)] {
                fa.set(i, j, a);
                fa.set(j, i, a);
                fb.set(i, j, b);
                fb.set(j, i, b);
            }
        }
        let problem = soscf::Rohf::new(&ctx, [&fa, &fb], &c, [2, 1], &eri).unwrap();
        let hk = problem.hessian_vector(&kappa).unwrap();
        let ho = problem.hessian_vector(&other).unwrap();
        assert!((soscf::dot(&kappa, &ho) - soscf::dot(&other, &hk)).abs() < 1e-12);
        let energy = |step| {
            let rotation = kappa.iter().map(|k| soscf::scaled(k, step)).collect();
            let rotated = soscf::rotate_rohf(&c, &rotation, 2, 1).unwrap();
            let alpha = rotated
                .transpose()
                .matmul(&fa)
                .unwrap()
                .matmul(&rotated)
                .unwrap();
            let beta = rotated
                .transpose()
                .matmul(&fb)
                .unwrap()
                .matmul(&rotated)
                .unwrap();
            alpha.get(0, 0) + alpha.get(1, 1) + beta.get(0, 0)
        };
        for step in [1e-3, 5e-4] {
            let numeric = (energy(step) - 2. * energy(0.) + energy(-step)) / (step * step);
            assert!(
                (soscf::dot(&kappa, &hk) - numeric).abs() < 2e-6,
                "stationary={stationary}, step={step}: {} vs {numeric}",
                soscf::dot(&kappa, &hk)
            );
        }
    }
}

#[test]
fn closed_shell_limit_empty_spin_and_zero_perturbation() {
    let ctx = Ctx::new();
    let c = diagonal(&[1.; 3]);
    let f = diagonal(&[-2., -1., 1.]);
    let eri = Repulsion::Dense(vec![0.; 81]);
    let v = [perturbation(), Matrix::square(3)];
    let rhf = cphf::solve(&ctx, &f, &c, 1, &eri, &v, 1.).unwrap();
    let uhf = open_shell::solve_uhf(&ctx, [&f; 2], [&c; 2], [1, 1], &eri, &v).unwrap();
    let rohf = open_shell::solve_rohf(&ctx, [&f; 2], &c, [1, 1], &eri, &v).unwrap();
    let single = open_shell::solve_uhf(&ctx, [&f; 2], [&c; 2], [1, 0], &eri, &v).unwrap();
    for r in [&uhf, &rohf] {
        assert!((r.tensor[0][0] - rhf.tensor[0][0]).abs() < 1e-13);
        assert_eq!(r.iterations[1], 0);
        assert_eq!(r.tensor[1], vec![0.; 2]);
    }
    assert!((single.tensor[0][0] * 2. - rhf.tensor[0][0]).abs() < 1e-13);
}

#[test]
fn malformed_nonstationary_and_unstable_references_are_refused() {
    let ctx = Ctx::new();
    let c = diagonal(&[1.; 3]);
    let f = diagonal(&[-2., -1., 1.]);
    let eri = Repulsion::Dense(vec![0.; 81]);
    let v = [perturbation()];
    let solve = |f: &Matrix<f64>, occ, eri: &Repulsion, v: &[Matrix<f64>]| {
        open_shell::solve_uhf(&ctx, [f; 2], [&c; 2], occ, eri, v)
    };
    assert!(solve(&f, [4, 1], &eri, &v).is_err());
    assert!(solve(&f, [2, 1], &Repulsion::Dense(vec![0.; 80]), &v).is_err());
    assert!(solve(&f, [2, 1], &eri, &[]).is_err());
    assert!(open_shell::solve_rohf(&ctx, [&f; 2], &c, [1, 2], &eri, &v).is_err());
    let mut bad = f.clone();
    bad.set(0, 1, 0.1);
    assert!(solve(&bad, [2, 1], &eri, &v).is_err());
    bad.set(1, 0, 0.1);
    assert!(
        solve(&bad, [2, 1], &eri, &v)
            .unwrap_err()
            .to_string()
            .contains("stationary")
    );
    bad.set(0, 0, f64::NAN);
    assert!(solve(&bad, [2, 1], &eri, &v).is_err());
    let unstable = diagonal(&[2., 1., -1.]);
    assert_eq!(
        solve(&unstable, [2, 1], &eri, &v).unwrap_err().code(),
        "NUMERIC"
    );
    assert!(open_shell::workspace_bytes(usize::MAX, 3).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_memory_admission_and_live_cancellation_release_reservations() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) && p.stage.contains("cphf/") {
                assert!(self.0.memory().used() >= 1 << 20);
                self.0.cancel_token().cancel();
            }
        }
    }
    let c = diagonal(&[1.; 3]);
    let f = diagonal(&[-2., -1., 1.]);
    let eri = Repulsion::Dense(vec![0.; 81]);
    let v = [perturbation()];
    let bytes = open_shell::workspace_bytes(3, 1).unwrap();
    // Shared Hessian constructors admit 8 AO matrices per spin, additional to
    // the response reservation. Dense provider checks fit within this allowance.
    let peak = bytes + 16 * 3 * 3 * 8;
    for rohf in [false, true] {
        let solve = |ctx: &Ctx| {
            if rohf {
                open_shell::solve_rohf(ctx, [&f; 2], &c, [2, 1], &eri, &v)
            } else {
                open_shell::solve_uhf(ctx, [&f; 2], [&c; 2], [2, 1], &eri, &v)
            }
        };
        for limit in [bytes - 1, bytes, peak - 1] {
            let small = Ctx::new().with_memory_limit(limit);
            assert_eq!(solve(&small).unwrap_err().code(), "MEM_EXCEEDED");
            assert_eq!(small.memory().used(), 0);
        }
        let exact = Ctx::new().with_memory_limit(peak);
        solve(&exact).unwrap();
        assert_eq!(exact.memory().used(), 0);
        let base = Ctx::new();
        let cancel = base.clone().with_progress(Arc::new(Cancel(base.clone())));
        assert_eq!(solve(&cancel).unwrap_err().code(), "CANCELLED");
        assert_eq!(base.memory().used(), 0);
    }
}

fn job(method: &str, fock: &str, analytic: bool) -> JobSpec {
    // Bent water cation: both spin channels and no degenerate linear pi root.
    let mut v = json!({"mol":{"geom":"O -0.082944 0 0.082944\nH 0.331774 0.7572 -0.331774\nH 0.331774 -0.7572 -0.331774", "charge":1,"mult":2},
        "method":{"method":method,"basis":"6-31G"},"task":{"prop":"polarizability"},
        "engine":{"fock":fock,"convergence":1e-11,"max_iterations":200,"stability":{"mode":"off"}}});
    if analytic {
        v["engine"]["response"] = json!("analytic");
    } else {
        v["engine"]["field"] = json!(0.0001);
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = qemicore_workflow::execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}: {:?}", spec, r.error);
    assert!(r.polarizability.is_some());
    assert_eq!(ctx.memory().used(), 0);
    r
}

#[test]
fn native_open_shell_response_matches_fields_in_each_integral_representation() {
    for method in ["UHF", "ROHF"] {
        for fock in ["dense", "direct", "df"] {
            // Both spins, all three ROHF rotation classes and a nondegenerate
            // root that converges at 1e-11 in every integral representation.
            let request = |analytic| {
                let mut spec = job(method, fock, analytic);
                spec.mol.geom = "Li 0 0 0\nH 1.13137085 0 1.13137085".into();
                spec
            };
            let finite = run(&Ctx::new(), &request(false));
            let analytic = run(&Ctx::new(), &request(true));
            let a = finite.polarizability.unwrap();
            let b = analytic.polarizability.unwrap();
            assert_eq!(b.method, "analytic");
            assert_eq!(b.field_au.to_bits(), 0.0_f64.to_bits());
            assert_eq!(b.iterations.as_ref().unwrap().len(), 3);
            assert!(b.asymmetry < 1e-8, "{method}/{fock}: {}", b.asymmetry);
            assert!(b.au[0][2].abs() > 0.01);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (a.au[i][j] - b.au[i][j]).abs() < 2e-5,
                        "{method}/{fock} ({i},{j}): {} vs {}",
                        a.au[i][j],
                        b.au[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn public_identity_planning_and_thread_bytes() {
    for method in ["UHF", "ROHF"] {
        let input = job(method, "dense", true);
        let resolved = qemicore_workflow::settings::resolve(&input).unwrap();
        assert!(resolved.field.is_none());
        let plan = qemicore_workflow::plan(&input, u64::MAX).unwrap();
        let n = plan.basis.functions;
        assert!(
            plan.memory.required_bytes
                >= plan.memory.dense_bytes + open_shell::workspace_bytes(n, 3).unwrap() + (1 << 20)
        );
        assert!(
            !qemicore_workflow::plan(&input, plan.memory.required_bytes - 1)
                .unwrap()
                .memory
                .fits
        );
        let mut previous = None;
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let result = pool.install(|| run(&Ctx::new(), &input));
            let bytes = serde_json::to_vec(&result.polarizability).unwrap();
            if let Some(old) = &previous {
                assert_eq!(&bytes, old);
            }
            previous = Some(bytes);
        }
    }
    let capabilities = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        capabilities["analytic_polarizability"]["references"],
        json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
    );
}

#[test]
fn native_closed_shell_limit_and_one_electron_hf_alias() {
    let base = json!({"mol":{"geom":"H 0 0 -0.37\nH 0 0 0.37"},"method":{"method":"RHF","basis":"6-31G"},"task":{"prop":"polarizability"},"engine":{"response":"analytic","convergence":1e-11,"stability":{"mode":"off"}}});
    let request = |v: &serde_json::Value| JobSpec::from_json(&v.to_string()).unwrap();
    let rhf = run(&Ctx::new(), &request(&base)).polarizability.unwrap();
    for method in ["UHF", "ROHF"] {
        let mut v = base.clone();
        v["method"]["method"] = json!(method);
        let open = run(&Ctx::new(), &request(&v)).polarizability.unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((rhf.au[i][j] - open.au[i][j]).abs() < 1e-9);
            }
        }
    }
    let mut atom = base;
    atom["mol"] = json!({"geom":"H 0 0 0","mult":2});
    atom["method"] = json!({"method":"HF","basis":"cc-pVDZ"});
    let analytic = run(&Ctx::new(), &request(&atom)).polarizability.unwrap();
    atom["engine"]["response"] = json!("finite-field");
    atom["engine"]["field"] = json!(0.0001);
    let finite = run(&Ctx::new(), &request(&atom)).polarizability.unwrap();
    assert!(analytic.isotropic_au > 0.);
    for i in 0..3 {
        for j in 0..3 {
            assert!((analytic.au[i][j] - finite.au[i][j]).abs() < 2e-5);
        }
    }
    atom["engine"]["response"] = json!("analytic");
    atom["engine"].as_object_mut().unwrap().remove("field");
    atom["task"]["target"] = json!("1 kcal/mol");
    // A pinned cc-pVDZ level contradicts target-driven level selection before
    // the property-specific unsupported-accuracy check can be reached.
    let error = qemicore_workflow::settings::resolve(&request(&atom))
        .err()
        .unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        matches!(error, qemicore_common::QError::InvalidInput { field, .. }
        if field == "task.target")
    );
}
