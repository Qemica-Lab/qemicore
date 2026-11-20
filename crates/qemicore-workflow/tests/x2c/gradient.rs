use super::*;
use qemicore_common::schema::cache::AuditOutcome;
use qemicore_workflow::store::{Verification, execute_cached_verified};

fn request(open: bool, finite: bool, direct: bool) -> JobSpec {
    let mut v = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7", "charge":if open {2}else{1}, "mult":if open {2}else{1}},
        "method":{"method":if open {"X2C-UHF"}else{"X2C-RHF"},"basis":"STO-3G"},
        "engine":{"convergence":1e-11,"max_iterations":256,"fock":if direct {"direct"}else{"dense"}},"task":{"prop":"gradient"}});
    if finite {
        v["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
    }
    spec(&v)
}

#[test]
fn point_gaussian_dense_direct_jobs_match_native_gradients_without_changing_energy() {
    for open in [false, true] {
        for finite in [false, true] {
            let mut previous: Option<Vec<[f64; 3]>> = None;
            for direct in [false, true] {
                let job = request(open, finite, direct);
                let ctx = Ctx::new();
                let got = execute(&ctx, &job).unwrap();
                assert_eq!(got.status, Status::Warn, "{:?}", got.error);
                let mut energy = job.clone();
                energy.task.prop = "energy".into();
                let old = execute(&ctx, &energy).unwrap();
                assert_eq!(got.energy, old.energy);
                let x = got.x2c.as_ref().unwrap();
                assert_eq!(
                    x.hamiltonian_hash,
                    old.x2c.as_ref().unwrap().hamiltonian_hash
                );
                assert!(
                    serde_json::to_value(old.x2c.unwrap())
                        .unwrap()
                        .get("gradient")
                        .is_none()
                );
                assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
                let g = got.gradient.as_ref().unwrap();
                assert_eq!(g.method, "analytic");
                assert!(g.step.is_none());
                assert!(got.props.is_none() && x.dipole.is_none());
                assert_eq!(
                    x.gradient.as_ref().unwrap().convention,
                    x2c::gradient::CONVENTION
                );
                let mol = io::parse(
                    &job.mol.geom,
                    io::Format::classify(&job.mol.geom).unwrap(),
                    job.mol.charge,
                    job.mol.mult,
                )
                .unwrap();
                let basis = BasisSet::build(&job.method.basis, &mol).unwrap();
                let model = if finite {
                    x2c::NuclearModel::Gaussian(
                        x2c::GaussianNuclei::from_rms_radii(&[
                            qemicore_common::units::Length::bohr(0.1),
                            qemicore_common::units::Length::bohr(0.2),
                        ])
                        .unwrap(),
                    )
                } else {
                    x2c::NuclearModel::Point
                };
                let settings = x2c::Settings {
                    convergence: 1e-11,
                    max_iterations: 256,
                    direct,
                    ..x2c::Settings::default()
                };
                let native = if open {
                    let s = x2c::run_uhf_with_nuclei(&ctx, &mol, &basis, settings, &model).unwrap();
                    x2c::gradient::uhf(&ctx, &mol, &basis, &s).unwrap()
                } else {
                    let s = x2c::run_rhf_with_nuclei(&ctx, &mol, &basis, settings, &model).unwrap();
                    x2c::gradient::rhf(&ctx, &mol, &basis, &s).unwrap()
                };
                assert_eq!(g.components, native.components);
                if let Some(p) = &previous {
                    for (a, b) in p.iter().flatten().zip(g.components.iter().flatten()) {
                        assert!((a - b).abs() < 1e-8);
                    }
                } else {
                    previous = Some(g.components.clone());
                }
                assert_eq!(
                    CalcResult::from_json(&got.to_json().unwrap())
                        .unwrap()
                        .gradient,
                    got.gradient
                );
                let report = qemicore_common::report::markdown::render(&got).unwrap();
                assert!(
                    report.contains("decoupling and Pulay")
                        && report.contains("does not bound the gradient")
                );
                assert!(!report.contains("no relativistic property or gradient is reported"));
                assert!(got.unc.omitted.iter().any(|s| s.contains("gradient")));
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn analytic_identity_refuses_unsupported_methods_and_displacement_controls() {
    let job = request(false, false, false);
    let mut alias = job.clone();
    alias.task.prop = "GRADIENT".into();
    alias.method.method = "x2c-rhf".into();
    assert_eq!(
        canonical_spec(&job).unwrap(),
        canonical_spec(&alias).unwrap()
    );
    assert!(canonical_spec(&job).unwrap().task.step.is_none());
    assert_eq!(JobSpec::from_toml(&job.to_toml().unwrap()).unwrap(), job);
    for method in ["X2C-RKS", "X2C-UKS"] {
        let mut bad = job.clone();
        bad.method.method = method.into();
        bad.method.functional = "PBE0".into();
        bad.task.step = Some(0.001);
        assert!(canonical_spec(&bad).is_err());
        assert!(plan(&bad, u64::MAX).is_err());
        assert!(execute(&Ctx::new(), &bad).is_err());
    }
    let mut bad = job.clone();
    bad.task.step = Some(0.001);
    assert!(canonical_spec(&bad).is_err());
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["x2c"]["nuclear_gradient"]["methods"],
        json!(["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"])
    );
    assert_eq!(caps["x2c"]["nuclear_gradient"]["additional_scf_solves"], 0);
}

#[test]
fn multioccupied_job_gradients_match_independently_displaced_job_energies() {
    for open in [false, true] {
        let mut job = request(open, open, true);
        job.mol.geom = if open {
            "C 0 0 0\nH 0 0 1.1"
        } else {
            "O 0 0 0\nH 0.75 0 0.5\nH -0.75 0 0.5"
        }
        .into();
        job.mol.charge = 0;
        let got = execute(&Ctx::new(), &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        for step in [1e-3, 5e-4] {
            let energy = |sign: f64| {
                let mut displaced = job.clone();
                displaced.task.prop = "energy".into();
                let dz = sign * step / qemicore_common::units::BOHR_PER_ANGSTROM;
                displaced.mol.geom = if open {
                    format!("C 0 0 0\nH 0 0 {}", 1.1 + dz)
                } else {
                    format!("O 0 0 0\nH 0.75 0 {}\nH -0.75 0 0.5", 0.5 + dz)
                };
                let r = execute(&Ctx::new(), &displaced).unwrap();
                assert_eq!(r.status, Status::Warn, "{:?}", r.error);
                r.energy.total
            };
            let finite = (energy(1.) - energy(-1.)) / (2. * step);
            assert!((got.gradient.as_ref().unwrap().components[1][2] - finite).abs() < 5e-6);
        }
    }
}

#[test]
fn gradient_admission_matches_plan_and_applies_to_cold_warm_and_live_memory() {
    for job in gradient_requests() {
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        let required = plan(&job, u64::MAX).unwrap().memory.required_bytes;
        assert_eq!(
            required - plan(&energy, u64::MAX).unwrap().memory.required_bytes,
            x2c::gradient::WORKSPACE_BYTES
        );
        let ctx = Ctx::new().with_memory_limit(required);
        let mut store = SqliteStore::in_memory().unwrap();
        let cold = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert_eq!(cold.status, Status::Warn, "{:?}", cold.error);
        let warm = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(warm.run.cached);
        assert_eq!(warm.gradient, cold.gradient);
        let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let low = Ctx::new().with_memory_limit(required - 1);
        assert!(!plan(&job, required - 1).unwrap().memory.fits);
        assert_eq!(
            execute(&low, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            execute_cached(&low, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(low.memory().used(), 0);
    }
}

#[test]
fn structural_gradient_tampering_refreshes_and_plausible_values_require_full_audit() {
    let job = request(false, true, false);
    let ctx = Ctx::new();
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert_eq!(original.status, Status::Warn, "{:?}", original.error);
    let edits: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().gradient = None,
        |r| r.gradient = None,
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .gradient
                .as_mut()
                .unwrap()
                .convention = "stale".into();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .gradient
                .as_mut()
                .unwrap()
                .interpretation = "frozen-decoupling".into();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .gradient
                .as_mut()
                .unwrap()
                .energy_consistency = 1.;
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .gradient
                .as_mut()
                .unwrap()
                .metric_residual = -1.;
        },
        |r| r.gradient.as_mut().unwrap().method = "finite-difference".into(),
        |r| r.gradient.as_mut().unwrap().step = Some(0.001),
        |r| {
            r.gradient.as_mut().unwrap().components.pop();
        },
        |r| r.gradient.as_mut().unwrap().max_component += 0.1,
        |r| r.gradient.as_mut().unwrap().net[0] += 0.1,
        |r| r.unc.omitted.retain(|s| !s.contains("gradient")),
    ];
    for edit in edits {
        let mut corrupt = original.clone();
        edit(&mut corrupt);
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.gradient, original.gradient);
        assert_eq!(fresh.x2c, original.x2c);
    }
    let matched = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(matched.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    let mut corrupt = original.clone();
    let g = corrupt.gradient.as_mut().unwrap();
    g.components[0][2] += 0.01;
    g.components[1][2] -= 0.01;
    g.max_component = g
        .components
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0_f64, f64::max);
    g.net = std::array::from_fn(|d| g.components.iter().fold(0., |sum, v| sum + v[d]));
    store.record(&key, &corrupt, None).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let checked = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.cache_audit.unwrap().differing_fields, ["/gradient"]);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().gradient,
        corrupt.gradient
    );
    let mut energy = job;
    energy.task.prop = "energy".into();
    let mut unsolicited = execute(&ctx, &energy).unwrap();
    unsolicited.gradient = original.gradient;
    unsolicited.x2c.as_mut().unwrap().gradient = original.x2c.unwrap().gradient;
    let key = CacheKey::of(&energy).unwrap();
    store.record(&key, &unsolicited, None).unwrap();
    let fresh = execute_cached(&ctx, &energy, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached && fresh.gradient.is_none() && fresh.x2c.unwrap().gradient.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn gradient_jobs_are_bitwise_at_one_two_and_eight_threads() {
    for job in gradient_requests() {
        let mut expected = None;
        for threads in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &job).unwrap());
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let value = (
                got.energy.total.to_bits(),
                serde_json::to_string(&got.gradient).unwrap(),
                serde_json::to_string(&got.x2c).unwrap(),
            );
            if let Some(p) = &expected {
                assert_eq!(p, &value);
            } else {
                expected = Some(value);
            }
        }
    }
}

#[test]
fn cancellation_during_gradient_preserves_identity_but_never_a_partial_gradient() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::GradientComponent { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for job in gradient_requests() {
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(base)));
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Fail);
        assert_eq!(got.error.unwrap().code(), "CANCELLED");
        assert_eq!(got.run.id, plan(&job, u64::MAX).unwrap().run_id);
        assert!(!got.diag.converged);
        assert!(got.gradient.is_none() && got.x2c.unwrap().gradient.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn gradient_requests() -> Vec<JobSpec> {
    let mut jobs = vec![request(false, true, false), request(true, true, false)];
    for convention in ["roothaan", "davidson"] {
        let mut value = serde_json::to_value(request(true, true, false)).unwrap();
        value["method"]["method"] = json!("X2C-ROHF");
        value["mol"]["geom"] = json!("C 0 0 0\nH 0 0 1.1");
        value["mol"]["charge"] = json!(0);
        value["engine"]["rohf_convention"] = json!(convention);
        jobs.push(spec(&value));
    }
    jobs
}

#[test]
fn rohf_gradient_jobs_preserve_conventions_energy_and_cache_audit() {
    for job in gradient_requests().into_iter().skip(2) {
        for finite in [false, true] {
            for direct in [false, true] {
                let mut value = serde_json::to_value(&job).unwrap();
                if !finite {
                    value["method"].as_object_mut().unwrap().remove("nuclei");
                }
                value["engine"]["fock"] = json!(if direct { "direct" } else { "dense" });
                let job = spec(&value);
                let ctx = Ctx::new();
                let mut store = SqliteStore::in_memory().unwrap();
                let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
                assert_eq!(got.status, Status::Warn, "{:?}", got.error);
                assert!(got.diag.homo.is_none() && got.diag.lumo.is_none());
                let g = got.gradient.as_ref().unwrap();
                assert_eq!(g.method, "analytic");
                let mut energy = job.clone();
                energy.task.prop = "energy".into();
                let old = execute(&ctx, &energy).unwrap();
                assert_eq!(got.energy, old.energy);
                assert_eq!(
                    got.x2c.as_ref().unwrap().hamiltonian_hash,
                    old.x2c.as_ref().unwrap().hamiltonian_hash
                );
                assert_eq!(
                    got.x2c.as_ref().unwrap().rohf,
                    old.x2c.as_ref().unwrap().rohf
                );
                assert!(old.gradient.is_none());
                for step in [1e-3, 5e-4] {
                    let displaced = |sign| {
                        let mut e = energy.clone();
                        e.mol.geom = format!(
                            "C 0 0 0\nH 0 0 {}",
                            1.1 + sign * step / qemicore_common::units::BOHR_PER_ANGSTROM
                        );
                        let result = execute(&ctx, &e).unwrap();
                        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
                        result.energy.total
                    };
                    let numeric = (displaced(1.) - displaced(-1.)) / (2. * step);
                    assert!((g.components[1][2] - numeric).abs() < 5e-6);
                }
                let warm = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
                assert!(warm.run.cached);
                assert_eq!(warm.gradient, got.gradient);
                let mut corrupt = got.clone();
                corrupt.x2c.as_mut().unwrap().gradient = None;
                store
                    .record(&CacheKey::of(&job).unwrap(), &corrupt, None)
                    .unwrap();
                assert!(
                    !execute_cached(&ctx, &job, Some(&mut store))
                        .unwrap()
                        .run
                        .cached
                );
                let audited =
                    execute_cached_verified(&ctx, &job, &mut store, Verification::default())
                        .unwrap();
                assert_eq!(
                    audited.cache_audit.as_ref().unwrap().outcome,
                    AuditOutcome::Matched
                );
                assert_eq!(audited.gradient, got.gradient);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}
