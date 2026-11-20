use super::*;
use qemicore_common::schema::cache::AuditOutcome;
use qemicore_workflow::store::{Verification, execute_cached_verified};

fn request(open: bool, finite: bool, direct: bool) -> JobSpec {
    let mut v = json!({"mol":{"geom":if open {"Li 0.1 -0.2 -0.4\nH 0.3 0.1 1.0"}else{"He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7"},"charge":1,"mult":if open {2}else{1}},
        "method":{"method":if open {"X2C-UKS"}else{"X2C-RKS"},"basis":"STO-3G","functional":"PBE0"},
        "engine":{"convergence":1e-11,"max_iterations":256,"fock":if direct {"direct"}else{"dense"},"grid":{"radial":15,"angular_degree":7,"prune":false}},"task":{"prop":"gradient"}});
    if finite {
        v["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
    }
    spec(&v)
}

#[test]
fn ks_gradients_match_native_and_displaced_energies_preserving_energy_identity() {
    use qemicore_dft::{
        functional::pbe::Pbe0,
        grid::GridSettings,
        x2c::{self as dft, Spin},
    };
    for open in [false, true] {
        for finite in [false, true] {
            for direct in [false, true] {
                let job = request(open, finite, direct);
                let ctx = Ctx::new();
                let got = execute(&ctx, &job).unwrap();
                assert_eq!(got.status, Status::Warn, "{:?}", got.error);
                let mut energy = job.clone();
                energy.task.prop = "energy".into();
                let old = execute(&ctx, &energy).unwrap();
                assert_eq!(got.energy, old.energy);
                assert_eq!(
                    got.x2c.as_ref().unwrap().hamiltonian_hash,
                    old.x2c.as_ref().unwrap().hamiltonian_hash
                );
                assert_eq!(got.x2c.as_ref().unwrap().ks, old.x2c.as_ref().unwrap().ks);
                assert!(old.gradient.is_none() && old.x2c.unwrap().gradient.is_none());
                assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
                let g = got.gradient.as_ref().unwrap();
                assert_eq!(g.method, "analytic");
                assert!(g.step.is_none());
                assert_eq!(
                    got.x2c
                        .as_ref()
                        .unwrap()
                        .gradient
                        .as_ref()
                        .unwrap()
                        .convention,
                    dft::gradient::CONVENTION
                );
                let mol = io::parse(
                    &job.mol.geom,
                    io::Format::classify(&job.mol.geom).unwrap(),
                    job.mol.charge,
                    job.mol.mult,
                )
                .unwrap();
                let basis = BasisSet::build("STO-3G", &mol).unwrap();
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
                let native = dft::gradient::run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    x2c::Settings {
                        convergence: 1e-11,
                        max_iterations: 256,
                        direct,
                        ..x2c::Settings::default()
                    },
                    if open {
                        Spin::Unrestricted
                    } else {
                        Spin::Restricted
                    },
                    Box::new(Pbe0),
                    GridSettings {
                        radial: 15,
                        angular_degree: 7,
                        prune: false,
                    },
                    &model,
                )
                .unwrap();
                assert_eq!(g.components, native.gradient.components);
                drop(native);
                assert_displaced_gradient(&ctx, &energy, g.components[1][2], open);
                let report = qemicore_common::report::markdown::render(&got).unwrap();
                assert!(
                    report.contains("XC basis/grid response")
                        && report.contains("does not bound the gradient")
                );
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

fn assert_displaced_gradient(ctx: &Ctx, energy: &JobSpec, expected: f64, open: bool) {
    for step in [1e-3, 5e-4] {
        let displaced = |sign| {
            let mut e = energy.clone();
            let z = if open { 1.0 } else { 0.7 }
                + sign * step / qemicore_common::units::BOHR_PER_ANGSTROM;
            e.mol.geom = format!(
                "{} 0.1 -0.2 -0.4\nH 0.3 0.1 {z}",
                if open { "Li" } else { "He" }
            );
            let r = execute(ctx, &e).unwrap();
            assert_eq!(r.status, Status::Warn, "{:?}", r.error);
            r.energy.total
        };
        assert!((expected - (displaced(1.) - displaced(-1.)) / (2. * step)).abs() < 5e-6);
    }
}

#[test]
fn ks_gradient_admission_cache_convention_and_full_audit_are_explicit() {
    for open in [false, true] {
        let job = request(open, true, false);
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        let p = plan(&job, u64::MAX).unwrap();
        let x = p.x2c.as_ref().unwrap();
        let extra =
            160 * (x.ks.as_ref().unwrap().max_points * x.original_functions) as u64 + (50 << 20);
        assert_eq!(
            p.memory.required_bytes - plan(&energy, u64::MAX).unwrap().memory.required_bytes,
            extra
        );
        let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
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
        let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        assert_eq!(
            execute_cached(&low, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let key = CacheKey::of(&job).unwrap();
        let mut stale = cold.clone();
        stale
            .x2c
            .as_mut()
            .unwrap()
            .gradient
            .as_mut()
            .unwrap()
            .convention = x2c::gradient::CONVENTION.into();
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.gradient, cold.gradient);
        let audited =
            execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
        assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Matched);
        let mut stale = cold.clone();
        let g = stale.gradient.as_mut().unwrap();
        g.components[0][0] += 0.01;
        g.net = [0.; 3];
        g.max_component = 0.;
        for c in &g.components {
            for (axis, x) in c.iter().enumerate() {
                g.net[axis] += x;
                g.max_component = g.max_component.max(x.abs());
            }
        }
        store.record(&key, &stale, None).unwrap();
        assert!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audit =
            execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
        assert_eq!(audit.cache_audit.unwrap().differing_fields, ["/gradient"]);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(low.memory().used(), 0);
    }
}

#[test]
fn ks_gradient_threads_and_mid_response_cancellation_are_self_contained() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::GradientComponent { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for open in [false, true] {
        let job = request(open, true, false);
        let mut expected = None;
        for threads in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &job).unwrap());
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let fields = (
                got.energy.total.to_bits(),
                serde_json::to_string(&got.gradient).unwrap(),
                serde_json::to_string(&got.x2c).unwrap(),
            );
            if let Some(p) = &expected {
                assert_eq!(p, &fields);
            } else {
                expected = Some(fields);
            }
        }
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(base)));
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Fail);
        assert_eq!(got.error.unwrap().code(), "CANCELLED");
        assert_eq!(got.run.id, plan(&job, u64::MAX).unwrap().run_id);
        assert!(got.gradient.is_none());
        assert!(got.x2c.as_ref().is_none_or(|x| x.gradient.is_none()));
        assert_eq!(ctx.memory().used(), 0);
    }
}
