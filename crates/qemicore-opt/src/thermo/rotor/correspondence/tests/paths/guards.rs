use super::*;

#[test]
fn relaxed_sources_do_not_bypass_single_bridge_and_connected_graph_guards() {
    let mut f = fixture(6);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let bonds = f.graph.bonds().to_vec();
    for kind in 0..3 {
        let mut altered = bonds.clone();
        match kind {
            0 => altered.push(Bond {
                atoms: [0, 3],
                order: 1,
            }),
            1 => altered[1].order = 2,
            _ => {
                altered.pop();
            }
        }
        f.graph = Topology::new(&f.mol, &altered, &[], &[]).unwrap();
        let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
        assert!(
            assess_paths(
                &ctx,
                &f,
                &[relaxed([0, 1, 2, 3])],
                &q,
                &w,
                Some(&h),
                settings(),
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn resolved_paths_adopt_only_positive_singletons_and_keep_global_refusals() {
    let f = fixture(6);
    let first = tangent(&f, [1, 2]);
    let second = tangent(&f, [3, 4]);
    let shared = unit(first.iter().zip(&second).map(|(a, b)| a + b).collect());
    let q = complete(&f, vec![shared]);
    let mut w = waves(&f);
    w[0] = 1.;
    let h = hessian(&f, &q, &w);
    let inputs = [relaxed([0, 1, 2, 3]), relaxed([2, 3, 4, 5])];
    for input in inputs {
        let result = assess_paths(&Ctx::new(), &f, &[input], &q, &w, Some(&h), settings())
            .unwrap()
            .into_assigned()
            .unwrap();
        assert_eq!(result.correspondence.unwrap().candidates[0].mode, Some(0));
    }
    let result = assess_paths(&Ctx::new(), &f, &inputs, &q, &w, Some(&h), settings()).unwrap();
    let correspondence = result.correspondence.as_ref().unwrap();
    for candidate in &correspondence.candidates {
        assert!(candidate.reasons.contains(&Reason::ModeCollision));
        assert!(candidate.reasons.contains(&Reason::CoupledCandidates));
        assert_eq!(candidate.mode, None);
    }
    assert_eq!(
        result.into_assigned().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );

    // A successful path analysis does not waive even an explicit strict gate.
    let result = assess_paths(
        &Ctx::new(),
        &f,
        &inputs[..1],
        &q,
        &w,
        Some(&h),
        Settings {
            minimum_support: 1.,
            minimum_margin: 1.,
            ..settings()
        },
    )
    .unwrap();
    let c = &result.correspondence.as_ref().unwrap().candidates[0];
    assert!(c.reasons.contains(&Reason::WeakSupport));
    assert!(c.reasons.contains(&Reason::AmbiguousMargin));
    assert!(result.sources[0].metric().is_some());
    assert!(!result.all_assigned());
}

#[test]
fn changed_single_isotope_uses_fresh_modes_and_independent_response() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let h = hessian(&f, &q, &waves(&f));
    let mut inertias = Vec::new();
    for factor in [1., 2.] {
        let mut masses = f.masses.clone();
        masses[3] *= factor;
        let f = Fixture {
            mol: f.mol.clone(),
            graph: f.graph.clone(),
            masses,
        };
        let v = vibrations::run_with_masses(&Ctx::new(), &f.mol, &h, &f.masses).unwrap();
        let result = api::run(
            &Ctx::new(),
            &f.mol,
            &f.graph,
            &[relaxed([0, 1, 2, 3])],
            &f.masses,
            &v.wavenumbers,
            &v.normal_modes,
            Some(api::Derivatives {
                gradient: &[[0.; 3]; 4],
                hessian: &h,
            }),
            settings(),
        )
        .unwrap();
        let q: Vec<_> = v
            .normal_modes
            .iter()
            .map(|mode| {
                unit(
                    mode.displacements
                        .iter()
                        .zip(&f.masses)
                        .flat_map(|(d, m)| d.map(|x| x * m.sqrt()))
                        .collect(),
                )
            })
            .collect();
        let (tangent, inertia) = result.sources[0].metric().unwrap();
        inertias.push(inertia);
        let candidate = &result.correspondence.unwrap().candidates[0];
        for step in [1e-4, 5e-5] {
            let expected = oracle_tangent(&f, [0, 1, 2, 3], &q, &v.wavenumbers, step);
            for (a, b) in expected.iter().flatten().zip(tangent.iter().flatten()) {
                assert!((a - b).abs() < 2e-6);
            }
            let norm: f64 = expected
                .iter()
                .zip(&f.masses)
                .map(|(t, m)| m * dot(t, t))
                .sum();
            assert!((norm * ELECTRON_MASSES_PER_U / inertia - 1.).abs() < 2e-6);
            for (mode, overlap) in v.normal_modes.iter().zip(&candidate.mode_overlaps) {
                let product: f64 = expected
                    .iter()
                    .zip(&mode.displacements)
                    .zip(&f.masses)
                    .map(|((t, d), m)| m * dot(t, d))
                    .sum();
                let expected = product.powi(2) * ELECTRON_MASSES_PER_U / (norm * mode.reduced_mass);
                assert!((overlap - expected).abs() < 2e-6);
            }
        }
    }
    assert!((inertias[1] / inertias[0] - 1.).abs() > 1e-3);
}

#[test]
fn malformed_derivatives_and_nonstationary_sources_release_the_full_owner() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let mut nonfinite = h.clone();
    nonfinite.set(0, 0, f64::NAN);
    let mut external = h.clone();
    external.set(0, 0, 10.);
    let mut bad_gradient = vec![[0.; 3]; 4];
    bad_gradient[0][1] = f64::INFINITY;
    for (gradient, hessian) in [
        (vec![[0.; 3]; 3], h.clone()),
        (vec![[0.; 3]; 4], Matrix::zeros(11, 12)),
        (vec![[0.; 3]; 4], nonfinite),
        (vec![[0.; 3]; 4], external),
        (bad_gradient, h.clone()),
        (vec![[1.; 3]; 4], h.clone()),
    ] {
        let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
        assert!(
            api::run(
                &ctx,
                &f.mol,
                &f.graph,
                &[relaxed([0, 1, 2, 3])],
                &f.masses,
                &w,
                &modes(&f, &q),
                Some(api::Derivatives {
                    gradient: &gradient,
                    hessian: &hessian
                }),
                settings(),
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn every_path_control_is_validated_before_processing_an_earlier_candidate() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(AtomicUsize);
    impl ProgressSink for Count {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("model_path_correspondence") {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    let f = fixture(6);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    for field in 0..4 {
        for invalid in [0., -1., f64::NAN, f64::INFINITY] {
            let mut controls = path_settings();
            match field {
                0 => controls.stationarity_tolerance = invalid,
                1 => controls.curvature_floor = invalid,
                2 => controls.relative_curvature_floor = invalid,
                _ => controls.hessian_tolerance = invalid,
            }
            let count = Arc::new(Count(AtomicUsize::new(0)));
            let ctx = Ctx::new()
                .with_memory_limit(api::WORKSPACE_BYTES)
                .with_progress(count.clone());
            assert!(
                assess_paths(
                    &ctx,
                    &f,
                    &[
                        api::Motion::Rigid([1, 2]),
                        api::Motion::Relaxed {
                            torsion: [2, 3, 4, 5],
                            settings: controls
                        }
                    ],
                    &q,
                    &w,
                    Some(&h),
                    settings(),
                )
                .is_err()
            );
            assert_eq!(count.0.load(Ordering::SeqCst), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
