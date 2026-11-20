use super::*;
use crate::thermo::rotor::{correspondence::paths as api, path};

mod guards;

fn path_settings() -> path::Settings {
    path::Settings {
        stationarity_tolerance: 1e-9,
        curvature_floor: 1e-9,
        relative_curvature_floor: 1e-10,
        hessian_tolerance: 1e-8,
    }
}

fn relaxed(torsion: [usize; 4]) -> api::Motion {
    api::Motion::Relaxed {
        torsion,
        settings: path_settings(),
    }
}

fn assess_paths(
    ctx: &Ctx,
    f: &Fixture,
    motions: &[api::Motion],
    q: &[Vec<f64>],
    w: &[f64],
    h: Option<&Matrix<f64>>,
    s: Settings,
) -> Result<api::Assessment> {
    let gradient = vec![[0.; 3]; f.mol.len()];
    api::run(
        ctx,
        &f.mol,
        &f.graph,
        motions,
        &f.masses,
        w,
        &modes(f, q),
        h.map(|hessian| api::Derivatives {
            gradient: &gradient,
            hessian,
        }),
        s,
    )
}

// Independent signed-dihedral value, with its Cartesian derivative obtained by
// two-step central differences rather than the native analytic Wilson row.
fn angle(m: &Molecule, indices: [usize; 4]) -> f64 {
    let p = indices.map(|i| {
        let r = m.atoms[i].position;
        [r.x, r.y, r.z]
    });
    let difference = |a: [f64; 3], b: [f64; 3]| std::array::from_fn::<_, 3, _>(|i| a[i] - b[i]);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let b = difference(p[2], p[1]);
    let n0 = cross(difference(p[1], p[0]), b);
    let n1 = cross(b, difference(p[3], p[2]));
    let sine = dot(&cross(n0, n1), &b) / dot(&b, &b).sqrt();
    sine.atan2(dot(&n0, &n1))
}

fn oracle_tangent(
    f: &Fixture,
    torsion: [usize; 4],
    q: &[Vec<f64>],
    w: &[f64],
    step: f64,
) -> Vec<[f64; 3]> {
    let mut row = vec![0.; 3 * f.mol.len()];
    for (i, value) in row.iter_mut().enumerate() {
        let mut displaced = [f.mol.clone(), f.mol.clone()];
        for (m, d) in displaced.iter_mut().zip([step, -step]) {
            let r = &mut m.atoms[i / 3].position;
            match i % 3 {
                0 => r.x += d,
                1 => r.y += d,
                _ => r.z += d,
            }
        }
        let delta = angle(&displaced[0], torsion) - angle(&displaced[1], torsion);
        *value = delta.sin().atan2(delta.cos()) / (2. * step);
    }
    let weighted: Vec<_> = row
        .iter()
        .enumerate()
        .map(|(i, c)| c / f.masses[i / 3].sqrt())
        .collect();
    let coefficients: Vec<_> = q
        .iter()
        .zip(w)
        .map(|(q, w)| dot(q, &weighted) / w.powi(2))
        .collect();
    let mut tangent: Vec<_> = (0..row.len())
        .map(|i| {
            q.iter()
                .zip(&coefficients)
                .map(|(q, c)| q[i] * c)
                .sum::<f64>()
                / f.masses[i / 3].sqrt()
        })
        .collect();
    let scale = dot(&row, &tangent);
    for t in &mut tangent {
        *t /= scale;
    }
    tangent
        .chunks_exact(3)
        .map(|v| [v[0], v[1], v[2]])
        .collect()
}

#[test]
fn relaxed_tangent_matches_independent_spectral_response_and_mass_metric() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
    let result = assess_paths(
        &ctx,
        &f,
        &[relaxed([0, 1, 2, 3])],
        &q,
        &w,
        Some(&h),
        settings(),
    )
    .unwrap();
    let (tangent, inertia) = result.sources[0].metric().unwrap();
    let api::Source::Relaxed(analysis) = &result.sources[0] else {
        panic!("relaxed source")
    };
    let phase = angle(&f.mol, [0, 1, 2, 3]) - analysis.angle.as_radians();
    assert!(phase.sin().atan2(phase.cos()).abs() < 1e-12);
    let candidate = &result.correspondence.as_ref().unwrap().candidates[0];
    for step in [1e-4, 5e-5] {
        let expected = oracle_tangent(&f, [0, 1, 2, 3], &q, &w, step);
        for (a, b) in expected.iter().flatten().zip(tangent.iter().flatten()) {
            assert!((a - b).abs() < 2e-6);
        }
        let norm: f64 = expected
            .iter()
            .zip(&f.masses)
            .map(|(v, m)| m * dot(v, v))
            .sum();
        assert!((norm * ELECTRON_MASSES_PER_U / inertia - 1.).abs() < 2e-6);
        for (mode, &overlap) in modes(&f, &q).iter().zip(&candidate.mode_overlaps) {
            let raw: f64 = expected
                .iter()
                .zip(&mode.displacements)
                .zip(&f.masses)
                .map(|((v, d), m)| m * dot(v, d))
                .sum();
            let expected = raw.powi(2) / (norm * mode.reduced_mass / ELECTRON_MASSES_PER_U);
            assert!((overlap - expected).abs() < 2e-6);
        }
    }
    let rigid = geometry::run(
        &ctx,
        &f.mol,
        &f.graph,
        [1, 2],
        &f.masses,
        Angle::radians(0.),
    )
    .unwrap();
    assert!((rigid.inertia_au / inertia - 1.).abs() > 1e-3);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn path_correspondence_has_frame_mass_phase_and_curvature_scale_covariance() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let motions = [relaxed([0, 1, 2, 3])];
    let original = assess_paths(&Ctx::new(), &f, &motions, &q, &w, Some(&h), settings()).unwrap();
    let baseline = &original.correspondence.as_ref().unwrap().candidates[0];
    for factor in [1e-4_f64, 1., 1e4] {
        let scaled = h.axpy(factor - 1., &h).unwrap();
        let waves: Vec<_> = w.iter().map(|v| v * factor.sqrt()).collect();
        let phased: Vec<_> = q.iter().map(|v| v.iter().map(|x| -x).collect()).collect();
        let result = assess_paths(
            &Ctx::new(),
            &f,
            &motions,
            &phased,
            &waves,
            Some(&scaled),
            settings(),
        )
        .unwrap();
        let c = &result.correspondence.as_ref().unwrap().candidates[0];
        for (&a, &b) in c.mode_overlaps.iter().zip(&baseline.mode_overlaps) {
            close(a, b);
        }
        close(c.inertia_au, baseline.inertia_au);
    }
    let heavier = Fixture {
        mol: f.mol.clone(),
        graph: f.graph.clone(),
        masses: f.masses.iter().map(|m| 4. * m).collect(),
    };
    let isotope = assess_paths(
        &Ctx::new(),
        &heavier,
        &motions,
        &q,
        &w.iter().map(|v| v / 2.).collect::<Vec<_>>(),
        Some(&h),
        settings(),
    )
    .unwrap();
    let candidate = &isotope.correspondence.as_ref().unwrap().candidates[0];
    close(candidate.inertia_au, 4. * baseline.inertia_au);
    for (&a, &b) in candidate.mode_overlaps.iter().zip(&baseline.mode_overlaps) {
        close(a, b);
    }
    let order = [1, 2, 0];
    let sign = [-1., 1., -1.];
    let mut rotated = Fixture {
        mol: f.mol.clone(),
        graph: f.graph.clone(),
        masses: f.masses.clone(),
    };
    for atom in &mut rotated.mol.atoms {
        let r = atom.position;
        atom.position = Point::bohr(-r.y + 20., r.z - 15., -r.x + 7.);
    }
    let mut rh = Matrix::zeros(h.rows(), h.cols());
    for i in 0..h.rows() {
        for j in 0..h.cols() {
            rh.set(
                i,
                j,
                sign[i % 3]
                    * sign[j % 3]
                    * h.get(3 * (i / 3) + order[i % 3], 3 * (j / 3) + order[j % 3]),
            );
        }
    }
    let rq: Vec<Vec<f64>> = q
        .iter()
        .map(|v| {
            (0..v.len())
                .map(|i| sign[i % 3] * v[3 * (i / 3) + order[i % 3]])
                .collect()
        })
        .collect();
    let result = assess_paths(
        &Ctx::new(),
        &rotated,
        &motions,
        &rq,
        &w,
        Some(&rh),
        settings(),
    )
    .unwrap();
    let c = &result.correspondence.as_ref().unwrap().candidates[0];
    close(c.inertia_au, baseline.inertia_au);
    for (&a, &b) in c.mode_overlaps.iter().zip(&baseline.mode_overlaps) {
        close(a, b);
    }
}

#[test]
fn mixed_path_evidence_is_identical_across_independent_workers() {
    let f = fixture(6);
    let q = pair_basis(&f);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let once = || {
        format!(
            "{:?}",
            assess_paths(
                &Ctx::new(),
                &f,
                &[api::Motion::Rigid([1, 2]), relaxed([2, 3, 4, 5])],
                &q,
                &w,
                Some(&h),
                settings()
            )
            .unwrap()
        )
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn middle_and_final_path_cancellation_release_the_complete_owner() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        iteration: Option<u64>,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("model_path_correspondence") && p.iteration == self.iteration {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let f = fixture(6);
    let q = pair_basis(&f);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    for iteration in [Some(1), Some(2), None] {
        let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            iteration,
        }));
        assert_eq!(
            assess_paths(
                &live,
                &f,
                &[api::Motion::Rigid([1, 2]), relaxed([2, 3, 4, 5])],
                &q,
                &w,
                Some(&h),
                settings()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn maximum_rigid_and_relaxed_domains_fit_the_complete_quote() {
    for atoms in [32, 128] {
        let f = fixture(atoms);
        let q = complete(&f, vec![]);
        let w = waves(&f);
        let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
        let result = if atoms == 32 {
            let h = hessian(&f, &q, &w);
            assess_paths(
                &ctx,
                &f,
                &[relaxed([28, 29, 30, 31])],
                &q,
                &w,
                Some(&h),
                settings(),
            )
            .unwrap()
        } else {
            let motions: Vec<_> = (1..=MAX_CANDIDATES)
                .map(|i| api::Motion::Rigid([i, i + 1]))
                .collect();
            let result = assess_paths(&ctx, &f, &motions, &q, &w, None, settings()).unwrap();
            assert_eq!(result.sources.len(), MAX_CANDIDATES);
            assert_eq!(
                result.correspondence.as_ref().unwrap().couplings.len(),
                MAX_CANDIDATES * (MAX_CANDIDATES - 1) / 2
            );
            result
        };
        assert!(result.correspondence.is_some());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_rigid_path_policy_preserves_every_legacy_comparison_bit() {
    let f = fixture(6);
    let axes = [[1, 2], [3, 4]];
    let q = pair_basis(&f);
    let w = waves(&f);
    let old = assess(&f, &axes, &q, &w, settings());
    let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
    let new = assess_paths(
        &ctx,
        &f,
        &axes.map(api::Motion::Rigid),
        &q,
        &w,
        None,
        settings(),
    )
    .unwrap();
    assert_eq!(new.correspondence.unwrap(), old);
    assert!(
        new.sources
            .iter()
            .all(|s| matches!(s, api::Source::Rigid { .. }))
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_sources_keep_all_pairwise_couplings_and_independent_ordering() {
    let f = fixture(6);
    let q = pair_basis(&f);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let inputs = [api::Motion::Rigid([1, 2]), relaxed([2, 3, 4, 5])];
    let run = |motions: &[api::Motion]| {
        assess_paths(&Ctx::new(), &f, motions, &q, &w, Some(&h), settings()).unwrap()
    };
    let a = run(&inputs);
    let b = run(&[inputs[1], inputs[0]]);
    let ca = a.correspondence.unwrap();
    let cb = b.correspondence.unwrap();
    assert_eq!(ca.candidates[0], cb.candidates[1]);
    assert_eq!(ca.candidates[1], cb.candidates[0]);
    assert_eq!(ca.couplings, cb.couplings);
    let (t0, i0) = a.sources[0].metric().unwrap();
    let (t1, i1) = a.sources[1].metric().unwrap();
    let product: f64 = t0
        .iter()
        .zip(t1)
        .zip(&f.masses)
        .map(|((a, b), m)| m * dot(a, b))
        .sum();
    close(
        ca.couplings[0].squared_overlap,
        product.powi(2) * ELECTRON_MASSES_PER_U.powi(2) / (i0 * i1),
    );
}

#[test]
fn negative_and_soft_paths_keep_all_analyses_without_fabricated_correspondence() {
    let f = fixture(6);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    for (scale, expected) in [
        (0., path::Status::Unresolved),
        (-1., path::Status::NegativeCurvature),
    ] {
        let h = h.axpy(scale - 1., &h).unwrap();
        let result = assess_paths(
            &Ctx::new(),
            &f,
            &[relaxed([0, 1, 2, 3]), relaxed([2, 3, 4, 5])],
            &q,
            &w,
            Some(&h),
            settings(),
        )
        .unwrap();
        assert!(result.correspondence.is_none());
        assert!(!result.all_assigned());
        assert_eq!(result.sources.len(), 2);
        for source in &result.sources {
            let api::Source::Relaxed(a) = source else {
                panic!("expected relaxed source")
            };
            assert_eq!(a.status, expected);
            assert!(a.metric.is_none());
            assert_eq!(a.curvatures.len(), 3 * f.mol.len() - 7);
        }
        assert_eq!(
            result.into_assigned().unwrap_err().code(),
            "TARGET_UNREACHABLE"
        );
    }
}

#[test]
fn complete_basis_and_mode_ambiguity_gates_are_not_replaced_by_path_success() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let inputs = [relaxed([0, 1, 2, 3])];
    let result = assess_paths(
        &Ctx::new(),
        &f,
        &inputs,
        &q,
        &vec![100.; w.len()],
        Some(&h),
        settings(),
    )
    .unwrap();
    let c = &result.correspondence.as_ref().unwrap().candidates[0];
    assert!(c.reasons.contains(&Reason::Degenerate));
    assert!(!result.all_assigned());
    assert!(result.sources[0].metric().is_some());
    let mut broken = q.clone();
    broken[1] = broken[0].clone();
    assert!(assess_paths(&Ctx::new(), &f, &inputs, &broken, &w, Some(&h), settings()).is_err());
    let result = assess_paths(
        &Ctx::new(),
        &f,
        &inputs,
        &q,
        &vec![-100.; w.len()],
        Some(&h),
        settings(),
    )
    .unwrap();
    assert!(
        result.correspondence.unwrap().candidates[0]
            .reasons
            .contains(&Reason::Nonpositive)
    );
}

#[test]
fn source_domains_resource_admission_and_cancellation_do_not_return_partial_evidence() {
    let f = fixture(4);
    let q = complete(&f, vec![]);
    let w = waves(&f);
    let h = hessian(&f, &q, &w);
    let inputs = [relaxed([0, 1, 2, 3])];
    for (motions, derivatives) in [
        (vec![], Some(&h)),
        (inputs.to_vec(), None),
        (vec![api::Motion::Rigid([1, 2])], Some(&h)),
        (vec![relaxed([0, 1, 2, 0])], Some(&h)),
        (vec![relaxed([0, 1, 2, 4])], Some(&h)),
        (vec![relaxed([3, 1, 2, 0])], Some(&h)),
        (vec![inputs[0], api::Motion::Rigid([2, 1])], Some(&h)),
    ] {
        assert!(assess_paths(&Ctx::new(), &f, &motions, &q, &w, derivatives, settings()).is_err());
    }
    let short = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES - 1);
    assert_eq!(
        assess_paths(&short, &f, &inputs, &q, &w, Some(&h), settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new().with_memory_limit(api::WORKSPACE_BYTES);
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        assess_paths(&ctx, &f, &inputs, &q, &w, Some(&h), settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    ctx.cancel_token().cancel();
    assert_eq!(
        assess_paths(&ctx, &f, &inputs, &q, &w, Some(&h), settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
