use super::*;
use crate::{project::RigidModes, vibrations};
use qemicore_common::units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE};
use qemicore_mol::{Atom, Point, topology::Bond};
use qemicore_tensor::dense::Matrix;

mod paths;

struct Fixture {
    mol: Molecule,
    graph: Topology,
    masses: Vec<f64>,
}

fn fixture(atoms: usize) -> Fixture {
    let mol = Molecule::new(
        (0..atoms)
            .map(|i| {
                let t = i as f64;
                Atom::new(
                    "H",
                    Point::bohr(0.7 * t, (0.71 * t).sin(), (0.43 * t).cos()),
                )
                .unwrap()
            })
            .collect(),
        0,
        1,
    )
    .unwrap();
    let bonds: Vec<_> = (1..atoms)
        .map(|i| Bond {
            atoms: [i - 1, i],
            order: 1,
        })
        .collect();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    Fixture {
        mol,
        graph,
        masses: (0..atoms).map(|i| 1. + (i % 5) as f64).collect(),
    }
}

fn settings() -> Settings {
    Settings {
        degeneracy_tolerance_cm1: 0.01,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.9,
    }
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= n;
    }
    v
}

fn tangent(f: &Fixture, axis: [usize; 2]) -> Vec<f64> {
    let g = geometry::run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        axis,
        &f.masses,
        Angle::radians(0.),
    )
    .unwrap();
    unit(
        g.tangent
            .iter()
            .zip(&f.masses)
            .flat_map(|(d, m)| d.map(|x| x * m.sqrt()))
            .collect(),
    )
}

fn complete(f: &Fixture, seeds: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let rigid = RigidModes::mass_weighted(&f.mol, &f.masses);
    let n = 3 * f.mol.len();
    let mut q: Vec<Vec<f64>> = Vec::new();
    let cardinal = (0..n).map(|i| {
        let mut v = vec![0.; n];
        v[i] = 1.;
        v
    });
    for mut v in seeds.into_iter().chain(cardinal) {
        for _ in 0..2 {
            rigid.purge(&mut v);
            for previous in &q {
                let overlap: f64 = previous.iter().zip(&v).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(previous) {
                    *x -= overlap * y;
                }
            }
        }
        if v.iter().map(|x| x * x).sum::<f64>() > 1e-18 {
            q.push(unit(v));
        }
        if q.len() == n - 6 {
            break;
        }
    }
    assert_eq!(q.len(), n - 6);
    q
}

fn modes(f: &Fixture, q: &[Vec<f64>]) -> Vec<NormalMode> {
    q.iter()
        .map(|v| {
            let d = unit(
                v.iter()
                    .enumerate()
                    .map(|(i, x)| x / f.masses[i / 3].sqrt())
                    .collect(),
            );
            NormalMode {
                reduced_mass: d
                    .iter()
                    .enumerate()
                    .map(|(i, x)| f.masses[i / 3] * x * x)
                    .sum::<f64>()
                    * ELECTRON_MASSES_PER_U,
                displacements: d.chunks_exact(3).map(|d| [d[0], d[1], d[2]]).collect(),
            }
        })
        .collect()
}

fn waves(f: &Fixture) -> Vec<f64> {
    (1..=3 * f.mol.len() - 6).map(|i| 100. * i as f64).collect()
}

fn assess(
    f: &Fixture,
    axes: &[[usize; 2]],
    q: &[Vec<f64>],
    waves: &[f64],
    s: Settings,
) -> Correspondence {
    run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        axes,
        &f.masses,
        waves,
        &modes(f, q),
        s,
    )
    .unwrap()
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-10 * a.abs().max(b.abs()).max(1.),
        "{a} vs {b}"
    );
}

fn hessian(f: &Fixture, q: &[Vec<f64>], waves: &[f64]) -> Matrix<f64> {
    let n = 3 * f.mol.len();
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let value = q
                .iter()
                .zip(waves)
                .map(|(q, w)| q[i] * q[j] * (w / WAVENUMBERS_PER_HARTREE).powi(2))
                .sum::<f64>()
                * (f.masses[i / 3] * f.masses[j / 3]).sqrt()
                * ELECTRON_MASSES_PER_U;
            h.set(i, j, value);
            h.set(j, i, value);
        }
    }
    h
}

#[test]
fn native_harmonic_modes_and_independent_mass_metric_recover_the_local_tangent() {
    let f = fixture(4);
    let q = complete(&f, vec![tangent(&f, [1, 2])]);
    let vibrations =
        vibrations::run_with_masses(&Ctx::new(), &f.mol, &hessian(&f, &q, &waves(&f)), &f.masses)
            .unwrap();
    let result = run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        &[[1, 2]],
        &f.masses,
        &vibrations.wavenumbers,
        &vibrations.normal_modes,
        settings(),
    )
    .unwrap();
    assert!(result.all_assigned());
    assert_eq!(result.candidates[0].mode, Some(0));
    let g = geometry::run(
        &Ctx::new(),
        &f.mol,
        &f.graph,
        [1, 2],
        &f.masses,
        Angle::radians(0.),
    )
    .unwrap();
    let tangent_norm: f64 = g
        .tangent
        .iter()
        .zip(&f.masses)
        .map(|(v, m)| m * v.iter().map(|x| x * x).sum::<f64>())
        .sum();
    for (m, observed) in vibrations
        .normal_modes
        .iter()
        .zip(&result.candidates[0].mode_overlaps)
    {
        let overlap: f64 = g
            .tangent
            .iter()
            .zip(&m.displacements)
            .zip(&f.masses)
            .map(|((a, b), mass)| mass * a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
            .sum();
        close(
            *observed,
            overlap * overlap / (tangent_norm * m.reduced_mass / ELECTRON_MASSES_PER_U),
        );
    }
    close(result.candidates[0].captured_fraction, 1.);
    close(
        result.candidates[0].inertia_au,
        tangent_norm * ELECTRON_MASSES_PER_U,
    );
}

#[test]
fn native_harmonic_vectors_and_correspondence_survive_uniform_curvature_scaling() {
    // Exercise both native Jacobi (12 rows) and QL (36 rows) without changing
    // the geometry, mass metric, basis guard or matching thresholds.
    for atoms in [4, 12] {
        let f = fixture(atoms);
        let q = complete(&f, vec![tangent(&f, [1, 2])]);
        let original_waves = waves(&f);
        let original_hessian = hessian(&f, &q, &original_waves);
        for scale in [1e-100_f64, 1e-8, 1., 1e8, 1e100] {
            let mut h = original_hessian.clone();
            for i in 0..h.rows() {
                for j in 0..h.cols() {
                    h.set(i, j, h.get(i, j) * scale);
                }
            }
            let v = vibrations::run_with_masses(&Ctx::new(), &f.mol, &h, &f.masses).unwrap();
            assert_eq!(v.wavenumbers.len(), original_waves.len());
            for (actual, expected) in v.wavenumbers.iter().zip(&original_waves) {
                assert!((actual / (expected * scale.sqrt()) - 1.).abs() < 2e-10);
            }
            let r = run(
                &Ctx::new(),
                &f.mol,
                &f.graph,
                &[[1, 2]],
                &f.masses,
                &v.wavenumbers,
                &v.normal_modes,
                Settings {
                    degeneracy_tolerance_cm1: settings().degeneracy_tolerance_cm1 * scale.sqrt(),
                    ..settings()
                },
            )
            .unwrap();
            assert_eq!(r.candidates[0].mode, Some(0));
            close(r.candidates[0].mode_overlaps[0], 1.);
            close(r.candidates[0].captured_fraction, 1.);
        }
    }
}

fn mix(q: &mut [Vec<f64>], angle: f64) {
    let a = q[0].clone();
    let b = q[1].clone();
    let (s, c) = angle.sin_cos();
    for i in 0..a.len() {
        q[0][i] = c * a[i] + s * b[i];
        q[1][i] = -s * a[i] + c * b[i];
    }
}

#[test]
fn degenerate_groups_are_gauge_invariant_and_transitive_not_individual_assignments() {
    let f = fixture(4);
    let base = complete(&f, vec![tangent(&f, [1, 2])]);
    let mut w = waves(&f);
    w[..3].copy_from_slice(&[100., 100.009, 100.018]);
    for angle in [0., 0.3, 0.7, 1.5] {
        let mut q = base.clone();
        mix(&mut q, angle);
        let r = assess(&f, &[[1, 2]], &q, &w, settings());
        assert_eq!(r.groups[0], Group { start: 0, end: 3 });
        assert_eq!(r.candidates[0].reasons, [Reason::Degenerate]);
        assert_eq!(r.candidates[0].mode, None);
        close(r.candidates[0].group_overlaps[0], 1.);
        close(r.candidates[0].mode_overlaps[0], angle.cos().powi(2));
    }
}

#[test]
fn weak_competing_and_nonpositive_winners_are_not_replaced_by_second_choices() {
    let f = fixture(4);
    let mut q = complete(&f, vec![tangent(&f, [1, 2])]);
    mix(&mut q, std::f64::consts::FRAC_PI_4);
    let r = assess(&f, &[[1, 2]], &q, &waves(&f), settings());
    assert_eq!(
        r.candidates[0].reasons,
        [Reason::WeakSupport, Reason::AmbiguousMargin]
    );
    assert!(!r.all_assigned());
    let q = complete(&f, vec![tangent(&f, [1, 2])]);
    for first in [-100., 0.] {
        let mut w = waves(&f);
        w[0] = first;
        let r = assess(&f, &[[1, 2]], &q, &w, settings());
        assert_eq!(r.candidates[0].winning_group, 0);
        assert_eq!(r.candidates[0].reasons, [Reason::Nonpositive]);
        assert_eq!(r.candidates[0].mode, None);
    }
}

fn pair_basis(f: &Fixture) -> Vec<Vec<f64>> {
    let a = tangent(f, [1, 2]);
    let mut b = tangent(f, [3, 4]);
    let overlap: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    assert!(overlap.abs() > 1e-3 && overlap.abs() < 0.99);
    if overlap < 0. {
        for x in &mut b {
            *x = -*x;
        }
    }
    complete(
        f,
        vec![
            unit(a.iter().zip(&b).map(|(x, y)| x + y).collect()),
            unit(a.iter().zip(&b).map(|(x, y)| x - y).collect()),
        ],
    )
}

#[test]
fn collisions_and_coupling_are_independent_symmetric_global_refusals() {
    let f = fixture(6);
    let mut q = pair_basis(&f);
    let s = Settings {
        minimum_support: 0.1,
        minimum_margin: 1e-6,
        maximum_coupling: 0.999,
        ..settings()
    };
    let collision = assess(&f, &[[1, 2], [3, 4]], &q, &waves(&f), s);
    for c in &collision.candidates {
        assert_eq!(c.reasons, [Reason::ModeCollision]);
        assert!(c.mode.is_none());
    }
    mix(&mut q, std::f64::consts::FRAC_PI_4);
    let accepted = assess(&f, &[[1, 2], [3, 4]], &q, &waves(&f), s);
    assert!(accepted.all_assigned());
    assert_ne!(accepted.candidates[0].mode, accepted.candidates[1].mode);
    let gate = 0.5 * accepted.couplings[0].squared_overlap;
    let refused = assess(
        &f,
        &[[1, 2], [3, 4]],
        &q,
        &waves(&f),
        Settings {
            maximum_coupling: gate,
            ..s
        },
    );
    for c in &refused.candidates {
        assert_eq!(c.reasons, [Reason::CoupledCandidates]);
        assert!(c.mode.is_none());
    }
    let reversed = assess(&f, &[[3, 4], [1, 2]], &q, &waves(&f), s);
    assert_eq!(reversed.candidates[1], accepted.candidates[0]);
    assert_eq!(reversed.candidates[0], accepted.candidates[1]);
    assert_eq!(
        reversed.couplings[0].squared_overlap.to_bits(),
        accepted.couplings[0].squared_overlap.to_bits()
    );
}

#[test]
fn phase_axis_frame_and_uniform_mass_covariance_preserve_correspondence() {
    let f = fixture(4);
    let q = complete(&f, vec![tangent(&f, [1, 2])]);
    let original = assess(&f, &[[1, 2]], &q, &waves(&f), settings());
    let flipped: Vec<_> = q.iter().map(|q| q.iter().map(|x| -x).collect()).collect();
    assert_eq!(
        original,
        assess(&f, &[[1, 2]], &flipped, &waves(&f), settings())
    );
    let reversed = assess(&f, &[[2, 1]], &q, &waves(&f), settings());
    close(
        reversed.candidates[0].inertia_au,
        original.candidates[0].inertia_au,
    );
    close(reversed.candidates[0].mode_overlaps[0], 1.);
    for factor in [1e-100, 1e-6, 0.01, 7., 1e5, 1e100] {
        let mut transformed = modes(&f, &q);
        let mut moved = f.mol.clone();
        let (s, c) = 0.713_f64.sin_cos();
        for atom in &mut moved.atoms {
            let p = atom.position;
            atom.position = Point::bohr(c * p.x - s * p.y + 4., s * p.x + c * p.y - 2., p.z + 1.);
        }
        for mode in &mut transformed {
            mode.reduced_mass *= factor;
            for d in &mut mode.displacements {
                let [x, y, z] = *d;
                *d = [c * x - s * y, s * x + c * y, z];
            }
        }
        let masses: Vec<_> = f.masses.iter().map(|m| m * factor).collect();
        let result = run(
            &Ctx::new(),
            &moved,
            &f.graph,
            &[[1, 2]],
            &masses,
            &waves(&f),
            &transformed,
            settings(),
        );
        if !(1e-6..=1e6).contains(&factor) {
            assert_eq!(result.unwrap_err().code(), "INVALID_INPUT");
            continue;
        }
        let r = result.unwrap();
        assert_eq!(r.candidates[0].mode, Some(0));
        close(
            r.candidates[0].inertia_au / factor,
            original.candidates[0].inertia_au,
        );
        for (a, b) in r.candidates[0]
            .mode_overlaps
            .iter()
            .zip(&original.candidates[0].mode_overlaps)
        {
            close(*a, *b);
        }
    }
}

#[test]
fn complete_mode_basis_mass_provenance_and_order_are_validated() {
    let f = fixture(4);
    let q = complete(&f, vec![tangent(&f, [1, 2])]);
    let good = modes(&f, &q);
    for case in 0..9 {
        let mut bad = good.clone();
        let mut w = waves(&f);
        match case {
            0 => {
                bad.pop();
            }
            1 => bad[1] = bad[0].clone(),
            2 => bad[0].reduced_mass *= 2.,
            3 => bad[0].displacements[0][0] = f64::NAN,
            4 => {
                for d in &mut bad[0].displacements {
                    for x in d {
                        *x *= 2.;
                    }
                }
            }
            5 => w.swap(0, 1),
            6 => w[0] = f64::INFINITY,
            7 => {
                bad[0].displacements.pop();
            }
            _ => {
                let translation = unit(f.masses.iter().flat_map(|m| [m.sqrt(), 0., 0.]).collect());
                bad[0] = modes(&f, &[translation])[0].clone();
            }
        }
        let ctx = Ctx::new();
        assert_eq!(
            run(
                &ctx,
                &f.mol,
                &f.graph,
                &[[1, 2]],
                &f.masses,
                &w,
                &bad,
                settings()
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT",
            "case {case}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_axes_controls_and_native_geometry_release_the_whole_peak() {
    let f = fixture(4);
    let q = complete(&f, vec![tangent(&f, [1, 2])]);
    let modes = modes(&f, &q);
    let waves = waves(&f);
    for axes in [
        vec![],
        vec![[1, 2], [2, 1]],
        vec![[0, 1]],
        vec![[0, 3]],
        vec![[0, 8]],
        vec![[1, 2]; 65],
    ] {
        let ctx = Ctx::new();
        assert!(
            run(
                &ctx,
                &f.mol,
                &f.graph,
                &axes,
                &f.masses,
                &waves,
                &modes,
                settings()
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for case in 0..8 {
        let mut s = settings();
        match case {
            0 => s.minimum_support = 0.,
            1 => s.minimum_support = 1.1,
            2 => s.minimum_margin = 0.,
            3 => s.minimum_margin = f64::NAN,
            4 => s.maximum_coupling = -0.1,
            5 => s.maximum_coupling = 1.,
            6 => s.degeneracy_tolerance_cm1 = -1.,
            _ => s.degeneracy_tolerance_cm1 = f64::INFINITY,
        }
        assert!(
            run(
                &Ctx::new(),
                &f.mol,
                &f.graph,
                &[[1, 2]],
                &f.masses,
                &waves,
                &modes,
                s
            )
            .is_err()
        );
    }
    let mut bonds = f.graph.bonds().to_vec();
    bonds.push(Bond {
        atoms: [0, 3],
        order: 1,
    });
    let ring = Topology::new(&f.mol, &bonds, &[], &[]).unwrap();
    assert!(
        run(
            &Ctx::new(),
            &f.mol,
            &ring,
            &[[1, 2]],
            &f.masses,
            &waves,
            &modes,
            settings()
        )
        .is_err()
    );
}

#[test]
fn exact_short_and_occupied_admission_and_entry_middle_final_cancellation() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        iteration: Option<u64>,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("rotor_correspondence") && p.iteration == self.iteration {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let f = fixture(6);
    let q = pair_basis(&f);
    let modes = modes(&f, &q);
    let waves = waves(&f);
    let call = |ctx: &Ctx| {
        run(
            ctx,
            &f.mol,
            &f.graph,
            &[[1, 2], [3, 4]],
            &f.masses,
            &waves,
            &modes,
            settings(),
        )
    };
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    call(&exact).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(call(&short).unwrap_err().code(), "MEM_EXCEEDED");
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(call(&exact).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(exact.memory().used(), 1 << 20);
    drop(held);
    for iteration in [Some(1), Some(2), None] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            iteration,
        }));
        assert_eq!(call(&live).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(call(&ctx).unwrap_err().code(), "CANCELLED");
    }
}

#[test]
fn maximum_atoms_candidates_and_complete_groups_fit_the_published_peak() {
    let f = fixture(128);
    let q = complete(&f, vec![]);
    let axes: Vec<_> = (1..=MAX_CANDIDATES).map(|i| [i, i + 1]).collect();
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let result = run(
        &ctx,
        &f.mol,
        &f.graph,
        &axes,
        &f.masses,
        &vec![100.; q.len()],
        &modes(&f, &q),
        settings(),
    )
    .unwrap();
    assert_eq!(result.candidates.len(), MAX_CANDIDATES);
    assert_eq!(
        result.couplings.len(),
        MAX_CANDIDATES * (MAX_CANDIDATES - 1) / 2
    );
    assert_eq!(result.groups, [Group { start: 0, end: 378 }]);
    assert!(
        result
            .candidates
            .iter()
            .all(|c| c.mode.is_none() && c.reasons.contains(&Reason::Degenerate))
    );
    for c in &result.candidates {
        close(c.captured_fraction, 1.);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_evidence_is_identical_across_independent_workers() {
    let f = fixture(6);
    let q = pair_basis(&f);
    let waves = waves(&f);
    let once = || assess(&f, &[[1, 2], [3, 4]], &q, &waves, settings());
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
