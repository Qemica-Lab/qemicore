use super::*;
use crate::{
    internal::{BackTransformSettings, LINEARIZATION_BYTES, optimizer},
    rfo,
};
use qemicore_mol::{Atom, Point};
use std::cell::Cell;

// Fixed before comparisons: Wilson differences 2e-7 at two steps; physical
// gradient recovery 2e-8; back-transform residual 2e-9; model energy 1e-12.
fn molecule(points: &[[f64; 3]]) -> Molecule {
    Molecule::new(
        points
            .iter()
            .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        if points.len().is_multiple_of(2) { 1 } else { 2 },
    )
    .unwrap()
}
fn triatomic(bent: bool) -> Molecule {
    molecule(&[
        [if bent { 0.04 } else { 0. }, 0., -1.6],
        [0.; 3],
        [0., if bent { 0.03 } else { 0. }, 2.],
    ])
}
fn chain(n: usize) -> Vec<[usize; 2]> {
    (1..n).map(|i| [i - 1, i]).collect()
}
fn make(ctx: &Ctx, mol: &Molecule) -> Coordinates {
    Coordinates::from_bonds_with_linear_bends(ctx, mol, &chain(mol.len())).unwrap()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}; tolerance {tol}");
}
fn tight() -> rfo::Settings {
    rfo::Settings {
        max_force: 1e-8,
        rms_force: 1e-8,
        max_displacement: 1e-7,
        rms_displacement: 1e-7,
        max_cycles: 200,
        ..rfo::Settings::default()
    }
}

#[test]
fn graph_frames_are_canonical_fixed_and_do_not_change_the_default_builder() {
    let ctx = Ctx::new();
    let mol = triatomic(false);
    assert!(Coordinates::from_bonds(&ctx, &mol, &chain(3)).is_err());
    let c = make(&ctx, &mol);
    let other =
        Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[2, 1], [1, 0], [0, 1]]).unwrap();
    assert_eq!(c.primitives(), other.primitives());
    assert_eq!(c.primitives().len(), 7);
    assert_eq!(
        c.primitives()
            .iter()
            .filter(|p| matches!(p, Primitive::Direction { .. }))
            .count(),
        3
    );
    assert_eq!(
        c.primitives()
            .iter()
            .filter(|p| matches!(p, Primitive::AxialBend { .. }))
            .count(),
        2
    );
    for (mol, physical, gauge) in [(mol, 4, 2), (triatomic(true), 3, 3)] {
        let frame = c.linearize(&ctx, &mol).unwrap();
        assert_eq!(
            (
                frame.rank(),
                frame.non_rigid_degrees(),
                frame.rotational_gauge(),
                frame.missing_degrees()
            ),
            (6, physical, gauge, 0)
        );
    }
    let nonlinear = molecule(&[[0., 0., 0.], [1.4, 0., 0.], [1.9, 1.3, 0.]]);
    let ordinary = Coordinates::from_bonds(&ctx, &nonlinear, &chain(3)).unwrap();
    let linear_enabled = make(&ctx, &nonlinear);
    assert!(!linear_enabled.is_frame_aware());
    assert_eq!(ordinary.primitives(), linear_enabled.primitives());
    assert_eq!(
        ordinary.values(&ctx, &nonlinear).unwrap(),
        linear_enabled.values(&ctx, &nonlinear).unwrap()
    );
}

#[test]
fn molecular_reference_rows_are_rigid_invariant_and_cover_a_local_linear_angle() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., -1.5], [0.; 3], [0., 0., 1.6], [0.9, 0.2, 2.2]]);
    let c = make(&ctx, &mol);
    assert!(c.primitives().iter().any(|p| matches!(
        p,
        Primitive::ReferencedBend {
            atoms: [0, 1, 2, 3],
            ..
        }
    )));
    assert!(!c.primitives().iter().any(|p| matches!(
        p,
        Primitive::Direction { .. } | Primitive::AxialBend { .. } | Primitive::Dihedral(_)
    )));
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        let p = atom.position;
        atom.position = Point::bohr(-p.y + 2., p.z - 7., -p.x + 3.);
    }
    let original = c.values(&ctx, &mol).unwrap();
    let rotated = c.values(&ctx, &moved).unwrap();
    for (&a, &b) in original.iter().zip(&rotated) {
        close(a, b, 1e-10);
    }
    for mol in [mol, moved] {
        let f = c.linearize(&ctx, &mol).unwrap();
        assert_eq!(
            (
                f.rank(),
                f.non_rigid_degrees(),
                f.rotational_gauge(),
                f.missing_degrees()
            ),
            (6, 6, 0, 0)
        );
    }
}

#[test]
fn framed_rows_match_two_step_differences_and_recover_physical_gradients() {
    let ctx = Ctx::new();
    for mol in [
        triatomic(false),
        triatomic(true),
        molecule(&[[0., 0., -1.5], [0.; 3], [0., 0., 1.6], [0.9, 0.2, 2.2]]),
    ] {
        let c = make(&ctx, &mol);
        let f = c.linearize(&ctx, &mol).unwrap();
        for h in [1e-4, 5e-5] {
            for j in 0..3 * mol.len() {
                let mut dx = vec![0.; 3 * mol.len()];
                dx[j] = h;
                let plus = c.values(&ctx, &rfo::displace(&mol, &dx).unwrap()).unwrap();
                dx[j] = -h;
                let minus = c.values(&ctx, &rfo::displace(&mol, &dx).unwrap()).unwrap();
                for (i, p) in c.primitives().iter().enumerate() {
                    close(
                        f.wilson().get(i, j),
                        p.difference(plus[i], minus[i]) / (2. * h),
                        2e-7,
                    );
                }
            }
        }
        let mut gx: Vec<_> = (0..3 * mol.len())
            .map(|i| (i as f64 * 0.73).sin())
            .collect();
        crate::project::RigidModes::of(&mol).purge(&mut gx);
        let internal = f.internal_gradient(&gx).unwrap();
        let restored = f.cartesian_gradient(&internal).unwrap();
        for (&a, &b) in gx.iter().zip(&restored) {
            close(a, b, 2e-8);
        }
    }
}

#[test]
fn raw_rank_cannot_hide_a_missing_physical_bend() {
    let ctx = Ctx::new();
    let mol = triatomic(true);
    let c = Coordinates::new(
        &ctx,
        &mol,
        vec![
            Primitive::Bond([0, 1]),
            Primitive::Bond([1, 2]),
            Primitive::Direction {
                atoms: [0, 2],
                axis: 0,
            },
        ],
    )
    .unwrap();
    let f = c.linearize(&ctx, &mol).unwrap();
    assert_eq!(f.rank(), f.non_rigid_degrees());
    assert!(f.missing_degrees() > 0);
    drop(f);
    let calls = Cell::new(0);
    assert!(
        optimizer::run(&ctx, &mol, &c, tight(), |_, _| {
            calls.set(calls.get() + 1);
            Ok((0., vec![[0.; 3]; 3]))
        })
        .is_err()
    );
    assert_eq!(calls.get(), 0);
}

#[test]
fn backtransformation_crosses_linear_shape_rank_without_changing_raw_chart() {
    let ctx = Ctx::new();
    let straight = triatomic(false);
    let bent = triatomic(true);
    let c = make(&ctx, &straight);
    for (start, target) in [(&straight, &bent), (&bent, &straight)] {
        let wanted = c.values(&ctx, target).unwrap();
        let got = c
            .back_transform(&ctx, start, &wanted, BackTransformSettings::default())
            .unwrap();
        assert_eq!(got.rank, 6);
        for (&a, &b) in got.values.iter().zip(&wanted) {
            close(a, b, 2e-9);
        }
        let frame = c.linearize(&ctx, &got.molecule).unwrap();
        assert_eq!(frame.missing_degrees(), 0);
        let rigid = crate::project::RigidModes::of(target);
        assert_eq!(frame.non_rigid_degrees(), rigid.dimension() - rigid.count());
    }
    let mut inconsistent = c.values(&ctx, &straight).unwrap();
    for (p, v) in c.primitives().iter().zip(&mut inconsistent) {
        if matches!(p, Primitive::Direction { axis: 2, .. }) {
            *v = 0.8;
        }
    }
    assert!(
        c.back_transform(
            &ctx,
            &straight,
            &inconsistent,
            BackTransformSettings::default()
        )
        .is_err()
    );
}

// Independent chain surface: length springs and k(1+cos(theta)), with direct
// unit-vector calculus. No generated primitive values or rows enter the model.
fn chain_surface(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
    let mut energy = 0.;
    let mut gradient = vec![[0.; 3]; mol.len()];
    for a in 0..mol.len() - 1 {
        let delta = sub(position(mol, a), position(mol, a + 1));
        let r = dot(delta, delta).sqrt();
        let residual = r - (1.4 + 0.2 * a as f64);
        energy += 0.5 * residual * residual;
        for (k, &x) in delta.iter().enumerate() {
            let g = residual * x / r;
            gradient[a][k] += g;
            gradient[a + 1][k] -= g;
        }
    }
    for b in 1..mol.len() - 1 {
        let a = sub(position(mol, b - 1), position(mol, b));
        let c = sub(position(mol, b + 1), position(mol, b));
        let r = dot(a, a).sqrt();
        let s = dot(c, c).sqrt();
        let u = a.map(|x| x / r);
        let v = c.map(|x| x / s);
        let cosine = dot(u, v);
        energy += 0.4 * (1. + cosine);
        for k in 0..3 {
            let ga = 0.4 * (v[k] - cosine * u[k]) / r;
            let gc = 0.4 * (u[k] - cosine * v[k]) / s;
            gradient[b - 1][k] += ga;
            gradient[b + 1][k] += gc;
            gradient[b][k] -= ga + gc;
        }
    }
    (energy, gradient)
}

#[test]
fn framed_internal_rfo_reaches_independent_linear_chain_minima() {
    let ctx = Ctx::new().with_memory_limit(optimizer::WORKSPACE_BYTES);
    for mol in [
        triatomic(true),
        molecule(&[[0., 0., -1.6], [0.; 3], [0., 0., 1.8], [0., 0., 3.8]]),
        molecule(&[
            [0.03, 0.02, -1.6],
            [0.; 3],
            [0.02, -0.02, 1.8],
            [0.01, 0.025, 3.8],
        ]),
    ] {
        let c = make(&ctx, &mol);
        let got = optimizer::run(&ctx, &mol, &c, tight(), |_, m| Ok(chain_surface(m))).unwrap();
        assert!(got.result.converged);
        assert!(got.result.energy.abs() < 1e-12);
        let fresh = chain_surface(&got.result.molecule);
        assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
        assert_eq!(fresh.1, got.result.gradient);
        let dims = got.frame_dimensions.unwrap();
        assert_eq!(
            got.coordinate_rank,
            dims.final_non_rigid + dims.final_rotational_gauge
        );
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn molecular_frame_optimizer_reaches_an_independent_bent_model_minimum() {
    fn surface(mol: &Molecule, target: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let mut energy = 0.;
        let mut gradient = vec![[0.; 3]; mol.len()];
        for a in 0..mol.len() {
            for b in a + 1..mol.len() {
                let delta = sub(position(mol, a), position(mol, b));
                let wanted = sub(position(target, a), position(target, b));
                let r = dot(delta, delta).sqrt();
                let r0 = dot(wanted, wanted).sqrt();
                let difference = r - r0;
                energy += 0.5 * difference * difference;
                for (k, &x) in delta.iter().enumerate() {
                    let g = difference * x / r;
                    gradient[a][k] += g;
                    gradient[b][k] -= g;
                }
            }
        }
        (energy, gradient)
    }
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., -1.5], [0.; 3], [0., 0., 1.6], [0.9, 0., 2.2]]);
    let target = molecule(&[[-0.1, 0., -1.4], [0.; 3], [0., 0., 1.7], [0.9, 0., 2.2]]);
    let c = make(&ctx, &mol);
    let got = optimizer::run(&ctx, &mol, &c, tight(), |_, m| Ok(surface(m, &target))).unwrap();
    let cartesian = rfo::run(&ctx, &mol, tight(), |_, m| Ok(surface(m, &target))).unwrap();
    assert!(got.result.converged && cartesian.converged);
    assert!(got.result.energy < 1e-12 && cartesian.energy < 1e-12);
    let dims = got.frame_dimensions.unwrap();
    assert_eq!(
        (dims.initial_rotational_gauge, dims.final_rotational_gauge),
        (0, 0)
    );
    let fresh = surface(&got.result.molecule, &target);
    assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
    assert_eq!(fresh.1, got.result.gradient);
}

#[test]
fn graph_domain_memory_and_cancellation_are_explicit() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    struct Sink(Ctx);
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("internal_linear_graph") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mol = triatomic(false);
    let ctx = Ctx::new();
    let c = make(&ctx, &mol);
    let exact = Ctx::new().with_memory_limit(LINEARIZATION_BYTES);
    let frame = c.linearize(&exact, &mol).unwrap();
    assert_eq!(exact.memory().used(), 1 << 20);
    drop(frame);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(LINEARIZATION_BYTES - 1);
    assert!(matches!(
        c.linearize(&short, &mol),
        Err(qemicore_common::QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let watched = ctx.clone().with_progress(std::sync::Arc::new(Sink(ctx)));
    assert!(matches!(
        Coordinates::from_bonds_with_linear_bends(&watched, &mol, &chain(3)),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    let ctx = Ctx::new();
    for p in [
        Primitive::AxialBend {
            atoms: [0, 1, 2],
            axis: 3,
            component: 0,
        },
        Primitive::AxialBend {
            atoms: [0, 1, 2],
            axis: 0,
            component: 2,
        },
        Primitive::Direction {
            atoms: [0, 2],
            axis: 3,
        },
        Primitive::ReferencedBend {
            atoms: [0, 1, 2, 1],
            component: 0,
        },
    ] {
        assert!(Coordinates::new(&ctx, &mol, vec![p]).is_err());
    }
    assert!(Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1]; 513]).is_err());
    let disconnected = molecule(&[[0., 0., -1.6], [0.; 3], [0., 0., 1.8], [2., 0., 1.8]]);
    let c = Coordinates::from_bonds_with_linear_bends(&ctx, &disconnected, &chain(3)).unwrap();
    assert!(c.primitives().iter().all(|p| !p.atoms().contains(&3)));
    assert!(c.linearize(&ctx, &disconnected).unwrap().missing_degrees() > 0);
}

#[test]
fn frame_selection_and_full_optimization_state_are_bitwise_across_concurrent_jobs() {
    fn run() -> Vec<u64> {
        let ctx = Ctx::new();
        let mol = triatomic(true);
        let c = make(&ctx, &mol);
        let result = optimizer::run(&ctx, &mol, &c, tight(), |_, m| Ok(chain_surface(m))).unwrap();
        let mut bits = vec![
            result.result.energy.to_bits(),
            result.result.residual_energy.to_bits(),
        ];
        bits.extend(
            c.values(&ctx, &result.result.molecule)
                .unwrap()
                .into_iter()
                .map(f64::to_bits),
        );
        bits.extend(result.result.gradient.iter().flatten().map(|v| v.to_bits()));
        for record in &result.result.cycles {
            bits.extend(
                [
                    record.energy,
                    record.max_force,
                    record.rms_force,
                    record.max_displacement,
                    record.rms_displacement,
                    record.trust_radius,
                ]
                .map(f64::to_bits),
            );
        }
        bits
    }
    let one = run();
    for threads in [1, 2, 8] {
        let jobs: Vec<_> = (0..threads).map(|_| std::thread::spawn(run)).collect();
        for job in jobs {
            assert_eq!(one, job.join().unwrap());
        }
    }
}
