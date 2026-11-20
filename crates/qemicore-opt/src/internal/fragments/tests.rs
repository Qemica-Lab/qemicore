use super::*;
use crate::internal::{Primitive, optimizer};
use crate::rfo;
use qemicore_mol::{Atom, Point};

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
fn fixture() -> Molecule {
    molecule(&[
        [0., 0., 0.],
        [1.4, 0.2, 0.1],
        [2.2, 1.5, -0.2],
        [3.1, 1.8, 1.2],
    ])
}
fn bonds() -> [[usize; 2]; 2] {
    [[0, 1], [2, 3]]
}

#[test]
fn framed_completion_spans_linear_fragments_with_separate_orientation_rank() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., -2.], [0., 0., 0.], [0., 0., 2.]]);
    assert!(complete(&ctx, &mol, &[]).is_err());
    for bonds in [vec![], vec![[0, 1]], vec![[0, 1], [1, 2]]] {
        let got = complete_with_linear_bends(&ctx, &mol, &bonds).unwrap();
        assert_eq!(got.algorithm, FRAMED_ALGORITHM);
        assert_eq!(got.fragments.len(), 3 - bonds.len());
        assert_eq!(got.links.len(), 2 - bonds.len());
        let frame = got.coordinates.linearize(&ctx, &mol).unwrap();
        assert_eq!(frame.missing_degrees(), 0);
        assert_eq!(
            (
                got.rank,
                frame.non_rigid_degrees(),
                frame.rotational_gauge()
            ),
            (6, 4, 2)
        );
        let expected =
            Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
        assert_eq!(got.coordinates.primitives(), expected.primitives());
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        complete_with_linear_bends(
            &Ctx::new().with_memory_limit(LINEARIZATION_BYTES - 1),
            &mol,
            &[]
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert!(matches!(
        complete_with_linear_bends(&ctx, &mol, &[]),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn connects_explicit_fragments_canonically_without_changing_input_bonds() {
    let ctx = Ctx::new();
    let mol = fixture();
    let original = Coordinates::from_bonds(&ctx, &mol, &bonds()).unwrap();
    assert_eq!(original.linearize(&ctx, &mol).unwrap().missing_degrees(), 4);
    let completed = complete(&ctx, &mol, &bonds()).unwrap();
    assert_eq!(completed.fragments, [vec![0, 1], vec![2, 3]]);
    assert_eq!(completed.links, [[1, 2]]);
    assert_eq!(completed.rank, 6);
    for p in original.primitives() {
        assert!(completed.coordinates.primitives().contains(p));
    }
    let reordered = complete(&ctx, &mol, &[[3, 2], [1, 0], [0, 1]]).unwrap();
    assert_eq!(reordered.links, completed.links);
    assert_eq!(
        reordered.coordinates.primitives(),
        completed.coordinates.primitives()
    );
    let connected = complete(&ctx, &mol, &[[0, 1], [1, 2], [2, 3]]).unwrap();
    assert!(connected.links.is_empty());
    assert_eq!(
        connected.coordinates.primitives(),
        completed.coordinates.primitives()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn planar_fragment_layout_adds_redundancy_for_the_missing_out_of_plane_motion() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [1., 0., 0.], [-0.6, 1., 0.], [-0.6, -1., 0.]]);
    let incomplete = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [0, 2], [0, 3]]).unwrap();
    assert_eq!(
        incomplete.linearize(&ctx, &mol).unwrap().missing_degrees(),
        1
    );
    let got = complete(&ctx, &mol, &[[0, 1], [0, 2]]).unwrap();
    assert_eq!(got.links, [[0, 3], [1, 3]]);
    assert_eq!(got.rank, 6);
    assert!(
        got.coordinates
            .primitives()
            .iter()
            .any(|p| matches!(p, Primitive::Dihedral(_)))
    );
    // Completion only links distinct INPUT fragments; it is not a repair of
    // incomplete coordinates inside a graph already declared connected.
    assert!(complete(&ctx, &mol, &[[0, 1], [0, 2], [0, 3]]).is_err());
}

#[test]
fn skips_a_singular_shortest_link_and_handles_isolated_atoms() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 1., 0.]]);
    let got = complete(&ctx, &mol, &bonds()).unwrap();
    assert_eq!(got.links, [[1, 3]]);
    assert_eq!(got.rank, 6);
    let diatomic = molecule(&[[0., 0., 0.], [1.4, 0., 0.]]);
    let got = complete(&ctx, &diatomic, &[]).unwrap();
    assert_eq!(got.fragments, [vec![0], vec![1]]);
    assert_eq!(got.links, [[0, 1]]);
    assert_eq!(got.rank, 1);
    let got = complete(&ctx, &fixture(), &[]).unwrap();
    assert_eq!(got.fragments.len(), 4);
    assert_eq!(got.rank, 6);
}

#[test]
fn completed_rows_match_two_step_differences_and_rigid_transformations() {
    let ctx = Ctx::new();
    let mol = fixture();
    let got = complete(&ctx, &mol, &bonds()).unwrap();
    let frame = got.coordinates.linearize(&ctx, &mol).unwrap();
    for step in [1e-4, 5e-5] {
        for k in 0..3 * mol.len() {
            let mut dx = vec![0.; 3 * mol.len()];
            dx[k] = step;
            let plus = got
                .coordinates
                .values(&ctx, &rfo::displace(&mol, &dx).unwrap())
                .unwrap();
            dx[k] = -step;
            let minus = got
                .coordinates
                .values(&ctx, &rfo::displace(&mol, &dx).unwrap())
                .unwrap();
            for (i, p) in got.coordinates.primitives().iter().enumerate() {
                let numerical = p.difference(plus[i], minus[i]) / (2. * step);
                assert!((numerical - frame.wilson().get(i, k)).abs() < 2e-7);
            }
        }
    }
    let mut rotated = mol.clone();
    for atom in &mut rotated.atoms {
        let p = atom.position;
        atom.position = Point::bohr(-p.y + 3., p.z - 2., -p.x + 1.);
    }
    let rotated = complete(&ctx, &rotated, &bonds()).unwrap();
    assert_eq!(rotated.links, got.links);
    assert_eq!(
        rotated.coordinates.primitives(),
        got.coordinates.primitives()
    );
    assert_eq!(rotated.rank, got.rank);
}

#[test]
fn two_nonlinear_fragments_have_all_twelve_nonrigid_directions() {
    let ctx = Ctx::new();
    let mol = molecule(&[
        [0., 0., 0.],
        [1.4, 0., 0.1],
        [-0.3, 1.3, -0.1],
        [4., 1., 0.7],
        [5., 1.5, 0.6],
        [3.8, 2.2, 1.4],
    ]);
    let got = complete(&ctx, &mol, &[[0, 1], [0, 2], [3, 4], [3, 5]]).unwrap();
    assert_eq!(got.fragments, [vec![0, 1, 2], vec![3, 4, 5]]);
    assert_eq!(got.rank, 12);
    assert_eq!(got.links.len(), 1);
}

#[test]
fn fragment_optimizer_reaches_an_independent_pair_distance_minimum() {
    let ctx = Ctx::new();
    let target = fixture();
    let mut start = target.clone();
    start.atoms[2].position.x += 0.2;
    start.atoms[3].position.z -= 0.15;
    let completed = complete(&ctx, &start, &bonds()).unwrap();
    let surface = |_: &Ctx, mol: &Molecule| {
        let mut energy = 0.;
        let mut gradient = vec![[0.; 3]; mol.len()];
        for a in 0..mol.len() {
            for b in a + 1..mol.len() {
                let delta = |m: &Molecule| {
                    let x = m.atoms[a].position;
                    let y = m.atoms[b].position;
                    [x.x - y.x, x.y - y.y, x.z - y.z]
                };
                let d = delta(mol);
                let t = delta(&target);
                let norm = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                let distance = norm(d);
                let change = distance - norm(t);
                energy += 0.2 * change * change;
                for (k, &v) in d.iter().enumerate() {
                    let force = 0.4 * change * v / distance;
                    gradient[a][k] += force;
                    gradient[b][k] -= force;
                }
            }
        }
        Ok((energy, gradient))
    };
    let settings = rfo::Settings {
        max_force: 1e-8,
        rms_force: 1e-8,
        max_displacement: 1e-7,
        rms_displacement: 1e-7,
        ..rfo::Settings::default()
    };
    let got = optimizer::run(&ctx, &start, &completed.coordinates, settings, surface).unwrap();
    assert!(got.result.converged);
    assert!(got.result.energy < 1e-12);
    let cartesian = rfo::run(&ctx, &start, settings, surface).unwrap();
    assert!(cartesian.converged);
    assert!((cartesian.energy - got.result.energy).abs() < 1e-12);
    let (energy, gradient) = surface(&ctx, &got.result.molecule).unwrap();
    assert_eq!(energy.to_bits(), got.result.energy.to_bits());
    assert_eq!(gradient, got.result.gradient);
}

#[test]
fn domain_memory_and_live_cancellation_are_not_skipped_as_bad_candidates() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Sink(Ctx);
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("internal_fragments") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mol = fixture();
    let exact = Ctx::new().with_memory_limit(LINEARIZATION_BYTES);
    complete(&exact, &mol, &bonds()).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(LINEARIZATION_BYTES - 1);
    assert!(matches!(
        complete(&short, &mol, &bonds()),
        Err(QError::MemoryExceeded { .. })
    ));
    let ctx = Ctx::new();
    assert!(complete(&ctx, &mol, &[[0, 9]]).is_err());
    assert!(complete(&ctx, &mol, &[[1, 1]]).is_err());
    let linear = molecule(&[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]);
    assert!(complete(&ctx, &linear, &[]).is_err());
    assert!(complete(&ctx, &mol, &[[0, 1]; 513]).is_err());
    assert!(complete(&ctx, &molecule(&[[0., 0., 0.]; 33]), &[]).is_err());
    let mut bad = mol.clone();
    bad.atoms[0].position.x = f64::NAN;
    assert!(complete(&ctx, &bad, &[]).is_err());
    let ctx = Ctx::new();
    let watched = ctx.clone().with_progress(Arc::new(Sink(ctx)));
    assert!(matches!(
        complete(&watched, &mol, &bonds()),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(watched.memory().used(), 0);
}

#[test]
fn completion_is_bitwise_across_concurrent_jobs() {
    let bits = || {
        let ctx = Ctx::new();
        let mol = fixture();
        let got = complete(&ctx, &mol, &bonds()).unwrap();
        let values = got
            .coordinates
            .values(&ctx, &mol)
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        (got.links, got.rank, values)
    };
    let expected = bits();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers).map(|_| scope.spawn(bits)).collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
}
