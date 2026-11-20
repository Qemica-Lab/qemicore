use super::*;
use qemicore_mol::{Atom, topology::Bond};

fn fixture(symmetric: bool) -> (Molecule, Topology, Vec<f64>) {
    let mut positions = vec![[0., 0., -1.], [0., 0., 1.]];
    let mut edges = vec![[0, 1]];
    let mut masses = vec![12., 12.];
    if symmetric {
        for pivot in 0..2 {
            for k in 0..3 {
                let theta = std::f64::consts::TAU * f64::from(k) / 3.;
                let radius = (pivot + 1) as f64;
                edges.push([pivot, positions.len()]);
                positions.push([
                    radius * theta.cos(),
                    radius * theta.sin(),
                    positions[pivot][2],
                ]);
                masses.push(1.);
            }
        }
    } else {
        positions.extend([[0.7, -0.3, -1.2], [-0.4, 1.3, 1.5]]);
        edges.extend([[0, 2], [1, 3]]);
        masses.extend([1., 2.]);
    }
    let molecule = Molecule::new(
        positions
            .into_iter()
            .map(|p| Atom {
                z: 1,
                position: point(p),
            })
            .collect(),
        0,
        1,
    )
    .unwrap();
    let bonds: Vec<_> = edges
        .into_iter()
        .map(|atoms| Bond { atoms, order: 1 })
        .collect();
    let topology = Topology::new(&molecule, &bonds, &[], &[]).unwrap();
    (molecule, topology, masses)
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-10 * a.abs().max(b.abs()).max(1.),
        "{a} != {b}"
    );
}

fn evaluate(mol: &Molecule, graph: &Topology, masses: &[f64], theta: f64) -> Geometry {
    run(
        &Ctx::new(),
        mol,
        graph,
        [0, 1],
        masses,
        Angle::radians(theta),
    )
    .unwrap()
}

// Independent 3x3 cofactor inverse, used only for a well-conditioned fixture.
fn inverse_apply(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let c = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
    let determinant = dot(a[0], c[0]);
    std::array::from_fn(|i| (0..3).map(|j| c[j][i] * b[j]).sum::<f64>() / determinant)
}

// Minimize raw Cartesian kinetic energy over uniform translations and rotations,
// without using RigidModes or the production mass/coordinate normalization.
fn oracle(mol: &Molecule, masses: &[f64], raw: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
    let total: f64 = masses.iter().sum();
    let centre: [f64; 3] = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .zip(masses)
            .map(|(a, m)| xyz(a.position)[k] * m / total)
            .sum()
    });
    let drift: [f64; 3] =
        std::array::from_fn(|k| raw.iter().zip(masses).map(|(v, m)| v[k] * m / total).sum());
    let mut tensor = [[0.; 3]; 3];
    let mut angular = [0.; 3];
    for ((a, m), v) in mol.atoms.iter().zip(masses).zip(raw) {
        let p = xyz(a.position);
        let r: [f64; 3] = std::array::from_fn(|k| p[k] - centre[k]);
        let l = cross(r, *v);
        for i in 0..3 {
            angular[i] += m * l[i];
            for j in 0..3 {
                tensor[i][j] += m * (if i == j { dot(r, r) } else { 0. } - r[i] * r[j]);
            }
        }
    }
    let omega = inverse_apply(tensor, angular);
    let projected: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .zip(raw)
        .map(|(a, v)| {
            let p = xyz(a.position);
            let rotation = cross(omega, std::array::from_fn(|k| p[k] - centre[k]));
            std::array::from_fn(|k| v[k] - drift[k] - rotation[k])
        })
        .collect();
    let inertia = projected
        .iter()
        .zip(masses)
        .map(|(v, m)| m * dot(*v, *v))
        .sum::<f64>()
        * ELECTRON_MASSES_PER_U;
    (inertia, projected)
}

#[test]
fn symmetric_tops_recover_analytic_reduced_inertia_at_every_angle() {
    let (mol, graph, masses) = fixture(true);
    for theta in [0., 0.23, 1.5, 3., std::f64::consts::TAU] {
        let result = evaluate(&mol, &graph, &masses, theta);
        close(result.inertia_au, (3. * 12. / 15.) * ELECTRON_MASSES_PER_U);
        close(result.unprojected_inertia_au, 12. * ELECTRON_MASSES_PER_U);
        assert_eq!(result.moving_atoms, [1, 5, 6, 7]);
        assert_eq!(result.molecule.atoms[..5], mol.atoms[..5]);
    }
}

#[test]
fn asymmetric_metric_matches_independent_schur_complement_and_has_zero_momenta() {
    let (mol, graph, masses) = fixture(false);
    let result = evaluate(&mol, &graph, &masses, 0.41);
    let mut raw = vec![[0.; 3]; 4];
    let p = result.molecule.atoms[3].position;
    raw[3] = [-p.y, p.x, 0.];
    let (expected, tangent) = oracle(&result.molecule, &masses, &raw);
    close(result.inertia_au, expected);
    let mut momentum = [0.; 3];
    let mut angular = [0.; 3];
    for (i, v) in result.tangent.iter().enumerate() {
        let l = cross(xyz(result.molecule.atoms[i].position), *v);
        for k in 0..3 {
            close(v[k], tangent[i][k]);
            momentum[k] += masses[i] * v[k];
            angular[k] += masses[i] * l[k];
        }
    }
    for x in momentum.into_iter().chain(angular) {
        close(x, 0.);
    }
    let other = evaluate(&mol, &graph, &masses, 1.47);
    assert!((result.inertia_au - other.inertia_au).abs() > 1.);
}

#[test]
fn rotations_preserve_fragments_and_close_a_turn_and_differentiate_correctly() {
    let (mol, graph, masses) = fixture(false);
    let original = mol.clone();
    let theta = 0.37;
    let step = 1e-5;
    let result = evaluate(&mol, &graph, &masses, theta);
    let plus = evaluate(&mol, &graph, &masses, theta + step);
    let minus = evaluate(&mol, &graph, &masses, theta - step);
    let raw: Vec<_> = plus
        .molecule
        .atoms
        .iter()
        .zip(&minus.molecule.atoms)
        .map(|(p, m)| {
            let a = xyz(p.position);
            let b = xyz(m.position);
            std::array::from_fn(|k| (a[k] - b[k]) / (2. * step))
        })
        .collect();
    close(oracle(&result.molecule, &masses, &raw).0, result.inertia_au);
    close(
        result.molecule.atoms[1]
            .position
            .distance(&result.molecule.atoms[3].position),
        mol.atoms[1].position.distance(&mol.atoms[3].position),
    );
    let back = evaluate(&result.molecule, &graph, &masses, -theta);
    let turn = evaluate(&mol, &graph, &masses, std::f64::consts::TAU);
    for i in 0..mol.len() {
        for k in 0..3 {
            close(
                xyz(back.molecule.atoms[i].position)[k],
                xyz(mol.atoms[i].position)[k],
            );
            close(
                xyz(turn.molecule.atoms[i].position)[k],
                xyz(mol.atoms[i].position)[k],
            );
        }
    }
    assert_eq!(mol, original);
    assert_eq!(evaluate(&mol, &graph, &masses, 0.).molecule, mol);
}

#[test]
fn frame_axis_exchange_mass_and_length_covariance() {
    let (mol, graph, masses) = fixture(false);
    let baseline = evaluate(&mol, &graph, &masses, 0.);
    let reverse = run(
        &Ctx::new(),
        &mol,
        &graph,
        [1, 0],
        &masses,
        Angle::radians(0.),
    )
    .unwrap();
    close(baseline.inertia_au, reverse.inertia_au);
    for (a, b) in baseline.tangent.iter().zip(&reverse.tangent) {
        for k in 0..3 {
            close(a[k], b[k]);
        }
    }
    let angle: f64 = 0.73;
    for scale in [1e-3, 1., 1e3] {
        let mut transformed = mol.clone();
        for a in &mut transformed.atoms {
            let p = a.position;
            a.position = Point::bohr(
                scale * (angle.cos() * p.x - angle.sin() * p.z) + 100.,
                scale * p.y - 53.,
                scale * (angle.sin() * p.x + angle.cos() * p.z) + 29.,
            );
        }
        let result = evaluate(&transformed, &graph, &masses, 0.);
        close(result.inertia_au, baseline.inertia_au * scale * scale);
    }
    let doubled: Vec<_> = masses.iter().map(|m| 2. * m).collect();
    close(
        evaluate(&mol, &graph, &doubled, 0.).inertia_au,
        2. * baseline.inertia_au,
    );
    let mut isotope = masses.clone();
    isotope[3] *= 2.;
    assert!(evaluate(&mol, &graph, &isotope, 0.).inertia_au > baseline.inertia_au);
}

#[test]
fn graph_refusals_cover_ring_disconnected_order_identity_and_axis() {
    let (mol, graph, masses) = fixture(false);
    let mut ring = graph.bonds().to_vec();
    ring.push(Bond {
        atoms: [2, 3],
        order: 1,
    });
    let disconnected: Vec<_> = graph
        .bonds()
        .iter()
        .copied()
        .filter(|b| b.atoms != [0, 2])
        .collect();
    let mut double = graph.bonds().to_vec();
    double[0].order = 2;
    for bonds in [&ring, &disconnected, &double] {
        let topology = Topology::new(&mol, bonds, &[], &[]).unwrap();
        assert!(
            run(
                &Ctx::new(),
                &mol,
                &topology,
                [0, 1],
                &masses,
                Angle::radians(0.)
            )
            .is_err()
        );
    }
    for axis in [[0, 0], [0, 4], [2, 3]] {
        assert!(run(&Ctx::new(), &mol, &graph, axis, &masses, Angle::radians(0.)).is_err());
    }
    let mut changed = mol.clone();
    changed.atoms[0].z = 3;
    assert!(
        run(
            &Ctx::new(),
            &changed,
            &graph,
            [0, 1],
            &masses,
            Angle::radians(0.)
        )
        .is_err()
    );
    changed = mol.clone();
    changed.charge = 2;
    assert!(
        run(
            &Ctx::new(),
            &changed,
            &graph,
            [0, 1],
            &masses,
            Angle::radians(0.)
        )
        .is_err()
    );
}

#[test]
fn invalid_masses_angles_geometry_and_negligible_internal_motion_are_refused() {
    let (mol, graph, masses) = fixture(false);
    let ctx = Ctx::new();
    for angle in [f64::NAN, f64::INFINITY, 7.] {
        assert!(run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(angle)).is_err());
    }
    for value in [0., -1., f64::NAN, f64::INFINITY, 1e7] {
        let mut bad = masses.clone();
        bad[0] = value;
        assert!(run(&ctx, &mol, &graph, [0, 1], &bad, Angle::radians(0.)).is_err());
    }
    assert!(run(&ctx, &mol, &graph, [0, 1], &[], Angle::radians(0.)).is_err());
    for case in 0..6 {
        let mut bad = mol.clone();
        match case {
            0 => bad.atoms[0].position.x = f64::NAN,
            1 => bad.atoms[1].position = bad.atoms[0].position,
            2 => {
                for atom in &mut bad.atoms {
                    atom.position.x = 0.;
                    atom.position.y = 0.;
                }
            }
            3 => {
                bad.atoms[2].position.x = 0.;
                bad.atoms[2].position.y = 0.;
            }
            4 => {
                for atom in &mut bad.atoms {
                    atom.position = point(xyz(atom.position).map(|x| x * 1e200));
                }
            }
            _ => bad.atoms[1].position.z = -1. + 1e-13,
        }
        assert!(
            run(&ctx, &bad, &graph, [0, 1], &masses, Angle::radians(0.)).is_err(),
            "case {case}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_occupied_and_cancelled_admission_release_storage() {
    let (mol, graph, masses) = fixture(false);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(0.)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert!(run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(0.)).is_err());
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(run(&short, &mol, &graph, [0, 1], &masses, Angle::radians(0.)).is_err());
    assert_eq!(short.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(0.))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fixed_pivot_roundoff_cannot_create_a_terminal_rotor_inertia() {
    let (mol, graph, masses) = fixture(false);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    for frame in [false, true] {
        let mut moved = mol.clone();
        if frame {
            for atom in &mut moved.atoms {
                let [x, y, z] = xyz(atom.position);
                let (s, c) = 0.713_f64.sin_cos();
                atom.position = point([c * x - s * y + 2.3, s * x + c * y - 1.7, z + 0.9]);
            }
        }
        for factor in [0.1, 1., 1000.] {
            let weights: Vec<_> = masses.iter().map(|m| m * factor).collect();
            for axis in [[0, 2], [2, 0], [1, 3], [3, 1]] {
                for angle in [0., 0.37, -1.1, std::f64::consts::TAU] {
                    let error = run(&ctx, &moved, &graph, axis, &weights, Angle::radians(angle))
                        .unwrap_err();
                    assert_eq!(
                        error.code(),
                        "INVALID_INPUT",
                        "{frame} {axis:?} {angle}: {error}"
                    );
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
        // A real two-fragment rotation on the same non-cardinal geometry
        // remains admissible with the unchanged native projection thresholds.
        assert!(
            run(&ctx, &moved, &graph, [0, 1], &masses, Angle::radians(0.37))
                .unwrap()
                .inertia_au
                > 0.
        );
    }
}

#[test]
fn bounded_maximum_geometry_and_independent_workers() {
    let (mut mol, _, _) = fixture(false);
    let mut bonds = vec![Bond {
        atoms: [0, 1],
        order: 1,
    }];
    while mol.len() < MAX_ATOMS {
        let k = mol.len();
        mol.atoms.push(Atom {
            z: 1,
            position: Point::bohr(
                (k as f64).sin(),
                (k as f64).cos(),
                if k % 2 == 0 { -1. } else { 1. },
            ),
        });
    }
    for i in 2..MAX_ATOMS {
        bonds.push(Bond {
            atoms: [i % 2, i],
            order: 1,
        });
    }
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let masses = vec![1.; MAX_ATOMS];
    let once = || {
        let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let result = run(&ctx, &mol, &graph, [0, 1], &masses, Angle::radians(0.8)).unwrap();
        assert_eq!(ctx.memory().used(), 0);
        format!("{result:?}")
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
    // Two more atoms with their own bonds and masses (an even count keeps the
    // singlet valid), so only the atom count is out of domain.
    for k in MAX_ATOMS..MAX_ATOMS + 2 {
        mol.atoms.push(Atom {
            z: 1,
            position: Point::bohr(
                (k as f64).sin(),
                (k as f64).cos(),
                if k % 2 == 0 { -1. } else { 1. },
            ),
        });
        bonds.push(Bond {
            atoms: [k % 2, k],
            order: 1,
        });
    }
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let masses = vec![1.; MAX_ATOMS + 2];
    let error = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        Angle::radians(0.),
    )
    .unwrap_err();
    assert!(error.to_string().contains("4..=128 atoms"), "{error}");
}
