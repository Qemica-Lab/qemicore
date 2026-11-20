use super::*;
use crate::Constraint;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_mol::{Atom, Point};

const TORSION: [usize; 4] = [2, 0, 1, 3];
const MASSES: [f64; 4] = [16., 16., 1., 2.];
const SPRING: f64 = 0.7;
const COUPLING: f64 = 0.03;
const BARRIER: f64 = 0.02;

fn settings() -> Settings {
    Settings {
        stationarity_tolerance: 1e-9,
        curvature_floor: 1e-8,
        relative_curvature_floor: 1e-9,
        hessian_tolerance: 1e-9,
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}, tolerance {tol}");
}
fn molecule(theta: f64) -> Molecule {
    let r = 2.8 - COUPLING / SPRING * theta.cos();
    Molecule::new(
        [
            [0., 0., -r / 2.],
            [0., 0., r / 2.],
            [1.8, 0., -r / 2. - 0.5],
            [1.8 * theta.cos(), 1.8 * theta.sin(), r / 2. + 0.5],
        ]
        .into_iter()
        .map(|p| Atom {
            z: 1,
            position: Point::bohr(p[0], p[1], p[2]),
        })
        .collect(),
        0,
        1,
    )
    .unwrap()
}
fn primitives() -> Vec<Primitive> {
    vec![
        Primitive::Bond([0, 1]),
        Primitive::Bond([0, 2]),
        Primitive::Bond([1, 3]),
        Primitive::Angle([2, 0, 1]),
        Primitive::Angle([0, 1, 3]),
        Primitive::Dihedral(TORSION),
    ]
}

// E = k/2 (r-r0 + c/k cos(phi))^2 + V(1-cos(phi)) plus independent
// harmonic peripheral bonds/angles. At its exact constrained minimum only
// dE/dphi = V sin(phi) is nonzero. No numerical optimizer supplies this oracle.
fn derivatives(mol: &Molecule) -> (Vec<[f64; 3]>, Matrix<f64>) {
    let ctx = Ctx::new();
    let coords = Coordinates::new(&ctx, mol, primitives()).unwrap();
    let phi = Constraint::Dihedral {
        atoms: TORSION,
        target: 0.,
    }
    .value(mol);
    let mut h = Matrix::identity(6);
    for i in 1..5 {
        h.set(i, i, 0.3);
    }
    h.set(0, 0, SPRING);
    h.set(0, 5, -COUPLING * phi.sin());
    h.set(5, 0, h.get(0, 5));
    h.set(
        5,
        5,
        COUPLING * COUPLING / SPRING * phi.sin().powi(2) + BARRIER * phi.cos(),
    );
    let mut g = vec![0.; 6];
    g[5] = BARRIER * phi.sin();
    let result = second_order::to_cartesian(&ctx, &coords, mol, &g, &h).unwrap();
    (
        result
            .gradient
            .chunks_exact(3)
            .map(|v| [v[0], v[1], v[2]])
            .collect(),
        result.hessian.clone(),
    )
}
fn evaluate(mol: &Molecule) -> Analysis {
    let (g, h) = derivatives(mol);
    run(&Ctx::new(), mol, TORSION, &MASSES, &g, &h, settings()).unwrap()
}
fn exact_velocity(theta: f64) -> Vec<[f64; 3]> {
    let dr = COUPLING / SPRING * theta.sin();
    vec![
        [0., 0., -dr / 2.],
        [0., 0., dr / 2.],
        [0., 0., -dr / 2.],
        [-1.8 * theta.sin(), 1.8 * theta.cos(), dr / 2.],
    ]
}
fn xyz(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn determinant(a: [[f64; 3]; 3]) -> f64 {
    dot(&a[0], &cross(a[1], a[2]))
}

// Independent classical momentum equations and Cramer's rule, not the native
// rigid-mode Gram-Schmidt projector used by the implementation.
fn momentum_oracle(mol: &Molecule, masses: &[f64], velocity: &[[f64; 3]]) -> (Vec<[f64; 3]>, f64) {
    let total: f64 = masses.iter().sum();
    let center: [f64; 3] = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .zip(masses)
            .map(|(a, m)| xyz(a.position)[k] * m / total)
            .sum()
    });
    let drift: [f64; 3] = std::array::from_fn(|k| {
        velocity
            .iter()
            .zip(masses)
            .map(|(v, m)| v[k] * m / total)
            .sum()
    });
    let mut inertia = [[0.; 3]; 3];
    let mut angular = [0.; 3];
    for ((atom, m), v) in mol.atoms.iter().zip(masses).zip(velocity) {
        let r: [f64; 3] = std::array::from_fn(|k| xyz(atom.position)[k] - center[k]);
        let u = std::array::from_fn(|k| v[k] - drift[k]);
        let rv = cross(r, u);
        for i in 0..3 {
            angular[i] += m * rv[i];
            for j in 0..3 {
                inertia[i][j] += m * (f64::from(i == j) * dot(&r, &r) - r[i] * r[j]);
            }
        }
    }
    let omega: [f64; 3] = std::array::from_fn(|k| {
        let mut replaced = inertia;
        for i in 0..3 {
            replaced[i][k] = angular[i];
        }
        determinant(replaced) / determinant(inertia)
    });
    let tangent: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .zip(velocity)
        .map(|(atom, v)| {
            let r = std::array::from_fn(|k| xyz(atom.position)[k] - center[k]);
            let rotation = cross(omega, r);
            std::array::from_fn(|k| v[k] - drift[k] - rotation[k])
        })
        .collect();
    let metric = tangent
        .iter()
        .zip(masses)
        .map(|(v, m)| m * dot(v, v) * ELECTRON_MASSES_PER_U)
        .sum();
    (tangent, metric)
}

#[test]
fn closed_form_relaxed_response_matches_independent_momentum_metric() {
    for theta in [-3.13, -1.1, 0.4, 1.8, 3.13] {
        let mol = molecule(theta);
        let result = evaluate(&mol);
        assert_eq!(result.status, Status::ResolvedMinimum);
        assert_eq!(result.curvatures.len(), 5);
        close(result.angle.as_radians(), theta, 1e-12);
        close(result.multiplier, BARRIER * theta.sin(), 1e-12);
        assert!(result.stationarity_residual < 1e-12);
        assert!(result.rigid_hessian_residual < 1e-12);
        assert!(result.eigen_residual < 1e-12);
        let metric = result.into_metric().unwrap();
        let (expected, inertia) = momentum_oracle(&mol, &MASSES, &exact_velocity(theta));
        close(metric.inertia_au, inertia, 1e-8);
        for (a, b) in metric
            .tangent
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
        {
            close(*a, *b, 1e-10);
        }
        assert!(metric.coordinate_residual < 1e-12);
        assert!(metric.response_residual < 1e-12);
        let row = Constraint::Bond {
            atoms: [0, 1],
            target: 0.,
        }
        .row(&mol);
        let flat: Vec<_> = metric.tangent.iter().flatten().copied().collect();
        close(dot(&row, &flat), COUPLING / SPRING * theta.sin(), 1e-9);
    }
}

#[test]
fn independently_displaced_relaxed_geometries_converge_to_the_tangent() {
    for theta in [-1.1, 0.4, 1.8] {
        let mol = molecule(theta);
        let result = evaluate(&mol).into_metric().unwrap();
        let mut previous = f64::INFINITY;
        for step in [1e-3, 5e-4] {
            let plus = molecule(theta + step);
            let minus = molecule(theta - step);
            let velocity: Vec<[f64; 3]> = plus
                .atoms
                .iter()
                .zip(&minus.atoms)
                .map(|(a, b)| {
                    std::array::from_fn(|k| (xyz(a.position)[k] - xyz(b.position)[k]) / (2. * step))
                })
                .collect();
            let (expected, inertia) = momentum_oracle(&mol, &MASSES, &velocity);
            let error = result
                .tangent
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            assert!(error < 3e-7 && error < 0.3 * previous);
            close(result.inertia_au, inertia, 0.003);
            previous = error;
        }
        let mut rigid_velocity = exact_velocity(theta);
        for v in &mut rigid_velocity {
            v[2] = 0.;
        }
        let (_, rigid_inertia) = momentum_oracle(&mol, &MASSES, &rigid_velocity);
        assert!((rigid_inertia - result.inertia_au).abs() > 1e-3);
    }
}

#[test]
fn lagrangian_curvature_is_required_and_raw_derivative_inconsistency_is_refused() {
    let mol = molecule(1.1);
    let (g, h) = derivatives(&mol);
    let good = evaluate(&mol);
    assert!(good.multiplier.abs() > 0.01);
    // Without the reaction gradient the torsion-curvature term is not removed.
    let error = run(
        &Ctx::new(),
        &mol,
        TORSION,
        &MASSES,
        &[[0.; 3]; 4],
        &h,
        settings(),
    )
    .unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    let mut changed = g.clone();
    changed[0][0] += 0.01;
    assert_eq!(
        run(
            &Ctx::new(),
            &mol,
            TORSION,
            &MASSES,
            &changed,
            &h,
            settings()
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    let mut inconsistent = h;
    inconsistent.set(0, 0, inconsistent.get(0, 0) + 0.01);
    assert_eq!(
        run(
            &Ctx::new(),
            &mol,
            TORSION,
            &MASSES,
            &g,
            &inconsistent,
            settings()
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
}

#[test]
fn negative_and_soft_curvature_are_explicit_and_energy_scaling_preserves_response() {
    let mol = molecule(0.7);
    let p = RigidModes::of(&mol).projector();
    for (factor, status) in [
        (-1., Status::NegativeCurvature),
        (0., Status::Unresolved),
        (1e-12, Status::Unresolved),
        (1., Status::ResolvedMinimum),
    ] {
        let mut h = p.clone();
        for i in 0..12 {
            for j in 0..12 {
                h.set(i, j, factor * p.get(i, j));
            }
        }
        let result = run(
            &Ctx::new(),
            &mol,
            TORSION,
            &MASSES,
            &[[0.; 3]; 4],
            &h,
            settings(),
        )
        .unwrap();
        assert_eq!(result.status, status);
        assert_eq!(result.metric.is_some(), status == Status::ResolvedMinimum);
        if status != Status::ResolvedMinimum {
            assert!(result.into_metric().is_err());
        }
    }
    let (g, h) = derivatives(&mol);
    let reference = evaluate(&mol).into_metric().unwrap();
    for factor in [1e-14, 1e14] {
        let scaled_g: Vec<_> = g.iter().map(|v| v.map(|x| x * factor)).collect();
        let mut scaled_h = h.clone();
        for i in 0..12 {
            for j in 0..12 {
                scaled_h.set(i, j, factor * h.get(i, j));
            }
        }
        let mut controls = settings();
        controls.stationarity_tolerance *= factor;
        controls.curvature_floor *= factor;
        let result = run(
            &Ctx::new(),
            &mol,
            TORSION,
            &MASSES,
            &scaled_g,
            &scaled_h,
            controls,
        )
        .unwrap()
        .into_metric()
        .unwrap();
        close(result.inertia_au, reference.inertia_au, 1e-8);
    }
    // User thresholds below floating-point resolution must not promote a
    // nearly null free direction to a resolved minimum.
    let ctx = Ctx::new();
    let coords = Coordinates::new(&ctx, &mol, vec![Primitive::Dihedral(TORSION)]).unwrap();
    let frame = coords.linearize(&ctx, &mol).unwrap();
    let row: Vec<_> = (0..12).map(|j| frame.wilson().get(0, j)).collect();
    let free = RigidModes::of(&mol).with_rows(&[row]);
    let basis = algebra::free_basis(&free).unwrap();
    let mut soft = p.clone();
    for i in 0..12 {
        for j in 0..12 {
            soft.set(
                i,
                j,
                soft.get(i, j) - (1. - 1e-14) * basis.get(i, 0) * basis.get(j, 0),
            );
        }
    }
    let mut controls = settings();
    controls.curvature_floor = 1e-30;
    controls.relative_curvature_floor = 1e-30;
    let result = run(&ctx, &mol, TORSION, &MASSES, &[[0.; 3]; 4], &soft, controls).unwrap();
    assert_eq!(result.status, Status::Unresolved);
    assert!(result.numerical_curvature_floor > result.curvatures[0]);
    assert_reaction_cancellation_floor(&mol);
}

fn assert_reaction_cancellation_floor(mol: &Molecule) {
    let ctx = Ctx::new();
    let coords = Coordinates::new(&ctx, mol, vec![Primitive::Dihedral(TORSION)]).unwrap();
    let frame = coords.linearize(&ctx, mol).unwrap();
    let lambda = 0.019;
    let gradient: Vec<_> = (0..4)
        .map(|i| std::array::from_fn(|k| lambda * frame.wilson().get(0, 3 * i + k)))
        .collect();
    let curvature = second_order::curvature(&ctx, &coords, mol, &[lambda]).unwrap();
    let hessian = curvature
        .matrix
        .axpy(1e-17, &RigidModes::of(mol).projector())
        .unwrap();
    let mut controls = settings();
    controls.curvature_floor = 1e-30;
    controls.relative_curvature_floor = 1e-30;
    // Cancellation leaves a tiny noisy L. Permit its relative rigid defect for
    // this classification test; the independent input-scale floor must win.
    controls.hessian_tolerance = 1.;
    let result = run(&ctx, mol, TORSION, &MASSES, &gradient, &hessian, controls).unwrap();
    assert_eq!(result.status, Status::Unresolved);
    assert!(result.numerical_curvature_floor > maximum(&result.curvatures).unwrap());
}

#[test]
fn mass_scaling_and_rigid_frames_preserve_the_physical_response() {
    let mol = molecule(0.7);
    let (g, h) = derivatives(&mol);
    let reference = evaluate(&mol).into_metric().unwrap();
    let doubled = MASSES.map(|x| 2. * x);
    let result = run(&Ctx::new(), &mol, TORSION, &doubled, &g, &h, settings())
        .unwrap()
        .into_metric()
        .unwrap();
    close(result.inertia_au, 2. * reference.inertia_au, 1e-8);
    assert_eq!(result.tangent, reference.tangent);
    let mut rotated = mol.clone();
    for atom in &mut rotated.atoms {
        let p = atom.position;
        atom.position = Point::bohr(p.z + 13., p.x - 7., p.y + 3.);
    }
    let rotated_g: Vec<_> = g.iter().map(|v| [v[2], v[0], v[1]]).collect();
    let mut rotated_h = Matrix::zeros(12, 12);
    for i in 0..12 {
        for j in 0..12 {
            rotated_h.set(
                i,
                j,
                h.get(3 * (i / 3) + (i % 3 + 2) % 3, 3 * (j / 3) + (j % 3 + 2) % 3),
            );
        }
    }
    let result = run(
        &Ctx::new(),
        &rotated,
        TORSION,
        &MASSES,
        &rotated_g,
        &rotated_h,
        settings(),
    )
    .unwrap()
    .into_metric()
    .unwrap();
    close(result.inertia_au, reference.inertia_au, 1e-8);
    for (a, b) in result.tangent.iter().zip(&reference.tangent) {
        for k in 0..3 {
            close(a[k], b[(k + 2) % 3], 1e-10);
        }
    }
}

#[test]
fn malformed_inputs_and_exact_short_occupied_memory_are_checked() {
    let mol = molecule(0.7);
    let (g, h) = derivatives(&mol);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    run(&ctx, &mol, TORSION, &MASSES, &g, &h, settings()).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, &mol, TORSION, &MASSES, &g, &h, settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        run(&short, &mol, TORSION, &MASSES, &g, &h, settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        for field in 0..4 {
            let mut s = settings();
            match field {
                0 => s.stationarity_tolerance = value,
                1 => s.curvature_floor = value,
                2 => s.relative_curvature_floor = value,
                _ => s.hessian_tolerance = value,
            }
            assert!(run(&ctx, &mol, TORSION, &MASSES, &g, &h, s).is_err());
        }
    }
    for torsion in [[0, 0, 1, 3], [2, 0, 1, 4]] {
        assert!(run(&ctx, &mol, torsion, &MASSES, &g, &h, settings()).is_err());
    }
    for masses in [vec![1.; 3], vec![0.; 4], vec![f64::NAN; 4]] {
        assert!(run(&ctx, &mol, TORSION, &masses, &g, &h, settings()).is_err());
    }
    assert!(run(&ctx, &mol, TORSION, &MASSES, &g[..3], &h, settings()).is_err());
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = h.clone();
        bad.set(0, 0, value);
        assert!(run(&ctx, &mol, TORSION, &MASSES, &g, &bad, settings()).is_err());
    }
    let mut bad = h.clone();
    bad.set(0, 1, bad.get(0, 1) + 0.01);
    assert!(run(&ctx, &mol, TORSION, &MASSES, &g, &bad, settings()).is_err());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &mol, TORSION, &MASSES, &g, &h, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn maximal_atom_domain_and_independent_workers_have_identical_results() {
    let mol = Molecule::new(
        (0..32)
            .map(|i| {
                let x = f64::from(i);
                Atom {
                    z: 1,
                    position: Point::bohr(x, 0.7 * x.cos(), 0.7 * x.sin()),
                }
            })
            .collect(),
        0,
        1,
    )
    .unwrap();
    let h = RigidModes::of(&mol).projector();
    let g = vec![[0.; 3]; 32];
    let masses = vec![1.; 32];
    let compute = || {
        run(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES),
            &mol,
            [0, 1, 2, 3],
            &masses,
            &g,
            &h,
            settings(),
        )
        .unwrap()
    };
    let reference = compute();
    assert_eq!(reference.curvatures.len(), 89);
    assert_eq!(reference.status, Status::ResolvedMinimum);
    let expected = format!("{reference:?}");
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| format!("{:?}", compute())))
                .collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn live_cancellation_during_native_curvature_discards_the_result() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Sink(Ctx);
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) && p.stage.ends_with("internal_curvature") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mol = molecule(0.7);
    let (g, h) = derivatives(&mol);
    let watcher = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let ctx = watcher
        .clone()
        .with_progress(Arc::new(Sink(watcher.clone())));
    assert_eq!(
        run(&ctx, &mol, TORSION, &MASSES, &g, &h, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(watcher.memory().used(), 0);
}
