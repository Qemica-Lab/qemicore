use super::*;
use qemicore_basis::Shell;
use qemicore_ints::MdEngine;
use qemicore_mol::Atom;

fn fixture(pure: bool) -> (Molecule, BasisSet, Matrix<f64>, Matrix<f64>) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.3, -0.2, 0.1)).unwrap(),
            Atom::new("H", Point::bohr(0.9, 0.2, -0.3)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let shells = [0, 1, 2]
        .map(|l| {
            let a = usize::from(l == 1);
            let mut s = Shell::new(l, vec![1.2], &[1.], mol.atoms[a].position, a).unwrap();
            s.pure = pure;
            s
        })
        .to_vec();
    let basis = BasisSet {
        name: "multipole response proof".into(),
        shells,
    };
    let n = basis.n_functions();
    let mut p = Matrix::<f64>::zeros(n, n);
    let mut dp = Matrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(
                i,
                j,
                if i == j {
                    0.2
                } else {
                    0.01 / ((i + j + 1) as f64)
                },
            );
            dp.set(i, j, 0.02 * ((i + j + 1) as f64).sin());
        }
    }
    (mol, basis, p, dp)
}

fn path(rank: u8, direction: &[[f64; 3]]) -> Perturbation<'_> {
    Perturbation {
        rank,
        origin: Point::bohr(-0.1, 0.2, 0.1),
        direction,
        origin_direction: [0.1, -0.2, 0.05],
    }
}

#[test]
fn all_rank_raw_and_traceless_density_nuclear_origin_derivatives_match_two_steps() {
    let ctx = Ctx::new();
    let direction = [[0.2, -0.1, 0.3], [-0.1, 0.2, -0.2]];
    for pure in [false, true] {
        let (mol, basis, p, dp) = fixture(pure);
        for rank in 1..=12 {
            let path = path(rank, &direction);
            let response = evaluate(&ctx, &mol, &basis, &p, &dp, path).unwrap();
            let value =
                super::super::multipole(&ctx, &MdEngine, &mol, &basis, &p, rank, path.origin)
                    .unwrap();
            for (a, b) in response.value.components().iter().zip(value.components()) {
                assert!((a.raw_au - b.raw_au).abs() < 2e-10 * (1. + b.raw_au.abs()));
                assert!(
                    (a.traceless_au - b.traceless_au).abs() < 2e-9 * (1. + b.traceless_au.abs())
                );
            }
            for step in [1e-5, 5e-6] {
                let displaced = |h: f64| {
                    let mut m = mol.clone();
                    let mut b = basis.clone();
                    for (a, d) in m.atoms.iter_mut().zip(direction) {
                        let r = a.position;
                        a.position = Point::bohr(r.x + h * d[0], r.y + h * d[1], r.z + h * d[2]);
                    }
                    for s in &mut b.shells {
                        s.center = m.atoms[s.atom].position;
                    }
                    let o = path.origin;
                    let d = path.origin_direction;
                    super::super::multipole(
                        &ctx,
                        &MdEngine,
                        &m,
                        &b,
                        &p.axpy(h, &dp).unwrap(),
                        rank,
                        Point::bohr(o.x + h * d[0], o.y + h * d[1], o.z + h * d[2]),
                    )
                    .unwrap()
                };
                let (plus, minus) = (displaced(step), displaced(-step));
                for ((d, p), m) in response
                    .derivatives
                    .iter()
                    .zip(plus.components())
                    .zip(minus.components())
                {
                    let raw = (p.raw_au - m.raw_au) / (2. * step);
                    let traceless = (p.traceless_au - m.traceless_au) / (2. * step);
                    // High-rank projection cancels large raw moments; tolerance
                    // scales with their derivative, not a possibly zero component.
                    let scale = 1. + raw.abs() + p.raw_au.abs() + m.raw_au.abs();
                    assert!((d.raw_au - raw).abs() < 2e-6 * scale, "rank {rank}");
                    assert!(
                        (d.traceless_au - traceless).abs() < 2e-4 * scale,
                        "rank {rank}: {} vs {traceless}",
                        d.traceless_au
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn point_charge_derivatives_and_comoving_translation_are_exact_conventions() {
    let ctx = Ctx::new();
    let (mol, basis, density, _) = fixture(false);
    let zero = Matrix::<f64>::zeros(basis.n_functions(), basis.n_functions());
    let direction = [[0.2, -0.1, 0.3], [-0.1, 0.2, -0.2]];
    for rank in 1..=12 {
        let path = path(rank, &direction);
        let result = evaluate(&ctx, &mol, &basis, &zero, &zero, path).unwrap();
        for c in &result.derivatives {
            let mut expected = 0.;
            for (atom, seed) in mol.atoms.iter().zip(direction) {
                let r = coords(atom.position);
                let o = coords(path.origin);
                for (d, &velocity) in seed.iter().enumerate() {
                    if c.powers[d] > 0 {
                        let product: f64 = (0..3)
                            .map(|k| (r[k] - o[k]).powi(i32::from(c.powers[k] - u8::from(k == d))))
                            .product();
                        expected += f64::from(atom.z)
                            * f64::from(c.powers[d])
                            * (velocity - path.origin_direction[d])
                            * product;
                    }
                }
            }
            assert!((c.raw_au - expected).abs() < 2e-12 * (1. + expected.abs()));
        }
        check_solid_harmonic(&mol, path, &result);
        let translation = [0.2, -0.3, 0.4];
        let moved = Perturbation {
            direction: &[translation; 2],
            origin_direction: translation,
            ..path
        };
        let result = evaluate(&ctx, &mol, &basis, &density, &zero, moved).unwrap();
        assert!(
            result
                .derivatives
                .iter()
                .all(|c| c.raw_au == 0. && c.traceless_au == 0.)
        );
    }
}

// Independent three-term solid-harmonic recurrence and its product-rule
// derivative; this does not use the production projection or dual arithmetic.
fn solid_harmonic(rank: u8, r: [f64; 3], velocity: [f64; 3], n: [f64; 3]) -> (f64, f64) {
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    let (t, dt, radius2, dradius2) = (
        dot(r, n),
        dot(velocity, n),
        dot(r, r),
        2. * dot(r, velocity),
    );
    let (mut previous, mut current) = ((1., 0.), (t, dt));
    for l in 2..=rank {
        let (a, b, divisor) = (f64::from(2 * l - 1), f64::from(l - 1), f64::from(l));
        let next = (
            (a * t * current.0 - b * radius2 * previous.0) / divisor,
            (a * (dt * current.0 + t * current.1)
                - b * (dradius2 * previous.0 + radius2 * previous.1))
                / divisor,
        );
        previous = current;
        current = next;
    }
    current
}

fn check_solid_harmonic(mol: &Molecule, path: Perturbation<'_>, result: &Response) {
    let factorial = |k: u8| (1..=k).map(f64::from).product::<f64>();
    for n in [[0.6, 0., 0.8], [2. / 3., -1. / 3., 2. / 3.]] {
        let (mut value, mut derivative) = (0., 0.);
        for (atom, seed) in mol.atoms.iter().zip(path.direction) {
            let r = coords(atom.position);
            let o = coords(path.origin);
            let (v, d) = solid_harmonic(
                path.rank,
                [0, 1, 2].map(|k| r[k] - o[k]),
                [0, 1, 2].map(|k| seed[k] - path.origin_direction[k]),
                n,
            );
            value += f64::from(atom.z) * v;
            derivative += f64::from(atom.z) * d;
        }
        let (mut contracted, mut tangent) = (0., 0.);
        for (c, dc) in result.value.components().iter().zip(&result.derivatives) {
            let weight = factorial(path.rank)
                / c.powers.map(factorial).into_iter().product::<f64>()
                * (0..3)
                    .map(|k| n[k].powi(i32::from(c.powers[k])))
                    .product::<f64>();
            contracted += weight * c.traceless_au;
            tangent += weight * dc.traceless_au;
        }
        assert!((contracted - value).abs() < 1e-10 * (1. + value.abs()));
        assert!((tangent - derivative).abs() < 1e-10 * (1. + derivative.abs()));
    }
}

#[test]
fn rank_one_matches_existing_fixed_origin_dipole_response() {
    let ctx = Ctx::new();
    let (mol, basis, p, dp) = fixture(true);
    let direction = [[0.2, -0.1, 0.3], [-0.1, 0.2, -0.2]];
    let path = Perturbation {
        origin: Point::bohr(0., 0., 0.),
        origin_direction: [0.; 3],
        ..path(1, &direction)
    };
    let reference =
        crate::dipole::directional::evaluate(&ctx, &mol, &basis, &p, &dp, &direction).unwrap();
    let result = evaluate(&ctx, &mol, &basis, &p, &dp, path).unwrap();
    for i in 0..3 {
        assert!((result.value.components()[i].raw_au - reference.fixed_origin_au[i]).abs() < 2e-12);
        assert!(
            (result.derivatives[i].raw_au - reference.fixed_origin_derivative[i]).abs() < 2e-12
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn response_memory_refusals_tangent_validation_and_cancellation_release_owners() {
    let (mol, basis, p, dp) = fixture(false);
    let direction = [[0.; 3]; 2];
    let path = path(12, &direction);
    let run = |ctx: &Ctx| evaluate(ctx, &mol, &basis, &p, &dp, path);
    let ctx = Ctx::new().with_memory_limit(PEAK_BYTES);
    run(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(run(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(PEAK_BYTES - 1);
    assert_eq!(run(&short).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    for rank in [0, 13, 255] {
        assert!(evaluate(&ctx, &mol, &basis, &p, &dp, Perturbation { rank, ..path }).is_err());
    }
    let mut bad = dp.clone();
    bad.set(0, 0, f64::NAN);
    assert!(evaluate(&ctx, &mol, &basis, &p, &bad, path).is_err());
    bad = dp.clone();
    bad.set(0, 1, 10.);
    assert!(evaluate(&ctx, &mol, &basis, &p, &bad, path).is_err());
    assert!(
        evaluate(
            &ctx,
            &mol,
            &basis,
            &p,
            &dp,
            Perturbation {
                origin: Point::bohr(1e100, 0., 0.),
                ..path
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}
