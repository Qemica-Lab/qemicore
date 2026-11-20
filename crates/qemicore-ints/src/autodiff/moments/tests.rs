use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_basis::Shell;
use qemicore_mol::Atom;

fn fixture(pure: bool) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(0.8, 0.4, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let shells = [0, 1, 2]
        .map(|l| {
            let atom = usize::from(l == 1);
            let mut s = Shell::new(
                l,
                vec![1.4, 0.8],
                &[0.6, 0.4],
                mol.atoms[atom].position,
                atom,
            )
            .unwrap();
            s.pure = pure;
            s
        })
        .to_vec();
    (
        mol,
        BasisSet {
            name: "moment tangent proof".into(),
            shells,
        },
    )
}

fn value(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    powers: [u8; 3],
    origin: Point,
) -> Matrix<f64> {
    let mut centred = basis.clone();
    for s in &mut centred.shells {
        s.center = Point::bohr(
            s.center.x - origin.x,
            s.center.y - origin.y,
            s.center.z - origin.z,
        );
    }
    let operator = if powers == [0; 3] {
        OneElectronOperator::Overlap
    } else {
        OneElectronOperator::CartesianMoment(powers)
    };
    MdEngine
        .one_electron(ctx, mol, &centred, operator, Derivative::Value)
        .unwrap()
}

#[test]
fn all_ranks_spd_values_and_tangents_match_unchanged_native_path_at_two_steps() {
    let ctx = Ctx::new();
    let direction = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
    let origin = Point::bohr(-0.2, 0.1, 0.15);
    let od = [0.1, -0.2, 0.05];
    for pure in [false, true] {
        let (mol, basis) = fixture(pure);
        for rank in 0..=12 {
            for powers in [[rank, 0, 0], [rank / 3, rank / 3, rank - 2 * (rank / 3)]] {
                let got = assemble(&ctx, &mol, &basis, powers, origin, &direction, od).unwrap();
                let expected = value(&ctx, &mol, &basis, powers, origin);
                for (a, &b) in got.matrix.as_slice().iter().zip(expected.as_slice()) {
                    assert!((a.value - b).abs() < 2e-12 * (1. + b.abs()));
                }
                for step in [1e-5, 5e-6] {
                    let moved = |h: f64| {
                        let mut b = basis.clone();
                        for s in &mut b.shells {
                            let d = direction[s.atom];
                            s.center = Point::bohr(
                                s.center.x + h * d[0],
                                s.center.y + h * d[1],
                                s.center.z + h * d[2],
                            );
                        }
                        value(
                            &ctx,
                            &mol,
                            &b,
                            powers,
                            Point::bohr(
                                origin.x + h * od[0],
                                origin.y + h * od[1],
                                origin.z + h * od[2],
                            ),
                        )
                    };
                    let (plus, minus) = (moved(step), moved(-step));
                    for ((a, p), m) in got
                        .matrix
                        .as_slice()
                        .iter()
                        .zip(plus.as_slice())
                        .zip(minus.as_slice())
                    {
                        let fd = (p - m) / (2. * step);
                        assert!(
                            (a.derivative - fd).abs() < 2e-6 * (1. + fd.abs()),
                            "rank {rank}: {} vs {fd}",
                            a.derivative
                        );
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn normalized_s_gaussian_matches_independent_moments_and_origin_derivative() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.3, -0.2, 0.1)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "one Gaussian".into(),
        shells: vec![Shell::new(0, vec![1.3], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let origin = Point::bohr(-0.1, 0.2, -0.3);
    let means = [0.4, -0.4, 0.4];
    let velocity = [0.2, -0.3, 0.1];
    let gaussian = |mean: f64, n: u8| {
        let mut moments = [0.; 13];
        moments[0] = 1.;
        moments[1] = mean;
        for k in 2..=usize::from(n) {
            moments[k] = mean * moments[k - 1] + (k - 1) as f64 / (4. * 1.3) * moments[k - 2];
        }
        moments[usize::from(n)]
    };
    for rank in 0..=12 {
        let powers = [rank / 3, rank / 3, rank - 2 * (rank / 3)];
        let got = assemble(
            &ctx,
            &mol,
            &basis,
            powers,
            origin,
            &[[0.; 3]],
            velocity.map(|v| -v),
        )
        .unwrap()
        .matrix
        .get(0, 0);
        let expected: f64 = (0..3).map(|d| gaussian(means[d], powers[d])).product();
        let mut derivative = 0.;
        for d in 0..3 {
            if powers[d] > 0 {
                derivative += f64::from(powers[d])
                    * velocity[d]
                    * (0..3)
                        .map(|k| gaussian(means[k], powers[k] - u8::from(k == d)))
                        .product::<f64>();
            }
        }
        assert!((got.value - expected).abs() < 2e-12 * (1. + expected.abs()));
        assert!((got.derivative - derivative).abs() < 2e-12 * (1. + derivative.abs()));
    }
}

#[test]
fn large_origins_preserve_gaussian_separation_and_shape_derivatives() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1., 0., 0.)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "separated normalized Gaussians".into(),
        shells: mol
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| Shell::new(0, vec![1.3], &[1.], a.position, i).unwrap())
            .collect(),
    };
    let direction = [[0.2, 0., 0.], [-0.3, 0., 0.]];
    // Independent normalized equal-exponent Gaussian product: S=exp(-a*d^2/2),
    // S'=-a*d*d'*S, product centre (A+B)/2 and its derivative (A'+B')/2.
    let overlap = (-0.65_f64).exp();
    let overlap_derivative = 0.65 * overlap;
    for origin in [0., 1e20] {
        for origin_velocity in [0., 1e20] {
            let result = assemble(
                &ctx,
                &mol,
                &basis,
                [1, 0, 0],
                Point::bohr(origin, 0., 0.),
                &direction,
                [origin_velocity, 0., 0.],
            )
            .unwrap();
            let expected = overlap * (0.5 - origin);
            let derivative =
                overlap_derivative * (0.5 - origin) + overlap * (-0.05 - origin_velocity);
            let got = result.matrix().get(0, 1);
            assert!((got.value - expected).abs() < 2e-12 * (1. + expected.abs()));
            assert!((got.derivative - derivative).abs() < 2e-12 * (1. + derivative.abs()));
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_rank_translation_law_and_comoving_origin_hold() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture(true);
    let origin = Point::bohr(0., 0., 0.);
    let velocity = [0.2, -0.3, 0.4];
    for rank in 1..=12 {
        let powers = [rank / 3, rank / 3, rank - 2 * (rank / 3)];
        let got = assemble(&ctx, &mol, &basis, powers, origin, &[velocity; 2], [0.; 3]).unwrap();
        let mut expected = Matrix::<f64>::zeros(basis.n_functions(), basis.n_functions());
        for d in 0..3 {
            if powers[d] > 0 {
                let mut lower = powers;
                lower[d] -= 1;
                expected = expected
                    .axpy(
                        f64::from(powers[d]) * velocity[d],
                        &value(&ctx, &mol, &basis, lower, origin),
                    )
                    .unwrap();
            }
        }
        for (a, &e) in got.matrix.as_slice().iter().zip(expected.as_slice()) {
            assert!((a.derivative - e).abs() < 2e-11 * (1. + e.abs()));
        }
        let moving =
            assemble(&ctx, &mol, &basis, powers, origin, &[velocity; 2], velocity).unwrap();
        assert!(moving.matrix.as_slice().iter().all(|v| v.derivative == 0.));
    }
}

#[test]
fn moment_ownership_exact_short_occupied_refusal_and_cancellation() {
    let (mol, basis) = fixture(false);
    let origin = Point::bohr(0., 0., 0.);
    let run = |ctx: &Ctx| {
        assemble(
            ctx,
            &mol,
            &basis,
            [12, 0, 0],
            origin,
            &[[0.; 3]; 2],
            [0.; 3],
        )
        .map(|v| {
            assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
            drop(v);
        })
    };
    let ctx = Ctx::new().with_memory_limit(OUTPUT_BYTES + WORKSPACE_BYTES);
    run(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(run(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(OUTPUT_BYTES + WORKSPACE_BYTES - 1);
    assert_eq!(run(&short).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    for (powers, o, d, od) in [
        ([13, 0, 0], origin, vec![[0.; 3]; 2], [0.; 3]),
        ([1, 0, 0], origin, vec![], [0.; 3]),
        ([1, 0, 0], origin, vec![[0.; 3]; 2], [f64::NAN; 3]),
        (
            [12, 0, 0],
            Point::bohr(1e100, 0., 0.),
            vec![[0.; 3]; 2],
            [0.; 3],
        ),
    ] {
        assert!(assemble(&ctx, &mol, &basis, powers, o, &d, od).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx).unwrap_err().code(), "CANCELLED");
}

#[test]
fn moment_worker_bits_are_identical() {
    let (mol, basis) = fixture(true);
    let ctx = Ctx::new();
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let result = assemble(
                    &ctx,
                    &mol,
                    &basis,
                    [4, 3, 5],
                    Point::bohr(0.1, 0.2, 0.3),
                    &[[0.2, -0.1, 0.3]; 2],
                    [0.1, 0., -0.1],
                )
                .unwrap();
                result
                    .matrix
                    .as_slice()
                    .iter()
                    .flat_map(|v| [v.value.to_bits(), v.derivative.to_bits()])
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(run(1), run(2));
    assert_eq!(run(1), run(8));
    assert_eq!(ctx.memory().used(), 0);
}
