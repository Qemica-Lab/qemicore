use super::{
    DIRECTION, displaced, ecp, fixture, hybrid_value, terms, uhf_model_lagrangian, weights,
};
use crate::autodiff::{hybrid_model_lagrangian, second, stationary::Weights};
use crate::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_common::ctx::Ctx;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

fn bits(value: Dual) -> [u64; 2] {
    [value.value.to_bits(), value.derivative.to_bits()]
}

fn spin_weights(p: &[Matrix<f64>; 3]) -> Weights<'_> {
    Weights {
        alpha: &p[0],
        beta: &p[1],
        weighted: &p[2],
    }
}

#[test]
fn cartesian_and_pure_spd_match_independent_hybrid_jk_and_two_step_derivatives() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for pure in [false, true] {
        let (mol, basis, model) = fixture(pure, true);
        let p = weights(basis.n_functions());
        let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
        for fraction in [0., 0.25, 0.73, 1.] {
            let got = hybrid_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &spin_weights(&p),
                &DIRECTION,
                &t,
                fraction,
            )
            .unwrap();
            let oracle = |step| {
                let (m, b) = displaced(&mol, &basis, step);
                hybrid_value(&ctx, &m, &b, &model, [&p[0], &p[1]], &p[2], fraction)
            };
            assert!((got.value - oracle(0.)).abs() < 2e-11);
            for step in [2e-4, 1e-4] {
                let fd = (oracle(step) - oracle(-step)) / (2. * step);
                assert!(
                    (got.derivative - fd).abs() < 1e-6,
                    "pure={pure}, exchange={fraction}, step={step}: {} vs {fd}",
                    got.derivative
                );
            }
            if fraction.to_bits() == 1_f64.to_bits() {
                let hf =
                    uhf_model_lagrangian(&ctx, &mol, &basis, [&p[0], &p[1]], &p[2], &DIRECTION, &t)
                        .unwrap();
                assert_eq!(bits(got), bits(hf));
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_electron_limit_matches_existing_hybrid_hyperdual_channels() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (mol, basis, _) = fixture(pure, true);
        let p = weights(basis.n_functions());
        let t = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &DIRECTION).unwrap();
        for fraction in [0., 0.25, 1.] {
            let got = hybrid_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &spin_weights(&p),
                &DIRECTION,
                &t,
                fraction,
            )
            .unwrap();
            let want = second::hybrid_lagrangian(
                &ctx,
                &mol,
                &basis,
                [&p[0], &p[1]],
                &p[2],
                &DIRECTION,
                &[[0.; 3]; 2],
                fraction,
            )
            .unwrap();
            assert!((got.value - want.value.value).abs() < 2e-11);
            assert!((got.derivative - want.value.derivative).abs() < 2e-11);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exchange_is_affine_with_closed_open_empty_beta_and_swapped_spins() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let [pa, pb, w] = weights(basis.n_functions());
    let zero = Matrix::square(basis.n_functions());
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    for beta in [&pa, &pb, &zero] {
        let get = |alpha, beta, exact_exchange| {
            hybrid_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &Weights {
                    alpha,
                    beta,
                    weighted: &w,
                },
                &DIRECTION,
                &t,
                exact_exchange,
            )
            .unwrap()
        };
        let no_exchange = get(&pa, beta, 0.);
        let full = get(&pa, beta, 1.);
        assert!((full.value - no_exchange.value).abs() > 1e-4);
        for fraction in [0., 0.2, 0.25, 0.73, 1.] {
            let got = get(&pa, beta, fraction);
            assert_eq!(bits(got), bits(get(beta, &pa, fraction)));
            assert!(
                (got.value - (no_exchange.value + fraction * (full.value - no_exchange.value)))
                    .abs()
                    < 2e-12
            );
            assert!(
                (got.derivative
                    - (no_exchange.derivative
                        + fraction * (full.derivative - no_exchange.derivative)))
                    .abs()
                    < 2e-12
            );
        }
    }
}

#[test]
fn pulay_direction_linearity_translation_and_workers_are_preserved() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let p = weights(basis.n_functions());
    let get = |direction: &[[f64; 3]], w: &Matrix<f64>| {
        let t = terms(&ctx, &mol, &basis, &model, direction);
        hybrid_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &Weights {
                alpha: &p[0],
                beta: &p[1],
                weighted: w,
            },
            direction,
            &t,
            0.25,
        )
        .unwrap()
    };
    let expected = get(&DIRECTION, &p[2]);
    let no_pulay = get(&DIRECTION, &Matrix::square(basis.n_functions()));
    assert!((expected.derivative - no_pulay.derivative).abs() > 1e-4);
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        assert_eq!(
            bits(pool.install(|| get(&DIRECTION, &p[2]))),
            bits(expected)
        );
    }
    for scale in [0., -2.] {
        let got = get(&DIRECTION.map(|d| d.map(|x| x * scale)), &p[2]);
        assert_eq!(got.value.to_bits(), expected.value.to_bits());
        assert!((got.derivative - scale * expected.derivative).abs() < 2e-12);
    }
    assert!(get(&[[0.2, -0.1, 0.3]; 2], &p[2]).derivative.abs() < 2e-12);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn zero_exchange_skips_unused_overflowing_spin_products() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    let mut p = [Matrix::square(2), Matrix::square(2), Matrix::square(2)];
    // General fixed weights need not be physical densities. The total is zero,
    // but individual exchange products overflow; a zero coefficient omits them.
    p[0].set(0, 0, 1e160);
    p[1].set(0, 0, -1e160);
    for fraction in [0., -0.] {
        let got = hybrid_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &spin_weights(&p),
            &DIRECTION,
            &t,
            fraction,
        )
        .unwrap();
        assert_eq!(
            got.value.to_bits(),
            t.hamiltonian.nuclear_repulsion.to_bits()
        );
        assert_eq!(
            got.derivative.to_bits(),
            t.nuclear_repulsion_derivative.to_bits()
        );
    }
    assert_eq!(
        hybrid_model_lagrangian(&ctx, &mol, &basis, &spin_weights(&p), &DIRECTION, &t, 0.25)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn one_electron_retains_unscaled_coulomb_and_supplied_ions_once() {
    let ctx = Ctx::new();
    let (mol, mut basis, model) = fixture(false, false);
    basis.shells.truncate(1);
    let mut t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    let p = [Matrix::identity(1), Matrix::square(1), Matrix::square(1)];
    let get = |t: &ecp::LocalDirectionalTerms, fraction| {
        hybrid_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &spin_weights(&p),
            &DIRECTION,
            t,
            fraction,
        )
        .unwrap()
    };
    let full = get(&t, 1.);
    let hybrid = get(&t, 0.25);
    let eri = MdEngine
        .eri_dense(&ctx, &basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    assert!((hybrid.value - full.value - 0.375 * eri[0]).abs() < 2e-12);
    assert!((hybrid.derivative - full.derivative).abs() < 2e-12);
    t.hamiltonian.nuclear_repulsion += 3.25;
    t.nuclear_repulsion_derivative -= 0.125;
    let replaced = get(&t, 0.25);
    assert!((replaced.value - hybrid.value - 3.25).abs() < 2e-12);
    assert!((replaced.derivative - hybrid.derivative + 0.125).abs() < 2e-12);
}

#[test]
fn malformed_fractions_weights_models_and_seeds_are_refused() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let p = weights(basis.n_functions());
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    for fraction in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            hybrid_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &spin_weights(&p),
                &DIRECTION,
                &t,
                fraction
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    for matrix in 0..3 {
        for case in 0..3 {
            let mut bad = p.clone();
            match case {
                0 => bad[matrix] = Matrix::square(1),
                1 => bad[matrix].set(0, 0, f64::NAN),
                _ => bad[matrix].set(0, 1, 1.),
            }
            assert_eq!(
                hybrid_model_lagrangian(
                    &ctx,
                    &mol,
                    &basis,
                    &spin_weights(&bad),
                    &DIRECTION,
                    &t,
                    0.25
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
    }
    for case in 0..6 {
        let mut bad = ecp::LocalDirectionalTerms {
            hamiltonian: t.hamiltonian.clone(),
            attraction_derivative: t.attraction_derivative.clone(),
            nuclear_repulsion_derivative: t.nuclear_repulsion_derivative,
        };
        match case {
            0 => bad.hamiltonian.attraction.set(0, 0, f64::NAN),
            1 => bad.hamiltonian.attraction.set(0, 1, 1.),
            2 => bad.attraction_derivative = Matrix::square(1),
            3 => bad.attraction_derivative.set(0, 1, 1.),
            4 => bad.nuclear_repulsion_derivative = f64::INFINITY,
            _ => bad.hamiltonian.nuclear_repulsion = f64::NAN,
        }
        assert_eq!(
            hybrid_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &spin_weights(&p),
                &DIRECTION,
                &bad,
                0.25
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    for direction in [vec![], vec![[f64::NAN; 3]; 2]] {
        assert_eq!(
            hybrid_model_lagrangian(&ctx, &mol, &basis, &spin_weights(&p), &direction, &t, 0.25)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_ancestor_admission_cancellation_and_overflow_release_memory() {
    let ctx = Ctx::new().with_memory_limit(16 << 20);
    let (mol, basis, model) = fixture(false, false);
    let p = weights(basis.n_functions());
    let t = terms(&Ctx::new(), &mol, &basis, &model, &DIRECTION);
    let run = |ctx: &Ctx, p: &[Matrix<f64>; 3]| {
        hybrid_model_lagrangian(ctx, &mol, &basis, &spin_weights(p), &DIRECTION, &t, 0.25)
    };
    run(&ctx, &p).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    for limit in [1, (16 << 20) - 1] {
        let short = Ctx::new().with_memory_limit(limit);
        assert_eq!(run(&short, &p).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), 0);
    }
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(run(&ctx, &p).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    let root = Ctx::new().with_memory_limit(16 << 20);
    let child = root.child("hybrid-model-test");
    let held = Reservation::new(&root, 1 << 20).unwrap();
    assert_eq!(run(&child, &p).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(child.memory().used(), 1 << 20);
    assert_eq!(root.memory().used(), 1 << 20);
    drop(held);
    let funded = root
        .child("funded-hybrid-model-test")
        .reserve_memory(16 << 20)
        .unwrap();
    run(&funded, &p).unwrap();
    assert_eq!(funded.memory().used(), 0);
    assert_eq!(root.memory().used(), 16 << 20);
    drop(funded);
    assert_eq!(root.memory().used(), 0);
    for sum_overflows in [false, true] {
        let mut huge = p.clone();
        huge[0].set(0, 0, f64::MAX);
        if sum_overflows {
            huge[1].set(0, 0, f64::MAX);
        }
        assert_eq!(run(&ctx, &huge).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx, &p).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}
