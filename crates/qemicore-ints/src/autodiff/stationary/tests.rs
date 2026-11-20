use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dual::Dual;

fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.2, 0.3, 1.7)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
fn matrix(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}

#[test]
fn supplied_core_scaled_spin_exchange_and_pulay_match_independent_four_index_contraction() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let a = matrix([0.7, 0.2, 0.2, 0.3]);
    let b = matrix([0.4, -0.1, -0.1, 0.6]);
    let w = matrix([-0.8, 0.1, 0.1, -0.3]);
    let h = matrix([-2.1, 0.4, 0.4, -0.9]);
    let dh = matrix([0.3, -0.2, -0.2, 0.1]);
    let weights = Weights {
        alpha: &a,
        beta: &b,
        weighted: &w,
    };
    let core = seeded_core(&h, &dh);
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            [a.position.x, a.position.y, a.position.z].map(|x| Dual {
                value: x,
                derivative: if i == 1 { 0.2 } else { 0. },
            })
        })
        .collect();
    let got = hf_lagrangian(
        &ctx,
        &mol,
        &basis,
        &weights,
        &core,
        Dual {
            value: 1.2,
            derivative: 0.7,
        },
        &positions,
    )
    .unwrap();
    let hf = got;
    for exact_exchange in [0., 0.25, 1.] {
        let got = hybrid_lagrangian(
            &ctx,
            &mol,
            &basis,
            &weights,
            &core,
            Dual {
                value: 1.2,
                derivative: 0.7,
            },
            &positions,
            exact_exchange,
        )
        .unwrap();
        if exact_exchange.to_bits() == 1_f64.to_bits() {
            assert_eq!(got, hf);
        }
        let oracle = |step| {
            independent_contraction(
                &ctx,
                &mol,
                &basis,
                &weights,
                (&h, &dh),
                step,
                exact_exchange,
            )
        };
        assert!((got.value - oracle(0.)).abs() < 1e-12);
        for step in [2e-4, 1e-4] {
            assert!((got.derivative - (oracle(step) - oracle(-step)) / (2. * step)).abs() < 1e-7);
        }
    }
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            hybrid_lagrangian(
                &ctx,
                &mol,
                &basis,
                &weights,
                &core,
                Dual {
                    value: 1.2,
                    derivative: 0.7
                },
                &positions,
                bad
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn seeded_core(value: &Matrix<f64>, derivative: &Matrix<f64>) -> Matrix<Dual> {
    let mut core = Matrix::square(2);
    for i in 0..2 {
        for j in 0..2 {
            core.set(
                i,
                j,
                Dual {
                    value: value.get(i, j),
                    derivative: derivative.get(i, j),
                },
            );
        }
    }
    core
}

// Independent dense value contraction; the production kernel streams dual ERIs.
fn independent_contraction(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &Weights<'_>,
    core: (&Matrix<f64>, &Matrix<f64>),
    step: f64,
    exact_exchange: f64,
) -> f64 {
    let (a, b, w) = (weights.alpha, weights.beta, weights.weighted);
    let (h, dh) = core;
    let mut moved = basis.clone();
    for shell in &mut moved.shells {
        if shell.atom == 1 {
            shell.center.x += 0.2 * step;
            shell.center.y += 0.2 * step;
            shell.center.z += 0.2 * step;
        }
    }
    let s = MdEngine
        .one_electron(
            ctx,
            mol,
            &moved,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let eri = MdEngine
        .eri_dense(ctx, &moved, Screening::default(), Derivative::Value)
        .unwrap();
    let mut result = 1.2 + 0.7 * step;
    for i in 0..2 {
        for j in 0..2 {
            result += (a.get(i, j) + b.get(i, j)) * (h.get(i, j) + step * dh.get(i, j))
                - w.get(i, j) * s.get(i, j);
            for k in 0..2 {
                for l in 0..2 {
                    let gamma = 0.5
                        * ((a.get(i, j) + b.get(i, j)) * (a.get(k, l) + b.get(k, l))
                            - exact_exchange * a.get(i, k) * a.get(j, l)
                            - exact_exchange * b.get(i, k) * b.get(j, l));
                    result += gamma * eri[((i * 2 + j) * 2 + k) * 2 + l];
                }
            }
        }
    }
    result
}

#[test]
fn rejects_nonfinite_derivative_channels_in_core_nuclei_and_positions() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let m = Matrix::identity(2);
    let weights = Weights {
        alpha: &m,
        beta: &m,
        weighted: &m,
    };
    let zero = Dual {
        value: 0.,
        derivative: 0.,
    };
    let core = Matrix::square(2);
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .map(|a| {
            [a.position.x, a.position.y, a.position.z].map(|value| Dual {
                value,
                derivative: 0.,
            })
        })
        .collect();
    for case in 0..4 {
        let mut c = core.clone();
        let mut p = positions.clone();
        let mut n = zero;
        match case {
            0 => c.set(
                0,
                0,
                Dual {
                    value: 0.,
                    derivative: f64::NAN,
                },
            ),
            1 => n.derivative = f64::INFINITY,
            2 => p[0][0].derivative = f64::NAN,
            _ => c.set(
                0,
                1,
                Dual {
                    value: 0.,
                    derivative: 1.,
                },
            ),
        }
        assert_eq!(
            hf_lagrangian(&ctx, &mol, &basis, &weights, &c, n, &p)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let low = Ctx::new().with_memory_limit((16 << 20) - 1);
    assert_eq!(
        hf_lagrangian(&low, &mol, &basis, &weights, &core, zero, &positions)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        hf_lagrangian(&ctx, &mol, &basis, &weights, &core, zero, &positions)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

/// He–H with the hydrogen displaced by `step` along the test direction, and
/// the supplied core and nuclear scalar moved linearly with it.
fn displaced(step: f64) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new(
                "H",
                Point::bohr(0.2 + 0.2 * step, 0.3 - 0.1 * step, 1.7 + 0.3 * step),
            )
            .unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

const DIRECTION: [f64; 3] = [0.2, -0.1, 0.3];

/// The first tangent of the hybrid functional along [`DIRECTION`] at a
/// displaced geometry, with the supplied core and nuclear scalar on the same
/// line.
fn first_tangent(
    ctx: &Ctx,
    weights: &Weights<'_>,
    core: (&Matrix<f64>, &Matrix<f64>),
    step: f64,
    exact_exchange: f64,
) -> Dual {
    let (mol, basis) = displaced(step);
    let (h, dh) = core;
    let mut moved = Matrix::square(2);
    for i in 0..2 {
        for j in 0..2 {
            moved.set(
                i,
                j,
                Dual {
                    value: h.get(i, j) + step * dh.get(i, j),
                    derivative: dh.get(i, j),
                },
            );
        }
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(atom, p)| {
            let x = [p.position.x, p.position.y, p.position.z];
            std::array::from_fn(|axis| Dual {
                value: x[axis],
                derivative: if atom == 1 { DIRECTION[axis] } else { 0. },
            })
        })
        .collect();
    let nuclear = Dual {
        value: 1.2 + 0.7 * step,
        derivative: 0.7,
    };
    hybrid_lagrangian(
        ctx,
        &mol,
        &basis,
        weights,
        &moved,
        nuclear,
        &positions,
        exact_exchange,
    )
    .unwrap()
}

/// The second order the public entry points admit, against a central
/// difference of the first whose error is read off the step: halving it
/// divides the truncation by four, so the change between the two differences
/// is three times what the finer one still carries, and the first tangent's
/// own rounding is a few ulps of its size divided by the step.
#[test]
fn second_directional_derivative_matches_a_step_derived_difference_of_the_first() {
    use qemicore_tensor::dual::HyperDual;
    let ctx = Ctx::new();
    let a = matrix([0.7, 0.2, 0.2, 0.3]);
    let b = matrix([0.4, -0.1, -0.1, 0.6]);
    let w = matrix([-0.8, 0.1, 0.1, -0.3]);
    let h = matrix([-2.1, 0.4, 0.4, -0.9]);
    let dh = matrix([0.3, -0.2, -0.2, 0.1]);
    let weights = Weights {
        alpha: &a,
        beta: &b,
        weighted: &w,
    };
    let first = |step: f64, exact_exchange: f64| {
        first_tangent(&ctx, &weights, (&h, &dh), step, exact_exchange)
    };
    let (mol, basis) = displaced(0.);
    let mut core = Matrix::square(2);
    for i in 0..2 {
        for j in 0..2 {
            core.set(
                i,
                j,
                HyperDual::directions(h.get(i, j), dh.get(i, j), dh.get(i, j)),
            );
        }
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(atom, p)| {
            let x = [p.position.x, p.position.y, p.position.z];
            std::array::from_fn(|axis| {
                let seed = if atom == 1 { DIRECTION[axis] } else { 0. };
                HyperDual::directions(x[axis], seed, seed)
            })
        })
        .collect();
    for exact_exchange in [0., 0.25, 1.] {
        let nested = hybrid_lagrangian(
            &ctx,
            &mol,
            &basis,
            &weights,
            &core,
            HyperDual::directions(1.2, 0.7, 0.7),
            &positions,
            exact_exchange,
        )
        .unwrap();
        let here = first(0., exact_exchange);
        assert_eq!(nested.value.value.to_bits(), here.value.to_bits());
        assert_eq!(nested.value.derivative.to_bits(), here.derivative.to_bits());
        let step = 1e-3;
        let difference = |h: f64| {
            (first(h, exact_exchange).derivative - first(-h, exact_exchange).derivative) / (2. * h)
        };
        let (fine, coarse) = (difference(step), difference(2. * step));
        let allowed =
            (coarse - fine).abs() + 64. * f64::EPSILON * here.derivative.abs().max(1.) / step;
        let second = nested.derivative.derivative;
        assert!(
            allowed < 1e-5 * second.abs().max(1.),
            "the step leaves a vacuous test: {allowed:e}"
        );
        assert!(
            (second - fine).abs() <= allowed,
            "exchange {exact_exchange}: {second} != {fine} (allowed {allowed:e})"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// One nesting level above the Boys certificate both public entry points
/// return the refusal, by name, before any input is inspected: the repulsion
/// integrals would come back three digits short at third order, and the
/// ladder that knows it has no error channel of its own.
#[test]
fn a_third_order_scalar_is_refused_by_name_before_any_input_is_inspected() {
    use qemicore_tensor::dual::HyperDual;
    type Third = Dual<HyperDual>;
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let m = Matrix::identity(2);
    let weights = Weights {
        alpha: &m,
        beta: &m,
        weighted: &m,
    };
    let constant = |x: f64| Dual::constant(HyperDual::directions(x, 0., 0.));
    let mut core = Matrix::square(2);
    for i in 0..2 {
        core.set(i, i, constant(-1.));
    }
    let positions: Vec<[Third; 3]> = mol
        .atoms
        .iter()
        .map(|p| {
            [p.position.x, p.position.y, p.position.z].map(|x| Dual {
                value: HyperDual::directions(x, 1., 1.),
                derivative: HyperDual::directions(1., 0., 0.),
            })
        })
        .collect();
    let refusals = [
        hf_lagrangian(
            &ctx,
            &mol,
            &basis,
            &weights,
            &core,
            constant(1.),
            &positions,
        )
        .unwrap_err(),
        hybrid_lagrangian(
            &ctx,
            &mol,
            &basis,
            &weights,
            &core,
            constant(1.),
            &positions,
            0.25,
        )
        .unwrap_err(),
        // A request that is also malformed is still refused for its order.
        hybrid_lagrangian(
            &ctx,
            &mol,
            &basis,
            &weights,
            &core,
            constant(1.),
            &positions[..1],
            f64::NAN,
        )
        .unwrap_err(),
    ];
    for refused in refusals {
        assert_eq!(refused.code(), "UNSUPPORTED");
        let text = refused.to_string();
        assert!(text.contains("derivative order 3"), "{text}");
        assert!(
            text.contains("qemicore_ints::boys::boys_ladder_real_into"),
            "{text}"
        );
        assert!(text.contains("through derivative order 2"), "{text}");
    }
    assert_eq!(ctx.memory().used(), 0);
}
