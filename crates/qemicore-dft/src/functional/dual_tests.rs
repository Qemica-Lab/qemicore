//! Independent checks of nested differentiation; no chemistry runtime needed.

use super::dual::{DensityScalar, Dual, VARIABLES};
use qemicore_tensor::dual::{Dual as Directional, Real};

fn seed(values: [f64; VARIABLES], direction: [f64; VARIABLES]) -> [Dual<Directional>; VARIABLES] {
    std::array::from_fn(|i| {
        Dual::variable(
            Directional {
                value: values[i],
                derivative: direction[i],
            },
            i,
        )
    })
}

fn expression<T: DensityScalar>(x: [Dual<T>; VARIABLES]) -> Dual<T> {
    x[0] * x[1] + x[2] * x[3] / x[4]
}

#[test]
fn nested_product_and_quotient_match_an_independent_hessian() {
    let values = [0.7, 1.3, 2.1, 0.4, 1.7];
    let [a, b, c, d, e] = values;
    let gradient = [b, a, d / e, c / e, -c * d / (e * e)];
    let hessian = [
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0 / e, -d / (e * e)],
        [0.0, 0.0, 1.0 / e, 0.0, -c / (e * e)],
        [
            0.0,
            0.0,
            -d / (e * e),
            -c / (e * e),
            2.0 * c * d / (e * e * e),
        ],
    ];
    for direction in [
        [0.2, -0.3, 0.7, -0.9, 0.4],
        [0.0; VARIABLES],
        [1.0; VARIABLES],
    ] {
        let result = expression(seed(values, direction));
        let mut energy_slope = 0.0;
        for i in 0..VARIABLES {
            energy_slope += gradient[i] * direction[i];
            let mut expected = 0.0;
            for (entry, delta) in hessian[i].iter().zip(direction) {
                expected += entry * delta;
            }
            assert!((result.partials[i].value - gradient[i]).abs() < 2e-15);
            assert!((result.partials[i].derivative - expected).abs() < 2e-15);
        }
        assert!((result.value.derivative - energy_slope).abs() < 2e-15);
    }
}

#[test]
fn nested_elementary_functions_match_closed_form_second_derivatives() {
    for x in [0.05_f64, 0.7, 2.5, 9.0] {
        let variable = Dual::variable(Directional::variable(x), 0);
        let cases = [
            (variable.powf(1.7), 1.7 * 0.7 * x.powf(-0.3)),
            (variable.exp(), x.exp()),
            (variable.ln(), -1.0 / (x * x)),
            (variable.sqrt(), -0.25 / x.powf(1.5)),
            (variable.asinh(), -x / (1.0 + x * x).powf(1.5)),
        ];
        for (result, expected) in cases {
            assert!(
                (result.partials[0].derivative - expected).abs() < 2e-14 * expected.abs().max(1.0),
                "x={x}: {} versus {expected}",
                result.partials[0].derivative
            );
            assert!(
                result.partials[1..]
                    .iter()
                    .all(|p| *p == Directional::constant(0.0))
            );
        }
    }
}

#[test]
fn nesting_preserves_value_and_first_partial_bits() {
    fn operations<T: DensityScalar>(x: Dual<T>, y: Dual<T>) -> [Dual<T>; 9] {
        [
            x + y,
            x - y,
            x * y,
            x / y,
            -x,
            x.powf(1.7),
            x.exp(),
            x.ln(),
            x.asinh(),
        ]
    }
    for (x, y) in [(0.7_f64, 1.3_f64), (2.5, 0.4), (0.05, 9.0)] {
        let plain = operations(Dual::variable(x, 0), Dual::variable(y, 1));
        for direction in [[0.0, 0.0], [1.0, 0.0], [-0.7, 0.9]] {
            let nested = operations(
                Dual::variable(
                    Directional {
                        value: x,
                        derivative: direction[0],
                    },
                    0,
                ),
                Dual::variable(
                    Directional {
                        value: y,
                        derivative: direction[1],
                    },
                    1,
                ),
            );
            for (p, n) in plain.iter().zip(nested) {
                assert_eq!(p.value.to_bits(), n.value.value.to_bits());
                for (a, b) in p.partials.iter().zip(n.partials) {
                    assert_eq!(a.to_bits(), b.value.to_bits());
                }
            }
        }
    }
}

#[test]
fn existing_zero_branch_conventions_survive_nesting() {
    const CONSTANT: Dual = Dual::constant(3.0);
    const NESTED: Dual<Directional> = Dual::constant(Directional::constant(3.0));
    // These are the existing screened graph's conventions, not a statement
    // that fractional powers have ordinary derivatives at zero. In particular
    // a physical GGA kernel needs the zero-gradient limit of the whole formula.
    for direction in [0.0, 1.0, -1.0] {
        let zero = Dual::variable(
            Directional {
                value: 0.0,
                derivative: direction,
            },
            0,
        );
        for result in [zero.powf(4.0 / 3.0), zero.powf(-1.0 / 3.0), zero.sqrt()] {
            assert_eq!(result.value, Directional::constant(0.0));
            assert!(
                result
                    .partials
                    .iter()
                    .all(|p| *p == Directional::constant(0.0))
            );
        }
    }
    assert_eq!(CONSTANT.value.to_bits(), NESTED.value.value().to_bits());
    assert_eq!(std::mem::size_of::<Dual>(), 6 * std::mem::size_of::<f64>());
    assert_eq!(
        std::mem::size_of::<Dual<Directional>>(),
        12 * std::mem::size_of::<f64>()
    );
}

#[test]
fn local_potential_elementary_functions_keep_bits_and_closed_form_derivatives() {
    for x in [-9.0_f64, -0.7, 0.05, 0.7, 2.5, 9.0] {
        let input = Directional {
            value: x,
            derivative: 0.3,
        };
        let cube = input.cbrt();
        assert_eq!(cube.value.to_bits(), x.cbrt().to_bits());
        let expected = 0.3 / (3.0 * x.cbrt() * x.cbrt());
        assert!((cube.derivative - expected).abs() < 1e-14 * expected.abs().max(1.0));
        let atan = input.atan();
        assert_eq!(atan.value.to_bits(), x.atan().to_bits());
        assert!((atan.derivative - 0.3 / (1.0 + x * x)).abs() < 1e-14);
    }
    assert_eq!(
        Directional::constant(0.0).cbrt(),
        Directional::constant(0.0)
    );
    assert!(Directional::variable(0.0).cbrt().derivative.is_infinite());
}
