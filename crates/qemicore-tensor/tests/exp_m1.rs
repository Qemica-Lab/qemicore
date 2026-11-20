//! Stable values and nested derivatives for the thermal-factor primitive.
use qemicore_tensor::dual::{Dual, HyperDual, Real};

#[test]
fn small_arguments_and_signed_zero_preserve_the_standard_value_channel() {
    for x in [-1e-16_f64, -1e-30, -0., 0., 1e-30, 1e-16, 0.5, -50.] {
        let y = Dual::variable(x).exp_m1();
        assert_eq!(y.value.to_bits(), x.exp_m1().to_bits());
        assert_eq!(y.derivative.to_bits(), x.exp().to_bits());
        if x.abs() < 1e-20 {
            assert_eq!(y.value.to_bits(), x.to_bits());
        }
    }
}

#[test]
fn negative_tail_derivative_does_not_reconstruct_exp_from_rounded_expm1() {
    let x = -50_f64;
    assert_eq!((x.exp_m1() + 1.).to_bits(), 0_f64.to_bits());
    let y = HyperDual::directions(x, 1., 1.).exp_m1();
    assert_eq!(y.value.value.to_bits(), x.exp_m1().to_bits());
    for derivative in [
        y.value.derivative,
        y.derivative.value,
        y.derivative.derivative,
    ] {
        assert_eq!(derivative.to_bits(), x.exp().to_bits());
        assert!(derivative > 0.);
    }
}

#[test]
fn nested_directions_include_input_curvature_and_match_numerical_derivatives() {
    for x in [-2_f64, -1e-20, 0., 0.7] {
        let mut seed = HyperDual::directions(x, 0.3, -0.8);
        seed.derivative.derivative = 0.4;
        let y = seed.exp_m1();
        let expected = (0.3 * -0.8 + 0.4) * x.exp();
        assert!((y.derivative.derivative - expected).abs() < 1e-14);
        let h = 1e-5;
        let numerical = ((x + h).exp_m1() - (x - h).exp_m1()) / (2. * h);
        assert!((Dual::variable(x).exp_m1().derivative - numerical).abs() < 1e-9);
    }
}
