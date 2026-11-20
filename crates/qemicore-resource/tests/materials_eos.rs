//! The Birch–Murnaghan fit and the Δ, ε and ν measures of
//! `materials::eos`, against closed forms and an independent quadrature.
//!
//! - The fit is held to noise-free Birch–Murnaghan data, which it must
//!   recover to rounding because the form is exactly a cubic in `V^{−2/3}`.
//! - Δ and ε are evaluated by the module with a Gauss–Legendre rule; here
//!   the same integrals are done by composite Simpson quadrature, a different
//!   rule at a different set of points.
//! - ε's transcribed asymmetry (both spreads centred on the first curve's
//!   mean) is checked by computing both centrings by quadrature.
#![allow(
    clippy::float_cmp,
    reason = "exact zeros of identical equations of state are compared exactly"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::materials::eos::{
    self, ANGSTROM_PER_BOHR, BirchMurnaghan, EV_PER_HARTREE, MAX_POINTS,
};

/// Composite Simpson rule with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * f(a + h * i as f64);
    }
    sum * h / 3.0
}

fn silicon_like() -> BirchMurnaghan {
    BirchMurnaghan::new(20.45, 0.5506, 4.30).unwrap()
}

fn perturbed() -> BirchMurnaghan {
    BirchMurnaghan::new(20.62, 0.5203, 4.55).unwrap()
}

fn points(eos: &BirchMurnaghan, offset: f64, count: usize) -> Vec<(f64, f64)> {
    (0..count)
        .map(|i| {
            let v = eos.volume * (0.94 + 0.12 * i as f64 / (count - 1) as f64);
            (v, offset + eos.energy(v))
        })
        .collect()
}

#[test]
fn noise_free_birch_murnaghan_points_are_recovered_to_rounding() {
    for truth in [
        silicon_like(),
        perturbed(),
        BirchMurnaghan::new(5.58, 2.06, 4.32).unwrap(),
        BirchMurnaghan::new(37.1, 0.048, 3.69).unwrap(),
    ] {
        let fit = eos::fit(&points(&truth, -123.456, 7)).unwrap();
        assert!(
            (fit.eos.volume / truth.volume - 1.0).abs() < 1e-10,
            "{fit:?}"
        );
        assert!(
            (fit.eos.bulk_modulus / truth.bulk_modulus - 1.0).abs() < 1e-8,
            "{fit:?}"
        );
        assert!(
            (fit.eos.bulk_derivative - truth.bulk_derivative).abs() < 1e-6,
            "{fit:?}"
        );
        assert!((fit.minimum_energy + 123.456).abs() < 1e-10);
        assert!(fit.residual_rms < 1e-10);
        assert_eq!(fit.points, 7);
    }
    // Four points determine the cubic.
    let four = eos::fit(&points(&silicon_like(), 0.0, 4)).unwrap();
    assert!((four.eos.volume / 20.45 - 1.0).abs() < 1e-10);
}

#[test]
fn delta_is_the_rms_energy_difference_over_six_percent_of_the_mean_volume() {
    let (a, b) = (perturbed(), silicon_like());
    let mean = 0.5 * (a.volume + b.volume);
    let (vi, vf) = (0.94 * mean, 1.06 * mean);
    assert_eq!(eos::window(&a, &b), (vi, vf));
    let integral = simpson(|v| (a.energy(v) - b.energy(v)).powi(2), vi, vf, 4000);
    let quadrature = 1000.0 * (integral / (vf - vi)).sqrt();
    let closed = eos::delta(&a, &b);
    assert!(
        (closed / quadrature - 1.0).abs() < 1e-10,
        "{closed} vs {quadrature}"
    );
    // Symmetric, and zero for one curve.
    assert!((eos::delta(&b, &a) - closed).abs() < 1e-12 * closed);
    assert_eq!(eos::delta(&a, &a), 0.0);
    // A few meV/atom for a 0.8 % volume and 6 % modulus change: the scale
    // Δ is designed to resolve.
    assert!(closed > 0.5 && closed < 20.0, "{closed}");
}

#[test]
fn epsilon_centres_both_spreads_on_the_first_curve_as_the_acwf_script_does() {
    let (a, b) = (perturbed(), silicon_like());
    let (vi, vf) = eos::window(&a, &b);
    let n = 4000;
    let width = vf - vi;
    let mean_a = simpson(|v| a.energy(v), vi, vf, n) / width;
    let mean_b = simpson(|v| b.energy(v), vi, vf, n) / width;
    let difference = simpson(|v| (a.energy(v) - b.energy(v)).powi(2), vi, vf, n);
    let spread = |e: &BirchMurnaghan, m: f64| simpson(|v| (e.energy(v) - m).powi(2), vi, vf, n);
    let transcribed = (difference / (spread(&a, mean_a) * spread(&b, mean_a)).sqrt()).sqrt();
    let symmetric = (difference / (spread(&a, mean_a) * spread(&b, mean_b)).sqrt()).sqrt();
    let closed = eos::epsilon(&a, &b);
    assert!(
        (closed / transcribed - 1.0).abs() < 1e-10,
        "{closed} vs {transcribed}"
    );
    // The asymmetry is real but second order: the symmetric centring differs,
    // and so does the swapped argument order, by far less than ε itself.
    assert!((closed - symmetric).abs() > 0.0);
    assert!((closed - symmetric).abs() < 1e-2 * closed);
    let swapped = eos::epsilon(&b, &a);
    assert!(swapped != closed && (swapped - closed).abs() < 1e-2 * closed);
    assert_eq!(eos::epsilon(&a, &a), 0.0);
}

#[test]
fn nu_is_the_weighted_length_of_the_symmetric_relative_differences() {
    let a = BirchMurnaghan::new(20.0, 0.5, 4.0).unwrap();
    let b = BirchMurnaghan::new(21.0, 0.6, 5.0).unwrap();
    // 2(a − b)/(a + b) for V₀, B₀, B₁; weights 1, 1/20, 1/400; prefactor 100.
    let dv: f64 = -2.0 / 41.0;
    let db0: f64 = -0.2 / 1.1;
    let db1: f64 = -2.0 / 9.0;
    let by_hand = 100.0 * (dv * dv + (db0 / 20.0).powi(2) + (db1 / 400.0).powi(2)).sqrt();
    assert!((eos::nu(&a, &b) - by_hand).abs() < 1e-12);
    assert_eq!(eos::nu(&a, &a), 0.0);
    assert!((eos::nu(&b, &a) - by_hand).abs() < 1e-12);
}

#[test]
fn the_comparison_fits_then_measures_and_is_independent_of_the_energy_zero() {
    let ctx = Ctx::new();
    let reference = silicon_like();
    let computed = points(&perturbed(), -3.9e3, 7);
    let comparison = eos::run(&ctx, &computed, &reference).unwrap();
    assert!((comparison.delta - eos::delta(&perturbed(), &reference)).abs() < 1e-6);
    assert!((comparison.epsilon - eos::epsilon(&perturbed(), &reference)).abs() < 1e-8);
    assert!((comparison.nu - eos::nu(&perturbed(), &reference)).abs() < 1e-8);
    ctx.cancel_token().cancel();
    assert!(matches!(
        eos::run(&ctx, &computed, &reference),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn malformed_points_and_parameters_are_refused() {
    let good = points(&silicon_like(), 0.0, 7);
    let invalid = |r: qemicore_common::Result<eos::Fit>| {
        assert!(matches!(r, Err(QError::InvalidInput { .. })), "{r:?}");
    };
    invalid(eos::fit(&good[..3]));
    invalid(eos::fit(&vec![(1.0, 0.0); MAX_POINTS + 1]));
    let mut nan = good.clone();
    nan[2].1 = f64::NAN;
    invalid(eos::fit(&nan));
    let mut negative = good.clone();
    negative[0].0 = -1.0;
    invalid(eos::fit(&negative));
    let mut repeated = good.clone();
    repeated[3].0 = repeated[2].0;
    invalid(eos::fit(&repeated));

    let numeric = |r: qemicore_common::Result<eos::Fit>| {
        assert!(matches!(r, Err(QError::Numeric { .. })), "{r:?}");
    };
    // All points on the compressed side: the minimum is outside them.
    let eos_ = silicon_like();
    let compressed: Vec<(f64, f64)> = (0..7)
        .map(|i| {
            let v = eos_.volume * (0.80 + 0.01 * f64::from(i));
            (v, eos_.energy(v))
        })
        .collect();
    numeric(eos::fit(&compressed));
    // A maximum, not a minimum.
    let concave: Vec<(f64, f64)> = good.iter().map(|&(v, e)| (v, -e)).collect();
    numeric(eos::fit(&concave));

    for (v, b, b1) in [
        (0.0, 0.5, 4.0),
        (f64::NAN, 0.5, 4.0),
        (20.0, 0.0, 4.0),
        (20.0, -1.0, 4.0),
        (20.0, 0.5, f64::INFINITY),
    ] {
        assert!(matches!(
            BirchMurnaghan::new(v, b, b1),
            Err(QError::InvalidInput { .. })
        ));
    }
}

#[test]
fn the_unit_constants_are_those_of_the_common_layer() {
    use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_EV};
    assert!((EV_PER_HARTREE * HARTREE_PER_EV - 1.0).abs() < 1e-15);
    assert!((ANGSTROM_PER_BOHR * BOHR_PER_ANGSTROM - 1.0).abs() < 1e-15);
}
