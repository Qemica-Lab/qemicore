//! A model chemistry with a known correction: Morse against its harmonic
//! expansion.
//!
//! The high level is a Morse curve and the low level its harmonic expansion
//! at the minimum, so the correction `Δ(r)` and its slope are closed forms
//! evaluated here, and every error below is an error against the truth.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{Diatomic, SplitMix64, domain, draw};
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::descriptor::{self, Contract};
use qemicore_uq::learned::gp::{self, Hyper, Point};
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::train::{self, Gradients, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, Verdict};

const RANGE: (f64, f64) = (1.4, 3.0);

/// Largest error of a fit on `n` equispaced bond lengths, over a fine grid.
fn max_error(n: usize, gradients: bool) -> f64 {
    let lengths: Vec<[f64; 1]> = (0..n)
        .map(|i| [RANGE.0 + (RANGE.1 - RANGE.0) * i as f64 / (n - 1) as f64])
        .collect();
    let slopes: Vec<[f64; 1]> = lengths
        .iter()
        .map(|r| [Diatomic::high_slope(r[0]) - Diatomic::low_slope(r[0])])
        .collect();
    let along = [1.0];
    let points: Vec<Point<'_>> = lengths
        .iter()
        .zip(&slopes)
        .map(|(r, slope)| Point {
            features: r,
            value: Diatomic::delta(r[0]),
            directions: if gradients { &along } else { &[] },
            derivatives: if gradients { slope } else { &[] },
        })
        .collect();
    let fit = gp::run(
        &Ctx::new(),
        &points,
        &gp::Settings {
            kernel: Kernel::Matern52,
            hyper: Hyper::Fixed {
                length_scale: 1.0,
                nugget: 1e-12,
            },
        },
    )
    .expect("fit");
    (0..=400)
        .map(|i| RANGE.0 + (RANGE.1 - RANGE.0) * f64::from(i) / 400.0)
        .map(|r| (fit.predict(&[r]).expect("predict").mean - Diatomic::delta(r)).abs())
        .fold(0.0, f64::max)
}

/// The error falls with the training-set size at the kernel's rate.
///
/// A Matérn-5/2 interpolant of a function in its native space converges at
/// least as `h^ν = h^2.5` in the spacing `h` (Wendland, *Scattered Data
/// Approximation*, Cambridge, 2005), so each doubling of an equispaced set must
/// reduce the largest error by at least `2^2.5 ≈ 5.66`. The target here is
/// smoother than the native space and the measured factor is 6.6 to 7.9, an
/// order of about 3.
#[test]
fn the_error_falls_with_the_training_set_at_the_kernel_rate() {
    let sizes = [4, 8, 16, 32];
    let errors: Vec<f64> = sizes.iter().map(|&n| max_error(n, false)).collect();
    for (n, error) in sizes.iter().zip(&errors) {
        println!("energies only, n = {n:2}: max error {error:.3e} Ha");
    }
    for pair in errors.windows(2) {
        let factor = pair[0] / pair[1];
        assert!(
            factor >= 2.0_f64.powf(2.5),
            "a doubling reduced the error by {factor:.2}, less than 2^2.5"
        );
    }
}

/// With gradients the same configurations do the work of twice as many.
///
/// A gradient is one more number per configuration in one dimension, and
/// the measured effect is what that suggests: `n` configurations with
/// gradients are as accurate as `2n` without (within 20%), and at least five
/// times more accurate than `n` without. The asymptotic *order* is not
/// higher: both curves fall as about `h³`.
#[test]
fn gradients_do_the_work_of_a_doubled_training_set() {
    for n in [4, 8, 16] {
        let (plain, doubled, with) = (
            max_error(n, false),
            max_error(2 * n, false),
            max_error(n, true),
        );
        println!(
            "n = {n:2}: {plain:.3e} on energies, {with:.3e} with gradients, \
             {doubled:.3e} on {} energies",
            2 * n
        );
        assert!(with < 0.2 * plain, "n = {n}: {with:e} against {plain:e}");
        assert!(
            with < 1.2 * doubled,
            "n = {n}: {with:e} with gradients against {doubled:e} at twice the size"
        );
    }
}

/// The diatomic of the model chemistry, on the z axis, as the reference
/// descriptor sees it: charges 1 and 9.
fn described(index: usize, r: f64) -> Record {
    let descriptor = descriptor::run(
        &Ctx::new(),
        &[1.0, 9.0],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, r]],
        &descriptor::Settings {
            max_atoms: 2,
            jacobian: true,
        },
    )
    .expect("descriptor");
    // The energy depends on the bond length alone, so its Cartesian gradient
    // is the slope along z, with opposite signs on the two atoms.
    let cartesian = |slope: f64| vec![0.0, 0.0, -slope, 0.0, 0.0, slope];
    Record {
        id: format!("hf-{index}"),
        features: descriptor.features,
        low: Diatomic::low(r),
        high: Diatomic::high(r),
        gradients: Some(Gradients {
            low: cartesian(Diatomic::low_slope(r)),
            high: cartesian(Diatomic::high_slope(r)),
            jacobian: descriptor.jacobian.expect("jacobian"),
        }),
        elements: vec![1, 9],
        atoms: 2,
    }
}

fn mean_error(rung: &LearnedRung, lengths: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (index, &r) in lengths.iter().enumerate() {
        let features = described(index, r).features;
        let mean = rung.model().fit.predict(&features).expect("predict").mean;
        sum += (mean - Diatomic::delta(r)).abs();
    }
    sum / lengths.len() as f64
}

/// The whole path on the reference descriptor: Cartesian gradients mapped
/// through the Coulomb-eigenvalue Jacobian, the hyperparameter search, the
/// split and the calibration. The rung trained on gradients is the more
/// accurate one, and the four force components perpendicular to the bond,
/// whose Jacobian rows vanish, are counted as unused and not fitted.
#[test]
fn a_rung_trained_on_gradients_through_the_reference_descriptor_is_more_accurate() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64(42);
    let lengths = draw(&mut rng, 36, RANGE.0, RANGE.1);
    let set = TrainingSet {
        domain: domain(),
        descriptor: Contract {
            name: descriptor::NAME.into(),
            version: descriptor::VERSION,
            length: 2,
        },
        records: lengths
            .iter()
            .enumerate()
            .map(|(index, &r)| described(index, r))
            .collect(),
    };
    let train_with = |gradients: bool| {
        train::run(
            &ctx,
            &set,
            &train::Settings {
                gradients,
                held_out_fraction: 0.6,
                ..train::Settings::default()
            },
        )
        .expect("rung")
    };
    let (plain, with) = (train_with(false), train_with(true));
    assert_eq!(plain.model().training.count, 14);
    assert_eq!(plain.model().training.derivative_observations, 0);
    assert_eq!(with.model().training.derivative_observations, 2 * 14);
    assert_eq!(with.model().training.unused_derivative_rows, 4 * 14);
    assert_eq!(with.model().training.elements, vec![1, 9]);

    let probes = draw(&mut SplitMix64(7), 200, RANGE.0, RANGE.1);
    let (plain_error, with_error) = (mean_error(&plain, &probes), mean_error(&with, &probes));
    println!(
        "14 configurations, Coulomb descriptor: mean error {plain_error:.3e} Ha on energies, \
         {with_error:.3e} Ha with gradients; half-widths {:.3e} and {:.3e} Ha",
        plain.model().calibration.quantile,
        with.model().calibration.quantile
    );
    assert!(with_error < 0.5 * plain_error);
    assert!(with.model().calibration.quantile < plain.model().calibration.quantile);

    // Inside the range the rung answers, with an interval about its
    // correction; the truth is the closed form.
    let r = 2.05;
    let Verdict::Eligible(correction) = with.predict(&described(0, r).features).expect("predict")
    else {
        panic!("a bond length inside the training range was dropped");
    };
    assert!((correction.correction - Diatomic::delta(r)).abs() <= correction.half_width);
    assert!((correction.upper - correction.lower - 2.0 * correction.half_width).abs() < 1e-15);
}
