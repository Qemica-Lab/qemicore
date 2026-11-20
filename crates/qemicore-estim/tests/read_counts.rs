//! `pauli_estimation::read_counts`: an observable diagonal in the measured
//! basis read from a histogram counted elsewhere.
#![allow(
    clippy::float_cmp,
    reason = "exact parities and constants are compared to the bit"
)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::measure;
use qemicore_estim::pauli_estimation::{self, MIN_GROUP_SHOTS};
use qemicore_ops::Complex;
use qemicore_sim::statevector::Statevector;

/// A Bell-pair histogram: `Z0 Z1` is +1 on every shot, so exactly one with no
/// error bar; `Z0` is the sample mean of `±1` with `√((1 − m²)/(N − 1))`, the
/// figure `qemicore_interop::hardware::Outcomes::parity` reports.
#[test]
fn a_bell_histogram_reads_as_its_parities() {
    let histogram = [(0b00, 497), (0b11, 503)];
    let zz = pauli_estimation::read_counts(0.0, &[(0b11, 1.0)], &histogram).unwrap();
    assert_eq!(zz.value, 1.0);
    assert_eq!(zz.standard_error, 0.0);
    let z0 = pauli_estimation::read_counts(0.0, &[(0b01, 1.0)], &histogram).unwrap();
    let mean = (497.0 - 503.0) / 1000.0;
    assert!((z0.value - mean).abs() < 1e-15);
    let se = ((1.0 - mean * mean) / 999.0_f64).sqrt();
    assert!(
        (z0.standard_error - se).abs() < 1e-15,
        "{}",
        z0.standard_error
    );
    // A constant is added, not measured.
    let shifted = pauli_estimation::read_counts(-1.5, &[(0b11, 2.0)], &histogram).unwrap();
    assert_eq!(shifted.value, 0.5);
    assert_eq!(shifted.standard_error, 0.0);
}

/// On shots sampled from a two-qubit state, a weighted sum of correlated
/// `Z` strings is the per-shot sample mean, and its error bar is the per-shot
/// sample variance over `N`: covariance included, which summing the strings'
/// own variances would not give.
#[test]
fn correlated_terms_carry_their_covariance() {
    let ctx = Ctx::new();
    let amplitudes = [0.6, 0.2, -0.3, 0.71]
        .map(|a: f64| Complex::new(a, 0.0))
        .to_vec();
    let norm = amplitudes.iter().map(|a| a.re * a.re).sum::<f64>().sqrt();
    let state = Statevector::from_amplitudes(
        2,
        amplitudes
            .iter()
            .map(|a| Complex::new(a.re / norm, 0.0))
            .collect(),
    )
    .unwrap();
    let circuit = qemicore_qir::circuit::Circuit::new(2, 0).unwrap();
    let outcomes = measure::sample_after(&ctx, &state, &circuit, 5000, 17).unwrap();
    let terms = [(0b01, 0.5), (0b10, 0.3), (0b11, 0.2)];
    let value = |b: usize| {
        terms
            .iter()
            .map(|&(m, c)| c * measure::character(b, m))
            .sum::<f64>()
    };
    let n = outcomes.len() as f64;
    let mean = outcomes.iter().map(|&b| value(b)).sum::<f64>() / n;
    let variance = outcomes
        .iter()
        .map(|&b| (value(b) - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    let read = pauli_estimation::read_counts(0.25, &terms, &measure::histogram(outcomes)).unwrap();
    assert!((read.value - (0.25 + mean)).abs() < 1e-12);
    assert!((read.standard_error - (variance / n).sqrt()).abs() < 1e-12);
    // The independent-terms error bar is a different number here.
    let naive: f64 = terms.iter().map(|&(_, c)| c * c).sum::<f64>().sqrt() / n.sqrt();
    assert!((read.standard_error - naive).abs() > 1e-4);
}

#[test]
fn too_few_shots_a_repeated_outcome_and_a_non_finite_term_are_refused() {
    let invalid = |r: qemicore_common::Result<_>| match r {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    assert_eq!(MIN_GROUP_SHOTS, 2);
    assert_eq!(
        invalid(pauli_estimation::read_counts(0.0, &[(1, 1.0)], &[(0, 1)])),
        "pauli_estimation.histogram"
    );
    assert_eq!(
        invalid(pauli_estimation::read_counts(
            0.0,
            &[(1, 1.0)],
            &[(0, 3), (0, 4)]
        )),
        "pauli_estimation.histogram"
    );
    assert_eq!(
        invalid(pauli_estimation::read_counts(
            0.0,
            &[(1, f64::NAN)],
            &[(0, 3)]
        )),
        "pauli_estimation.terms"
    );
    // Zero counts are allowed and contribute nothing.
    let with_zero = pauli_estimation::read_counts(0.0, &[(1, 1.0)], &[(0, 3), (1, 0)]).unwrap();
    assert_eq!(with_zero.value, 1.0);
}
