//! Readout-error mitigation, statistically, on counts with seeded flips.
//!
//! Each test samples outcomes from a known state, flips every bit with known
//! rates from a seeded stream, and compares the mitigated reading with the
//! exact expectation value from the state's Born distribution. Tolerances
//! are four reported standard errors: a false alarm has probability about
//! 6e-5 per comparison, and the seeds make every run the same.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::grouping;
use qemicore_estim::measure;
use qemicore_estim::observable::Observable;
use qemicore_estim::pauli_estimation;
use qemicore_estim::readout_mitigation::{
    self, AssignmentMatrix, BitError, GroupCounts, MAX_CONDITION_NUMBER, Mitigator, Model,
};
use qemicore_ops::Complex;
use qemicore_qir::circuit::Circuit;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use support::{h2, normalised};

const SIGMAS: f64 = 4.0;

/// Flip each bit of each outcome with the rates of `errors`, from `seed`.
fn flip(outcomes: &[usize], errors: &[BitError], seed: u64) -> Vec<(usize, u64)> {
    let mut rng = SplitMix64::new(seed);
    let flipped = outcomes
        .iter()
        .map(|&x| {
            let mut y = x;
            for (q, e) in errors.iter().enumerate() {
                let rate = if (x >> q) & 1 == 0 {
                    e.p1_given_0
                } else {
                    e.p0_given_1
                };
                if rng.next_f64() < rate {
                    y ^= 1 << q;
                }
            }
            y
        })
        .collect();
    measure::histogram(flipped)
}

fn three_qubit_state() -> Statevector {
    let raw = [0.55, 0.1, -0.2, 0.05, 0.3, -0.62, 0.15, 0.4].map(|a: f64| Complex::new(a, 0.0));
    normalised(3, &raw)
}

fn exact(state: &Statevector, terms: &[(u64, f64)]) -> f64 {
    let ctx = Ctx::new();
    let p = measure::distribution_after(&ctx, state, &Circuit::new(state.qubits(), 0).unwrap())
        .unwrap();
    p.iter()
        .enumerate()
        .map(|(x, p)| {
            p * terms
                .iter()
                .map(|&(m, c)| c * measure::character(x, m))
                .sum::<f64>()
        })
        .sum()
}

fn rates() -> Vec<BitError> {
    [(0.02, 0.07), (0.05, 0.11), (0.03, 0.04)]
        .map(|(e0, e1)| BitError {
            p1_given_0: e0,
            p0_given_1: e1,
            shots: None,
        })
        .to_vec()
}

/// Asymmetric per-bit flips: the tensored inverse recovers every parity and
/// a correlated sum of them within four standard errors, the raw reading
/// misses the larger ones by far more, and the inverse widens the error bar.
#[test]
fn tensored_mitigation_recovers_parities_under_known_flips() {
    let ctx = Ctx::new();
    let state = three_qubit_state();
    let shots = 40_000;
    let outcomes =
        measure::sample_after(&ctx, &state, &Circuit::new(3, 0).unwrap(), shots, 7).unwrap();
    let histogram = flip(&outcomes, &rates(), 11);
    let mitigator = Mitigator::new(Model::Tensored(rates())).unwrap();
    let sets: [&[(u64, f64)]; 5] = [
        &[(0b001, 1.0)],
        &[(0b110, 1.0)],
        &[(0b111, 1.0)],
        &[(0b011, 1.0)],
        &[(0b001, 0.4), (0b010, -0.7), (0b101, 0.3), (0b111, 0.25)],
    ];
    let mut raw_misses = 0;
    for terms in sets {
        let truth = exact(&state, terms);
        let reading = readout_mitigation::run(&mitigator, 0.0, terms, &histogram).unwrap();
        let se = reading.estimate.standard_error;
        assert!(
            (reading.estimate.value - truth).abs() < SIGMAS * se,
            "{terms:?}: mitigated {} ± {se}, exact {truth}",
            reading.estimate.value
        );
        if (reading.raw.value - truth).abs() > 5.0 * reading.raw.standard_error {
            raw_misses += 1;
        }
        let amplification = reading.amplification.unwrap();
        assert!(amplification > 1.0 && amplification <= reading.condition_number);
    }
    assert!(
        raw_misses >= 3,
        "the flips should bias the raw readings: {raw_misses}"
    );
}

/// Symmetric rates: the general form collapses to the raw parity over
/// `Π (1 − e0 − e1)`, to rounding.
#[test]
fn symmetric_rates_divide_the_raw_parity() {
    let histogram = [(0b00, 400), (0b01, 90), (0b10, 130), (0b11, 380)];
    let errors = vec![
        BitError {
            p1_given_0: 0.04,
            p0_given_1: 0.04,
            shots: None,
        },
        BitError {
            p1_given_0: 0.09,
            p0_given_1: 0.09,
            shots: None,
        },
    ];
    let mitigator = Mitigator::new(Model::Tensored(errors)).unwrap();
    let reading = readout_mitigation::run(&mitigator, 0.5, &[(0b11, 2.0)], &histogram).unwrap();
    let raw = pauli_estimation::read_counts(0.0, &[(0b11, 2.0)], &histogram).unwrap();
    let expected = 0.5 + raw.value / (0.92 * 0.82);
    assert!((reading.estimate.value - expected).abs() < 1e-14);
    assert!((reading.estimate.standard_error - raw.standard_error / (0.92 * 0.82)).abs() < 1e-14);
}

/// The full matrix built as a Kronecker product reads exactly what the
/// closed tensored form reads, value and error bar.
#[test]
fn a_kronecker_full_matrix_reproduces_the_tensored_reading() {
    let ctx = Ctx::new();
    let state = three_qubit_state();
    let outcomes =
        measure::sample_after(&ctx, &state, &Circuit::new(3, 0).unwrap(), 5000, 3).unwrap();
    let histogram = flip(&outcomes, &rates(), 5);
    let tensored = Mitigator::new(Model::Tensored(rates())).unwrap();
    let full = Mitigator::new(Model::Full(AssignmentMatrix::tensored(&rates()).unwrap())).unwrap();
    let terms = [(0b011, 0.6), (0b100, -0.2), (0b111, 0.9)];
    let a = readout_mitigation::run(&tensored, 0.1, &terms, &histogram).unwrap();
    let b = readout_mitigation::run(&full, 0.1, &terms, &histogram).unwrap();
    assert!((a.estimate.value - b.estimate.value).abs() < 1e-12);
    assert!((a.estimate.standard_error - b.estimate.standard_error).abs() < 1e-12);
    // Over all three bits the condition numbers agree too: ‖⊗M⁻¹‖₁ = Π‖M_q⁻¹‖₁.
    assert!((a.condition_number - b.condition_number).abs() < 1e-12);
}

/// Correlated misreads (bit 1 flips with bit 0 when both were prepared 1),
/// calibrated by preparing all four basis states: the full inverse
/// recovers the parities, and the calibration's own error is reported.
#[test]
fn a_counted_full_matrix_inverts_correlated_flips() {
    let ctx = Ctx::new();
    let raw = [0.7, -0.2, 0.3, 0.61].map(|a: f64| Complex::new(a, 0.0));
    let state = normalised(2, &raw);
    let mut rng = SplitMix64::new(23);
    let mut read = |x: usize| {
        let mut y = x;
        if rng.next_f64() < 0.04 {
            y ^= 1;
        }
        if x == 0b11 && rng.next_f64() < 0.12 {
            y ^= 0b11;
        }
        y
    };
    let calibration: Vec<Vec<(usize, u64)>> = (0..4)
        .map(|x| measure::histogram((0..20_000).map(|_| read(x)).collect()))
        .collect();
    let outcomes =
        measure::sample_after(&ctx, &state, &Circuit::new(2, 0).unwrap(), 40_000, 29).unwrap();
    let histogram = measure::histogram(outcomes.iter().map(|&x| read(x)).collect());
    let matrix = AssignmentMatrix::from_counts(2, &calibration).unwrap();
    let mitigator = Mitigator::new(Model::Full(matrix)).unwrap();
    for terms in [&[(0b01u64, 1.0)][..], &[(0b10, 1.0)], &[(0b11, 1.0)]] {
        let truth = exact(&state, terms);
        let reading = readout_mitigation::run(&mitigator, 0.0, terms, &histogram).unwrap();
        let calibration = mitigator
            .calibration_variance(&reading.sensitivity)
            .unwrap()
            .unwrap()
            .sqrt();
        let se = reading.estimate.standard_error.hypot(calibration);
        assert!(
            (reading.estimate.value - truth).abs() < SIGMAS * se,
            "{terms:?}: {} ± {se}, exact {truth}",
            reading.estimate.value
        );
        assert!(calibration > 0.0);
    }
}

/// The calibration sensitivity is the derivative of the estimate: a small
/// change of one rate moves the estimate by the sensitivity times the change.
#[test]
fn the_calibration_sensitivity_is_the_derivative() {
    let histogram = [
        (0b000, 300),
        (0b011, 120),
        (0b101, 210),
        (0b110, 90),
        (0b111, 280),
    ];
    let terms = [(0b011, 0.6), (0b101, -0.4), (0b111, 0.8), (0b100, 0.3)];
    let base = rates();
    let reading = readout_mitigation::run(
        &Mitigator::new(Model::Tensored(base.clone())).unwrap(),
        0.0,
        &terms,
        &histogram,
    )
    .unwrap();
    let h = 1e-6;
    for q in 0..3 {
        for which in 0..2 {
            let shifted = |sign: f64| {
                let mut e = base.clone();
                if which == 0 {
                    e[q].p1_given_0 += sign * h;
                } else {
                    e[q].p0_given_1 += sign * h;
                }
                readout_mitigation::run(
                    &Mitigator::new(Model::Tensored(e)).unwrap(),
                    0.0,
                    &terms,
                    &histogram,
                )
                .unwrap()
                .estimate
                .value
            };
            let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
            let analytic = reading.sensitivity[2 * q + which];
            assert!(
                (numeric - analytic).abs() < 1e-6 * (1.0 + analytic.abs()),
                "bit {q} rate {which}: {numeric} vs {analytic}"
            );
        }
    }
    // The full matrix's sensitivity −w(y)v(x) against a shifted column that
    // stays stochastic: move mass between two entries of column 2.
    let matrix = AssignmentMatrix::tensored(&base).unwrap();
    let full = Mitigator::new(Model::Full(matrix.clone())).unwrap();
    let reading = readout_mitigation::run(&full, 0.0, &terms, &histogram).unwrap();
    let shifted = |sign: f64| {
        let mut values: Vec<f64> = (0..64).map(|i| matrix.get(i / 8, i % 8)).collect();
        values[2] += sign * h; // M[0, 2]
        values[3 * 8 + 2] -= sign * h; // M[3, 2]
        let m = AssignmentMatrix::new(3, values, None).unwrap();
        readout_mitigation::run(
            &Mitigator::new(Model::Full(m)).unwrap(),
            0.0,
            &terms,
            &histogram,
        )
        .unwrap()
        .estimate
        .value
    };
    let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
    let analytic = reading.sensitivity[2] - reading.sensitivity[3 * 8 + 2];
    assert!(
        (numeric - analytic).abs() < 1e-6 * (1.0 + analytic.abs()),
        "{numeric} vs {analytic}"
    );
}

/// Rates counted from the two calibration programs give the tensored model
/// with its shots, and a calibration error that shrinks with them.
#[test]
fn counted_rates_carry_their_calibration_error() {
    let errors = rates();
    let zeros = |n: usize, seed| flip(&vec![0b000; n], &errors, seed);
    let ones = |n: usize, seed| flip(&vec![0b111; n], &errors, seed);
    let histogram = [
        (0b000, 300),
        (0b011, 120),
        (0b101, 210),
        (0b110, 90),
        (0b111, 280),
    ];
    let terms = [(0b011, 1.0), (0b100, 0.5)];
    let mut previous = f64::INFINITY;
    for (n, seed) in [(2_000, 1), (32_000, 2)] {
        let model = Model::tensored_from_counts(3, &zeros(n, seed), &ones(n, seed + 10)).unwrap();
        let Model::Tensored(counted) = &model else {
            unreachable!()
        };
        for (c, e) in counted.iter().zip(&errors) {
            assert_eq!(c.shots, Some((n as u64, n as u64)));
            assert!((c.p1_given_0 - e.p1_given_0).abs() < 0.02);
        }
        let mitigator = Mitigator::new(model).unwrap();
        let reading = readout_mitigation::run(&mitigator, 0.0, &terms, &histogram).unwrap();
        let error = mitigator
            .calibration_variance(&reading.sensitivity)
            .unwrap()
            .unwrap()
            .sqrt();
        assert!(
            error > 0.0 && error < previous / 3.0,
            "{error} after {previous}"
        );
        previous = error;
    }
    // Reported rates have no shot count: their error is not quantified.
    let reported = Mitigator::new(Model::Tensored(errors)).unwrap();
    let reading = readout_mitigation::run(&reported, 0.0, &terms, &histogram).unwrap();
    assert_eq!(
        reported.calibration_variance(&reading.sensitivity).unwrap(),
        None
    );
}

/// Above `MAX_CONDITION_NUMBER` the inverse is refused by name, per string
/// read for the tensored model and for the matrix for the full one; a bit
/// whose readout carries no information is refused by itself.
#[test]
fn ill_conditioned_and_uninformative_readouts_are_refused() {
    assert!((MAX_CONDITION_NUMBER - 100.0).abs() < f64::EPSILON);
    let noisy = BitError {
        p1_given_0: 0.4,
        p0_given_1: 0.4,
        shots: None,
    };
    let mitigator = Mitigator::new(Model::Tensored(vec![noisy; 3])).unwrap();
    let histogram = [(0b000, 10), (0b111, 10)];
    // One bit: condition 5, read; two bits: 25, read; three: 125, refused.
    assert!(readout_mitigation::run(&mitigator, 0.0, &[(0b001, 1.0)], &histogram).is_ok());
    assert!(readout_mitigation::run(&mitigator, 0.0, &[(0b011, 1.0)], &histogram).is_ok());
    match readout_mitigation::run(&mitigator, 0.0, &[(0b111, 1.0)], &histogram) {
        Err(QError::Unsupported { what, .. }) => {
            assert!(what.starts_with("ill_conditioned"), "{what}");
        }
        other => panic!("{other:?}"),
    }
    match Mitigator::new(Model::Full(
        AssignmentMatrix::tensored(&[noisy; 3]).unwrap(),
    )) {
        Err(QError::Unsupported { what, .. }) => {
            assert!(what.starts_with("ill_conditioned"), "{what}");
        }
        other => panic!("{other:?}"),
    }
    let inverted = BitError {
        p1_given_0: 0.6,
        p0_given_1: 0.5,
        shots: None,
    };
    match Mitigator::new(Model::Tensored(vec![inverted])) {
        Err(QError::Unsupported { what, .. }) => {
            assert!(what.starts_with("uninformative_readout"), "{what}");
        }
        other => panic!("{other:?}"),
    }
    let bad = BitError {
        p1_given_0: -0.1,
        ..BitError::PERFECT
    };
    assert!(Mitigator::new(Model::Tensored(vec![bad])).is_err());
    // A mask past the model's register, and too few shots.
    let one = Mitigator::new(Model::Tensored(vec![BitError::PERFECT])).unwrap();
    assert!(readout_mitigation::run(&one, 0.0, &[(0b10, 1.0)], &[(0, 4)]).is_err());
    assert!(readout_mitigation::run(&one, 0.0, &[(0b1, 1.0)], &[(0, 1)]).is_err());
    assert!(readout_mitigation::run(&one, 0.0, &[(0b1, 1.0)], &[(0b10, 4)]).is_err());
}

/// The minimal-basis H₂ Hamiltonian, measured group by group from its
/// ground state with every bit flipped: the combination recovers the exact
/// energy within four standard errors; a group left out or given twice is
/// refused by name; read raw, the energy is biased far beyond its error.
#[test]
fn h2_groups_combine_into_the_energy() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let observable = Observable::from_pauli_sum(&molecule.hamiltonian).unwrap();
    let plan = pauli_estimation::plan(&ctx, &[observable], &grouping::Options::default()).unwrap();
    let errors: Vec<BitError> = [(0.015, 0.04), (0.02, 0.05), (0.01, 0.03), (0.025, 0.06)]
        .map(|(e0, e1)| BitError {
            p1_given_0: e0,
            p0_given_1: e1,
            shots: None,
        })
        .to_vec();
    let histograms: Vec<Vec<(usize, u64)>> = plan
        .grouping
        .groups
        .iter()
        .enumerate()
        .map(|(g, group)| {
            let outcomes = measure::sample_after(
                &ctx,
                &molecule.state,
                &group.circuit,
                20_000,
                100 + g as u64,
            )
            .unwrap();
            flip(&outcomes, &errors, 200 + g as u64)
        })
        .collect();
    let mitigators = vec![Mitigator::new(Model::Tensored(errors)).unwrap()];
    let counts: Vec<GroupCounts<'_>> = histograms
        .iter()
        .enumerate()
        .map(|(group, histogram)| GroupCounts {
            group,
            histogram,
            mitigator: Some(0),
        })
        .collect();
    let combined = readout_mitigation::combine(&plan, 0, &counts, &mitigators).unwrap();
    let se = combined.standard_error;
    assert!(
        (combined.estimate.value - molecule.energy).abs() < SIGMAS * se,
        "{} ± {se}, exact {}",
        combined.estimate.value,
        molecule.energy
    );
    assert!((combined.raw.value - molecule.energy).abs() > 5.0 * combined.raw.standard_error);
    assert_eq!(combined.calibration_error, None);
    assert_eq!(combined.groups.len(), plan.groups());

    let refused = |counts: &[GroupCounts<'_>]| match readout_mitigation::combine(
        &plan,
        0,
        counts,
        &mitigators,
    ) {
        Err(QError::InvalidInput { message, .. }) => message,
        other => panic!("{other:?}"),
    };
    assert!(refused(&counts[1..]).starts_with("missing_group"));
    let mut twice = counts.clone();
    twice.push(counts[0]);
    assert!(refused(&twice).starts_with("duplicate_group"));
}
