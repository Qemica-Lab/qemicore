//! Gaussian-filtered energy estimation against exact diagonalisation.
//!
//! References: the dense real eigensolver of `qemicore_tensor` on the
//! matrix `qemicore_ops` builds, and the closed form of the Ising ring. The
//! gap and the prior handed to the method are computed from that reference
//! spectrum, so every assumption the guarantee names is true in these tests
//! unless the test says it is not.

mod eft_support;
mod support;

use eft_support::{ising_ring, ising_ring_ground_energy, real_eigenpairs, state_with_overlap};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::gaussian_filter::{self as gf, Evolution, Options, Prior, Sampling};
use qemicore_estim::solver::{Assurance, System};
use qemicore_estim::statistical_phase_estimation as spe;
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;

/// The paramagnetic ring: a gap of about one between the ground level and
/// the next.
fn ring() -> PauliSum {
    ising_ring(4, 0.5, 1.0)
}

fn analytic(options: Options) -> Options {
    Options {
        sampling: Sampling::Analytic,
        ..options
    }
}

/// With the exact signal the estimate is within the stated precision at
/// three precisions, from a prior deliberately off-centre, and the budget
/// adds up: bias ≤ ε/4, filter ≤ ε/8, statistics = 3ε/8.
#[test]
fn the_exact_signal_gives_the_ground_energy_within_the_stated_precision() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    assert!((energies[0] - exact).abs() < 1e-10);
    let gap = energies[1] - energies[0];
    let state = state_with_overlap(&ctx, &h, 0.3, 5);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let mut depths = Vec::new();
    for precision in [0.02, 0.005, 0.00125] {
        for offset in [-0.04, 0.0, 0.035] {
            let prior = Prior {
                energy: exact + offset,
                radius: 0.05,
            };
            let options = analytic(Options::new(precision, 0.25, gap, prior));
            let out = gf::run(&ctx, &system, &options).unwrap();
            let error = (out.solution.energy - exact).abs();
            assert!(
                error <= precision,
                "ε = {precision}, offset {offset}: {error:e}"
            );
            let design = out.design;
            assert!(design.bias <= 0.25 * precision + 1e-15);
            assert!(design.filter_error <= 0.125 * precision + 1e-15);
            assert!((design.statistical_error - 0.375 * precision).abs() < 1e-12);
            assert!((design.spacing - 0.5 * precision).abs() < 1e-15);
            assert_eq!(out.solution.cost.max_depth, design.harmonics);
            assert_eq!(out.solution.assurance, Assurance::Bound);
            assert_eq!(out.solution.error, Some(precision));
            if offset == 0.0 {
                depths.push(design.max_evolution_time);
            }
        }
    }
    // Sixteen times the precision costs less than twice the depth: the
    // depth follows the width, not the precision.
    assert!(depths[2] < 2.0 * depths[0], "{depths:?}");
}

/// The trade the method exists for, against the Heisenberg-limited
/// estimator on the same problem at the same precision: a far shallower
/// deepest circuit, paid for in total evolution time. The width is the
/// knob: a narrower filter is deeper and needs fewer samples.
#[test]
fn depth_is_traded_for_repetitions_through_the_width() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let gap = energies[1] - energies[0];
    let state = state_with_overlap(&ctx, &h, 0.3, 5);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let precision = 0.002;
    let prior = Prior {
        energy: energies[0] + 0.01,
        radius: 0.04,
    };
    let wide = gf::design(&system, &Options::new(precision, 0.25, gap, prior)).unwrap();
    let heisenberg = spe::design(&system, &spe::Options::new(precision, 0.25)).unwrap();
    assert!(
        wide.max_evolution_time < 0.05 * heisenberg.max_evolution_time,
        "{} against {}",
        wide.max_evolution_time,
        heisenberg.max_evolution_time
    );
    assert!(wide.expected_total_evolution_time > heisenberg.expected_total_evolution_time);
    let narrow = Options {
        width: Some(0.5 * wide.width),
        ..Options::new(precision, 0.25, gap, prior)
    };
    let narrow = gf::design(&system, &narrow).unwrap();
    let depth = narrow.max_evolution_time / wide.max_evolution_time;
    assert!(depth > 1.7 && depth < 2.6, "depth ratio {depth}");
    // Samples go as the square of the sample range, which is about 1.13 σ.
    let samples = wide.samples as f64 / narrow.samples as f64;
    assert!(samples > 3.5 && samples < 4.5, "samples ratio {samples}");
    assert!((wide.sample_range / wide.width - 1.128).abs() < 0.02);
    // The default width is the widest the bias budget allows.
    assert!((wide.bias - 0.25 * precision).abs() < 1e-9 || wide.width >= gap - 0.09);
}

/// The sampled estimator at the Hoeffding sample count meets its guarantee
/// for three seeds (each may fail with probability at most 0.01), starting
/// from a prior that statistical phase estimation supplied — the two-stage
/// use the method is meant for — at a ground-state weight of 0.3.
#[test]
fn the_sampled_estimator_meets_its_guarantee_from_a_coarse_prior() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let gap = energies[1] - energies[0];
    let state = state_with_overlap(&ctx, &h, 0.3, 5);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let coarse = spe::run(
        &ctx,
        &system,
        &spe::Options {
            seed: Some(77),
            ..spe::Options::new(0.08, 0.25)
        },
    )
    .unwrap();
    assert!((coarse.solution.energy - energies[0]).abs() <= 0.08);
    let prior = Prior {
        energy: coarse.solution.energy,
        radius: 0.08,
    };
    let precision = 0.02;
    for seed in 0..3u64 {
        let options = Options {
            seed: Some(seed),
            ..Options::new(precision, 0.25, gap, prior)
        };
        let out = gf::run(&ctx, &system, &options).unwrap();
        let error = (out.solution.energy - energies[0]).abs();
        assert!(error <= precision, "seed {seed}: {error:e}");
        assert_eq!(out.samples, out.design.samples);
        assert_eq!(out.solution.cost.repetitions, 2 * out.samples);
        assert_eq!(out.solution.failure_probability, Some(0.01));
        let ratio =
            out.solution.cost.total_evolution_time / out.design.expected_total_evolution_time;
        assert!((ratio - 1.0).abs() < 0.05, "total time ratio {ratio}");
        // Shallower than the coarse stage that produced the prior was
        // precise: the fine stage did not need a deeper circuit.
        assert!(out.design.max_evolution_time < coarse.design.max_evolution_time);
        if seed == 0 {
            let again = gf::run(&ctx, &system, &options).unwrap();
            assert_eq!(
                again.solution.energy.to_bits(),
                out.solution.energy.to_bits()
            );
        }
    }
}

/// A product formula: within the precision plus the measured
/// product-formula bound, labelled an estimate.
#[test]
fn a_product_formula_adds_its_own_labelled_term() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let state = state_with_overlap(&ctx, &h, 0.6, 3);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let prior = Prior {
        energy: energies[0],
        radius: 0.05,
    };
    let options = Options {
        evolution: Evolution::Trotter { order: 2, steps: 4 },
        ..analytic(Options::new(0.01, 0.5, energies[1] - energies[0], prior))
    };
    let out = gf::run(&ctx, &system, &options).unwrap();
    let term = out.solution.trotter.unwrap();
    assert!(term.energy_bound < 0.05);
    assert!((out.solution.energy - energies[0]).abs() <= 0.01 + term.energy_bound);
    assert_eq!(out.solution.assurance, Assurance::Estimate);
}

#[test]
fn malformed_designs_are_refused() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let state = state_with_overlap(&ctx, &h, 0.5, 3);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let prior = Prior {
        energy: energies[0],
        radius: 0.05,
    };
    let good = Options::new(0.01, 0.4, 1.0, prior);
    assert!(gf::design(&system, &good).is_ok());
    let bad = [
        Options {
            precision: 0.0,
            ..good
        },
        Options {
            precision: f64::NAN,
            ..good
        },
        Options {
            overlap: 0.0,
            ..good
        },
        Options {
            overlap: 1.5,
            ..good
        },
        Options { gap: 0.0, ..good },
        Options {
            gap: f64::NAN,
            ..good
        },
        Options {
            failure_probability: 0.0,
            ..good
        },
        Options {
            prior: Prior {
                energy: f64::NAN,
                radius: 0.05,
            },
            ..good
        },
        Options {
            prior: Prior {
                energy: 0.0,
                radius: 0.0,
            },
            ..good
        },
        // A gap no width fits: Δ < 2(2r + ε/2).
        Options { gap: 0.15, ..good },
        // Widths outside the admissible interval.
        Options {
            width: Some(0.05),
            ..good
        },
        Options {
            width: Some(0.95),
            ..good
        },
        // A width whose bias is over budget: the filter is too wide for the
        // gap at this precision, and the refusal says so.
        Options {
            width: Some(0.6),
            ..good
        },
    ];
    for (index, options) in bad.iter().enumerate() {
        assert!(
            matches!(
                gf::design(&system, options),
                Err(QError::InvalidInput { .. })
            ),
            "case {index}"
        );
    }
}

#[test]
fn eigenstates_fixed_counts_missing_spectra_and_cancellation() {
    let ctx = Ctx::new();
    let h = ring();
    let (energies, _) = real_eigenpairs(&ctx, &h);
    let state = state_with_overlap(&ctx, &h, 0.5, 3);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let prior = Prior {
        energy: energies[0],
        radius: 0.05,
    };
    let good = Options::new(0.01, 0.4, 1.0, prior);
    let mut constant = PauliSum::new(1).unwrap();
    constant.add(PauliString::IDENTITY, Complex::real(0.3));
    let trivial = System::new(&constant, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    assert!(matches!(
        gf::design(&trivial, &good),
        Err(QError::InvalidInput { .. })
    ));
    // An eigenstate has an infinite gap and no bias.
    let (_, columns) = real_eigenpairs(&ctx, &h);
    let eigen = System::with_spectrum(&ctx, &h, &eft_support::state_of(4, &columns[0])).unwrap();
    let infinite = analytic(Options::new(0.01, 0.99, f64::INFINITY, prior));
    let out = gf::run(&ctx, &eigen, &infinite).unwrap();
    assert!(out.design.bias.abs() < f64::EPSILON);
    assert!((out.solution.energy - energies[0]).abs() <= 0.01);
    // Fewer samples than the bound asks for: no guarantee is claimed.
    let few = Options {
        sampling: Sampling::Fixed(100),
        seed: Some(1),
        ..good
    };
    let out = gf::run(&ctx, &system, &few).unwrap();
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
    assert_eq!(out.solution.error, None);
    let none = Options {
        sampling: Sampling::Fixed(0),
        ..good
    };
    assert!(matches!(
        gf::run(&ctx, &system, &none),
        Err(QError::InvalidInput { .. })
    ));
    let bare = System::new(&h, &state).unwrap();
    assert!(matches!(
        gf::run(&ctx, &bare, &good),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        gf::run(&cancelled, &system, &good),
        Err(QError::Cancelled { .. })
    ));
}
