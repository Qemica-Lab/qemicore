//! Purification of reduced density matrices against exact references.
//!
//! The two-hole and particle–hole matrices the projection is built on are
//! compared with direct fermionic action on a state, written without the
//! code under test (`support`). An exact matrix must be a fixed point; a
//! matrix with noise added must come back meeting every condition and
//! nearer the exact one; and at a fixed number of shots the energy
//! contracted from the purified matrices must miss the exact energy by
//! less, on average over seeds, than the energy contracted from the
//! measured ones. Systems: random states on 6 qubits and the molecules of
//! `molecule_support` — H2 (4 qubits) and linear H4 (8 qubits) in STO-3G.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "bitwise comparisons, small test counts, index-heavy references and tests that list their cases"
)]

mod molecule_support;
mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::Sector;
use qemicore_estim::grouping;
use qemicore_estim::pauli_estimation as pe;
use qemicore_estim::purification::{self, Conditions, OneBodyRule, Options};
use qemicore_estim::rdm::{self, ObservableSet, OneRdm, Request, TwoRdm};
use qemicore_ops::Complex;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;

fn sector(alpha: usize, beta: usize) -> Sector {
    Sector { alpha, beta }
}

fn exact(ctx: &Ctx, state: &Statevector) -> (OneRdm, TwoRdm) {
    let out = rdm::run(ctx, state, &rdm::Options::default()).unwrap();
    (out.one, out.two.unwrap())
}

fn distance(a: &TwoRdm, b: &TwoRdm) -> f64 {
    a.re.iter()
        .zip(&b.re)
        .chain(a.im.iter().zip(&b.im))
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// `two` with Hermitian, antisymmetric noise of size `amplitude` added.
fn noisy(two: &TwoRdm, amplitude: f64, seed: u64) -> TwoRdm {
    let n = two.spin_orbitals;
    let at = |i: usize, j: usize, k: usize, l: usize| ((i * n + j) * n + k) * n + l;
    let mut rng = SplitMix64::new(seed);
    let mut out = two.clone();
    for i in 0..n {
        for k in i + 1..n {
            for j in 0..n {
                for l in j + 1..n {
                    if (i, k) > (j, l) {
                        continue;
                    }
                    let delta = amplitude * (rng.next_f64() - 0.5);
                    for (a, b, c, d, sign) in [
                        (i, j, k, l, 1.0),
                        (k, j, i, l, -1.0),
                        (i, l, k, j, -1.0),
                        (k, l, i, j, 1.0),
                    ] {
                        out.re[at(a, b, c, d)] += sign * delta;
                        if (i, k) != (j, l) {
                            out.re[at(b, a, d, c)] += sign * delta;
                        }
                    }
                }
            }
        }
    }
    out
}

/// `Q[i,j,k,l] = ⟨a_j a_l a†_k a†_i⟩` and `G[i,j,k,l] = ⟨a†_i a_j a†_k a_l⟩`
/// of a state on six qubits, against direct action of the ladder operators
/// on occupation bit strings.
#[test]
fn the_derived_matrices_are_those_of_direct_fermionic_action() {
    let ctx = Ctx::new();
    let n = 6;
    let mut rng = SplitMix64::new(21);
    let state = support::random_sector_state(&mut rng, n, 3);
    let amplitudes = state.amplitudes();
    let (_, two) = exact(&ctx, &state);
    let (q, g) = purification::derived(&two, 3).unwrap();
    let raised: Vec<Vec<Complex>> = (0..n)
        .map(|i| support::apply_ladder(amplitudes, i, true))
        .collect();
    let lowered: Vec<Vec<Complex>> = (0..n)
        .map(|i| support::apply_ladder(amplitudes, i, false))
        .collect();
    let at = |i: usize, j: usize, k: usize, l: usize| ((i * n + j) * n + k) * n + l;
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    // ⟨a_j a_l a†_k a†_i⟩ = ⟨a†_l a†_j ψ | a†_k a†_i ψ⟩.
                    let left = support::apply_ladder(&raised[j], l, true);
                    let right = support::apply_ladder(&raised[i], k, true);
                    let reference = support::inner(&left, &right);
                    let got = Complex::new(q.re[at(i, j, k, l)], q.im[at(i, j, k, l)]);
                    worst = worst.max((got - reference).abs());
                    // ⟨a†_i a_j a†_k a_l⟩ = ⟨a†_j a_i ψ | a†_k a_l ψ⟩.
                    let left = support::apply_ladder(&lowered[i], j, true);
                    let right = support::apply_ladder(&lowered[l], k, true);
                    let reference = support::inner(&left, &right);
                    let got = Complex::new(g.re[at(i, j, k, l)], g.im[at(i, j, k, l)]);
                    worst = worst.max((got - reference).abs());
                }
            }
        }
    }
    assert!(worst < 1e-12, "{worst:e}");
    // A state's three matrices are positive semidefinite.
    let positivity = purification::positivity(&ctx, &two, 3).unwrap();
    assert!(
        positivity.d > -1e-12 && positivity.q > -1e-12 && positivity.g > -1e-12,
        "{positivity:?}"
    );
}

/// The matrices of a state meet every condition, so purification returns
/// them: for a complex state of mixed `S_z` under the number conditions,
/// and for a real state of one spin sector under all of them.
#[test]
fn an_exact_matrix_is_a_fixed_point() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(4);
    let mixed = support::random_sector_state(&mut rng, 6, 3);
    let pure = support::random_real_spin_sector_state(&mut rng, 6, 2, 1);
    for (state, spin_blocks) in [(&mixed, false), (&pure, true)] {
        let (one, two) = exact(&ctx, state);
        let options = Options {
            spin_blocks,
            ..Options::new(sector(2, 1))
        };
        let out = purification::run(&ctx, &two, &options).unwrap();
        assert!(out.converged && out.iterations == 1, "{out:?}");
        assert!(out.change < 1e-11 && out.residual < 1e-11, "{out:?}");
        assert!(distance(&out.two, &two) < 1e-11);
        let one_error = out
            .one
            .re
            .iter()
            .zip(&one.re)
            .chain(out.one.im.iter().zip(&one.im))
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(one_error < 1e-12, "{one_error:e}");
    }
    // The spin-block conditions are not those of a state of mixed S_z: its
    // matrix is changed by them.
    let (_, two) = exact(&ctx, &mixed);
    let out = purification::run(&ctx, &two, &Options::new(sector(2, 1))).unwrap();
    assert!(out.change > 1e-3, "{}", out.change);
}

/// Noise that breaks positivity is removed: the result meets the checks of
/// `rdm::checks`, has the eigenvalues of the three matrices at or above
/// zero to the tolerance, and is nearer the exact matrix than the noisy one
/// was.
#[test]
fn a_noisy_matrix_is_projected_onto_the_conditions() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(9);
    let state = support::random_real_spin_sector_state(&mut rng, 6, 2, 1);
    let (_, two) = exact(&ctx, &state);
    let measured = noisy(&two, 0.05, 77);
    let before = purification::positivity(&ctx, &measured, 3).unwrap();
    assert!(before.d < -1e-3, "{before:?}");
    // With all three conditions the residual falls slowly on a pure state's
    // matrix: the default tolerance is not reached in the default number
    // of steps, and a looser one is asked for.
    for (conditions, tolerance) in [
        (Conditions { q: false, g: false }, 1e-6),
        (Conditions { q: true, g: false }, 1e-6),
        (Conditions { q: true, g: true }, 2e-4),
    ] {
        let options = Options {
            conditions,
            tolerance,
            ..Options::new(sector(2, 1))
        };
        let out = purification::run(&ctx, &measured, &options).unwrap();
        assert!(out.converged, "{conditions:?}: {out:?}");
        assert!(out.residual <= options.tolerance);
        let floor = -10.0 * options.tolerance;
        assert!(out.after.d > floor, "{conditions:?}: {:?}", out.after);
        if conditions.q {
            assert!(out.after.q > floor, "{conditions:?}: {:?}", out.after);
        }
        if conditions.g {
            assert!(out.after.g > floor, "{conditions:?}: {:?}", out.after);
        }
        let checks = rdm::checks(&ctx, &out.one, Some(&out.two)).unwrap();
        let pair = checks.two.unwrap();
        assert!((checks.trace - 3.0).abs() < 1e-10, "{checks:?}");
        assert!((pair.trace - 6.0).abs() < 1e-10, "{checks:?}");
        assert!(checks.hermiticity < 1e-12 && pair.hermiticity < 1e-12);
        assert!(pair.antisymmetry < 1e-12 && pair.partial_trace < 1e-10);
        assert!(pair.number_variance.abs() < 1e-9);
        assert!(checks.min_occupation > floor);
        if conditions.q {
            assert!(checks.max_occupation < 1.0 - floor);
        }
        let properties = rdm::properties(&out.one, Some(&out.two)).unwrap();
        assert!((properties.alpha - 2.0).abs() < 1e-10 && (properties.beta - 1.0).abs() < 1e-10);
        assert!(
            distance(&out.two, &two) < distance(&measured, &two),
            "{conditions:?}: {} against {}",
            distance(&out.two, &two),
            distance(&measured, &two)
        );
        // A second pass has nothing left to do beyond the tolerance.
        let again = purification::run(&ctx, &out.two, &options).unwrap();
        assert!(
            again.change < 20.0 * tolerance,
            "{conditions:?}: {}",
            again.change
        );
    }
    // At the defaults the same matrix stops at the step limit, and says so.
    let out = purification::run(&ctx, &measured, &Options::new(sector(2, 1))).unwrap();
    assert!(!out.converged && out.iterations == purification::DEFAULT_MAX_ITERATIONS);
    assert!(out.residual < 2e-4 && out.after.g > -2e-4, "{out:?}");
}

/// Every shot of every histogram with each of its bits flipped
/// independently with probability `p`: a symmetric readout error.
fn misread(
    histograms: &[Vec<(usize, u64)>],
    qubits: usize,
    p: f64,
    seed: u64,
) -> Vec<Vec<(usize, u64)>> {
    let mut rng = SplitMix64::new(seed);
    histograms
        .iter()
        .map(|table| {
            let mut out = std::collections::BTreeMap::new();
            for &(outcome, count) in table {
                for _ in 0..count {
                    let mut word = outcome;
                    for q in 0..qubits {
                        if rng.next_f64() < p {
                            word ^= 1 << q;
                        }
                    }
                    *out.entry(word).or_insert(0u64) += 1;
                }
            }
            out.into_iter().collect()
        })
        .collect()
}

/// What a set of independent runs at a fixed number of shots gave.
#[derive(Debug, Default)]
struct Errors {
    /// Root-mean-square error of the energy contracted from the measured
    /// matrices, and of the one contracted from the purified ones.
    raw: f64,
    purified: f64,
    /// Mean signed errors.
    raw_bias: f64,
    purified_bias: f64,
    /// Mean Frobenius distance of the two-particle matrix from the exact.
    raw_distance: f64,
    purified_distance: f64,
    /// Runs whose purification stopped at the iteration limit, and the
    /// largest residual.
    unconverged: usize,
    residual: f64,
}

/// The energy contracted from measured matrices, before and after
/// purification, over independent runs at a fixed number of shots, with
/// every bit of every shot misread with probability `flip`.
fn energy_errors(
    ctx: &Ctx,
    system: &molecule_support::System,
    shots: usize,
    seeds: u64,
    flip: f64,
) -> Errors {
    let state = system.ground_statevector(ctx);
    let (_, exact_two) = exact(ctx, &state);
    let set = ObservableSet::new(
        system.qubits(),
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let plan = pe::plan(ctx, set.observables(), &grouping::Options::default()).unwrap();
    let h = &system.hamiltonian;
    let mut errors = Errors::default();
    for seed in 0..seeds {
        let options = pe::Options {
            seed: Some(1_000 + seed),
            ..pe::Options::new(shots)
        };
        let mut histograms = pe::sample_histograms(ctx, &state, &plan, &options).unwrap();
        if flip > 0.0 {
            histograms = misread(&histograms, system.qubits(), flip, 77 + seed);
        }
        let sample = pe::read_histograms(&plan, &histograms).unwrap();
        let estimated = set.assemble(&sample.estimates).unwrap();
        let two = estimated.two.as_ref().unwrap();
        let e_raw = rdm::energy(&estimated.one, two, &h.one_body, &h.two_body).unwrap();
        let out = purification::run(ctx, two, &Options::new(system.sector)).unwrap();
        let e_purified = rdm::energy(&out.one, &out.two, &h.one_body, &h.two_body).unwrap();
        errors.raw += (e_raw - system.energy).powi(2);
        errors.purified += (e_purified - system.energy).powi(2);
        errors.raw_bias += e_raw - system.energy;
        errors.purified_bias += e_purified - system.energy;
        errors.raw_distance += distance(two, &exact_two);
        errors.purified_distance += distance(&out.two, &exact_two);
        errors.unconverged += usize::from(!out.converged);
        errors.residual = errors.residual.max(out.residual);
    }
    let count = seeds as f64;
    errors.raw = (errors.raw / count).sqrt();
    errors.purified = (errors.purified / count).sqrt();
    errors.raw_bias /= count;
    errors.purified_bias /= count;
    errors.raw_distance /= count;
    errors.purified_distance /= count;
    errors
}

/// H2 at 2000 shots: the purified matrix is nearer the exact one, the
/// purified energy misses by less in the root mean square, and — the
/// ground energy being the lowest the conditions allow — it is too high on
/// average, where the raw energy is unbiased.
#[test]
fn purification_lowers_the_energy_error_of_hydrogen_at_fixed_shots() {
    let ctx = Ctx::new();
    let h2 = molecule_support::h2(&ctx);
    let errors = energy_errors(&ctx, &h2, 2_000, 40, 0.0);
    assert_eq!(errors.unconverged, 0, "{errors:?}");
    assert!(errors.purified < 0.95 * errors.raw, "{errors:?}");
    assert!(
        errors.purified_distance < 0.6 * errors.raw_distance,
        "{errors:?}"
    );
    assert!(errors.purified_bias > 0.3 * errors.raw, "{errors:?}");
    assert!(errors.raw_bias.abs() < 0.5 * errors.raw, "{errors:?}");
}

/// The measured table of the method card: energy errors before and after
/// purification at fixed shots, with shot noise alone and with a readout
/// error that changes the particle number. Ignored: linear H4 takes
/// minutes in a debug build.
#[test]
#[ignore = "8-qubit purifications: run in an optimised build"]
fn energy_errors_before_and_after_purification() {
    let ctx = Ctx::new();
    let h2 = molecule_support::h2(&ctx);
    let h4 = molecule_support::h4(&ctx);
    for flip in [0.0, 0.02] {
        for (name, system, shots, seeds) in [
            ("H2", &h2, 2_000, 100),
            ("H2", &h2, 20_000, 100),
            ("H2", &h2, 200_000, 100),
            ("H4", &h4, 100_000, 20),
            ("H4", &h4, 1_000_000, 20),
        ] {
            let errors = energy_errors(&ctx, system, shots, seeds, flip);
            println!(
                "{name}, {shots} shots, {seeds} runs, bit-flip probability {flip}: {errors:?}"
            );
        }
    }
}

#[test]
fn a_one_particle_matrix_is_projected_by_either_rule() {
    let ctx = Ctx::new();
    let n = 6;
    // A correlated state of two α electrons and one β.
    let mut rng = SplitMix64::new(13);
    let state = support::random_real_spin_sector_state(&mut rng, n, 2, 1);
    let (one, _) = exact(&ctx, &state);
    let ensemble = purification::one_body(&ctx, &one, sector(2, 1), OneBodyRule::Ensemble).unwrap();
    // The matrix of a state is already an ensemble's.
    for (a, b) in ensemble.re.iter().zip(&one.re) {
        assert!((a - b).abs() < 1e-10);
    }
    // With noise: back inside the bounds, with the traces of the sector and
    // no element between the spins.
    let mut measured = one.clone();
    for value in &mut measured.re {
        *value += 0.2 * (rng.next_f64() - 0.5);
    }
    let out = purification::one_body(&ctx, &measured, sector(2, 1), OneBodyRule::Ensemble).unwrap();
    let checks = rdm::checks(&ctx, &out, None).unwrap();
    assert!(checks.hermiticity < 1e-14);
    assert!(checks.min_occupation > -1e-12 && checks.max_occupation < 1.0 + 1e-12);
    let properties = rdm::properties(&out, None).unwrap();
    assert!((properties.alpha - 2.0).abs() < 1e-10 && (properties.beta - 1.0).abs() < 1e-10);
    for i in 0..n {
        for j in 0..n {
            if i % 2 != j % 2 {
                assert_eq!(out.get(i, j), Complex::ZERO);
            }
        }
    }

    // McWeeny: a projector with a little noise comes back a projector.
    let mut determinant = OneRdm::zeros(n);
    for occupied in [0, 1, 2] {
        determinant.re[occupied * n + occupied] = 1.0;
    }
    let mut perturbed = determinant.clone();
    for (at, value) in perturbed.re.iter_mut().enumerate() {
        if (at / n) % 2 == (at % n) % 2 {
            *value += 0.05 * (rng.next_f64() - 0.5);
        }
    }
    let out =
        purification::one_body(&ctx, &perturbed, sector(2, 1), OneBodyRule::Idempotent).unwrap();
    let checks = rdm::checks(&ctx, &out, None).unwrap();
    assert!(checks.min_occupation.abs() < 1e-9 && (checks.max_occupation - 1.0).abs() < 1e-9);
    assert!((checks.trace - 3.0).abs() < 1e-9);
    // Another sector's rank is not what the iteration reaches.
    assert!(matches!(
        purification::one_body(&ctx, &perturbed, sector(1, 1), OneBodyRule::Idempotent),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn what_cannot_be_purified_is_refused() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(2);
    let state = support::random_real_spin_sector_state(&mut rng, 4, 1, 1);
    let (one, two) = exact(&ctx, &state);
    let good = Options::new(sector(1, 1));
    assert!(purification::run(&ctx, &two, &good).is_ok());
    let field = |result: qemicore_common::Result<purification::Output>| match result {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let mut short = two.clone();
    short.re.pop();
    assert_eq!(
        field(purification::run(&ctx, &short, &good)),
        "purification.two"
    );
    let mut infinite = two.clone();
    infinite.re[3] = f64::NAN;
    assert_eq!(
        field(purification::run(&ctx, &infinite, &good)),
        "purification.two"
    );
    assert_eq!(
        field(purification::run(&ctx, &two, &Options::new(sector(3, 0)))),
        "purification.sector"
    );
    assert_eq!(
        field(purification::run(
            &ctx,
            &two,
            &Options {
                max_iterations: 0,
                ..good
            }
        )),
        "purification.max_iterations"
    );
    assert_eq!(
        field(purification::run(
            &ctx,
            &two,
            &Options {
                tolerance: 0.0,
                ..good
            }
        )),
        "purification.tolerance"
    );
    // One electron has no two-particle matrix to purify.
    assert!(matches!(
        purification::run(&ctx, &two, &Options::new(sector(1, 0))),
        Err(QError::Unsupported { .. })
    ));
    let big = TwoRdm::zeros(rdm::MAX_SPIN_ORBITALS + 2);
    assert!(matches!(
        purification::run(&ctx, &big, &good),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        purification::one_body(&ctx, &one, sector(3, 0), OneBodyRule::Ensemble),
        Err(QError::InvalidInput { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        purification::run(&cancelled, &two, &good),
        Err(QError::Cancelled { .. })
    ));
    // Stopping early is reported, not refused.
    let measured = noisy(&two, 0.2, 5);
    let out = purification::run(
        &ctx,
        &measured,
        &Options {
            max_iterations: 1,
            tolerance: 1e-14,
            ..good
        },
    )
    .unwrap();
    assert!(!out.converged && out.iterations == 1 && out.residual > 1e-14);
}
