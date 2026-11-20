//! The reason this family of algorithms exists, asserted in one place.
//!
//! On one Hamiltonian and one initial state whose weight on the ground
//! level is 0.2, textbook phase estimation — the actual circuit of
//! `qemicore_qir::qpe`, simulated — reads the ground energy with a
//! probability that has collapsed to about that weight, while the Krylov
//! and filtered estimators of this crate return the ground energy within
//! their stated errors. The single-ancilla robust phase estimation, which
//! has no guarantee at this overlap, says so and refuses.
//!
//! A second test runs every estimator on random Hermitian Pauli sums whose
//! matrices are complex, against a spectrum obtained without this crate's
//! diagonalisation.

mod eft_support;
mod support;

use eft_support::{
    ising_ring, ising_ring_ground_energy, random_hermitian, real_eigenpairs, ritz_values, state_of,
    state_with_overlap,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::hadamard_test::Unitary;
use qemicore_estim::solver::System;
use qemicore_estim::{
    gaussian_filter, krylov, robust_phase_estimation, statistical_phase_estimation,
};
use qemicore_ops::{Complex, PauliSum};
use qemicore_qir::program::{Node, Role};
use qemicore_qir::qpe;
use qemicore_qir::trotter::{Options as TrotterOptions, ProductFormula};
use qemicore_sim::statevector::{self, Statevector};

const BITS: usize = 6;
/// The readout window is 2π/τ = 16 wide in energy: it holds the spectrum,
/// whose radius bound is 6, and one bin is 0.25.
const TAU: f64 = std::f64::consts::PI / 8.0;

/// The distribution of the phase register after the textbook circuit, with
/// the system register prepared in `state`.
fn readout_distribution(ctx: &Ctx, h: &PauliSum, state: &Statevector) -> Vec<f64> {
    let formula = ProductFormula::new(h, TAU, TrotterOptions { order: 2, steps: 3 }).unwrap();
    let options = qpe::Options {
        bits: BITS,
        measure: false,
    };
    let lowered = qpe::run(ctx, &Node::ProductFormula(formula), options).unwrap();
    let register = lowered.circuit.qubits();
    let mut amplitudes = vec![Complex::ZERO; 1usize << register];
    amplitudes[..state.amplitudes().len()].copy_from_slice(state.amplitudes());
    let prepared = Statevector::from_amplitudes(register, amplitudes).unwrap();
    let out = statevector::evolve(
        ctx,
        prepared,
        &lowered.circuit,
        &statevector::Options::default(),
    )
    .unwrap();
    let phase = lowered.layout.range(Role::Phase);
    let mut distribution = vec![0.0; 1 << BITS];
    for (index, amplitude) in out.state.amplitudes().iter().enumerate() {
        distribution[(index >> phase.start) & ((1 << BITS) - 1)] += amplitude.norm_sqr();
    }
    distribution
}

/// The readout nearest the phase of energy `e`: `U = e^{-iHτ}` has
/// eigenphase `φ = −eτ/2π mod 1` in the convention of `qemicore_qir::qpe`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a phase in [0, 1) times 64 is a small non-negative number"
)]
fn bin(e: f64) -> usize {
    let phi = (-e * TAU / (2.0 * std::f64::consts::PI)).rem_euclid(1.0);
    (phi * f64::from(1u32 << BITS)).round() as usize % (1 << BITS)
}

/// Probability of reading within one bin of the ground level's.
fn success(distribution: &[f64], ground: f64) -> f64 {
    let size = 1usize << BITS;
    // One below, the bin itself and one above, modulo the register.
    [size - 1, 0, 1]
        .into_iter()
        .map(|offset| distribution[(bin(ground) + offset) % size])
        .sum()
}

/// The textbook kernel `|sin(πΔ) / (2^t sin(πΔ/2^t))|²` for a phase `Δ`
/// bins from the readout (Nielsen and Chuang, eq. 5.24, squared).
fn kernel(delta: f64) -> f64 {
    let size = f64::from(1u32 << BITS);
    let denominator = size * (std::f64::consts::PI * delta / size).sin();
    if denominator.abs() < 1e-12 {
        1.0
    } else {
        ((std::f64::consts::PI * delta).sin() / denominator).powi(2)
    }
}

#[test]
fn textbook_qpe_collapses_to_the_overlap_and_the_new_estimators_do_not() {
    let ctx = Ctx::new();
    let h = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let (energies, columns) = real_eigenpairs(&ctx, &h);
    assert!((energies[0] - exact).abs() < 1e-10);
    let gap = energies[1] - energies[0];
    assert!(gap > 0.9, "the first level is {gap} above the ground level");
    let p0 = 0.2;
    let state = state_with_overlap(&ctx, &h, p0, 4);
    let eigenstate = state_of(4, &columns[0]);

    // Textbook QPE: on the eigenstate it succeeds; on the low-overlap state
    // its success probability is the overlap, to within the leakage of the
    // other levels' kernels.
    let on_eigenstate = success(&readout_distribution(&ctx, &h, &eigenstate), exact);
    assert!(on_eigenstate > 0.9, "eigenstate success {on_eigenstate}");
    let distribution = readout_distribution(&ctx, &h, &state);
    let collapsed = success(&distribution, exact);
    assert!(
        collapsed > 0.8 * p0 && collapsed < p0 + 0.05,
        "success probability {collapsed} at overlap {p0}"
    );
    // The same number from the closed form with the exact eigenvalues: the
    // collapse is the algorithm's, not an artefact of the simulation. The
    // product formula moves the phases slightly; two per cent covers it.
    let size = f64::from(1u32 << BITS);
    let weights: Vec<f64> = columns
        .iter()
        .map(|column| eft_support::inner(column, state.amplitudes()).norm_sqr())
        .collect();
    let mut predicted = 0.0;
    for offset in [-1.0, 0.0, 1.0] {
        let y = bin(exact) as f64 + offset;
        for (energy, weight) in energies.iter().zip(&weights) {
            let position = (-energy * TAU / (2.0 * std::f64::consts::PI)).rem_euclid(1.0) * size;
            predicted += weight * kernel(position - y);
        }
    }
    assert!(
        (predicted - collapsed).abs() < 0.02,
        "{predicted} vs {collapsed}"
    );

    // The same state, the estimators of this crate.
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    assert!((system.classical().unwrap().unwrap().overlap - p0).abs() < 1e-9);

    // Krylov: five vectors hold the five levels the state has weight on.
    for unitary in [Unitary::Exact { time: 0.4 }, Unitary::Walk] {
        let out = krylov::run(&ctx, &system, &krylov::Options::new(unitary, 5)).unwrap();
        assert!((out.solution.energy - exact).abs() < 1e-6, "{unitary:?}");
    }
    // Statistical phase estimation, sampled at its guaranteed count.
    let coarse = statistical_phase_estimation::run(
        &ctx,
        &system,
        &statistical_phase_estimation::Options {
            seed: Some(5),
            ..statistical_phase_estimation::Options::new(0.1, 0.15)
        },
    )
    .unwrap();
    assert!((coarse.solution.energy - exact).abs() <= 0.1);
    // The Gaussian filter, refining that estimate with shallower circuits.
    let prior = gaussian_filter::Prior {
        energy: coarse.solution.energy,
        radius: 0.1,
    };
    let fine = gaussian_filter::run(
        &ctx,
        &system,
        &gaussian_filter::Options {
            sampling: gaussian_filter::Sampling::Analytic,
            ..gaussian_filter::Options::new(0.01, 0.15, gap, prior)
        },
    )
    .unwrap();
    assert!((fine.solution.energy - exact).abs() <= 0.01);
    assert!(fine.design.max_evolution_time < coarse.design.max_evolution_time);
    // Robust phase estimation has no guarantee here, and says so.
    let refused = robust_phase_estimation::design(
        &system,
        &robust_phase_estimation::Options::new(0.01, 0.15),
    );
    assert!(matches!(refused, Err(QError::InvalidInput { .. })));
}

/// Random Hermitian Pauli sums with complex matrices, three qubits: every
/// estimator returns the ground energy within its stated error. The
/// reference spectrum is a Rayleigh–Ritz over the whole computational basis
/// with `PauliSum::apply` — no code of this crate — and the initial state
/// leans on the lowest eigenvector with a random admixture.
#[test]
fn random_hermitian_sums_are_estimated_by_every_method() {
    let ctx = Ctx::new();
    let mut rng = qemicore_sim::rng::SplitMix64::new(606);
    for case in 0..2 {
        let h = random_hermitian(&mut rng, 3, 9);
        assert!(h.to_matrix().is_err(), "case {case}: the matrix is complex");
        let basis: Vec<Vec<Complex>> = (0..8)
            .map(|i| {
                let mut e = vec![Complex::ZERO; 8];
                e[i] = Complex::ONE;
                e
            })
            .collect();
        let energies = ritz_values(&ctx, &h, &basis);
        let (exact, gap) = (energies[0], energies[1] - energies[0]);
        // Lean on the lowest eigenvector: project a random state towards it
        // by a few steps of (shift − H), which needs no eigenvector.
        let shift = h.one_norm();
        let mut raw: Vec<Complex> = (0..8)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        for _ in 0..12 {
            let image = h.apply(&raw).unwrap();
            raw = raw
                .iter()
                .zip(&image)
                .map(|(v, hv)| v.scale(shift) - *hv)
                .collect();
            let norm = eft_support::norm(&raw);
            raw = raw.iter().map(|z| z.scale(1.0 / norm)).collect();
        }
        let state = state_of(3, &raw);
        let system = System::with_spectrum(&ctx, &h, &state).unwrap();
        let classical = system.classical().unwrap().unwrap();
        assert!((classical.ground_energy - exact).abs() < 1e-9);
        assert!((classical.lowest_eigenvalue - exact).abs() < 1e-9);
        let eta = 0.9 * classical.overlap;
        assert!(eta > 0.1, "case {case}: overlap {}", classical.overlap);

        let walk = krylov::run(&ctx, &system, &krylov::Options::new(Unitary::Walk, 8)).unwrap();
        // The Chebyshev vectors of a state this close to an eigenvector are
        // nearly dependent: directions fall below the threshold, the report
        // says how many, and the Ritz value pays a few 1e-7 for them.
        assert!(walk.solved.kept < 8 && walk.solved.dropped.len() == 8 - walk.solved.kept);
        assert!((walk.solution.energy - exact).abs() < 1e-5, "case {case}");
        assert!(walk.solution.energy >= exact - 1e-9);

        let coarse = statistical_phase_estimation::run(
            &ctx,
            &system,
            &statistical_phase_estimation::Options {
                seed: Some(case),
                ..statistical_phase_estimation::Options::new(0.05, eta)
            },
        )
        .unwrap();
        assert!(
            (coarse.solution.energy - exact).abs() <= 0.05,
            "case {case}"
        );

        if gap > 0.5 {
            let prior = gaussian_filter::Prior {
                energy: coarse.solution.energy,
                radius: 0.05,
            };
            let fine = gaussian_filter::run(
                &ctx,
                &system,
                &gaussian_filter::Options {
                    sampling: gaussian_filter::Sampling::Analytic,
                    ..gaussian_filter::Options::new(0.005, eta, gap, prior)
                },
            )
            .unwrap();
            assert!((fine.solution.energy - exact).abs() <= 0.005, "case {case}");
        }
        if eta > robust_phase_estimation::MIN_OVERLAP {
            let out = robust_phase_estimation::run(
                &ctx,
                &system,
                &robust_phase_estimation::Options {
                    seed: Some(case),
                    ..robust_phase_estimation::Options::new(0.005, eta)
                },
            )
            .unwrap();
            assert!((out.solution.energy - exact).abs() < out.design.precision);
        }
    }
}
