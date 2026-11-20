//! The quantum solvers for vibrations and dynamics against their
//! classical defaults on the same discretisation.
//!
//! Every system is tiny: two vibrational modes of three levels (four or six
//! qubits), two or three vibronic modes, grids of at most nine qubits, and
//! H₂ in STO-3G on four qubits.

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_opt::anharmonic::bosonic_resource;
use qemicore_opt::anharmonic::duschinsky::franck_condon;
use qemicore_opt::anharmonic::force_field::QuarticForceField;
use qemicore_opt::anharmonic::quantum::electronic::{
    self, ElectronDynamicsProblem, ExactPropagator, TrotterCircuit,
};
use qemicore_opt::anharmonic::quantum::nuclear::{
    self, GridCircuit, SplitOperator, WavepacketProblem, potential_along_mode,
};
use qemicore_opt::anharmonic::quantum::vibrational::{
    self, BosonicSimulation, Vci, VibrationalProblem, bosonic,
};
use qemicore_opt::anharmonic::quantum::vibronic::{
    self, BosonSampling, ExactFranckCondon, VibronicProblem,
};
use qemicore_opt::anharmonic::quantum::{Basis, Registry, Route, Solver, Verdict, run};
use qemicore_opt::anharmonic::watson;
use qemicore_qir::nuclear::{Grid, Propagation, Surfaces};
use qemicore_qir::vibrational::{Encoding, encode};
use qemicore_qir::vibronic::Device;
use qemicore_resource::bosonic as cost;
use qemicore_resource::dynamics::{Order, Settings};
use qemicore_resource::trotter_check;
use qemicore_tensor::dense::Matrix;

/// Two modes of the model force field of `tests/anharmonic_bosonic.rs`.
fn field() -> QuarticForceField {
    QuarticForceField::new(
        &[820.0, 1310.0],
        &[
            ([0, 0, 0], -70.0),
            ([1, 1, 1], 95.0),
            ([0, 0, 1], 42.0),
            ([0, 1, 1], 28.0),
        ],
        &[
            ([0, 0, 0, 0], 9.0),
            ([1, 1, 1, 1], 14.0),
            ([0, 0, 1, 1], -5.0),
            ([0, 0, 0, 1], 3.0),
        ],
    )
    .unwrap()
}

fn problem() -> VibrationalProblem {
    VibrationalProblem {
        hamiltonian: watson::from_force_field(&field(), &[3, 3]).unwrap(),
    }
}

fn error_value(errors: &[qemicore_opt::anharmonic::quantum::ErrorTerm], name: &str) -> f64 {
    errors
        .iter()
        .find(|e| e.name == name)
        .and_then(|e| e.value)
        .unwrap()
}

/// **Bosonic Hamiltonian simulation recovers the VCI fundamentals.** Two
/// modes of three levels: VCI diagonalises all nine configurations; the
/// quantum solver runs the encoded Hamiltonian's second-order Trotter step on
/// the statevector (four qubits binary and Gray, six unary) and reads the
/// energies from autocorrelation series. They agree within the Trotter bound
/// (rigorous, and loose) and within 0.1 cm⁻¹ (measured), and the
/// discrepancy is Trotter error: halving the step cuts it about fourfold.
#[test]
fn bosonic_simulation_recovers_the_vci_fundamentals() {
    let ctx = Ctx::new();
    let problem = problem();
    let classical = Vci.solve(&ctx, &problem).unwrap();
    for (encoding, samples) in [
        (Encoding::Binary, 512),
        (Encoding::Gray, 512),
        (Encoding::Unary, 256),
    ] {
        let solver = BosonicSimulation {
            encoding,
            samples,
            ..BosonicSimulation::default()
        };
        let quantum = solver.solve(&ctx, &problem).unwrap();
        let bound = error_value(&quantum.errors, "trotter");
        for (q, c) in quantum.fundamentals.iter().zip(&classical.fundamentals) {
            let gap = (q - c).abs();
            assert!(gap <= bound, "{encoding:?}: {gap} > bound {bound}");
            assert!(gap < 0.1, "{encoding:?}: {q} vs {c}");
        }
        assert!((quantum.ground - classical.ground).abs() < 0.1);
        // Canonical term order keeps the code space: see qir::vibrational.
        assert!(quantum.leakage.unwrap() < 1e-12, "{encoding:?}");
        assert_eq!(
            quantum.qubits.unwrap(),
            if encoding == Encoding::Unary { 6 } else { 4 }
        );
    }
    // Trotter, not resolution: half the step, a quarter of the error.
    let coarse = BosonicSimulation {
        samples: 256,
        ..BosonicSimulation::default()
    };
    let lambda = {
        let encoded = encode(
            &ctx,
            &bosonic(&problem.hamiltonian).unwrap(),
            Encoding::Binary,
        )
        .unwrap();
        encoded.one_norm()
    };
    let delta = 0.5 * std::f64::consts::PI / lambda;
    let at = |step: f64| {
        BosonicSimulation {
            time_step: Some(step),
            ..coarse
        }
        .solve(&ctx, &problem)
        .unwrap()
        .fundamentals[1]
            - classical.fundamentals[1]
    };
    let (e1, e2) = (at(delta), at(0.5 * delta));
    assert!(
        (e1 / e2 - 4.0).abs() < 0.5,
        "errors {e1:.3e} and {e2:.3e} do not fall as the square of the step"
    );
}

/// The binary encoding of `qemicore_qir` is the operator
/// `bosonic_resource` counts, string for string.
#[test]
fn the_qir_binary_operator_is_the_one_bosonic_resource_counts() {
    let ctx = Ctx::new();
    for levels in [[3, 3], [4, 4], [2, 4]] {
        let h = watson::from_force_field(&field(), &levels).unwrap();
        let counted = bosonic_resource::run(&ctx, &h, &bosonic_resource::Settings::default())
            .unwrap()
            .binary;
        let built = encode(&ctx, &bosonic(&h).unwrap(), Encoding::Binary).unwrap();
        let operator = counted.operator.unwrap();
        assert_eq!(built.operator.len(), operator.len() + 1, "{levels:?}");
        assert!((built.identity() - counted.identity_coefficient.unwrap()).abs() < 1e-9);
        for term in operator {
            let string = PauliString {
                x: u64::try_from(term.x).unwrap(),
                z: u64::try_from(term.z).unwrap(),
            };
            let c = built.operator.coefficient(&string).re;
            assert!((c - term.coefficient).abs() < 1e-9, "{levels:?}");
        }
    }
}

/// The step count `bosonic_resource` could not give: commutator-norm steps
/// and a T count for a 1 cm⁻¹ resolution, and the bound checked by running
/// the bosonic circuit it licenses.
#[test]
fn the_bosonic_step_count_is_bounded_costed_and_checked() {
    let ctx = Ctx::new();
    let h = bosonic(&problem().hamiltonian).unwrap();
    let encoded = encode(&ctx, &h, Encoding::Binary).unwrap();
    let time = cost::time_for_resolution(1.0).unwrap();
    let estimate = cost::run(
        &encoded.operator,
        &cost::Settings {
            time,
            trotter_error: 1e-2,
            synthesis_error: 1e-2,
            order: Order::Second,
        },
    )
    .unwrap();
    assert_eq!(estimate.qubits, 4);
    assert!(estimate.dynamics.steps > 1);
    assert!(estimate.t_count > estimate.rotations * 9);
    // The bound, run: a short evolution so the circuit stays small.
    let mut psi = vec![Complex::ZERO; 16];
    psi[encoded.layout.index(&[1, 0]).unwrap()] = Complex::ONE;
    let check = trotter_check::run(
        &ctx,
        &encoded.operator,
        &psi,
        Settings {
            time: 2e-3,
            error: 1e-3,
            order: Order::Second,
        },
    )
    .unwrap();
    assert!(check.within_target, "{}", check.model);
}

/// The registry: classical by the verdict; the quantum solver when the
/// verdict says quantum; a refusal recorded and the default run when the
/// quantum solver cannot take the problem.
#[test]
fn the_vibrational_registry_follows_the_verdict_and_falls_back() {
    let ctx = Ctx::new();
    let problem = problem();
    let quantum = BosonicSimulation {
        samples: 64,
        ..BosonicSimulation::default()
    };
    let registry = Registry::new(&Vci).unwrap().with(&quantum);
    let verdict = vibrational::verdict(&problem);
    assert_eq!(verdict.route, Route::Classical);
    let outcome = run(&ctx, &registry, &verdict, &problem).unwrap();
    assert_eq!(outcome.solution.solver.name, "vci");
    assert!(!outcome.choice.fallback);
    let forced = Verdict::quantum("test: the quantum route is asked for");
    let outcome = run(&ctx, &registry, &forced, &problem).unwrap();
    assert_eq!(outcome.solution.solver.name, "bosonic_simulation_binary");
    // Twenty-one unary qubits: refused before any work, recorded, default run.
    let wide = VibrationalProblem {
        hamiltonian: problem.hamiltonian.with_levels(&[11, 10]).unwrap(),
    };
    let unary = BosonicSimulation {
        encoding: Encoding::Unary,
        ..quantum
    };
    let registry = Registry::new(&Vci).unwrap().with(&unary);
    let outcome = run(&ctx, &registry, &forced, &wide).unwrap();
    assert!(outcome.choice.fallback);
    assert_eq!(outcome.choice.declined.len(), 1);
    assert!(outcome.choice.summary().contains("declined"));
    assert!(Registry::new(&quantum).is_err());
}

fn rotation(angle: f64) -> Matrix<f64> {
    let (s, c) = angle.sin_cos();
    let mut j = Matrix::zeros(2, 2);
    j.set(0, 0, c);
    j.set(0, 1, -s);
    j.set(1, 0, s);
    j.set(1, 1, c);
    j
}

fn three_mode_rotation() -> Matrix<f64> {
    // A product of two plane rotations: orthogonal by construction.
    let (s1, c1) = 0.3_f64.sin_cos();
    let (s2, c2) = (-0.2_f64).sin_cos();
    let a = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]];
    let b = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]];
    let mut j = Matrix::zeros(3, 3);
    for (i, row) in a.iter().enumerate() {
        for k in 0..3 {
            j.set(
                i,
                k,
                row.iter().zip(&b).map(|(x, column)| x * column[k]).sum(),
            );
        }
    }
    j
}

/// **The boson sampler is the Franck–Condon profile.** The device's output
/// amplitudes — squeezers, interferometer and displacement, by loop
/// hafnians — equal the Sharp–Rosenstock overlaps of `duschinsky` state by
/// state, sign included, for two and three modes with rotation, frequency
/// change and displacement.
#[test]
fn the_device_amplitudes_are_the_franck_condon_overlaps() {
    let ctx = Ctx::new();
    let cases: [(Vec<f64>, Vec<f64>, Matrix<f64>, Vec<f64>); 2] = [
        (
            vec![900.0, 1500.0],
            vec![780.0, 1650.0],
            rotation(0.35),
            vec![0.8, -0.5],
        ),
        (
            vec![700.0, 1100.0, 1600.0],
            vec![650.0, 1180.0, 1450.0],
            three_mode_rotation(),
            vec![0.6, 0.0, -0.9],
        ),
    ];
    for (wi, wf, j, d) in cases {
        let profile = franck_condon(&ctx, &wi, &wf, &j, &d, 5).unwrap();
        let device = Device::new(&ctx, &wi, &wf, &j, &d).unwrap();
        for transition in &profile.transitions {
            let amplitude = device.amplitude(&transition.quanta).unwrap();
            assert!(
                (amplitude - transition.amplitude).abs() < 1e-12,
                "{:?}: {amplitude} vs {}",
                transition.quanta,
                transition.amplitude
            );
        }
    }
}

/// Sampled, the histogram is within the Hoeffding bound of the exact one,
/// identical for one seed, and the photonic resource figures come with it.
#[test]
fn boson_sampling_reproduces_the_profile_within_its_bound() {
    let ctx = Ctx::new();
    let problem = VibronicProblem {
        initial_wavenumbers: vec![900.0, 1500.0],
        final_wavenumbers: vec![780.0, 1650.0],
        rotation: rotation(0.35),
        displacement: vec![0.8, -0.5],
        max_quanta: 6,
        bin_width: 200.0,
        samples: 20_000,
        seed: 7,
    };
    let exact = ExactFranckCondon.solve(&ctx, &problem).unwrap();
    let sampled = BosonSampling.solve(&ctx, &problem).unwrap();
    let epsilon = error_value(&sampled.errors, "sampling");
    assert_eq!(exact.histogram.len(), sampled.histogram.len());
    for (e, s) in exact.histogram.iter().zip(&sampled.histogram) {
        assert!((e - s).abs() <= epsilon, "{e} vs {s} beyond {epsilon}");
    }
    assert!((exact.overflow - sampled.errors[1].value.unwrap()).abs() < 1e-12);
    let again = BosonSampling.solve(&ctx, &problem).unwrap();
    assert_eq!(again.histogram, sampled.histogram);
    let photonic = sampled.photonic.unwrap();
    assert_eq!(photonic.modes, 2);
    assert!(photonic.samples > 0 && photonic.max_squeezing_db > 0.0);
    assert_eq!(vibronic::verdict(&problem).route, Route::Classical);
    let registry = Registry::new(&ExactFranckCondon)
        .unwrap()
        .with(&BosonSampling);
    let outcome = run(&ctx, &registry, &Verdict::quantum("asked"), &problem).unwrap();
    assert_eq!(outcome.solution.solver.name, "gaussian_boson_sampling");
}

fn gaussian(grid: Grid, centre: f64, width: f64, momentum: f64, components: usize) -> Vec<Complex> {
    let mut psi: Vec<Complex> = (0..grid.points())
        .map(|j| {
            let x = grid.position(j) - centre;
            let (s, c) = (momentum * x).sin_cos();
            Complex::new(c, s).scale((-x * x / (2.0 * width * width)).exp())
        })
        .collect();
    let norm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    for z in &mut psi {
        *z = z.scale(1.0 / norm);
    }
    psi.resize(grid.points() * components, Complex::ZERO);
    psi
}

fn largest_gap(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |acc, (x, y)| acc.max((*x - *y).abs()))
}

/// **A wavepacket on the force field's own surface.** Mode 0's anharmonic cut
/// on a seven-qubit grid: the grid circuit on the statevector and the FFT
/// split-operator agree to rounding, and the autocorrelation returns near
/// one after a harmonic period.
#[test]
fn a_wavepacket_on_the_force_field_surface_runs_as_a_circuit() {
    let ctx = Ctx::new();
    let grid = Grid {
        qubits: 7,
        start: -7.0,
        spacing: 14.0 / 128.0,
    };
    let (potential, mass) = potential_along_mode(&field(), 0, grid).unwrap();
    let period = 2.0 * std::f64::consts::PI / 820.0;
    let propagation =
        Propagation::new(grid, mass, Surfaces::Single(potential), period / 40.0).unwrap();
    let problem = WavepacketProblem {
        propagation,
        initial: gaussian(grid, 1.0, 1.0, 0.0, 1),
        steps: 40,
    };
    let classical = SplitOperator.solve(&ctx, &problem).unwrap();
    let quantum = GridCircuit.solve(&ctx, &problem).unwrap();
    assert!(largest_gap(&classical.state, &quantum.state) < 1e-10);
    assert!(quantum.rotations_per_step.unwrap() > 0);
    let back = classical.autocorrelation.last().unwrap().abs();
    assert!(
        back > 0.9,
        "anharmonic, but near one after a harmonic period: {back}"
    );
    assert!(error_value(&classical.errors, "boundary") < 1e-6);
    assert_eq!(nuclear::verdict(&problem).route, Route::Classical);
}

/// **Nonadiabatic dynamics on two coupled surfaces, nine qubits.** A
/// Tully-like avoided crossing (parameters of this test, not a published
/// model): eight position qubits and the electronic qubit. Circuit and
/// classical step agree to rounding, and the packet crossing the coupling
/// region transfers population to the other surface.
#[test]
fn coupled_surfaces_run_on_nine_qubits() {
    let ctx = Ctx::new();
    let grid = Grid {
        qubits: 8,
        start: -10.0,
        spacing: 20.0 / 256.0,
    };
    let x = |j| grid.position(j);
    let lower: Vec<f64> = (0..256).map(|j| 0.01 * (1.6 * x(j)).tanh()).collect();
    let upper: Vec<f64> = lower.iter().map(|v| -v).collect();
    let coupling: Vec<f64> = (0..256).map(|j| 0.005 * (-x(j) * x(j)).exp()).collect();
    let propagation = Propagation::new(
        grid,
        2000.0,
        Surfaces::Coupled {
            lower,
            upper,
            coupling,
        },
        20.0,
    )
    .unwrap();
    let problem = WavepacketProblem {
        propagation,
        initial: gaussian(grid, -2.0, 1.0, 15.0, 2),
        steps: 12,
    };
    assert_eq!(problem.propagation.qubits(), 9);
    let classical = SplitOperator.solve(&ctx, &problem).unwrap();
    let quantum = GridCircuit.solve(&ctx, &problem).unwrap();
    assert!(largest_gap(&classical.state, &quantum.state) < 1e-10);
    assert!(quantum.populations[1] > 1e-3, "{:?}", quantum.populations);
    assert!((quantum.populations.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(quantum.errors.iter().any(|e| e.basis == Basis::Bound));
}

/// H₂/STO-3G at 1.4 bohr, the integrals `qemicore_resource::dynamics`'s tests
/// use (Szabo–Ostlund).
fn h2() -> PauliSum {
    let mut h1 = Matrix::zeros(2, 2);
    h1.set(0, 0, -1.2528);
    h1.set(1, 1, -0.4756);
    let mut eri = vec![0.0; 16];
    let idx = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    eri[idx(0, 0, 0, 0)] = 0.6746;
    eri[idx(1, 1, 1, 1)] = 0.6975;
    eri[idx(0, 0, 1, 1)] = 0.6636;
    eri[idx(1, 1, 0, 0)] = 0.6636;
    for (p, q, r, s) in [(0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 1, 0)] {
        eri[idx(p, q, r, s)] = 0.1813;
    }
    qemicore_ops::jordan_wigner::hamiltonian(&h1, &eri).unwrap()
}

/// **Real-time electron dynamics, run.** H₂ on four qubits: the quantum
/// solver emits the bound's Trotter circuit, runs it, and lands within the
/// target of the classical exact evolution; the check rides on the result.
#[test]
fn electron_dynamics_runs_the_bound_and_meets_it() {
    let ctx = Ctx::new();
    let mut psi = vec![Complex::ZERO; 16];
    psi[0b0011] = Complex::real(0.8);
    psi[0b1100] = Complex::real(0.6);
    let problem = ElectronDynamicsProblem {
        hamiltonian: h2(),
        initial: psi,
        settings: Settings {
            time: 3.0,
            error: 1e-3,
            order: Order::Second,
        },
    };
    let exact = ExactPropagator.solve(&ctx, &problem).unwrap();
    let registry = Registry::new(&ExactPropagator)
        .unwrap()
        .with(&TrotterCircuit);
    let outcome = run(&ctx, &registry, &Verdict::quantum("asked"), &problem).unwrap();
    let check = outcome.solution.check.as_ref().unwrap();
    assert!(check.within_target);
    let distance = exact
        .state
        .iter()
        .zip(&outcome.solution.state)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!(distance <= 1e-3, "{distance}");
    assert_eq!(electronic::verdict(&problem).route, Route::Classical);
    // A malformed state is refused by the problem, not by a solver.
    let bad = ElectronDynamicsProblem {
        initial: vec![Complex::ONE; 16],
        ..problem
    };
    assert!(matches!(
        run(&ctx, &registry, &Verdict::quantum("asked"), &bad),
        Err(QError::InvalidInput { .. })
    ));
}
