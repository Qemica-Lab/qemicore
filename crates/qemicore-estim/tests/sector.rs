//! The particle-number-sector simulator against the statevector backend
//! and exact diagonalisation.
//!
//! Every kernel is applied to the same state twice: in the sector, and on
//! the `2m` qubits of the Jordan–Wigner register by `qemicore_sim`'s
//! statevector backend running a circuit of Pauli rotations that is exactly
//! the same unitary. The two states must agree amplitude for amplitude to
//! `1e-12` after the sector state is written on the register. Evolution
//! under a Hamiltonian has no exact circuit, so its reference is the
//! spectral evolution of `qemicore_ops::fock::evolve_exact` on the
//! Jordan–Wigner Hamiltonian.
//!
//! The systems are tiny: minimal-basis H2 (4 qubits), random integrals
//! over three orbitals (6 qubits), the CAS(4,4) Hamiltonian of water in
//! STO-3G written by PySCF (8 qubits) and random integrals over six
//! orbitals (12 qubits). The one comparison of cost, at 20 qubits, is
//! ignored by default and was run once in an optimised build.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "bitwise comparisons, small test indices and counts, tests that list their cases"
)]

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::direct::shared::SectorSpace;
use qemicore_corr::casci::{self, Sector};
use qemicore_estim::sector::{
    self, DEFAULT_TOLERANCE, Diagonal, Hamiltonian, Simulator, Spins, State,
};
use qemicore_ops::{Complex, PauliSum, fock, jordan_wigner};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::pauli_rotation;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;

const CAS44: &str =
    include_str!("../../qemicore-interop/tests/fixtures/pyscf/h2o_sto3g_cas44.fcidump");

fn sector(alpha: usize, beta: usize) -> Sector {
    Sector { alpha, beta }
}

/// Water CAS(4,4) in STO-3G: four orbitals, two electrons of each spin.
fn cas44() -> (ActiveHamiltonian, Sector) {
    let (one_body, two_body, core_energy, electrons) = support::read_fcidump(CAS44);
    (
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy,
        },
        sector(electrons / 2, electrons / 2),
    )
}

fn random_hamiltonian(seed: u64, m: usize) -> ActiveHamiltonian {
    let mut rng = SplitMix64::new(seed);
    let (one_body, two_body) = support::random_integrals(&mut rng, m);
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.37,
    }
}

/// A random complex state of the sector, on the register.
fn random_state(seed: u64, m: usize, sector: Sector) -> Statevector {
    let mut rng = SplitMix64::new(seed);
    let even = (0..2 * m)
        .filter(|q| q % 2 == 0)
        .fold(0_usize, |acc, q| acc | 1 << q);
    let raw: Vec<Complex> = (0..1_usize << (2 * m))
        .map(|bits| {
            let z = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            if (bits & even).count_ones() as usize == sector.alpha
                && (bits & !even).count_ones() as usize == sector.beta
            {
                z
            } else {
                Complex::ZERO
            }
        })
        .collect();
    support::normalised(2 * m, &raw)
}

fn number(qubits: usize, j: usize) -> PauliSum {
    jordan_wigner::ladder(qubits, j, true)
        .unwrap()
        .mul(&jordan_wigner::ladder(qubits, j, false).unwrap())
}

/// `θ (a†_b a_a − a†_a a_b)` on spin orbitals `a`, `b`.
fn hop(qubits: usize, a: usize, b: usize, theta: f64) -> PauliSum {
    let ladder = |j, create| jordan_wigner::ladder(qubits, j, create).unwrap();
    let mut forward = ladder(b, true).mul(&ladder(a, false));
    let mut back = ladder(a, true).mul(&ladder(b, false));
    back.scale(Complex::real(-1.0));
    forward.add_sum(&back);
    forward.scale(Complex::real(theta));
    forward
}

/// Append `exp(K)` for an anti-Hermitian `K` whose Pauli terms commute:
/// `K = −iA` with `A` real, and `exp(−iA)` is the product of its terms'
/// rotations.
fn append_exponential(circuit: &mut Circuit, k: &PauliSum) {
    let mut a = k.clone();
    a.scale(Complex::I);
    a.prune(1e-14);
    let terms: Vec<_> = a.terms().map(|(s, c)| (*s, *c)).collect();
    for (i, (first, _)) in terms.iter().enumerate() {
        for (second, _) in &terms[..i] {
            assert!(first.commutes(second), "the terms must commute");
        }
    }
    for (string, c) in terms {
        assert!(c.im.abs() < 1e-14, "the generator must be anti-Hermitian");
        pauli_rotation::emit(circuit, &string, c.re, None).unwrap();
    }
}

fn run(ctx: &Ctx, state: &Statevector, circuit: &Circuit) -> Statevector {
    let options = statevector::Options {
        seed: Some(0),
        ..statevector::Options::default()
    };
    statevector::evolve(ctx, state.clone(), circuit, &options)
        .unwrap()
        .state
}

fn distance(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0, f64::max)
}

/// The state on the register. A unit state goes through
/// `Simulator::to_statevector`; one evolved to a loose tolerance, whose norm
/// the statevector backend would refuse, is written out amplitude by
/// amplitude.
fn on_register(ctx: &Ctx, simulator: &Simulator, state: &State) -> Vec<Complex> {
    if (state.norm_squared() - 1.0).abs() <= 1e-11 {
        return simulator
            .to_statevector(ctx, state)
            .unwrap()
            .amplitudes()
            .to_vec();
    }
    let mut out = vec![Complex::ZERO; 1 << (2 * simulator.space().orbitals())];
    for word in simulator.space().determinants() {
        out[word as usize] = simulator.amplitude(state, word).unwrap();
    }
    out
}

#[test]
fn a_state_goes_to_the_register_and_back_unchanged() {
    let ctx = Ctx::new();
    for (m, s) in [(2, sector(1, 1)), (3, sector(2, 1)), (4, sector(2, 2))] {
        let simulator = Simulator::new(&ctx, m, s).unwrap();
        let full = random_state(11, m, s);
        let state = simulator.from_statevector(&ctx, &full).unwrap();
        assert_eq!(state.dimension(), simulator.dimension());
        let back = simulator.to_statevector(&ctx, &state).unwrap();
        for (x, y) in full.amplitudes().iter().zip(back.amplitudes()) {
            assert_eq!(x.re.to_bits(), y.re.to_bits());
            assert_eq!(x.im.to_bits(), y.im.to_bits());
        }
        // Each amplitude is the register's, and a basis state is a basis state.
        for word in simulator.space().determinants() {
            let z = simulator.amplitude(&state, word).unwrap();
            assert_eq!(z, full.amplitudes()[word as usize]);
            let basis = simulator.determinant(&ctx, word).unwrap();
            let register = on_register(&ctx, &simulator, &basis);
            assert_eq!(register[word as usize], Complex::ONE);
            assert_eq!(basis.norm_squared(), 1.0);
        }
        // The overlap is the register's.
        let other = simulator
            .from_statevector(&ctx, &random_state(12, m, s))
            .unwrap();
        let expected = full.inner(&random_state(12, m, s)).unwrap();
        let got = state.inner(&other).unwrap();
        assert!((got - expected).abs() < 1e-14);
    }
}

#[test]
fn a_reference_of_the_dense_solver_is_read_in_its_own_convention() {
    let ctx = Ctx::new();
    let (h, s) = cas44();
    let exact = casci::run(&ctx, &h, s).unwrap();
    let simulator = Simulator::new(&ctx, 4, s).unwrap();
    let state = simulator
        .from_determinants(&ctx, &exact.determinants, &exact.coefficients)
        .unwrap();
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let energy = simulator.energy(&ctx, &state, &hamiltonian).unwrap();
    assert!((energy - exact.energy).abs() < 1e-11, "{energy}");
    for (&word, &c) in exact.determinants.iter().zip(&exact.coefficients) {
        assert_eq!(simulator.amplitude(&state, word).unwrap(), Complex::real(c));
    }
}

#[test]
fn givens_rotations_match_the_statevector_backend() {
    let ctx = Ctx::new();
    for (m, s) in [(3, sector(2, 1)), (4, sector(2, 2)), (4, sector(1, 3))] {
        let simulator = Simulator::new(&ctx, m, s).unwrap();
        let full = random_state(3, m, s);
        let cases = [
            (Spins::Alpha, 0, 1, 0.37),
            (Spins::Alpha, 0, m - 1, -1.2),
            (Spins::Beta, 1, 2, 2.9),
            (Spins::Beta, m - 1, 0, 0.8),
            (Spins::Both, 0, 2, -0.45),
        ];
        for (spins, p, q, theta) in cases {
            let mut state = simulator.from_statevector(&ctx, &full).unwrap();
            simulator
                .givens(&ctx, &mut state, spins, p, q, theta)
                .unwrap();
            let mut circuit = Circuit::new(2 * m, 0).unwrap();
            let offsets: &[usize] = match spins {
                Spins::Alpha => &[0],
                Spins::Beta => &[1],
                Spins::Both => &[0, 1],
            };
            for &spin in offsets {
                append_exponential(&mut circuit, &hop(2 * m, 2 * p + spin, 2 * q + spin, theta));
            }
            let reference = run(&ctx, &full, &circuit);
            let d = distance(
                &on_register(&ctx, &simulator, &state),
                reference.amplitudes(),
            );
            assert!(d < 1e-12, "m = {m}, {spins:?} ({p}, {q}): {d:e}");
        }
    }
}

/// One rotation by the product of the matrices is the circuit of the
/// factors: orbital rotations compose as their matrices do, complex phases
/// included.
#[test]
fn a_general_unitary_is_the_circuit_of_its_factors() {
    let ctx = Ctx::new();
    let (m, s) = (4, sector(2, 2));
    let simulator = Simulator::new(&ctx, m, s).unwrap();
    let full = random_state(5, m, s);
    for (spins, offsets) in [
        (Spins::Alpha, &[0_usize][..]),
        (Spins::Beta, &[1][..]),
        (Spins::Both, &[0, 1][..]),
    ] {
        // Factors in the order they are applied: rotations and phases.
        let rotations: [(usize, usize, f64); 4] =
            [(0, 2, 0.7), (1, 3, -0.3), (2, 3, 1.9), (0, 1, 0.55)];
        let phases: [(usize, f64); 3] = [(1, 0.9), (3, -2.2), (0, 0.4)];
        let mut circuit = Circuit::new(2 * m, 0).unwrap();
        let mut u = Matrix::<Complex>::zeros(m, m);
        for p in 0..m {
            u.set(p, p, Complex::ONE);
        }
        // u ← factor · u.
        let left = |u: &mut Matrix<Complex>, factor: &Matrix<Complex>| {
            let mut out = Matrix::<Complex>::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    let mut acc = Complex::ZERO;
                    for k in 0..m {
                        acc += factor.get(i, k) * u.get(k, j);
                    }
                    out.set(i, j, acc);
                }
            }
            *u = out;
        };
        for step in 0..rotations.len() {
            let (p, q, theta) = rotations[step];
            let mut factor = Matrix::<Complex>::zeros(m, m);
            for r in 0..m {
                factor.set(r, r, Complex::ONE);
            }
            factor.set(p, p, Complex::real(theta.cos()));
            factor.set(q, q, Complex::real(theta.cos()));
            factor.set(q, p, Complex::real(theta.sin()));
            factor.set(p, q, Complex::real(-theta.sin()));
            left(&mut u, &factor);
            for &spin in offsets {
                append_exponential(&mut circuit, &hop(2 * m, 2 * p + spin, 2 * q + spin, theta));
            }
            if let Some(&(orbital, phi)) = phases.get(step) {
                let mut factor = Matrix::<Complex>::zeros(m, m);
                for r in 0..m {
                    factor.set(r, r, Complex::ONE);
                }
                factor.set(orbital, orbital, Complex::new(f64::cos(phi), f64::sin(phi)));
                left(&mut u, &factor);
                for &spin in offsets {
                    circuit
                        .gate(Gate::Phase(phi), &[2 * orbital + spin])
                        .unwrap();
                }
            }
        }
        let mut state = simulator.from_statevector(&ctx, &full).unwrap();
        let applied = simulator
            .rotate_orbitals(&ctx, &mut state, spins, &u)
            .unwrap();
        assert!(applied <= m * (m - 1) / 2);
        let reference = run(&ctx, &full, &circuit);
        let d = distance(
            &on_register(&ctx, &simulator, &state),
            reference.amplitudes(),
        );
        assert!(d < 1e-12, "{spins:?}: {d:e}");
        assert!((state.norm_squared() - 1.0).abs() < 1e-13);
    }
    // The identity applies nothing and changes nothing, to the bit.
    let mut identity = Matrix::<Complex>::zeros(m, m);
    for p in 0..m {
        identity.set(p, p, Complex::ONE);
    }
    let before = simulator.from_statevector(&ctx, &full).unwrap();
    let mut after = before.clone();
    assert_eq!(
        simulator
            .rotate_orbitals(&ctx, &mut after, Spins::Both, &identity)
            .unwrap(),
        0
    );
    assert_eq!(before, after);
}

#[test]
fn diagonal_evolution_matches_the_statevector_backend() {
    let ctx = Ctx::new();
    for (m, s) in [(3, sector(1, 2)), (4, sector(2, 2))] {
        let simulator = Simulator::new(&ctx, m, s).unwrap();
        let full = random_state(7, m, s);
        let mut rng = SplitMix64::new(21);
        let mut operator = Diagonal::zeros(m);
        for p in 0..m {
            operator.alpha[p] = rng.next_f64() - 0.5;
            operator.beta[p] = rng.next_f64() - 0.5;
            for q in 0..m {
                operator.alpha_beta.set(p, q, rng.next_f64() - 0.5);
            }
            for q in 0..=p {
                let (a, b) = (rng.next_f64() - 0.5, rng.next_f64() - 0.5);
                operator.alpha_alpha.set(p, q, a);
                operator.alpha_alpha.set(q, p, a);
                operator.beta_beta.set(p, q, b);
                operator.beta_beta.set(q, p, b);
            }
        }
        let time = 1.7;
        // D as a Pauli sum, from its definition.
        let qubits = 2 * m;
        let mut d = PauliSum::new(qubits).unwrap();
        let mut add = |term: PauliSum, c: f64| {
            let mut term = term;
            term.scale(Complex::real(c));
            d.add_sum(&term);
        };
        for p in 0..m {
            add(number(qubits, 2 * p), operator.alpha[p]);
            add(number(qubits, 2 * p + 1), operator.beta[p]);
            for q in 0..m {
                add(
                    number(qubits, 2 * p).mul(&number(qubits, 2 * q)),
                    0.5 * operator.alpha_alpha.get(p, q),
                );
                add(
                    number(qubits, 2 * p + 1).mul(&number(qubits, 2 * q + 1)),
                    0.5 * operator.beta_beta.get(p, q),
                );
                add(
                    number(qubits, 2 * p).mul(&number(qubits, 2 * q + 1)),
                    operator.alpha_beta.get(p, q),
                );
            }
        }
        // exp(−i t D) = exp(K), K = −i t D.
        d.scale(Complex::new(0.0, -time));
        let mut circuit = Circuit::new(qubits, 0).unwrap();
        append_exponential(&mut circuit, &d);
        let reference = run(&ctx, &full, &circuit);
        let mut state = simulator.from_statevector(&ctx, &full).unwrap();
        simulator
            .evolve_diagonal(&ctx, &mut state, &operator, time)
            .unwrap();
        let distance = distance(
            &on_register(&ctx, &simulator, &state),
            reference.amplitudes(),
        );
        assert!(distance < 1e-12, "m = {m}: {distance:e}");
    }
}

/// The systems an evolution is checked on, each with its register state.
fn evolution_cases() -> Vec<(&'static str, ActiveHamiltonian, Sector)> {
    let h2 = support::h2(&Ctx::new());
    let (water, water_sector) = cas44();
    vec![
        (
            "H2",
            ActiveHamiltonian {
                one_body: h2.one_body,
                two_body: h2.two_body,
                core_energy: 0.7,
            },
            sector(1, 1),
        ),
        (
            "random (2, 1) in 3",
            random_hamiltonian(31, 3),
            sector(2, 1),
        ),
        ("water CAS(4,4)", water, water_sector),
    ]
}

#[test]
fn evolution_matches_exact_diagonalisation_within_its_bound() {
    let ctx = Ctx::new();
    for (name, h, s) in evolution_cases() {
        let m = h.one_body.rows();
        let simulator = Simulator::new(&ctx, m, s).unwrap();
        let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
        let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
        let full = random_state(41, m, s);
        for time in [0.0, 0.1, 1.0, -2.5, 30.0] {
            let mut expected = fock::evolve_exact(&ctx, &pauli, full.amplitudes(), time).unwrap();
            let (sin, cos) = (h.core_energy * time).sin_cos();
            for z in &mut expected {
                *z = *z * Complex::new(cos, -sin);
            }
            for tolerance in [DEFAULT_TOLERANCE, 1e-6] {
                let mut state = simulator.from_statevector(&ctx, &full).unwrap();
                let report = simulator
                    .evolve(&ctx, &mut state, &hamiltonian, time, tolerance)
                    .unwrap();
                assert!(report.truncation_bound <= tolerance);
                assert_eq!(report.time, time);
                assert_eq!((report.lower, report.upper), hamiltonian.bounds());
                assert!(report.norm_drift.abs() <= 2.0 * tolerance + 1e-12);
                let got = on_register(&ctx, &simulator, &state);
                let error = got
                    .iter()
                    .zip(&expected)
                    .map(|(x, y)| (*x - *y).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                // The bound is on the truncation; rounding of the products
                // and of the reference's diagonalisation is beside it.
                assert!(
                    error <= tolerance + 5e-12,
                    "{name}, t = {time}, tol = {tolerance:e}: {error:e} with {} terms",
                    report.terms
                );
                if tolerance == DEFAULT_TOLERANCE {
                    let d = distance(&got, &expected);
                    assert!(d < 1e-11, "{name}, t = {time}: {d:e}");
                    if time.abs() <= 1.0 {
                        assert!(d < 1e-12, "{name}, t = {time}: {d:e}");
                    }
                }
            }
        }
        // A real start stays on the cheaper path: one product a term.
        let word = simulator.space().determinants()[0];
        let mut real = simulator.determinant(&ctx, word).unwrap();
        let report = simulator
            .evolve(&ctx, &mut real, &hamiltonian, 0.4, DEFAULT_TOLERANCE)
            .unwrap();
        assert_eq!(report.products, report.terms);
        let start = Statevector::basis(&ctx, 2 * m, word as usize).unwrap();
        let mut expected = fock::evolve_exact(&ctx, &pauli, start.amplitudes(), 0.4).unwrap();
        let (sin, cos) = (h.core_energy * 0.4).sin_cos();
        for z in &mut expected {
            *z = *z * Complex::new(cos, -sin);
        }
        let d = distance(&on_register(&ctx, &simulator, &real), &expected);
        assert!(d < 1e-12, "{name}: {d:e}");
        // Forward then back is the identity.
        simulator
            .evolve(&ctx, &mut real, &hamiltonian, -0.4, DEFAULT_TOLERANCE)
            .unwrap();
        let d = distance(&on_register(&ctx, &simulator, &real), start.amplitudes());
        assert!(d < 1e-12, "{name}: {d:e}");
    }
}

/// The interval the expansion rests on holds the sector's spectrum: its
/// lowest and highest eigenvalues, from the dense solver on `H` and `−H`.
#[test]
fn the_enclosure_holds_the_spectrum() {
    let ctx = Ctx::new();
    let mut cases = evolution_cases();
    cases.push((
        "random (2, 2) in 4",
        random_hamiltonian(32, 4),
        sector(2, 2),
    ));
    cases.push((
        "random (3, 1) in 5",
        random_hamiltonian(33, 5),
        sector(3, 1),
    ));
    for (name, h, s) in cases {
        let (lower, upper) = sector::spectral_enclosure(&ctx, &h, s).unwrap();
        let lowest = casci::run(&ctx, &h, s).unwrap().active_energy;
        let negated = ActiveHamiltonian {
            one_body: {
                let m = h.one_body.rows();
                let mut out = Matrix::square(m);
                for p in 0..m {
                    for q in 0..m {
                        out.set(p, q, -h.one_body.get(p, q));
                    }
                }
                out
            },
            two_body: h.two_body.iter().map(|v| -v).collect(),
            core_energy: 0.0,
        };
        let highest = -casci::run(&ctx, &negated, s).unwrap().active_energy;
        assert!(lower < lowest && highest < upper, "{name}");
        let ratio = (upper - lower) / (highest - lowest);
        // Recorded, not required: how much wider the interval is.
        println!(
            "{name}: spectrum [{lowest:.4}, {highest:.4}], enclosure [{lower:.4}, {upper:.4}], ratio {ratio:.2}"
        );
        assert!(ratio < 25.0, "{name}: {ratio}");
    }
}

#[test]
fn energies_and_densities_match_the_register() {
    let ctx = Ctx::new();
    let (water, water_sector) = cas44();
    for (h, s) in [
        (random_hamiltonian(51, 3), sector(1, 2)),
        (water, water_sector),
    ] {
        let m = h.one_body.rows();
        let simulator = Simulator::new(&ctx, m, s).unwrap();
        let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
        let full = random_state(61, m, s);
        let state = simulator.from_statevector(&ctx, &full).unwrap();
        let pauli = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).unwrap();
        let expected = full.expectation_sum(&ctx, &pauli).unwrap().re + h.core_energy;
        let energy = simulator.energy(&ctx, &state, &hamiltonian).unwrap();
        assert!((energy - expected).abs() < 1e-12, "{energy} vs {expected}");

        // D[i, j] = ⟨a†_j a_i⟩ by spin, against direct fermionic action.
        let n = 2 * m;
        let direct = support::direct_one(full.amplitudes(), n);
        let [alpha, beta] = simulator.one_particle_density(&ctx, &state).unwrap();
        let mut traces = [0.0, 0.0];
        for i in 0..m {
            traces[0] += alpha.get(i, i).re;
            traces[1] += beta.get(i, i).re;
            for j in 0..m {
                let a = alpha.get(i, j) - direct[(2 * i) * n + 2 * j];
                let b = beta.get(i, j) - direct[(2 * i + 1) * n + 2 * j + 1];
                assert!(a.abs() < 1e-13 && b.abs() < 1e-13, "({i}, {j})");
                // Hermitian.
                assert!((alpha.get(i, j) - alpha.get(j, i).conj()).abs() < 1e-14);
            }
        }
        assert!((traces[0] - s.alpha as f64).abs() < 1e-13);
        assert!((traces[1] - s.beta as f64).abs() < 1e-13);
        // A complex state has a density with an imaginary part.
        assert!((0..m).any(|i| (0..m).any(|j| alpha.get(i, j).im.abs() > 1e-3)));

        // Γ[t,u,v,w] = Σ_στ ⟨a†_tσ a†_vτ a_wτ a_uσ⟩.
        let two = support::direct_two(full.amplitudes(), n);
        let gamma = simulator.two_particle_density(&ctx, &state).unwrap();
        let at = |p: usize, q: usize, r: usize, t: usize| ((p * n + q) * n + r) * n + t;
        let mut contracted = 0.0;
        for t in 0..m {
            for u in 0..m {
                contracted += h.one_body.get(t, u) * (alpha.get(u, t).re + beta.get(u, t).re);
                for v in 0..m {
                    for w in 0..m {
                        let mut expected = Complex::ZERO;
                        for sigma in 0..2 {
                            for tau in 0..2 {
                                expected +=
                                    two[at(2 * t + sigma, 2 * u + sigma, 2 * v + tau, 2 * w + tau)];
                            }
                        }
                        let index = ((t * m + u) * m + v) * m + w;
                        assert!((gamma[index] - expected).abs() < 1e-13, "{t}{u}{v}{w}");
                        contracted += 0.5 * h.two_body[index] * gamma[index].re;
                    }
                }
            }
        }
        assert!((contracted + h.core_energy - energy).abs() < 1e-12);

        // The real parts are the direct solver's own contractions of the
        // real and of the imaginary part of the vector.
        let space: &SectorSpace = simulator.space();
        let [re_alpha, re_beta] = space.one_body_density(&ctx, state.real()).unwrap();
        let [im_alpha, im_beta] = space.one_body_density(&ctx, state.imaginary()).unwrap();
        let re_two = space.two_body_density(&ctx, state.real()).unwrap();
        let im_two = space.two_body_density(&ctx, state.imaginary()).unwrap();
        for i in 0..m {
            for j in 0..m {
                let shared = re_alpha[i * m + j] + im_alpha[i * m + j];
                assert!((alpha.get(i, j).re - shared).abs() < 1e-14);
                let shared = re_beta[i * m + j] + im_beta[i * m + j];
                assert!((beta.get(i, j).re - shared).abs() < 1e-14);
            }
        }
        for (index, value) in gamma.iter().enumerate() {
            assert!((value.re - re_two[index] - im_two[index]).abs() < 1e-14);
        }
    }
}

#[test]
fn samples_are_the_statevector_backends_for_one_seed() {
    let ctx = Ctx::new();
    let (h, s) = cas44();
    let simulator = Simulator::new(&ctx, 4, s).unwrap();
    let full = random_state(71, 4, s);
    let state = simulator.from_statevector(&ctx, &full).unwrap();
    for seed in [0, 1, 99] {
        let ours = simulator.sample(&ctx, &state, 2000, seed).unwrap();
        let theirs = full.sample(&ctx, 2000, seed).unwrap();
        assert_eq!(ours.len(), 2000);
        assert!(ours.iter().zip(&theirs).all(|(&a, &b)| a == b as u64));
    }
    // Counts are the histogram, ascending, and hold every shot.
    let counts = sector::counts(simulator.sample(&ctx, &state, 500, 3).unwrap());
    assert!(counts.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(counts.iter().map(|&(_, c)| c).sum::<u64>(), 500);
    // An evolved Hartree–Fock determinant is sampled inside the sector.
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let mut evolved = simulator.determinant(&ctx, 0b0000_1111).unwrap();
    simulator
        .evolve(&ctx, &mut evolved, &hamiltonian, 2.0, DEFAULT_TOLERANCE)
        .unwrap();
    let drawn = simulator.sample(&ctx, &evolved, 300, 5).unwrap();
    assert!(drawn.iter().all(|&w| simulator.space().locate(w).is_some()));
    assert!(sector::counts(drawn).len() > 1);
    assert!(simulator.sample(&ctx, &state, 0, 1).unwrap().is_empty());
}

/// What one pass over every kernel leaves behind, as bits.
fn fingerprint() -> Vec<u64> {
    let ctx = Ctx::new();
    let (m, s) = (6, sector(3, 3));
    let h = random_hamiltonian(81, m);
    let simulator = Simulator::new(&ctx, m, s).unwrap();
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let mut state = simulator.determinant(&ctx, 0b0000_0011_1111).unwrap();
    simulator
        .givens(&ctx, &mut state, Spins::Alpha, 0, 4, 0.6)
        .unwrap();
    simulator
        .givens(&ctx, &mut state, Spins::Beta, 2, 5, -1.1)
        .unwrap();
    let mut operator = Diagonal::zeros(m);
    for p in 0..m {
        operator.alpha[p] = 0.1 * p as f64;
        for q in 0..m {
            operator.alpha_beta.set(p, q, 0.3 / (1 + p + q) as f64);
        }
    }
    simulator
        .evolve_diagonal(&ctx, &mut state, &operator, 0.9)
        .unwrap();
    let report = simulator
        .evolve(&ctx, &mut state, &hamiltonian, 0.5, 1e-10)
        .unwrap();
    let mut out = support::bits(state.real());
    out.extend(support::bits(state.imaginary()));
    out.push(report.norm_drift.to_bits());
    out.push(
        simulator
            .energy(&ctx, &state, &hamiltonian)
            .unwrap()
            .to_bits(),
    );
    let [alpha, beta] = simulator.one_particle_density(&ctx, &state).unwrap();
    for z in alpha.as_slice().iter().chain(beta.as_slice()) {
        out.extend([z.re.to_bits(), z.im.to_bits()]);
    }
    for z in simulator.two_particle_density(&ctx, &state).unwrap() {
        out.extend([z.re.to_bits(), z.im.to_bits()]);
    }
    out.extend(simulator.sample(&ctx, &state, 200, 9).unwrap());
    out
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let one = support::with_threads(1, fingerprint);
    let four = support::with_threads(4, fingerprint);
    let seven = support::with_threads(7, fingerprint);
    assert!(one == four && one == seven);
}

#[test]
fn memory_is_admitted_by_formula_before_anything_is_held() {
    // 16·D for the amplitudes beside the tables, which round to a mebibyte.
    let s = sector(4, 4);
    let state = Simulator::state_bytes(8, s).unwrap();
    assert_eq!(state, 16 * 4900);
    assert_eq!(
        Simulator::workspace_bytes(8, s).unwrap(),
        SectorSpace::bytes(8, s).unwrap() + state
    );
    // (8, 8) in 16 orbitals: 2.65 GB of amplitudes against 64 GiB dense.
    let big = Simulator::state_bytes(16, sector(8, 8)).unwrap();
    assert_eq!(big, 16 * 12_870 * 12_870);
    assert!(big < (16_u64 << 32) / 24);
    // A budget below the formula refuses the simulator and names the size.
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let refused = Simulator::new(&ctx, 14, sector(7, 7)).unwrap_err();
    assert!(
        matches!(refused, QError::MemoryExceeded { .. }),
        "{refused}"
    );
    // And the evolution's workspace, on a simulator that fits.
    let ctx = Ctx::new().with_memory_limit(8 << 20);
    let h = random_hamiltonian(91, 6);
    let simulator = Simulator::new(&ctx, 6, sector(3, 3)).unwrap();
    assert_eq!(simulator.evolution_bytes(), 40 * 400);
    let hamiltonian = Hamiltonian::new(&ctx, &h, sector(3, 3)).unwrap();
    let mut state = simulator.determinant(&ctx, 0b0000_0011_1111).unwrap();
    simulator
        .evolve(&ctx, &mut state, &hamiltonian, 0.1, 1e-10)
        .unwrap();
    // Sectors that cannot exist or cannot be addressed.
    assert!(Simulator::workspace_bytes(4, sector(5, 1)).is_err());
    assert!(matches!(
        Simulator::workspace_bytes(32, sector(16, 16)),
        Err(QError::Unsupported { .. })
    ));
}

/// A program is its steps applied one by one, to the bit.
#[test]
fn a_program_is_its_steps() {
    let ctx = Ctx::new();
    let (h, s) = cas44();
    let mut operator = Diagonal::zeros(4);
    operator.alpha_beta.set(0, 1, 0.4);
    operator.beta[2] = -0.3;
    let steps = [
        sector::Step::Givens {
            spins: Spins::Both,
            p: 1,
            q: 2,
            theta: 0.3,
        },
        sector::Step::Diagonal {
            operator: operator.clone(),
            time: 0.7,
        },
        sector::Step::Evolve {
            time: 0.5,
            tolerance: 1e-11,
        },
        sector::Step::Evolve {
            time: -0.2,
            tolerance: 1e-11,
        },
    ];
    let out = sector::run(&ctx, &h, s, 0b0000_1111, &steps).unwrap();
    let simulator = Simulator::new(&ctx, 4, s).unwrap();
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let mut state = simulator.determinant(&ctx, 0b0000_1111).unwrap();
    let rotations = simulator
        .givens(&ctx, &mut state, Spins::Both, 1, 2, 0.3)
        .unwrap();
    simulator
        .evolve_diagonal(&ctx, &mut state, &operator, 0.7)
        .unwrap();
    let first = simulator
        .evolve(&ctx, &mut state, &hamiltonian, 0.5, 1e-11)
        .unwrap();
    let second = simulator
        .evolve(&ctx, &mut state, &hamiltonian, -0.2, 1e-11)
        .unwrap();
    assert_eq!(out.state, state);
    assert_eq!(out.rotations, rotations);
    assert_eq!(out.evolutions, vec![first, second]);
    assert_eq!(
        out.truncation_bound,
        first.truncation_bound + second.truncation_bound
    );
    assert!(out.truncation_bound <= 2e-11 && out.norm_error.abs() < 1e-10);
    assert_eq!(
        out.energy.to_bits(),
        simulator
            .energy(&ctx, &state, &hamiltonian)
            .unwrap()
            .to_bits()
    );
    // No step: the determinant and its diagonal energy.
    let idle = sector::run(&ctx, &h, s, 0b0000_1111, &[]).unwrap();
    assert_eq!(
        idle.state,
        simulator.determinant(&ctx, 0b0000_1111).unwrap()
    );
    assert!(idle.evolutions.is_empty() && idle.rotations == 0);
    // A start outside the sector is refused before anything runs.
    assert!(sector::run(&ctx, &h, s, 0b0001_0111, &steps).is_err());
}

#[test]
fn malformed_requests_are_refused() {
    let ctx = Ctx::new();
    let (h, s) = cas44();
    let simulator = Simulator::new(&ctx, 4, s).unwrap();
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let mut state = simulator.determinant(&ctx, 0b0000_1111).unwrap();
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => panic!("{other}"),
    };
    // A determinant outside the sector, and a state with weight outside it.
    assert_eq!(
        field(simulator.determinant(&ctx, 0b0001_0111).unwrap_err()),
        "estim.sector.determinant"
    );
    assert_eq!(
        field(simulator.amplitude(&state, 1 << 9).unwrap_err()),
        "estim.sector.determinant"
    );
    let outside = Statevector::basis(&ctx, 8, 0b0000_0111).unwrap();
    assert_eq!(
        field(simulator.from_statevector(&ctx, &outside).unwrap_err()),
        "estim.sector.statevector"
    );
    let narrow = Statevector::basis(&ctx, 6, 0b00_1111).unwrap();
    assert_eq!(
        field(simulator.from_statevector(&ctx, &narrow).unwrap_err()),
        "estim.sector.statevector"
    );
    // Amplitudes: not normalised, repeated, of the wrong length.
    for (determinants, coefficients) in [
        (vec![0b0000_1111_u64], vec![0.5]),
        (vec![0b0000_1111, 0b0000_1111], vec![0.6, 0.8]),
        (vec![0b0000_1111], vec![1.0, 0.0]),
        (vec![0b0000_1111], vec![f64::NAN]),
    ] {
        assert_eq!(
            field(
                simulator
                    .from_determinants(&ctx, &determinants, &coefficients)
                    .unwrap_err()
            ),
            "estim.sector.amplitudes"
        );
    }
    // A state or a Hamiltonian of another sector.
    let other = Simulator::new(&ctx, 4, sector(1, 3)).unwrap();
    assert_eq!(
        field(other.energy(&ctx, &state, &hamiltonian).unwrap_err()),
        "estim.sector.state"
    );
    let mut foreign = other.determinant(&ctx, 0b1010_1001).unwrap();
    assert_eq!(
        field(
            other
                .evolve(&ctx, &mut foreign, &hamiltonian, 1.0, 1e-10)
                .unwrap_err()
        ),
        "estim.sector.hamiltonian"
    );
    assert_eq!(
        field(state.inner(&foreign).unwrap_err()),
        "estim.sector.state"
    );
    // Rotations: not unitary, the wrong size, a rotation of an orbital with
    // itself.
    let mut scaled = Matrix::<Complex>::zeros(4, 4);
    for p in 0..4 {
        scaled.set(p, p, Complex::real(1.001));
    }
    assert_eq!(
        field(
            simulator
                .rotate_orbitals(&ctx, &mut state, Spins::Both, &scaled)
                .unwrap_err()
        ),
        "estim.sector.rotation"
    );
    assert_eq!(
        field(
            simulator
                .rotate_orbitals(&ctx, &mut state, Spins::Alpha, &Matrix::zeros(3, 3))
                .unwrap_err()
        ),
        "estim.sector.rotation"
    );
    for (p, q, theta) in [(1, 1, 0.3), (0, 4, 0.3), (0, 1, f64::INFINITY)] {
        assert_eq!(
            field(
                simulator
                    .givens(&ctx, &mut state, Spins::Alpha, p, q, theta)
                    .unwrap_err()
            ),
            "estim.sector.givens"
        );
    }
    // Diagonal operators: another size, an asymmetric same-spin matrix.
    assert_eq!(
        field(
            simulator
                .evolve_diagonal(&ctx, &mut state, &Diagonal::zeros(3), 1.0)
                .unwrap_err()
        ),
        "estim.sector.diagonal"
    );
    let mut lopsided = Diagonal::zeros(4);
    lopsided.alpha_alpha.set(0, 1, 0.5);
    assert_eq!(
        field(
            simulator
                .evolve_diagonal(&ctx, &mut state, &lopsided, 1.0)
                .unwrap_err()
        ),
        "estim.sector.diagonal"
    );
    assert_eq!(
        field(
            simulator
                .evolve_diagonal(&ctx, &mut state, &Diagonal::zeros(4), f64::NAN)
                .unwrap_err()
        ),
        "estim.sector.time"
    );
    // Evolution: a time or a tolerance that is not usable, and a time the
    // expansion cannot reach.
    assert_eq!(
        field(
            simulator
                .evolve(&ctx, &mut state, &hamiltonian, f64::NAN, 1e-10)
                .unwrap_err()
        ),
        "estim.sector.time"
    );
    for tolerance in [0.0, 1e-20, 2.0, f64::NAN] {
        assert_eq!(
            field(
                simulator
                    .evolve(&ctx, &mut state, &hamiltonian, 1.0, tolerance)
                    .unwrap_err()
            ),
            "estim.sector.tolerance"
        );
    }
    assert!(matches!(
        simulator.evolve(&ctx, &mut state, &hamiltonian, 1e12, 1e-10),
        Err(QError::Unsupported { .. })
    ));
    // Nothing above moved the state.
    assert_eq!(state, simulator.determinant(&ctx, 0b0000_1111).unwrap());
    // A statevector above the backend's register is refused by name.
    let wide = Simulator::new(&ctx, 16, sector(1, 1)).unwrap();
    let basis = wide.determinant(&ctx, 0b11).unwrap();
    assert!(matches!(
        wide.to_statevector(&ctx, &basis),
        Err(QError::Unsupported { .. })
    ));
}

/// One layer of a cluster-Jastrow circuit — an orbital rotation of both
/// spins, a diagonal number–number evolution, the rotation back — on ten
/// orbitals with three electrons of each spin: 20 qubits, 1 048 576
/// amplitudes on the register against 14 400 in the sector. Run once, in
/// an optimised build:
///
/// ```text
/// cargo test --release -p qemicore-estim --test sector -- --ignored --nocapture
/// ```
#[test]
#[ignore = "a timing at 20 qubits, run once in an optimised build"]
fn timing_against_the_statevector_backend() {
    use std::time::Instant;
    let ctx = Ctx::new();
    let (m, s) = (10, sector(3, 3));
    let qubits = 2 * m;
    let simulator = Simulator::new(&ctx, m, s).unwrap();
    // A Hartree–Fock determinant, rotated so that every amplitude is live.
    let word = 0b11_1111_u64;
    let mut rng = SplitMix64::new(101);
    let angles: Vec<(usize, usize, f64)> = (0..m - 1)
        .map(|p| (p, p + 1, rng.next_f64() - 0.5))
        .chain((0..m - 2).map(|p| (p, p + 2, 0.3 * (p as f64 + 1.0).sin())))
        .collect();
    let mut operator = Diagonal::zeros(m);
    for p in 0..m {
        for q in 0..=p {
            let value = rng.next_f64() - 0.5;
            operator.alpha_alpha.set(p, q, value);
            operator.alpha_alpha.set(q, p, value);
            operator.beta_beta.set(p, q, value);
            operator.beta_beta.set(q, p, value);
            operator.alpha_beta.set(p, q, value);
            operator.alpha_beta.set(q, p, value);
        }
    }
    let time = 0.8;

    // The sector.
    let started = Instant::now();
    let mut state = simulator.determinant(&ctx, word).unwrap();
    for &(p, q, theta) in &angles {
        simulator
            .givens(&ctx, &mut state, Spins::Both, p, q, theta)
            .unwrap();
    }
    simulator
        .evolve_diagonal(&ctx, &mut state, &operator, time)
        .unwrap();
    for &(p, q, theta) in angles.iter().rev() {
        simulator
            .givens(&ctx, &mut state, Spins::Both, p, q, -theta)
            .unwrap();
    }
    let sector_seconds = started.elapsed().as_secs_f64();

    // The register: the same unitary as Pauli rotations.
    let mut circuit = Circuit::new(qubits, 0).unwrap();
    for &(p, q, theta) in &angles {
        for spin in 0..2 {
            append_exponential(
                &mut circuit,
                &hop(qubits, 2 * p + spin, 2 * q + spin, theta),
            );
        }
    }
    let mut d = PauliSum::new(qubits).unwrap();
    for p in 0..m {
        for q in 0..m {
            let j = operator.alpha_alpha.get(p, q);
            for (a, b, weight) in [
                (2 * p, 2 * q, 0.5 * j),
                (2 * p + 1, 2 * q + 1, 0.5 * j),
                (2 * p, 2 * q + 1, j),
            ] {
                let mut term = number(qubits, a).mul(&number(qubits, b));
                term.scale(Complex::real(weight));
                d.add_sum(&term);
            }
        }
    }
    d.scale(Complex::new(0.0, -time));
    append_exponential(&mut circuit, &d);
    for &(p, q, theta) in angles.iter().rev() {
        for spin in 0..2 {
            append_exponential(
                &mut circuit,
                &hop(qubits, 2 * p + spin, 2 * q + spin, -theta),
            );
        }
    }
    let start = Statevector::basis(&ctx, qubits, word as usize).unwrap();
    let started = Instant::now();
    let reference = run(&ctx, &start, &circuit);
    let register_seconds = started.elapsed().as_secs_f64();

    let d = distance(
        &on_register(&ctx, &simulator, &state),
        reference.amplitudes(),
    );
    assert!(d < 1e-12, "{d:e}");
    // The same samples from both, and the same bits at another thread count.
    let ours = simulator.sample(&ctx, &state, 1000, 4).unwrap();
    let theirs = reference.sample(&ctx, 1000, 4).unwrap();
    let agreeing = ours
        .iter()
        .zip(&theirs)
        .filter(|&(&a, &b)| a == b as u64)
        .count();
    println!(
        "20 qubits, (3, 3) in 10 orbitals: sector {} amplitudes ({} bytes with tables), \
         register {} amplitudes ({} bytes)",
        simulator.dimension(),
        Simulator::workspace_bytes(m, s).unwrap(),
        1_u64 << qubits,
        16_u64 << qubits
    );
    println!(
        "one cluster-Jastrow layer ({} Givens rotations a spin each way, {} gates on the \
         register): sector {sector_seconds:.4} s, register {register_seconds:.4} s, ratio \
         {:.1}; largest amplitude difference {d:.2e}; {agreeing}/1000 samples identical",
        angles.len(),
        circuit.instructions().len(),
        register_seconds / sector_seconds
    );

    // Evolution under a Hamiltonian at the same size, and its determinism.
    let h = random_hamiltonian(102, m);
    let build = Instant::now();
    let hamiltonian = Hamiltonian::new(&ctx, &h, s).unwrap();
    let build_seconds = build.elapsed().as_secs_f64();
    let evolve = |threads: usize| {
        support::with_threads(threads, || {
            let mut copy = state.clone();
            let started = Instant::now();
            let report = simulator
                .evolve(&ctx, &mut copy, &hamiltonian, 1.0, DEFAULT_TOLERANCE)
                .unwrap();
            (copy, report, started.elapsed().as_secs_f64())
        })
    };
    let (one, report, serial_seconds) = evolve(1);
    let (many, _, parallel_seconds) = evolve(8);
    assert_eq!(one, many);
    println!(
        "exp(-iH) on the sector: tables {build_seconds:.3} s, {} Chebyshev terms and {} \
         products, enclosure [{:.2}, {:.2}], bound {:.1e}, norm drift {:.1e}; {serial_seconds:.3} s \
         on one thread, {parallel_seconds:.3} s on eight, bitwise equal",
        report.terms,
        report.products,
        report.lower,
        report.upper,
        report.truncation_bound,
        report.norm_drift
    );
}
