//! The statevector backend against references that share no code with it:
//! gate operators written as Pauli sums and applied by `qemicore_ops`, exact
//! evolution by diagonalisation, and closed-form states.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::complex::{distance, inner};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, fock};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, MAX_QUBITS, Options, Statevector};

fn random_state(rng: &mut SplitMix64, qubits: usize) -> Statevector {
    let raw: Vec<Complex> = (0..1usize << qubits)
        .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
        .collect();
    let norm = raw.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let amplitudes = raw.iter().map(|z| z.scale(1.0 / norm)).collect();
    Statevector::from_amplitudes(qubits, amplitudes).unwrap()
}

fn string(factors: &[(usize, Pauli)]) -> PauliString {
    factors.iter().fold(PauliString::IDENTITY, |acc, &(q, p)| {
        let (phase, product) = acc.mul(&PauliString::single(q, p));
        assert_eq!(phase, Complex::ONE, "factors on distinct qubits");
        product
    })
}

/// `Σ c_k P_k` on `n` qubits.
fn combination(n: usize, terms: &[(Complex, &[(usize, Pauli)])]) -> PauliSum {
    let mut sum = PauliSum::new(n).unwrap();
    for (c, factors) in terms {
        sum.add(string(factors), *c);
    }
    sum
}

/// Every gate of the set as a combination of Pauli strings, derived from the
/// gate's definition and not from `Gate::matrix`.
fn gate_operator(n: usize, gate: Gate, q: &[usize]) -> PauliSum {
    let re = Complex::real;
    let half = re(0.5);
    // diag(1, w) = (1 + w)/2 · I + (1 − w)/2 · Z, and the same with X for
    // the gates diagonal in the X basis.
    let diagonal = |w: Complex, axis: Pauli| {
        combination(
            n,
            &[
                ((Complex::ONE + w).scale(0.5), &[]),
                ((Complex::ONE - w).scale(0.5), &[(q[0], axis)]),
            ],
        )
    };
    // exp(−iθP/2) = cos(θ/2) − i sin(θ/2) P.
    let rotation = |theta: f64, axis: Pauli| {
        let (s, c) = (theta / 2.0).sin_cos();
        combination(n, &[(re(c), &[]), (Complex::new(0.0, -s), &[(q[0], axis)])])
    };
    // Controlled-P = ½(I + Z_c + P_t − Z_c P_t).
    let controlled = |axis: Pauli| {
        combination(
            n,
            &[
                (half, &[]),
                (half, &[(q[0], Pauli::Z)]),
                (half, &[(q[1], axis)]),
                (re(-0.5), &[(q[0], Pauli::Z), (q[1], axis)]),
            ],
        )
    };
    // Doubly controlled P = I − ¼(I − Z_a)(I − Z_b)(I − P_t).
    let doubly_controlled = |axis: Pauli| {
        let one_minus =
            |qubit: usize, p: Pauli| combination(n, &[(re(1.0), &[]), (re(-1.0), &[(qubit, p)])]);
        let mut projector = one_minus(q[0], Pauli::Z)
            .mul(&one_minus(q[1], Pauli::Z))
            .mul(&one_minus(q[2], axis));
        projector.scale(re(-0.25));
        projector.add(PauliString::IDENTITY, Complex::ONE);
        projector
    };
    let phase = |theta: f64| {
        let (s, c) = theta.sin_cos();
        Complex::new(c, s)
    };
    match gate {
        Gate::H => combination(
            n,
            &[
                (re(FRAC_1_SQRT_2), &[(q[0], Pauli::X)]),
                (re(FRAC_1_SQRT_2), &[(q[0], Pauli::Z)]),
            ],
        ),
        Gate::X => combination(n, &[(Complex::ONE, &[(q[0], Pauli::X)])]),
        Gate::Y => combination(n, &[(Complex::ONE, &[(q[0], Pauli::Y)])]),
        Gate::Z => combination(n, &[(Complex::ONE, &[(q[0], Pauli::Z)])]),
        Gate::S => diagonal(Complex::I, Pauli::Z),
        Gate::Sdg => diagonal(-Complex::I, Pauli::Z),
        Gate::Sx => diagonal(Complex::I, Pauli::X),
        Gate::Sxdg => diagonal(-Complex::I, Pauli::X),
        Gate::T => diagonal(phase(PI / 4.0), Pauli::Z),
        Gate::Tdg => diagonal(phase(-PI / 4.0), Pauli::Z),
        Gate::Phase(t) => diagonal(phase(t), Pauli::Z),
        Gate::Rx(t) => rotation(t, Pauli::X),
        Gate::Ry(t) => rotation(t, Pauli::Y),
        Gate::Rz(t) => rotation(t, Pauli::Z),
        Gate::Cx => controlled(Pauli::X),
        Gate::Cy => controlled(Pauli::Y),
        Gate::Cz => controlled(Pauli::Z),
        Gate::Swap => combination(
            n,
            &[
                (half, &[]),
                (half, &[(q[0], Pauli::X), (q[1], Pauli::X)]),
                (half, &[(q[0], Pauli::Y), (q[1], Pauli::Y)]),
                (half, &[(q[0], Pauli::Z), (q[1], Pauli::Z)]),
            ],
        ),
        Gate::Ccx => doubly_controlled(Pauli::X),
        Gate::Ccz => doubly_controlled(Pauli::Z),
    }
}

const GATES: [Gate; 20] = [
    Gate::H,
    Gate::X,
    Gate::Y,
    Gate::Z,
    Gate::S,
    Gate::Sdg,
    Gate::Sx,
    Gate::Sxdg,
    Gate::T,
    Gate::Tdg,
    Gate::Rx(0.37),
    Gate::Ry(-1.2),
    Gate::Rz(2.9),
    Gate::Phase(0.61),
    Gate::Cx,
    Gate::Cy,
    Gate::Cz,
    Gate::Swap,
    Gate::Ccx,
    Gate::Ccz,
];

/// All ordered tuples of `arity` distinct qubits out of `n`.
fn operand_tuples(n: usize, arity: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..arity {
        out = out
            .into_iter()
            .flat_map(|prefix| {
                (0..n)
                    .filter(|q| !prefix.contains(q))
                    .map(|q| [prefix.clone(), vec![q]].concat())
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    out
}

/// Every gate, on every ordered choice of operands of a four-qubit register,
/// against the same operator applied as a Pauli sum by `qemicore_ops`; on the
/// serial and on the parallel path.
#[test]
fn every_gate_matches_its_pauli_sum_on_every_operand_placement() {
    let mut rng = SplitMix64::new(1);
    let n = 4;
    for gate in GATES {
        for operands in operand_tuples(n, gate.arity()) {
            let state = random_state(&mut rng, n);
            let expected = gate_operator(n, gate, &operands)
                .apply(state.amplitudes())
                .unwrap();
            for threshold in [usize::MAX, 0] {
                let mut actual = state.clone().with_parallel_threshold(threshold);
                actual.apply_gate(gate, &operands).unwrap();
                let error = distance(actual.amplitudes(), &expected);
                assert!(error < 1e-14, "{gate:?} on {operands:?}: {error:e}");
            }
        }
    }
}

/// The same on sixteen qubits — four tasks of the parallel sweep — with
/// operands on both sides of the task boundary at qubit 14.
#[test]
fn gates_match_their_pauli_sums_across_grain_boundaries() {
    let mut rng = SplitMix64::new(2);
    let n = 16;
    let cases: [(Gate, &[usize]); 13] = [
        (Gate::H, &[0]),
        (Gate::Ry(0.7), &[13]),
        (Gate::Sx, &[14]),
        (Gate::Rz(-0.4), &[15]),
        (Gate::Cx, &[15, 2]),
        (Gate::Cx, &[2, 15]),
        (Gate::Cy, &[14, 15]),
        (Gate::Cz, &[5, 13]),
        (Gate::Swap, &[1, 14]),
        (Gate::Swap, &[15, 14]),
        (Gate::Ccx, &[15, 3, 14]),
        (Gate::Ccx, &[4, 15, 0]),
        (Gate::Ccz, &[14, 13, 15]),
    ];
    for (gate, operands) in cases {
        let state = random_state(&mut rng, n);
        let expected = gate_operator(n, gate, operands)
            .apply(state.amplitudes())
            .unwrap();
        let mut serial = state.clone().with_parallel_threshold(usize::MAX);
        let mut parallel = state.with_parallel_threshold(0);
        serial.apply_gate(gate, operands).unwrap();
        parallel.apply_gate(gate, operands).unwrap();
        assert!(distance(serial.amplitudes(), &expected) < 1e-13, "{gate:?}");
        // The two schedules write the same bits.
        assert_eq!(serial.amplitudes(), parallel.amplitudes(), "{gate:?}");
    }
}

/// Twenty-two qubits — 64 MiB of amplitudes, every kernel past every grain
/// and block boundary — against a closed form for every one of the `2^22`
/// amplitudes. `Ry(θ_q)` on each qubit gives the product state
/// `Π_q f_q(x_q)` with `f(0) = cos(θ/2)`, `f(1) = sin(θ/2)`; `Cz` between
/// `q` and `q + 11` multiplies by `(−1)^{x_q x_{q+11}}`; `Cx` from `21 − q`
/// onto `q` (disjoint controls and targets, so they commute) reads the
/// amplitude of `y` from `z` with `z_q = y_q ⊕ y_{21−q}`; `T` on qubit 3 and
/// `Rz` on qubit 20 then multiply by their diagonal entries.
#[test]
fn a_twenty_two_qubit_register_matches_its_closed_form() {
    let ctx = Ctx::new();
    let n = 22;
    let half = n / 2;
    let theta: Vec<f64> = (0..n).map(|q| 0.3 + 0.13 * q as f64).collect();
    let mut c = Circuit::new(n, 0).unwrap();
    for (q, &t) in theta.iter().enumerate() {
        c.gate(Gate::Ry(t), &[q]).unwrap();
    }
    for q in 0..half {
        c.gate(Gate::Cz, &[q, q + half]).unwrap();
    }
    for q in 0..half {
        c.gate(Gate::Cx, &[n - 1 - q, q]).unwrap();
    }
    c.gate(Gate::T, &[3]).unwrap();
    c.gate(Gate::Rz(0.9), &[20]).unwrap();
    let out = statevector::run(&ctx, &c, &Options::default()).unwrap();
    let factors: Vec<[f64; 2]> = theta
        .iter()
        .map(|t| [(t / 2.0).cos(), (t / 2.0).sin()])
        .collect();
    let (s, k) = 0.45_f64.sin_cos();
    let rz = [Complex::new(k, -s), Complex::new(k, s)];
    let t_phase = Complex::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let mut worst = 0.0_f64;
    for (y, amplitude) in out.state.amplitudes().iter().enumerate() {
        let mut z = y;
        for q in 0..half {
            z ^= ((y >> (n - 1 - q)) & 1) << q;
        }
        let mut real = 1.0;
        for (q, f) in factors.iter().enumerate() {
            real *= f[(z >> q) & 1];
        }
        if (0..half)
            .filter(|&q| (z >> q) & (z >> (q + half)) & 1 == 1)
            .count()
            % 2
            == 1
        {
            real = -real;
        }
        let mut expected = Complex::real(real) * rz[(y >> 20) & 1];
        if (y >> 3) & 1 == 1 {
            expected = t_phase * expected;
        }
        worst = worst.max((*amplitude - expected).abs());
    }
    assert!(worst < 1e-14, "largest amplitude error {worst:e}");
}

#[test]
fn bell_ghz_and_w_states_have_their_closed_form_amplitudes() {
    let ctx = Ctx::new();
    let run = |c: &Circuit| statevector::run(&ctx, c, &Options::default()).unwrap();

    let mut bell = Circuit::new(2, 0).unwrap();
    bell.gate(Gate::H, &[0]).unwrap();
    bell.gate(Gate::Cx, &[0, 1]).unwrap();
    let out = run(&bell);
    let r = Complex::real(FRAC_1_SQRT_2);
    let expected = [r, Complex::ZERO, Complex::ZERO, r];
    assert!(distance(out.state.amplitudes(), &expected) < 1e-15);

    let n = 9;
    let mut ghz = Circuit::new(n, 0).unwrap();
    ghz.gate(Gate::H, &[0]).unwrap();
    for q in 1..n {
        ghz.gate(Gate::Cx, &[q - 1, q]).unwrap();
    }
    let out = run(&ghz);
    for (index, amplitude) in out.state.amplitudes().iter().enumerate() {
        let expected = if index == 0 || index == (1 << n) - 1 {
            r
        } else {
            Complex::ZERO
        };
        assert!((*amplitude - expected).abs() < 1e-15);
    }

    // W = (|001⟩ + |010⟩ + |100⟩)/√3. A controlled Hadamard is
    // Ry(π/4)·CZ·Ry(−π/4) on the target.
    let mut w = Circuit::new(3, 0).unwrap();
    w.gate(Gate::Ry(2.0 * (1.0 / 3.0_f64.sqrt()).acos()), &[0])
        .unwrap();
    w.gate(Gate::Ry(-PI / 4.0), &[1]).unwrap();
    w.gate(Gate::Cz, &[0, 1]).unwrap();
    w.gate(Gate::Ry(PI / 4.0), &[1]).unwrap();
    w.gate(Gate::Cx, &[1, 2]).unwrap();
    w.gate(Gate::Cx, &[0, 1]).unwrap();
    w.gate(Gate::X, &[0]).unwrap();
    let out = run(&w);
    let third = Complex::real(1.0 / 3.0_f64.sqrt());
    for (index, amplitude) in out.state.amplitudes().iter().enumerate() {
        let expected = if [1, 2, 4].contains(&index) {
            third
        } else {
            Complex::ZERO
        };
        assert!((*amplitude - expected).abs() < 1e-15, "index {index}");
    }
}

/// A controlled phase `diag(1, 1, 1, e^{iθ})` from the gate set.
fn controlled_phase(c: &mut Circuit, theta: f64, a: usize, b: usize) {
    c.gate(Gate::Cx, &[a, b]).unwrap();
    c.gate(Gate::Phase(-theta / 2.0), &[b]).unwrap();
    c.gate(Gate::Cx, &[a, b]).unwrap();
    c.gate(Gate::Phase(theta / 2.0), &[a]).unwrap();
    c.gate(Gate::Phase(theta / 2.0), &[b]).unwrap();
}

/// The quantum Fourier transform of every basis state of five qubits:
/// `QFT|x⟩ = 2^{−n/2} Σ_y e^{2πi·xy/2ⁿ} |y⟩`.
#[test]
fn the_fourier_transform_of_a_basis_state_is_a_plane_wave() {
    let ctx = Ctx::new();
    let n = 5;
    let dim = 1usize << n;
    let mut qft = Circuit::new(n, 0).unwrap();
    for j in (0..n).rev() {
        qft.gate(Gate::H, &[j]).unwrap();
        for k in (0..j).rev() {
            let shift = u32::try_from(j - k).unwrap();
            controlled_phase(&mut qft, PI / f64::from(1u32 << shift), k, j);
        }
    }
    for j in 0..n / 2 {
        qft.gate(Gate::Swap, &[j, n - 1 - j]).unwrap();
    }
    for x in 0..dim {
        let input = Statevector::basis(&ctx, n, x).unwrap();
        let out = statevector::evolve(&ctx, input, &qft, &Options::default()).unwrap();
        for (y, amplitude) in out.state.amplitudes().iter().enumerate() {
            let angle = 2.0 * PI * (x * y % dim) as f64 / dim as f64;
            let (s, c) = angle.sin_cos();
            let expected = Complex::new(c, s).scale(1.0 / (dim as f64).sqrt());
            assert!(
                (*amplitude - expected).abs() < 1e-14,
                "x = {x}, y = {y}: {amplitude:?} vs {expected:?}"
            );
        }
    }
}

/// `exp(−iθP/2)` built the textbook way — rotate each factor to `Z`, a `CX`
/// ladder, one `Rz`, and back — against `cos(θ/2) − i sin(θ/2) P` applied by
/// `qemicore_ops`, and against `fock::evolve_exact`, which diagonalises.
#[test]
fn pauli_rotation_circuits_match_the_pauli_algebra_and_exact_evolution() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(4);
    let n = 5;
    let cases: [(&[(usize, Pauli)], f64); 5] = [
        (&[(0, Pauli::Z), (3, Pauli::Z)], 0.83),
        (&[(1, Pauli::X), (2, Pauli::Y), (4, Pauli::Z)], -1.7),
        (
            &[(0, Pauli::Y), (1, Pauli::Y), (2, Pauli::X), (3, Pauli::X)],
            0.31,
        ),
        (&[(2, Pauli::X)], 2.2),
        (
            &[
                (0, Pauli::X),
                (1, Pauli::Z),
                (2, Pauli::Y),
                (3, Pauli::Z),
                (4, Pauli::X),
            ],
            1.1,
        ),
    ];
    let mut exact_checks = 0;
    for (factors, theta) in cases {
        let mut c = Circuit::new(n, 0).unwrap();
        let mut undo = Vec::new();
        for &(q, p) in factors {
            match p {
                Pauli::X => {
                    c.gate(Gate::H, &[q]).unwrap();
                    undo.push((Gate::H, q));
                }
                Pauli::Y => {
                    // H·S† maps Y to Z; S·H maps it back.
                    c.gate(Gate::Sdg, &[q]).unwrap();
                    c.gate(Gate::H, &[q]).unwrap();
                    undo.push((Gate::S, q));
                    undo.push((Gate::H, q));
                }
                _ => {}
            }
        }
        let last = factors[factors.len() - 1].0;
        for pair in factors.windows(2) {
            c.gate(Gate::Cx, &[pair[0].0, pair[1].0]).unwrap();
        }
        c.gate(Gate::Rz(theta), &[last]).unwrap();
        for pair in factors.windows(2).rev() {
            c.gate(Gate::Cx, &[pair[0].0, pair[1].0]).unwrap();
        }
        for &(gate, q) in undo.iter().rev() {
            c.gate(gate, &[q]).unwrap();
        }

        let state = random_state(&mut rng, n);
        let input = state.amplitudes().to_vec();
        let out = statevector::evolve(&ctx, state, &c, &Options::default()).unwrap();

        let (s, k) = (theta / 2.0).sin_cos();
        let algebra = combination(
            n,
            &[(Complex::real(k), &[]), (Complex::new(0.0, -s), factors)],
        )
        .apply(&input)
        .unwrap();
        assert!(distance(out.state.amplitudes(), &algebra) < 1e-14);

        // `evolve_exact` diagonalises a real matrix, which a string with an
        // even number of Y factors has.
        let generator = combination(n, &[(Complex::ONE, factors)]);
        if string(factors).y_count().is_multiple_of(2) {
            let exact = fock::evolve_exact(&ctx, &generator, &input, theta / 2.0).unwrap();
            assert!(distance(out.state.amplitudes(), &exact) < 1e-12);
            exact_checks += 1;
        }
    }
    assert_eq!(exact_checks, 3);
}

/// Expectation values against three routes through `qemicore_ops`: the sum
/// applied to the amplitudes, `fock::expectation`, and the dense matrix.
#[test]
fn expectation_values_match_qemicore_ops() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(5);
    let n = 6;
    let state = random_state(&mut rng, n);
    let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    let mut hermitian = PauliSum::new(n).unwrap();
    let mut general = PauliSum::new(n).unwrap();
    for _ in 0..40 {
        let mut p = PauliString::IDENTITY;
        for q in 0..n {
            let pick = paulis[usize::try_from(rng.next_u64() % 4).unwrap()];
            p = p.mul(&PauliString::single(q, pick)).1;
        }
        let single = state.expectation(&p).unwrap();
        let applied = combination_of(n, p).apply(state.amplitudes()).unwrap();
        let reference = inner(state.amplitudes(), &applied);
        assert!((single - reference.re).abs() < 1e-14 && reference.im.abs() < 1e-14);
        hermitian.add(p, Complex::real(rng.next_f64() - 0.5));
        general.add(p, Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5));
    }
    let value = state.expectation_sum(&ctx, &hermitian).unwrap();
    let reference = fock::expectation(&hermitian, state.amplitudes()).unwrap();
    assert!((value.re - reference).abs() < 1e-13 && value.im.abs() < 1e-13);

    let value = state.expectation_sum(&ctx, &general).unwrap();
    let reference = inner(
        state.amplitudes(),
        &general.apply(state.amplitudes()).unwrap(),
    );
    assert!((value - reference).abs() < 1e-13);

    // A real Hamiltonian through its dense matrix, on a real state.
    let ising = combination(
        3,
        &[
            (Complex::real(-1.0), &[(0, Pauli::Z), (1, Pauli::Z)]),
            (Complex::real(-1.0), &[(1, Pauli::Z), (2, Pauli::Z)]),
            (Complex::real(0.7), &[(0, Pauli::X)]),
            (Complex::real(0.7), &[(1, Pauli::X)]),
            (Complex::real(0.7), &[(2, Pauli::X)]),
        ],
    );
    let mut c = Circuit::new(3, 0).unwrap();
    c.gate(Gate::Ry(0.9), &[0]).unwrap();
    c.gate(Gate::Ry(-0.4), &[1]).unwrap();
    c.gate(Gate::Cx, &[0, 2]).unwrap();
    c.gate(Gate::Ry(1.6), &[2]).unwrap();
    let out = statevector::run(&ctx, &c, &Options::default()).unwrap();
    let matrix = ising.to_matrix().unwrap();
    let psi = out.state.amplitudes();
    let mut reference = 0.0;
    for i in 0..8 {
        for j in 0..8 {
            reference += psi[i].re * matrix.get(i, j) * psi[j].re;
        }
        assert!(psi[i].im.abs() < 1e-16, "the state is real");
    }
    let value = out.state.expectation_sum(&ctx, &ising).unwrap();
    assert!((value.re - reference).abs() < 1e-14);
}

fn combination_of(n: usize, p: PauliString) -> PauliSum {
    let mut sum = PauliSum::new(n).unwrap();
    sum.add(p, Complex::ONE);
    sum
}

#[test]
fn the_global_phase_is_applied_and_phase_differs_from_rz_by_it() {
    let ctx = Ctx::new();
    let theta = 0.83;
    let mut with_phase = Circuit::new(2, 0).unwrap();
    with_phase.gate(Gate::H, &[0]).unwrap();
    with_phase.gate(Gate::Cx, &[0, 1]).unwrap();
    with_phase.gate(Gate::Phase(theta), &[1]).unwrap();
    let mut with_rz = Circuit::new(2, 0).unwrap();
    with_rz.gate(Gate::H, &[0]).unwrap();
    with_rz.gate(Gate::Cx, &[0, 1]).unwrap();
    with_rz.gate(Gate::Rz(theta), &[1]).unwrap();
    with_rz.add_global_phase(theta / 2.0).unwrap();
    let a = statevector::run(&ctx, &with_phase, &Options::default()).unwrap();
    let b = statevector::run(&ctx, &with_rz, &Options::default()).unwrap();
    assert!(distance(a.state.amplitudes(), b.state.amplitudes()) < 1e-15);
    // Closed form: (|00⟩ + e^{iθ}|11⟩)/√2.
    let (s, c) = theta.sin_cos();
    let expected = Complex::new(c, s).scale(FRAC_1_SQRT_2);
    assert!((a.state.amplitudes()[3] - expected).abs() < 1e-15);
    // A circuit and its adjoint compose to the identity, phase included.
    let mut round_trip = with_rz.clone();
    round_trip.append(&with_rz.adjoint().unwrap()).unwrap();
    let out = statevector::run(&ctx, &round_trip, &Options::default()).unwrap();
    assert!((out.state.amplitudes()[0] - Complex::ONE).abs() < 1e-15);
}

/// Inner products and fidelities in closed form: `⟨0|Ry(a)†Ry(b)|0⟩ =
/// cos((a − b)/2)`.
#[test]
fn inner_products_and_fidelities_have_their_closed_forms() {
    let ctx = Ctx::new();
    let prepare = |angle: f64| {
        let mut c = Circuit::new(1, 0).unwrap();
        c.gate(Gate::Ry(angle), &[0]).unwrap();
        statevector::run(&ctx, &c, &Options::default())
            .unwrap()
            .state
    };
    let (a, b) = (0.7, 2.1);
    let (x, y) = (prepare(a), prepare(b));
    let overlap = x.inner(&y).unwrap();
    assert!((overlap - Complex::real(((a - b) / 2.0).cos())).abs() < 1e-15);
    let fidelity = x.fidelity(&y).unwrap();
    assert!((fidelity - ((a - b) / 2.0).cos().powi(2)).abs() < 1e-15);
    // The left argument is the one conjugated.
    let mut c = Circuit::new(1, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::S, &[0]).unwrap();
    let plus_i = statevector::run(&ctx, &c, &Options::default())
        .unwrap()
        .state;
    let one = Statevector::basis(&ctx, 1, 1).unwrap();
    let z = one.inner(&plus_i).unwrap();
    assert!((z - Complex::new(0.0, FRAC_1_SQRT_2)).abs() < 1e-15);
    let z = plus_i.inner(&one).unwrap();
    assert!((z - Complex::new(0.0, -FRAC_1_SQRT_2)).abs() < 1e-15);
    assert!(
        x.inner(&Statevector::zero(&ctx, 2).unwrap()).is_err(),
        "registers of different sizes"
    );
}

/// Born statistics: `Ry(θ)|0⟩` reads `1` with probability `sin²(θ/2)`.
#[test]
fn measurement_follows_the_born_rule_and_collapses() {
    let ctx = Ctx::new();
    let theta = 1.1_f64;
    let p = (theta / 2.0).sin().powi(2);
    let mut c = Circuit::new(1, 2).unwrap();
    c.gate(Gate::Ry(theta), &[0]).unwrap();
    c.measure(0, 0).unwrap();
    c.measure(0, 1).unwrap();
    let trials = 4000_u32;
    let mut ones = 0_u32;
    for seed in 0..u64::from(trials) {
        let options = Options {
            seed: Some(seed),
            ..Options::default()
        };
        let out = statevector::run(&ctx, &c, &options).unwrap();
        // The second measurement repeats the first, and the state is the
        // basis state that was read.
        assert_eq!(out.clbits[0], out.clbits[1]);
        let index = usize::from(out.clbits[0]);
        assert!((out.state.amplitudes()[index].abs() - 1.0).abs() < 1e-15);
        assert_eq!((out.measurements, out.resets), (2, 0));
        ones += u32::from(out.clbits[0]);
    }
    let sigma = (f64::from(trials) * p * (1.0 - p)).sqrt();
    assert!(
        (f64::from(ones) - f64::from(trials) * p).abs() < 5.0 * sigma,
        "{ones} ones of {trials}, expected {}",
        f64::from(trials) * p
    );
}

/// Teleportation: measurement, feed-forward and reset together. The state of
/// qubit 0 arrives on qubit 2 whatever the two outcomes were.
#[test]
fn teleportation_delivers_the_state_on_every_branch() {
    let ctx = Ctx::new();
    let (theta, phi) = (0.9_f64, 2.3_f64);
    let mut c = Circuit::new(3, 2).unwrap();
    c.gate(Gate::Ry(theta), &[0]).unwrap();
    c.gate(Gate::Rz(phi), &[0]).unwrap();
    c.gate(Gate::H, &[1]).unwrap();
    c.gate(Gate::Cx, &[1, 2]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.measure(0, 0).unwrap();
    c.measure(1, 1).unwrap();
    c.gate_if(1, Gate::X, &[2]).unwrap();
    c.gate_if(0, Gate::Z, &[2]).unwrap();
    c.reset(0).unwrap();
    c.reset(1).unwrap();
    // The Bloch vector of Rz(φ)Ry(θ)|0⟩.
    let bloch = [
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    ];
    let mut branches = [false; 4];
    for seed in 0..40 {
        let options = Options {
            seed: Some(seed),
            ..Options::default()
        };
        let out = statevector::run(&ctx, &c, &options).unwrap();
        branches[usize::from(out.clbits[0]) + 2 * usize::from(out.clbits[1])] = true;
        for (axis, expected) in [Pauli::X, Pauli::Y, Pauli::Z].into_iter().zip(bloch) {
            let value = out
                .state
                .expectation(&PauliString::single(2, axis))
                .unwrap();
            assert!((value - expected).abs() < 1e-14, "seed {seed} {axis:?}");
        }
        // Both senders were reset.
        assert!(out.state.probability_one(0).unwrap() < 1e-30);
        assert!(out.state.probability_one(1).unwrap() < 1e-30);
        assert!((out.state.norm_squared() - 1.0).abs() < 1e-14);
        assert_eq!((out.measurements, out.resets), (2, 2));
    }
    assert_eq!(branches, [true; 4], "forty seeds reach all four outcomes");
}

/// The sampler with the whole table of running sums, as it was: the
/// reference of the one that keeps a sum a stretch.
fn sample_from_the_whole_table(state: &Statevector, shots: usize, seed: u64) -> Vec<usize> {
    let mut cumulative = Vec::with_capacity(state.amplitudes().len());
    let mut running = 0.0;
    for z in state.amplitudes() {
        running += z.norm_sqr();
        cumulative.push(running);
    }
    let mut rng = SplitMix64::new(seed);
    let last = cumulative.len() - 1;
    (0..shots)
        .map(|_| {
            let r = rng.next_f64() * running;
            cumulative.partition_point(|&c| c <= r).min(last)
        })
        .collect()
}

#[test]
fn sampling_keeps_a_sum_a_stretch_and_draws_the_whole_tables_indices() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(11);
    // Seven qubits is two stretches, eleven thirty-two; one qubit less than
    // a stretch; and a state whose weight sits in a few amplitudes, so that
    // whole stretches add nothing and draws land on their edges.
    for qubits in [1, 5, 7, 11] {
        let state = random_state(&mut rng, qubits);
        for seed in [0, 3] {
            assert_eq!(
                state.sample(&ctx, 20_000, seed).unwrap(),
                sample_from_the_whole_table(&state, 20_000, seed),
                "{qubits} qubits, seed {seed}"
            );
        }
    }
    let mut sparse = vec![Complex::ZERO; 1 << 9];
    for index in [0, 63, 64, 200, 511] {
        sparse[index] = Complex::real(0.2_f64.sqrt());
    }
    let state = Statevector::from_amplitudes(9, sparse).unwrap();
    let found = state.sample(&ctx, 20_000, 9).unwrap();
    assert_eq!(found, sample_from_the_whole_table(&state, 20_000, 9));
    assert!(found.iter().all(|i| [0, 63, 64, 200, 511].contains(i)));
    // The last amplitudes empty: no draw passes the last one that has weight.
    let mut front = vec![Complex::ZERO; 1 << 8];
    front[3] = Complex::ONE;
    let state = Statevector::from_amplitudes(8, front).unwrap();
    assert_eq!(state.sample(&ctx, 100, 1).unwrap(), vec![3; 100]);
}

#[test]
fn sampling_draws_from_the_born_distribution_and_is_reproducible() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(6);
    let state = random_state(&mut rng, 3);
    let probabilities = state.probabilities(&ctx).unwrap();
    let total: f64 = probabilities.iter().sum();
    assert!((total - 1.0).abs() < 1e-14);
    let shots = 40_000_usize;
    let samples = state.sample(&ctx, shots, 17).unwrap();
    assert_eq!(samples, state.sample(&ctx, shots, 17).unwrap());
    assert_ne!(samples, state.sample(&ctx, shots, 18).unwrap());
    let mut counts = [0_u32; 8];
    for index in samples {
        counts[index] += 1;
    }
    for (count, p) in counts.iter().zip(&probabilities) {
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
        assert!((f64::from(*count) - shots as f64 * p).abs() < 5.0 * sigma);
    }
    // A basis state of zero probability is never drawn.
    let mut bell = Circuit::new(2, 0).unwrap();
    bell.gate(Gate::H, &[0]).unwrap();
    bell.gate(Gate::Cx, &[0, 1]).unwrap();
    let out = statevector::run(&ctx, &bell, &Options::default()).unwrap();
    let samples = out.state.sample(&ctx, 5000, 3).unwrap();
    assert!(samples.iter().all(|&i| i == 0 || i == 3));
    let zeros = samples.iter().filter(|&&i| i == 0).count();
    assert!((zeros as f64 - 2500.0).abs() < 5.0 * 35.4);
    assert!((out.state.probability_one(1).unwrap() - 0.5).abs() < 1e-15);
}

/// A circuit that exercises every kernel on both sides of the grain boundary,
/// with measurement, reset and feed-forward.
fn threaded_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 3).unwrap();
    for q in 0..n {
        c.gate(Gate::H, &[q]).unwrap();
        c.gate(Gate::Rz(0.1 + 0.37 * q as f64), &[q]).unwrap();
    }
    for q in 0..n - 1 {
        c.gate(Gate::Cx, &[q, q + 1]).unwrap();
        c.gate(Gate::Ry(0.2 + 0.11 * q as f64), &[q + 1]).unwrap();
    }
    c.gate(Gate::Ccx, &[n - 1, 0, n - 2]).unwrap();
    c.gate(Gate::Ccz, &[1, n - 1, 2]).unwrap();
    c.gate(Gate::Swap, &[0, n - 1]).unwrap();
    c.gate(Gate::Cy, &[n - 1, 3]).unwrap();
    c.gate(Gate::Cz, &[4, n - 3]).unwrap();
    c.measure(n - 1, 0).unwrap();
    c.measure(2, 1).unwrap();
    c.gate_if(0, Gate::Sx, &[5]).unwrap();
    c.gate_if(1, Gate::T, &[n - 2]).unwrap();
    c.reset(1).unwrap();
    c.gate(Gate::Rx(0.77), &[n - 1]).unwrap();
    c.gate(Gate::Phase(1.3), &[0]).unwrap();
    c.measure(7, 2).unwrap();
    c.add_global_phase(0.4).unwrap();
    c
}

/// Determinism: the amplitudes, the outcomes and the reductions are bitwise
/// the same on one, two and eight threads, and on the serial path.
#[test]
fn results_are_bitwise_identical_at_every_thread_count() {
    let ctx = Ctx::new();
    let n = 17;
    assert!(n >= statevector::PARALLEL_THRESHOLD_QUBITS);
    let circuit = threaded_circuit(n);
    let observable = string(&[(0, Pauli::X), (9, Pauli::Y), (15, Pauli::Z)]);
    let run = |threads: Option<usize>| {
        let options = Options {
            seed: Some(12),
            parallel_threshold_qubits: if threads.is_some() { 0 } else { usize::MAX },
            ..Options::default()
        };
        let body = || {
            let out = statevector::run(&ctx, &circuit, &options).unwrap();
            let bits: Vec<(u64, u64)> = out
                .state
                .amplitudes()
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect();
            let reductions = [
                out.state.norm_squared().to_bits(),
                out.state.expectation(&observable).unwrap().to_bits(),
                out.state.probability_one(11).unwrap().to_bits(),
                out.state.inner(&out.state).unwrap().re.to_bits(),
            ];
            (bits, out.clbits, reductions)
        };
        match threads {
            Some(count) => rayon::ThreadPoolBuilder::new()
                .num_threads(count)
                .build()
                .unwrap()
                .install(body),
            None => body(),
        }
    };
    let serial = run(None);
    for threads in [1, 2, 8] {
        let parallel = run(Some(threads));
        assert!(parallel == serial, "{threads} threads differ from serial");
    }
    // And the default options take the parallel path at this size, a run of
    // gates at a time.
    assert!(n > statevector::LOCAL_QUBITS);
    let default = statevector::run(
        &ctx,
        &circuit,
        &Options {
            seed: Some(12),
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(default.clbits, serial.1);
    let default_bits: Vec<(u64, u64)> = default
        .state
        .amplitudes()
        .iter()
        .map(|z| (z.re.to_bits(), z.im.to_bits()))
        .collect();
    assert_eq!(default_bits, serial.0);
}

/// A circuit of every gate on operands drawn at random, with measurement,
/// reset and feed-forward scattered through it.
fn scattered_circuit(n: usize, gates: usize, seed: u64) -> Circuit {
    let mut rng = SplitMix64::new(seed);
    let mut pick =
        |below: usize| usize::try_from(rng.next_u64() % u64::try_from(below).unwrap()).unwrap();
    let mut c = Circuit::new(n, 2).unwrap();
    for q in 0..n {
        c.gate(Gate::Ry(0.3 + 0.21 * q as f64), &[q]).unwrap();
    }
    for step in 0..gates {
        let angle = 0.05 + 0.013 * step as f64;
        let gate = match pick(20) {
            0 => Gate::H,
            1 => Gate::X,
            2 => Gate::Y,
            3 => Gate::Z,
            4 => Gate::S,
            5 => Gate::Sdg,
            6 => Gate::Sx,
            7 => Gate::Sxdg,
            8 => Gate::T,
            9 => Gate::Tdg,
            10 => Gate::Rx(angle),
            11 => Gate::Ry(angle),
            12 => Gate::Rz(angle),
            13 => Gate::Phase(angle),
            14 => Gate::Cx,
            15 => Gate::Cy,
            16 => Gate::Cz,
            17 => Gate::Swap,
            18 => Gate::Ccx,
            _ => Gate::Ccz,
        };
        let mut operands: Vec<usize> = Vec::new();
        while operands.len() < gate.arity() {
            let q = pick(n);
            if !operands.contains(&q) {
                operands.push(q);
            }
        }
        match step % 37 {
            11 => {
                c.measure(operands[0], step % 2).unwrap();
            }
            23 => {
                c.reset(operands[0]).unwrap();
            }
            29 => {
                c.gate_if(step % 2, gate, &operands).unwrap();
            }
            _ => {
                c.gate(gate, &operands).unwrap();
            }
        }
    }
    c.add_global_phase(0.25).unwrap();
    c
}

/// Runs of gates applied a group at a time write the bits that one sweep a
/// gate writes: at every group size, with the pieces of a group as short as
/// four amplitudes and as long as half the register, serially and on three
/// threads, and against `apply_gate` called once a gate.
#[test]
fn grouped_runs_are_bitwise_identical_to_one_sweep_a_gate() {
    let ctx = Ctx::new();
    let n = 11;
    let bits = |state: &Statevector| -> Vec<(u64, u64)> {
        state
            .amplitudes()
            .iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect()
    };
    for seed in [5, 6] {
        let circuit = scattered_circuit(n, 600, seed);
        let run = |local_qubits: usize, parallel: bool| {
            let options = Options {
                seed: Some(40 + seed),
                parallel_threshold_qubits: if parallel { 0 } else { usize::MAX },
                local_qubits,
            };
            let body = || statevector::run(&ctx, &circuit, &options).unwrap();
            let out = if parallel {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(3)
                    .build()
                    .unwrap()
                    .install(body)
            } else {
                body()
            };
            (bits(&out.state), out.clbits, out.measurements, out.resets)
        };
        let reference = run(0, false);
        assert!(reference.2 > 0 && reference.3 > 0);
        for local_qubits in 3..n {
            for parallel in [false, true] {
                assert!(
                    run(local_qubits, parallel) == reference,
                    "groups of {local_qubits} qubits, parallel {parallel}, seed {seed}"
                );
            }
        }
        // A group size that does not group, and the register size itself.
        for local_qubits in [1, 2, n, n + 5] {
            assert_eq!(run(local_qubits, true), reference);
        }
    }
    // The gates alone, against the public one-gate entry point.
    let mut unitary = Circuit::new(n, 0).unwrap();
    let mut by_gate = Statevector::zero(&ctx, n).unwrap();
    for instruction in scattered_circuit(n, 400, 9).instructions() {
        if let qemicore_qir::circuit::Instruction::Gate {
            gate,
            qubits,
            condition: None,
        } = instruction
        {
            unitary.gate(*gate, qubits).unwrap();
            by_gate.apply_gate(*gate, qubits).unwrap();
        }
    }
    for local_qubits in [3, 6, 10] {
        let out = statevector::run(
            &ctx,
            &unitary,
            &Options {
                local_qubits,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(bits(&out.state), bits(&by_gate));
    }
}

#[test]
fn the_ceiling_the_budget_and_cancellation_are_enforced() {
    let ctx = Ctx::new();
    // One qubit over the ceiling: refused before anything is allocated.
    let too_large = Circuit::new(MAX_QUBITS + 1, 0).unwrap();
    let err = statevector::run(&ctx, &too_large, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");
    assert!(Statevector::zero(&ctx, MAX_QUBITS + 1).is_err());

    // Twenty qubits is 16 MiB; a 1 MiB budget refuses it by name.
    let small = Ctx::new().with_memory_limit(1 << 20);
    let twenty = Circuit::new(20, 0).unwrap();
    let err = statevector::run(&small, &twenty, &Options::default()).unwrap_err();
    assert!(
        matches!(err, QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == 16 << 20),
        "{err}"
    );
    // The same budget admits what fits, and holds nothing afterwards.
    let ten = Circuit::new(10, 0).unwrap();
    assert!(statevector::run(&small, &ten, &Options::default()).is_ok());
    assert_eq!(small.memory().used(), 0);
    // Sampling's kept running sums are admitted too: eight bytes for every
    // 64 amplitudes, 32 KiB for eighteen qubits, under what the budget
    // counts (the whole table of 2 MiB until 2026-12-03, which this budget
    // refused), and 1 MiB for twenty-three, which it refuses when held.
    let state = Statevector::zero(&ctx, 18).unwrap();
    assert_eq!(state.sample(&small, 10, 0).unwrap(), vec![0; 10]);
    assert_eq!(small.memory().used(), 0);
    let state = Statevector::zero(&ctx, 23).unwrap();
    assert_eq!(state.sample(&small, 10, 0).unwrap(), vec![0; 10]);
    let smaller = Ctx::new().with_memory_limit((1 << 20) - 1);
    let err = state.sample(&smaller, 10, 0).unwrap_err();
    assert!(
        matches!(err, QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == 1 << 20),
        "{err}"
    );
    drop(state);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let mut c = Circuit::new(2, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    let err = statevector::run(&cancelled, &c, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
}

#[test]
fn malformed_input_is_refused() {
    let ctx = Ctx::new();
    let one = Complex::ONE;
    // Wrong length, not normalised, not finite.
    assert!(Statevector::from_amplitudes(2, vec![one; 3]).is_err());
    assert!(Statevector::from_amplitudes(1, vec![one, one]).is_err());
    assert!(Statevector::from_amplitudes(1, vec![Complex::new(f64::NAN, 0.0), one]).is_err());
    assert!(Statevector::from_amplitudes(1, vec![Complex::ZERO, Complex::I]).is_ok());
    assert!(Statevector::basis(&ctx, 2, 4).is_err());

    let mut state = Statevector::zero(&ctx, 3).unwrap();
    assert!(state.apply_gate(Gate::Cx, &[0]).is_err());
    assert!(state.apply_gate(Gate::Cx, &[1, 1]).is_err());
    assert!(state.apply_gate(Gate::H, &[3]).is_err());
    assert!(state.apply_gate(Gate::Rz(f64::INFINITY), &[0]).is_err());
    assert!(state.apply_global_phase(f64::NAN).is_err());
    assert!(state.probability_one(3).is_err());
    let mut rng = SplitMix64::new(0);
    assert!(state.measure(5, &mut rng).is_err());
    // Nothing above changed the state.
    assert_eq!(state.amplitudes()[0], one);

    // A Pauli string outside the register, and a sum on another register.
    assert!(
        state
            .expectation(&PauliString::single(3, Pauli::Z))
            .is_err()
    );
    let sum = PauliSum::new(4).unwrap();
    assert!(state.expectation_sum(&ctx, &sum).is_err());
    // A state and a circuit on different registers.
    let c = Circuit::new(2, 0).unwrap();
    assert!(statevector::evolve(&ctx, state, &c, &Options::default()).is_err());
}
