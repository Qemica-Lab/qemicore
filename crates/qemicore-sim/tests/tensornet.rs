//! The tensor-network backend against the statevector backend, which applies
//! gates by a different algorithm (pairwise amplitude updates, no tensors, no
//! contraction order), and against closed forms on registers the statevector
//! backend cannot hold.

use std::f64::consts::FRAC_1_SQRT_2;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector;
use qemicore_sim::tensornet::{self, MAX_RANK, Options, Request};

/// `count` distinct qubits of `0..n`, drawn from `rng`.
fn distinct(rng: &mut SplitMix64, n: usize, count: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(count);
    while out.len() < count {
        let q = usize::try_from(rng.next_u64() % n as u64).unwrap();
        if !out.contains(&q) {
            out.push(q);
        }
    }
    out
}

/// A random circuit over every gate of the set, operands drawn anywhere in
/// the register — most two- and three-qubit gates join qubits that are not
/// neighbours — with a global phase.
fn random_circuit(seed: u64, n: usize, gates: usize) -> Circuit {
    let mut rng = SplitMix64::new(seed);
    let mut c = Circuit::new(n, 0).unwrap();
    for _ in 0..gates {
        let angle = 6.0 * rng.next_f64() - 3.0;
        let gate = match rng.next_u64() % 19 {
            0 => Gate::H,
            1 => Gate::X,
            2 => Gate::Y,
            3 => Gate::Z,
            4 => Gate::S,
            5 => Gate::Sdg,
            6 => Gate::T,
            7 => Gate::Tdg,
            8 => Gate::Sx,
            9 => Gate::Rx(angle),
            10 => Gate::Ry(angle),
            11 => Gate::Rz(angle),
            12 => Gate::Phase(angle),
            13 => Gate::Cx,
            14 => Gate::Cy,
            15 => Gate::Cz,
            16 => Gate::Swap,
            17 => Gate::Ccx,
            _ => Gate::Ccz,
        };
        let operands = distinct(&mut rng, n, gate.arity());
        c.gate(gate, &operands).unwrap();
    }
    c.add_global_phase(0.7).unwrap();
    c
}

fn bits_of(index: usize, n: usize) -> Vec<bool> {
    (0..n).map(|q| index >> q & 1 == 1).collect()
}

fn reference(circuit: &Circuit) -> statevector::Statevector {
    let ctx = Ctx::new();
    statevector::run(&ctx, circuit, &statevector::Options::default())
        .unwrap()
        .state
}

fn random_string(rng: &mut SplitMix64, n: usize) -> PauliString {
    let mut p = PauliString::IDENTITY;
    for q in 0..n {
        let factor = match rng.next_u64() % 4 {
            0 => Pauli::I,
            1 => Pauli::X,
            2 => Pauli::Y,
            _ => Pauli::Z,
        };
        if factor != Pauli::I {
            p = p.mul(&PauliString::single(q, factor)).1;
        }
    }
    p
}

/// Random circuits up to twelve qubits: every amplitude, a few single
/// amplitudes and Pauli expectation values agree with the statevector
/// backend to 1e-10.
#[test]
fn random_circuits_match_the_statevector_backend() {
    let ctx = Ctx::new();
    let options = Options::default();
    for (seed, n, gates) in [(1, 3, 12), (2, 5, 25), (3, 8, 40), (4, 10, 60), (5, 12, 80)] {
        let circuit = random_circuit(seed, n, gates);
        let exact = reference(&circuit);
        let (state, cost) = tensornet::amplitudes(&ctx, &circuit, &options).unwrap();
        assert_eq!(state.len(), 1 << n);
        let worst = state
            .iter()
            .zip(exact.amplitudes())
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max);
        assert!(
            worst < 1e-10,
            "seed {seed}: largest amplitude error {worst:e}"
        );
        assert_eq!(cost.steps, cost.tensors - 1);
        assert!(cost.largest_rank >= n, "the open result has rank n");

        let mut rng = SplitMix64::new(100 + seed);
        for _ in 0..3 {
            let index = usize::try_from(rng.next_u64() % (1u64 << n)).unwrap();
            let (value, _) =
                tensornet::amplitude(&ctx, &circuit, &bits_of(index, n), &options).unwrap();
            let error = (value - exact.amplitudes()[index]).abs();
            assert!(error < 1e-10, "seed {seed}, basis state {index}: {error:e}");
        }
        for _ in 0..3 {
            let string = random_string(&mut rng, n);
            let (value, _) = tensornet::expectation(&ctx, &circuit, &string, &options).unwrap();
            let exact_value = exact.expectation(&string).unwrap();
            assert!(
                (value.re - exact_value).abs() < 1e-10 && value.im.abs() < 1e-10,
                "seed {seed}: ⟨P⟩ = {value:?} against {exact_value}"
            );
        }
    }
}

/// The request API: amplitudes, the state and a Pauli sum together, the sum
/// against the statevector backend's own.
#[test]
fn a_request_returns_what_it_asked_for() {
    let ctx = Ctx::new();
    let n = 6;
    let circuit = random_circuit(9, n, 24);
    let exact = reference(&circuit);
    let mut sum = PauliSum::new(n).unwrap();
    sum.add(PauliString::IDENTITY, Complex::real(-0.4));
    sum.add(
        PauliString::single(0, Pauli::Z)
            .mul(&PauliString::single(5, Pauli::X))
            .1,
        Complex::real(0.75),
    );
    sum.add(PauliString::single(3, Pauli::Y), Complex::new(0.2, 0.1));
    let request = Request {
        basis_states: vec![bits_of(0, n), bits_of(37, n)],
        state: true,
        observable: Some(sum.clone()),
    };
    let out = tensornet::run(&ctx, &circuit, &request, &Options::default()).unwrap();
    assert_eq!(out.amplitudes.len(), 2);
    assert!((out.amplitudes[1] - exact.amplitudes()[37]).abs() < 1e-10);
    assert_eq!(out.state.as_ref().map(Vec::len), Some(1 << n));
    let expected = exact.expectation_sum(&ctx, &sum).unwrap();
    let value = out.expectation.unwrap();
    assert!(
        (value - expected).abs() < 1e-10,
        "{value:?} against {expected:?}"
    );
    // The identity term is an empty network after the light cone: exactly one.
    let (one, cost) =
        tensornet::expectation(&ctx, &circuit, &PauliString::IDENTITY, &Options::default())
            .unwrap();
    assert_eq!(one, Complex::ONE);
    assert_eq!(cost.tensors, 0);
}

/// Forty qubits — beyond the statevector backend — prepared as a GHZ state by
/// a star of CNOTs from qubit 0, every one of them non-local: the amplitudes
/// and correlators have closed forms.
#[test]
fn a_forty_qubit_ghz_state_has_its_closed_form() {
    let ctx = Ctx::new();
    let n = 40;
    let mut c = Circuit::new(n, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    for q in 1..n {
        c.gate(Gate::Cx, &[0, q]).unwrap();
    }
    let options = Options::default();
    let all = |bit: bool| vec![bit; n];
    let (zeros, cost) = tensornet::amplitude(&ctx, &c, &all(false), &options).unwrap();
    let (ones, _) = tensornet::amplitude(&ctx, &c, &all(true), &options).unwrap();
    let mut one_flip = all(false);
    one_flip[17] = true;
    let (other, _) = tensornet::amplitude(&ctx, &c, &one_flip, &options).unwrap();
    assert!((zeros - Complex::real(FRAC_1_SQRT_2)).abs() < 1e-14);
    assert!((ones - Complex::real(FRAC_1_SQRT_2)).abs() < 1e-14);
    assert!(other.abs() < 1e-14);
    assert!(cost.largest_rank <= 4, "a GHZ chain stays thin: {cost:?}");

    let z0z39 = PauliString::single(0, Pauli::Z)
        .mul(&PauliString::single(39, Pauli::Z))
        .1;
    let all_x = (0..n).fold(PauliString::IDENTITY, |p, q| {
        p.mul(&PauliString::single(q, Pauli::X)).1
    });
    for (string, expected) in [
        (z0z39, 1.0),
        (all_x, 1.0),
        (PauliString::single(5, Pauli::Z), 0.0),
    ] {
        let (value, _) = tensornet::expectation(&ctx, &c, &string, &options).unwrap();
        assert!((value - Complex::real(expected)).abs() < 1e-13, "{value:?}");
    }
    // The open contraction would hold 2^40 amplitudes: refused by the plan.
    let err = tensornet::amplitudes(&ctx, &c, &options).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");
}

/// A gate outside the light cone of the observable is dropped: a long
/// circuit on other qubits costs nothing.
#[test]
fn gates_outside_the_light_cone_cancel() {
    let ctx = Ctx::new();
    // Qubits 8 and 9 are touched only by the last two gates.
    let inner = random_circuit(21, 8, 40);
    let mut c = Circuit::new(10, 0).unwrap();
    for instruction in inner.instructions() {
        if let Instruction::Gate { gate, qubits, .. } = instruction {
            c.gate(*gate, qubits).unwrap();
        }
    }
    c.gate(Gate::H, &[8]).unwrap();
    c.gate(Gate::Cx, &[8, 9]).unwrap();
    let string = PauliString::single(9, Pauli::Z)
        .mul(&PauliString::single(8, Pauli::Z))
        .1;
    let (value, cost) = tensornet::expectation(&ctx, &c, &string, &Options::default()).unwrap();
    assert!((value - Complex::ONE).abs() < 1e-14);
    // Two |0⟩, two gates per side, two Pauli caps.
    assert_eq!(cost.tensors, 10);
}

/// Determinism: the amplitudes are bitwise the same on the serial path and on
/// one, two and eight threads, for a result four grains long.
#[test]
fn results_are_bitwise_identical_at_every_thread_count() {
    let circuit = random_circuit(33, 14, 30);
    let run = |threads: Option<usize>| {
        let options = Options {
            parallel_threshold_rank: if threads.is_some() { 0 } else { usize::MAX },
            ..Options::default()
        };
        let body = || {
            let ctx = Ctx::new();
            let (state, cost) = tensornet::amplitudes(&ctx, &circuit, &options).unwrap();
            let bits: Vec<(u64, u64)> = state
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect();
            (bits, cost)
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
    assert!(serial.1.largest_rank >= 14);
    for threads in [1, 2, 8] {
        assert!(run(Some(threads)) == serial, "{threads} threads differ");
    }
}

#[test]
fn the_rank_ceiling_the_budget_and_cancellation_are_enforced() {
    let ctx = Ctx::new();
    let circuit = random_circuit(5, 12, 30);
    // The open result alone has rank 12.
    let tight = Options {
        max_rank: 8,
        ..Options::default()
    };
    let err = tensornet::amplitudes(&ctx, &circuit, &tight).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");
    for bad in [0, MAX_RANK + 1] {
        let options = Options {
            max_rank: bad,
            ..Options::default()
        };
        let err = tensornet::amplitudes(&ctx, &circuit, &options).unwrap_err();
        assert!(matches!(err, QError::InvalidInput { .. }), "{err}");
    }

    // Sixteen qubits of |+⟩: the open result is 1 MiB, and the step that
    // makes it holds more than that.
    let mut plus = Circuit::new(16, 0).unwrap();
    for q in 0..16 {
        plus.gate(Gate::H, &[q]).unwrap();
    }
    let small = Ctx::new().with_memory_limit(1 << 20);
    let err = tensornet::amplitudes(&small, &plus, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::MemoryExceeded { .. }), "{err}");
    let roomy = Ctx::new().with_memory_limit(64 << 20);
    let (state, cost) = tensornet::amplitudes(&roomy, &plus, &Options::default()).unwrap();
    assert!(cost.peak_bytes >= 1 << 20);
    assert!((state[12345] - Complex::real(1.0 / 256.0)).abs() < 1e-15);
    assert_eq!(roomy.memory().used(), 0, "the reservation is released");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = tensornet::amplitudes(&cancelled, &circuit, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
}

#[test]
fn the_order_and_its_cost_are_deterministic() {
    let ctx = Ctx::new();
    let circuit = random_circuit(8, 9, 30);
    let string = random_string(&mut SplitMix64::new(4), 9);
    let first = tensornet::expectation(&ctx, &circuit, &string, &Options::default()).unwrap();
    let second = tensornet::expectation(&ctx, &circuit, &string, &Options::default()).unwrap();
    assert_eq!(first.1, second.1);
    assert_eq!(first.0.re.to_bits(), second.0.re.to_bits());

    // A product state: each qubit's chain |0⟩–H–⟨x| closes on its own, and
    // the largest tensor is the gate itself.
    let mut plus = Circuit::new(5, 0).unwrap();
    for q in 0..5 {
        plus.gate(Gate::H, &[q]).unwrap();
    }
    let (value, cost) =
        tensornet::amplitude(&ctx, &plus, &bits_of(9, 5), &Options::default()).unwrap();
    assert!((value - Complex::real(FRAC_1_SQRT_2.powi(5))).abs() < 1e-15);
    assert_eq!((cost.tensors, cost.steps, cost.largest_rank), (15, 14, 2));
}

#[test]
fn malformed_input_is_refused() {
    let ctx = Ctx::new();
    let options = Options::default();
    let mut measured = Circuit::new(2, 1).unwrap();
    measured.gate(Gate::H, &[0]).unwrap();
    measured.measure(0, 0).unwrap();
    let err = tensornet::amplitudes(&ctx, &measured, &options).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");
    let mut conditioned = Circuit::new(2, 1).unwrap();
    conditioned.gate_if(0, Gate::X, &[1]).unwrap();
    let err = tensornet::amplitude(&ctx, &conditioned, &[false, false], &options).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");

    let circuit = random_circuit(2, 4, 10);
    assert!(matches!(
        tensornet::amplitude(&ctx, &circuit, &[false; 3], &options),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        tensornet::expectation(&ctx, &circuit, &PauliString::single(4, Pauli::Z), &options),
        Err(QError::InvalidInput { .. })
    ));
    let request = Request {
        observable: Some(PauliSum::new(5).unwrap()),
        ..Request::default()
    };
    assert!(matches!(
        tensornet::run(&ctx, &circuit, &request, &options),
        Err(QError::InvalidInput { .. })
    ));
}

/// The price before the contraction: `plan` returns the cost `run` reports,
/// contracts nothing (so it needs no budget and leaves nothing reserved), and
/// refuses a network above the rank ceiling before any tensor is formed.
#[test]
fn the_plan_prices_a_request_before_contracting_it() {
    let ctx = Ctx::new();
    let n = 6;
    let circuit = random_circuit(9, n, 24);
    let mut sum = PauliSum::new(n).unwrap();
    sum.add(PauliString::IDENTITY, Complex::real(-0.4));
    sum.add(PauliString::single(3, Pauli::Y), Complex::new(0.2, 0.1));
    sum.add(
        PauliString::single(0, Pauli::Z)
            .mul(&PauliString::single(5, Pauli::X))
            .1,
        Complex::real(0.75),
    );
    let request = Request {
        basis_states: vec![bits_of(0, n), bits_of(37, n)],
        state: true,
        observable: Some(sum.clone()),
    };
    let priced = tensornet::plan(&ctx, &circuit, &request, &Options::default()).unwrap();
    let out = tensornet::run(&ctx, &circuit, &request, &Options::default()).unwrap();
    assert_eq!(priced, out.cost);
    for (string, _) in sum.terms() {
        let one = tensornet::plan_expectation(&ctx, &circuit, string, &Options::default());
        let ran = tensornet::expectation(&ctx, &circuit, string, &Options::default()).unwrap();
        assert_eq!(one.unwrap(), ran.1);
    }

    // Closed form: one qubit, no gate, the amplitude ⟨0|0⟩. Two rank-one
    // tensors of 32 bytes, one step of two multiply-adds that holds both, a
    // copy of each and the 16-byte scalar result.
    let empty = Circuit::new(1, 0).unwrap();
    let single = Request {
        basis_states: vec![vec![false]],
        ..Request::default()
    };
    let cost = tensornet::plan(&ctx, &empty, &single, &Options::default()).unwrap();
    assert_eq!(
        (
            cost.tensors,
            cost.steps,
            cost.largest_rank,
            cost.multiply_adds,
            cost.peak_bytes
        ),
        (2, 1, 1, 2, 64 + 32 + 32 + 16)
    );

    // Sixteen qubits of |+⟩ with the state open: priced under a budget the
    // contraction itself would exceed, and nothing is reserved.
    let mut plus = Circuit::new(16, 0).unwrap();
    for q in 0..16 {
        plus.gate(Gate::H, &[q]).unwrap();
    }
    let state = Request {
        state: true,
        ..Request::default()
    };
    let small = Ctx::new().with_memory_limit(1 << 20);
    let price = tensornet::plan(&small, &plus, &state, &Options::default()).unwrap();
    assert!(price.peak_bytes > 1 << 20, "{price:?}");
    assert_eq!(small.memory().used(), 0);
    let refused = tensornet::run(&small, &plus, &state, &Options::default()).unwrap_err();
    assert!(
        matches!(refused, QError::MemoryExceeded { .. }),
        "{refused}"
    );

    // The rank ceiling is the plan's own refusal.
    let tight = Options {
        max_rank: 8,
        ..Options::default()
    };
    let err = tensornet::plan(&ctx, &plus, &state, &tight).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = tensornet::plan(&cancelled, &circuit, &request, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
}
