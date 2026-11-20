//! Every lowering against the definition of what it lowers.
//!
//! The circuit side is the dense reference of `qemicore_qir::unitary`; the
//! other side is built in `common` from the Pauli algebra of `qemicore_ops`
//! and a Hermitian eigensolver, with no lowering involved.

mod common;

use common::{
    Rng, basis_state, body_block, controlled_matrix, dagger, distance, eigen, evolved,
    exact_evolution, max_diff, operator_matrix, product, random_circuit, random_pauli_sum,
    random_string,
};
use qemicore_common::ctx::Ctx;
use qemicore_ops::complex::inner;
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, jordan_wigner};
use qemicore_qir::block_encoding::{self, LcuBlockEncoding};
use qemicore_qir::circuit::Gate;
use qemicore_qir::multi_control::{Kind, MultiControlled};
use qemicore_qir::pauli_rotation::PauliRotation;
use qemicore_qir::program::{Meaning, Node, Role};
use qemicore_qir::select::Select;
use qemicore_qir::state_prep::{self, Prepare};
use qemicore_qir::trotter::{self, Options as TrotterOptions, ProductFormula};
use qemicore_qir::walk::QubitizationWalk;
use qemicore_qir::{fourier::Fourier, qpe, unitary};
use qemicore_tensor::dense::Matrix;

// ── Pauli exponentials ───────────────────────────────────────────────────

/// `exp(-iθP) = cos θ·1 - i sin θ·P`, because `P² = 1`; `P` through
/// `PauliString::apply_basis`.
fn exponential(string: &PauliString, qubits: usize, angle: f64) -> Matrix<Complex> {
    let dim = 1usize << qubits;
    let mut want = Matrix::<Complex>::zeros(dim, dim);
    for col in 0..dim {
        let (phase, row) = string.apply_basis(col as u64);
        let row = usize::try_from(row).unwrap();
        want.set(col, col, Complex::real(angle.cos()));
        let off = Complex::new(0.0, -angle.sin()) * phase;
        want.set(row, col, want.get(row, col) + off);
    }
    want
}

#[test]
fn a_pauli_exponential_is_its_definition_plain_and_controlled() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(11);
    for trial in 0..32 {
        let qubits = 1 + rng.below(4);
        let string = if trial == 0 {
            PauliString::IDENTITY
        } else {
            random_string(&mut rng, qubits)
        };
        let angle = rng.range(-3.0, 3.0);
        let node = PauliRotation::new(qubits, string, angle).unwrap();
        let want = exponential(&string, qubits, angle);
        let plain = unitary::matrix(&ctx, &node.lower(false).unwrap()).unwrap();
        assert!(max_diff(&plain, &want) < 1e-13, "{}", string.label(qubits));
        let controlled = unitary::matrix(&ctx, &node.lower(true).unwrap()).unwrap();
        assert!(
            max_diff(&controlled, &controlled_matrix(&want)) < 1e-13,
            "controlled {}",
            string.label(qubits)
        );
    }
}

// ── Product formulas ─────────────────────────────────────────────────────

fn trotter_error(ctx: &Ctx, h: &PauliSum, time: f64, order: u32, steps: u32) -> f64 {
    let lowered = trotter::run(ctx, h, time, TrotterOptions { order, steps }).unwrap();
    let circuit = unitary::matrix(ctx, &lowered.circuit).unwrap();
    max_diff(&circuit, &exact_evolution(ctx, h, time))
}

/// One step of an order-`p` formula is in error by `O(δ^{p+1})`: halving the
/// step divides the error by `2^{p+1}`.
#[test]
fn the_error_of_one_step_falls_as_the_next_power_of_the_step() {
    let ctx = Ctx::new();
    for seed in [3, 4, 5] {
        let mut rng = Rng::new(seed);
        let h = random_pauli_sum(&mut rng, 3, 6);
        for (order, step) in [(1, 0.02), (2, 0.02), (4, 0.1)] {
            let coarse = trotter_error(&ctx, &h, step, order, 1);
            let fine = trotter_error(&ctx, &h, step / 2.0, order, 1);
            assert!(
                fine > 1e-11,
                "order {order}: the terms commute, nothing is tested"
            );
            let ratio = coarse / fine;
            let expected = f64::from(1u32 << (order + 1));
            assert!(
                (ratio / expected - 1.0).abs() < 0.1,
                "seed {seed}, order {order}: ratio {ratio}, expected {expected}"
            );
        }
    }
}

/// Over a fixed time the error of an order-`p` formula falls as `steps^{-p}`.
#[test]
fn more_steps_converge_at_the_order_of_the_formula() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(21);
    let h = random_pauli_sum(&mut rng, 2, 5);
    for (order, steps) in [(1, 16), (2, 8), (4, 2)] {
        let coarse = trotter_error(&ctx, &h, 0.8, order, steps);
        let fine = trotter_error(&ctx, &h, 0.8, order, 2 * steps);
        let ratio = coarse / fine;
        let expected = f64::from(1u32 << order);
        assert!(fine < coarse && fine > 1e-11);
        assert!(
            (ratio / expected - 1.0).abs() < 0.15,
            "order {order}: ratio {ratio}, expected {expected}"
        );
    }
}

#[test]
fn a_formula_over_commuting_terms_is_exact_with_its_scalar_offset() {
    let ctx = Ctx::new();
    let mut h = PauliSum::new(3).unwrap();
    h.add(PauliString::single(0, Pauli::Z), Complex::real(0.7));
    h.add(PauliString { x: 0, z: 0b110 }, Complex::real(-0.4));
    h.add(PauliString { x: 0, z: 0b101 }, Complex::real(0.9));
    h.add(PauliString::IDENTITY, Complex::real(-1.3));
    for order in [1, 2, 4] {
        assert!(
            trotter_error(&ctx, &h, 1.7, order, 1) < 1e-13,
            "order {order}"
        );
    }
}

/// The controlled formula is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗S` as an operator: the phase
/// of the identity term sits on the control.
#[test]
fn the_controlled_formula_carries_the_phase_of_the_identity_term() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(8);
    let mut h = random_pauli_sum(&mut rng, 2, 4);
    h.add(PauliString::IDENTITY, Complex::real(0.77));
    let options = TrotterOptions { order: 4, steps: 3 };
    let formula = ProductFormula::new(&h, 0.6, options).unwrap();
    let plain = unitary::matrix(&ctx, &formula.lower(&ctx, false).unwrap()).unwrap();
    let controlled = unitary::matrix(&ctx, &formula.lower(&ctx, true).unwrap()).unwrap();
    assert!(max_diff(&controlled, &controlled_matrix(&plain)) < 1e-13);
    // And the plain circuit holds the offset: without it the phase is wrong
    // by exp(-i·0.77·0.6), which this comparison would see.
    let error = max_diff(&plain, &exact_evolution(&ctx, &h, 0.6));
    assert!(error < 1e-4, "{error}");
    let mut without = h.clone();
    without.add(PauliString::IDENTITY, Complex::real(-0.77));
    assert!(max_diff(&plain, &exact_evolution(&ctx, &without, 0.6)) > 0.1);
}

// ── State preparation ────────────────────────────────────────────────────

fn random_amplitudes(rng: &mut Rng, qubits: usize, zero_one_in: usize) -> Vec<f64> {
    loop {
        let raw: Vec<f64> = (0..1usize << qubits)
            .map(|_| {
                if zero_one_in > 0 && rng.below(zero_one_in) == 0 {
                    0.0
                } else {
                    rng.range(-1.0, 1.0)
                }
            })
            .collect();
        let norm = raw.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 0.1 {
            return raw.iter().map(|a| a / norm).collect();
        }
    }
}

#[test]
fn a_prepared_state_has_the_amplitudes_asked_for_signs_included() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(31);
    for qubits in 0..=6 {
        for zero_one_in in [0, 2] {
            let amplitudes = random_amplitudes(&mut rng, qubits, zero_one_in);
            let lowered = state_prep::run(&ctx, &amplitudes).unwrap();
            let out = evolved(&ctx, &lowered.circuit, basis_state(1 << qubits, 0));
            let want: Vec<Complex> = amplitudes.iter().map(|a| Complex::real(*a)).collect();
            assert!(distance(&out, &want) < 1e-13, "{qubits} qubits");
        }
    }
    // A basis state other than zero, and one with a single negative amplitude.
    for amplitudes in [[0.0, 0.0, 0.0, 1.0], [0.0, -1.0, 0.0, 0.0]] {
        let lowered = state_prep::run(&ctx, &amplitudes).unwrap();
        let out = evolved(&ctx, &lowered.circuit, basis_state(4, 0));
        let want: Vec<Complex> = amplitudes.iter().map(|a| Complex::real(*a)).collect();
        assert!(distance(&out, &want) < 1e-14);
    }
}

#[test]
fn the_inverse_and_the_controlled_preparation_are_what_they_say() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(32);
    let amplitudes = random_amplitudes(&mut rng, 3, 0);
    let node = Prepare::new(&amplitudes).unwrap();
    let forward = unitary::matrix(&ctx, &node.lower(&ctx, false).unwrap()).unwrap();
    let mut inverse = qemicore_qir::Circuit::new(3, 0).unwrap();
    node.emit(&ctx, &mut inverse, &[0, 1, 2], true).unwrap();
    let inverse = unitary::matrix(&ctx, &inverse).unwrap();
    assert!(max_diff(&inverse, &dagger(&forward)) < 1e-13);
    let controlled = unitary::matrix(&ctx, &node.lower(&ctx, true).unwrap()).unwrap();
    assert!(max_diff(&controlled, &controlled_matrix(&forward)) < 1e-13);
    // Qubits given out of order: index bit j goes to the qubit listed j-th.
    let mut permuted = qemicore_qir::Circuit::new(3, 0).unwrap();
    node.emit(&ctx, &mut permuted, &[2, 0, 1], false).unwrap();
    let out = evolved(&ctx, &permuted, basis_state(8, 0));
    for (index, amplitude) in amplitudes.iter().enumerate() {
        let (b0, b1, b2) = (index & 1, (index >> 1) & 1, (index >> 2) & 1);
        let placed = (b0 << 2) | b1 | (b2 << 1);
        assert!((out[placed] - Complex::real(*amplitude)).abs() < 1e-13);
    }
}

// ── SELECT ───────────────────────────────────────────────────────────────

fn random_terms(rng: &mut Rng, qubits: usize, count: usize) -> Vec<(PauliString, bool)> {
    (0..count)
        .map(|_| (random_string(rng, qubits), rng.below(2) == 0))
        .collect()
}

/// `Σ_l |l⟩⟨l| ⊗ s_l P_l` on every basis state of the system and selection
/// registers, the identity past the last term, scratch returned clean; and
/// the same under a control.
#[test]
fn select_applies_the_indexed_signed_string_and_nothing_else() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(41);
    for (qubits, count) in [
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (3, 7),
        (2, 8),
        (1, 9),
    ] {
        let terms = random_terms(&mut rng, qubits, count);
        let select = Select::new(qubits, terms.clone()).unwrap();
        let m = select.selection();
        for controlled in [false, true] {
            let layout = select.layout(controlled);
            let circuit = select.lower(&ctx, controlled).unwrap();
            let full = 1usize << layout.qubits();
            let control_bit = layout.control().map_or(0, |c| 1usize << c);
            for on in [false, true] {
                if on && !controlled {
                    continue;
                }
                for index in 0..1usize << m {
                    for bits in 0..1usize << qubits {
                        let rest = (index << qubits) | if on { control_bit } else { 0 };
                        let out = evolved(&ctx, &circuit, basis_state(full, bits | rest));
                        let acting = terms.get(index).filter(|_| on || !controlled);
                        let mut want = vec![Complex::ZERO; full];
                        if let Some(&(string, negative)) = acting {
                            let (phase, image) = string.apply_basis(bits as u64);
                            let sign = if negative { -1.0 } else { 1.0 };
                            want[usize::try_from(image).unwrap() | rest] = phase.scale(sign);
                        } else {
                            want[bits | rest] = Complex::ONE;
                        }
                        assert!(
                            distance(&out, &want) < 1e-14,
                            "{count} terms on {qubits} qubits, index {index}, \
                             controlled {controlled}, on {on}"
                        );
                    }
                }
            }
        }
    }
}

// ── The block encoding ───────────────────────────────────────────────────

#[test]
fn the_block_encoding_holds_the_operator_over_lambda_in_its_corner() {
    let ctx = Ctx::new();
    for (seed, qubits, terms) in [
        (51, 1, 1),
        (52, 1, 3),
        (53, 2, 2),
        (54, 2, 5),
        (55, 2, 9),
        (56, 3, 4),
        (57, 3, 8),
        (58, 3, 11),
    ] {
        let mut rng = Rng::new(seed);
        let h = random_pauli_sum(&mut rng, qubits, terms);
        let lowered = block_encoding::run(&ctx, &h).unwrap();
        let encoding = LcuBlockEncoding::new(&h).unwrap();
        let lambda = encoding.normalisation();
        // λ against the definition, from the operator itself.
        assert!((lambda - h.one_norm()).abs() < 1e-14);
        let dim = 1usize << qubits;
        let (block, _) = body_block(&ctx, &lowered.circuit, dim);
        let want = operator_matrix(&h);
        let mut worst: f64 = 0.0;
        for row in 0..dim {
            for col in 0..dim {
                let scaled = block.get(row, col).scale(lambda);
                worst = worst.max((scaled - want.get(row, col)).abs());
            }
        }
        assert!(worst < 1e-10, "{terms} terms on {qubits} qubits: {worst}");
        // Scratch comes back clean whatever the selection register holds.
        let body = 1usize << lowered.layout.body();
        let (_, leak) = body_block(&ctx, &lowered.circuit, body);
        assert!(leak < 1e-13, "scratch left dirty: {leak}");
    }
}

#[test]
fn the_controlled_block_encoding_is_the_encoding_under_its_control() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(59);
    let h = random_pauli_sum(&mut rng, 2, 6);
    let encoding = LcuBlockEncoding::new(&h).unwrap();
    let body = 1usize << encoding.layout(false).body();
    let (plain, leak) = body_block(&ctx, &encoding.lower(&ctx, false).unwrap(), body);
    assert!(leak < 1e-13);
    let controlled = encoding.lower(&ctx, true).unwrap();
    let (block, leak) = body_block(&ctx, &controlled, 2 * body);
    assert!(leak < 1e-13);
    assert!(max_diff(&block, &controlled_matrix(&plain)) < 1e-13);
    // The adjoint node is the inverse: U†U = 1 on the body.
    let adjoint = Node::Adjoint(Box::new(Node::BlockEncoding(Box::new(encoding))));
    let (inverse, _) = body_block(&ctx, &adjoint.lower(&ctx).unwrap(), body);
    assert!(max_diff(&inverse, &dagger(&plain)) < 1e-13);
}

// ── The walk operator: the theorem of qubitization ───────────────────────

/// For every eigenpair `(E, |k⟩)` of `H`, with `|L⟩` the PREPARE state built
/// here from the coefficients of `H`:
///
/// - `⟨L,k| W |L,k⟩ = E/λ`;
/// - `(W - e^{∓iθ})|L,k⟩` is an eigenvector of `W` with eigenvalue `e^{±iθ}`,
///   `θ = arccos(E/λ)`;
/// - `⟨L,k| W^j |L,k⟩ = cos(jθ)`, the Chebyshev polynomial `T_j(E/λ)`.
fn assert_qubitization(ctx: &Ctx, h: &PauliSum, tolerance: f64) {
    let walk = QubitizationWalk::new(LcuBlockEncoding::new(h).unwrap());
    let layout = walk.layout(false);
    let circuit = walk.lower(ctx, false).unwrap();
    let qubits = h.qubits();
    let dim = 1usize << qubits;
    let full = 1usize << layout.qubits();
    let lambda = h.one_norm();
    let prepared: Vec<f64> = h
        .terms()
        .map(|(_, c)| (c.re.abs() / lambda).sqrt())
        .collect();
    let (energies, vectors) = eigen(ctx, h);
    let mut nontrivial = 0;
    for (k, energy) in energies.iter().enumerate() {
        let mut v = vec![Complex::ZERO; full];
        for (index, amplitude) in prepared.iter().enumerate() {
            for bits in 0..dim {
                v[bits | (index << qubits)] = vectors.get(bits, k).scale(*amplitude);
            }
        }
        let w = evolved(ctx, &circuit, v.clone());
        let cosine = energy / lambda;
        assert!(
            (inner(&v, &w) - Complex::real(cosine)).abs() < tolerance,
            "⟨W⟩ for E = {energy}"
        );
        let theta = cosine.clamp(-1.0, 1.0).acos();
        assert!((walk.eigenphase(*energy) - theta).abs() < 1e-12);
        for sign in [1.0, -1.0] {
            let phase = Complex::new(theta.cos(), sign * theta.sin());
            let u: Vec<Complex> = w
                .iter()
                .zip(&v)
                .map(|(w, v)| *w - phase.conj() * *v)
                .collect();
            let scaled: Vec<Complex> = u.iter().map(|x| phase * *x).collect();
            let image = evolved(ctx, &circuit, u.clone());
            assert!(
                distance(&image, &scaled) < tolerance,
                "eigenvector for E = {energy}, sign {sign}"
            );
            // ‖u‖² = 2 sin²θ: the eigenvector is not the zero vector unless
            // |E| = λ, where the two phases coincide.
            let norm = inner(&u, &u).re;
            assert!((norm - 2.0 * theta.sin().powi(2)).abs() < tolerance);
            if norm > 1e-3 {
                nontrivial += 1;
            }
        }
        let mut state = v.clone();
        for power in 1..=4 {
            state = evolved(ctx, &circuit, state);
            let want = (f64::from(power) * theta).cos();
            assert!(
                (inner(&v, &state) - Complex::real(want)).abs() < tolerance,
                "T_{power} for E = {energy}"
            );
        }
    }
    assert!(nontrivial > 0, "no eigenvalue strictly inside (-λ, λ)");
}

#[test]
fn the_walk_of_random_hamiltonians_has_the_qubitization_eigenphases() {
    let ctx = Ctx::new();
    for (seed, qubits, terms) in [(61, 1, 2), (62, 2, 3), (63, 2, 6), (64, 3, 5), (65, 3, 8)] {
        let mut rng = Rng::new(seed);
        let mut h = random_pauli_sum(&mut rng, qubits, terms);
        // An identity term, so the scalar offset is part of what is checked.
        h.add(PauliString::IDENTITY, Complex::real(rng.range(-0.5, 0.5)));
        assert_qubitization(&ctx, &h, 1e-12);
    }
}

/// Minimal-basis H2-like integrals over two spatial orbitals, eight-fold
/// symmetric: `h11, h22, (11|11), (22|22), (11|22), (12|12)`.
const H2: [f64; 6] = [-1.2528, -0.4756, 0.6746, 0.6975, 0.6636, 0.1813];

fn h2_hamiltonian() -> PauliSum {
    let [h11, h22, j11, j22, j12, k12] = H2;
    let mut one = Matrix::<f64>::zeros(2, 2);
    one.set(0, 0, h11);
    one.set(1, 1, h22);
    let mut two = vec![0.0; 16];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    two[at(0, 0, 0, 0)] = j11;
    two[at(1, 1, 1, 1)] = j22;
    two[at(0, 0, 1, 1)] = j12;
    two[at(1, 1, 0, 0)] = j12;
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        two[at(p, q, r, s)] = k12;
    }
    jordan_wigner::hamiltonian(&one, &two).unwrap()
}

/// The four-qubit Jordan–Wigner Hamiltonian of H2-sized integrals. Its ground
/// energy is first held to the closed form of the 2×2 configuration
/// interaction between the two closed-shell determinants, so the eigenvalues
/// the walk is checked against are themselves checked.
#[test]
fn the_walk_of_an_h2_sized_hamiltonian_has_the_qubitization_eigenphases() {
    let ctx = Ctx::new();
    let h = h2_hamiltonian();
    assert_eq!((h.qubits(), h.len()), (4, 15));
    let [h11, h22, j11, j22, _, k12] = H2;
    let (lower, upper) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    let closed_form = f64::midpoint(lower, upper) - ((upper - lower) / 2.0).hypot(k12);
    let (energies, _) = eigen(&ctx, &h);
    assert!((energies[0] - closed_form).abs() < 1e-12, "{}", energies[0]);
    assert_qubitization(&ctx, &h, 1e-11);

    let walk = QubitizationWalk::new(LcuBlockEncoding::new(&h).unwrap());
    let counts = walk.counts(false);
    let circuit = walk.lower(&ctx, false).unwrap();
    assert_eq!(counts.toffoli, circuit.count(|g| g.arity() == 3) as u64);
    assert_eq!(walk.encoding().select().selection(), 4);
}

#[test]
fn the_controlled_walk_its_powers_and_its_adjoint_are_those_of_the_walk() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(66);
    let h = random_pauli_sum(&mut rng, 2, 5);
    let walk = QubitizationWalk::new(LcuBlockEncoding::new(&h).unwrap());
    let body = 1usize << walk.layout(false).body();
    let (w, leak) = body_block(&ctx, &walk.lower(&ctx, false).unwrap(), body);
    assert!(leak < 1e-13);
    // Unitary on the body: the walk does not leave the clean-scratch subspace.
    let mut identity = Matrix::<Complex>::zeros(body, body);
    for i in 0..body {
        identity.set(i, i, Complex::ONE);
    }
    assert!(max_diff(&product(&dagger(&w), &w), &identity) < 1e-13);

    let (cw, leak) = body_block(&ctx, &walk.lower(&ctx, true).unwrap(), 2 * body);
    assert!(leak < 1e-13);
    assert!(max_diff(&cw, &controlled_matrix(&w)) < 1e-13);

    let node = Node::Walk(Box::new(walk));
    let cubed = Node::Power(Box::new(node.clone()), 3).lower(&ctx).unwrap();
    let (w3, _) = body_block(&ctx, &cubed, body);
    assert!(max_diff(&w3, &product(&w, &product(&w, &w))) < 1e-12);
    let adjoint = Node::Adjoint(Box::new(node.clone())).lower(&ctx).unwrap();
    let (wd, _) = body_block(&ctx, &adjoint, body);
    assert!(max_diff(&wd, &dagger(&w)) < 1e-13);
    let controlled = Node::Controlled(Box::new(node)).lower(&ctx).unwrap();
    let (again, _) = body_block(&ctx, &controlled, 2 * body);
    assert!(max_diff(&again, &cw) < 1e-15);
}

// ── Phase estimation ─────────────────────────────────────────────────────

/// The probability of each readout of the phase register, with the total
/// probability found on a dirty scratch register.
fn readout(layout: &qemicore_qir::Layout, state: &[Complex]) -> (Vec<f64>, f64) {
    let phase = layout.range(Role::Phase);
    let scratch = layout.range(Role::Scratch);
    let mut probabilities = vec![0.0; 1usize << phase.len()];
    let mut dirty = 0.0;
    for (index, amplitude) in state.iter().enumerate() {
        let value = (index >> phase.start) & ((1usize << phase.len()) - 1);
        probabilities[value] += amplitude.norm_sqr();
        if !scratch.is_empty() && index >> scratch.start != 0 {
            dirty += amplitude.norm_sqr();
        }
    }
    (probabilities, dirty)
}

/// `U = exp(-iθZ)` has `U|1⟩ = e^{iθ}|1⟩` and `U|0⟩ = e^{-iθ}|0⟩`. With
/// `θ = 2π·3/8` and three phase bits the register reads 3 on `|1⟩` and
/// `8 - 3 = 5` on `|0⟩`, with amplitude exactly one.
#[test]
fn phase_estimation_reads_the_bits_of_an_exact_eigenphase() {
    let ctx = Ctx::new();
    let angle = std::f64::consts::TAU * 3.0 / 8.0;
    let rotation = PauliRotation::new(1, PauliString::single(0, Pauli::Z), angle).unwrap();
    let options = qpe::Options {
        bits: 3,
        measure: false,
    };
    let lowered = qpe::run(&ctx, &Node::PauliRotation(rotation), options).unwrap();
    assert_eq!(lowered.layout.qubits(), 4);
    for (system, want) in [(1usize, 3usize), (0, 5)] {
        let out = evolved(&ctx, &lowered.circuit, basis_state(16, system));
        let index = system | (want << 1);
        assert!(
            (out[index] - Complex::ONE).abs() < 1e-13,
            "system {system}: {:?}",
            out[index]
        );
    }
}

/// Phase estimation over a product formula of commuting terms, where the
/// formula is the evolution exactly. With `u = 2π/16`, `H = u·Z_0 + 2u·Z_1 +
/// 4u·1` and time one, `|00⟩` has energy `7u` and reads `-7 mod 16 = 9`.
/// Without the identity term it would read `-3 mod 16 = 13`: the scalar
/// offset of the Hamiltonian is in the readout only because the controlled
/// formula carries its phase.
#[test]
fn phase_estimation_over_an_evolution_reads_the_energy_with_its_offset() {
    let ctx = Ctx::new();
    let unit = std::f64::consts::TAU / 16.0;
    let mut h = PauliSum::new(2).unwrap();
    h.add(PauliString::single(0, Pauli::Z), Complex::real(unit));
    h.add(PauliString::single(1, Pauli::Z), Complex::real(2.0 * unit));
    let options = qpe::Options {
        bits: 4,
        measure: false,
    };
    let estimate = |h: &PauliSum, system: usize| {
        let formula = ProductFormula::new(h, 1.0, TrotterOptions::default()).unwrap();
        let lowered = qpe::run(&ctx, &Node::ProductFormula(formula), options).unwrap();
        let full = 1usize << lowered.layout.qubits();
        let out = evolved(&ctx, &lowered.circuit, basis_state(full, system));
        let (probabilities, _) = readout(&lowered.layout, &out);
        let best = (0..16)
            .max_by(|a, b| probabilities[*a].total_cmp(&probabilities[*b]))
            .unwrap();
        assert!((probabilities[best] - 1.0).abs() < 1e-12);
        best
    };
    // Z|0⟩ = +|0⟩. Energies without the offset: 3u, u, -u, -3u.
    assert_eq!(estimate(&h, 0b00), 13);
    assert_eq!(estimate(&h, 0b01), 15);
    assert_eq!(estimate(&h, 0b10), 1);
    assert_eq!(estimate(&h, 0b11), 3);
    h.add(PauliString::IDENTITY, Complex::real(4.0 * unit));
    assert_eq!(estimate(&h, 0b00), 9);
    assert_eq!(estimate(&h, 0b01), 11);
    assert_eq!(estimate(&h, 0b10), 13);
    assert_eq!(estimate(&h, 0b11), 15);
}

/// `H = X + Z` has `λ = 2` and `E = ±√2`, so the walk's eigenphases are
/// `±π/4` for `+√2` and `±3π/4` for `-√2`. From `|L⟩|E⟩`, an equal mixture
/// of the two, three phase bits read 1 or 7 (3 or 5) with probability one
/// half each and nothing else.
#[test]
fn phase_estimation_over_the_walk_reads_the_arccosine_of_the_energy() {
    let ctx = Ctx::new();
    let mut h = PauliSum::new(1).unwrap();
    h.add(PauliString::single(0, Pauli::X), Complex::ONE);
    h.add(PauliString::single(0, Pauli::Z), Complex::ONE);
    let encoding = LcuBlockEncoding::new(&h).unwrap();
    let walk = Node::Walk(Box::new(QubitizationWalk::new(encoding)));
    let options = qpe::Options {
        bits: 3,
        measure: false,
    };
    let lowered = qpe::run(&ctx, &walk, options).unwrap();
    assert_eq!(lowered.counts.select, 7);
    assert_eq!(lowered.counts.prepare, 14);
    assert_eq!(lowered.counts.reflection, 7);
    assert_eq!(
        lowered.counts.toffoli,
        lowered.circuit.count(|g| g.arity() == 3) as u64
    );
    let full = 1usize << lowered.layout.qubits();
    let (energies, vectors) = eigen(&ctx, &h);
    assert!((energies[1] - 2.0_f64.sqrt()).abs() < 1e-13);
    let half = 0.5_f64.sqrt();
    for (k, expected) in [(1usize, [1usize, 7]), (0, [3, 5])] {
        // |L⟩ = (|0⟩ + |1⟩)/√2 on the selection qubit, qubit 1.
        let mut state = vec![Complex::ZERO; full];
        for bits in 0..2 {
            for index in 0..2 {
                state[bits | (index << 1)] = vectors.get(bits, k).scale(half);
            }
        }
        let out = evolved(&ctx, &lowered.circuit, state);
        let (probabilities, dirty) = readout(&lowered.layout, &out);
        assert!(dirty < 1e-24);
        for (value, probability) in probabilities.iter().enumerate() {
            let want = if expected.contains(&value) { 0.5 } else { 0.0 };
            assert!(
                (probability - want).abs() < 1e-12,
                "E = {}: P({value}) = {probability}",
                energies[k]
            );
        }
    }
}

// ── Nodes ────────────────────────────────────────────────────────────────

fn sample_nodes() -> Vec<Node> {
    let mut rng = Rng::new(71);
    let h = random_pauli_sum(&mut rng, 3, 7);
    let encoding = LcuBlockEncoding::new(&h).unwrap();
    let options = TrotterOptions { order: 2, steps: 2 };
    vec![
        Node::Gates(random_circuit(&mut rng, 3, 30)),
        Node::PauliRotation(PauliRotation::new(3, random_string(&mut rng, 3), 0.3).unwrap()),
        Node::ProductFormula(ProductFormula::new(&h, 0.2, options).unwrap()),
        Node::Prepare(Prepare::new(&random_amplitudes(&mut rng, 3, 0)).unwrap()),
        Node::Select(Select::new(3, random_terms(&mut rng, 3, 6)).unwrap()),
        Node::BlockEncoding(Box::new(encoding.clone())),
        Node::Walk(Box::new(QubitizationWalk::new(encoding))),
        Node::Fourier(Fourier::new(4, true).unwrap()),
        Node::MultiControlled(MultiControlled::new(4, Kind::X).unwrap()),
    ]
}

/// The structure a node reports without being lowered is the structure of
/// its lowering: register sizes, and the Toffoli count.
#[test]
fn reported_structure_agrees_with_the_lowered_circuit() {
    let ctx = Ctx::new();
    for node in sample_nodes() {
        let wrapped = [
            node.clone(),
            Node::Controlled(Box::new(node.clone())),
            Node::Power(Box::new(node.clone()), 3),
            Node::Adjoint(Box::new(Node::Controlled(Box::new(node.clone())))),
        ];
        for variant in wrapped {
            let lowered = variant.lowered(&ctx).unwrap();
            assert_eq!(lowered.layout.qubits(), lowered.circuit.qubits());
            assert_eq!(
                lowered.counts.toffoli,
                lowered.circuit.count(|g| g.arity() == 3) as u64,
                "{:?}",
                variant.meaning()
            );
        }
    }
}

/// A controlled node is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗U` on its body for every kind of
/// node, native route or gate-by-gate.
#[test]
fn every_controlled_node_is_its_node_under_the_control() {
    let ctx = Ctx::new();
    for node in sample_nodes() {
        let layout = node.layout().unwrap();
        let body = 1usize << layout.body();
        let (plain, leak) = body_block(&ctx, &node.lower(&ctx).unwrap(), body);
        assert!(leak < 1e-13);
        let controlled = Node::Controlled(Box::new(node.clone()));
        assert_eq!(controlled.layout().unwrap().control(), Some(layout.body()));
        let (block, leak) = body_block(&ctx, &controlled.lower(&ctx).unwrap(), 2 * body);
        assert!(leak < 1e-13, "{:?}", node.meaning());
        assert!(
            max_diff(&block, &controlled_matrix(&plain)) < 1e-12,
            "{:?}",
            node.meaning()
        );
    }
}

#[test]
fn a_node_states_what_it_means() {
    let mut rng = Rng::new(72);
    let h = random_pauli_sum(&mut rng, 2, 3);
    let encoding = LcuBlockEncoding::new(&h).unwrap();
    let node = Node::BlockEncoding(Box::new(encoding.clone()));
    let Meaning::BlockEncodes {
        operator,
        normalisation,
    } = node.meaning()
    else {
        panic!("a block encoding means a block encoding");
    };
    assert_eq!(operator, h);
    assert!((normalisation - h.one_norm()).abs() < 1e-14);
    let walk = Node::Walk(Box::new(QubitizationWalk::new(encoding)));
    let controlled = Node::Controlled(Box::new(walk));
    assert!(matches!(
        controlled.meaning(),
        Meaning::Controlled(inner) if matches!(*inner, Meaning::Walk { .. })
    ));
}

#[test]
fn nodes_that_cannot_be_lowered_are_refused() {
    use qemicore_common::QError;
    let ctx = Ctx::new();
    let rotation =
        Node::PauliRotation(PauliRotation::new(1, PauliString::single(0, Pauli::X), 0.1).unwrap());
    let twice = Node::Controlled(Box::new(Node::Controlled(Box::new(rotation.clone()))));
    assert!(matches!(twice.layout(), Err(QError::Unsupported { .. })));
    assert!(matches!(twice.counts(), Err(QError::Unsupported { .. })));
    assert!(matches!(twice.lower(&ctx), Err(QError::Unsupported { .. })));

    let mut measured = qemicore_qir::Circuit::new(1, 1).unwrap();
    measured.gate(Gate::H, &[0]).unwrap();
    measured.measure(0, 0).unwrap();
    let gates = Node::Gates(measured);
    assert!(gates.lower(&ctx).is_ok());
    let inverse = Node::Adjoint(Box::new(gates.clone()));
    assert!(matches!(
        inverse.lower(&ctx),
        Err(QError::Unsupported { .. })
    ));
    let controlled = Node::Controlled(Box::new(gates));
    assert!(matches!(
        controlled.lower(&ctx),
        Err(QError::Unsupported { .. })
    ));

    let many = Node::Power(Box::new(rotation), u32::MAX);
    assert_eq!(many.counts().unwrap().pauli_rotation, u64::from(u32::MAX));
    assert!(matches!(many.lower(&ctx), Err(QError::Unsupported { .. })));
}
