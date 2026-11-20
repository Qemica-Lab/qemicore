//! Bosonic resource counts against explicit constructions.
//!
//! The module under test expands products of per-mode Pauli sums. The
//! references here go the other way: the Hamiltonian is assembled as a dense
//! matrix by Kronecker products of ladder matrices, embedded in the qubit
//! register by the encoding's *definition* (binary code words, or `σ⁺σ⁻`
//! operators on one-hot qubits), and decomposed by the trace formula over all
//! `4ⁿ` Pauli strings, each built from explicit 2×2 matrices.

mod anharmonic_support;

use anharmonic_support::{
    Term, add_scaled, eigenvalues, exact_power, field_terms, kron, mul, product_hamiltonian,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::anharmonic::bosonic_resource::{
    self, Basis, Encoded, Encoding, MAX_QUBITS, PauliTerm, Settings,
};
use qemicore_opt::anharmonic::force_field::QuarticForceField;
use qemicore_opt::anharmonic::vci;
use qemicore_opt::anharmonic::watson::{self, Hamiltonian};
use qemicore_tensor::dense::Matrix;

fn two_by_two(entries: [[f64; 2]; 2]) -> Matrix<f64> {
    let mut m = Matrix::zeros(2, 2);
    for (i, row) in entries.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            m.set(i, j, *value);
        }
    }
    m
}

/// The real matrix of a Hermitian Pauli string with an even number of `Y`s,
/// qubit `k` being bit `k` of the basis-state index: a Kronecker product of
/// `I`, `X`, `Z` and the real `iY = [[0, 1], [−1, 0]]`, times `(−1)^{n_Y/2}`
/// because `Y = −i·(iY)`.
fn pauli_matrix(x: u128, z: u128, qubits: usize) -> Matrix<f64> {
    let mut out = Matrix::identity(1);
    let mut ys = 0;
    for k in (0..qubits).rev() {
        let (has_x, has_z) = ((x >> k) & 1 == 1, (z >> k) & 1 == 1);
        let factor = match (has_x, has_z) {
            (false, false) => two_by_two([[1.0, 0.0], [0.0, 1.0]]),
            (true, false) => two_by_two([[0.0, 1.0], [1.0, 0.0]]),
            (false, true) => two_by_two([[1.0, 0.0], [0.0, -1.0]]),
            (true, true) => {
                ys += 1;
                two_by_two([[0.0, 1.0], [-1.0, 0.0]])
            }
        };
        out = kron(&out, &factor);
    }
    assert_eq!(ys % 2, 0, "a real symmetric operator has no odd-Y strings");
    if ys % 4 == 2 {
        let size = out.rows();
        out = add_scaled(&Matrix::zeros(size, size), -1.0, &out);
    }
    out
}

/// The encoded operator as a dense matrix on the whole register.
///
/// A Pauli string has one non-zero element per column, the product of its
/// 2×2 factors' elements — the same real matrices as [`pauli_matrix`], used
/// entry by entry instead of through a Kronecker product so that an
/// eight-qubit operator stays a unit test.
fn dense(encoded: &Encoded) -> Matrix<f64> {
    let size = 1_usize << encoded.qubits;
    let mut out = Matrix::zeros(size, size);
    for n in 0..size {
        out.set(n, n, encoded.identity_coefficient.unwrap());
    }
    for PauliTerm { x, z, coefficient } in encoded.operator.as_ref().unwrap() {
        let ys = (x & z).count_ones();
        assert_eq!(ys % 2, 0, "a real symmetric operator has no odd-Y strings");
        let sign = if ys % 4 == 2 { -1.0 } else { 1.0 };
        for column in 0..size {
            let row = column ^ usize::try_from(*x).unwrap();
            let mut value = sign * coefficient;
            for k in 0..encoded.qubits {
                let (r, c) = ((row >> k) & 1, (column >> k) & 1);
                value *= match ((x >> k) & 1 == 1, (z >> k) & 1 == 1) {
                    (_, false) => 1.0,
                    // Z = diag(1, −1).
                    (false, true) => [1.0, -1.0][c],
                    // iY = [[0, 1], [−1, 0]]: row 0 ← column 1 is +1.
                    (true, true) => [1.0, -1.0][r],
                };
            }
            out.set(row, column, out.get(row, column) + value);
        }
    }
    out
}

/// `(non-identity strings, λ, identity coefficient)` of a real symmetric
/// matrix on `qubits` qubits, by `c_P = Tr(P·H)/2ⁿ` over every string.
fn brute_force(matrix: &Matrix<f64>, qubits: usize) -> (usize, f64, f64) {
    let size = 1_usize << qubits;
    let (mut count, mut norm, mut identity) = (0, 0.0, 0.0);
    for x in 0..size {
        for z in 0..size {
            if (x & z).count_ones() % 2 == 1 {
                continue;
            }
            let pauli = pauli_matrix(x as u128, z as u128, qubits);
            let mut trace = 0.0;
            for i in 0..size {
                for j in 0..size {
                    trace += pauli.get(i, j) * matrix.get(j, i);
                }
            }
            let coefficient = trace / size as f64;
            if x == 0 && z == 0 {
                identity = coefficient;
            } else if coefficient.abs() > 1e-9 {
                count += 1;
                norm += coefficient.abs();
            }
        }
    }
    (count, norm, identity)
}

/// Binary embedding by definition: level `n_m` of mode `m` is written in the
/// mode's own bits, mode 0 lowest.
fn binary_reference(harmonic: &[f64], terms: &[Term], levels: &[usize]) -> (Matrix<f64>, usize) {
    let bits: Vec<usize> = levels
        .iter()
        .map(|d| {
            (0..usize::BITS as usize)
                .find(|b| (1_usize << b) >= *d)
                .unwrap()
        })
        .collect();
    let qubits: usize = bits.iter().sum();
    let product = product_hamiltonian(harmonic, terms, levels);
    // Product-basis index (mode 0 most significant) → register index.
    let dimension: usize = levels.iter().product();
    let register = |mut index: usize| {
        let mut code = 0;
        let mut offsets: Vec<usize> = Vec::new();
        let mut offset = 0;
        for b in &bits {
            offsets.push(offset);
            offset += b;
        }
        for mode in (0..levels.len()).rev() {
            code |= (index % levels[mode]) << offsets[mode];
            index /= levels[mode];
        }
        code
    };
    let mut out = Matrix::zeros(1 << qubits, 1 << qubits);
    for i in 0..dimension {
        for j in 0..dimension {
            out.set(register(i), register(j), product.get(i, j));
        }
    }
    (out, qubits)
}

/// One-hot embedding by definition: `|a⟩⟨b| → σ⁺_a σ⁻_b` on the mode's
/// qubits, with `σ⁺ = [[0, 0], [1, 0]]`, and a product over modes is the
/// Kronecker product of its factors.
fn unary_reference(harmonic: &[f64], terms: &[Term], levels: &[usize]) -> (Matrix<f64>, usize) {
    let raise = two_by_two([[0.0, 0.0], [1.0, 0.0]]);
    let lower = two_by_two([[0.0, 1.0], [0.0, 0.0]]);
    let one = two_by_two([[1.0, 0.0], [0.0, 1.0]]);
    let on_qubit = |operator: &Matrix<f64>, qubit: usize, d: usize| {
        let mut out = Matrix::identity(1);
        for k in (0..d).rev() {
            out = kron(&out, if k == qubit { operator } else { &one });
        }
        out
    };
    let encode = |matrix: &Matrix<f64>| {
        let d = matrix.rows();
        let mut out = Matrix::zeros(1 << d, 1 << d);
        for a in 0..d {
            for b in 0..d {
                let transfer = mul(&on_qubit(&raise, a, d), &on_qubit(&lower, b, d));
                out = add_scaled(&out, matrix.get(a, b), &transfer);
            }
        }
        out
    };
    let qubits: usize = levels.iter().sum();
    // Mode 0 on the lowest qubits: it is the last Kronecker factor.
    let embed = |factors: &[(usize, Matrix<f64>)]| {
        let mut out = Matrix::identity(1);
        for mode in (0..levels.len()).rev() {
            let factor = factors
                .iter()
                .find(|(m, _)| *m == mode)
                .map_or_else(|| Matrix::identity(1 << levels[mode]), |(_, f)| f.clone());
            out = kron(&out, &factor);
        }
        out
    };
    let mut h = Matrix::zeros(1 << qubits, 1 << qubits);
    for (mode, w) in harmonic.iter().enumerate() {
        let mut number = Matrix::zeros(levels[mode], levels[mode]);
        for n in 0..levels[mode] {
            number.set(n, n, w * (n as f64 + 0.5));
        }
        h = add_scaled(&h, 1.0, &embed(&[(mode, encode(&number))]));
    }
    for term in terms {
        let factors: Vec<_> = term
            .powers
            .iter()
            .map(|(mode, power)| (*mode, encode(&exact_power(levels[*mode], *power))))
            .collect();
        h = add_scaled(&h, term.coefficient, &embed(&factors));
    }
    (h, qubits)
}

fn field(modes: usize) -> QuarticForceField {
    let all_cubic = [
        ([0, 0, 0], -70.0),
        ([1, 1, 1], 95.0),
        ([2, 2, 2], -310.0),
        ([0, 0, 1], 42.0),
        ([0, 1, 1], 28.0),
        ([0, 0, 2], -55.0),
        ([1, 2, 2], 49.0),
        ([0, 1, 2], 33.0),
    ];
    let all_quartic = [
        ([0, 0, 0, 0], 9.0),
        ([1, 1, 1, 1], 14.0),
        ([2, 2, 2, 2], 46.0),
        ([0, 0, 1, 1], -5.0),
        ([0, 0, 0, 1], 3.0),
        ([1, 1, 2, 2], -11.0),
        ([0, 0, 1, 2], 6.0),
    ];
    let harmonic = [820.0, 1310.0, 2950.0];
    let cubic: Vec<_> = all_cubic
        .into_iter()
        .filter(|(i, _)| i.iter().all(|m| *m < modes))
        .collect();
    let quartic: Vec<_> = all_quartic
        .into_iter()
        .filter(|(i, _)| i.iter().all(|m| *m < modes))
        .collect();
    QuarticForceField::new(&harmonic[..modes], &cubic, &quartic).unwrap()
}

fn estimate(h: &Hamiltonian) -> bosonic_resource::Estimate {
    bosonic_resource::run(&Ctx::new(), h, &Settings::default()).unwrap()
}

#[test]
fn qubit_counts_are_modes_times_levels_and_modes_times_log_levels() {
    for (modes, levels, unary, binary) in [
        (1, 2, 2, 1),
        (2, 4, 8, 4),
        (3, 2, 6, 3),
        (3, 8, 24, 9),
        (3, 5, 15, 9),
    ] {
        let h = watson::from_force_field(&field(modes), &vec![levels; modes]).unwrap();
        let result = estimate(&h);
        assert_eq!(result.unary.qubits, unary, "M·d");
        assert_eq!(result.binary.qubits, binary, "M·⌈log₂ d⌉");
        assert_eq!(result.modes, modes);
        assert_eq!(result.levels, vec![levels; modes]);
    }
    // Per-mode truncations add.
    let h = watson::from_force_field(&field(3), &[2, 5, 16]).unwrap();
    let result = estimate(&h);
    assert_eq!((result.unary.qubits, result.binary.qubits), (23, 8));
    assert_eq!(result.unary.encoding, Encoding::Unary);
    assert_eq!(result.binary.encoding, Encoding::Binary);
}

#[test]
fn harmonic_modes_have_the_counts_one_can_write_down() {
    let w = 1000.0;
    // d = 2, binary: ω(n + ½) = ω − (ω/2)Z. One rotation, λ = ω/2.
    let h = Hamiltonian::new(&[w], vec![], &[2], &[]).unwrap();
    let result = estimate(&h);
    assert_eq!(result.binary.pauli_terms, 1);
    assert!((result.binary.one_norm - 0.5 * w).abs() < 1e-9);
    assert!((result.binary.identity_coefficient.unwrap() - w).abs() < 1e-9);
    // d = 2, unary: ω[¼(1 − Z₀) + ¾(1 − Z₁)]. Two rotations, λ = ω.
    assert_eq!(result.unary.pauli_terms, 2);
    assert!((result.unary.one_norm - w).abs() < 1e-9);
    assert!((result.unary.identity_coefficient.unwrap() - w).abs() < 1e-9);
    // d = 4, binary: n = (3 − Z₀ − 2Z₁)/2, so ω(n + ½) = ω(2 − Z₀/2 − Z₁).
    let h = Hamiltonian::new(&[w], vec![], &[4], &[]).unwrap();
    let result = estimate(&h);
    assert_eq!(result.binary.pauli_terms, 2);
    assert!((result.binary.one_norm - 1.5 * w).abs() < 1e-9);
    assert!((result.binary.identity_coefficient.unwrap() - 2.0 * w).abs() < 1e-9);
    assert_eq!(
        result.binary.rotations_per_trotter_step,
        result.binary.pauli_terms
    );
    assert_eq!(result.product_terms, 1);
    assert_eq!(result.coupling_terms, [0; 5]);
}

#[test]
fn small_cases_match_an_exhaustive_pauli_decomposition_of_the_explicit_matrix() {
    for (modes, levels) in [
        (1, vec![2]),
        (1, vec![4]),
        (2, vec![2, 2]),
        (3, vec![2, 2, 2]),
        (2, vec![4, 2]),
        (2, vec![4, 4]),
    ] {
        let field = field(modes);
        let terms = field_terms(&field);
        let h = watson::from_force_field(&field, &levels).unwrap();
        let result = estimate(&h);
        let references = [
            (
                &result.binary,
                binary_reference(field.harmonic(), &terms, &levels),
            ),
            (
                &result.unary,
                unary_reference(field.harmonic(), &terms, &levels),
            ),
        ];
        for (encoded, (matrix, qubits)) in references {
            if qubits > 6 {
                // 4⁸ strings on a 256-dimensional register is not a unit test.
                continue;
            }
            assert_eq!(encoded.qubits, qubits);
            assert_eq!(encoded.basis, Basis::Constructed);
            let (count, norm, identity) = brute_force(&matrix, qubits);
            assert_eq!(
                encoded.pauli_terms, count,
                "{levels:?} {:?}",
                encoded.encoding
            );
            assert_eq!(encoded.rotations_per_trotter_step, count);
            assert!((encoded.one_norm - norm).abs() < 1e-8 * norm, "{levels:?}");
            assert!((encoded.identity_coefficient.unwrap() - identity).abs() < 1e-8);
            assert_eq!(encoded.operator.as_ref().unwrap().len(), count);
            // The strings rebuild the matrix, element by element.
            let rebuilt = dense(encoded);
            for i in 0..matrix.rows() {
                for j in 0..matrix.cols() {
                    assert!((rebuilt.get(i, j) - matrix.get(i, j)).abs() < 1e-8);
                }
            }
        }
        assert_eq!(result.product_terms, modes + h.terms().len());
        assert_eq!(result.coupling_terms.iter().sum::<usize>(), h.terms().len());
    }
}

#[test]
fn the_binary_encoded_hamiltonian_has_the_vci_spectrum_of_the_same_truncation() {
    for (modes, levels) in [(1, vec![8]), (2, vec![4, 4]), (3, vec![2, 4, 2])] {
        let field = field(modes);
        let h = watson::from_force_field(&field, &levels).unwrap();
        let result = estimate(&h);
        let encoded = eigenvalues(&dense(&result.binary));
        let dimension: usize = levels.iter().product();
        assert_eq!(
            encoded.len(),
            dimension,
            "powers of two leave no unused code words"
        );
        let settings = vci::Settings {
            max_total_quanta: levels.iter().map(|d| d - 1).sum(),
            states: dimension,
            convergence_levels: 1,
            ..vci::Settings::default()
        };
        let variational = vci::run(&Ctx::new(), &h, None, &settings).unwrap();
        assert_eq!(variational.configurations, dimension);
        for (state, value) in variational.states.iter().zip(&encoded) {
            assert!((state.energy - value).abs() < 1e-7, "{levels:?}");
        }
    }
}

#[test]
fn the_unary_encoded_hamiltonian_has_the_vci_spectrum_on_the_one_hot_states() {
    let levels = [4, 4];
    let field = field(2);
    let h = watson::from_force_field(&field, &levels).unwrap();
    let result = estimate(&h);
    assert_eq!(result.unary.qubits, 8);
    let full = dense(&result.unary);
    // One qubit set in each mode's block of four.
    let codes: Vec<usize> = (0..4)
        .flat_map(|a| (0..4).map(move |b| (1 << a) | (1 << (4 + b))))
        .collect();
    let mut block = Matrix::zeros(16, 16);
    for (i, s) in codes.iter().enumerate() {
        for (j, t) in codes.iter().enumerate() {
            block.set(i, j, full.get(*s, *t));
        }
        // The physical space is closed: nothing leaks out of it.
        for other in 0..full.rows() {
            if !codes.contains(&other) {
                assert!(full.get(other, *s).abs() < 1e-9);
            }
        }
    }
    let encoded = eigenvalues(&block);
    let reference = eigenvalues(&product_hamiltonian(
        field.harmonic(),
        &field_terms(&field),
        &levels,
    ));
    for (a, b) in encoded.iter().zip(&reference) {
        assert!((a - b).abs() < 1e-7);
    }
}

#[test]
fn unused_binary_code_words_are_decoupled_zero_energy_states() {
    // Three levels in two qubits: code word 3 is not a level.
    let field = field(1);
    let h = watson::from_force_field(&field, &[3]).unwrap();
    let result = estimate(&h);
    assert_eq!(result.binary.qubits, 2);
    let matrix = dense(&result.binary);
    for other in 0..4 {
        assert!(matrix.get(3, other).abs() < 1e-9 && matrix.get(other, 3).abs() < 1e-9);
    }
    let physical = product_hamiltonian(field.harmonic(), &field_terms(&field), &[3]);
    for i in 0..3 {
        for j in 0..3 {
            assert!((matrix.get(i, j) - physical.get(i, j)).abs() < 1e-9);
        }
    }
}

#[test]
fn above_the_ceiling_the_figures_are_upper_bounds_and_say_so() {
    let h = watson::from_force_field(&field(3), &[4, 4, 4]).unwrap();
    let exact = estimate(&h);
    let capped = bosonic_resource::run(
        &Ctx::new(),
        &h,
        &Settings {
            max_pauli_terms: 5,
            ..Settings::default()
        },
    )
    .unwrap();
    for (bound, counted) in [
        (&capped.unary, &exact.unary),
        (&capped.binary, &exact.binary),
    ] {
        assert_eq!(counted.basis, Basis::Constructed);
        assert_eq!(bound.basis, Basis::UpperBound);
        assert!(bound.operator.is_none());
        assert!(bound.identity_coefficient.is_none() && bound.cancelled_terms.is_none());
        assert_eq!(
            bound.qubits, counted.qubits,
            "the qubit count is a definition either way"
        );
        assert!(
            bound.pauli_terms > counted.pauli_terms,
            "merging only lowers the count"
        );
        assert!(bound.one_norm >= counted.one_norm);
        assert_eq!(bound.rotations_per_trotter_step, bound.pauli_terms);
    }
    // A register wider than the string representation is never constructed,
    // however few strings it would hold: three harmonic modes of 48 levels
    // are 147 one-hot strings on 144 qubits.
    let wide = Hamiltonian::new(&[500.0, 900.0, 1400.0], vec![], &[48, 48, 48], &[]).unwrap();
    let result = estimate(&wide);
    assert_eq!(result.unary.qubits, 144);
    assert!(result.unary.qubits > MAX_QUBITS);
    assert_eq!(result.unary.basis, Basis::UpperBound);
    assert_eq!(result.unary.pauli_terms, 3 * 49);
    assert_eq!(result.binary.qubits, 18);
    assert_eq!(result.binary.basis, Basis::Constructed);
}

#[test]
fn construction_is_admitted_against_the_memory_budget_and_cancellable() {
    let h = watson::from_force_field(&field(3), &[10, 10, 10]).unwrap();
    // The pre-merge expansion size is what the bound path reports.
    let capped = bosonic_resource::run(
        &Ctx::new(),
        &h,
        &Settings {
            max_pauli_terms: 1,
            ..Settings::default()
        },
    )
    .unwrap();
    // Each encoding is admitted separately, unary first.
    let unary_bytes = 96 * capped.unary.pauli_terms as u64;
    let binary_bytes = 96 * capped.binary.pauli_terms as u64;
    assert!(unary_bytes > 1 << 20, "{unary_bytes}");
    let short = Ctx::new().with_memory_limit(unary_bytes - 1);
    assert!(matches!(
        bosonic_resource::run(&short, &h, &Settings::default()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let enough = Ctx::new().with_memory_limit(unary_bytes.max(binary_bytes));
    let result = bosonic_resource::run(&enough, &h, &Settings::default()).unwrap();
    assert_eq!(result.unary.basis, Basis::Constructed);
    assert_eq!(result.binary.basis, Basis::Constructed);
    assert_eq!(enough.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        bosonic_resource::run(&cancelled, &h, &Settings::default()),
        Err(QError::Cancelled { .. })
    ));
}
