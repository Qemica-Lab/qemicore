//! Operator text: each dialect against matrices and closed forms worked
//! outside the reader, the round trips, and the refusals.

mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::operator_text::{
    Dialect, FermionOperator, FermionTerm, Ladder, MAX_LADDER_PRODUCT, export, jordan_wigner_map,
    read_fermion, run, write_fermion,
};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, jordan_wigner};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

fn read(text: &str, dialect: Dialect, qubits: usize) -> PauliSum {
    run(&Ctx::new(), text, dialect, qubits).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn refusal(text: &str, dialect: Dialect, qubits: usize) -> String {
    match run(&Ctx::new(), text, dialect, qubits).expect_err(text) {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

type Small = [[Complex; 2]; 2];

fn single(letter: char) -> Small {
    let (o, l, i) = (Complex::ZERO, Complex::ONE, Complex::I);
    match letter {
        'I' => [[l, o], [o, l]],
        'X' => [[o, l], [l, o]],
        'Y' => [[o, Complex::new(0.0, -1.0)], [i, o]],
        'Z' => [[l, o], [o, Complex::real(-1.0)]],
        other => panic!("{other}"),
    }
}

/// The Kronecker product of the letters, leftmost factor most significant —
/// the textbook matrix of a tensor product written left to right.
fn kronecker(letters: &str) -> Vec<Vec<Complex>> {
    let mut matrix = vec![vec![Complex::ONE]];
    for letter in letters.chars() {
        let factor = single(letter);
        let size = matrix.len();
        let mut next = vec![vec![Complex::ZERO; 2 * size]; 2 * size];
        for (r, row) in matrix.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                for a in 0..2 {
                    for b in 0..2 {
                        next[2 * r + a][2 * c + b] = *value * factor[a][b];
                    }
                }
            }
        }
        matrix = next;
    }
    matrix
}

/// The matrix of a Pauli sum, a column at a time through `apply`.
fn matrix_of(sum: &PauliSum) -> Vec<Vec<Complex>> {
    let dim = 1usize << sum.qubits();
    let mut matrix = vec![vec![Complex::ZERO; dim]; dim];
    for col in 0..dim {
        let mut basis = vec![Complex::ZERO; dim];
        basis[col] = Complex::ONE;
        for (row, value) in sum.apply(&basis).unwrap().into_iter().enumerate() {
            matrix[row][col] = value;
        }
    }
    matrix
}

fn assert_matrices_equal(a: &[Vec<Complex>], b: &[Vec<Complex>], scale: Complex) {
    assert_eq!(a.len(), b.len());
    for (ra, rb) in a.iter().zip(b) {
        for (x, y) in ra.iter().zip(rb) {
            assert!((*x - *y * scale).abs() < 1e-15);
        }
    }
}

#[test]
fn a_qiskit_label_is_the_kronecker_product_it_spells() {
    // Qiskit's convention: the matrix of the label "XIZY" is X (x) I (x) Z (x) Y.
    // Read here, that must put Y on qubit 0 and X on qubit 3.
    for label in ["XIZY", "IIIZ", "ZIII", "YXIZ", "XY", "Z"] {
        let scale = Complex::new(0.5, -0.25);
        let text = format!("(0.5-0.25j) * {label}\n");
        let sum = read(&text, Dialect::QiskitLabels, label.len());
        assert_matrices_equal(&matrix_of(&sum), &kronecker(label), scale);
    }
    let sum = read("1.0 * XIZY", Dialect::QiskitLabels, 4);
    let (string, _) = sum.terms().next().unwrap();
    let per_qubit: Vec<Pauli> = (0..4).map(|q| string.at(q)).collect();
    assert_eq!(per_qubit, [Pauli::Y, Pauli::Z, Pauli::I, Pauli::X]);
}

#[test]
fn an_openfermion_term_acts_on_the_qubits_it_names() {
    // `X0 Z2` on three qubits, least significant first, is Z (x) I (x) X as a
    // left-to-right Kronecker product.
    let sum = read("2.0 [X0 Z2]", Dialect::OpenFermionQubit, 3);
    assert_matrices_equal(&matrix_of(&sum), &kronecker("ZIX"), Complex::real(2.0));
    let sum = read("(0+1j) [Y1]", Dialect::OpenFermionQubit, 2);
    assert_matrices_equal(&matrix_of(&sum), &kronecker("YI"), Complex::I);
    let sum = read("-0.75 []", Dialect::OpenFermionQubit, 2);
    assert_matrices_equal(&matrix_of(&sum), &kronecker("II"), Complex::real(-0.75));
}

#[test]
fn both_qubit_dialects_describe_one_operator() {
    let bracket = "0.5 [X0 Y1 Z3] +\n-1.25 [] +\n(0.1+0.2j) [Z2]\n";
    let labels = "0.5 * ZIYX\n- 1.25 * IIII\n+ (0.1+0.2j) * IZII\n";
    let a = read(bracket, Dialect::OpenFermionQubit, 4);
    let b = read(labels, Dialect::QiskitLabels, 4);
    assert_eq!(a, b);
    assert_eq!(a.len(), 3);
    // A real coefficient negated by a separate sign stays real.
    assert_eq!(
        b.coefficient(&PauliString::IDENTITY).im.to_bits(),
        0.0_f64.to_bits()
    );
}

fn random_sum(rng: &mut Rng, qubits: usize, terms: usize) -> PauliSum {
    let mut sum = PauliSum::new(qubits).unwrap();
    let mask = if qubits == 64 {
        u64::MAX
    } else {
        (1u64 << qubits) - 1
    };
    for _ in 0..terms {
        let string = PauliString {
            x: rng.next_u64() & mask,
            z: rng.next_u64() & mask,
        };
        let c = match rng.below(3) {
            0 => Complex::real(rng.finite()),
            1 => Complex::new(rng.unit(), rng.unit()),
            _ => Complex::new(rng.finite(), rng.finite()),
        };
        if sum.coefficient(&string) == Complex::ZERO {
            sum.add(string, c);
        }
    }
    sum
}

fn assert_identical(a: &PauliSum, b: &PauliSum) {
    assert_eq!(a, b);
    for ((s, x), (t, y)) in a.terms().zip(b.terms()) {
        assert_eq!(s, t);
        assert_eq!(x.re.to_bits(), y.re.to_bits());
        assert_eq!(x.im.to_bits(), y.im.to_bits());
    }
}

#[test]
fn export_then_import_is_the_identity_in_both_qubit_dialects() {
    let mut rng = Rng::new(0x09e7);
    for round in 0..120 {
        let qubits = [1, 2, 5, 17, 63, 64][round % 6];
        let terms = rng.below(30);
        let sum = random_sum(&mut rng, qubits, terms);
        for dialect in [Dialect::OpenFermionQubit, Dialect::QiskitLabels] {
            let text = export(&sum, dialect).unwrap();
            let back = read(&text, dialect, qubits);
            assert_identical(&back, &sum);
            assert_eq!(export(&back, dialect).unwrap(), text);
        }
    }
    // The zero operator has a spelling in each dialect.
    let zero = PauliSum::new(3).unwrap();
    assert_eq!(export(&zero, Dialect::OpenFermionQubit).unwrap(), "0\n");
    assert_eq!(export(&zero, Dialect::QiskitLabels).unwrap(), "");
    assert_identical(&read("0\n", Dialect::OpenFermionQubit, 3), &zero);
    assert_identical(&read("", Dialect::QiskitLabels, 3), &zero);
}

#[test]
fn the_exported_text_is_the_documented_form() {
    let mut sum = PauliSum::new(4).unwrap();
    sum.add(PauliString::IDENTITY, Complex::real(-1.5));
    sum.add(
        PauliString {
            x: 0b0011,
            z: 0b1010,
        },
        Complex::new(0.5, 0.25),
    );
    // x = 0011, z = 1010: X on qubit 0, Y on qubit 1, Z on qubit 3.
    assert_eq!(
        export(&sum, Dialect::OpenFermionQubit).unwrap(),
        "-1.5 [] +\n(0.5+0.25j) [X0 Y1 Z3]\n"
    );
    assert_eq!(
        export(&sum, Dialect::QiskitLabels).unwrap(),
        "-1.5 * IIII\n(0.5+0.25j) * ZIYX\n"
    );
}

fn close(a: Complex, re: f64, im: f64) -> bool {
    (a - Complex::new(re, im)).abs() < 1e-15
}

#[test]
fn ladder_text_maps_to_the_closed_forms_of_jordan_wigner() {
    let fermion = Dialect::OpenFermionFermion;
    // The anticommutator {a_0, a†_0} = 1.
    let one = read("1.0 [0^ 0] +\n1.0 [0 0^]", fermion, 2);
    assert!(close(one.coefficient(&PauliString::IDENTITY), 1.0, 0.0));
    assert!(
        one.terms()
            .filter(|(s, _)| **s != PauliString::IDENTITY)
            .all(|(_, c)| c.abs() < 1e-15)
    );

    // The number operator n_1 = (1 - Z_1) / 2.
    let number = read("1.0 [1^ 1]", fermion, 2);
    assert!(close(number.coefficient(&PauliString::IDENTITY), 0.5, 0.0));
    assert!(close(
        number.coefficient(&PauliString::single(1, Pauli::Z)),
        -0.5,
        0.0
    ));
    assert_eq!(number.terms().filter(|(_, c)| c.abs() > 1e-15).count(), 2);

    // Hopping between neighbours: a†_1 a_0 + a†_0 a_1 = (X0 X1 + Y0 Y1) / 2.
    let hop = read("1.0 [1^ 0] +\n1.0 [0^ 1]", fermion, 2);
    let xx = PauliString { x: 0b11, z: 0 };
    let yy = PauliString { x: 0b11, z: 0b11 };
    assert!(close(hop.coefficient(&xx), 0.5, 0.0));
    assert!(close(hop.coefficient(&yy), 0.5, 0.0));
    assert_eq!(hop.terms().filter(|(_, c)| c.abs() > 1e-15).count(), 2);

    // Across a gap the parity string appears: a†_2 a_0 + h.c. = (X0 Z1 X2 + Y0 Z1 Y2) / 2.
    let far = read("1.0 [2^ 0] +\n1.0 [0^ 2]", fermion, 3);
    let xzx = PauliString { x: 0b101, z: 0b010 };
    let yzy = PauliString { x: 0b101, z: 0b111 };
    assert!(close(far.coefficient(&xzx), 0.5, 0.0));
    assert!(close(far.coefficient(&yzy), 0.5, 0.0));

    // Order matters and is kept: a_0 a†_0 = 1 - n_0, not n_0.
    let hole = read("1.0 [0 0^]", fermion, 1);
    assert!(close(
        hole.coefficient(&PauliString::single(0, Pauli::Z)),
        0.5,
        0.0
    ));
    // The empty product is the identity.
    let scalar = read("(2-3j) []", fermion, 2);
    assert!(close(scalar.coefficient(&PauliString::IDENTITY), 2.0, -3.0));
}

/// The electronic Hamiltonian as ladder text, spin orbital `2p + σ`.
fn hamiltonian_text(n: usize, h: &Matrix<f64>, eri: &[f64]) -> String {
    let mut terms = Vec::new();
    for p in 0..n {
        for q in 0..n {
            if h.get(p, q) != 0.0 {
                for spin in 0..2 {
                    terms.push(format!(
                        "{:?} [{}^ {}]",
                        h.get(p, q),
                        2 * p + spin,
                        2 * q + spin
                    ));
                }
            }
        }
    }
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let v = eri[((p * n + q) * n + r) * n + s];
                    if v == 0.0 {
                        continue;
                    }
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            terms.push(format!(
                                "{:?} [{}^ {}^ {} {}]",
                                0.5 * v,
                                2 * p + sigma,
                                2 * r + tau,
                                2 * s + tau,
                                2 * q + sigma
                            ));
                        }
                    }
                }
            }
        }
    }
    terms.join(" +\n")
}

fn symmetric_integrals(rng: &mut Rng, n: usize) -> (Matrix<f64>, Vec<f64>) {
    let mut h = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let v = rng.unit();
            h.set(p, q, v);
            h.set(q, p, v);
        }
    }
    let mut eri = vec![0.0; n.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    for p in 0..n {
        for q in 0..=p {
            for r in 0..n {
                for s in 0..=r {
                    let v = rng.unit();
                    for (a, b) in [(p, q), (q, p)] {
                        for (c, d) in [(r, s), (s, r)] {
                            eri[at(a, b, c, d)] = v;
                            eri[at(c, d, a, b)] = v;
                        }
                    }
                }
            }
        }
    }
    (h, eri)
}

#[test]
fn a_hamiltonian_written_as_ladder_text_is_the_jordan_wigner_hamiltonian() {
    let mut rng = Rng::new(0x4a57);
    for n in [1, 2, 3] {
        let (h, eri) = symmetric_integrals(&mut rng, n);
        let text = hamiltonian_text(n, &h, &eri);
        let from_text = read(&text, Dialect::OpenFermionFermion, 2 * n);
        let direct = jordan_wigner::hamiltonian(&h, &eri).unwrap();
        // The direct mapping prunes below 1e-12; the text path keeps residues.
        let mut worst = 0.0_f64;
        for (string, c) in from_text.terms() {
            worst = worst.max((*c - direct.coefficient(string)).abs());
        }
        for (string, c) in direct.terms() {
            worst = worst.max((*c - from_text.coefficient(string)).abs());
        }
        assert!(worst < 1e-12, "{n} orbitals: {worst:e}");
        assert!(!direct.is_empty());
    }
}

#[test]
fn the_h2_hamiltonian_as_ladder_text_has_the_full_ci_energy() {
    // Minimal-basis H2 at R = 1.4 bohr, the four-figure integrals of Szabo
    // and Ostlund, Modern Quantum Chemistry, chapter 3 (see tests/fcidump.rs).
    let (h11, h22) = (-1.2528_f64, -0.4756_f64);
    let (j11, j12, j22, k12) = (0.6746_f64, 0.6636_f64, 0.6975_f64, 0.1813_f64);
    let mut h = Matrix::zeros(2, 2);
    h.set(0, 0, h11);
    h.set(1, 1, h22);
    let mut eri = vec![0.0; 16];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    eri[at(0, 0, 0, 0)] = j11;
    eri[at(1, 1, 1, 1)] = j22;
    eri[at(0, 0, 1, 1)] = j12;
    eri[at(1, 1, 0, 0)] = j12;
    for [p, q, r, s] in [[0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0]] {
        eri[at(p, q, r, s)] = k12;
    }
    let operator = read(
        &hamiltonian_text(2, &h, &eri),
        Dialect::OpenFermionFermion,
        4,
    );
    assert!(operator.max_imaginary() < 1e-15);

    // One alpha (even qubits) and one beta electron.
    let full = matrix_of(&operator);
    let sector: Vec<usize> = (0..16usize)
        .filter(|b| (b & 0b0101).is_power_of_two() && (b & 0b1010).is_power_of_two())
        .collect();
    let mut block = Matrix::zeros(4, 4);
    for (a, &row) in sector.iter().enumerate() {
        for (b, &col) in sector.iter().enumerate() {
            block.set(a, b, full[row][col].re);
        }
    }
    let (values, _) = linalg::eigh(&Ctx::new(), &block).unwrap();
    let (e1, e2) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    let closed_form = 0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + k12 * k12).sqrt();
    assert!((values[0] - closed_form).abs() < 1e-12);
    assert!((values[0] + 1.0 / 1.4 - (-1.137_283_8)).abs() < 1e-4);
}

#[test]
fn fermion_operators_round_trip_as_written() {
    let mut rng = Rng::new(0xfe12);
    for _ in 0..60 {
        let modes = 1 + rng.below(12);
        let terms = (0..rng.below(12))
            .map(|_| FermionTerm {
                coefficient: Complex::new(
                    rng.finite(),
                    if rng.below(2) == 0 { 0.0 } else { rng.unit() },
                ),
                ladder: (0..rng.below(MAX_LADDER_PRODUCT + 1))
                    .map(|_| Ladder {
                        mode: rng.below(modes),
                        creation: rng.below(2) == 0,
                    })
                    .collect(),
            })
            .collect();
        let operator = FermionOperator { modes, terms };
        let text = write_fermion(&operator).unwrap();
        let back = read_fermion(&Ctx::new(), &text, modes).unwrap();
        assert_eq!(back, operator);
        for (a, b) in back.terms.iter().zip(&operator.terms) {
            assert_eq!(a.coefficient.re.to_bits(), b.coefficient.re.to_bits());
            assert_eq!(a.coefficient.im.to_bits(), b.coefficient.im.to_bits());
        }
        assert_eq!(write_fermion(&back).unwrap(), text);
    }
    let text = "0.5 [3^ 1] +\n(1-2j) [] +\n-1.0 [0 0^ 2^]\n";
    let operator = read_fermion(&Ctx::new(), text, 4).unwrap();
    assert_eq!(operator.terms.len(), 3);
    assert_eq!(
        operator.terms[2].ladder,
        [
            Ladder {
                mode: 0,
                creation: false
            },
            Ladder {
                mode: 0,
                creation: true
            },
            Ladder {
                mode: 2,
                creation: true
            }
        ]
    );
    // Written back in the canonical spelling of each coefficient.
    assert_eq!(
        write_fermion(&operator).unwrap(),
        "0.5 [3^ 1] +\n(1.0-2.0j) [] +\n-1.0 [0 0^ 2^]\n"
    );
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_text_is_refused_with_the_line() {
    use Dialect::{OpenFermionFermion as F, OpenFermionQubit as Q, QiskitLabels as L};
    let cases: Vec<(&str, &str, &str, Dialect, usize)> = vec![
        (
            "operator_text:line 2",
            "outside a register of 2",
            "1.0 [X0] +\n1.0 [X2]",
            Q,
            2,
        ),
        ("operator_text:line 1", "appears twice", "1.0 [X0 Y0]", Q, 2),
        (
            "operator_text:line 1",
            "not a Pauli factor",
            "1.0 [I0]",
            Q,
            2,
        ),
        (
            "operator_text:line 1",
            "not a Pauli factor",
            "1.0 [x0]",
            Q,
            2,
        ),
        ("operator_text:line 1", "not qubit index", "1.0 [X]", Q, 2),
        ("operator_text:line 1", "not qubit index", "1.0 [X-1]", Q, 2),
        ("operator_text:line 1", "not qubit index", "1.0 [X0^]", Q, 2),
        (
            "operator_text:line 3",
            "not a coefficient",
            "1.0 [X0] +\n\nabc [X1]",
            Q,
            2,
        ),
        (
            "operator_text:line 1",
            "not a coefficient",
            "nan [X0]",
            Q,
            2,
        ),
        ("operator_text:line 1", "not a coefficient", "[X0]", Q, 2),
        (
            "operator_text:line 2",
            "expected `+`",
            "1.0 [X0]\n1.0 [X1]",
            Q,
            2,
        ),
        (
            "operator_text:line 1",
            "expected `+`",
            "1.0 [X0] - 1.0 [X1]",
            Q,
            2,
        ),
        (
            "operator_text:line 1",
            "no term after",
            "1.0 [X0] +\n",
            Q,
            2,
        ),
        ("operator_text:line 1", "never closed", "1.0 [X0", Q, 2),
        (
            "operator_text:line 1",
            "inside a `[`",
            "1.0 [X0 [X1]]",
            Q,
            2,
        ),
        (
            "operator_text:line 1",
            "expected `coefficient [factors]`",
            "1.0",
            Q,
            2,
        ),
        ("operator_text", "the text is empty", " \n", Q, 2),
        (
            "operator_text:line 1",
            "outside a register of 2",
            "1.0 [2^ 0]",
            F,
            2,
        ),
        ("operator_text:line 1", "not mode index", "1.0 [0^^]", F, 2),
        ("operator_text:line 1", "not mode index", "1.0 [X0]", F, 2),
        (
            "operator_text:line 1",
            "9 ladder operators",
            "1.0 [0 0 0 0 0 0 0 0 0]",
            F,
            2,
        ),
        (
            "operator_text:line 2",
            "has 3 letters",
            "1.0 * XY\n1.0 * XYZ",
            L,
            2,
        ),
        ("operator_text:line 1", "in a label", "1.0 * Xy", L, 2),
        (
            "operator_text:line 1",
            "expected `coefficient * LABEL`",
            "1.0 XY",
            L,
            2,
        ),
        (
            "operator_text:line 1",
            "expected `coefficient * LABEL`",
            "1.0 * X * Y",
            L,
            2,
        ),
        ("operator_text:line 1", "not a coefficient", "* XY", L, 2),
        ("operator_text:line 1", "not a coefficient", "+ * XY", L, 2),
        (
            "operator_text:line 1",
            "expected `coefficient * LABEL`",
            "1.0 [X0]",
            L,
            2,
        ),
        ("operator_text", "65 qubits", "0", Q, 65),
    ];
    for (location, needle, text, dialect, qubits) in cases {
        let message = refusal(text, dialect, qubits);
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

#[test]
fn the_writers_refuse_what_the_text_cannot_state() {
    let mut sum = PauliSum::new(2).unwrap();
    sum.add(PauliString::single(0, Pauli::X), Complex::real(1.0));
    assert!(matches!(
        export(&sum, Dialect::OpenFermionFermion),
        Err(QError::Unsupported { .. })
    ));
    let mut wide = sum.clone();
    wide.add(PauliString::single(5, Pauli::Z), Complex::real(1.0));
    assert!(export(&wide, Dialect::QiskitLabels).is_err());
    assert!(export(&wide, Dialect::OpenFermionQubit).is_err());
    sum.add(
        PauliString::single(1, Pauli::X),
        Complex::new(f64::NAN, 0.0),
    );
    assert!(export(&sum, Dialect::OpenFermionQubit).is_err());

    let outside = FermionOperator {
        modes: 2,
        terms: vec![FermionTerm {
            coefficient: Complex::ONE,
            ladder: vec![Ladder {
                mode: 2,
                creation: true,
            }],
        }],
    };
    assert!(write_fermion(&outside).is_err());
    assert!(jordan_wigner_map(&Ctx::new(), &outside).is_err());
    let long = FermionOperator {
        modes: 2,
        terms: vec![FermionTerm {
            coefficient: Complex::ONE,
            ladder: vec![
                Ladder {
                    mode: 0,
                    creation: true
                };
                MAX_LADDER_PRODUCT + 1
            ],
        }],
    };
    assert!(matches!(
        jordan_wigner_map(&Ctx::new(), &long),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn the_context_is_honoured() {
    let text = "1.0 [0^ 1] +\n1.0 [1^ 0]";
    for dialect in [
        Dialect::OpenFermionQubit,
        Dialect::QiskitLabels,
        Dialect::OpenFermionFermion,
    ] {
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert!(matches!(
            run(&cancelled, text, dialect, 2),
            Err(QError::Cancelled { .. })
        ));
        let starved = Ctx::new().with_memory_limit(64);
        assert!(matches!(
            run(&starved, text, dialect, 2),
            Err(QError::MemoryExceeded { .. })
        ));
    }
    // A mapped sum that outgrows the budget is refused while it grows. Each
    // product of eight ladder operators on eight distinct modes is 256 Pauli
    // strings, distinct from those of every other set of modes; seventy such
    // terms are about a megabyte of sum from two kilobytes of text.
    let terms: Vec<String> = (0u32..1 << 16)
        .filter(|mask| mask.count_ones() == 8)
        .take(70)
        .map(|mask| {
            let modes: Vec<u32> = (0..16).filter(|m| mask >> m & 1 == 1).collect();
            format!(
                "1.0 [{}^ {}^ {}^ {}^ {} {} {} {}]",
                modes[0], modes[1], modes[2], modes[3], modes[4], modes[5], modes[6], modes[7]
            )
        })
        .collect();
    let big = terms.join(" +\n");
    let enough_for_the_text = u64::try_from(big.len()).unwrap() * 16 + 1024;
    let tight = Ctx::new().with_memory_limit(enough_for_the_text);
    assert!(matches!(
        run(&tight, &big, Dialect::OpenFermionFermion, 16),
        Err(QError::MemoryExceeded { .. })
    ));
    let sum = run(&Ctx::new(), &big, Dialect::OpenFermionFermion, 16).unwrap();
    assert_eq!(sum.len(), 70 * 256);
}

#[test]
fn mutated_text_returns_and_never_panics() {
    let dictionary = [
        "[",
        "]",
        "+",
        "-",
        "*",
        "(",
        ")",
        "j",
        "^",
        "X0",
        "Y63",
        "Z64",
        "I",
        "1e400",
        "nan",
        "\n",
        " ",
        "0",
        "(1+2j)",
        "e-",
        "XXXX",
        "99999999999999999999999",
    ];
    let mut rng = Rng::new(0x7e87);
    let ctx = Ctx::new();
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..3000 {
        let sum = random_sum(&mut rng, 6, 6);
        let (dialect, seed) = match round % 3 {
            0 => (
                Dialect::OpenFermionQubit,
                export(&sum, Dialect::OpenFermionQubit).unwrap(),
            ),
            1 => (
                Dialect::QiskitLabels,
                export(&sum, Dialect::QiskitLabels).unwrap(),
            ),
            _ => (
                Dialect::OpenFermionFermion,
                "0.5 [3^ 1] +\n(1-2j) [] +\n-1.0 [0 0^ 2^ 5]\n".to_owned(),
            ),
        };
        let mutated = mutate(&mut rng, &seed, &dictionary);
        match run(&ctx, &mutated, dialect, 6) {
            Ok(sum) => {
                accepted += 1;
                assert_eq!(sum.qubits(), 6);
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 50 && refused > 500,
        "{accepted} accepted, {refused} refused"
    );
}
