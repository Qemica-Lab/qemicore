//! The complex Hermitian sector solver against references that do not go
//! through it: the real solver in a real frame, the eigenvalues of a one-body
//! matrix, a literal four-index change of frame, a determinant-space matrix
//! diagonalised through its real symmetric embedding, and Kronecker products
//! of the 2×2 Pauli matrices.
use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_ops::{
    Pauli, PauliString, PauliSum,
    fock::{self, complex as sector},
    jordan_wigner::{self, complex as jw},
};
use qemicore_tensor::{complex::Complex as C, dense::Matrix, hermitian, linalg};

/// Every `(electrons, α excess)` pair a register could be asked for, valid or not.
fn sectors(qubits: usize) -> Vec<(usize, usize)> {
    (0..=qubits)
        .flat_map(|n| {
            (0..=n)
                .filter(move |s| (n - s).is_multiple_of(2))
                .map(move |s| (n, s))
        })
        .collect()
}

/// H₂/STO-3G at 1.4 bohr, molecular-orbital integrals from Szabo and Ostlund.
fn h2() -> (Matrix<f64>, Vec<f64>) {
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
    (h1, eri)
}

/// A real three-orbital model with no spatial symmetry: a dense symmetric
/// one-body matrix and `g = 0.3 L₁⊗L₁ + 0.2 L₂⊗L₂` with symmetric factors,
/// which has the eightfold symmetry of real chemists' integrals by construction.
fn model() -> (Matrix<f64>, Vec<f64>) {
    let n = 3;
    let symmetric = |a: f64, b: f64| {
        let mut m = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..=p {
                let x = (p * 5 + q * 3 + 1) as f64;
                let value = (a * x).sin() + if p == q { b * p as f64 } else { 0. };
                m.set(p, q, value);
                m.set(q, p, value);
            }
        }
        m
    };
    let h = symmetric(0.83, -0.6);
    let (l1, l2) = (symmetric(1.31, 0.4), symmetric(2.17, -0.3));
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g[((p * n + q) * n + r) * n + s] =
                        0.3 * l1.get(p, q) * l1.get(r, s) + 0.2 * l2.get(p, q) * l2.get(r, s);
                }
            }
        }
    }
    (h, g)
}

/// A dense complex unitary: seeded complex columns, Gram–Schmidt orthonormalised.
fn unitary(n: usize) -> Matrix<C> {
    let mut columns: Vec<Vec<C>> = Vec::with_capacity(n);
    for j in 0..n {
        let mut v: Vec<_> = (0..n)
            .map(|i| {
                let x = (i * 7 + j * 13 + 1) as f64;
                C::new((0.37 * x).sin(), (0.61 * x).cos())
            })
            .collect();
        for u in &columns {
            let overlap = u
                .iter()
                .zip(&v)
                .fold(C::ZERO, |sum, (&a, &b)| sum + a.conj() * b);
            for (x, &y) in v.iter_mut().zip(u) {
                *x = *x - y * overlap;
            }
        }
        let norm = v.iter().fold(0., |sum, z| sum + z.norm_sqr()).sqrt();
        columns.push(v.into_iter().map(|z| z.scale(1. / norm)).collect());
    }
    Matrix::from_col_major(n, n, columns.concat()).unwrap()
}

/// `h'_pq = Σ U*_μp h_μν U_νq` and `g'_pqrs = Σ U*_μp U_νq U*_λr U_σs g_μνλσ`,
/// written out index by index. The one-body result is stored exactly Hermitian.
fn rotate(h: &Matrix<f64>, g: &[f64], u: &Matrix<C>) -> (Matrix<C>, Vec<C>) {
    let n = h.rows();
    let mut one = Matrix::zeros(n, n);
    let mut two = vec![C::ZERO; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            if q <= p {
                let mut z = C::ZERO;
                for mu in 0..n {
                    for nu in 0..n {
                        z += (u.get(mu, p).conj() * u.get(nu, q)).scale(h.get(mu, nu));
                    }
                }
                let z = if p == q { C::real(z.re) } else { z };
                one.set(p, q, z);
                one.set(q, p, z.conj());
            }
            for r in 0..n {
                for s in 0..n {
                    let mut z = C::ZERO;
                    for mu in 0..n {
                        for nu in 0..n {
                            for la in 0..n {
                                for si in 0..n {
                                    z += (u.get(mu, p).conj()
                                        * u.get(nu, q)
                                        * u.get(la, r).conj()
                                        * u.get(si, s))
                                    .scale(g[((mu * n + nu) * n + la) * n + si]);
                                }
                            }
                        }
                    }
                    two[((p * n + q) * n + r) * n + s] = z;
                }
            }
        }
    }
    (one, two)
}

/// A dense complex Hermitian matrix with a real diagonal ladder.
fn hopping(n: usize) -> Matrix<C> {
    let mut h = Matrix::zeros(n, n);
    for p in 0..n {
        h.set(p, p, C::real(0.4 * p as f64 - 0.9));
        for q in 0..p {
            let x = (p * 3 + q * 11 + 2) as f64;
            let z = C::new((0.53 * x).sin(), (0.29 * x).cos()).scale(0.35);
            h.set(p, q, z);
            h.set(q, p, z.conj());
        }
    }
    h
}

/// Lowest eigenvalue of a complex Hermitian matrix `A + iB` through the real
/// symmetric `[[A, −B], [B, A]]` and the real eigensolver, which shares no
/// code with the complex one.
fn lowest_by_real_embedding(ctx: &Ctx, m: &Matrix<C>) -> f64 {
    let n = m.rows();
    let mut real = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            let z = m.get(i, j);
            assert_eq!(z, m.get(j, i).conj(), "the reference matrix is Hermitian");
            real.set(i, j, z.re);
            real.set(n + i, n + j, z.re);
            real.set(n + i, j, z.im);
            real.set(j, n + i, z.im);
        }
    }
    let (values, _) = linalg::eigh(ctx, &real).unwrap();
    assert!((values[0] - values[1]).abs() < 1e-11, "embedded pairs");
    values[0]
}

fn norm(v: &[C]) -> f64 {
    v.iter().fold(0., |sum, z| sum + z.norm_sqr()).sqrt()
}

/// What every returned vector must satisfy on its own: unit norm, support in
/// the sector, the documented gauge, and `H v = E v` through
/// [`PauliSum::apply`], which is not how the block was assembled.
fn check_vector(h: &PauliSum, energy: f64, vector: &[C], electrons: usize, excess: usize) {
    assert_eq!(vector.len(), 1 << h.qubits());
    assert!((norm(vector) - 1.).abs() < 1e-12);
    let alpha_mask: usize = (0..h.qubits()).step_by(2).map(|q| 1 << q).sum();
    for (bits, z) in vector.iter().enumerate() {
        let alpha = (bits & alpha_mask).count_ones() as usize;
        if bits.count_ones() as usize != electrons || 2 * alpha != electrons + excess {
            assert_eq!(
                (z.re.to_bits(), z.im.to_bits()),
                (0_f64.to_bits(), 0_f64.to_bits()),
                "amplitude outside the sector at {bits:#b}"
            );
        }
    }
    let largest = vector.iter().fold(0_f64, |m, z| m.max(z.abs()));
    let anchor = vector
        .iter()
        .find(|z| z.abs() >= sector::GAUGE_FRACTION * largest)
        .unwrap();
    assert!(anchor.re > 0. && anchor.im.to_bits() == 0_f64.to_bits());
    let residual: Vec<_> = h
        .apply(vector)
        .unwrap()
        .iter()
        .zip(vector)
        .map(|(&hv, &v)| hv - v.scale(energy))
        .collect();
    assert!(
        norm(&residual) < 1e-10 * h.one_norm().max(1.),
        "{}",
        norm(&residual)
    );
}

/// (a) For an operator that is real in the occupation basis the complex solver
/// must reproduce the existing real one, sector by sector, and refuse exactly
/// the sectors it refuses.
#[test]
fn real_operators_have_the_real_solvers_sector_energies() {
    let ctx = Ctx::new();
    for (h1, eri) in [h2(), model()] {
        let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
        let mut compared = 0;
        for (electrons, excess) in sectors(h.qubits()) {
            let real = fock::ground_state_in_sector(&ctx, &h, electrons, excess);
            let complex = sector::ground_state_in_sector(&ctx, &h, electrons, excess);
            let Ok((reference, real_vector)) = real else {
                assert_eq!(complex.unwrap_err().code(), "INVALID_INPUT");
                continue;
            };
            let (energy, vector) = complex.unwrap();
            assert!(
                (energy - reference).abs() < 1e-12,
                "({electrons}, {excess}): {energy} vs {reference}"
            );
            check_vector(&h, energy, &vector, electrons, excess);
            // The real eigenvector also solves the complex problem to the bit
            // of its energy: the two agree on what the ground space is.
            let lifted: Vec<_> = real_vector.iter().map(|&x| C::real(x)).collect();
            assert!((fock::expectation(&h, &lifted).unwrap() - energy).abs() < 1e-12);
            compared += 1;
        }
        assert!(compared >= 6, "{compared}");
    }
    // H₂'s closed-shell sector is non-degenerate, so there the vectors agree
    // up to the sign the real solver leaves free.
    let (h1, eri) = h2();
    let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
    let (_, real) = fock::ground_state_in_sector(&ctx, &h, 2, 0).unwrap();
    let (_, complex) = sector::ground_state_in_sector(&ctx, &h, 2, 0).unwrap();
    let overlap = real
        .iter()
        .zip(&complex)
        .fold(C::ZERO, |sum, (&a, &b)| sum + b.scale(a));
    assert!((overlap.abs() - 1.).abs() < 1e-12 && overlap.im.abs() < 1e-12);
}

/// (b) Without interaction the sector energies are sums of one-body levels.
/// The levels come from the one-body matrix itself — in closed form for two
/// orbitals, by its trace for the filled register — never from a Pauli sum.
#[test]
fn noninteracting_complex_sectors_fill_the_levels_of_the_one_body_matrix() {
    let ctx = Ctx::new();
    let offset = 0.17;

    // Two orbitals: λ± = (a + d)/2 ± sqrt(((a − d)/2)² + |b|²).
    let (a, d, b) = (-0.7, 0.45, C::new(0.3, -0.55));
    let mut one = Matrix::zeros(2, 2);
    one.set(0, 0, C::real(a));
    one.set(1, 1, C::real(d));
    one.set(0, 1, b);
    one.set(1, 0, b.conj());
    let split = (((a - d) / 2.).powi(2) + b.norm_sqr()).sqrt();
    let centre = f64::midpoint(a, d);
    let (low, high) = (centre - split, centre + split);
    let mapped = jw::hamiltonian(&ctx, &one, &[C::ZERO; 16], Energy::hartree(offset)).unwrap();
    let h = mapped.view();
    assert_eq!(h.to_matrix().unwrap_err().code(), "NUMERIC");
    for ((electrons, excess), levels) in [
        ((0, 0), 0.),
        ((1, 1), low),
        ((2, 0), 2. * low),
        ((2, 2), low + high),
        ((3, 1), 2. * low + high),
        ((4, 0), 2. * (a + d)),
    ] {
        let (energy, vector) = sector::ground_state_in_sector(&ctx, h, electrons, excess).unwrap();
        assert!(
            (energy - levels - offset).abs() < 1e-12,
            "({electrons}, {excess}): {energy}"
        );
        check_vector(h, energy, &vector, electrons, excess);
    }

    // Three orbitals, against the Hermitian eigensolver applied to h directly.
    let one = hopping(3);
    let (levels, orbitals) = hermitian::eigh(&ctx, &one).unwrap();
    assert!((levels[0] - lowest_by_real_embedding(&ctx, &one)).abs() < 1e-12);
    let trace = (0..3).fold(0., |sum, p| sum + one.get(p, p).re);
    let mapped = jw::hamiltonian(&ctx, &one, &[C::ZERO; 81], Energy::hartree(offset)).unwrap();
    let h = mapped.view();
    for ((electrons, excess), expected) in [
        ((1, 1), levels[0]),
        ((2, 0), 2. * levels[0]),
        ((2, 2), levels[0] + levels[1]),
        ((3, 1), 2. * levels[0] + levels[1]),
        ((3, 3), trace),
        ((4, 0), 2. * (levels[0] + levels[1])),
        ((5, 1), 2. * (levels[0] + levels[1]) + levels[2]),
        ((6, 0), 2. * trace),
    ] {
        let (energy, vector) = sector::ground_state_in_sector(&ctx, h, electrons, excess).unwrap();
        assert!(
            (energy - expected - offset).abs() < 1e-12,
            "({electrons}, {excess}): {energy} vs {expected}"
        );
        check_vector(h, energy, &vector, electrons, excess);
    }
    // One α electron: the amplitudes on a†_pα|0⟩ are the lowest orbital, up to
    // the phase the two gauges differ by.
    let (_, vector) = sector::ground_state_in_sector(&ctx, h, 1, 1).unwrap();
    let overlap = (0..3).fold(C::ZERO, |sum, p| {
        sum + orbitals.get(p, 0).conj() * vector[1 << (2 * p)]
    });
    assert!((overlap.abs() - 1.).abs() < 1e-12, "{overlap:?}");
}

/// (c) A literal four-index transformation by a dense complex unitary makes
/// every integral complex and must leave every sector energy where the real
/// solver put it in the original real frame.
#[test]
fn a_complex_unitary_frame_leaves_every_sector_energy_unchanged() {
    let ctx = Ctx::new();
    let (h1, eri) = model();
    let real = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
    let u = unitary(3);
    let (one, two) = rotate(&h1, &eri, &u);
    assert!(one.as_slice().iter().any(|z| z.im.abs() > 1e-2));
    assert!(two.iter().filter(|z| z.im.abs() > 1e-3).count() > 40);
    let mapped = jw::hamiltonian(&ctx, &one, &two, Energy::hartree(0.)).unwrap();
    let h = mapped.view();
    // The real path cannot serve this operator, which is the gap being closed.
    assert_eq!(h.to_matrix().unwrap_err().code(), "NUMERIC");
    assert_eq!(
        fock::ground_state_in_sector(&ctx, h, 2, 0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let mut compared = 0;
    for (electrons, excess) in sectors(6) {
        let Ok((reference, _)) = fock::ground_state_in_sector(&ctx, &real, electrons, excess)
        else {
            assert!(sector::ground_state_in_sector(&ctx, h, electrons, excess).is_err());
            continue;
        };
        let (energy, vector) = sector::ground_state_in_sector(&ctx, h, electrons, excess).unwrap();
        assert!(
            (energy - reference).abs() < 1e-11,
            "({electrons}, {excess}): {energy} vs {reference}"
        );
        check_vector(h, energy, &vector, electrons, excess);
        compared += 1;
    }
    assert_eq!(compared, 10);
    // The interaction matters: the closed-shell energy is not a sum of levels.
    let (correlated, _) = sector::ground_state_in_sector(&ctx, h, 2, 0).unwrap();
    let (level, _) = sector::ground_state_in_sector(&ctx, h, 1, 1).unwrap();
    assert!((correlated - 2. * level).abs() > 1e-2);
}

/// A register above the dense ceiling: seven orbitals, two electrons of
/// opposite spin, complex hopping and an on-site repulsion. The reference is
/// the 49-dimensional matrix `h⊗1 + 1⊗h + U Σ|pp⟩⟨pp|` over distinguishable
/// α and β coordinates, diagonalised through its real symmetric embedding.
#[test]
fn a_sector_beyond_the_dense_matrix_ceiling_matches_the_two_particle_matrix() {
    let ctx = Ctx::new();
    let (n, repulsion, offset) = (7, 0.8, -0.31);
    let one = hopping(n);
    let mut two = vec![C::ZERO; n.pow(4)];
    for p in 0..n {
        two[((p * n + p) * n + p) * n + p] = C::real(repulsion);
    }
    let mapped = jw::hamiltonian(&ctx, &one, &two, Energy::hartree(offset)).unwrap();
    let h = mapped.view();
    assert_eq!(h.qubits(), 14);
    assert_eq!(h.to_matrix().unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(
        h.to_hermitian_matrix(&ctx).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(sector::sector_dimension(14, 2, 0).unwrap(), n * n);

    let mut pair = Matrix::zeros(n * n, n * n);
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    let mut z = C::ZERO;
                    if b == d {
                        z += one.get(a, c);
                    }
                    if a == c {
                        z += one.get(b, d);
                    }
                    if a == b && a == c && a == d {
                        z += C::real(repulsion);
                    }
                    pair.set(a * n + b, c * n + d, z);
                }
            }
        }
    }
    let reference = lowest_by_real_embedding(&ctx, &pair) + offset;
    // The mapped operator keeps its own charge; the solve must add none.
    let held = ctx.memory().used();
    let (energy, vector) = sector::ground_state_in_sector(&ctx, h, 2, 0).unwrap();
    assert_eq!(ctx.memory().used(), held);
    assert!(
        (energy - reference).abs() < 1e-11,
        "{energy} vs {reference}"
    );
    check_vector(h, energy, &vector, 2, 0);
    // The repulsion is felt: without it the energy would be twice the level.
    let (level, _) = sector::ground_state_in_sector(&ctx, h, 1, 1).unwrap();
    assert!(energy - (2. * level - offset) > 1e-2);
}

fn pauli_matrix(p: Pauli) -> [[C; 2]; 2] {
    let (o, l, i) = (C::ZERO, C::ONE, C::I);
    match p {
        Pauli::I => [[l, o], [o, l]],
        Pauli::X => [[o, l], [l, o]],
        Pauli::Y => [[o, -i], [i, o]],
        Pauli::Z => [[l, o], [o, -l]],
    }
}

fn string(paulis: &[Pauli]) -> PauliString {
    paulis
        .iter()
        .enumerate()
        .fold(PauliString::IDENTITY, |acc, (qubit, &p)| {
            acc.mul(&PauliString::single(qubit, p)).1
        })
}

/// The dense complex matrix against the Kronecker products it stands for,
/// qubit `j` being bit `j` of the index; and, for a real operator, against the
/// real matrix bit for bit.
#[test]
fn the_hermitian_matrix_is_the_sum_of_kronecker_products() {
    use Pauli::{I, X, Y, Z};
    let ctx = Ctx::new();
    let terms = [
        ([X, Y, I], 0.7),
        ([Z, Z, X], -0.4),
        ([Y, Y, Z], 0.25),
        ([I, I, Y], 1.1),
        ([Y, X, Y], -0.6),
        ([Y, I, I], 0.3),
        ([I, Z, I], -0.9),
        ([I, I, I], 0.2),
    ];
    let mut sum = PauliSum::new(3).unwrap();
    for (paulis, c) in terms {
        sum.add(string(&paulis), C::real(c));
    }
    assert_eq!(sum.to_matrix().unwrap_err().code(), "NUMERIC");
    let actual = sum.to_hermitian_matrix(&ctx).unwrap();
    hermitian::validate(&ctx, &actual).unwrap();
    let mut imaginary = 0;
    for row in 0..8 {
        for col in 0..8 {
            let expected = terms.iter().fold(C::ZERO, |total, (paulis, c)| {
                let product = (0..3).fold(C::real(*c), |z, j| {
                    z * pauli_matrix(paulis[j])[(row >> j) & 1][(col >> j) & 1]
                });
                total + product
            });
            assert!(
                (actual.get(row, col) - expected).abs() < 1e-14,
                "({row}, {col})"
            );
            imaginary += usize::from(expected.im.abs() > 0.1);
        }
    }
    assert!(imaginary >= 16, "{imaginary}");

    // A real operator with exactly real coefficients: the real parts are the
    // entries the real function sums, in the same order, so to the bit.
    let (h1, eri) = model();
    let mapped = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
    let mut real = PauliSum::new(6).unwrap();
    for (s, c) in fock::real_terms(&mapped).unwrap() {
        real.add(s, C::real(c));
    }
    let dense = real.to_matrix().unwrap();
    let complex = real.to_hermitian_matrix(&ctx).unwrap();
    assert!(dense.as_slice().iter().filter(|x| x.abs() > 1e-3).count() > 200);
    for (z, x) in complex.as_slice().iter().zip(dense.as_slice()) {
        assert_eq!(z.re.to_bits(), x.to_bits());
        assert!(z.im.abs() < 1e-12);
    }
}

/// The sector count against plain enumeration of the basis states.
#[test]
fn the_sector_dimension_is_the_number_of_basis_states_enumerated() {
    for qubits in 0..=9 {
        let alpha_mask: usize = (0..qubits).step_by(2).map(|q| 1 << q).sum();
        for (electrons, excess) in sectors(qubits) {
            let counted = (0..1usize << qubits)
                .filter(|bits| {
                    let alpha = (bits & alpha_mask).count_ones() as usize;
                    bits.count_ones() as usize == electrons && 2 * alpha == electrons + excess
                })
                .count();
            match sector::sector_dimension(qubits, electrons, excess) {
                Ok(dimension) => assert_eq!(dimension, counted),
                Err(error) => {
                    assert_eq!((counted, error.code()), (0, "INVALID_INPUT"));
                }
            }
        }
    }
    // The largest sector of the dense ceiling is inside the block limit, and
    // the limit is a real one a few qubits later.
    assert_eq!(sector::sector_dimension(12, 6, 0).unwrap(), 400);
    assert_eq!(sector::sector_dimension(14, 6, 0).unwrap(), 1225);
    assert!(sector::sector_dimension(20, 2, 0).unwrap() <= sector::MAX_SECTOR_DIMENSION);
}

/// Every stated limit is a refusal with its own code, and nothing that is not
/// Hermitian or not closed on the sector is quietly made so.
#[test]
fn limits_and_operators_that_are_not_hermitian_or_not_closed_are_refused() {
    let ctx = Ctx::new();
    let code = |h: &PauliSum, electrons, excess| {
        sector::ground_state_in_sector(&ctx, h, electrons, excess)
            .unwrap_err()
            .code()
    };
    let single = |qubits: usize, s: PauliString, c: C| {
        let mut h = PauliSum::new(qubits).unwrap();
        h.add(s, c);
        h
    };
    let z0 = PauliString::single(0, Pauli::Z);

    // Ceilings: the register, then the block.
    let identity = |qubits| single(qubits, PauliString::IDENTITY, C::ONE);
    assert_eq!(sector::MAX_SECTOR_QUBITS, 20);
    assert_eq!(code(&identity(21), 0, 0), "UNSUPPORTED");
    assert_eq!(code(&identity(14), 6, 0), "UNSUPPORTED");
    assert_eq!(
        sector::workspace_bytes(14, 6, 0).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        sector::workspace_bytes(21, 0, 0).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        identity(13).to_hermitian_matrix(&ctx).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(sector::matrix_bytes(13).unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(sector::matrix_bytes(12).unwrap(), 16 << 24);
    // An identity is its own answer at the ceilings that are served.
    let (one, _) = sector::ground_state_in_sector(&ctx, &identity(20), 0, 0).unwrap();
    assert!((one - 1.).abs() < f64::EPSILON);

    // Not sectors.
    for (electrons, excess) in [(3, 0), (5, 1), (2, 3), (4, 4), (3, 3)] {
        assert_eq!(code(&identity(4), electrons, excess), "INVALID_INPUT");
    }

    // Not Hermitian: an imaginary diagonal, and a one-way hop a†₀a₂.
    assert_eq!(code(&single(2, z0, C::I), 1, 1), "NUMERIC");
    assert_eq!(
        single(2, z0, C::I)
            .to_hermitian_matrix(&ctx)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let ladder = |j, creation| jordan_wigner::ladder(4, j, creation).unwrap();
    let hop = ladder(0, true).mul(&ladder(2, false));
    assert_eq!(code(&hop, 1, 1), "NUMERIC");
    assert_eq!(hop.to_hermitian_matrix(&ctx).unwrap_err().code(), "NUMERIC");
    // With its conjugate it is the hopping operator, lowest level −1.
    let mut hermitian_hop = hop.clone();
    hermitian_hop.add_sum(&ladder(2, true).mul(&ladder(0, false)));
    let (level, _) = sector::ground_state_in_sector(&ctx, &hermitian_hop, 1, 1).unwrap();
    assert!((level + 1.).abs() < 1e-14);
    // Imaginary noise below the stated tolerance is noise, not a refusal.
    let (noisy, _) =
        sector::ground_state_in_sector(&ctx, &single(2, z0, C::new(1., 5e-11)), 1, 1).unwrap();
    assert!((noisy + 1.).abs() < f64::EPSILON);
    assert_eq!(code(&single(2, z0, C::new(1., 2e-10)), 1, 1), "NUMERIC");

    // Hermitian but not closed on the sector: a bare X, and pair creation
    // a†₀a†₁ + h.c., which changes the particle number.
    let x0 = single(2, PauliString::single(0, Pauli::X), C::ONE);
    assert_eq!(code(&x0, 1, 1), "INVALID_INPUT");
    let mut pairing = ladder(0, true).mul(&ladder(1, true));
    pairing.add_sum(&ladder(1, false).mul(&ladder(0, false)));
    pairing.to_hermitian_matrix(&ctx).unwrap();
    assert_eq!(code(&pairing, 2, 0), "INVALID_INPUT");
    assert_eq!(code(&pairing, 0, 0), "INVALID_INPUT");
    // The real function projects that operator and answers; this one does not.
    assert!(fock::ground_state_in_sector(&ctx, &pairing, 2, 0).is_ok());

    // A string that flips a qubit the register does not have.
    let outside = single(2, PauliString { x: 1 << 5, z: 0 }, C::ONE);
    assert_eq!(code(&outside, 1, 1), "INVALID_INPUT");
    assert_eq!(
        outside.to_hermitian_matrix(&ctx).unwrap_err().code(),
        "INVALID_INPUT"
    );

    assert_eq!(ctx.memory().used(), 0);
}

/// A coefficient that is not finite, a finite one with no finite modulus, and
/// finite ones whose sum overflows are each refused; none reaches a comparison
/// it could pass by being infinite.
#[test]
fn nonfinite_and_overflowing_coefficients_and_sums_are_refused() {
    let ctx = Ctx::new();
    let code = |h: &PauliSum, electrons, excess| {
        sector::ground_state_in_sector(&ctx, h, electrons, excess)
            .unwrap_err()
            .code()
    };
    let single = |qubits: usize, s: PauliString, c: C| {
        let mut h = PauliSum::new(qubits).unwrap();
        h.add(s, c);
        h
    };
    let z0 = PauliString::single(0, Pauli::Z);

    // Nonfinite coefficients.
    for bad in [C::real(f64::NAN), C::new(0., f64::INFINITY)] {
        assert_eq!(code(&single(2, z0, bad), 1, 1), "NUMERIC");
        assert_eq!(
            single(2, z0, bad)
                .to_hermitian_matrix(&ctx)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
    // Finite coefficients whose sum is not.
    let mut overflow = single(2, z0, C::real(f64::MAX));
    overflow.add(PauliString::IDENTITY, C::real(-f64::MAX));
    assert_eq!(code(&overflow, 1, 1), "NUMERIC");
    assert_eq!(
        overflow.to_hermitian_matrix(&ctx).unwrap_err().code(),
        "NUMERIC"
    );
    // Finite parts whose modulus is not: nothing is Hermitian about (1 + i) Z,
    // at any size, and an infinite scale must not be what excuses it.
    for huge in [C::new(1.3e308, 1.3e308), C::new(1.3, 1.3)] {
        for s in [z0, PauliString::IDENTITY] {
            assert_eq!(code(&single(2, s, huge), 1, 1), "NUMERIC", "{huge:?}");
            assert_eq!(
                single(2, s, huge)
                    .to_hermitian_matrix(&ctx)
                    .unwrap_err()
                    .code(),
                "NUMERIC"
            );
        }
    }
    // Two real coefficients, each with a modulus, whose entry (1 ∓ i)·1.3e308
    // has none: with an infinite scale the anti-Hermitian i·Z₁ beside them
    // would pass for roundoff.
    let mut entry = single(2, PauliString::single(0, Pauli::X), C::real(1.3e308));
    entry.add(PauliString::single(0, Pauli::Y), C::real(1.3e308));
    entry.add(PauliString::single(1, Pauli::Z), C::I);
    assert_eq!(
        entry.to_hermitian_matrix(&ctx).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(code(&entry, 1, 1), "NUMERIC");
    // A sum that overflows on its way out of the sector is an overflow.
    let mut leaving = single(2, PauliString::single(0, Pauli::X), C::real(f64::MAX));
    leaving.add(PauliString { x: 1, z: 2 }, C::real(f64::MAX));
    assert_eq!(code(&leaving, 1, 1), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
}

/// A constant added to the operator moves every eigenvalue by that constant and
/// changes nothing else, so it must not move a refusal either: what is too far
/// from Hermitian, or from closed, without the constant is so with it.
#[test]
fn a_scalar_offset_does_not_loosen_the_hermiticity_or_the_leak_refusal() {
    let ctx = Ctx::new();
    let z0 = PauliString::single(0, Pauli::Z);
    let x0 = PauliString::single(0, Pauli::X);
    let sum = |terms: &[(PauliString, C)]| {
        let mut h = PauliSum::new(2).unwrap();
        for &(s, c) in terms {
            h.add(s, c);
        }
        h
    };
    // The (1, 1) sector of two qubits is the one state with qubit 0 occupied,
    // on which Z₀ is −1: the energy is the constant less one.
    let solve = |h: &PauliSum| sector::ground_state_in_sector(&ctx, h, 1, 1);
    let lowest = |h: &PauliSum, constant: f64| {
        let (energy, _) = solve(h).unwrap();
        let expected = constant - 1.;
        assert!(
            (energy - expected).abs() <= 4. * f64::EPSILON * expected.abs(),
            "{energy} vs {expected}"
        );
    };
    for offset in [0., 1., 1e3, 1e6, -1e6, 1e12] {
        let shift = (PauliString::IDENTITY, C::real(offset));
        // An anti-Hermitian part of Z₀, on either side of the tolerance.
        for defect in [2e-10, 2e-8, 5e-5] {
            let h = sum(&[(z0, C::new(1., defect)), shift]);
            assert_eq!(
                solve(&h).unwrap_err().code(),
                "NUMERIC",
                "{offset} {defect}"
            );
            assert_eq!(
                h.to_hermitian_matrix(&ctx).unwrap_err().code(),
                "NUMERIC",
                "{offset} {defect}"
            );
        }
        let h = sum(&[(z0, C::new(1., 5e-11)), shift]);
        lowest(&h, offset);
        let dense = h.to_hermitian_matrix(&ctx).unwrap();
        assert_eq!(dense.get(1, 1), C::real(offset - 1.));
        assert_eq!(dense.get(0, 0), C::real(offset + 1.));

        // An amplitude leaving the sector, on either side of the tolerance.
        for amplitude in [2e-10, 2e-8, 5e-5] {
            let h = sum(&[(z0, C::ONE), (x0, C::real(amplitude)), shift]);
            assert_eq!(
                solve(&h).unwrap_err().code(),
                "INVALID_INPUT",
                "{offset} {amplitude}"
            );
            // The whole register is closed under it, and it is Hermitian.
            h.to_hermitian_matrix(&ctx).unwrap();
        }
        lowest(&sum(&[(z0, C::ONE), (x0, C::real(5e-11)), shift]), offset);
    }

    // The constant's own imaginary part is judged against the constant and the
    // rest of the operator, whichever is larger, and by nothing else.
    let with_identity = |c: C| sum(&[(z0, C::ONE), (PauliString::IDENTITY, c)]);
    assert_eq!(
        solve(&with_identity(C::new(0., 2e-10))).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(
        solve(&with_identity(C::new(1e6, 2e-4))).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(
        with_identity(C::new(1e6, 2e-4))
            .to_hermitian_matrix(&ctx)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    for noise in [C::new(0., 5e-11), C::new(1e6, 5e-5), C::new(3e-17, 1e-17)] {
        lowest(&with_identity(noise), noise.re);
    }
    // Alone, a constant with an imaginary part is not Hermitian at any size.
    let alone = sum(&[(PauliString::IDENTITY, C::new(3e-17, 1e-17))]);
    assert_eq!(solve(&alone).unwrap_err().code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);

    // Beyond the unit example: a complex full-CI energy is the real solver's
    // energy in the real frame, moved by the constant.
    let (h1, eri) = model();
    let real = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
    let (reference, _) = fock::ground_state_in_sector(&ctx, &real, 2, 0).unwrap();
    let (one, two) = rotate(&h1, &eri, &unitary(3));
    let mapped = jw::hamiltonian(&ctx, &one, &two, Energy::hartree(0.)).unwrap();
    for offset in [1e3, -1e6] {
        let mut shifted = mapped.view().clone();
        shifted.add(PauliString::IDENTITY, C::real(offset));
        let (energy, _) = sector::ground_state_in_sector(&ctx, &shifted, 2, 0).unwrap();
        assert!(
            (energy - offset - reference).abs() < 1e-11 + 1e-13 * offset.abs(),
            "{offset}: {energy} {reference}"
        );
    }
}

/// The quote is exact, the scratch is released, and a cancelled context
/// returns nothing.
#[test]
fn the_memory_quote_is_exact_and_cancellation_returns_no_state() {
    let (h1, eri) = model();
    let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
    let quote = sector::workspace_bytes(6, 2, 0).unwrap();
    assert!(quote >= hermitian::eigh_workspace_bytes(9).unwrap() + 16 * 64);
    let exact = Ctx::new().with_memory_limit(quote);
    let (energy, _) = sector::ground_state_in_sector(&exact, &h, 2, 0).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        sector::ground_state_in_sector(&exact, &h, 2, 0)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        sector::ground_state_in_sector(&Ctx::new().with_memory_limit(quote - 1), &h, 2, 0)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 0);

    let bytes = sector::matrix_bytes(6).unwrap();
    assert_eq!(bytes, 16 * 64 * 64);
    h.to_hermitian_matrix(&Ctx::new().with_memory_limit(bytes))
        .unwrap();
    assert_eq!(
        h.to_hermitian_matrix(&Ctx::new().with_memory_limit(bytes - 1))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        sector::ground_state_in_sector(&cancelled, &h, 2, 0)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        h.to_hermitian_matrix(&cancelled).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);

    // Repeating the solve reproduces every bit of the energy and the vector.
    let run = || {
        let (e, v) = sector::ground_state_in_sector(&Ctx::new(), &h, 2, 0).unwrap();
        let mut bits = vec![e.to_bits()];
        bits.extend(v.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
        bits
    };
    assert_eq!(run(), run());
    assert_eq!(run()[0], energy.to_bits());
}
