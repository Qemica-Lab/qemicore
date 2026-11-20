use super::*;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    assert_eq!(basis.n_functions(), 2);
    (mol, basis, Matrix::identity(2))
}

#[test]
fn rectangular_alpha_is_a_typed_refusal_not_an_index_panic() {
    let (mol, basis, overlap) = fixture();
    let alpha = Matrix::zeros(2, 1);
    let beta = Matrix::zeros(2, 2);
    assert_eq!(
        spin_populations(&alpha, &beta, &overlap, &basis, &mol)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn nonfinite_population_inputs_and_atom_sum_overflow_are_refused() {
    let (mol, basis, overlap) = fixture();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        let mut density = Matrix::zeros(2, 2);
        density.set(0, 0, value);
        density.set(1, 1, value);
        assert_eq!(
            mulliken(&density, &overlap, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            lowdin(&Ctx::new(), &density, &overlap, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            spin_populations(&density, &Matrix::zeros(2, 2), &overlap, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}

#[test]
fn all_matrix_positions_and_spin_subtraction_overflow_are_checked() {
    let (mol, basis, identity) = fixture();
    let zero = Matrix::zeros(2, 2);
    for row in 0..2 {
        for column in 0..2 {
            let mut bad = identity.clone();
            bad.set(row, column, f64::NAN);
            assert!(mulliken(&identity, &bad, &basis, &mol).is_err());
            assert!(lowdin(&Ctx::new(), &identity, &bad, &basis, &mol).is_err());
            assert!(spin_populations(&identity, &bad, &identity, &basis, &mol).is_err());
        }
    }
    let mut large = zero.clone();
    let mut opposite = zero.clone();
    large.set(0, 0, f64::MAX);
    opposite.set(0, 0, -f64::MAX);
    assert!(spin_populations(&large, &opposite, &identity, &basis, &mol).is_err());
    let mut scaled = identity.clone();
    scaled.set(0, 0, 4.);
    assert!(mulliken(&large, &scaled, &basis, &mol).is_err());
    assert!(lowdin(&Ctx::new(), &large, &scaled, &basis, &mol).is_err());
    for (rows, columns) in [(0, 0), (2, 1), (2, 3), (1, 2), (3, 2)] {
        let bad = Matrix::zeros(rows, columns);
        assert!(mulliken(&identity, &bad, &basis, &mol).is_err());
        assert!(spin_populations(&identity, &bad, &identity, &basis, &mol).is_err());
        assert!(spin_populations(&bad, &identity, &identity, &basis, &mol).is_err());
    }
}

#[test]
fn malformed_layouts_are_refused_before_size_arithmetic_or_indexing() {
    let (mol, valid, identity) = fixture();
    for case in 0..4 {
        let mut basis = valid.clone();
        match case {
            0 => basis.shells.clear(),
            1 => basis.shells[0].l = u32::MAX,
            2 => {
                basis.shells[0].l = u32::MAX;
                basis.shells[0].pure = true;
            }
            _ => basis.shells[0].atom = usize::MAX,
        }
        assert_eq!(
            mulliken(&identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            lowdin(&Ctx::new(), &identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            spin_populations(&identity, &identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}

#[test]
fn interleaved_atom_owners_keep_signed_populations_without_normalization() {
    let mol = qemicore_mol::io::xyz::parse("3\nHe3\nHe 0 0 0\nHe 1 0 0\nHe 2 0 0\n", 0, 1).unwrap();
    let basis = BasisSet {
        name: "interleaved supplied layout".into(),
        shells: [2, 0, 2]
            .into_iter()
            .map(|atom| {
                qemicore_basis::Shell::new(0, vec![0.8], &[1.], mol.atoms[atom].position, atom)
                    .unwrap()
            })
            .collect(),
    };
    let overlap = Matrix::identity(3);
    let mut density = Matrix::zeros(3, 3);
    for (i, value) in [-0.75, 1.25, 0.5].into_iter().enumerate() {
        density.set(i, i, value);
    }
    for result in [
        mulliken(&density, &overlap, &basis, &mol).unwrap(),
        lowdin(&Ctx::new(), &density, &overlap, &basis, &mol).unwrap(),
    ] {
        assert_eq!(result.populations, [1.25, 0., -0.25]);
        assert_eq!(result.charges, [0.75, 2., 2.25]);
    }
    let spins = spin_populations(&density, &Matrix::zeros(3, 3), &overlap, &basis, &mol).unwrap();
    assert_eq!(spins, [1.25, 0., -0.25]);
}

#[test]
fn streamed_spin_matches_legacy_difference_bits_and_lowdin_keeps_its_root_policy() {
    let (mol, basis, mut overlap) = fixture();
    overlap.set(0, 1, 0.125);
    overlap.set(1, 0, 0.125);
    let mut alpha = Matrix::zeros(2, 2);
    let mut beta = Matrix::zeros(2, 2);
    let mut difference = Matrix::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            alpha.set(i, j, (i + j + 1) as f64 / 7.);
            beta.set(i, j, (i + j + 2) as f64 / 11.);
            difference.set(i, j, alpha.get(i, j) - beta.get(i, j));
        }
    }
    let expected = mulliken(&difference, &overlap, &basis, &mol)
        .unwrap()
        .populations;
    let actual = spin_populations(&alpha, &beta, &overlap, &basis, &mol).unwrap();
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let mut small_negative = Matrix::identity(2);
    small_negative.set(0, 0, -1e-12);
    let result = lowdin(
        &Ctx::new(),
        &Matrix::identity(2),
        &small_negative,
        &basis,
        &mol,
    )
    .unwrap();
    assert_eq!(result.populations, [1.]);
    small_negative.set(0, 0, -1e-8);
    assert!(lowdin(&Ctx::new(), &alpha, &small_negative, &basis, &mol).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        lowdin(&cancelled, &alpha, &overlap, &basis, &mol)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
}
