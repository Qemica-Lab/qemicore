use super::*;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n", 1, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(2))
}

#[test]
fn finite_but_nonconserving_fits_are_refused_and_refunded() {
    let (mol, basis, mut density) = fixture();
    for magnitude in [1e20, -1e20] {
        density.set(0, 0, magnitude);
        density.set(1, 1, magnitude);
        for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
            let ctx = Ctx::new().with_memory_limit(workspace_bytes(&mol, scheme).unwrap());
            let result = esp(&ctx, &mol, &basis, &density, scheme);
            assert!(
                matches!(result, Err(QError::Numeric { .. })),
                "{scheme:?}: {result:?}"
            );
            assert_eq!(ctx.memory().used(), 0);
            let result = owned::fit(&ctx, &mol, &basis, &density, scheme);
            assert!(
                matches!(result, Err(QError::Numeric { .. })),
                "{scheme:?}: {result:?}"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn finite_density_overflow_is_refused_and_owned_storage_refunded() {
    let (mol, basis, mut density) = fixture();
    // The smaller density keeps the normal system finite but overflows the
    // diagnostic sum of squares; the larger overflows the accumulated RHS.
    for magnitude in [1e155, 1e307] {
        density.set(0, 0, magnitude);
        density.set(1, 1, magnitude);
        for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
            let root = Ctx::new().with_memory_limit(workspace_bytes(&mol, scheme).unwrap());
            let result = esp(&root, &mol, &basis, &density, scheme);
            assert!(
                matches!(result, Err(QError::Numeric { .. })),
                "{magnitude} {scheme:?}: {result:?}"
            );
            assert_eq!(root.memory().used(), 0);
            let result = owned::fit(&root, &mol, &basis, &density, scheme);
            assert!(
                matches!(result, Err(QError::Numeric { .. })),
                "{magnitude} {scheme:?}: {result:?}"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn constrained_solver_refuses_nonfinite_rhs_and_finite_input_overflow() {
    let ctx = Ctx::new();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            solve_symmetric(&ctx, &Matrix::identity(2), &[value, 1.0]),
            Err(QError::Numeric { .. })
        ));
    }
    let mut matrix = Matrix::identity(2);
    matrix.set(0, 0, 0.5);
    assert!(matches!(
        solve_symmetric(&ctx, &matrix, &[f64::MAX, 1.0]),
        Err(QError::Numeric { .. })
    ));
}

#[test]
fn ordinary_fits_preserve_pre_guard_baselines() {
    let (mol, basis, density) = fixture();
    // Captured before the guards; regression anchors, not an independent
    // physical-accuracy oracle. Tolerance allows architecture-class rounding.
    for (scheme, expected) in [
        (
            Scheme::Chelpg,
            [
                0.993_583_657_997_594_1,
                0.006_416_342_002_406_039,
                0.000_632_343_258_002_763_5,
                0.002_721_158_058_389_207,
                76_246.272_334_470_11,
                0.0,
                0.0,
                -0.475_693_355_908_624_55,
            ],
        ),
        (
            Scheme::MerzKollman,
            [
                0.998_064_596_172_146_6,
                0.001_935_403_827_855_453,
                0.000_123_143_384_027_546_56,
                0.000_569_177_340_906_983_8,
                404.439_240_296_789_9,
                0.0,
                0.0,
                -0.482_213_520_275_712,
            ],
        ),
        (
            Scheme::Resp,
            [
                0.997_020_654_509_901_4,
                0.002_979_345_490_100_316,
                0.000_129_916_776_967_158,
                0.000_600_484_437_205_586_2,
                404.450_434_477_284_55,
                0.0,
                0.0,
                -0.480_694_492_125_280_2,
            ],
        ),
    ] {
        let fit = esp(&Ctx::new(), &mol, &basis, &density, scheme).unwrap();
        let values = fit
            .charges
            .iter()
            .copied()
            .chain([fit.rms, fit.relative_rms, fit.conditioning])
            .chain(fit.dipole_au);
        for (actual, expected) in values.zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                "{scheme:?}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn residual_norm_overflow_cannot_masquerade_as_zero_relative_error() {
    let ctx = Ctx::new();
    // An exact fit still has an overflowing reference norm. Checking only
    // the returned RMS pair would incorrectly accept (0, 0).
    for charges in [&[0.0][..], &[1e155][..]] {
        assert!(matches!(
            residual(&ctx, &[1.0], &[1e155], charges),
            Err(QError::Numeric { .. })
        ));
    }
    let actual = residual(&ctx, &[1.0, 2.0], &[2.0, 4.0], &[1.0]).unwrap();
    assert_eq!(actual, ((2.5_f64).sqrt(), 0.5));
    assert_eq!(residual(&ctx, &[1.0], &[0.0], &[0.0]).unwrap(), (0.0, 0.0));
}

#[test]
fn nonfinite_nuclear_potential_is_refused() {
    let (mol, basis, density) = fixture();
    assert!(matches!(
        molecular_potential(&Ctx::new(), &mol, &basis, &density, &[[0.0, 0.0, 0.0]]),
        Err(QError::Numeric { .. })
    ));
}

#[test]
fn solver_checks_dimensions_and_cancellation_before_numerics() {
    let ctx = Ctx::new();
    for rhs in [&[][..], &[1.0][..], &[1.0, 2.0, 3.0][..]] {
        assert!(matches!(
            solve_symmetric(&ctx, &Matrix::identity(2), rhs),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(matches!(
        solve_symmetric(&ctx, &Matrix::zeros(0, 0), &[]),
        Err(QError::InvalidInput { .. })
    ));
    assert_eq!(
        solve_symmetric(&ctx, &Matrix::identity(2), &[2.0, -3.0]).unwrap(),
        (vec![2.0, -3.0], 1.0)
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        solve_symmetric(&ctx, &Matrix::identity(2), &[f64::NAN, 1.0])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        residual(&ctx, &[1.0], &[1e155], &[0.0]).unwrap_err().code(),
        "CANCELLED"
    );
    let (mol, basis, density) = fixture();
    for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
        assert_eq!(
            esp(&ctx, &mol, &basis, &density, scheme)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
