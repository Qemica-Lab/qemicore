//! Refusal boundaries shared by the four automatic electric-moment APIs.
use large_finite_engine::LargeFinite;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx, units::DEBYE_PER_AU_DIPOLE};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Molecule, io::Format};
use qemicore_tensor::dense::Matrix;
use refusal_engine::Never;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::parse("1\nHe\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(1))
}

fn moment(
    rank: u8,
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<()> {
    match rank {
        1 => crate::dipole(ctx, engine, mol, basis, density).map(|_| ()),
        2 => crate::quadrupole(ctx, engine, mol, basis, density).map(|_| ()),
        3 => crate::octupole(ctx, engine, mol, basis, density).map(|_| ()),
        4 => crate::hexadecapole(ctx, engine, mol, basis, density).map(|_| ()),
        _ => unreachable!(),
    }
}

mod refusal_engine {
    use super::*;
    pub(super) struct Never;
    impl IntegralEngine for Never {
        fn name(&self) -> &'static str {
            "no-integral-work"
        }
        fn one_electron(
            &self,
            _: &Ctx,
            _: &Molecule,
            _: &BasisSet,
            _: OneElectronOperator,
            _: Derivative,
        ) -> Result<Matrix<f64>> {
            panic!("invalid input reached the integral engine")
        }
        fn eri_dense(
            &self,
            _: &Ctx,
            _: &BasisSet,
            _: Screening,
            _: Derivative,
        ) -> Result<Vec<f64>> {
            panic!("moments do not need ERIs")
        }
    }
}

#[test]
fn overflowing_nuclear_shifts_are_not_successful_nonfinite_moments() {
    let (mut mol, basis, density) = fixture();
    // Finite supplied coordinates; the borrowed Gaussian remains at zero.
    // Native electronic dipoles are finite, but the nuclear sum overflows.
    mol.atoms[0].position.x = f64::MAX;
    for rank in 1..=4 {
        let ctx = Ctx::new();
        let error = moment(rank, &ctx, &MdEngine, &mol, &basis, &density).unwrap_err();
        assert_eq!(error.code(), "NUMERIC", "rank {rank}: {error:?}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_shells_are_validated_before_unchecked_function_counts() {
    let (mol, basis, density) = fixture();
    for pure in [false, true] {
        let mut bad = basis.clone();
        bad.shells[0].l = u32::MAX;
        bad.shells[0].pure = pure;
        for rank in 1..=4 {
            let error = moment(rank, &Ctx::new(), &Never, &mol, &bad, &density).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT", "rank {rank}: {error:?}");
        }
    }
}

#[test]
fn invalid_molecular_fields_are_refused_before_integral_work() {
    let (mol, basis, density) = fixture();
    for change in 0..6 {
        let mut bad = mol.clone();
        match change {
            0 => bad.atoms.clear(),
            1 => bad.multiplicity = 0,
            2 => bad.atoms[0].position.x = f64::NAN,
            3 => bad.atoms[0].position.y = f64::INFINITY,
            4 => bad.atoms[0].z = 0,
            _ => bad.atoms[0].z = u32::MAX,
        }
        for rank in 1..=4 {
            let ctx = Ctx::new();
            let error = moment(rank, &ctx, &Never, &bad, &basis, &density).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT", "rank {rank}: {error:?}");
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn dipole_magnitude_preserves_normal_bits_and_scales_extreme_finite_values() {
    for au in [[0.3, -0.7, 1.2], [0.0; 3]] {
        let legacy = au.iter().map(|c| c * c).sum::<f64>().sqrt() * DEBYE_PER_AU_DIPOLE;
        let actual = crate::Dipole {
            au,
            origin: [0.0; 3],
        }
        .magnitude_debye();
        assert_eq!(actual.to_bits(), legacy.to_bits());
    }
    for scale in [1e200, 1e-200] {
        let au = [3.0 * scale, 4.0 * scale, 0.0];
        let actual = crate::Dipole {
            au,
            origin: [0.0; 3],
        }
        .magnitude_debye();
        let expected = 5.0 * scale * DEBYE_PER_AU_DIPOLE;
        assert!(
            (actual / expected - 1.0).abs() < 1e-15,
            "{actual} != {expected}"
        );
    }
}

#[test]
fn native_moments_refund_short_budgets_and_propagate_cancellation() {
    let (mol, basis, density) = fixture();
    for rank in 1..=4 {
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            moment(rank, &ctx, &MdEngine, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            moment(rank, &ctx, &Never, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        moment(rank, &Ctx::new(), &MdEngine, &mol, &basis, &density).unwrap();
    }
}

#[test]
fn malformed_densities_are_refused_before_integral_work() {
    let (mol, basis, _) = fixture();
    for density in [
        Matrix::zeros(1, 2),
        Matrix::zeros(0, 0),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
        Matrix::from_col_major(1, 1, vec![f64::INFINITY]).unwrap(),
        Matrix::from_col_major(1, 1, vec![f64::NEG_INFINITY]).unwrap(),
    ] {
        for rank in 1..=4 {
            let ctx = Ctx::new();
            let error = moment(rank, &ctx, &Never, &mol, &basis, &density).unwrap_err();
            assert!(matches!(error.code(), "NUMERIC" | "INVALID_INPUT"));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

mod large_finite_engine {
    use super::*;
    pub(super) struct LargeFinite;
    impl IntegralEngine for LargeFinite {
        fn name(&self) -> &'static str {
            "finite-matrix-overflow-probe"
        }
        fn one_electron(
            &self,
            _: &Ctx,
            _: &Molecule,
            _: &BasisSet,
            _: OneElectronOperator,
            _: Derivative,
        ) -> Result<Matrix<f64>> {
            Matrix::from_col_major(1, 1, vec![f64::MAX / 2.0])
        }
        fn eri_dense(
            &self,
            ctx: &Ctx,
            basis: &BasisSet,
            screening: Screening,
            derivative: Derivative,
        ) -> Result<Vec<f64>> {
            Never.eri_dense(ctx, basis, screening, derivative)
        }
    }
}

#[test]
fn finite_electronic_traces_do_not_hide_projection_or_report_unit_overflow() {
    let (mol, basis, density) = fixture();
    // Every matrix/trace is finite. Dipole components overflow only in Debye;
    // higher ranks overflow during trace removal, not inside the engine.
    for rank in 1..=4 {
        let ctx = Ctx::new();
        let error = moment(rank, &ctx, &LargeFinite, &mol, &basis, &density).unwrap_err();
        assert_eq!(error.code(), "NUMERIC", "rank {rank}: {error:?}");
        assert_eq!(ctx.memory().used(), 0);
    }
}
