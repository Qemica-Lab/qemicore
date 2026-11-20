use super::*;
use crate::relativistic::x2c::{decouple_at_speed, point_nuclear_integrals};
use qemicore_basis::contraction::decontract;
use qemicore_common::units::SPEED_OF_LIGHT_AU;
use qemicore_mol::{Atom, Point};

fn water() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1173, -0.2061, 0.3127)).unwrap(),
            Atom::new("H", Point::bohr(0.7092, -0.6513, 1.9629)).unwrap(),
            Atom::new("H", Point::bohr(-1.2332, -1.3646, -0.0126)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

fn relative(a: &[Matrix<f64>; 3], b: &[Matrix<f64>; 3]) -> f64 {
    let scale = b.iter().map(Matrix::max_abs).fold(0.0, f64::max);
    a.iter()
        .zip(b)
        .map(|(x, y)| x.axpy(-1.0, y).unwrap().max_abs())
        .fold(0.0, f64::max)
        / scale
}

/// With the decoupling at `f c`, the picture change of the primitive
/// Breit–Pauli operator falls as `1/f²`: the nonrelativistic limit is the
/// Breit–Pauli operator, approached at the rate of a first relativistic
/// correction.
#[test]
fn the_picture_change_vanishes_as_one_over_c_squared() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let expansion = decontract(&ctx, &basis, 128).unwrap();
    let primitive = expansion.basis();
    let ints = point_nuclear_integrals(&ctx, &mol, primitive).unwrap();
    let z = crate::magnetic::paramagnetic_spin_orbit_sum(&ctx, primitive, &nuclei(&mol)).unwrap();
    let deviation = |factor: f64| {
        let h = decouple_at_speed(
            &ctx,
            &ints.overlap,
            &ints.kinetic,
            &ints.potential,
            &ints.momentum_potential,
            factor * SPEED_OF_LIGHT_AU,
        )
        .unwrap();
        let lift = h.decoupling.matmul(&h.renormalization).unwrap();
        relative(&transform(&z, &lift).unwrap(), &z)
    };
    let (d1, d10, d30) = (deviation(1.0), deviation(10.0), deviation(30.0));
    assert!(d1 > 1e-4 && d1 < 1e-2, "picture change at c: {d1:e}");
    for (ratio, expected) in [(d10 / d1, 1e-2), (d30 / d10, 1.0 / 9.0)] {
        assert!(
            (ratio / expected - 1.0).abs() < 0.05,
            "ratio {ratio:e}, expected {expected:e} (d = {d1:e}, {d10:e}, {d30:e})"
        );
    }
}

#[test]
fn an_identity_lift_returns_the_operator() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let z = super::super::breit_pauli_one_electron(&ctx, &mol, &basis).unwrap();
    let same = transform(&z, &Matrix::identity(basis.n_functions())).unwrap();
    assert!(relative(&same, &z) < 1e-15);
}

#[test]
#[allow(clippy::float_cmp, reason = "the antisymmetrisation is exact")]
fn the_operator_is_smaller_than_breit_pauli_and_antisymmetric() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let one = one_electron(&ctx, &mol, &basis).unwrap();
    assert_eq!(one.primitive_functions, 21);
    assert!(one.relative_change > 1e-4 && one.relative_change < 1e-3);
    let norm = |m: &[Matrix<f64>; 3]| m.iter().map(Matrix::norm_squared).sum::<f64>().sqrt();
    assert!(norm(&one.matrices) < norm(&one.breit_pauli));
    for m in &one.matrices {
        assert_eq!(m.axpy(1.0, &m.transpose()).unwrap().max_abs(), 0.0);
    }
}
