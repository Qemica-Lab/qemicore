use super::*;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Point};

fn fixture() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

#[test]
fn supplied_density_product_rule_and_both_origins_match_native_differences() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture();
    // Arbitrary supplied density: this API does not claim an SCF solution or
    // certify charge conservation. Compare its documented fixed-Q functional.
    let p = Matrix::from_col_major(2, 2, vec![0.8, 0.2, 0.2, 0.6]).unwrap();
    let dp = Matrix::from_col_major(2, 2, vec![0.1, -0.3, -0.3, 0.2]).unwrap();
    let direction = [[0.2, -0.3, 0.4], [-0.1, 0.2, -0.2]];
    let response = evaluate(&ctx, &mol, &basis, &p, &dp, &direction).unwrap();
    let value = super::super::dipole(&ctx, &MdEngine, &mol, &basis, &p).unwrap();
    for k in 0..3 {
        assert!((response.dipole.au[k] - value.au[k]).abs() < 1e-12);
    }
    for step in [1e-5, 5e-6] {
        let displaced = |h: f64| {
            let mut m = mol.clone();
            for (atom, d) in m.atoms.iter_mut().zip(direction) {
                let r = atom.position;
                atom.position = Point::bohr(r.x + h * d[0], r.y + h * d[1], r.z + h * d[2]);
            }
            let b = BasisSet::build("STO-3G", &m).unwrap();
            super::super::dipole(&ctx, &MdEngine, &m, &b, &p.axpy(h, &dp).unwrap()).unwrap()
        };
        let (plus, minus) = (displaced(step), displaced(-step));
        for k in 0..3 {
            let moving = (plus.au[k] - minus.au[k]) / (2. * step);
            let origin = (plus.origin[k] - minus.origin[k]) / (2. * step);
            assert!((response.moving_origin_derivative[k] - moving).abs() < 2e-8);
            assert!((response.fixed_origin_derivative[k] - moving - origin).abs() < 2e-8);
            assert!((response.origin_derivative[k] - origin).abs() < 2e-8);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_density_seed_and_resource_failures_do_not_leak() {
    let (mol, basis) = fixture();
    let p = Matrix::identity(2);
    let zero = Matrix::zeros(2, 2);
    let d = [[0.; 3]; 2];
    let ctx = Ctx::new();
    for case in 0..3 {
        let mut bad = p.clone();
        match case {
            0 => bad = Matrix::zeros(1, 1),
            1 => bad.set(0, 1, f64::NAN),
            _ => bad.set(0, 0, f64::INFINITY),
        }
        assert!(evaluate(&ctx, &mol, &basis, &bad, &zero, &d).is_err());
        assert!(evaluate(&ctx, &mol, &basis, &p, &bad, &d).is_err());
    }
    let mut asymmetric = zero.clone();
    asymmetric.set(0, 1, 0.1);
    assert!(evaluate(&ctx, &mol, &basis, &p, &asymmetric, &d).is_err());
    assert!(evaluate(&ctx, &mol, &basis, &p, &zero, &[]).is_err());
    let mut bad_mol = mol.clone();
    bad_mol.multiplicity = 0;
    assert!(evaluate(&ctx, &bad_mol, &basis, &p, &zero, &d).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let short =
        Ctx::new().with_memory_limit(position::OUTPUT_BYTES + position::WORKSPACE_BYTES - 1);
    assert_eq!(
        evaluate(&short, &mol, &basis, &p, &zero, &d)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(position::OUTPUT_BYTES + WORKSPACE_BYTES);
    evaluate(&exact, &mol, &basis, &p, &zero, &d).unwrap();
    assert_eq!(exact.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        evaluate(&ctx, &mol, &basis, &p, &zero, &d)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
