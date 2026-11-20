use super::*;
use crate::cphf::block::BlockSettings;
use qemicore_mol::{Atom, Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0.15, 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(-0.1, -1.3309, -0.7867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn displaced(mol: &Molecule, basis: &BasisSet, coordinate: usize, h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    let atom = &mut mol.atoms[coordinate / 3];
    let mut r = [atom.position.x, atom.position.y, atom.position.z];
    r[coordinate % 3] += h;
    atom.position = Point::bohr(r[0], r[1], r[2]);
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

/// Fixed-origin dipole of a converged reference: `Σ Z R − Tr(P r)`.
fn dipole(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> [f64; 3] {
    let reference = Reference::new(ctx, mol, basis).unwrap();
    let values = position::assemble(ctx, mol, basis, &unit(mol.len(), 0)).unwrap();
    std::array::from_fn(|k| {
        let nuclear: f64 = mol
            .atoms
            .iter()
            .map(|a| f64::from(a.z) * [a.position.x, a.position.y, a.position.z][k])
            .sum();
        nuclear
            - crate::driver::trace_product(&reference.state.density, &real(&values.axes[k], false))
    })
}

#[test]
fn field_route_matches_dipole_differences_and_the_sum_rule() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let apt = reference.atomic_polar_tensor().unwrap();
    assert_eq!(apt.iterations.len(), 3);
    assert!(apt.sum_rule < 1e-7, "sum rule {}", apt.sum_rule);
    let h = 1e-4;
    let mut worst = 0.0_f64;
    for b in 0..9 {
        let (mp, bp) = displaced(&mol, &basis, b, h);
        let (mm, bm) = displaced(&mol, &basis, b, -h);
        let plus = dipole(&ctx, &mp, &bp);
        let minus = dipole(&ctx, &mm, &bm);
        for k in 0..3 {
            let fd = (plus[k] - minus[k]) / (2.0 * h);
            worst = worst.max((fd - apt.tensor[k][b]).abs());
        }
    }
    eprintln!(
        "APT field route vs dipole differences: {worst:.2e}; sum rule {:.1e}",
        apt.sum_rule
    );
    assert!(worst < 2e-6, "{worst}");
}

#[test]
fn nuclear_and_field_routes_agree_and_match_the_per_coordinate_ir_contraction() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let field = reference.atomic_polar_tensor().unwrap();
    let block = reference
        .hessian_block(&BlockSettings {
            retain_densities: true,
            ..BlockSettings::default()
        })
        .unwrap();
    let nuclear = from_nuclear_densities(
        &ctx,
        &mol,
        &basis,
        &reference.state.density,
        &block.densities,
    )
    .unwrap();
    // The existing analytic IR path: one CPHF per coordinate, then the same
    // dipole contraction.
    let per_coordinate: Vec<Matrix<f64>> = (0..9)
        .map(|b| reference.directional(&unit(3, b)).unwrap().relaxed.density)
        .collect();
    let existing = from_nuclear_densities(
        &ctx,
        &mol,
        &basis,
        &reference.state.density,
        &per_coordinate,
    )
    .unwrap();
    for k in 0..3 {
        for b in 0..9 {
            assert!((field.tensor[k][b] - nuclear.tensor[k][b]).abs() < 1e-8);
            assert!((existing.tensor[k][b] - nuclear.tensor[k][b]).abs() < 1e-8);
        }
    }
    assert!(nuclear.sum_rule < 1e-7);
}
