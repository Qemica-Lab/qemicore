use super::*;
use crate::relativistic::x2c::{
    GaussianNuclei, gaussian_nuclear_hamiltonian, point_nuclear_hamiltonian,
};
use qemicore_basis::Shell;
use qemicore_common::units::Length;
use qemicore_mol::{Atom, Point};

pub(super) fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(0.3, 0.4, 1.7)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

pub(super) fn hamiltonian<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &NuclearModel,
) -> MolecularHamiltonian<'a> {
    match model {
        NuclearModel::Point => point_nuclear_hamiltonian(ctx, mol, basis).unwrap(),
        NuclearModel::Gaussian(g) => gaussian_nuclear_hamiltonian(ctx, mol, basis, g).unwrap(),
    }
}

pub(super) fn shift(
    mol: &Molecule,
    basis: &BasisSet,
    seed: &[[f64; 3]],
    step: f64,
) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    for (a, d) in m.atoms.iter_mut().zip(seed) {
        a.position.x += step * d[0];
        a.position.y += step * d[1];
        a.position.z += step * d[2];
    }
    let mut b = basis.clone();
    for shell in &mut b.shells {
        shell.center = m.atoms[shell.atom].position;
    }
    (m, b)
}

#[test]
fn contracted_point_gaussian_and_cartesian_pure_d_directions_match_full_rebuilds() {
    let ctx = Ctx::new();
    let (mol, original) = system();
    let seed = [[0.1, -0.3, 0.2], [-0.2, 0.4, -0.1]];
    for pure in [false, true] {
        let mut basis = original.clone();
        for atom in 0..2 {
            let mut shell = Shell::new(
                2,
                vec![0.7, 1.9],
                &[0.8, -0.15],
                mol.atoms[atom].position,
                atom,
            )
            .unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        for model in [
            NuclearModel::Point,
            NuclearModel::Gaussian(
                GaussianNuclei::from_rms_radii(&[Length::bohr(0.1), Length::bohr(0.2)]).unwrap(),
            ),
        ] {
            let h = hamiltonian(&ctx, &mol, &basis, &model);
            let reference = Molecular::new(&ctx, &mol, &h).unwrap();
            let got = reference.directional(&ctx, &seed).unwrap();
            assert!(got.metric_residual < 1e-8);
            for step in [2e-4, 1e-4] {
                let (mp, bp) = shift(&mol, &basis, &seed, step);
                let (mm, bm) = shift(&mol, &basis, &seed, -step);
                let hp = hamiltonian(&ctx, &mp, &bp, &model);
                let hm = hamiltonian(&ctx, &mm, &bm, &model);
                for (dual, base, plus, minus) in [
                    (&got.hcore, &h.hcore, &hp.hcore, &hm.hcore),
                    (&got.overlap, &h.overlap, &hp.overlap, &hm.overlap),
                ] {
                    for i in 0..dual.rows() {
                        for j in 0..dual.cols() {
                            assert_eq!(dual.get(i, j).value.to_bits(), base.get(i, j).to_bits());
                            let fd = (plus.get(i, j) - minus.get(i, j)) / (2. * step);
                            assert!(
                                (dual.get(i, j).derivative - fd).abs() < 5e-6,
                                "pure={pure} step={step} ({i},{j}) derivative={} fd={fd}",
                                dual.get(i, j).derivative
                            );
                        }
                    }
                }
                for (d, p, m) in [
                    (
                        &got.large_component,
                        &hp.large_component,
                        &hm.large_component,
                    ),
                    (
                        &got.small_component,
                        &hp.small_component,
                        &hm.small_component,
                    ),
                ] {
                    for i in 0..d.rows() {
                        for j in 0..d.cols() {
                            assert!(
                                (d.get(i, j) - (p.get(i, j) - m.get(i, j)) / (2. * step)).abs()
                                    < 5e-6
                            );
                        }
                    }
                }
                let nuclear = |m: &Molecule| match &model {
                    NuclearModel::Point => m.nuclear_repulsion().unwrap(),
                    NuclearModel::Gaussian(g) => g.repulsion(&ctx, m).unwrap().as_hartree(),
                };
                assert!(
                    (got.nuclear.derivative - (nuclear(&mp) - nuclear(&mm)) / (2. * step)).abs()
                        < 1e-7
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn molecular_response_translation_linearity_and_zero_direction() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let r = Molecular::new(&ctx, &mol, &h).unwrap();
    for seed in [[[0.; 3]; 2], [[0.2, -0.3, 0.4]; 2]] {
        let got = r.directional(&ctx, &seed).unwrap();
        for i in 0..got.hcore.rows() {
            for j in 0..got.hcore.cols() {
                assert!(got.hcore.get(i, j).derivative.abs() < 1e-9);
                assert!(got.overlap.get(i, j).derivative.abs() < 1e-10);
            }
        }
        assert!(got.nuclear.derivative.abs() < 1e-12);
    }
    let a = r
        .directional(&ctx, &[[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4]])
        .unwrap();
    let b = r
        .directional(&ctx, &[[0.2, 0.4, 0.6], [-0.4, 0.2, 0.8]])
        .unwrap();
    for i in 0..a.hcore.rows() {
        for j in 0..a.hcore.cols() {
            assert!(
                (b.hcore.get(i, j).derivative - 2. * a.hcore.get(i, j).derivative).abs() < 1e-10
            );
        }
    }
}

#[test]
fn molecular_admission_invalid_seeds_and_mutated_lifts_release_memory() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let mut h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let prepare = Ctx::new().with_memory_limit(MOLECULAR_PREPARE_BYTES);
    let r = Molecular::new(&prepare, &mol, &h).unwrap();
    assert_eq!(prepare.memory().used(), 9 << 20);
    let low = Ctx::new().with_memory_limit(MOLECULAR_DIRECTION_BYTES - 1);
    assert_eq!(
        r.directional(&low, &[[0.; 3]; 2]).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(MOLECULAR_DIRECTION_BYTES);
    let got = r.directional(&exact, &[[0.; 3]; 2]).unwrap();
    assert_eq!(exact.memory().used(), 1 << 20);
    drop(got);
    assert_eq!(
        r.directional(&exact, &[[0.; 3]; 1]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        r.directional(&exact, &[[f64::NAN; 3]; 2])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    exact.cancel_token().cancel();
    assert_eq!(
        r.directional(&exact, &[[0.; 3]; 2]).unwrap_err().code(),
        "CANCELLED"
    );
    drop(r);
    assert_eq!(prepare.memory().used(), 0);
    h.large_component.set(0, 0, 123.);
    assert_eq!(
        Molecular::new(&prepare, &mol, &h).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(prepare.memory().used(), 0);
}

/// The assembly returns the refusal for a scalar nested one level above the
/// Boys certificate, for both nuclear models: the point-nucleus attraction
/// kernel beneath it can only panic.
#[test]
fn assembly_refuses_a_third_order_scalar_by_name() {
    use qemicore_tensor::dual::HyperDual;
    type Third = Dual<HyperDual>;
    assert_eq!(
        <Third as Real>::ORDER,
        crate::boys::BOYS_CERTIFICATE.order() + 1
    );
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let third: Vec<[Third; 3]> = mol
        .atoms
        .iter()
        .map(|atom| {
            [atom.position.x, atom.position.y, atom.position.z].map(|x| Dual {
                value: HyperDual::directions(x, 1., 1.),
                derivative: HyperDual::directions(1., 0., 0.),
            })
        })
        .collect();
    let second: Vec<[HyperDual; 3]> = third.iter().map(|p| p.map(|x| x.value)).collect();
    for model in [
        NuclearModel::Point,
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&[Length::bohr(0.1), Length::bohr(0.2)]).unwrap(),
        ),
    ] {
        let refused = assemble(&ctx, &mol, &basis, &model, &third).unwrap_err();
        assert_eq!(refused.code(), "UNSUPPORTED");
        let text = refused.to_string();
        assert!(text.contains("boys_ladder_real_into"), "{text}");
        assert!(text.contains("through derivative order 2"), "{text}");
        // The certified depth is unaffected.
        assert!(assemble(&ctx, &mol, &basis, &model, &second).is_ok());
    }
}
