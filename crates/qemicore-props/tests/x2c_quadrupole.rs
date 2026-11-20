//! Native same-decoupling expectations, without an external chemistry oracle.
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::{QError, ctx::Ctx};
use qemicore_ints::{MdEngine, relativistic::x2c};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::{
    Quadrupole,
    x2c::{WORKSPACE_BYTES, quadrupole},
};
use qemicore_tensor::dense::Matrix;

fn system(transform: impl Fn([f64; 3]) -> [f64; 3]) -> (Molecule, BasisSet) {
    let atoms = [("He", [-0.3, 0.1, -0.8]), ("H", [0.2, -0.2, 0.7])]
        .into_iter()
        .map(|(name, r)| {
            let r = transform(r);
            Atom::new(name, Point::bohr(r[0], r[1], r[2])).unwrap()
        })
        .collect();
    let mol = Molecule::new(atoms, 2, 2).unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    basis.shells = vec![
        Shell::new(0, vec![1.1], &[1.], mol.atoms[0].position, 0).unwrap(),
        Shell::new(0, vec![0.7], &[1.], mol.atoms[1].position, 1).unwrap(),
    ];
    (mol, basis)
}
fn density(h: &x2c::MolecularHamiltonian<'_>) -> Matrix<f64> {
    // A deliberately asymmetric supplied density, normalized in its AO metric.
    let mut p = Matrix::from_col_major(2, 2, vec![0.7, 0.1, 0.1, 0.3]).unwrap();
    let norm: f64 = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| p.get(i, j) * h.overlap.get(j, i))
        .sum();
    for i in 0..2 {
        for j in 0..2 {
            p.set(i, j, p.get(i, j) / norm);
        }
    }
    p
}
fn near(a: &Quadrupole, b: &Quadrupole, tol: f64) {
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (a.traceless_au[i][j] - b.traceless_au[i][j]).abs() < tol,
                "({i},{j}) {:?} != {:?}",
                a.traceless_au,
                b.traceless_au
            );
        }
    }
}

#[test]
fn nonrelativistic_lift_limit_matches_existing_buckingham_quadrupole() {
    let ctx = Ctx::new();
    let (mol, basis) = system(|r| r);
    let mut h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = density(&h);
    // Original and primitive bases coincide: identity large and zero small lifts
    // independently reduce the property to the ordinary AO second moments.
    h.large_component = Matrix::identity(2);
    h.small_component = Matrix::square(2);
    let got = quadrupole(&ctx, &mol, &h, &p).unwrap();
    let expected = qemicore_props::quadrupole(&ctx, &MdEngine::new(), &mol, &basis, &p).unwrap();
    near(&got.quadrupole, &expected, 2e-13);
    assert!((got.electron_count - 1.).abs() < 1e-14);
}

#[test]
fn ionic_quadrupoles_transform_covariantly_for_point_and_gaussian_nuclei() {
    let ctx = Ctx::new();
    for finite in [false, true] {
        let run = |transform: fn([f64; 3]) -> [f64; 3]| {
            let (mol, basis) = system(transform);
            let nuclei = x2c::GaussianNuclei::from_rms_radii(&[
                qemicore_common::units::Length::bohr(0.02),
                qemicore_common::units::Length::bohr(0.03),
            ])
            .unwrap();
            let h = if finite {
                x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap()
            } else {
                x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap()
            };
            quadrupole(&ctx, &mol, &h, &density(&h)).unwrap().quadrupole
        };
        let base = run(|r| r);
        let translated = run(|r| [r[0] + 0.7, r[1] - 0.5, r[2] + 0.3]);
        near(&base, &translated, 2e-10);
        let rotated = run(|r| [-r[1], r[0], r[2]]);
        let indices = [1, 0, 2];
        let signs = [-1., 1., 1.];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (rotated.traceless_au[i][j]
                        - signs[i] * signs[j] * base.traceless_au[indices[i]][indices[j]])
                        .abs()
                        < 2e-10
                );
                assert_eq!(
                    base.traceless_au[i][j].to_bits(),
                    base.traceless_au[j][i].to_bits()
                );
            }
        }
        assert!(
            (base.traceless_au[0][0] + base.traceless_au[1][1] + base.traceless_au[2][2]).abs()
                < 2e-14
        );
        for (k, shift) in [0.7, -0.5, 0.3].into_iter().enumerate() {
            assert!((translated.origin[k] - base.origin[k] - shift).abs() < 2e-15);
        }
    }
}

#[test]
fn spherical_atomic_density_has_zero_traceless_quadrupole() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.2, -0.3, 0.4)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = Matrix::from_col_major(1, 1, vec![2. / h.overlap.get(0, 0)]).unwrap();
    let got = quadrupole(&ctx, &mol, &h, &p).unwrap();
    assert!(
        got.quadrupole
            .traceless_au
            .iter()
            .flatten()
            .all(|x| x.abs() < 3e-13)
    );
}

#[test]
fn property_admission_cancellation_and_density_refusals_do_not_leak() {
    let reference = Ctx::new();
    let (mol, basis) = system(|r| r);
    let h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let mut p = density(&h);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    quadrupole(&ctx, &mol, &h, &p).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert!(matches!(
        quadrupole(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1),
            &mol,
            &h,
            &p
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    assert!(quadrupole(&ctx, &mol, &h, &Matrix::square(1)).is_err());
    p.set(0, 0, p.get(0, 0) + 0.1);
    assert!(quadrupole(&ctx, &mol, &h, &p).is_err());
    p.set(0, 0, f64::NAN);
    assert!(quadrupole(&ctx, &mol, &h, &p).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        quadrupole(&ctx, &mol, &h, &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
