use super::super::tests::{hamiltonian, shift, system};
use super::*;
use crate::relativistic::x2c::{GaussianNuclei, NuclearModel, picture_change};
use qemicore_basis::Shell;
use qemicore_common::units::Length;
use qemicore_mol::Point;

const D: [[f64; 3]; 2] = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
const O: [f64; 3] = [0.2, -0.3, 0.4];
const DO: [f64; 3] = [0.1, 0.05, -0.1];
fn origin() -> [Dual; 3] {
    std::array::from_fn(|k| Dual {
        value: O[k],
        derivative: DO[k],
    })
}

#[test]
fn complete_position_matches_two_step_redecoupled_point_gaussian_pure_cartesian_spd() {
    let ctx = Ctx::new();
    let (mol, original) = system();
    for pure in [false, true] {
        let mut basis = original.clone();
        for (atom, l) in [(0, 1), (1, 2)] {
            let mut shell = Shell::new(
                l,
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
            let got = reference.position(&ctx, &D, origin()).unwrap();
            assert!(got.metric_residual < 1e-8);
            for step in [2e-4, 1e-4] {
                let (mp, bp) = shift(&mol, &basis, &D, step);
                let (mm, bm) = shift(&mol, &basis, &D, -step);
                let hp = hamiltonian(&ctx, &mp, &bp, &model);
                let hm = hamiltonian(&ctx, &mm, &bm, &model);
                let op = Point::bohr(
                    O[0] + step * DO[0],
                    O[1] + step * DO[1],
                    O[2] + step * DO[2],
                );
                let om = Point::bohr(
                    O[0] - step * DO[0],
                    O[1] - step * DO[1],
                    O[2] - step * DO[2],
                );
                for axis in Axis::ALL {
                    let base = picture_change::position(
                        &ctx,
                        &mol,
                        &h,
                        Point::bohr(O[0], O[1], O[2]),
                        axis,
                    )
                    .unwrap();
                    let plus = picture_change::position(&ctx, &mp, &hp, op, axis).unwrap();
                    let minus = picture_change::position(&ctx, &mm, &hm, om, axis).unwrap();
                    for i in 0..basis.n_functions() {
                        for j in 0..basis.n_functions() {
                            let x = got.position[axis.index()].get(i, j);
                            assert!((x.value - base.matrix.get(i, j)).abs() < 2e-10);
                            let fd = (plus.matrix.get(i, j) - minus.matrix.get(i, j)) / (2. * step);
                            assert!(
                                (x.derivative - fd).abs() < 5e-6,
                                "{pure}/{model:?}/{axis:?}/{step}/{i}/{j}: {} vs {fd}",
                                x.derivative
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn origin_transport_translation_linearity_and_zero_direction_are_explicit() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&ctx, &mol, &basis, &NuclearModel::Point);
    let reference = Molecular::new(&ctx, &mol, &h).unwrap();
    let zero = [Dual::constant(0.); 3];
    let translation = [0.2, -0.3, 0.4];
    let fixed = reference.position(&ctx, &[translation; 2], zero).unwrap();
    let moving = reference
        .position(
            &ctx,
            &[translation; 2],
            translation.map(|d| Dual {
                value: 0.,
                derivative: d,
            }),
        )
        .unwrap();
    let shifted = reference.position(&ctx, &D, origin()).unwrap();
    let base = reference.position(&ctx, &D, zero).unwrap();
    let scaled = reference
        .position(
            &ctx,
            &D.map(|d| d.map(|v| -2. * v)),
            origin().map(|x| Dual {
                value: x.value,
                derivative: -2. * x.derivative,
            }),
        )
        .unwrap();
    let none = reference.position(&ctx, &[[0.; 3]; 2], zero).unwrap();
    for (k, translation) in translation.iter().enumerate() {
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert!(
                    (fixed.position[k].get(i, j).derivative - translation * h.overlap.get(i, j))
                        .abs()
                        < 2e-9
                );
                assert!(moving.position[k].get(i, j).derivative.abs() < 2e-9);
                let expected = base.position[k].get(i, j) - origin()[k] * base.overlap.get(i, j);
                let got = shifted.position[k].get(i, j);
                assert!((got.value - expected.value).abs() < 2e-10);
                assert!((got.derivative - expected.derivative).abs() < 2e-9);
                assert!(
                    (scaled.position[k].get(i, j).derivative + 2. * got.derivative).abs() < 2e-9
                );
                assert!(none.position[k].get(i, j).derivative.abs() < 2e-12);
            }
        }
    }
}

#[test]
fn position_response_admission_owned_output_and_bad_inputs_are_guarded() {
    let root = Ctx::new();
    let (mol, basis) = system();
    let h = hamiltonian(&root, &mol, &basis, &NuclearModel::Point);
    let reference = Molecular::new(&root, &mol, &h).unwrap();
    let ctx = Ctx::new().with_memory_limit(POSITION_DIRECTION_BYTES);
    let got = reference.position(&ctx, &D, origin()).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert!(reference.position(&ctx, &D, origin()).is_err());
    drop(reference);
    assert!(got.position[0].get(0, 0).derivative.is_finite());
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    let reference = Molecular::new(&root, &mol, &h).unwrap();
    assert!(
        reference
            .position(
                &Ctx::new().with_memory_limit(POSITION_DIRECTION_BYTES - 1),
                &D,
                origin()
            )
            .is_err()
    );
    assert!(reference.position(&ctx, &D[..1], origin()).is_err());
    let mut bad = origin();
    bad[1].derivative = f64::NAN;
    assert!(reference.position(&ctx, &D, bad).is_err());
    bad = origin();
    bad[0].value = 1e7;
    assert!(reference.position(&ctx, &D, bad).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        reference.position(&ctx, &D, origin()),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
