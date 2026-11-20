use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::units::Length;
use qemicore_ints::relativistic::x2c::{self, GaussianNuclei};

const D: [[f64; 3]; 2] = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
fn molecule() -> Molecule {
    qemicore_mol::io::xyz::parse("He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7", 1, 1).unwrap()
}
fn density(h: &MolecularHamiltonian<'_>) -> Matrix<f64> {
    let mut p = Matrix::square(h.overlap.rows());
    p.set(0, 0, 2. / h.overlap.get(0, 0));
    p
}

#[test]
fn supplied_density_product_rule_matches_two_step_dipoles_and_fixed_moving_origins() {
    for finite in [false, true] {
        let ctx = Ctx::new();
        let mol = molecule();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let nuclei =
            GaussianNuclei::from_rms_radii(&[Length::bohr(0.1), Length::bohr(0.2)]).unwrap();
        let build = |m: &Molecule, b: &BasisSet| {
            if finite {
                x2c::gaussian_nuclear_hamiltonian(&ctx, m, b, &nuclei).unwrap()
            } else {
                x2c::point_nuclear_hamiltonian(&ctx, m, b).unwrap()
            }
        };
        let h = build(&mol, &basis);
        let p = density(&h);
        let s = response::Molecular::new(&ctx, &mol, &h)
            .unwrap()
            .directional(&ctx, &D)
            .unwrap();
        let mut dp = Matrix::square(p.rows());
        dp.set(
            0,
            0,
            -2. * s.overlap.get(0, 0).derivative / h.overlap.get(0, 0).powi(2),
        );
        let got = evaluate(&ctx, &mol, &h, &p, &dp, &D).unwrap();
        let original = super::super::dipole(&ctx, &mol, &h, &p).unwrap();
        for k in 0..3 {
            assert!((got.dipole.au[k] - original.dipole.au[k]).abs() < 2e-10);
        }
        assert!(got.electron_count_derivative.abs() < 1e-10);
        for step in [2e-4, 1e-4] {
            let displaced = |step: f64| {
                let mut m = mol.clone();
                for (a, d) in m.atoms.iter_mut().zip(D) {
                    a.position.x += step * d[0];
                    a.position.y += step * d[1];
                    a.position.z += step * d[2];
                }
                let b = BasisSet::build("STO-3G", &m).unwrap();
                let h = build(&m, &b);
                super::super::dipole(&ctx, &m, &h, &density(&h))
                    .unwrap()
                    .dipole
            };
            let plus = displaced(step);
            let minus = displaced(-step);
            for k in 0..3 {
                let moving = (plus.au[k] - minus.au[k]) / (2. * step);
                let fixed =
                    (plus.au[k] + plus.origin[k] - minus.au[k] - minus.origin[k]) / (2. * step);
                assert!((moving - got.moving_origin_derivative[k]).abs() < 5e-6);
                assert!((fixed - got.fixed_origin_derivative[k]).abs() < 5e-6);
            }
        }
    }
}

#[test]
fn translation_count_residuals_owned_admission_and_invalid_tangents_are_explicit() {
    let reference = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let p = density(&h);
    let zero = Matrix::square(p.rows());
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let d = [0.2, -0.3, 0.4];
    let got = evaluate(&ctx, &mol, &h, &p, &zero, &[d; 2]).unwrap();
    for (k, expected) in d.iter().enumerate() {
        assert!(got.moving_origin_derivative[k].abs() < 2e-9);
        assert!((got.fixed_origin_derivative[k] - expected).abs() < 2e-9);
    }
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert!(evaluate(&ctx, &mol, &h, &p, &zero, &D).is_err());
    drop(held);
    assert!(
        evaluate(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1),
            &mol,
            &h,
            &p,
            &zero,
            &D
        )
        .is_err()
    );
    assert!(evaluate(&ctx, &mol, &h, &zero, &zero, &D).is_err());
    assert!(evaluate(&ctx, &mol, &h, &p, &p, &D).is_err());
    assert!(evaluate(&ctx, &mol, &h, &p, &zero, &D[..1]).is_err());
    let mut bad = zero.clone();
    bad.set(0, 1, f64::NAN);
    assert!(evaluate(&ctx, &mol, &h, &p, &bad, &D).is_err());
    let mut residual = zero.clone();
    residual.set(0, 0, 1e-9);
    let got = evaluate(&ctx, &mol, &h, &p, &residual, &[[0.; 3]; 2]).unwrap();
    assert!(got.electron_count_derivative > 0.);
    for k in 0..3 {
        assert!(
            (got.fixed_origin_derivative[k] - got.moving_origin_derivative[k]
                + got.electron_count_derivative * got.dipole.origin[k])
                .abs()
                < 1e-12
        );
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        evaluate(&ctx, &mol, &h, &p, &zero, &D),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn late_cancellation_does_not_return_partial_operator_or_dipole_response() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        stage: &'static str,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.stage) && matches!(p.detail, Detail::Leave { .. }) {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for stage in ["x2c/position-response", "x2c-dipole-response/evaluate"] {
        let reference = Ctx::new();
        let mol = molecule();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            stage,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let p = density(&h);
        let zero = Matrix::square(p.rows());
        assert!(matches!(
            evaluate(&ctx, &mol, &h, &p, &zero, &[[0.; 3]; 2]),
            Err(QError::Cancelled { .. })
        ));
        assert!(watch.fired.load(Ordering::SeqCst));
        assert_eq!(ctx.memory().used(), 0);
    }
}
