use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};

#[test]
fn block_rohf_hessian_matches_the_per_coordinate_path() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis, crate::rohf::Convention::default()).unwrap();
    let old = reference.hessian().unwrap();
    let new = reference.hessian_block(&BlockSettings::default()).unwrap();
    let difference = max_difference(&old.matrix, &new.hessian.matrix);
    eprintln!(
        "OH STO-3G ROHF: |ΔH| {difference:.2e}; CG iterations {} vs block products {} (rounds {}); \
         linear consistency {:.2e}",
        old.iterations.iter().sum::<usize>(),
        new.report.products,
        new.report.rounds,
        new.report.linear_consistency
    );
    assert!(difference < 1e-7, "{difference}");
    assert!(new.report.linear_consistency < 1e-9);
    for (g, h) in old.gradient.iter().zip(&new.hessian.gradient) {
        for k in 0..3 {
            assert!((g[k] - h[k]).abs() < 1e-12);
        }
    }
}

/// At a loose tolerance the affine Hessian (no metric term for ROHF) must
/// still reproduce the full assembly, and the first-order estimate must
/// account for the error against a tight solve.
#[test]
fn loose_rohf_solve_keeps_the_affine_identity_and_error_estimate() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("3-21G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis, crate::rohf::Convention::default()).unwrap();
    let tight = reference
        .hessian_block(&BlockSettings {
            tolerance: 1e-11,
            ..BlockSettings::default()
        })
        .unwrap();
    let loose = reference
        .hessian_block(&BlockSettings {
            tolerance: 1e-2,
            ..BlockSettings::default()
        })
        .unwrap();
    let error = max_difference(&loose.hessian.matrix, &tight.hessian.matrix);
    let corrected = max_difference(
        &loose
            .hessian
            .matrix
            .axpy(-1., &loose.error.first_order)
            .unwrap(),
        &tight.hessian.matrix,
    );
    eprintln!(
        "ROHF 3-21G tol 1e-2: |H−H*| {error:.2e}, after estimate {corrected:.2e}, linear \
         consistency {:.1e}, residual {:.1e}",
        loose.report.linear_consistency,
        loose.report.history.last().unwrap()
    );
    assert!(loose.report.linear_consistency < 1e-9);
    assert!(corrected <= error + 1e-12);
}

/// The frequency rule must not stop on a prediction that cannot be
/// nonzero: the ROHF first-order estimate vanishes in a Galerkin subspace,
/// so the rule has to account for the second-order remainder, and the
/// frequency it accepts must then meet the target.
#[test]
fn rohf_frequency_rule_accounts_for_the_second_order_error() {
    use crate::cphf::block::{FrequencyTarget, frequency};
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("3-21G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis, crate::rohf::Convention::default()).unwrap();
    let tight = reference
        .hessian_block(&BlockSettings {
            tolerance: 1e-11,
            ..BlockSettings::default()
        })
        .unwrap();
    let target = FrequencyTarget {
        tolerance_cm: 1e-4,
        residual_ceiling: 1e-2,
        ..FrequencyTarget::default()
    };
    let adaptive = reference
        .hessian_block(&BlockSettings {
            stopping: Stopping::Frequency(target.clone()),
            ..BlockSettings::default()
        })
        .unwrap();
    let zero = Matrix::square(6);
    let exact =
        frequency::predicted_errors(&ctx, &mol, &tight.hessian.matrix, &zero, None).unwrap();
    let approximate =
        frequency::predicted_errors(&ctx, &mol, &adaptive.hessian.matrix, &zero, None).unwrap();
    let worst = exact
        .iter()
        .zip(&approximate)
        .filter(|(e, _)| e.frequency_cm.abs() > target.floor_cm)
        .fold(0.0_f64, |w, (e, a)| {
            w.max((e.frequency_cm - a.frequency_cm).abs())
        });
    eprintln!(
        "ROHF frequency rule: {} rounds vs {}, predicted {:?} cm-1, actual {worst:.3e} cm-1, \
         stopped early {}",
        adaptive.report.rounds,
        tight.report.rounds,
        adaptive.report.predicted_frequency_error_cm,
        adaptive.report.stopped_early
    );
    assert!(worst <= target.tolerance_cm, "actual {worst:e} cm-1");
    // Whatever the rule reported last, it did not under-predict.
    if let Some(predicted) = adaptive.report.predicted_frequency_error_cm {
        assert!(
            predicted >= worst,
            "predicted {predicted:e} < actual {worst:e}"
        );
    }
}
