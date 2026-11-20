//! Original synthetic boundary tests; no external reference engine or data.
use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.5, -0.25, 0.75)).unwrap(),
            Atom::new("He", Point::bohr(-0.75, 0.5, -0.125)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn invalid_steps_and_molecules_are_refused_before_energy_callbacks() {
    let calls = Cell::new(0);
    let energy = |_: &Ctx, _: &Molecule| {
        calls.set(calls.get() + 1);
        Ok(0.)
    };
    for step in [
        0.,
        -0.,
        -1.,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
    ] {
        assert_eq!(
            numerical_gradient(&Ctx::new(), &molecule(), step, &energy)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for bad in [
        Molecule {
            atoms: vec![],
            charge: 0,
            multiplicity: 1,
        },
        Molecule {
            multiplicity: 0,
            ..molecule()
        },
        Molecule {
            charge: 1,
            ..molecule()
        },
    ] {
        assert_eq!(
            numerical_gradient(&Ctx::new(), &bad, DEFAULT_STEP, &energy)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(calls.get(), 0);
}

#[test]
fn the_complete_stencil_must_have_finite_changed_coordinates_before_callbacks() {
    let calls = Cell::new(0);
    let energy = |_: &Ctx, _: &Molecule| {
        calls.set(calls.get() + 1);
        Ok(0.)
    };
    for (coordinate, step) in [
        (f64::NAN, 0.1),
        (f64::INFINITY, 0.1),
        (1e20, DEFAULT_STEP),
        (-1e20, DEFAULT_STEP),
        (1.7e308, 8e307),
        (-1.7e308, 8e307),
    ] {
        let mut bad = molecule();
        // The final coordinate must be checked before even the first callback.
        bad.atoms[1].position.z = coordinate;
        assert_eq!(
            numerical_gradient(&Ctx::new(), &bad, step, &energy)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(calls.get(), 0);
}

#[test]
fn nonfinite_callback_energies_are_numeric_errors_not_partial_gradients() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for fail_at in [1, 2] {
            let calls = Cell::new(0);
            let ctx = Ctx::new();
            let error = numerical_gradient(&ctx, &molecule(), DEFAULT_STEP, &|_, _| {
                calls.set(calls.get() + 1);
                Ok(if calls.get() == fail_at { bad } else { 0. })
            })
            .unwrap_err();
            assert_eq!(error.code(), "NUMERIC");
            assert!(error.to_string().contains("nonfinite energy"));
            assert_eq!(calls.get(), fail_at);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn finite_energies_cannot_publish_overflowed_components_or_net_gradient() {
    let origin = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    for (step, value) in [(0.125, f64::MAX), (f64::MIN_POSITIVE / 8., 1.)] {
        let calls = Cell::new(0);
        let error = numerical_gradient(&Ctx::new(), &origin, step, &|_, _| {
            calls.set(calls.get() + 1);
            Ok(if calls.get() == 1 { value } else { -value })
        })
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert!(error.to_string().contains("nonfinite component"));
        assert_eq!(calls.get(), 2);
    }
    // Every component is finite here; only the two-atom net sum overflows.
    let calls = Cell::new(0);
    let error = numerical_gradient(&Ctx::new(), &molecule(), 0.25, &|_, _| {
        let index = calls.get();
        calls.set(index + 1);
        Ok(match index % 6 {
            0 => 2.5e307,
            1 => -2.5e307,
            _ => 0.,
        })
    })
    .unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("nonfinite net gradient"));
    assert_eq!(calls.get(), 12);
    // Tiny steps are not categorically forbidden when the stencil is representable.
    assert!(numerical_gradient(&Ctx::new(), &origin, f64::from_bits(1), &|_, _| Ok(0.)).is_ok());
}

#[test]
fn callback_errors_and_live_cancellation_stop_without_additional_evaluations() {
    for stop_at in [1, 12] {
        let ctx = Ctx::new();
        let calls = Cell::new(0);
        let error = numerical_gradient(&ctx, &molecule(), DEFAULT_STEP, &|_, _| {
            calls.set(calls.get() + 1);
            if calls.get() == stop_at {
                ctx.cancel_token().cancel();
            }
            Ok(0.)
        })
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(calls.get(), stop_at);
        assert_eq!(ctx.memory().used(), 0);
    }
    let expected = QError::Unsupported {
        what: "injected energy refusal".into(),
        hint: None,
    };
    let error = numerical_gradient(&Ctx::new(), &molecule(), DEFAULT_STEP, &|_, _| {
        Err(expected.clone())
    })
    .unwrap_err();
    assert_eq!(error.to_string(), expected.to_string());
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, event: &Progress) {
        if matches!(
            event.detail,
            Detail::GradientComponent {
                atom: 1,
                axis: 2,
                ..
            }
        ) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn final_progress_cancellation_is_checked_before_returning_the_gradient() {
    let ctx = Ctx::new();
    let live = ctx
        .clone()
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    let calls = Cell::new(0);
    let error = numerical_gradient(&live, &molecule(), DEFAULT_STEP, &|_, _| {
        calls.set(calls.get() + 1);
        Ok(0.)
    })
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(calls.get(), 12);
}

#[test]
fn valid_stencils_preserve_callback_order_geometry_and_exact_polynomial_bits() {
    let mol = molecule();
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let calls = RefCell::new(Vec::new());
                let gradient = numerical_gradient(&Ctx::new(), &mol, 0.125, &|_, moved| {
                    assert_eq!(moved.charge, mol.charge);
                    assert_eq!(moved.multiplicity, mol.multiplicity);
                    let mut changes = Vec::new();
                    for (i, (before, after)) in mol.atoms.iter().zip(&moved.atoms).enumerate() {
                        assert_eq!(before.z, after.z);
                        let a = [before.position.x, before.position.y, before.position.z];
                        let b = [after.position.x, after.position.y, after.position.z];
                        for axis in 0..3 {
                            if a[axis].to_bits() != b[axis].to_bits() {
                                changes.push((i, axis, b[axis].to_bits()));
                            }
                        }
                    }
                    assert_eq!(changes.len(), 1);
                    calls.borrow_mut().push(changes[0]);
                    Ok(moved
                        .atoms
                        .iter()
                        .map(|atom| {
                            let p = atom.position;
                            p.x * p.x + 2. * p.y * p.y + 3. * p.z * p.z
                        })
                        .sum())
                })
                .unwrap();
                let mut expected = Vec::new();
                for (i, atom) in mol.atoms.iter().enumerate() {
                    let p = atom.position;
                    assert_eq!(
                        gradient.components[i].map(f64::to_bits),
                        [2. * p.x, 4. * p.y, 6. * p.z].map(f64::to_bits)
                    );
                    for (axis, coordinate) in [p.x, p.y, p.z].into_iter().enumerate() {
                        for delta in [0.125, -0.125] {
                            expected.push((i, axis, (coordinate + delta).to_bits()));
                        }
                    }
                }
                assert_eq!(*calls.borrow(), expected);
                assert_eq!(gradient.step.to_bits(), 0.125_f64.to_bits());
            });
    }
}
