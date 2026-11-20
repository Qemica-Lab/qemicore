//! Original finite-value, stencil and cancellation regressions.
use super::*;
use std::cell::Cell;

fn molecule() -> Molecule {
    Molecule::new(
        vec![Atom::new("He", Point::bohr(0.0, 0.0, 1.0)).unwrap()],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn invalid_or_unchanged_stencils_never_call_the_surface() {
    let ctx = Ctx::new();
    for step in [
        0.0,
        -0.1,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ] {
        assert_eq!(
            build(&ctx, &molecule(), step, |_, _| panic!("invalid stencil"))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for value in [f64::NAN, f64::INFINITY, f64::MAX] {
        let mut mol = molecule();
        mol.atoms[0].position.x = value;
        assert_eq!(
            build(&ctx, &mol, 0.001, |_, _| panic!("invalid coordinate"))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
}

#[test]
fn nonfinite_callback_values_and_bad_shapes_are_refused() {
    let ctx = Ctx::new();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for bad_energy in [false, true] {
            let result = build(&ctx, &molecule(), 0.001, |_, _| {
                Ok(if bad_energy {
                    (value, vec![[0.0; 3]])
                } else {
                    (0.0, vec![[value; 3]])
                })
            });
            assert_eq!(result.unwrap_err().code(), "NUMERIC");
        }
    }
    assert_eq!(
        build(&ctx, &molecule(), 0.001, |_, _| Ok((0.0, vec![])))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn finite_inputs_cannot_publish_overflowing_hessian_arithmetic() {
    let ctx = Ctx::new();
    let calls = Cell::new(0usize);
    let result = build(&ctx, &molecule(), 0.001, |_, _| {
        let sign = if calls.get().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        calls.set(calls.get() + 1);
        Ok((0.0, vec![[sign * f64::MAX; 3]]))
    });
    assert_eq!(result.unwrap_err().code(), "NUMERIC");
    for case in 0..3 {
        let mut raw = Matrix::zeros(9, 9);
        match case {
            0 => {
                raw.set(0, 1, f64::MAX);
                raw.set(1, 0, -f64::MAX);
            }
            1 => raw.set(0, 0, f64::MAX),
            _ => {
                for column in [0, 3, 6] {
                    raw.set(0, column, f64::MAX * 0.4);
                    raw.set(column, 0, f64::MAX * 0.4);
                }
            }
        }
        assert_eq!(finish(&raw, 3, 0.001).unwrap_err().code(), "NUMERIC");
    }
}

#[test]
fn cancellation_in_the_last_callback_discards_the_hessian() {
    for stop in [0, 1, 6] {
        let ctx = Ctx::new();
        let calls = Cell::new(0usize);
        if stop == 0 {
            ctx.cancel_token().cancel();
        }
        let result = build(&ctx, &molecule(), 0.001, |ctx, _| {
            calls.set(calls.get() + 1);
            if calls.get() == stop {
                ctx.cancel_token().cancel();
            }
            Ok((0.0, vec![[0.0; 3]]))
        });
        assert_eq!(result.unwrap_err().code(), "CANCELLED");
        assert_eq!(calls.get(), stop);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cancellation_in_final_progress_discards_the_hessian() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct CancelLast(Ctx);
    impl ProgressSink for CancelLast {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/hessian") && event.iteration == Some(3) {
                self.0.cancel_token().cancel();
            }
        }
    }
    let root = Ctx::new();
    let ctx = root
        .clone()
        .with_progress(Arc::new(CancelLast(root.clone())));
    let calls = Cell::new(0);
    assert_eq!(
        build(&ctx, &molecule(), 0.001, |_, _| {
            calls.set(calls.get() + 1);
            Ok((0.0, vec![[0.0; 3]]))
        })
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(calls.get(), 6);
    assert!(root.cancel_token().is_cancelled());
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn symmetric_translation_invariant_truncation_evades_both_diagnostics() {
    // E = (x1-x0)^4 at coincident x components, with distinct z coordinates.
    // True x curvature is zero, but central differences give 4 h^2 times
    // [[1,-1],[-1,1]]. Both reported diagnostics are exactly zero.
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("He", Point::bohr(0.0, 0.0, 2.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let h = build(&Ctx::new(), &mol, 0.125, |_, m| {
        let x = m.atoms[1].position.x - m.atoms[0].position.x;
        Ok((
            x.powi(4),
            vec![[-4.0 * x.powi(3), 0.0, 0.0], [4.0 * x.powi(3), 0.0, 0.0]],
        ))
    })
    .unwrap();
    assert_eq!(h.matrix.get(0, 0).to_bits(), 0.0625_f64.to_bits());
    assert_eq!(h.asymmetry.to_bits(), 0.0_f64.to_bits());
    assert_eq!(h.translational_residual.to_bits(), 0.0_f64.to_bits());
}
