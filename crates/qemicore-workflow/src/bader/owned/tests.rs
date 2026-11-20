use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::bader_convergence::BaderConvergenceStop,
    units::Length,
};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, BaderSpec) {
    let mol = qemicore_mol::io::xyz::parse("1\nH\nH 0 0 0\n", 0, 2).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (
        mol,
        basis,
        Matrix::identity(1),
        BaderSpec {
            spacing: Length::bohr(0.5),
            padding: Length::bohr(1.),
            association_radius: Length::bohr(0.5),
        },
    )
}

fn controls(tolerance: f64) -> BaderConvergenceSpec {
    BaderConvergenceSpec {
        population_tolerance: tolerance,
        count_tolerance: tolerance,
        expansion_cells: 1,
        max_rounds: 2,
        consecutive_rounds: 1,
    }
}

#[test]
fn fixed_refined_spin_and_unresolved_owned_records_preserve_native_bits() {
    let (mol, basis, density, initial) = fixture();
    let beta = Matrix::zeros(1, 1);
    for spins in [None, Some((&density, &beta))] {
        for control in [None, Some(controls(10.)), Some(controls(1e-16))] {
            for radius in [0.5, 1e-8] {
                let initial = BaderSpec {
                    association_radius: Length::bohr(radius),
                    ..initial
                };
                let ctx = Ctx::new();
                let plain = match control {
                    None => super::super::charges(&ctx, &mol, &basis, &density, spins, initial),
                    Some(c) => super::super::convergence::analyze_job(
                        &ctx, &mol, &basis, &density, spins, initial, c,
                    ),
                }
                .unwrap();
                let owned = charges(&ctx, &mol, &basis, &density, spins, initial, control).unwrap();
                // Finite shortest-roundtrip JSON also distinguishes signed zero.
                assert_eq!(
                    serde_json::to_vec(&plain).unwrap(),
                    serde_json::to_vec(owned.value()).unwrap()
                );
                assert_eq!(
                    ctx.memory().used(),
                    output_bytes(1, control.map_or(0, |c| c.max_rounds)).unwrap()
                );
                if let Some(c) = control {
                    let info = owned.value().convergence.as_ref().unwrap();
                    assert_eq!(
                        info.stop,
                        if c.count_tolerance.to_bits() == 10.0_f64.to_bits()
                            && radius.to_bits() == 0.5_f64.to_bits()
                        {
                            BaderConvergenceStop::Converged
                        } else {
                            BaderConvergenceStop::RoundLimit
                        }
                    );
                }
                drop(owned);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn exact_short_occupied_ancestor_and_handoff_keep_only_bader_output_funding() {
    let (mol, basis, density, initial) = fixture();
    for control in [None, Some(controls(1e-16))] {
        let bytes = workspace_bytes(&Ctx::new(), &mol, 1, initial, control).unwrap();
        let output = output_bytes(1, control.map_or(0, |c| c.max_rounds)).unwrap();
        assert!(output < bytes);
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(bytes + held - 1);
            let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
            assert_eq!(
                charges(&short, &mol, &basis, &density, None, initial, control)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), held);
            drop(prior);
            let ctx = Ctx::new().with_memory_limit(bytes + held);
            let prior = (held > 0).then(|| ctx.reserve_memory(held).unwrap());
            let owned = charges(&ctx, &mol, &basis, &density, None, initial, control).unwrap();
            assert_eq!(ctx.memory().used(), output + held);
            assert_eq!(
                charges(&ctx, &mol, &basis, &density, None, initial, control)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            let (value, owner) = owned.into_parts();
            assert_eq!(ctx.memory().used(), output + held);
            drop(value);
            drop(owner);
            drop(prior);
            assert_eq!(ctx.memory().used(), 0);
        }
        let root = Ctx::new().with_memory_limit(bytes);
        let child = root.reserve_memory(bytes).unwrap();
        let owned = charges(&child, &mol, &basis, &density, None, initial, control).unwrap();
        drop(child);
        assert_eq!(root.memory().used(), bytes);
        drop(owned.into_value());
        assert_eq!(root.memory().used(), 0);
    }
}

struct Cancel {
    root: Ctx,
    stage: &'static str,
    leave: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && matches!(
                (&p.detail, self.leave),
                (Detail::Enter, false) | (Detail::Leave { .. }, true)
            )
        {
            assert!(self.root.memory().used() > 0);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn native_and_owned_fixed_and_controller_stage_entry_exit_cancel_without_output() {
    let (mol, basis, density, initial) = fixture();
    for stage in ["population/bader", "population/bader/convergence"] {
        let control = stage.ends_with("convergence").then(|| controls(1e-16));
        for leave in [false, true] {
            for owned in [false, true] {
                let root = Ctx::new();
                let ctx = root.clone().with_progress(Arc::new(Cancel {
                    root: root.clone(),
                    stage,
                    leave,
                }));
                let error = if owned {
                    charges(&ctx, &mol, &basis, &density, None, initial, control).unwrap_err()
                } else if let Some(c) = control {
                    super::super::convergence::analyze_job(
                        &ctx, &mol, &basis, &density, None, initial, c,
                    )
                    .unwrap_err()
                } else {
                    super::super::charges(&ctx, &mol, &basis, &density, None, initial).unwrap_err()
                };
                assert_eq!(error.code(), "CANCELLED");
                assert_eq!(root.memory().used(), 0);
            }
        }
    }
}

#[test]
fn invalid_inputs_and_output_dimensions_refuse_and_refund() {
    let (mol, basis, density, initial) = fixture();
    let ctx = Ctx::new();
    for p in [
        Matrix::zeros(0, 0),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
        Matrix::from_col_major(1, 1, vec![-1.]).unwrap(),
    ] {
        assert!(charges(&ctx, &mol, &basis, &p, None, initial, None).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut bad = controls(1.);
    bad.max_rounds = usize::MAX;
    assert!(charges(&ctx, &mol, &basis, &density, None, initial, Some(bad)).is_err());
    assert!(output_bytes(usize::MAX, 0).is_err());
    assert!(output_bytes(1, usize::MAX).is_err());
    assert!(output_bytes(0, 0).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        charges(&cancelled, &mol, &basis, &density, None, initial, None)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
