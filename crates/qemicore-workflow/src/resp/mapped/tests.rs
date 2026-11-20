//! Exact native/workflow overlap and refusal ordering, with supplied densities.
use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::schema::{job::RespConformerSpec, result::RespConformerScf};
use qemicore_tensor::dense::Matrix;
use std::cell::Cell;

fn task() -> TaskSpec {
    TaskSpec {
        charges: Some("resp-two-stage".into()),
        resp_ensemble: Some(RespEnsembleSpec {
            conformers: vec![RespConformerSpec {
                geom: "H 0 0 0\nH 0 0 0.9".into(),
                format: None,
            }],
            weights: vec![1., 3.],
            variables: Some(RespVariablesSpec {
                stage_one_equivalences: vec![],
                stage_two_free: vec![],
                stage_two_equivalences: vec![],
            }),
        }),
        ..Default::default()
    }
}

fn reference(mol: &Molecule) -> super::super::ensemble::Reference {
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let density = Matrix::identity(basis.n_functions());
    super::super::ensemble::Reference {
        basis,
        density,
        scf: RespConformerScf {
            energy_hartree: 0.,
            iterations: 1,
            residual: 0.,
            stability: "unchecked".into(),
        },
    }
}

fn unavailable(result: RespResult, code: &str) {
    let RespResult::Unavailable { error } = result else {
        panic!("no partial fit may escape");
    };
    assert_eq!(error.code(), code);
}

#[test]
fn skipped_stage_cache_requires_identical_global_and_conformer_residuals() {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let primary = reference(&mol);
    let task = task();
    let ctx = Ctx::new();
    let fresh =
        super::super::ensemble::analyze(&ctx, &mol, &primary.basis, &primary.density, &task, |m| {
            Ok(reference(m))
        });
    let current =
        |result: &RespResult| super::cache::is_current(&ctx, Some(result), &task, &mol, "STO-3G");
    assert!(current(&fresh));
    for variant in 0..3 {
        let mut stale = fresh.clone();
        let RespResult::ComputedMapped { data } = &mut stale else {
            panic!("mapped fit");
        };
        assert!(data.stage_two_skipped && data.stage_two.rms > 0.);
        match variant {
            0 => {
                // Keep the weighted global/per-conformer RMS relation intact.
                data.stage_two.rms *= 2.;
                data.stage_two.relative_rms *= 2.;
                for c in &mut data.ensemble.conformers {
                    c.stage_two_rms *= 2.;
                    c.stage_two_relative_rms *= 2.;
                }
            }
            1 => data.stage_two.relative_rms += 0.1,
            _ => data.ensemble.conformers[1].stage_two_relative_rms += 0.1,
        }
        assert!(!current(&stale), "variant {variant}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mapped_workflow_quote_covers_exact_short_and_occupied_native_handoff() {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let primary = reference(&mol);
    let task = task();
    let bytes = workspace(&Ctx::new(), &task, &mol).unwrap().unwrap()
        + super::super::ensemble::retained_bytes(primary.basis.n_functions(), 1);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let callbacks = Cell::new(0);
    let run = |ctx: &Ctx| {
        super::super::ensemble::analyze(ctx, &mol, &primary.basis, &primary.density, &task, |mol| {
            callbacks.set(callbacks.get() + 1);
            Ok(reference(mol))
        })
    };
    assert!(matches!(run(&ctx), RespResult::ComputedMapped { .. }));
    assert_eq!(callbacks.get(), 1);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    unavailable(run(&ctx), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    unavailable(run(&short), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn mapped_validation_precedes_additional_references_and_late_cancellation_releases_all() {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let primary = reference(&mol);
    let ctx = Ctx::new();
    let mut task = task();
    task.resp_ensemble
        .as_mut()
        .unwrap()
        .variables
        .as_mut()
        .unwrap()
        .stage_two_free = vec![RespSite {
        conformer: 2,
        atom: 0,
    }];
    unavailable(
        super::super::ensemble::analyze(
            &ctx,
            &mol,
            &primary.basis,
            &primary.density,
            &task,
            |_| panic!("invalid controls must precede SCF"),
        ),
        "INVALID_INPUT",
    );
    task.resp_ensemble
        .as_mut()
        .unwrap()
        .variables
        .as_mut()
        .unwrap()
        .stage_two_free
        .clear();
    let callbacks = Cell::new(0);
    unavailable(
        super::super::ensemble::analyze(&ctx, &mol, &primary.basis, &primary.density, &task, |m| {
            callbacks.set(callbacks.get() + 1);
            let r = reference(m);
            ctx.cancel_token().cancel();
            Ok(r)
        }),
        "CANCELLED",
    );
    assert_eq!(callbacks.get(), 1);
    assert_eq!(ctx.memory().used(), 0);
    unavailable(
        super::super::ensemble::analyze(
            &ctx,
            &mol,
            &primary.basis,
            &primary.density,
            &task,
            |_| panic!("pre-cancelled"),
        ),
        "CANCELLED",
    );
    assert_eq!(ctx.memory().used(), 0);
}
