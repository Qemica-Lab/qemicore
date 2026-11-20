use super::*;
use crate::settings::ChargeScheme;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::{
        bader::{BaderResult, BaderSpec},
        bader_convergence::BaderConvergenceSpec,
    },
    units::Length,
};
use std::sync::Arc;

fn bader_fixture(refined: bool) -> (crate::settings::Resolved, Molecule, BasisSet) {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = Some(ChargeScheme::Bader);
    resolved.spec.task.bader = Some(BaderSpec {
        spacing: Length::bohr(0.5),
        padding: Length::bohr(1.),
        association_radius: Length::bohr(0.5),
    });
    resolved.spec.task.bader_convergence = refined.then_some(BaderConvergenceSpec {
        population_tolerance: 1e-16,
        count_tolerance: 1e-16,
        expansion_cells: 1,
        max_rounds: 1,
        consecutive_rounds: 1,
    });
    (resolved, mol, basis)
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("population/bader") && matches!(p.detail, Detail::Leave { .. }) {
            assert!(self.0.memory().used() > 0);
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn ordinary_fixed_and_refined_bader_exact_short_held_and_late_cancel() {
    for refined in [false, true] {
        let (resolved, mol, basis) = bader_fixture(refined);
        let output = output_bytes(1).unwrap()
            + crate::bader::owned::output_bytes(1, usize::from(refined)).unwrap();
        let (stage, peak) = later_stage(
            &mol,
            &basis,
            crate::bader::reference_bytes(1).unwrap()
                + crate::bader::owned::workspace_bytes(
                    &Ctx::new(),
                    &mol,
                    1,
                    resolved.spec.task.bader.unwrap(),
                    resolved.spec.task.bader_convergence,
                )
                .unwrap(),
        );
        // This stage, not the earlier Lowdin contraction, sets the fixture's peak,
        // so the refusal one byte under it is this stage's own admission.
        assert_eq!(stage, peak);
        let density = Matrix::identity(1);
        let short = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            analyze(&short, &resolved, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(peak);
        let (props, owner) = analyze(&root, &resolved, &mol, &basis, &density).unwrap();
        assert!(matches!(props.bader, Some(BaderResult::Computed { .. })));
        assert_eq!(root.memory().used(), output);
        assert_eq!(
            analyze(&root, &resolved, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(props);
        drop(owner);
        assert_eq!(root.memory().used(), 0);
        let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
        assert_eq!(
            analyze(&ctx, &resolved, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn bader_history_coexists_with_other_diagnostics_across_four_replacement_rungs() {
    let (mut resolved, mol, basis) = bader_fixture(true);
    resolved.spec.task.bond_orders = true;
    resolved.spec.task.multipoles = Some(qemicore_common::schema::job::MultipoleSpec {
        ranks: vec![1, 3, 12],
        origin_bohr: None,
    });
    let bader_output = crate::bader::owned::output_bytes(1, 1).unwrap();
    let bytes = workspace_bytes(
        &Ctx::new(),
        &mol,
        &basis,
        resolved.spec.task.multipoles.as_ref(),
        true,
        None,
        false,
    )
    .unwrap()
        + crate::bader::reference_bytes(1).unwrap()
        + crate::bader::owned::workspace_bytes(
            &Ctx::new(),
            &mol,
            1,
            resolved.spec.task.bader.unwrap(),
            resolved.spec.task.bader_convergence,
        )
        .unwrap()
        + bader_output;
    let output = output_bytes(1).unwrap()
        + bader_output
        + crate::multipoles::OUTPUT_BYTES
        + crate::bond_orders::output_bytes(1).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut memory = Memory::default();
    let mut previous = None;
    for rung in 0..4 {
        memory.begin();
        assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
        let props = memory
            .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
            .unwrap()
            .unwrap();
        let Some(BaderResult::Computed { data }) = &props.bader else {
            panic!("{props:?}");
        };
        assert_eq!(data.convergence.as_ref().unwrap().history.len(), 1);
        assert_eq!(
            data.convergence.as_ref().unwrap().stop,
            qemicore_common::schema::bader_convergence::BaderConvergenceStop::RoundLimit
        );
        assert!(props.bond_orders.is_some() && props.multipoles.is_some());
        assert_eq!(
            ctx.memory().used(),
            if rung == 0 { output } else { 2 * output }
        );
        previous = Some(props);
    }
    drop(previous);
    drop(memory);
    assert_eq!(ctx.memory().used(), 0);
    // Scientific sampling refusal is still diagnostic, not a resource error.
    let malformed = Matrix::from_col_major(1, 1, vec![-1.]).unwrap();
    let (value, owner) = crate::bader::owned::analyze(
        &ctx,
        &mol,
        &basis,
        &malformed,
        None,
        resolved.spec.task.bader.unwrap(),
        None,
    )
    .unwrap();
    assert!(matches!(value, BaderResult::Unavailable { .. }));
    assert!(owner.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
