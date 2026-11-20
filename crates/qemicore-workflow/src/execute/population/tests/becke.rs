use super::*;
use crate::settings::ChargeScheme;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_common::schema::result::BeckeResult;
use qemicore_dft::grid::GridSettings;
use std::sync::Arc;

struct Watch {
    root: Ctx,
    peak: u64,
    cancel: bool,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("becke") {
            assert_eq!(self.root.memory().used(), self.peak);
            if self.cancel && matches!(p.detail, Detail::Leave { .. }) {
                self.root.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn ordinary_becke_exact_short_held_and_late_cancellation_preserve_ownership() {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = Some(ChargeScheme::Becke);
    let (stage, peak) = later_stage(
        &mol,
        &basis,
        crate::becke::owned::workspace_bytes(1, 1, GridSettings::default()).unwrap(),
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
    for cancel in [false, true] {
        let root = Ctx::new().with_memory_limit(peak);
        let ctx = root.clone().with_progress(Arc::new(Watch {
            root: root.clone(),
            peak: stage,
            cancel,
        }));
        let result = analyze(&ctx, &resolved, &mol, &basis, &density);
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            let (props, owner) = result.unwrap();
            assert!(matches!(props.becke, Some(BeckeResult::Computed { .. })));
            assert_eq!(
                root.memory().used(),
                output_bytes(1).unwrap() + crate::becke::owned::output_bytes(1).unwrap()
            );
            assert_eq!(
                analyze(&ctx, &resolved, &mol, &basis, &density)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            drop(props);
            drop(owner);
        }
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn becke_vectors_coexist_with_bonds_multipoles_and_four_replacement_rungs() {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = Some(ChargeScheme::Becke);
    resolved.spec.task.bond_orders = true;
    resolved.spec.task.multipoles = Some(qemicore_common::schema::job::MultipoleSpec {
        ranks: vec![1, 3, 12],
        origin_bohr: None,
    });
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
        + crate::becke::owned::workspace_bytes(1, 1, GridSettings::default()).unwrap()
        + crate::becke::owned::output_bytes(1).unwrap();
    let output = output_bytes(1).unwrap()
        + crate::becke::owned::output_bytes(1).unwrap()
        + crate::multipoles::OUTPUT_BYTES
        + crate::bond_orders::output_bytes(1).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut owners = Memory::default();
    let mut previous = None;
    for rung in 0..4 {
        owners.begin();
        assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
        let result = owners
            .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
            .unwrap()
            .unwrap();
        assert!(matches!(result.becke, Some(BeckeResult::Computed { .. })));
        assert!(result.bond_orders.is_some() && result.multipoles.is_some());
        assert_eq!(
            ctx.memory().used(),
            if rung == 0 { output } else { 2 * output }
        );
        previous = Some(result);
    }
    drop(previous);
    drop(owners);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonresource_becke_refusals_keep_other_diagnostics_without_a_becke_owner() {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = Some(ChargeScheme::Becke);
    resolved.charge_grid = Some(GridSettings {
        radial: 0,
        ..GridSettings::default()
    });
    let ctx = Ctx::new();
    let (props, owner) = analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)).unwrap();
    assert!(
        matches!(props.becke, Some(BeckeResult::Unavailable { ref error }) if error.code() == "INVALID_INPUT")
    );
    assert_eq!(props.mulliken.len(), 1);
    assert!(owner.becke.is_none());
    assert_eq!(ctx.memory().used(), output_bytes(1).unwrap());
    drop(props);
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}
