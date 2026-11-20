use super::*;
use crate::settings::ChargeScheme;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_dft::grid::GridSettings;
use std::sync::Arc;

struct Watch {
    root: Ctx,
    peak: u64,
    cancel_return: bool,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("hirshfeld-native/evaluate") {
            assert_eq!(self.root.memory().used(), self.peak);
            if self.cancel_return && matches!(p.detail, Detail::Leave { .. }) {
                self.root.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn ordinary_stockholder_admission_exact_short_held_and_return_cancellation() {
    let (mut resolved, mol, basis) = fixture();
    let density = Matrix::identity(1);
    for scheme in [ChargeScheme::Hirshfeld, ChargeScheme::Cm5] {
        resolved.charges = Some(scheme);
        let native = crate::hirshfeld::owned::workspace_bytes(
            &Ctx::new(),
            &mol,
            &basis,
            GridSettings::default(),
            scheme == ChargeScheme::Cm5,
        )
        .unwrap();
        let output = output_bytes(mol.len()).unwrap();
        let (stage, peak) = later_stage(&mol, &basis, native);
        // This stage, not the earlier Lowdin contraction, sets the fixture's peak,
        // so the refusal one byte under it is this stage's own admission.
        assert_eq!(stage, peak);
        let short = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            analyze(&short, &resolved, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(peak);
        let ctx = root.clone().with_progress(Arc::new(Watch {
            root: root.clone(),
            peak: stage,
            cancel_return: false,
        }));
        let (props, owner) = analyze(&ctx, &resolved, &mol, &basis, &density).unwrap();
        assert!(props.hirshfeld.is_some());
        let kept = output + crate::hirshfeld::owned::output_bytes(mol.len()).unwrap();
        assert_eq!(root.memory().used(), kept);
        assert_eq!(
            analyze(&ctx, &resolved, &mol, &basis, &density)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(props);
        drop(owner);
        assert_eq!(root.memory().used(), 0);
        let ctx = root.clone().with_progress(Arc::new(Watch {
            root: root.clone(),
            peak: stage,
            cancel_return: true,
        }));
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
fn stockholder_outputs_coexist_with_bonds_multipoles_and_replacement_rungs() {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = Some(ChargeScheme::Cm5);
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
        + crate::hirshfeld::owned::workspace_bytes(
            &Ctx::new(),
            &mol,
            &basis,
            GridSettings::default(),
            true,
        )
        .unwrap()
        + crate::hirshfeld::owned::output_bytes(mol.len()).unwrap();
    let output = output_bytes(mol.len()).unwrap()
        + crate::multipoles::OUTPUT_BYTES
        + crate::bond_orders::output_bytes(mol.len()).unwrap()
        + crate::hirshfeld::owned::output_bytes(mol.len()).unwrap();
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
        assert!(result.hirshfeld.as_ref().unwrap().cm5.is_some());
        assert!(result.bond_orders.is_some() && result.multipoles.is_some());
        assert_eq!(
            ctx.memory().used(),
            if rung == 0 { output } else { output * 2 }
        );
        previous = Some(result);
    }
    drop(previous);
    drop(owners);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_atomic_reference_remains_optional_without_retained_stockholder_storage() {
    let (mut resolved, mol, mut basis) = fixture();
    resolved.charges = Some(ChargeScheme::Cm5);
    basis.name = "not-an-embedded-atomic-basis".into();
    let ctx = Ctx::new();
    let (props, owner) = analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)).unwrap();
    assert!(props.hirshfeld.is_none());
    assert_eq!(props.mulliken.len(), 1);
    assert_eq!(ctx.memory().used(), output_bytes(mol.len()).unwrap());
    drop(props);
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}
