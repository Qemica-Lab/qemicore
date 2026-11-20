use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(1))
}

#[test]
fn converted_localization_keeps_only_wire_output_and_distinguishes_scientific_refusal() {
    let (mol, basis, c) = fixture();
    let output = output_bytes(1, 1).unwrap();
    let peak = workspace_bytes(&Ctx::new(), &mol, &basis).unwrap() - output;
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let short = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            analyze(&short, &mol, &basis, &c, 1, scheme)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(peak);
        let (value, owner) = analyze(&ctx, &mol, &basis, &c, 1, scheme).unwrap();
        assert!(value.is_some());
        assert_eq!(ctx.memory().used(), output);
        assert_eq!(
            analyze(&ctx, &mol, &basis, &c, 1, scheme)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(value);
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
        let mut invalid = c.clone();
        invalid.set(0, 0, f64::NAN);
        let (value, owner) = analyze(&ctx, &mol, &basis, &invalid, 1, scheme).unwrap();
        assert!(value.is_none() && owner.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn final_wire_localization_stage_cancellation_drops_converted_result_and_funding() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/localization-record")
                && matches!(p.detail, Detail::Leave { .. })
            {
                assert_eq!(self.0.memory().used(), output_bytes(1, 1).unwrap());
                self.0.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, c) = fixture();
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let root = Ctx::new();
        let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
        assert_eq!(
            analyze(&ctx, &mol, &basis, &c, 1, scheme)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(root.memory().used(), 0);
    }
}
