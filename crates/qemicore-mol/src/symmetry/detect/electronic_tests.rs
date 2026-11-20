use super::*;
use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
use std::sync::Arc;

#[test]
fn explicit_tolerances_preserve_legacy_search_and_reject_invalid_values_before_admission() {
    let mol =
        crate::io::xyz::parse("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.75702 0.58701", 0, 1).unwrap();
    let bytes = electronic_workspace_bytes(mol.len()).unwrap();
    for tolerance in [DEFAULT_TOLERANCE, 1e-4, 1e-2] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        assert_eq!(
            detect_with_tolerance_ctx(&ctx, &mol, tolerance).unwrap(),
            detect_with_tolerance(&mol, tolerance).unwrap()
        );
        assert_eq!(ctx.memory().used(), 0);
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            detect_with_tolerance_ctx(&ctx, &mol, tolerance)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
    }
    let ctx = Ctx::new().with_memory_limit(0);
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            detect_with_tolerance_ctx(&ctx, &mol, tolerance)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn admitted_electronic_search_preserves_groups_frames_operations_and_permutations() {
    for geometry in [
        "He 0 0 0",
        "H 0 0 0\nH 0 0 0.74",
        "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587",
        "C 0 0 0\nH 1 1 1\nH 1 -1 -1\nH -1 1 -1\nH -1 -1 1",
    ] {
        let mol = crate::io::xyz::parse(geometry, 0, 1).unwrap();
        let bytes = electronic_workspace_bytes(mol.len()).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        assert_eq!(detect_with_ctx(&ctx, &mol).unwrap(), detect(&mol).unwrap());
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            detect_with_ctx(&short, &mol).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            detect_with_ctx(&ctx, &mol).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn electronic_admission_cancellation_and_malformed_geometry_release_all_funding() {
    struct Cancel(Ctx, bool);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("symmetry/electronic")
                && match p.detail {
                    Detail::Enter => !self.1,
                    Detail::Leave { .. } => self.1,
                    _ => false,
                }
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mut mol = crate::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
    let duplicate = crate::io::xyz::parse("He 0 0 0\nHe 0 0 0", 0, 1).unwrap();
    let root = Ctx::new();
    let cancelled = root
        .clone()
        .with_progress(Arc::new(Cancel(root.clone(), true)));
    assert_eq!(
        detect_with_ctx(&cancelled, &duplicate).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
    for exit in [false, true] {
        let root = Ctx::new();
        let ctx = root
            .clone()
            .with_progress(Arc::new(Cancel(root.clone(), exit)));
        assert_eq!(detect_with_ctx(&ctx, &mol).unwrap_err().code(), "CANCELLED");
        assert_eq!(root.memory().used(), 0);
    }
    mol.atoms[0].position.x = f64::NAN;
    assert!(detect_with_ctx(&Ctx::new(), &mol).is_err());
    mol.atoms[0].position.x = f64::MAX;
    assert_eq!(
        detect_with_ctx(&Ctx::new(), &mol).unwrap_err().code(),
        "NUMERIC"
    );
    assert!(electronic_workspace_bytes(0).is_err());
    assert!(electronic_workspace_bytes(usize::MAX).is_err());
}
