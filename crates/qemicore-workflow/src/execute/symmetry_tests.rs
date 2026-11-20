//! Strict and loose reporting share one admitted electronic peak.
use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const NOISY: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.75702 0.58701";

#[test]
fn reporting_uses_one_peak_and_preserves_scientific_refusals_and_tightest_advice() {
    let mol = qemicore_mol::io::xyz::parse(NOISY, 0, 1).unwrap();
    let bytes = symmetry::electronic_workspace_bytes(mol.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut warnings = Vec::new();
    let value = symmetry_block(&ctx, &mol, &mut warnings).unwrap().unwrap();
    assert_eq!(value.point_group, "Cs");
    let near = value.nearly.unwrap();
    assert_eq!(near.point_group, "C2v");
    assert_eq!(near.tolerance.to_bits(), 1e-4_f64.to_bits());
    assert_eq!(warnings.len(), 1);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        symmetry_block(&ctx, &mol, &mut vec![]).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let duplicate = qemicore_mol::io::xyz::parse("He 0 0 0\nHe 0 0 0", 0, 1).unwrap();
    assert!(
        symmetry_block(&ctx, &duplicate, &mut vec![])
            .unwrap()
            .is_none()
    );
    // Strict succeeds, but the looser mapping is ambiguous; keep strict data.
    let close = qemicore_mol::io::xyz::parse("He 0 0 0\nHe 0 0 0.00001", 0, 1).unwrap();
    assert_eq!(
        symmetry_block(&ctx, &close, &mut vec![])
            .unwrap()
            .unwrap()
            .point_group,
        "Dinfh"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_at_each_probe_and_outer_exit_is_never_optional() {
    struct Cancel {
        root: Ctx,
        target: usize,
        seen: AtomicUsize,
        exit: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            let edge = if self.exit {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if p.stage.ends_with("symmetry/electronic")
                && edge
                && self.seen.fetch_add(1, Ordering::Relaxed) == self.target
            {
                self.root.cancel_token().cancel();
            }
        }
    }
    struct Exit(Ctx);
    impl ProgressSink for Exit {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/symmetry-report")
                && matches!(p.detail, Detail::Leave { .. })
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let mol = qemicore_mol::io::xyz::parse(NOISY, 0, 1).unwrap();
    for target in 0..3 {
        for exit in [false, true] {
            let root = Ctx::new()
                .with_memory_limit(symmetry::electronic_workspace_bytes(mol.len()).unwrap());
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                target,
                seen: AtomicUsize::new(0),
                exit,
            }));
            assert_eq!(
                symmetry_block(&ctx, &mol, &mut vec![]).unwrap_err().code(),
                "CANCELLED"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
    let duplicate = qemicore_mol::io::xyz::parse("He 0 0 0\nHe 0 0 0", 0, 1).unwrap();
    for geometry in [&mol, &duplicate] {
        let root = Ctx::new();
        let ctx = root.clone().with_progress(Arc::new(Exit(root.clone())));
        assert_eq!(
            symmetry_block(&ctx, geometry, &mut vec![])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(root.memory().used(), 0);
    }
}
