use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, Point) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0.1 -0.2 0.3\n", 0, 1).unwrap();
    let basis = BasisSet::build("6-31G*", &mol).unwrap();
    let density = Matrix::identity(basis.n_functions());
    (mol, basis, density, Point::bohr(0.2, -0.1, 0.4))
}

#[test]
fn all_ranks_preserve_bits_and_exact_short_held_admission() {
    let (mol, basis, p, origin) = fixture();
    for rank in 1..=12 {
        let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, rank).unwrap();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            native(&short, &mol, &basis, &p, rank, origin)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(bytes);
        let held = root.reserve_memory(1).unwrap();
        assert_eq!(
            native(&root, &mol, &basis, &p, rank, origin)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), 1);
        drop(held);
        let expected =
            super::super::multipole(&Ctx::new(), &MdEngine, &mol, &basis, &p, rank, origin)
                .unwrap();
        let actual = native(&root, &mol, &basis, &p, rank, origin).unwrap();
        assert_eq!(root.memory().used(), bytes);
        for (a, b) in actual
            .value()
            .components()
            .iter()
            .zip(expected.components())
        {
            assert_eq!(a.powers, b.powers);
            assert_eq!(a.raw_au.to_bits(), b.raw_au.to_bits());
            assert_eq!(a.traceless_au.to_bits(), b.traceless_au.to_bits());
        }
        assert_eq!(
            actual.into_value().components().len(),
            super::super::component_count(rank)
        );
        assert_eq!(root.memory().used(), 0);
    }
}

struct Watch {
    root: Ctx,
    bytes: u64,
    cancel_leave: Option<bool>,
    seen: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if !p.stage.contains("multipole-owned/") {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.bytes);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if self.cancel_leave == Some(leave) {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn stages_keep_funding_and_entry_return_cancellation_refunds() {
    let (mol, basis, p, origin) = fixture();
    for rank in 1..=12 {
        let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, rank).unwrap();
        for cancel_leave in [None, Some(false), Some(true)] {
            let root = Ctx::new().with_memory_limit(bytes);
            let watch = Arc::new(Watch {
                root: root.clone(),
                bytes,
                cancel_leave,
                seen: AtomicUsize::new(0),
            });
            let result = native(
                &root.clone().with_progress(watch.clone()),
                &mol,
                &basis,
                &p,
                rank,
                origin,
            );
            if cancel_leave.is_some() {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                drop(result.unwrap());
            }
            assert!(watch.seen.load(Ordering::SeqCst) >= 2);
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn ancestor_owner_survives_handoff_and_invalid_inputs_refund() {
    let (mol, mut basis, p, origin) = fixture();
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, 12).unwrap();
    let root = Ctx::new().with_memory_limit(bytes);
    let parent = root.reserve_memory(bytes).unwrap();
    let result = native(&parent, &mol, &basis, &p, 12, origin).unwrap();
    drop(parent);
    assert_eq!(root.memory().used(), bytes);
    drop(result);
    assert_eq!(root.memory().used(), 0);
    for rank in [0, 1, 12, 13] {
        assert!(native(&root, &mol, &basis, &Matrix::zeros(0, 0), rank, origin).is_err());
        assert_eq!(root.memory().used(), 0);
    }
    basis.shells[0].l = u32::MAX;
    assert_eq!(
        workspace_bytes(&root, &mol, &basis, 12).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(root.memory().used(), 0);
}
