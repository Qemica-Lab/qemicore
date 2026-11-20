use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut density = Matrix::identity(2);
    density.set(0, 1, 0.2);
    density.set(1, 0, 0.2);
    (mol, basis, density)
}

#[test]
fn exact_short_held_and_ancestor_admission_keep_native_pair_bits() {
    let (mol, basis, p) = fixture();
    let output = output_bytes(2).unwrap();
    let peak = workspace_bytes(2, 2).unwrap() + output;
    for spins in [None, Some((&p, &p))] {
        let short = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            analyze(&short, &mol, &basis, &p, spins, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(peak);
        let held = root.reserve_memory(1).unwrap();
        assert_eq!(
            analyze(&root, &mol, &basis, &p, spins, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), 1);
        drop(held);
        let parent = root.reserve_memory(peak).unwrap();
        let result = analyze(&parent, &mol, &basis, &p, spins, &p).unwrap();
        assert_eq!(parent.memory().used(), output);
        drop(parent);
        assert_eq!(root.memory().used(), peak);
        let BondOrderResult::Computed { data } = &result.value else {
            panic!("expected computed indices")
        };
        let ctx = Ctx::new();
        let spin = Matrix::zeros(2, 2);
        let native =
            qemicore_props::bond_order::analyze(&ctx, &p, spins.map(|_| &spin), &p, &[0, 1], 2)
                .unwrap();
        assert_eq!(data.pairs.len(), native.pairs().len());
        for (a, b) in data.pairs.iter().zip(native.pairs()) {
            assert_eq!(a.atoms, b.atoms);
            assert_eq!(a.mayer.to_bits(), b.mayer.to_bits());
            assert_eq!(a.mayer_spin.to_bits(), b.mayer_spin.to_bits());
            assert_eq!(a.wiberg_lowdin.to_bits(), b.wiberg_lowdin.to_bits());
        }
        drop(result);
        assert_eq!(root.memory().used(), 0);
    }
}

struct Watch {
    root: Ctx,
    peak: u64,
    cancel_leave: Option<bool>,
    seen: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if !p.stage.ends_with("/properties/bond-orders") {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.peak);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if self.cancel_leave == Some(leave) {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn scratch_and_output_are_funded_through_stage_return_and_cancellation_refunds() {
    let (mol, basis, p) = fixture();
    let output = output_bytes(2).unwrap();
    let peak = workspace_bytes(2, 2).unwrap() + output;
    for cancel_leave in [None, Some(false), Some(true)] {
        let root = Ctx::new().with_memory_limit(peak);
        let watch = Arc::new(Watch {
            root: root.clone(),
            peak,
            cancel_leave,
            seen: AtomicUsize::new(0),
        });
        let result = analyze(
            &root.clone().with_progress(watch.clone()),
            &mol,
            &basis,
            &p,
            None,
            &p,
        );
        if cancel_leave.is_some() {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            let result = result.unwrap();
            assert_eq!(root.memory().used(), output);
            let (value, memory) = result.into_parts();
            assert!(matches!(value, BondOrderResult::Computed { .. }));
            assert_eq!(root.memory().used(), output);
            drop(value);
            drop(memory);
        }
        assert!(watch.seen.load(Ordering::SeqCst) >= 2);
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn scientific_failures_keep_typed_outputs_and_malformed_shells_do_not_panic() {
    let (mol, mut basis, p) = fixture();
    let ctx = Ctx::new();
    for variant in 0..3 {
        let bad_shape = Matrix::zeros(1, 2);
        let mut negative = Matrix::identity(2);
        negative.set(0, 0, -1.0);
        if variant == 2 {
            basis.shells[0].l = u32::MAX;
        }
        let result = analyze(
            &ctx,
            &mol,
            &basis,
            if variant == 0 { &bad_shape } else { &p },
            None,
            if variant == 1 { &negative } else { &p },
        )
        .unwrap();
        assert!(matches!(result.value, BondOrderResult::Unavailable { .. }));
        assert_eq!(ctx.memory().used(), output_bytes(2).unwrap());
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(output_bytes(usize::MAX).is_err());
    assert!(workspace_bytes(usize::MAX, 2).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        analyze(&ctx, &mol, &basis, &p, None, &p)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
