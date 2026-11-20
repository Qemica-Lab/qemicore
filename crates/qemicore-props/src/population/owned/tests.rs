use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const SCHEMES: [Scheme; 3] = [Scheme::Mulliken, Scheme::Lowdin, Scheme::Spin];

fn fixture(n: usize) -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0 0 0\n", 0, 1).unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    basis.shells = vec![basis.shells[0].clone(); n];
    (mol, basis, Matrix::identity(n))
}

// Normalize only the test's return type without discarding the actual owner.
fn run(
    scheme: Scheme,
    ctx: &Ctx,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Owned<Vec<f64>>> {
    let result = match scheme {
        Scheme::Mulliken => mulliken(ctx, density, overlap, basis, mol),
        Scheme::Lowdin => lowdin(ctx, density, overlap, basis, mol),
        Scheme::Spin => return spin_populations(ctx, density, overlap, overlap, basis, mol),
    }?;
    let Owned {
        value,
        _memory: memory,
    } = result;
    Ok(Owned {
        value: value.populations,
        _memory: memory,
    })
}

#[test]
fn exact_short_occupied_and_explicit_output_handoff() {
    let (mol, basis, identity) = fixture(3);
    for scheme in SCHEMES {
        let bytes = workspace_bytes(scheme, &basis, &mol).unwrap();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(scheme, &short, &identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(bytes);
        let owned = run(scheme, &root, &identity, &identity, &basis, &mol).unwrap();
        assert_eq!(root.memory().used(), bytes);
        assert_eq!(owned.value().len(), 1);
        assert_eq!(
            run(scheme, &root, &identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), bytes);
        let caller_owned = owned.into_value();
        assert_eq!(caller_owned.len(), 1);
        assert_eq!(root.memory().used(), 0);
        drop(run(scheme, &root, &identity, &identity, &basis, &mol).unwrap());
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn retained_output_keeps_ancestors_funded_after_context_drop() {
    let (mol, basis, identity) = fixture(200);
    let bytes = workspace_bytes(Scheme::Lowdin, &basis, &mol).unwrap();
    assert!(bytes > 1 << 20);
    let root = Ctx::new().with_memory_limit(bytes);
    let parent = root.reserve_memory(bytes).unwrap();
    let result = lowdin(&parent, &identity, &identity, &basis, &mol).unwrap();
    drop(parent);
    assert_eq!(root.memory().used(), bytes);
    root.cancel_token().cancel();
    assert_eq!(result.value().populations, vec![200.]);
    assert_eq!(root.memory().used(), bytes);
    drop(result);
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn jacobi_and_ql_results_preserve_all_legacy_bits() {
    for n in [3, 40] {
        let (mol, basis, mut overlap) = fixture(n);
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            #[allow(clippy::cast_precision_loss, reason = "test dimensions <= 40")]
            density.set(i, i, i as f64 / 7. - 2.);
            if i + 1 < n {
                overlap.set(i, i + 1, 0.125);
                overlap.set(i + 1, i, 0.125);
                density.set(i, i + 1, -0.25);
                density.set(i + 1, i, -0.25);
            }
        }
        let ctx = Ctx::new();
        let check = |a: &Populations, b: &Populations| {
            assert_eq!(a.scheme, b.scheme);
            for (x, y) in a
                .populations
                .iter()
                .chain(&a.charges)
                .zip(b.populations.iter().chain(&b.charges))
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        };
        check(
            mulliken(&ctx, &density, &overlap, &basis, &mol)
                .unwrap()
                .value(),
            &super::super::super::mulliken(&density, &overlap, &basis, &mol).unwrap(),
        );
        check(
            lowdin(&ctx, &density, &overlap, &basis, &mol)
                .unwrap()
                .value(),
            &super::super::super::lowdin(&ctx, &density, &overlap, &basis, &mol).unwrap(),
        );
        let owned = spin_populations(&ctx, &density, &overlap, &overlap, &basis, &mol).unwrap();
        let legacy =
            super::super::super::spin_populations(&density, &overlap, &overlap, &basis, &mol)
                .unwrap();
        for (a, b) in owned.value().iter().zip(legacy) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        drop(owned);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct CancelAtStage {
    root: Ctx,
    bytes: u64,
    seen: AtomicBool,
    leave: bool,
}

impl ProgressSink for CancelAtStage {
    fn emit(&self, p: &Progress) {
        if matches!(
            (&p.detail, self.leave),
            (Detail::Enter, false) | (Detail::Leave { .. }, true)
        ) {
            assert_eq!(self.root.memory().used(), self.bytes);
            self.seen.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_before_during_and_after_computation_refunds_admission() {
    let (mol, basis, identity) = fixture(3);
    for scheme in SCHEMES {
        let bytes = workspace_bytes(scheme, &basis, &mol).unwrap();
        let cancelled = Ctx::new().with_memory_limit(bytes);
        cancelled.cancel_token().cancel();
        assert_eq!(
            run(scheme, &cancelled, &identity, &identity, &basis, &mol)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
        for leave in [false, true] {
            let root = Ctx::new().with_memory_limit(bytes);
            let sink = Arc::new(CancelAtStage {
                root: root.clone(),
                bytes,
                seen: AtomicBool::new(false),
                leave,
            });
            let ctx = root.clone().with_progress(sink.clone());
            assert_eq!(
                run(scheme, &ctx, &identity, &identity, &basis, &mol)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            assert!(sink.seen.load(Ordering::SeqCst));
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn invalid_inputs_and_arithmetic_refund_the_full_allowance() {
    let (mol, basis, identity) = fixture(3);
    let mut nan = identity.clone();
    nan.set(0, 0, f64::NAN);
    let mut overflow = identity.clone();
    for i in 0..3 {
        overflow.set(i, i, f64::MAX);
    }
    for scheme in SCHEMES {
        let root = Ctx::new().with_memory_limit(workspace_bytes(scheme, &basis, &mol).unwrap());
        for density in [&Matrix::zeros(3, 1), &nan, &overflow] {
            assert_eq!(
                run(scheme, &root, density, &identity, &basis, &mol)
                    .unwrap_err()
                    .code(),
                "NUMERIC"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
    let mut negative = identity.clone();
    negative.set(0, 0, -1.);
    let root = Ctx::new();
    assert_eq!(
        lowdin(&root, &identity, &negative, &basis, &mol)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(root.memory().used(), 0);
    assert_eq!(
        spin_populations(
            &root,
            &identity,
            &Matrix::zeros(3, 1),
            &identity,
            &basis,
            &mol
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn quotes_refuse_bad_ownership_empty_layout_and_byte_overflow() {
    let (mol, basis, _) = fixture(1);
    for scheme in SCHEMES {
        let mut bad = basis.clone();
        bad.shells.clear();
        assert_eq!(
            workspace_bytes(scheme, &bad, &mol).unwrap_err().code(),
            "NUMERIC"
        );
        bad = basis.clone();
        bad.shells[0].atom = usize::MAX;
        assert_eq!(
            workspace_bytes(scheme, &bad, &mol).unwrap_err().code(),
            "NUMERIC"
        );
        bad = basis.clone();
        bad.shells[0].pure = false;
        bad.shells[0].l = u32::MAX;
        assert_eq!(
            workspace_bytes(scheme, &bad, &mol).unwrap_err().code(),
            "NUMERIC"
        );
    }
    let mut huge = basis;
    huge.shells[0].pure = true;
    huge.shells[0].l = u32::MAX;
    assert_eq!(
        workspace_bytes(Scheme::Lowdin, &huge, &mol)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}
