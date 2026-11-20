use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(2))
}

fn bits(v: &Localized) -> Vec<u64> {
    v.coefficients
        .as_slice()
        .iter()
        .chain(v.centroids.iter().flatten())
        .chain(&v.spreads)
        .chain(v.populations.iter().flatten())
        .chain([&v.functional_before, &v.functional_after])
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn both_native_localizers_preserve_supplied_frame_bits_and_independent_output_lifetime() {
    let (mol, basis, c) = fixture();
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let ctx = Ctx::new();
        let plain = super::super::localize(&ctx, &MdEngine, &mol, &basis, &c, 2, scheme).unwrap();
        let value = localize(&ctx, &mol, &basis, &c, 2, scheme).unwrap();
        assert_eq!(bits(value.value()), bits(&plain));
        assert_eq!(value.value().sweeps, plain.sweeps);
        assert_eq!(ctx.memory().used(), output_bytes(2, 2, 2).unwrap());
        let handed = value.into_value();
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(bits(&handed), bits(&plain));
    }
}

#[test]
fn exact_short_held_and_ancestor_localization_budgets_refund_temporary_work() {
    let (mol, basis, c) = fixture();
    let output = output_bytes(2, 2, 2).unwrap();
    let peak = workspace_bytes(&Ctx::new(), &mol, &basis).unwrap() + output;
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(peak + held - 1);
            let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
            assert_eq!(
                localize(&short, &mol, &basis, &c, 2, scheme)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), held);
            drop(prior);
            let ctx = Ctx::new().with_memory_limit(peak + held);
            let prior = (held > 0).then(|| ctx.reserve_memory(held).unwrap());
            let value = localize(&ctx, &mol, &basis, &c, 2, scheme).unwrap();
            assert_eq!(ctx.memory().used(), held + output);
            assert_eq!(
                localize(&ctx, &mol, &basis, &c, 2, scheme)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            drop(value);
            drop(prior);
            assert_eq!(ctx.memory().used(), 0);
        }
        let root = Ctx::new().with_memory_limit(peak);
        let child = root.reserve_memory(peak).unwrap();
        let value = localize(&child, &mol, &basis, &c, 2, scheme).unwrap();
        drop(child);
        assert_eq!(root.memory().used(), peak);
        drop(value);
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn entry_and_final_localization_stage_cancellation_refund_all_owners() {
    struct Cancel {
        root: Ctx,
        leave: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/localization-owned")
                && matches!(
                    (&p.detail, self.leave),
                    (Detail::Enter, false) | (Detail::Leave { .. }, true)
                )
            {
                assert!(self.root.memory().used() > 1 << 20);
                self.root.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, c) = fixture();
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        for leave in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                leave,
            }));
            assert_eq!(
                localize(&ctx, &mol, &basis, &c, 2, scheme)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn localization_quotes_match_retained_algebra_and_malformed_inputs_never_panic() {
    for n in [1_u64, 2, 4096] {
        for a in [1_u64, 2, 256] {
            assert_eq!(
                algebra_bytes(usize::try_from(n).unwrap(), usize::try_from(a).unwrap()).unwrap(),
                ((2 * a + 40) * n * n + 2 * a * n + 32 * (a + n)) * 8 + (1 << 20)
            );
        }
    }
    for (n, a) in [(0, 1), (1, 0), (usize::MAX, 1), (1, usize::MAX)] {
        assert!(algebra_bytes(n, a).is_err());
    }
    let (mol, basis, c) = fixture();
    let ctx = Ctx::new();
    for occupied in [0, 3, usize::MAX] {
        assert!(localize(&ctx, &mol, &basis, &c, occupied, Scheme::Boys).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for mutation in 0..5 {
        let mut basis = basis.clone();
        let mut c = c.clone();
        let mut mol = mol.clone();
        match mutation {
            0 => basis.shells[0].atom = usize::MAX,
            1 => basis.shells[0].l = u32::MAX,
            2 => mol.atoms[0].position.x = f64::NAN,
            3 => c.set(0, 0, f64::NAN),
            _ => c.set(0, 0, f64::MAX),
        }
        assert!(localize(&ctx, &mol, &basis, &c, 2, Scheme::Boys).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}
