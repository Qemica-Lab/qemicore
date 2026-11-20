use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, GridSettings) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(1), GridSettings::coarse())
}

fn bits(p: &BeckeBlock) -> Vec<u64> {
    p.charges
        .iter()
        .chain(&p.populations)
        .chain(p.spin.iter().flatten())
        .chain([&p.electrons, &p.expected_electrons, &p.electron_difference])
        .chain(p.integrated_spin.iter())
        .chain(p.expected_spin.iter())
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn owned_spin_and_spin_free_results_preserve_every_native_bit() {
    for (text, charge, mult, name) in [
        (
            "3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
            0,
            1,
            "6-31G",
        ),
        ("2\nion\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "STO-3G"),
        ("1\nopen\nH 0 0 0\n", 0, 2, "cc-pVDZ"),
    ] {
        let mol = qemicore_mol::io::xyz::parse(text, charge, mult).unwrap();
        let basis = BasisSet::build(name, &mol).unwrap();
        let density = Matrix::identity(basis.n_functions());
        let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());
        for spins in [None, Some((&density, &zero))] {
            let ctx = Ctx::new();
            let grid = GridSettings::coarse();
            let plain = super::super::charges(&ctx, &mol, &basis, &density, spins, grid).unwrap();
            let result = charges(&ctx, &mol, &basis, &density, spins, grid).unwrap();
            assert_eq!(bits(result.value()), bits(&plain));
            assert_eq!(*result.value(), plain);
            assert_eq!(ctx.memory().used(), output_bytes(mol.len()).unwrap());
            drop(result);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn exact_short_occupied_and_ancestor_handoff_keep_only_output_funding() {
    let (mol, basis, density, grid) = fixture();
    let bytes = workspace_bytes(1, 1, grid).unwrap();
    let output = output_bytes(1).unwrap();
    for held in [0, 1 << 20] {
        let short = Ctx::new().with_memory_limit(bytes + held - 1);
        let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
        assert_eq!(
            charges(&short, &mol, &basis, &density, None, grid)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), held);
        drop(prior);
        let ctx = Ctx::new().with_memory_limit(bytes + held);
        let prior = (held > 0).then(|| ctx.reserve_memory(held).unwrap());
        let result = charges(&ctx, &mol, &basis, &density, None, grid).unwrap();
        assert_eq!(ctx.memory().used(), output + held);
        assert_eq!(
            charges(&ctx, &mol, &basis, &density, None, grid)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let (value, owner) = result.into_parts();
        assert_eq!(ctx.memory().used(), output + held);
        drop(value);
        drop(owner);
        drop(prior);
        assert_eq!(ctx.memory().used(), 0);
    }
    let root = Ctx::new().with_memory_limit(bytes);
    let child = root.reserve_memory(bytes).unwrap();
    let result = charges(&child, &mol, &basis, &density, None, grid).unwrap();
    drop(child);
    assert_eq!(root.memory().used(), bytes);
    drop(result.into_value());
    assert_eq!(root.memory().used(), 0);
}

struct Cancel {
    root: Ctx,
    leave: bool,
    owned: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("becke")
            && matches!(
                (&p.detail, self.leave),
                (Detail::Enter, false) | (Detail::Leave { .. }, true)
            )
        {
            // The legacy API's sub-threshold reservations are intentionally
            // uncounted. The owned boundary funds the complete small case too.
            assert_eq!(self.root.memory().used() > 0, self.owned);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn native_and_owned_stage_entry_exit_cancellation_and_invalid_inputs_refund() {
    let (mol, basis, density, grid) = fixture();
    for owned in [false, true] {
        for leave in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                leave,
                owned,
            }));
            let error = if owned {
                charges(&ctx, &mol, &basis, &density, None, grid).unwrap_err()
            } else {
                super::super::charges(&ctx, &mol, &basis, &density, None, grid).unwrap_err()
            };
            assert_eq!(error.code(), "CANCELLED");
            assert_eq!(root.memory().used(), 0);
        }
    }
    for malformed in [
        Matrix::zeros(2, 1),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
    ] {
        let ctx = Ctx::new();
        assert_eq!(
            charges(&ctx, &mol, &basis, &malformed, None, grid)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(output_bytes(usize::MAX).is_err());
    assert!(workspace_bytes(usize::MAX, 1, grid).is_err());
    assert!(workspace_bytes(1, usize::MAX, grid).is_err());
}
