use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_ints::MdEngine;
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, GridSettings) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (
        mol,
        basis,
        Matrix::from_col_major(1, 1, vec![2.]).unwrap(),
        GridSettings::coarse(),
    )
}

fn bits(p: &Hirshfeld) -> (Vec<u64>, Option<Vec<u64>>, u64, u64, usize) {
    (
        p.charges.iter().map(|v| v.to_bits()).collect(),
        p.cm5
            .as_ref()
            .map(|v| v.iter().map(|x| x.to_bits()).collect()),
        p.electrons.to_bits(),
        p.promolecule_electrons.to_bits(),
        p.points,
    )
}

#[test]
fn owned_neutral_and_corrected_partitions_preserve_every_legacy_bit() {
    for (text, charge, mult, name) in [
        (
            "3\nwater\nO 0 0 0\nH 0 0.7572 0.5865\nH 0 -0.7572 0.5865\n",
            0,
            1,
            "6-31G",
        ),
        ("2\nion\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "STO-3G"),
        ("1\nopen\nH 0 0 0\n", 0, 2, "cc-pVDZ"),
    ] {
        let mol = qemicore_mol::io::xyz::parse(text, charge, mult).unwrap();
        let basis = BasisSet::build(name, &mol).unwrap();
        // Supplied symmetric density: no extra molecular reference is needed
        // for a wrapper identity, including pure shells and charged molecules.
        let density = Matrix::identity(basis.n_functions());
        for corrected in [false, true] {
            let expected = super::super::charges(
                &Ctx::new(),
                &MdEngine,
                &mol,
                &basis,
                &density,
                GridSettings::coarse(),
                corrected,
            )
            .unwrap();
            let ctx = Ctx::new();
            let actual = charges(
                &ctx,
                &mol,
                &basis,
                &density,
                GridSettings::coarse(),
                corrected,
            )
            .unwrap();
            assert_eq!(bits(actual.value()), bits(&expected));
            assert_eq!(ctx.memory().used(), output_bytes(mol.len()).unwrap());
            drop(actual);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn exact_short_held_and_ancestor_handoff_keep_only_output_funding() {
    let (mol, basis, density, grid) = fixture();
    let output = output_bytes(mol.len()).unwrap();
    for corrected in [false, true] {
        let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, grid, corrected).unwrap();
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(bytes + held - 1);
            let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
            assert_eq!(
                charges(&short, &mol, &basis, &density, grid, corrected)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), held);
            drop(prior);
            let root = Ctx::new().with_memory_limit(bytes + held);
            let prior = (held > 0).then(|| root.reserve_memory(held).unwrap());
            let result = charges(&root, &mol, &basis, &density, grid, corrected).unwrap();
            assert_eq!(root.memory().used(), held + output);
            assert_eq!(
                charges(&root, &mol, &basis, &density, grid, corrected)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            let (value, owner) = result.into_parts();
            assert_eq!(value.cm5.is_some(), corrected);
            assert_eq!(root.memory().used(), held + output);
            drop(value);
            drop(owner);
            drop(prior);
            assert_eq!(root.memory().used(), 0);
        }
        let root = Ctx::new().with_memory_limit(bytes);
        let child = root.reserve_memory(bytes).unwrap();
        let value = charges(&child, &mol, &basis, &density, grid, corrected).unwrap();
        drop(child);
        // Its independently funded child still retains its supplied ancestor.
        assert_eq!(root.memory().used(), bytes);
        drop(value.into_value());
        assert_eq!(root.memory().used(), 0);
    }
}

struct Cancel {
    root: Ctx,
    target: &'static str,
    leave: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.target)
            && matches!(
                (&p.detail, self.leave),
                (Detail::Enter, false) | (Detail::Leave { .. }, true)
            )
        {
            assert!(self.root.memory().used() > 0);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn every_entry_and_return_cancellation_refunds_and_returns_no_partition() {
    let (mol, basis, density, grid) = fixture();
    for target in [
        "hirshfeld-owned",
        "hirshfeld-native/evaluate",
        "cm5-correction",
    ] {
        for leave in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                target,
                leave,
            }));
            assert_eq!(
                charges(&ctx, &mol, &basis, &density, grid, true)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
    // The legacy native API itself also checks its final stage-exit callback.
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel {
        root: root.clone(),
        target: "hirshfeld-native/evaluate",
        leave: true,
    }));
    assert_eq!(
        super::super::charges_native(&ctx, &mol, &basis, &density, grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel {
        root: root.clone(),
        target: "hirshfeld-native/prepare",
        leave: true,
    }));
    assert_eq!(
        super::super::native_workspace_bytes(&ctx, &mol, &basis, grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn invalid_inputs_nonfinite_results_and_size_overflow_release_output_owners() {
    let (mol, basis, _, grid) = fixture();
    for density in [
        Matrix::zeros(2, 1),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
    ] {
        let ctx = Ctx::new();
        assert!(charges(&ctx, &mol, &basis, &density, grid, true).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mol = qemicore_mol::io::xyz::parse("2\nHe2\nHe 0 0 0\nHe 0 0 2\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::from_col_major(2, 2, vec![f64::MAX, 0., 0., f64::MAX]).unwrap();
    let ctx = Ctx::new();
    assert_eq!(
        charges(&ctx, &mol, &basis, &density, grid, true)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert!(output_bytes(usize::MAX).is_err());
    assert!(correction_bytes(usize::MAX).is_err());
}
