use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, Symmetry, GridSettings) {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let sym = qemicore_mol::symmetry::detect(&mol).unwrap();
    (
        mol,
        basis,
        Matrix::identity(2),
        sym,
        GridSettings {
            radial: 12,
            angular_degree: 11,
            prune: false,
        },
    )
}

#[test]
fn supplied_frame_label_bits_and_output_lifetime_preserve_native_arithmetic() {
    let (mol, basis, c, sym, grid) = fixture();
    let expected = super::super::label(&Ctx::new(), &mol, &basis, &c, &sym, grid).unwrap();
    let ctx = Ctx::new();
    let actual = label(&ctx, &mol, &basis, &c, &sym, grid).unwrap();
    assert_eq!(actual.value().labels, expected.labels);
    assert_eq!(
        actual.value().deviation.to_bits(),
        expected.deviation.to_bits()
    );
    assert_eq!(ctx.memory().used(), output_bytes(2).unwrap());
    let value = actual.into_value();
    assert_eq!(value.labels, expected.labels);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn arbitrary_supplied_column_sets_and_native_even_degree_grids_remain_supported() {
    let (mol, basis, _, sym, mut grid) = fixture();
    let mut columns = Matrix::zeros(2, 3);
    columns.set(0, 0, 1.);
    columns.set(1, 1, 1.);
    columns.set(0, 2, 1.);
    for degree in [0, 2, 11] {
        grid.angular_degree = degree;
        let ctx = Ctx::new();
        let expected = super::super::label(&ctx, &mol, &basis, &columns, &sym, grid).unwrap();
        let actual = label(&ctx, &mol, &basis, &columns, &sym, grid).unwrap();
        assert_eq!(actual.value().labels, expected.labels);
        assert_eq!(
            actual.value().deviation.to_bits(),
            expected.deviation.to_bits()
        );
        assert_eq!(ctx.memory().used(), output_bytes(3).unwrap());
        drop(actual);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_held_and_ancestor_label_admission_refunds_temporary_storage() {
    let (mol, basis, c, sym, grid) = fixture();
    let output = output_bytes(2).unwrap();
    let peak = workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap() + output;
    for gap in [0, 1] {
        let ctx = Ctx::new().with_memory_limit(peak - gap);
        let result = label(&ctx, &mol, &basis, &c, &sym, grid);
        if gap == 1 {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            let owned = result.unwrap();
            assert_eq!(ctx.memory().used(), output);
            assert_eq!(
                label(&ctx, &mol, &basis, &c, &sym, grid)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            drop(owned);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let root = Ctx::new().with_memory_limit(peak);
    let child = root.reserve_memory(peak).unwrap();
    let held = child.reserve_memory(1).unwrap();
    assert_eq!(
        label(&child, &mol, &basis, &c, &sym, grid)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(child.memory().used(), 0);
    let value = label(&child, &mol, &basis, &c, &sym, grid).unwrap();
    assert_eq!(child.memory().used(), output);
    drop(child);
    assert_eq!(root.memory().used(), peak);
    drop(value);
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn malformed_shapes_operations_geometry_and_nonfinite_characters_are_refused() {
    let (mut mol, mut basis, c, mut sym, grid) = fixture();
    let ctx = Ctx::new();
    for matrix in [
        Matrix::zeros(1, 2),
        Matrix::zeros(2, 3),
        Matrix::zeros(2, 2),
    ] {
        assert!(label(&ctx, &mol, &basis, &matrix, &sym, grid).is_err());
    }
    for value in [f64::NAN, f64::MAX] {
        let mut bad = c.clone();
        bad.set(0, 0, value);
        assert!(label(&ctx, &mol, &basis, &bad, &sym, grid).is_err());
    }
    let original = sym.clone();
    sym.operations[0].matrix[0][0] = 0.;
    assert!(label(&ctx, &mol, &basis, &c, &sym, grid).is_err());
    sym = original.clone();
    sym.operations[0].permutation[0] = usize::MAX;
    assert!(label(&ctx, &mol, &basis, &c, &sym, grid).is_err());
    sym = original;
    sym.operations.clear();
    assert!(label(&ctx, &mol, &basis, &c, &sym, grid).is_err());
    basis.shells[0].l = u32::MAX;
    assert!(workspace_bytes(&ctx, &mol, &basis, grid).is_err());
    mol.atoms[0].position.x = f64::NAN;
    assert!(workspace_bytes(&ctx, &mol, &basis, grid).is_err());
    assert!(output_bytes(usize::MAX).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_and_wire_label_stage_cancellation_never_return_unfunded_partial_output() {
    struct Cancel(Ctx, &'static str, bool);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.1)
                && match p.detail {
                    Detail::Enter => !self.2,
                    Detail::Leave { .. } => self.2,
                    _ => false,
                }
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, c, sym, grid) = fixture();
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel(
        root.clone(),
        "properties/irreps-owned",
        true,
    )));
    assert_eq!(
        label(&ctx, &mol, &basis, &Matrix::zeros(2, 2), &sym, grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
    for exit in [false, true] {
        for stage in [
            "properties/irreps-owned",
            "properties/irreps-record",
            "symmetry/electronic",
        ] {
            let root = Ctx::new();
            let ctx = root
                .clone()
                .with_progress(Arc::new(Cancel(root.clone(), stage, exit)));
            let error = if stage == "properties/irreps-owned" {
                label(&ctx, &mol, &basis, &c, &sym, grid).unwrap_err()
            } else {
                super::super::ordinary::analyze(&ctx, &mol, &basis, &c, Some(&c), grid).unwrap_err()
            };
            assert_eq!(error.code(), "CANCELLED");
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn ordinary_both_spin_labels_retain_only_wire_output_and_scientific_refusal_stays_optional() {
    let (mol, basis, c, _, grid) = fixture();
    let output = super::super::ordinary::output_bytes(2).unwrap();
    let peak =
        super::super::ordinary::workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap() + output;
    let ctx = Ctx::new().with_memory_limit(peak);
    let (block, owner) =
        super::super::ordinary::analyze(&ctx, &mol, &basis, &c, Some(&c), grid).unwrap();
    let block = block.unwrap();
    assert_eq!(block.beta_labels.as_ref().unwrap(), &block.labels);
    assert_eq!(ctx.memory().used(), output);
    assert_eq!(
        super::super::ordinary::analyze(&ctx, &mol, &basis, &c, Some(&c), grid)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(block);
    drop(owner);
    let (value, owner) =
        super::super::ordinary::analyze(&ctx, &mol, &basis, &Matrix::zeros(2, 2), None, grid)
            .unwrap();
    assert!(value.is_none() && owner.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
