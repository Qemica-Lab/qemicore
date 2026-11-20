use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> (Molecule, BasisSet, Matrix<f64>, GridSettings) {
    let mol = qemicore_mol::io::xyz::parse("1\nH\nH 0 0 0\n", 0, 2).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(1), GridSettings::default())
}

fn bits(p: &HirshfeldIBlock) -> Vec<u64> {
    let mut bits: Vec<_> = p
        .charges
        .iter()
        .chain(&p.populations)
        .chain(&p.reference_populations)
        .chain([
            &p.residual,
            &p.convergence,
            &p.mixing,
            &p.electrons,
            &p.expected_electrons,
            &p.promolecule_electrons,
            &p.unassigned_electrons,
        ])
        .map(|v| v.to_bits())
        .collect();
    for r in &p.references {
        bits.push(r.energy_hartree.to_bits());
        bits.push(r.density_electrons.to_bits());
        bits.extend(r.residual.map(f64::to_bits));
    }
    bits
}

#[test]
fn owned_converged_and_cycle_limited_records_preserve_every_native_bit() {
    for (text, charge, mult, name) in [
        ("1\nH\nH 0 0 0\n", 0, 2, "STO-3G"),
        ("2\nion\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "6-31G"),
        ("1\nHe\nHe 0 0 0\n", 0, 1, "cc-pVDZ"),
    ] {
        let mol = qemicore_mol::io::xyz::parse(text, charge, mult).unwrap();
        let basis = BasisSet::build(name, &mol).unwrap();
        let mut density = Matrix::zeros(basis.n_functions(), basis.n_functions());
        density.set(0, 0, 0.75);
        // A one-update supplied-density comparison also pins the actual last
        // references/residual on nonconvergence, without requesting extra ions.
        let controls = HirshfeldISpec {
            max_iterations: Some(1),
            convergence: Some(1e-16),
            mixing: Some(0.5),
        };
        let ctx = Ctx::new();
        let plain = super::super::charges(
            &ctx,
            &mol,
            &basis,
            &density,
            GridSettings::default(),
            controls,
        )
        .unwrap();
        let owned = charges(
            &ctx,
            &mol,
            &basis,
            &density,
            GridSettings::default(),
            controls,
        )
        .unwrap();
        assert_eq!(bits(owned.value()), bits(&plain));
        assert_eq!(*owned.value(), plain);
        assert!(!owned.value().converged);
        assert_eq!(
            ctx.memory().used(),
            output_bytes(mol.len(), basis.name.len()).unwrap()
        );
        drop(owned);
        assert_eq!(ctx.memory().used(), 0);
    }
    let (mol, basis, density, grid) = fixture();
    let ctx = Ctx::new();
    let controls = HirshfeldISpec::default();
    let plain = super::super::charges(&ctx, &mol, &basis, &density, grid, controls).unwrap();
    let owned = charges(&ctx, &mol, &basis, &density, grid, controls).unwrap();
    assert!(owned.value().converged);
    assert_eq!(bits(owned.value()), bits(&plain));
    assert_eq!(*owned.value(), plain);
}

#[test]
fn exact_short_held_and_ancestor_handoff_keep_only_ionic_output_funding() {
    let (mol, basis, density, grid) = fixture();
    let controls = HirshfeldISpec::default();
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap();
    let output = output_bytes(mol.len(), basis.name.len()).unwrap();
    for held in [0, 1 << 20] {
        let short = Ctx::new().with_memory_limit(bytes + held - 1);
        let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
        assert_eq!(
            charges(&short, &mol, &basis, &density, grid, controls)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), held);
        drop(prior);
        let root = Ctx::new().with_memory_limit(bytes + held);
        let prior = (held > 0).then(|| root.reserve_memory(held).unwrap());
        let result = charges(&root, &mol, &basis, &density, grid, controls).unwrap();
        assert_eq!(root.memory().used(), output + held);
        assert_eq!(
            charges(&root, &mol, &basis, &density, grid, controls)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let (value, owner) = result.into_parts();
        assert_eq!(root.memory().used(), output + held);
        drop(value);
        drop(owner);
        drop(prior);
        assert_eq!(root.memory().used(), 0);
    }
    let root = Ctx::new().with_memory_limit(bytes);
    let child = root.reserve_memory(bytes).unwrap();
    let result = charges(&child, &mol, &basis, &density, grid, controls).unwrap();
    drop(child);
    assert_eq!(root.memory().used(), bytes);
    drop(result.into_value());
    assert_eq!(root.memory().used(), 0);
}

struct Cancel {
    root: Ctx,
    stage: &'static str,
    leave: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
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
fn plain_owned_and_quote_stage_entry_exit_cancellation_returns_no_record() {
    let (mol, basis, density, grid) = fixture();
    for stage in ["hirshfeld-i/prepare", "hirshfeld-i/evaluate"] {
        for leave in [false, true] {
            for owned in [false, true] {
                let root = Ctx::new();
                let ctx = root.clone().with_progress(Arc::new(Cancel {
                    root: root.clone(),
                    stage,
                    leave,
                }));
                let error = if owned {
                    charges(
                        &ctx,
                        &mol,
                        &basis,
                        &density,
                        grid,
                        HirshfeldISpec::default(),
                    )
                    .unwrap_err()
                } else {
                    super::super::charges(
                        &ctx,
                        &mol,
                        &basis,
                        &density,
                        grid,
                        HirshfeldISpec::default(),
                    )
                    .unwrap_err()
                };
                assert_eq!(error.code(), "CANCELLED");
                assert_eq!(root.memory().used(), 0);
            }
        }
    }
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel {
        root: root.clone(),
        stage: "hirshfeld-i/prepare",
        leave: true,
    }));
    assert_eq!(
        workspace_bytes(&ctx, &mol, &basis, grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn malformed_density_basis_controls_and_output_overflow_refund() {
    let (mol, basis, density, grid) = fixture();
    for bad in [
        Matrix::zeros(2, 1),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
    ] {
        let ctx = Ctx::new();
        assert_eq!(
            charges(&ctx, &mol, &basis, &bad, grid, HirshfeldISpec::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let mut bad_basis = basis.clone();
    bad_basis.shells[0].exponents[0] *= 1.01;
    assert!(
        charges(
            &ctx,
            &mol,
            &bad_basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        charges(
            &ctx,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec {
                mixing: Some(0.0),
                ..HirshfeldISpec::default()
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    assert!(output_bytes(usize::MAX, 1).is_err());
    assert!(output_bytes(1, usize::MAX).is_err());
}
