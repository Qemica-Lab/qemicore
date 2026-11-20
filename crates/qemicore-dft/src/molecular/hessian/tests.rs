use super::*;
use crate::{
    functional::{Functional, lda::Svwn, mixture::Mixture, pbe::Pbe0},
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
};
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Molecule, Point};
use std::sync::Arc;

fn molecule(open: bool) -> Molecule {
    Molecule::new(
        vec![
            Atom::new(if open { "Li" } else { "He" }, Point::bohr(-0.6, 0.1, -0.2)).unwrap(),
            Atom::new("H", Point::bohr(1.7, -0.2, 0.3)).unwrap(),
        ],
        1,
        if open { 2 } else { 1 },
    )
    .unwrap()
}
fn functional(index: usize) -> Box<dyn Functional> {
    match index {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe0),
        _ => Box::new(
            Mixture::new(
                "same-label",
                0.23,
                &[
                    (if index == 2 { 0.37 } else { 0.73 }, "slater"),
                    (0.4, "pbe-c"),
                ],
            )
            .unwrap(),
        ),
    }
}
fn grid(ctx: &Ctx, mol: &Molecule) -> MolecularGrid {
    MolecularGrid::build(
        ctx,
        mol,
        GridSettings {
            radial: 24,
            angular_degree: 11,
            prune: false,
        },
    )
    .unwrap()
}
fn displaced(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], step: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, u) in mol.atoms.iter_mut().zip(d) {
        a.position = Point::bohr(
            a.position.x + step * u[0],
            a.position.y + step * u[1],
            a.position.z + step * u[2],
        );
    }
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

// Independent established analytic gradient kernels: no first orbital response,
// hyper-dual mixed integrals or new second-order XC tables are used here.
fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &Reference<'_>,
) -> Vec<[f64; 3]> {
    use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
    let p = reference.state().channels().map(|s| &s.density);
    let f = reference.state().response_reference().fock;
    let total = p[0].axpy(1., p[1]).unwrap();
    let w = weighted(p[0], f[0])
        .unwrap()
        .axpy(1., &weighted(p[1], f[1]).unwrap())
        .unwrap();
    let kinetic = one_electron(ctx, mol, basis, OneElectron::Kinetic, &total).unwrap();
    let nuclear = one_electron(ctx, mol, basis, OneElectron::NuclearAttraction, &total).unwrap();
    let overlap = one_electron(ctx, mol, basis, OneElectron::Overlap, &w).unwrap();
    let two =
        two_electron_scaled(ctx, basis, p[0], p[1], reference.state().exact_exchange()).unwrap();
    let xc = reference
        .integrator()
        .integrator()
        .gradient(ctx, basis, p[0], p[1])
        .unwrap();
    let repulsion = mol.nuclear_repulsion_gradient().unwrap();
    (0..mol.len())
        .map(|a| {
            std::array::from_fn(|k| {
                kinetic[a][k] + nuclear[a][k] - overlap[a][k]
                    + two[a][k]
                    + xc[a][k]
                    + repulsion[a][k]
            })
        })
        .collect()
}

fn compare_columns(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    index: usize,
    spin: Spin,
    hessian: &Hessian<'_>,
) {
    // Predetermined gate: every entry at BOTH 2e-4 and 1e-4 steps must pass
    // 2e-6 Ha/Bohr². Never choose the better step or tune SCF from this result.
    for a in 0..3 * mol.len() {
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(mol, basis, &seed(mol.len(), a), step);
            let (mm, bm) = displaced(mol, basis, &seed(mol.len(), a), -step);
            let plus =
                Reference::new(ctx, &mp, &bp, functional(index), grid(ctx, &mp), spin).unwrap();
            let minus =
                Reference::new(ctx, &mm, &bm, functional(index), grid(ctx, &mm), spin).unwrap();
            let gp = gradient(ctx, &mp, &bp, &plus);
            let gm = gradient(ctx, &mm, &bm, &minus);
            for b in 0..3 * mol.len() {
                let fd = (gp[b / 3][b % 3] - gm[b / 3][b % 3]) / (2. * step);
                let got = hessian.matrix.get(b, a);
                assert!(
                    (fd - got).abs() < 2e-6,
                    "spin {spin:?} f {index} ({b},{a}) step {step}: {got} vs {fd}"
                );
            }
        }
    }
}

#[test]
fn rks_and_uks_lda_hybrid_hessians_match_two_steps_of_independent_gradients() {
    let ctx = Ctx::new();
    for open in [false, true] {
        let mol = molecule(open);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        for index in [0, 1] {
            let reference = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                functional(index),
                grid(&ctx, &mol),
                spin,
            )
            .unwrap();
            let iterations = reference.state().iterations();
            let h = reference.hessian().unwrap();
            assert_eq!(reference.state().iterations(), iterations);
            assert!(h.asymmetry < 2e-7, "asymmetry {}", h.asymmetry);
            assert!(
                h.translational_residual < 2e-7,
                "translation {}",
                h.translational_residual
            );
            assert_eq!(h.residuals.len(), 3 * mol.len());
            assert!(
                h.residuals
                    .iter()
                    .all(|&r| r <= qemicore_scf::cpks::TOLERANCE)
            );
            let g = gradient(&ctx, &mol, &basis, &reference);
            for (a, b) in h.gradient.iter().flatten().zip(g.iter().flatten()) {
                assert!((a - b).abs() < 2e-8);
            }
            compare_columns(&ctx, &mol, &basis, index, spin, &h);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn actual_same_named_mixtures_and_first_order_storage_are_not_reconstructed() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut matrices = Vec::new();
    for index in [2, 3] {
        let ordinary = Reference::new(
            &ctx,
            &mol,
            &basis,
            functional(index),
            grid(&ctx, &mol),
            Spin::Restricted,
        )
        .unwrap();
        assert_eq!(ordinary.hessian().unwrap_err().code(), "UNSUPPORTED");
        let reference = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            functional(index),
            grid(&ctx, &mol),
            Spin::Restricted,
        )
        .unwrap();
        assert_eq!(
            ordinary.state().energy_total().to_bits(),
            reference.state().energy_total().to_bits()
        );
        let h = reference.hessian().unwrap();
        compare_columns(&ctx, &mol, &basis, index, Spin::Restricted, &h);
        matrices.push(h.matrix.clone());
    }
    assert!(matrices[0].axpy(-1., &matrices[1]).unwrap().max_abs() > 1e-4);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn polyatomic_rks_and_uks_hessians_match_independent_gradient_columns() {
    let ctx = Ctx::new();
    for (charge, multiplicity, spin, index) in
        [(0, 1, Spin::Restricted, 1), (1, 2, Spin::Unrestricted, 0)]
    {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.1, 0., 0.2)).unwrap(),
                Atom::new("H", Point::bohr(0., 1.4, -0.8)).unwrap(),
                Atom::new("H", Point::bohr(0.1, -1.3, -0.9)).unwrap(),
            ],
            charge,
            multiplicity,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let r = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            functional(index),
            grid(&ctx, &mol),
            spin,
        )
        .unwrap();
        let h = r.hessian().unwrap();
        assert!(h.asymmetry < 2e-7);
        assert!(h.translational_residual < 2e-7);
        compare_columns(&ctx, &mol, &basis, index, spin, &h);
    }
}

#[test]
fn exact_exchange_empty_beta_limit_matches_native_uhf_hessian() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.6, 0.4, -0.1)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let r = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        Box::new(Mixture::new("hf-limit", 1., &[]).unwrap()),
        grid(&ctx, &mol),
        Spin::Unrestricted,
    )
    .unwrap();
    let hf = qemicore_scf::cphf::directional::unrestricted::molecular::Reference::new(
        &ctx, &mol, &basis,
    )
    .unwrap();
    let h = r.hessian().unwrap();
    let expected = hf.hessian().unwrap();
    assert!(h.matrix.axpy(-1., &expected.matrix).unwrap().max_abs() < 2e-8);
    for (a, b) in h
        .gradient
        .iter()
        .flatten()
        .zip(expected.gradient.iter().flatten())
    {
        assert!((a - b).abs() < 2e-8);
    }
}

#[test]
fn cartesian_and_pure_d_hessians_match_directional_gradient_differences() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let d = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
    for pure in [false, true] {
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        let mut shell =
            Shell::new(2, vec![0.8, 0.25], &[0.7, -0.2], mol.atoms[0].position, 0).unwrap();
        shell.pure = pure;
        basis.shells.push(shell);
        let r = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            functional(1),
            grid(&ctx, &mol),
            Spin::Restricted,
        )
        .unwrap();
        let h = r.hessian().unwrap();
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(&mol, &basis, &d, step);
            let (mm, bm) = displaced(&mol, &basis, &d, -step);
            let plus = Reference::new(
                &ctx,
                &mp,
                &bp,
                functional(1),
                grid(&ctx, &mp),
                Spin::Restricted,
            )
            .unwrap();
            let minus = Reference::new(
                &ctx,
                &mm,
                &bm,
                functional(1),
                grid(&ctx, &mm),
                Spin::Restricted,
            )
            .unwrap();
            let gp = gradient(&ctx, &mp, &bp, &plus);
            let gm = gradient(&ctx, &mm, &bm, &minus);
            for row in 0..6 {
                let predicted = (0..6)
                    .map(|col| h.matrix.get(row, col) * d[col / 3][col % 3])
                    .sum::<f64>();
                let fd = (gp[row / 3][row % 3] - gm[row / 3][row % 3]) / (2. * step);
                assert!(
                    (predicted - fd).abs() < 2e-6,
                    "pure {pure} step {step}: {predicted} vs {fd}"
                );
            }
        }
    }
}

#[test]
fn closed_spin_reduction_single_atom_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let restricted = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let unrestricted = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Unrestricted,
    )
    .unwrap();
    let h = restricted.hessian().unwrap();
    assert!(
        h.matrix
            .axpy(-1., &unrestricted.hessian().unwrap().matrix)
            .unwrap()
            .max_abs()
            < 2e-8
    );
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let other = pool.install(|| restricted.hessian().unwrap());
        assert_eq!(
            h.matrix
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            other
                .matrix
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
    let atom = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &atom).unwrap();
    let r = Reference::new_second_order(
        &ctx,
        &atom,
        &basis,
        functional(1),
        grid(&ctx, &atom),
        Spin::Restricted,
    )
    .unwrap();
    let h = r.hessian().unwrap();
    assert!(h.matrix.max_abs() < 2e-12);
    assert!(h.gradient.iter().flatten().all(|v| v.abs() < 2e-12));
}

struct CancelAfterResponse {
    ctx: Ctx,
    stage: &'static str,
}
impl ProgressSink for CancelAfterResponse {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with(self.stage) && matches!(event.detail, Detail::None) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_admission_retained_output_and_live_response_cancellation() {
    let outer = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let r = Reference::new_second_order(
        &outer,
        &mol,
        &basis,
        functional(1),
        grid(&outer, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let retained = outer.memory().used();
    let peak = retained + r.hessian_workspace_bytes().unwrap();
    drop(r);
    let ctx = Ctx::new().with_memory_limit(peak);
    let r = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let h = r.hessian().unwrap();
    assert_eq!(ctx.memory().used(), retained + OUTPUT_BYTES);
    drop(h);
    assert_eq!(ctx.memory().used(), retained);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak - 1);
    let r = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        functional(1),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    assert_eq!(r.hessian().unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), retained);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    for stage in ["analytic-ks-hessian-response", "analytic-ks-hessian-mixed"] {
        let ctx = Ctx::new();
        let watcher = ctx.clone();
        let ctx = ctx.with_progress(Arc::new(CancelAfterResponse {
            ctx: watcher,
            stage,
        }));
        let r = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            functional(1),
            grid(&ctx, &mol),
            Spin::Restricted,
        )
        .unwrap();
        let iterations = r.state().iterations();
        assert_eq!(r.hessian().unwrap_err().code(), "CANCELLED");
        assert_eq!(r.state().iterations(), iterations);
        assert_eq!(ctx.memory().used(), retained);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn pulay_multiplier_derivative_matches_an_independent_matrix_polynomial() {
    let p = Matrix::from_col_major(2, 2, vec![0.7, 0.2, 0.2, 0.4]).unwrap();
    let f = Matrix::from_col_major(2, 2, vec![-0.8, 0.3, 0.3, 0.6]).unwrap();
    let dp = Matrix::from_col_major(2, 2, vec![0.1, -0.2, -0.2, 0.3]).unwrap();
    let df = Matrix::from_col_major(2, 2, vec![0.2, 0.1, 0.1, -0.3]).unwrap();
    let dw = weighted_derivative(&p, &f, &dp, &df).unwrap();
    for step in [2e-4, 1e-4] {
        let plus = weighted(&p.axpy(step, &dp).unwrap(), &f.axpy(step, &df).unwrap()).unwrap();
        let minus = weighted(&p.axpy(-step, &dp).unwrap(), &f.axpy(-step, &df).unwrap()).unwrap();
        for (i, actual) in dw.as_slice().iter().enumerate() {
            let fd = (plus.as_slice()[i] - minus.as_slice()[i]) / (2. * step);
            assert!((actual - fd).abs() < 2e-8);
        }
    }
}
