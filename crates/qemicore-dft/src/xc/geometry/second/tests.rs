use super::*;
use crate::{
    functional::{b3lyp, lda, mixture::Mixture, pbe},
    grid::GridSettings,
};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Molecule, Point};
use std::sync::Arc;

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.1, -0.2)).unwrap(),
            Atom::new("He", Point::bohr(0.8, -0.2, 0.3)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap()
}

fn settings() -> GridSettings {
    GridSettings {
        radial: 18,
        angular_degree: 11,
        prune: false,
    }
}

fn first() -> [[Length; 3]; 2] {
    [[0.3, -0.2, 0.1], [-0.15, 0.07, 0.25]].map(|v| v.map(Length::bohr))
}
fn second() -> [[Length; 3]; 2] {
    [[-0.1, 0.3, 0.2], [0.17, -0.12, 0.08]].map(|v| v.map(Length::bohr))
}

fn densities(n: usize) -> [Matrix<f64>; 2] {
    std::array::from_fn(|spin| {
        let mut p = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let value = 0.01 * ((i + spin + 1) as f64).sin() * ((j + spin + 1) as f64).sin();
                p.set(
                    i,
                    j,
                    value
                        + if i == j {
                            0.2 + 0.06 * (i + spin) as f64
                        } else {
                            0.
                        },
                );
            }
        }
        p
    })
}

fn functionals() -> Vec<Box<dyn Functional>> {
    vec![
        Box::new(lda::Slater),
        Box::new(lda::VwnCorrelation),
        Box::new(lda::Pw92Correlation),
        Box::new(lda::Svwn),
        Box::new(b3lyp::B88Gradient),
        Box::new(b3lyp::B88),
        Box::new(b3lyp::Lyp),
        Box::new(b3lyp::B3lyp),
        Box::new(pbe::PbeExchange),
        Box::new(pbe::PbeCorrelation),
        Box::new(pbe::Pbe),
        Box::new(pbe::Pbe0),
        Box::new(pbe::PbeExchangeGradient),
        Box::new(pbe::PbeExchangeVwn),
        Box::new(
            Mixture::new(
                "second-test",
                0.23,
                &[(0.77, "slater"), (0.4, "pbe-c"), (0.6, "lyp")],
            )
            .unwrap(),
        ),
    ]
}

fn moved(
    mol: &Molecule,
    basis: &BasisSet,
    direction: &[[Length; 3]],
    step: f64,
) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (atom, u) in mol.atoms.iter_mut().zip(direction) {
        atom.position = Point::bohr(
            atom.position.x + step * u[0].as_bohr(),
            atom.position.y + step * u[1].as_bohr(),
            atom.position.z + step * u[2].as_bohr(),
        );
    }
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

fn values(x: HyperDual) -> [f64; 4] {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
}

fn compare_steps(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    p: [&Matrix<f64>; 2],
    index: usize,
    actual: HyperDual,
) {
    // Fixed before execution: both steps must pass 2e-7 absolute + 2e-6 relative.
    for step in [2e-4, 1e-4] {
        let derivative = |sign: f64| {
            let (mol, basis) = moved(mol, basis, &second(), sign * step);
            let first_order = FirstOrder::new(
                ctx,
                functionals().remove(index),
                MolecularGrid::build(ctx, &mol, settings()).unwrap(),
                &basis,
            )
            .unwrap();
            first_order
                .response(ctx, p, &first())
                .unwrap()
                .energy_derivative
        };
        let fd = (derivative(1.) - derivative(-1.)) / (2. * step);
        assert!(
            (fd - actual.derivative.derivative).abs() < 2e-7 + 2e-6 * fd.abs(),
            "functional {index}, step {step}: mixed {} vs {fd}",
            actual.derivative.derivative
        );
    }
}

#[test]
fn all_native_kernels_and_actual_mixture_match_first_response_at_both_steps() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let p = densities(basis.n_functions());
    for (index, functional) in functionals().into_iter().enumerate() {
        let r = Integrator::new(
            &ctx,
            functional,
            MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
            &basis,
        )
        .unwrap();
        for reference in [[&p[0], &p[1]], [&p[0], &p[0]]] {
            let energy = r.energy(&ctx, reference, &first(), &second()).unwrap();
            let ordinary = r
                .first_order()
                .integrator()
                .evaluate(&ctx, reference[0], reference[1])
                .unwrap();
            assert!((energy.value.value - ordinary.energy).abs() < 2e-10);
            let a = r.first_order().response(&ctx, reference, &first()).unwrap();
            let b = r
                .first_order()
                .response(&ctx, reference, &second())
                .unwrap();
            assert!((energy.value.derivative - a.energy_derivative).abs() < 2e-10);
            assert!((energy.derivative.value - b.energy_derivative).abs() < 2e-10);
            compare_steps(&ctx, &mol, &basis, reference, index, energy);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contracted_pure_and_cartesian_d_shells_and_nearly_symmetric_density() {
    use qemicore_basis::Shell;
    let ctx = Ctx::new();
    let mol = molecule();
    for pure in [false, true] {
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        let mut shell =
            Shell::new(2, vec![1.2, 0.35], &[0.7, -0.2], mol.atoms[0].position, 0).unwrap();
        shell.pure = pure;
        basis.shells.push(shell);
        let mut p = densities(basis.n_functions());
        let off_diagonal = p[0].get(0, 1) + 2e-13;
        p[0].set(0, 1, off_diagonal);
        for index in [3, 11] {
            let r = Integrator::new(
                &ctx,
                functionals().remove(index),
                MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
                &basis,
            )
            .unwrap();
            let e = r.energy(&ctx, [&p[0], &p[1]], &first(), &second()).unwrap();
            compare_steps(&ctx, &mol, &basis, [&p[0], &p[1]], index, e);
        }
    }
}

#[test]
fn direction_symmetry_translation_scaling_empty_spin_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = densities(basis.n_functions());
    let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());
    let r = Integrator::new(
        &ctx,
        Box::new(pbe::Pbe0),
        MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
        &basis,
    )
    .unwrap();
    let scaled = first().map(|u| u.map(|x| Length::bohr(-3. * x.as_bohr())));
    let translation = [[Length::bohr(0.3), Length::bohr(-0.2), Length::bohr(0.1)]; 2];
    for reference in [[&p[0], &p[1]], [&p[0], &zero], [&zero, &zero]] {
        let a = r.energy(&ctx, reference, &first(), &second()).unwrap();
        let b = r.energy(&ctx, reference, &second(), &first()).unwrap();
        assert!((a.derivative.derivative - b.derivative.derivative).abs() < 2e-10);
        let s = r.energy(&ctx, reference, &scaled, &second()).unwrap();
        assert!((s.derivative.derivative + 3. * a.derivative.derivative).abs() < 3e-10);
        let t = r.energy(&ctx, reference, &translation, &second()).unwrap();
        assert!(t.value.derivative.abs() < 2e-12 && t.derivative.derivative.abs() < 2e-12);
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let b = pool.install(|| r.energy(&ctx, reference, &first(), &second()).unwrap());
            assert_eq!(values(a).map(f64::to_bits), values(b).map(f64::to_bits));
        }
    }
}

struct CancelAtEntry(Ctx);
impl ProgressSink for CancelAtEntry {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("xc-geometry-second") && matches!(event.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn combined_admission_retained_tables_response_limits_and_cancellation() {
    let outer = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = densities(basis.n_functions());
    for index in [3, 11] {
        let grid = MolecularGrid::build(&outer, &mol, settings()).unwrap();
        let peak = Integrator::construction_workspace_bytes(
            &grid,
            basis.n_functions(),
            functionals()[index].needs_gradient(),
        )
        .unwrap();
        // A cloned Vec can have a smaller capacity than the original grid.
        // Admission is based on the actual object supplied to construction.
        let short_grid = grid.clone();
        let short_peak = Integrator::construction_workspace_bytes(
            &short_grid,
            basis.n_functions(),
            functionals()[index].needs_gradient(),
        )
        .unwrap();
        let short = Ctx::new().with_memory_limit(short_peak - 1);
        assert_eq!(
            Integrator::new(&short, functionals().remove(index), short_grid, &basis)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let retained = Integrator::storage_bytes(
            &grid,
            basis.n_functions(),
            functionals()[index].needs_gradient(),
        )
        .unwrap();
        let ctx = Ctx::new().with_memory_limit(peak);
        let r = Integrator::new(&ctx, functionals().remove(index), grid, &basis).unwrap();
        assert_eq!(ctx.memory().used(), retained);
        let workspace = r.workspace_bytes().unwrap();
        assert_eq!(
            workspace,
            Integrator::estimate_workspace_bytes(basis.n_functions(), 2).unwrap()
        );
        assert!(Integrator::estimate_workspace_bytes(usize::MAX, 2).is_err());
        let response_ctx = Ctx::new().with_memory_limit(workspace);
        r.energy(&response_ctx, [&p[0], &p[1]], &first(), &second())
            .unwrap();
        assert_eq!(response_ctx.memory().used(), 0);
        let response_ctx = Ctx::new().with_memory_limit(workspace - 1);
        assert_eq!(
            r.energy(&response_ctx, [&p[0], &p[1]], &first(), &second())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(response_ctx.memory().used(), 0);
        let response_ctx = Ctx::new();
        let watcher = response_ctx.clone();
        let response_ctx = response_ctx.with_progress(Arc::new(CancelAtEntry(watcher)));
        assert_eq!(
            r.energy(&response_ctx, [&p[0], &p[1]], &first(), &second())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(response_ctx.memory().used(), 0);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn density_direction_and_functional_refusals_leave_no_scratch() {
    struct Unsupported;
    impl Functional for Unsupported {
        fn name(&self) -> &'static str {
            "unsupported"
        }
        fn evaluate(&self, density: &crate::functional::Density) -> crate::functional::Value {
            lda::Svwn.evaluate(density)
        }
    }
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = densities(basis.n_functions());
    let r = Integrator::new(
        &ctx,
        Box::new(lda::Svwn),
        MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
        &basis,
    )
    .unwrap();
    let baseline = ctx.memory().used();
    assert_eq!(
        r.energy(&ctx, [&p[0], &p[1]], &first()[..1], &second())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut bad = first();
    bad[0][0] = Length::bohr(f64::NAN);
    assert_eq!(
        r.energy(&ctx, [&p[0], &p[1]], &bad, &second())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut bad = p[0].clone();
    bad.set(0, 1, 0.1);
    assert_eq!(
        r.energy(&ctx, [&bad, &p[1]], &first(), &second())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let bad = Matrix::zeros(1, 1);
    assert_eq!(
        r.energy(&ctx, [&bad, &p[1]], &first(), &second())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), baseline);
    let unsupported = Integrator::new(
        &ctx,
        Box::new(Unsupported),
        MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
        &basis,
    )
    .unwrap();
    let baseline = ctx.memory().used();
    assert_eq!(
        unsupported
            .energy(&ctx, [&p[0], &p[1]], &first(), &second())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), baseline);
}
