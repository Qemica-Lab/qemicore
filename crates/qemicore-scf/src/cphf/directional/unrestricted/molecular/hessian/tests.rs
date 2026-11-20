use super::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Molecule, Point};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn radical() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(2.1, 0.4, 2.2)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap()
}

fn displaced(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, d) in mol.atoms.iter_mut().zip(d) {
        a.position = Point::bohr(
            a.position.x + h * d[0],
            a.position.y + h * d[1],
            a.position.z + h * d[2],
        );
    }
    let mut basis = basis.clone();
    for s in &mut basis.shells {
        s.center = mol.atoms[s.atom].position;
    }
    (mol, basis)
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tolerance, "{a} vs {b}, gate {tolerance}");
    }
}

fn check_gradient_differences(mol: &Molecule) {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let reference = Reference::new(&ctx, mol, &basis).unwrap();
    let hessian = reference.hessian().unwrap();
    assert!(hessian.asymmetry < 2e-8, "asymmetry {}", hessian.asymmetry);
    assert!(
        hessian.translational_residual < 2e-8,
        "translation {}",
        hessian.translational_residual
    );
    assert_eq!(hessian.iterations.len(), 3 * mol.len());
    assert!(hessian.residuals.iter().all(|v| v.is_finite() && *v < 1e-8));
    let g =
        crate::grad::analytic::gradient_unrestricted(&ctx, mol, &basis, reference.state()).unwrap();
    // Gates fixed before comparison: first derivatives 2e-8 Ha/Bohr, every
    // Cartesian Hessian entry 2e-6 Ha/Bohr² at BOTH 2e-4 and 1e-4 Bohr steps.
    // These references use analytic gradient blocks, not the hyper-dual kernel.
    for a in 0..3 * mol.len() {
        assert!((hessian.gradient[a / 3][a % 3] - g[a / 3][a % 3]).abs() < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(mol, &basis, &seed(mol.len(), a), step);
            let (mm, bm) = displaced(mol, &basis, &seed(mol.len(), a), -step);
            let plus = Reference::new(&ctx, &mp, &bp).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm).unwrap();
            let gp =
                crate::grad::analytic::gradient_unrestricted(&ctx, &mp, &bp, plus.state()).unwrap();
            let gm = crate::grad::analytic::gradient_unrestricted(&ctx, &mm, &bm, minus.state())
                .unwrap();
            for b in 0..3 * mol.len() {
                let fd = (gp[b / 3][b % 3] - gm[b / 3][b % 3]) / (2. * step);
                let got = hessian.matrix.get(b, a);
                assert!(
                    (got - fd).abs() < 2e-6,
                    "({b},{a}), step {step}: {got} vs {fd}"
                );
            }
        }
    }
    drop(hessian);
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn radical_hessian_matches_two_steps_of_independent_analytic_gradients() {
    check_gradient_differences(&radical());
}

#[test]
fn water_cation_hessian_matches_two_steps_of_independent_analytic_gradients() {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, 0., 0.2)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4, -0.8)).unwrap(),
            Atom::new("H", Point::bohr(0.1, -1.3, -0.9)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    check_gradient_differences(&mol);
}

#[test]
fn one_electron_and_fully_polarized_hessians_match_analytic_gradients() {
    for (first, charge, mult) in [("H", 1, 2), ("He", 1, 3)] {
        let mol = Molecule::new(
            vec![
                Atom::new(first, Point::bohr(0.1, -0.2, 0.3)).unwrap(),
                Atom::new("H", Point::bohr(1.6, 0.4, -0.1)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap();
        check_gradient_differences(&mol);
    }
}

#[test]
fn cartesian_and_pure_d_shell_hessians_match_two_directional_steps() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        2,
        2,
    )
    .unwrap();
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    for pure in [false, true] {
        let basis = BasisSet {
            name: "UHF Hessian d-shell check".into(),
            shells: [(0, 0, 1.3), (0, 1, 0.7), (2, 0, 0.8)]
                .map(|(l, atom, exponent)| {
                    let mut shell =
                        Shell::new(l, vec![exponent], &[1.], mol.atoms[atom].position, atom)
                            .unwrap();
                    shell.pure = pure;
                    shell
                })
                .to_vec(),
        };
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let hessian = reference.hessian().unwrap();
        assert!(hessian.asymmetry < 2e-8 && hessian.translational_residual < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(&mol, &basis, &direction, step);
            let (mm, bm) = displaced(&mol, &basis, &direction, -step);
            let plus = Reference::new(&ctx, &mp, &bp).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm).unwrap();
            let gp =
                crate::grad::analytic::gradient_unrestricted(&ctx, &mp, &bp, plus.state()).unwrap();
            let gm = crate::grad::analytic::gradient_unrestricted(&ctx, &mm, &bm, minus.state())
                .unwrap();
            for b in 0..6 {
                let fd = (gp[b / 3][b % 3] - gm[b / 3][b % 3]) / (2. * step);
                let got = sum(&(0..6)
                    .map(|a| hessian.matrix.get(b, a) * direction[a / 3][a % 3])
                    .collect::<Vec<_>>());
                assert!(
                    (got - fd).abs() < 2e-6,
                    "pure {pure}, component {b}: {got} vs {fd}"
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn closed_shell_reduction_and_empty_full_spin_atomic_limits() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let rhf = crate::cphf::directional::molecular::Reference::new(&ctx, &mol, &basis).unwrap();
    let uhf = Reference::new(&ctx, &mol, &basis).unwrap();
    near(
        &rhf.hessian().unwrap().matrix,
        &uhf.hessian().unwrap().matrix,
        2e-8,
    );
    for (element, mult) in [("H", 2), ("He", 1)] {
        let mol = Molecule::new(
            vec![Atom::new(element, Point::bohr(0.1, -0.2, 0.3)).unwrap()],
            0,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let h = reference.hessian().unwrap();
        assert!(h.matrix.as_slice().iter().all(|v| v.abs() < 2e-10));
        assert!(h.gradient.iter().flatten().all(|v| v.abs() < 2e-10));
    }
}

fn bits(h: &Hessian<'_>) -> Vec<u64> {
    h.matrix
        .as_slice()
        .iter()
        .chain(h.gradient.iter().flatten())
        .chain(&h.residuals)
        .chain([&h.asymmetry, &h.translational_residual])
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn reference_reuse_thread_bits_noncanonical_gauge_and_rotation() {
    let ctx = Ctx::new();
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let base = reference.hessian().unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let h = pool.install(|| reference.hessian().unwrap());
        assert_eq!(bits(&h), bits(&base));
        assert_eq!(h.iterations, base.iterations);
    }
    let rotation: Vec<_> = mol
        .atoms
        .iter()
        .flat_map(|a| [-a.position.y, a.position.x, 0.])
        .collect();
    for row in 0..6 {
        let got = sum(&(0..6)
            .map(|col| base.matrix.get(row, col) * rotation[col])
            .collect::<Vec<_>>());
        let g = base.gradient[row / 3];
        let want = [-g[1], g[0], 0.][row % 3];
        assert!((got - want).abs() < 2e-8, "rotation {got} vs {want}");
    }
    // Nondegenerate occupied alpha and virtual beta rotations; leave canonical
    // energy labels untouched so accidental use of those labels is observable.
    for (spin, start, angle) in [(0, 0, 0.41_f64), (1, 1, -0.32)] {
        let (s, c) = angle.sin_cos();
        let mut q = Matrix::identity(basis.n_functions());
        q.set(start, start, c);
        q.set(start + 1, start + 1, c);
        q.set(start + 1, start, s);
        q.set(start, start + 1, -s);
        let state = if spin == 0 {
            &mut reference.state.alpha
        } else {
            &mut reference.state.beta
        };
        state.coefficients = state.coefficients.matmul(&q).unwrap();
    }
    let rotated = reference.hessian().unwrap();
    near(&base.matrix, &rotated.matrix, 2e-8);
    drop(rotated);
    drop(base);
    assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
}

struct Sink {
    watcher: Ctx,
    target: Option<&'static str>,
    scf: AtomicUsize,
}
impl ProgressSink for Sink {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::Relaxed);
        }
        if self.target.is_some_and(|target| p.stage.ends_with(target)) {
            self.watcher.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_admission_live_cancellation_and_no_extra_scf() {
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let peak = super::super::REFERENCE_BYTES
        + OUTPUT_BYTES
        + WORKSPACE_BYTES
        + qemicore_ints::autodiff::second::WORKSPACE_BYTES;
    for limit in [peak - 1, peak] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let r = Reference::new(&ctx, &mol, &basis).unwrap();
        if limit < peak {
            assert_eq!(r.hessian().unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            let h = r.hessian().unwrap();
            assert_eq!(
                ctx.memory().used(),
                super::super::REFERENCE_BYTES + OUTPUT_BYTES
            );
            drop(h);
        }
        assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
        ctx.cancel_token().cancel();
        assert_eq!(r.hessian().unwrap_err().code(), "CANCELLED");
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
    for target in [
        None,
        Some("analytic-uhf-hessian-response"),
        Some("analytic-uhf-hessian-integrals"),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            target,
            scf: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let r = Reference::new(&ctx, &mol, &basis).unwrap();
        let iterations = sink.scf.load(Ordering::Relaxed);
        assert!(iterations > 0);
        if target.is_some() {
            assert_eq!(r.hessian().unwrap_err().code(), "CANCELLED");
        } else {
            drop(r.hessian().unwrap());
        }
        assert_eq!(sink.scf.load(Ordering::Relaxed), iterations);
        assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn full_pulay_weight_derivative_matches_matrix_polynomial_at_two_steps() {
    let matrix = |v: [f64; 9]| Matrix::from_col_major(3, 3, v.to_vec()).unwrap();
    let p = matrix([0.7, 0.1, -0.2, 0.1, 0.4, 0.2, -0.2, 0.2, 0.5]);
    let dp = matrix([0.1, -0.2, 0.3, -0.2, 0.4, -0.1, 0.3, -0.1, 0.2]);
    let f = matrix([-0.7, 0.3, 0.1, 0.3, -0.7, 0.2, 0.1, 0.2, 0.2]);
    let df = matrix([0.2, 0.3, 0.1, 0.3, -0.1, 0.2, 0.1, 0.2, 0.4]);
    let got = weighted_derivative(&p, &f, &dp, &df).unwrap();
    for step in [2e-4, 1e-4] {
        let at = |h| weighted(&p.axpy(h, &dp).unwrap(), &f.axpy(h, &df).unwrap()).unwrap();
        let fd = crate::soscf::scaled(&at(step).axpy(-1., &at(-step)).unwrap(), 0.5 / step);
        near(&got, &fd, 2e-8);
    }
}
