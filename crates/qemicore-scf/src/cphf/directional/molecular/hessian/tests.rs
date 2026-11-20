use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0.15, 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(-0.1, -1.3309, -0.7867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn ion() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        1,
        1,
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
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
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
    // Fixed gates before numerical comparisons: every Cartesian column at
    // two independent steps, 2e-6 Ha/Bohr². Use the analytic gradient driver,
    // not the Hessian's mixed integrals or its orbital-response contraction.
    let g = crate::grad::analytic::gradient(&ctx, mol, &basis, reference.state()).unwrap();
    for a in 0..3 * mol.len() {
        let d = seed(mol.len(), a);
        assert!((hessian.gradient[a / 3][a % 3] - g[a / 3][a % 3]).abs() < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(mol, &basis, &d, step);
            let (mm, bm) = displaced(mol, &basis, &d, -step);
            let plus = Reference::new(&ctx, &mp, &bp).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm).unwrap();
            let gp = crate::grad::analytic::gradient(&ctx, &mp, &bp, plus.state()).unwrap();
            let gm = crate::grad::analytic::gradient(&ctx, &mm, &bm, minus.state()).unwrap();
            for b in 0..3 * mol.len() {
                let fd = (gp[b / 3][b % 3] - gm[b / 3][b % 3]) / (2. * step);
                let got = hessian.matrix.get(b, a);
                assert!(
                    (got - fd).abs() < 2e-6,
                    "({b},{a}), step {step}: analytic {got}, FD {fd}"
                );
            }
        }
    }
}

#[test]
fn asymmetric_water_hessian_matches_analytic_gradient_differences() {
    check_gradient_differences(&water());
}

#[test]
fn charged_heteronuclear_hessian_matches_analytic_gradient_differences() {
    check_gradient_differences(&ion());
}

#[test]
fn cartesian_and_pure_d_shell_hessians_match_gradient_response() {
    use qemicore_basis::Shell;
    let ctx = Ctx::new();
    let mol = ion();
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    for pure in [false, true] {
        let shells = [(0, 0, 1.3), (0, 1, 0.7), (2, 0, 0.8)]
            .map(|(l, atom, exponent)| {
                let mut s =
                    Shell::new(l, vec![exponent], &[1.], mol.atoms[atom].position, atom).unwrap();
                s.pure = pure;
                s
            })
            .to_vec();
        let basis = BasisSet {
            name: "native Hessian d-shell check".into(),
            shells,
        };
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let hessian = reference.hessian().unwrap();
        assert!(hessian.asymmetry < 2e-8);
        assert!(hessian.translational_residual < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(&mol, &basis, &direction, step);
            let (mm, bm) = displaced(&mol, &basis, &direction, -step);
            let plus = Reference::new(&ctx, &mp, &bp).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm).unwrap();
            let gp = crate::grad::analytic::gradient(&ctx, &mp, &bp, plus.state()).unwrap();
            let gm = crate::grad::analytic::gradient(&ctx, &mm, &bm, minus.state()).unwrap();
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
}

#[test]
fn reference_reuse_thread_bits_memory_and_rotational_covariance() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mol = ion();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let hessian = reference.hessian().unwrap();
    assert_eq!(
        ctx.memory().used(),
        super::super::REFERENCE_BYTES + OUTPUT_BYTES
    );
    let bits = |h: &Hessian<'_>| {
        h.matrix
            .as_slice()
            .iter()
            .chain(h.gradient.iter().flatten())
            .chain(&h.residuals)
            .chain([&h.asymmetry, &h.translational_residual])
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| reference.hessian().unwrap());
        assert_eq!(bits(&got), bits(&hessian));
        assert_eq!(got.iterations, hessian.iterations);
    }
    // At a nonstationary geometry rotational covariance reads H*(Omega R)
    // = Omega*g, not a zero rotational eigenvalue. A z-axis generator.
    let rotation: Vec<_> = mol
        .atoms
        .iter()
        .flat_map(|a| [-a.position.y, a.position.x, 0.])
        .collect();
    for row in 0..3 * mol.len() {
        let actual = sum(&(0..rotation.len())
            .map(|col| hessian.matrix.get(row, col) * rotation[col])
            .collect::<Vec<_>>());
        let g = hessian.gradient[row / 3];
        let expected = [-g[1], g[0], 0.][row % 3];
        assert!(
            (actual - expected).abs() < 2e-8,
            "rotation {actual} vs {expected}"
        );
    }
    drop(hessian);
    assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn hessian_admission_and_cancellation_release_all_temporary_storage() {
    let mol = ion();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let peak = super::super::REFERENCE_BYTES
        + OUTPUT_BYTES
        + WORKSPACE_BYTES
        + qemicore_ints::autodiff::second::WORKSPACE_BYTES;
    for limit in [peak - 1, peak] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let result = reference.hessian();
        if limit < peak {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            drop(result.unwrap());
        }
        assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
        ctx.cancel_token().cancel();
        assert_eq!(reference.hessian().unwrap_err().code(), "CANCELLED");
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn single_atom_full_occupation_has_zero_nuclear_hessian() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let hessian = reference.hessian().unwrap();
    assert!(hessian.matrix.as_slice().iter().all(|v| v.abs() < 2e-10));
    assert!(hessian.gradient.iter().flatten().all(|v| v.abs() < 2e-10));
}

#[test]
fn full_occupied_weighted_density_response_is_gauge_invariant() {
    let matrix = |data: [f64; 9]| Matrix::from_col_major(3, 3, data.to_vec()).unwrap();
    let c = matrix([1., 0.1, -0.2, 0.3, 0.8, 0.1, -0.1, 0.2, 0.9]);
    let dc = matrix([0.1, -0.2, 0.3, 0.2, 0.4, -0.1, 0.3, -0.1, 0.2]);
    // Exactly degenerate occupied reference, but a nondiagonal tangent.
    let f = matrix([-0.7, 0., 0., 0., -0.7, 0., 0., 0., 0.2]);
    let df = matrix([0.2, 0.3, 0.1, 0.3, -0.1, 0.2, 0.1, 0.2, 0.4]);
    let q = matrix([0.8, 0.6, 0., -0.6, 0.8, 0., 0., 0., 1.]);
    let (w, dw) = weighted(&c, &dc, &f, &df, 2);
    let (rotated_w, rotated_dw) = weighted(
        &c.matmul(&q).unwrap(),
        &dc.matmul(&q).unwrap(),
        &q.transpose().matmul(&f).unwrap().matmul(&q).unwrap(),
        &q.transpose().matmul(&df).unwrap().matmul(&q).unwrap(),
        2,
    );
    for (a, b) in w
        .as_slice()
        .iter()
        .chain(dw.as_slice())
        .zip(rotated_w.as_slice().iter().chain(rotated_dw.as_slice()))
    {
        assert!((a - b).abs() < 2e-12);
    }
    for step in [2e-4, 1e-4] {
        let at = |h| {
            weighted(
                &c.axpy(h, &dc).unwrap(),
                &Matrix::square(3),
                &f.axpy(h, &df).unwrap(),
                &Matrix::square(3),
                2,
            )
            .0
        };
        let plus = at(step);
        let minus = at(-step);
        for ((d, p), m) in dw
            .as_slice()
            .iter()
            .zip(plus.as_slice())
            .zip(minus.as_slice())
        {
            assert!((d - (p - m) / (2. * step)).abs() < 2e-8);
        }
    }
}

#[test]
fn live_cancellation_at_each_hessian_stage_never_reconverges_scf_or_leaks() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        watcher: Ctx,
        target: &'static str,
        scf: AtomicUsize,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.scf.fetch_add(1, Ordering::Relaxed);
            }
            if p.stage.ends_with(self.target) {
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let mol = ion();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for target in ["analytic-hessian-response", "analytic-hessian-integrals"] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            target,
            scf: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let iterations = sink.scf.load(Ordering::Relaxed);
        assert!(iterations > 0);
        assert_eq!(reference.hessian().unwrap_err().code(), "CANCELLED");
        assert_eq!(sink.scf.load(Ordering::Relaxed), iterations);
        assert_eq!(ctx.memory().used(), super::super::REFERENCE_BYTES);
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
}
