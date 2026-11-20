use super::*;
use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::{BasisSet, Shell};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dual::Dual;

fn scalar(value: f64) -> Matrix<f64> {
    Matrix::from_col_major(1, 1, vec![value]).unwrap()
}

fn fixture() -> [Matrix<f64>; 4] {
    [
        Matrix::from_col_major(2, 2, vec![1.0, 0.2, 0.2, 1.3]).unwrap(),
        Matrix::from_col_major(2, 2, vec![1.7, 0.3, 0.3, 0.8]).unwrap(),
        Matrix::from_col_major(2, 2, vec![-3.0, -0.2, -0.2, -1.0]).unwrap(),
        Matrix::from_col_major(2, 2, vec![-8.0, 0.4, 0.4, -2.0]).unwrap(),
    ]
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(error < tol, "matrix error {error:e}, tolerance {tol:e}");
}

#[test]
fn scalar_free_particle_matches_stable_analytic_energy() {
    let ctx = Ctx::new();
    for t in [0.01, 1.5, 100.0, 10_000.0] {
        let h = decouple(&ctx, &scalar(1.0), &scalar(t), &scalar(0.0), &scalar(0.0)).unwrap();
        let expected = 2.0 * t / ((1.0 + 2.0 * t / SPEED_OF_LIGHT_AU.powi(2)).sqrt() + 1.0);
        assert!((h.hcore.get(0, 0) - expected).abs() < 1e-9);
        assert!(h.hcore.get(0, 0) < t);
    }
}

#[test]
fn scalar_potential_matches_independent_quadratic_root() {
    let ctx = Ctx::new();
    let (s, t, v, w) = (1.4, 2.3, -4.1, -7.8);
    let c2 = SPEED_OF_LIGHT_AU.powi(2);
    let a = v / s;
    let d = w / (2.0 * t) - 2.0 * c2;
    let k2 = 2.0 * c2 * t / s;
    let expected = a + 2.0 * k2 / ((a - d).hypot(2.0 * k2.sqrt()) + a - d);
    let h = decouple(&ctx, &scalar(s), &scalar(t), &scalar(v), &scalar(w)).unwrap();
    assert!((h.hcore.get(0, 0) / s - expected).abs() < 1e-11);
    assert!((h.electronic_energies[0] - expected).abs() < 1e-9);
}

#[test]
fn transformed_spectrum_and_metric_match_generalized_dirac_problem() {
    let ctx = Ctx::new();
    let [s, t, v, w] = fixture();
    let h = decouple(&ctx, &s, &t, &v, &w).unwrap();
    let (_, si) = roots(&ctx, &s).unwrap();
    let (e, _) = eigh(&ctx, &congruence(&si, &h.hcore).unwrap()).unwrap();
    for (a, b) in e.iter().zip(&h.electronic_energies) {
        assert!((a - b).abs() < 1e-9);
    }
    let tilde = s
        .axpy(
            1.0 / (2.0 * SPEED_OF_LIGHT_AU.powi(2)),
            &congruence(&h.decoupling, &t).unwrap(),
        )
        .unwrap();
    near(&congruence(&h.renormalization, &tilde).unwrap(), &s, 1e-11);
    assert!(h.metric_residual < 1e-11 && h.eigen_residual < 1e-11);
}

#[test]
fn constant_potential_shift_does_not_reclassify_roots_by_sign() {
    let ctx = Ctx::new();
    let [s, t, v, w] = fixture();
    let base = decouple(&ctx, &s, &t, &v, &w).unwrap();
    for shift in [-5.0, 5.0].map(|x| x * SPEED_OF_LIGHT_AU.powi(2)) {
        let moved = decouple(
            &ctx,
            &s,
            &t,
            &v.axpy(shift, &s).unwrap(),
            &w.axpy(2.0 * shift, &t).unwrap(),
        )
        .unwrap();
        near(&moved.hcore, &base.hcore.axpy(shift, &s).unwrap(), 1e-8);
        near(&moved.decoupling, &base.decoupling, 1e-10);
    }
}

#[test]
fn nonorthogonal_basis_congruence_preserves_decoupled_operator() {
    let ctx = Ctx::new();
    let matrices = fixture();
    let [s, t, v, w] = &matrices;
    let base = decouple(&ctx, s, t, v, w).unwrap();
    let transform = Matrix::from_col_major(2, 2, vec![1.3, 0.1, 0.2, 0.8]).unwrap();
    let moved = matrices.map(|m| congruence(&transform, &m).unwrap());
    let [s, t, v, w] = &moved;
    let h = decouple(&ctx, s, t, v, w).unwrap();
    near(
        &h.hcore,
        &congruence(&transform, &base.hcore).unwrap(),
        1e-10,
    );
}

#[test]
fn nonrelativistic_limit_recovers_kinetic_plus_potential() {
    let ctx = Ctx::new();
    let [s, t, v, w] = fixture();
    let h = decouple_at_speed(&ctx, &s, &t, &v, &w, 10_000.0).unwrap();
    near(&h.hcore, &t.axpy(1.0, &v).unwrap(), 1e-7);
    near(&h.decoupling, &Matrix::identity(2), 1e-7);
}

#[test]
fn ql_solver_and_degenerate_electronic_blocks() {
    let ctx = Ctx::new();
    let n = 17;
    let s = Matrix::identity(n);
    let t = scale(&s, 1.5);
    let z = Matrix::square(n);
    let h = decouple(&ctx, &s, &t, &z, &z).unwrap();
    let expected = 3.0 / ((1.0 + 3.0 / SPEED_OF_LIGHT_AU.powi(2)).sqrt() + 1.0);
    near(&h.hcore, &scale(&s, expected), 1e-10);
}

#[test]
fn malformed_and_singular_matrices_fail_without_budget_leak() {
    let ctx = Ctx::new();
    let mut cases = Vec::new();
    for index in 0..4 {
        let mut mats = fixture();
        mats[index] = Matrix::zeros(2, 1);
        cases.push(mats);
        let mut mats = fixture();
        mats[index].set(0, 0, f64::NAN);
        cases.push(mats);
        let mut mats = fixture();
        mats[index].set(0, 1, 1.0);
        cases.push(mats);
    }
    for index in 0..2 {
        for value in [0.0, -1.0, 1e-12] {
            let mut mats = fixture();
            mats[index] = Matrix::identity(2);
            mats[index].set(0, 0, value);
            cases.push(mats);
        }
    }
    for [s, t, v, w] in cases {
        assert!(decouple(&ctx, &s, &t, &v, &w).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        decouple(
            &ctx,
            &Matrix::square(0),
            &scalar(1.0),
            &scalar(0.0),
            &scalar(0.0)
        )
        .is_err()
    );
    assert!(
        decouple(
            &ctx,
            &Matrix::identity(129),
            &scalar(1.0),
            &scalar(0.0),
            &scalar(0.0)
        )
        .is_err()
    );
}

#[test]
fn dense_ql_spectrum_matches_the_decoupled_problem() {
    let ctx = Ctx::new();
    let n = 17;
    let (mut s, mut t, mut v, mut w) = (
        Matrix::identity(n),
        Matrix::identity(n),
        Matrix::square(n),
        Matrix::square(n),
    );
    for i in 0..n {
        t.set(i, i, 1.0 + i as f64 * 0.2);
        for j in 0..n {
            v.set(i, j, -0.5 / (i + j + 1) as f64);
            w.set(i, j, -1.3 / (i + j + 1) as f64);
        }
        if i + 1 < n {
            s.set(i, i + 1, 0.1);
            s.set(i + 1, i, 0.1);
        }
    }
    let h = decouple(&ctx, &s, &t, &v, &w).unwrap();
    let (_, si) = roots(&ctx, &s).unwrap();
    let (values, _) = eigh(&ctx, &congruence(&si, &h.hcore).unwrap()).unwrap();
    for (value, expected) in values.iter().zip(&h.electronic_energies) {
        assert!((value - expected).abs() < 3e-9);
    }
}

#[test]
fn common_basis_scaling_and_tiny_asymmetry_are_handled_relatively() {
    let ctx = Ctx::new();
    let [s, t, v, w] = fixture();
    let base = decouple(&ctx, &s, &t, &v, &w).unwrap();
    for factor in [1e-20, 1e20] {
        let scaled = decouple(
            &ctx,
            &scale(&s, factor),
            &scale(&t, factor),
            &scale(&v, factor),
            &scale(&w, factor),
        )
        .unwrap();
        near(&scale(&scaled.hcore, 1.0 / factor), &base.hcore, 1e-10);
    }
    let mut bad = scale(&v, 1e-20);
    bad.set(0, 1, 0.0);
    assert!(
        decouple(
            &ctx,
            &scale(&s, 1e-20),
            &scale(&t, 1e-20),
            &bad,
            &scale(&w, 1e-20)
        )
        .is_err()
    );
}

#[test]
fn scratch_admission_failure_releases_the_prior_output_reservation() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let [s, t, v, w] = fixture();
    assert_eq!(
        decouple(&ctx, &s, &t, &v, &w).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let (mol, basis) = molecule_basis(true);
    assert_eq!(
        point_nuclear_integrals(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unresolved_branch_and_inverted_large_component_are_rejected() {
    let ctx = Ctx::new();
    let c2 = SPEED_OF_LIGHT_AU.powi(2);
    // Equal diagonal blocks: gap is only O(c), below the admitted c².
    assert!(
        decouple(
            &ctx,
            &scalar(1.0),
            &scalar(1.0),
            &scalar(-2.0 * c2),
            &scalar(0.0)
        )
        .is_err()
    );
    // Upper branch is overwhelmingly small-component, despite a large gap.
    assert!(
        decouple(
            &ctx,
            &scalar(1.0),
            &scalar(1e-6),
            &scalar(-4.0 * c2),
            &scalar(0.0)
        )
        .is_err()
    );
}

#[test]
fn cancellation_and_memory_are_enforced_and_output_stays_reserved() {
    let [s, t, v, w] = fixture();
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(
        decouple(&ctx, &s, &t, &v, &w).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    let h = decouple(&ctx, &s, &t, &v, &w).unwrap();
    assert!(ctx.memory().used() >= 1 << 20);
    drop(h);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        decouple(&ctx, &s, &t, &v, &w).unwrap_err().code(),
        "CANCELLED"
    );
}

fn molecule_basis(pure: bool) -> (Molecule, BasisSet) {
    let points = [Point::bohr(0.1, -0.2, 0.3), Point::bohr(0.7, 0.4, -0.5)];
    let mol = Molecule::new(
        points
            .iter()
            .map(|&position| Atom { z: 1, position })
            .collect(),
        0,
        1,
    )
    .unwrap();
    let mut shells = Vec::new();
    for (atom, &point) in points.iter().enumerate() {
        for l in 0..=2 {
            let mut shell = Shell::new(l, vec![0.7, 1.9], &[0.8, -0.15], point, atom).unwrap();
            shell.pure = pure;
            shells.push(shell);
        }
    }
    (
        mol,
        BasisSet {
            shells,
            name: "native X2C test".into(),
        },
    )
}

fn coord(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

#[test]
fn centered_s_integrals_have_closed_form() {
    let ctx = Ctx::new();
    let origin = Point::bohr(0.0, 0.0, 0.0);
    let mol = Molecule::new(
        vec![Atom {
            z: 2,
            position: origin,
        }],
        0,
        1,
    )
    .unwrap();
    let alpha = 1.3;
    let basis = BasisSet {
        name: "single Gaussian".into(),
        shells: vec![Shell::new(0, vec![alpha], &[1.0], origin, 0).unwrap()],
    };
    let ints = point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    let v = -4.0 * (2.0 * alpha / std::f64::consts::PI).sqrt();
    near(&ints.overlap, &scalar(1.0), 1e-13);
    near(&ints.kinetic, &scalar(1.5 * alpha), 1e-13);
    near(&ints.potential, &scalar(v), 1e-13);
    near(&ints.momentum_potential, &scalar(2.0 * alpha * v), 1e-12);
}

#[test]
fn momentum_potential_matches_mixed_basis_center_differences() {
    let ctx = Ctx::new();
    let step = 2e-4;
    for pure in [false, true] {
        let (mol, basis) = molecule_basis(pure);
        let nuclei: Vec<_> = mol
            .atoms
            .iter()
            .map(|a| (f64::from(a.z), coord(a.position)))
            .collect();
        for si in &basis.shells[..3] {
            for sj in &basis.shells[3..] {
                let ai = coord(si.center);
                let bj = coord(sj.center);
                let exact = md::momentum_potential_at(&ctx, si, sj, ai, bj, &nuclei).unwrap();
                let mut fd = vec![0.0; exact.len()];
                for axis in 0..3 {
                    for da in [-1.0, 1.0] {
                        for db in [-1.0, 1.0] {
                            let mut a = ai;
                            let mut b = bj;
                            a[axis] += da * step;
                            b[axis] += db * step;
                            let block = md::nuclear_at(si, sj, a, b, &nuclei);
                            for (x, v) in fd.iter_mut().zip(block) {
                                *x += da * db * v / (4.0 * step * step);
                            }
                        }
                    }
                }
                for (a, b) in exact.iter().zip(fd) {
                    assert!(
                        (a - b).abs() < 3e-6,
                        "l={},{} pure={pure}: {a} vs {b}",
                        si.l,
                        sj.l
                    );
                }
            }
        }
    }
}

#[test]
fn momentum_potential_dual_derivative_and_bra_ket_symmetry() {
    let ctx = Ctx::new();
    let (mol, basis) = molecule_basis(true);
    let (si, sj) = (&basis.shells[2], &basis.shells[4]);
    let ai = coord(si.center);
    let bj = coord(sj.center);
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .map(|a| (f64::from(a.z), coord(a.position)))
        .collect();
    let ab = md::momentum_potential_at(&ctx, si, sj, ai, bj, &nuclei).unwrap();
    let ba = md::momentum_potential_at(&ctx, sj, si, bj, ai, &nuclei).unwrap();
    for i in 0..si.size() {
        for j in 0..sj.size() {
            assert!((ab[i * sj.size() + j] - ba[j * si.size() + i]).abs() < 1e-12);
        }
    }
    let mut seed = ai.map(Dual::constant);
    seed[0] = Dual::variable(ai[0]);
    let dual_nuclei: Vec<_> = nuclei
        .iter()
        .map(|(z, p)| (*z, p.map(Dual::constant)))
        .collect();
    let dual = md::momentum_potential_at(&ctx, si, sj, seed, bj.map(Dual::constant), &dual_nuclei)
        .unwrap();
    let mut plus = ai;
    let mut minus = ai;
    plus[0] += 1e-5;
    minus[0] -= 1e-5;
    let plus = md::momentum_potential_at(&ctx, si, sj, plus, bj, &nuclei).unwrap();
    let minus = md::momentum_potential_at(&ctx, si, sj, minus, bj, &nuclei).unwrap();
    for (((d, p), m), v) in dual.iter().zip(plus).zip(minus).zip(ab) {
        assert!((d.value - v).abs() < 1e-13);
        assert!((d.derivative - (p - m) / 2e-5).abs() < 2e-8);
    }
}

#[test]
fn native_molecular_bundle_is_translation_invariant_and_decouples() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom {
                z: 1,
                position: Point::bohr(0.0, 0.0, -0.7),
            },
            Atom {
                z: 1,
                position: Point::bohr(0.0, 0.0, 0.7),
            },
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ints = point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    let h = decouple(
        &ctx,
        &ints.overlap,
        &ints.kinetic,
        &ints.potential,
        &ints.momentum_potential,
    )
    .unwrap();
    assert!(h.hcore.all_finite());
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        atom.position.x += 2.0;
        atom.position.y -= 1.0;
        atom.position.z += 0.5;
    }
    let basis = BasisSet::build("STO-3G", &moved).unwrap();
    let moved = point_nuclear_integrals(&ctx, &moved, &basis).unwrap();
    near(&ints.momentum_potential, &moved.momentum_potential, 1e-12);
}

#[test]
fn integral_validation_cancellation_and_budget_fail_cleanly() {
    let (mol, basis) = molecule_basis(false);
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(
        point_nuclear_integrals(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new();
    for kind in 0..7 {
        let mut bad = basis.clone();
        match kind {
            0 => bad.shells[0].l = u32::MAX,
            1 => bad.shells[0].coefficients.clear(),
            2 => bad.shells[0].exponents[0] = f64::NAN,
            3 => bad.shells[0].exponents[0] = 1e-20,
            4 => bad.shells[0].coefficients[0] = f64::INFINITY,
            5 => bad.shells[0].atom = usize::MAX,
            _ => bad.shells[0].center.x += 1.0,
        }
        assert!(point_nuclear_integrals(&ctx, &mol, &bad).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        point_nuclear_integrals(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn thread_counts_preserve_transformation_bits() {
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let [s, t, v, w] = fixture();
                let h = decouple(&ctx, &s, &t, &v, &w).unwrap();
                [&h.hcore, &h.decoupling, &h.renormalization]
                    .into_iter()
                    .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(evaluate(1), evaluate(2));
    assert_eq!(evaluate(1), evaluate(8));
}
