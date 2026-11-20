use super::*;
use crate::rohf::Convention;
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
    for convention in [Convention::Roothaan, Convention::Davidson] {
        check_gradient_convention(mol, convention);
    }
}

fn check_gradient_convention(mol: &Molecule, convention: Convention) {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let reference = Reference::new(&ctx, mol, &basis, convention).unwrap();
    let hessian = reference.hessian().unwrap();
    assert!(hessian.asymmetry < 2e-8, "asymmetry {}", hessian.asymmetry);
    assert!(
        hessian.translational_residual < 2e-8,
        "translation {}",
        hessian.translational_residual
    );
    assert_eq!(hessian.iterations.len(), 3 * mol.len());
    assert!(hessian.residuals.iter().all(|v| v.is_finite() && *v < 1e-8));
    let g = independent_gradient(&ctx, mol, &basis, &reference).unwrap();
    // Gates fixed before comparison: first derivatives 2e-8 Ha/Bohr, every
    // Cartesian Hessian entry 2e-6 Ha/Bohr² at BOTH 2e-4 and 1e-4 Bohr steps.
    // These references use analytic gradient blocks, not the hyper-dual kernel.
    for a in 0..3 * mol.len() {
        assert!((hessian.gradient[a / 3][a % 3] - g[a / 3][a % 3]).abs() < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(mol, &basis, &seed(mol.len(), a), step);
            let (mm, bm) = displaced(mol, &basis, &seed(mol.len(), a), -step);
            let plus = Reference::new(&ctx, &mp, &bp, convention).unwrap();
            let minus = Reference::new(&ctx, &mm, &bm, convention).unwrap();
            let gp = independent_gradient(&ctx, &mp, &bp, &plus).unwrap();
            let gm = independent_gradient(&ctx, &mm, &bm, &minus).unwrap();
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
            name: "ROHF Hessian d-shell check".into(),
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
        let reference = new_reference(&ctx, &mol, &basis).unwrap();
        let hessian = reference.hessian().unwrap();
        assert!(hessian.asymmetry < 2e-8 && hessian.translational_residual < 2e-8);
        for step in [2e-4, 1e-4] {
            let (mp, bp) = displaced(&mol, &basis, &direction, step);
            let (mm, bm) = displaced(&mol, &basis, &direction, -step);
            let plus = new_reference(&ctx, &mp, &bp).unwrap();
            let minus = new_reference(&ctx, &mm, &bm).unwrap();
            let gp = independent_gradient(&ctx, &mp, &bp, &plus).unwrap();
            let gm = independent_gradient(&ctx, &mm, &bm, &minus).unwrap();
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
    let uhf = new_reference(&ctx, &mol, &basis).unwrap();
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
        let reference = new_reference(&ctx, &mol, &basis).unwrap();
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
    let mut reference = new_reference(&ctx, &mol, &basis).unwrap();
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
    // Shared internal virtual rotation leaves the two spin densities unchanged.
    // Convention-dependent energy labels are deliberately not rotated.
    let (sin, cos) = 0.41_f64.sin_cos();
    let mut q = Matrix::identity(basis.n_functions());
    for (i, j, v) in [(2, 2, cos), (3, 3, cos), (3, 2, sin), (2, 3, -sin)] {
        q.set(i, j, v);
    }
    reference.state.coefficients = reference.state.coefficients.matmul(&q).unwrap();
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
        let r = new_reference(&ctx, &mol, &basis).unwrap();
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
        Some("analytic-rohf-hessian-response"),
        Some("analytic-rohf-hessian-integrals"),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            target,
            scf: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let r = new_reference(&ctx, &mol, &basis).unwrap();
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
fn full_shared_multiplier_derivative_matches_independent_polynomial_at_two_steps() {
    let n = 4;
    let mut c = Matrix::identity(n);
    let mut dc = Matrix::square(n);
    let mut f = [Matrix::square(n), Matrix::square(n)];
    let mut df = [Matrix::square(n), Matrix::square(n)];
    for i in 0..n {
        for j in 0..n {
            c.set(i, j, c.get(i, j) + 0.02 * (1 + i + 2 * j) as f64);
            dc.set(i, j, 0.03 * (1 + i + 2 * j) as f64);
            for spin in 0..2 {
                f[spin].set(i, j, -0.3 + 0.1 * (spin + i + j) as f64);
                df[spin].set(i, j, 0.02 * (1 + spin + i + j) as f64);
            }
        }
    }
    let occ = qemicore_mol::Occupation { alpha: 3, beta: 2 };
    let fmo = f
        .each_ref()
        .map(|f| c.transpose().matmul(f).unwrap().matmul(&c).unwrap());
    let dfmo = [0, 1].map(|spin| {
        dc.transpose()
            .matmul(&f[spin])
            .unwrap()
            .matmul(&c)
            .unwrap()
            .axpy(
                1.,
                &c.transpose().matmul(&df[spin]).unwrap().matmul(&c).unwrap(),
            )
            .unwrap()
            .axpy(
                1.,
                &c.transpose().matmul(&f[spin]).unwrap().matmul(&dc).unwrap(),
            )
            .unwrap()
    });
    let m = mo_multiplier(&fmo, occ).unwrap();
    let dm = mo_multiplier(&dfmo, occ).unwrap();
    assert!(m.get(1, 2).abs() > 1e-2);
    let got = weighted_derivative(&c, &dc, &m, &dm).unwrap();
    // Independent direct AO expression:
    // W = sym(sum_s C C^T F_s P_s), P_s = C n_s C^T.
    // No production occupation-multiplier helper enters this polynomial oracle.
    let at = |h| {
        let c = c.axpy(h, &dc).unwrap();
        let mut out = Matrix::square(n);
        for (spin, count) in [occ.alpha, occ.beta].into_iter().enumerate() {
            let f = f[spin].axpy(h, &df[spin]).unwrap();
            for a in 0..n {
                for b in 0..n {
                    let mut value = 0.;
                    for i in 0..n {
                        for j in 0..count {
                            for mu in 0..n {
                                for nu in 0..n {
                                    value += 0.5
                                        * (c.get(a, i) * c.get(b, j) + c.get(b, i) * c.get(a, j))
                                        * c.get(mu, i)
                                        * f.get(mu, nu)
                                        * c.get(nu, j);
                                }
                            }
                        }
                    }
                    out.set(a, b, out.get(a, b) + value);
                }
            }
        }
        out
    };
    let coefficients = multiplier_polynomial(&c, &dc, &f, &df, occ);
    near(&got, &coefficients[1], 2e-12);
    let slope = |step| crate::soscf::scaled(&at(step).axpy(-1., &at(-step)).unwrap(), 0.5 / step);
    for step in [2e-4, 1e-4] {
        let fd = slope(step);
        // W(h) has degree five. Its raw centered slope contains c3*h²+c5*h⁴;
        // this oracle error exceeded the original 2e-8 gate at the larger step.
        // Check that exact truncation independently, then cancel its h² term.
        let expected = coefficients[1]
            .axpy(step * step, &coefficients[3])
            .unwrap()
            .axpy(step.powi(4), &coefficients[5])
            .unwrap();
        near(&fd, &expected, 2e-11);
        let richardson =
            crate::soscf::scaled(&slope(step * 0.5).axpy(-0.25, &fd).unwrap(), 4. / 3.);
        near(&got, &richardson, 2e-8);
    }
}

// Independent coefficients of the same direct AO polynomial. Convolve its five
// scalar linear factors explicitly; neither MO transforms nor the production
// multiplier/product-rule routines are used by this oracle.
fn multiplier_polynomial(
    c: &Matrix<f64>,
    dc: &Matrix<f64>,
    f: &[Matrix<f64>; 2],
    df: &[Matrix<f64>; 2],
    occ: qemicore_mol::Occupation,
) -> [Matrix<f64>; 6] {
    let n = c.rows();
    let mut out: [Matrix<f64>; 6] = std::array::from_fn(|_| Matrix::square(n));
    for a in 0..n {
        for b in 0..n {
            for (spin, count) in [occ.alpha, occ.beta].into_iter().enumerate() {
                for i in 0..n {
                    for j in 0..count {
                        for mu in 0..n {
                            for nu in 0..n {
                                for (x, y) in [(a, b), (b, a)] {
                                    let factors = [
                                        [c.get(x, i), dc.get(x, i)],
                                        [c.get(y, j), dc.get(y, j)],
                                        [c.get(mu, i), dc.get(mu, i)],
                                        [f[spin].get(mu, nu), df[spin].get(mu, nu)],
                                        [c.get(nu, j), dc.get(nu, j)],
                                    ];
                                    let mut polynomial = [0.; 6];
                                    polynomial[0] = 1.;
                                    for (factor, [value, derivative]) in
                                        factors.into_iter().enumerate()
                                    {
                                        let mut next = [0.; 6];
                                        for (degree, coefficient) in
                                            polynomial.iter().take(factor + 1).enumerate()
                                        {
                                            next[degree] += value * coefficient;
                                            next[degree + 1] += derivative * coefficient;
                                        }
                                        polynomial = next;
                                    }
                                    for (matrix, coefficient) in out.iter_mut().zip(polynomial) {
                                        matrix.set(a, b, matrix.get(a, b) + 0.5 * coefficient);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

// The derivative-integral engine is separate from the dual/hyper-dual value
// kernels used by the implementation. Only the stationary AO multiplier is
// shared; an independent polynomial test above checks its full derivative.
fn independent_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    r: &Reference<'_>,
) -> qemicore_common::Result<Vec<[f64; 3]>> {
    use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_unrestricted};
    let state = r.state();
    let total = state.density_alpha.axpy(1., &state.density_beta)?;
    let t = one_electron(ctx, mol, basis, OneElectron::Kinetic, &total)?;
    let v = one_electron(ctx, mol, basis, OneElectron::NuclearAttraction, &total)?;
    let s = one_electron(ctx, mol, basis, OneElectron::Overlap, r.weighted_density())?;
    let g = two_electron_unrestricted(ctx, basis, &state.density_alpha, &state.density_beta)?;
    let nuclear = mol.nuclear_repulsion_gradient()?;
    Ok((0..mol.len())
        .map(|atom| {
            [0, 1, 2].map(|axis| {
                t[atom][axis] + v[atom][axis] - s[atom][axis] + g[atom][axis] + nuclear[atom][axis]
            })
        })
        .collect())
}

fn new_reference<'a>(
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
) -> qemicore_common::Result<Reference<'a>> {
    Reference::new(ctx, mol, basis, Convention::Roothaan)
}
