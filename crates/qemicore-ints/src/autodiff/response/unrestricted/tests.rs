use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening};
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Point};

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.6, 0.4, -0.1)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap()
}
fn moved(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], t: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    for (a, d) in m.atoms.iter_mut().zip(d) {
        a.position = Point::bohr(
            a.position.x + t * d[0],
            a.position.y + t * d[1],
            a.position.z + t * d[2],
        );
    }
    let mut b = basis.clone();
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tol, "{a} vs {b}, gate {tol}");
    }
}
fn values(ctx: &Ctx, m: &Molecule, b: &BasisSet, p: [&Matrix<f64>; 2]) -> [Matrix<f64>; 4] {
    hybrid_values(ctx, m, b, p, 1.0)
}

fn hybrid_values(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    p: [&Matrix<f64>; 2],
    exact_exchange: f64,
) -> [Matrix<f64>; 4] {
    let one = |o| {
        MdEngine
            .one_electron(ctx, m, b, o, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(ctx, b, Screening { threshold: 0. }, Derivative::Value)
            .unwrap(),
    );
    let (ja, ka) = eri.build_jk(ctx, p[0]).unwrap();
    let (jb, kb) = eri.build_jk(ctx, p[1]).unwrap();
    let j = ja.axpy(1., &jb).unwrap();
    let fa = h.axpy(1., &j).unwrap().axpy(-exact_exchange, &ka).unwrap();
    let fb = h.axpy(1., &j).unwrap().axpy(-exact_exchange, &kb).unwrap();
    [s, h, fa, fb]
}

#[test]
fn hybrid_fraction_values_and_derivatives_match_two_independent_steps() {
    // Gates declared before the first hybrid comparison: values 3e-11,
    // directional derivatives 2e-7 at BOTH 1e-5 and 5e-6 Bohr.
    let ctx = Ctx::new();
    let mol = molecule();
    let d = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
    for pure in [false, true] {
        let basis = BasisSet {
            name: "hybrid explicit derivative".into(),
            shells: [0, 1, 2]
                .map(|l| {
                    let atom = usize::from(l == 1);
                    let mut shell = Shell::new(
                        l,
                        vec![0.8, 0.3],
                        &[0.6, 0.4],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    shell.pure = pure;
                    shell
                })
                .to_vec(),
        };
        let n = basis.n_functions();
        let mut pa = Matrix::identity(n);
        let mut pb = Matrix::zeros(n, n);
        pa.set(0, 1, 0.2);
        pa.set(1, 0, 0.2);
        pb.set(0, 0, 0.3);
        pb.set(1, 2, -0.15);
        pb.set(2, 1, -0.15);
        for fraction in [0.0, 0.23, 1.0] {
            let result = assemble_hybrid(&ctx, &mol, &basis, [&pa, &pb], &d, fraction).unwrap();
            assert_eq!(result.exact_exchange.to_bits(), fraction.to_bits());
            let base = hybrid_values(&ctx, &mol, &basis, [&pa, &pb], fraction);
            for spin in 0..2 {
                near(&result.fock[spin], &base[spin + 2], 3e-11);
            }
            for h in [1e-5, 5e-6] {
                let (mp, bp) = moved(&mol, &basis, &d, h);
                let (mm, bm) = moved(&mol, &basis, &d, -h);
                let plus = hybrid_values(&ctx, &mp, &bp, [&pa, &pb], fraction);
                let minus = hybrid_values(&ctx, &mm, &bm, [&pa, &pb], fraction);
                for spin in 0..2 {
                    let fd = Matrix::from_col_major(
                        n,
                        n,
                        plus[spin + 2]
                            .as_slice()
                            .iter()
                            .zip(minus[spin + 2].as_slice())
                            .map(|(a, b)| (a - b) / (2.0 * h))
                            .collect(),
                    )
                    .unwrap();
                    near(&result.fock_derivative[spin], &fd, 2e-7);
                }
            }
        }
    }
}

#[test]
fn hybrid_limits_linearity_spin_covariance_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let pa = Matrix::identity(basis.n_functions());
    let pb = pa.axpy(-0.7, &pa).unwrap();
    let d = [[0.1, -0.2, 0.3], [0.2, 0.1, -0.3]];
    let old = assemble(&ctx, &mol, &basis, [&pa, &pb], &d).unwrap();
    let full = assemble_hybrid(&ctx, &mol, &basis, [&pa, &pb], &d, 1.0).unwrap();
    assert_eq!(bits(&old), bits(&full));
    let pure = assemble_hybrid(&ctx, &mol, &basis, [&pa, &pb], &d, 0.0).unwrap();
    assert_eq!(pure.fock[0].as_slice(), pure.fock[1].as_slice());
    assert_eq!(
        pure.fock_derivative[0].as_slice(),
        pure.fock_derivative[1].as_slice()
    );
    let hybrid = assemble_hybrid(&ctx, &mol, &basis, [&pa, &pb], &d, 0.23).unwrap();
    for spin in 0..2 {
        for (got, lo, hi) in [
            (&hybrid.fock[spin], &pure.fock[spin], &full.fock[spin]),
            (
                &hybrid.fock_derivative[spin],
                &pure.fock_derivative[spin],
                &full.fock_derivative[spin],
            ),
        ] {
            let expected = lo.axpy(0.23, &hi.axpy(-1.0, lo).unwrap()).unwrap();
            near(got, &expected, 3e-12);
        }
    }
    let swapped = assemble_hybrid(&ctx, &mol, &basis, [&pb, &pa], &d, 0.23).unwrap();
    for spin in 0..2 {
        near(
            &hybrid.fock_derivative[spin],
            &swapped.fock_derivative[1 - spin],
            2e-13,
        );
    }
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| assemble_hybrid(&ctx, &mol, &basis, [&pa, &pb], &d, 0.23).unwrap());
        assert_eq!(bits(&got), bits(&hybrid));
    }
}

#[test]
fn hybrid_fraction_validation_and_admission_do_not_leak() {
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(basis.n_functions());
    let direction = [[0.0; 3]; 2];
    let ctx = Ctx::new();
    for fraction in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        assert_eq!(
            assemble_hybrid(&ctx, &mol, &basis, [&p; 2], &direction, fraction)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let peak = OUTPUT_BYTES + WORKSPACE_BYTES;
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        assemble_hybrid(&short, &mol, &basis, [&p; 2], &direction, 0.25)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(peak);
    let got = assemble_hybrid(&exact, &mol, &basis, [&p; 2], &direction, 0.25).unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    drop(got);
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        assemble_hybrid(&exact, &mol, &basis, [&p; 2], &direction, f64::NAN)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
fn bits(t: &Terms<'_>) -> Vec<u64> {
    [
        &t.overlap,
        &t.core,
        &t.fock[0],
        &t.fock[1],
        &t.overlap_derivative,
        &t.core_derivative,
        &t.fock_derivative[0],
        &t.fock_derivative[1],
    ]
    .into_iter()
    .flat_map(Matrix::as_slice)
    .map(|x| x.to_bits())
    .chain([t.nuclear.value.to_bits(), t.nuclear.derivative.to_bits()])
    .collect()
}

#[test]
fn contracted_cartesian_and_pure_spd_spin_terms_match_native_values_and_two_steps() {
    let ctx = Ctx::new();
    let mol = molecule();
    let d = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
    for pure in [false, true] {
        let basis = BasisSet {
            name: "UHF explicit derivative proof".into(),
            shells: [0, 1, 2]
                .map(|l| {
                    let atom = usize::from(l == 1);
                    let mut s = Shell::new(
                        l,
                        vec![0.8, 0.3],
                        &[0.6, 0.4],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    s.pure = pure;
                    s
                })
                .to_vec(),
        };
        let n = basis.n_functions();
        let mut pa = Matrix::identity(n);
        let mut pb = Matrix::zeros(n, n);
        pa.set(0, 1, 0.2);
        pa.set(1, 0, 0.2);
        pb.set(0, 0, 0.3);
        pb.set(1, 2, -0.15);
        pb.set(2, 1, -0.15);
        let t = assemble(&ctx, &mol, &basis, [&pa, &pb], &d).unwrap();
        let base = values(&ctx, &mol, &basis, [&pa, &pb]);
        for (got, want) in [&t.overlap, &t.core, &t.fock[0], &t.fock[1]]
            .into_iter()
            .zip(&base)
        {
            near(got, want, 3e-11);
        }
        // Fixed before comparisons: 2e-7 absolute at 1e-5 and 5e-6 Bohr.
        for step in [1e-5, 5e-6] {
            let (mp, bp) = moved(&mol, &basis, &d, step);
            let (mm, bm) = moved(&mol, &basis, &d, -step);
            let plus = values(&ctx, &mp, &bp, [&pa, &pb]);
            let minus = values(&ctx, &mm, &bm, [&pa, &pb]);
            for (k, got) in [
                &t.overlap_derivative,
                &t.core_derivative,
                &t.fock_derivative[0],
                &t.fock_derivative[1],
            ]
            .into_iter()
            .enumerate()
            {
                let diff = plus[k].axpy(-1., &minus[k]).unwrap();
                let fd = Matrix::from_col_major(
                    n,
                    n,
                    diff.as_slice().iter().map(|v| v / (2. * step)).collect(),
                )
                .unwrap();
                near(got, &fd, 2e-7);
            }
            let fd =
                (mp.nuclear_repulsion().unwrap() - mm.nuclear_repulsion().unwrap()) / (2. * step);
            assert!((t.nuclear.derivative - fd).abs() < 2e-7);
        }
    }
}

#[test]
fn closed_shell_reduction_spin_exchange_translation_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let n = b.n_functions();
    let p = Matrix::identity(n);
    let zero = Matrix::zeros(n, n);
    let d = [[0.1, 0.2, -0.1], [-0.3, 0.1, 0.2]];
    let total = p.axpy(1., &p).unwrap();
    let rhf = super::super::assemble(&ctx, &mol, &b, &total, &d).unwrap();
    let uhf = assemble(&ctx, &mol, &b, [&p, &p], &d).unwrap();
    for spin in 0..2 {
        assert_eq!(uhf.fock[spin].as_slice(), rhf.fock.as_slice());
        assert_eq!(
            uhf.fock_derivative[spin].as_slice(),
            rhf.fock_derivative.as_slice()
        );
    }
    let base = assemble(&ctx, &mol, &b, [&p, &zero], &d).unwrap();
    let swapped = assemble(&ctx, &mol, &b, [&zero, &p], &d).unwrap();
    for spin in 0..2 {
        near(
            &base.fock_derivative[spin],
            &swapped.fock_derivative[1 - spin],
            1e-14,
        );
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let current = pool.install(|| assemble(&ctx, &mol, &b, [&p, &zero], &d).unwrap());
        assert_eq!(bits(&current), bits(&base));
    }
    let translated = assemble(&ctx, &mol, &b, [&p, &zero], &[[0.2, -0.1, 0.3]; 2]).unwrap();
    for m in [
        &translated.overlap_derivative,
        &translated.core_derivative,
        &translated.fock_derivative[0],
        &translated.fock_derivative[1],
    ] {
        assert!(m.as_slice().iter().all(|v| v.abs() < 2e-12));
    }
}

#[test]
fn both_densities_seeds_domain_and_live_memory_are_checked() {
    let mol = molecule();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(b.n_functions());
    let d = [[0.; 3]; 2];
    let peak = OUTPUT_BYTES + WORKSPACE_BYTES;
    let low = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        assemble(&low, &mol, &b, [&p; 2], &d).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak);
    let result = assemble(&ctx, &mol, &b, [&p; 2], &d).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert_eq!(
        assemble(&ctx, &mol, &b, [&p; 2], &d).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let mut asymmetric = p.clone();
    asymmetric.set(0, 1, 0.1);
    let mut nonfinite = p.clone();
    nonfinite.set(0, 0, f64::INFINITY);
    for bad in [asymmetric, nonfinite, Matrix::zeros(1, 1)] {
        for spin in 0..2 {
            let mut densities = [&p; 2];
            densities[spin] = &bad;
            assert!(assemble(&ctx, &mol, &b, densities, &d).is_err());
        }
    }
    for bad in [vec![], vec![[f64::NAN; 3]; 2]] {
        assert!(assemble(&ctx, &mol, &b, [&p; 2], &bad).is_err());
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        assemble(&ctx, &mol, &b, [&p; 2], &d).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
