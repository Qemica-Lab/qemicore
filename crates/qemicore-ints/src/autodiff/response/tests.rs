use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening};
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Point};

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.2, 0.4, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap()
}
fn moved(mol: &Molecule, basis: &BasisSet, direction: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, d) in mol.atoms.iter_mut().zip(direction) {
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
fn values(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, p: &Matrix<f64>) -> [Matrix<f64>; 3] {
    let one = |op| {
        MdEngine
            .one_electron(ctx, mol, basis, op, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(ctx, basis, Screening { threshold: 0. }, Derivative::Value)
            .unwrap(),
    );
    let f = h.axpy(1., &eri.build_g(ctx, p).unwrap()).unwrap();
    [s, h, f]
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tol, "{a} != {b}, tolerance {tol}");
    }
}

#[test]
fn explicit_spd_terms_match_native_values_and_fixed_density_differences() {
    let ctx = Ctx::new();
    let mol = molecule();
    let direction = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
    for pure in [false, true] {
        let basis = BasisSet {
            name: "response proof".into(),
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
        let mut p = Matrix::identity(n);
        p.set(0, 1, 0.2);
        p.set(1, 0, 0.2);
        let terms = assemble(&ctx, &mol, &basis, &p, &direction).unwrap();
        let base = values(&ctx, &mol, &basis, &p);
        for (got, want) in [&terms.overlap, &terms.core, &terms.fock].iter().zip(&base) {
            near(got, want, 2e-11);
        }
        // Predeclared derivative gate: 2e-7 absolute, at two steps.
        for step in [1e-5, 5e-6] {
            let (mp, bp) = moved(&mol, &basis, &direction, step);
            let (mm, bm) = moved(&mol, &basis, &direction, -step);
            let plus = values(&ctx, &mp, &bp, &p);
            let minus = values(&ctx, &mm, &bm, &p);
            for (k, got) in [
                &terms.overlap_derivative,
                &terms.core_derivative,
                &terms.fock_derivative,
            ]
            .iter()
            .enumerate()
            {
                let fd = plus[k].axpy(-1., &minus[k]).unwrap();
                let fd = Matrix::from_col_major(
                    n,
                    n,
                    fd.as_slice().iter().map(|v| v / (2. * step)).collect(),
                )
                .unwrap();
                near(got, &fd, 2e-7);
            }
            let fd =
                (mp.nuclear_repulsion().unwrap() - mm.nuclear_repulsion().unwrap()) / (2. * step);
            assert!((terms.nuclear.derivative - fd).abs() < 2e-7);
        }
    }
}

#[test]
fn translations_zero_seeds_threads_and_output_memory_are_explicit() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(basis.n_functions());
    let translated = assemble(&ctx, &mol, &basis, &p, &[[0.2, -0.3, 0.4]; 2]).unwrap();
    for m in [
        &translated.overlap_derivative,
        &translated.core_derivative,
        &translated.fock_derivative,
    ] {
        assert!(m.as_slice().iter().all(|v| v.abs() < 1e-12));
    }
    assert!(translated.nuclear.derivative.abs() < 1e-14);
    drop(translated);
    assert_eq!(ctx.memory().used(), 0);
    let direction = [[0.1, 0.2, -0.1], [-0.3, 0.1, 0.2]];
    let bits = |t: &Terms<'_>| {
        [
            &t.overlap,
            &t.core,
            &t.fock,
            &t.overlap_derivative,
            &t.core_derivative,
            &t.fock_derivative,
        ]
        .into_iter()
        .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
        .collect::<Vec<_>>()
    };
    let expected = assemble(&ctx, &mol, &basis, &p, &direction).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| assemble(&ctx, &mol, &basis, &p, &direction).unwrap());
        assert_eq!(bits(&got), bits(&expected));
    }
    let zero = assemble(&ctx, &mol, &basis, &p, &[[0.; 3]; 2]).unwrap();
    assert!(zero.fock_derivative.as_slice().iter().all(|x| *x == 0.));
}

#[test]
fn malformed_seeds_density_and_resource_refusals_release_memory() {
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(basis.n_functions());
    let direction = [[0.; 3]; 2];
    let short = Ctx::new().with_memory_limit(OUTPUT_BYTES + WORKSPACE_BYTES - 1);
    assert_eq!(
        assemble(&short, &mol, &basis, &p, &direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    assert!(assemble(&ctx, &mol, &basis, &p, &[]).is_err());
    assert!(assemble(&ctx, &mol, &basis, &p, &[[f64::NAN; 3]; 2]).is_err());
    let mut bad = p.clone();
    bad.set(0, 1, 0.1);
    assert!(assemble(&ctx, &mol, &basis, &bad, &direction).is_err());
    bad.set(0, 0, f64::INFINITY);
    assert!(assemble(&ctx, &mol, &basis, &bad, &direction).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        assemble(&ctx, &mol, &basis, &p, &direction)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
