use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};

#[test]
fn block_uhf_hessian_matches_the_per_coordinate_path_for_a_radical() {
    let ctx = Ctx::new();
    // OH radical, slightly off-axis so no symmetry ties the right-hand sides.
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let old = reference.hessian().unwrap();
    let new = reference.hessian_block(&BlockSettings::default()).unwrap();
    let difference = max_difference(&old.matrix, &new.hessian.matrix);
    eprintln!(
        "OH STO-3G UHF: |ΔH| {difference:.2e}; CG iterations {} vs block products {} (rounds {}, \
         builds {}); linear consistency {:.2e}",
        old.iterations.iter().sum::<usize>(),
        new.report.products,
        new.report.rounds,
        new.report.fock_builds,
        new.report.linear_consistency
    );
    assert!(difference < 1e-7, "{difference}");
    assert!(new.report.linear_consistency < 1e-9);
    assert!(new.hessian.asymmetry < 2e-8);
    for (g, h) in old.gradient.iter().zip(&new.hessian.gradient) {
        for k in 0..3 {
            assert!((g[k] - h[k]).abs() < 1e-12);
        }
    }
}

#[test]
#[ignore = "timing benchmark; run explicitly in release"]
fn benchmark_uhf_block_against_per_coordinate() {
    let ctx = Ctx::new();
    let radicals = [
        (
            "OH",
            vec![("O", [0.05, -0.02, 0.0]), ("H", [0.1, 0.03, 1.84])],
        ),
        (
            "NH2",
            vec![
                ("N", [0.0, 0.0, 0.27]),
                ("H", [0.0, 1.55, -0.83]),
                ("H", [0.05, -1.52, -0.86]),
            ],
        ),
    ];
    for (name, atoms) in radicals {
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(s, r)| Atom::new(s, Point::bohr(r[0], r[1], r[2])).unwrap())
                .collect(),
            0,
            2,
        )
        .unwrap();
        for basis_name in ["STO-3G", "6-31G"] {
            let basis = BasisSet::build(basis_name, &mol).unwrap();
            let reference = Reference::new(&ctx, &mol, &basis).unwrap();
            let start = std::time::Instant::now();
            let old = reference.hessian().unwrap();
            let old_total = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let new = reference.hessian_block(&BlockSettings::default()).unwrap();
            let new_total = start.elapsed().as_secs_f64();
            let builds_old = old.iterations.iter().sum::<usize>() + 2 * 3 * mol.len();
            eprintln!(
                "BENCH UHF {name}/{basis_name} nbf {}: |dH| {:.1e} builds {builds_old} -> {} \
                 (products {} rounds {}) block solve {:.3}s total {old_total:.2}s -> \
                 {new_total:.2}s",
                basis.n_functions(),
                max_difference(&old.matrix, &new.hessian.matrix),
                new.report.fock_builds,
                new.report.products,
                new.report.rounds,
                new.report.solve_seconds,
            );
        }
    }
}

#[test]
fn loose_uhf_solve_keeps_the_affine_identity_and_error_estimate() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("3-21G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let tight = reference
        .hessian_block(&BlockSettings {
            tolerance: 1e-11,
            ..BlockSettings::default()
        })
        .unwrap();
    let loose = reference
        .hessian_block(&BlockSettings {
            tolerance: 1e-3,
            ..BlockSettings::default()
        })
        .unwrap();
    let error = max_difference(&loose.hessian.matrix, &tight.hessian.matrix);
    let corrected = max_difference(
        &loose
            .hessian
            .matrix
            .axpy(-1., &loose.error.first_order)
            .unwrap(),
        &tight.hessian.matrix,
    );
    eprintln!(
        "UHF 3-21G tol 1e-3: |H−H*| {error:.2e}, after estimate {corrected:.2e}, linear \
         consistency {:.1e}",
        loose.report.linear_consistency
    );
    assert!(loose.report.linear_consistency < 1e-9);
    assert!(corrected <= 0.5 * error + 1e-12);
}
