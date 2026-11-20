use super::*;
use crate::{
    functional::{Functional, pbe::Pbe},
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};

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

/// OH radical: the smallest open-shell neutral in the proof domain.
fn hydroxyl() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.05, -0.02, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.1, 0.03, 1.84)).unwrap(),
        ],
        0,
        2,
    )
    .unwrap()
}

fn compare(mol: &Molecule, spin: Spin, functional: Box<dyn Functional>, label: &str) {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let reference =
        Reference::new_second_order(&ctx, mol, &basis, functional, grid(&ctx, mol), spin).unwrap();
    let old = reference.hessian().unwrap();
    let new = reference
        .hessian_block(&BlockSettings {
            retain_densities: true,
            ..BlockSettings::default()
        })
        .unwrap();
    let difference = max_difference(&old.matrix, &new.hessian.matrix);
    // Atomic polar tensors from the retained KS densities, no further solve.
    let channels = reference.state().channels();
    let total = channels[0].density.axpy(1., &channels[1].density).unwrap();
    let apt = qemicore_scf::cphf::directional::molecular::apt::from_nuclear_densities(
        &ctx,
        mol,
        &basis,
        &total,
        &new.densities,
    )
    .unwrap();
    assert!(
        apt.sum_rule < 1e-6,
        "{label}: APT sum rule {}",
        apt.sum_rule
    );
    eprintln!(
        "{label}: |ΔH| {difference:.2e}; GMRES iterations {} vs block products {} \
         (rounds {}, builds {}); linear consistency {:.2e}",
        old.iterations.iter().sum::<usize>(),
        new.report.products,
        new.report.rounds,
        new.report.fock_builds,
        new.report.linear_consistency
    );
    assert!(difference < 1e-7, "{label}: {difference}");
    assert!(new.report.linear_consistency < 1e-8, "{label}");
    assert!(new.hessian.translational_residual < 1e-5);
    for (g, h) in old.gradient.iter().zip(&new.hessian.gradient) {
        for k in 0..3 {
            assert!((g[k] - h[k]).abs() < 1e-12);
        }
    }
}

#[test]
fn block_rks_gga_hessian_matches_the_gmres_path() {
    compare(
        &water(),
        Spin::Restricted,
        Box::new(Pbe),
        "water STO-3G PBE RKS",
    );
}

#[test]
fn block_uks_and_uhf_hessians_match_the_gmres_path() {
    compare(
        &hydroxyl(),
        Spin::Unrestricted,
        Box::new(Pbe),
        "OH STO-3G PBE UKS",
    );
}

#[test]
#[ignore = "timing benchmark; run explicitly in release"]
fn benchmark_rks_block_against_gmres() {
    let ctx = Ctx::new();
    let molecules = [
        ("H2O", water()),
        (
            "NH3",
            Molecule::new(
                vec![
                    Atom::new("N", Point::bohr(0.0, 0.0, 0.13)).unwrap(),
                    Atom::new("H", Point::bohr(0.0, 1.77, -0.58)).unwrap(),
                    Atom::new("H", Point::bohr(1.53, -0.89, -0.60)).unwrap(),
                    Atom::new("H", Point::bohr(-1.55, -0.88, -0.57)).unwrap(),
                ],
                0,
                1,
            )
            .unwrap(),
        ),
        (
            "H2CO",
            Molecule::new(
                vec![
                    Atom::new("C", Point::bohr(0.0, 0.0, -1.01)).unwrap(),
                    Atom::new("O", Point::bohr(0.02, 0.0, 1.27)).unwrap(),
                    Atom::new("H", Point::bohr(0.0, 1.78, -2.11)).unwrap(),
                    Atom::new("H", Point::bohr(0.03, -1.75, -2.12)).unwrap(),
                ],
                0,
                1,
            )
            .unwrap(),
        ),
    ];
    for (name, mol) in molecules {
        for basis_name in ["STO-3G", "6-31G"] {
            let basis = BasisSet::build(basis_name, &mol).unwrap();
            let reference = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                Box::new(Pbe),
                grid(&ctx, &mol),
                Spin::Restricted,
            )
            .unwrap();
            let start = std::time::Instant::now();
            let mut iterations = 0;
            for a in 0..3 * mol.len() {
                iterations += reference
                    .directional(&seed(mol.len(), a))
                    .unwrap()
                    .relaxed
                    .iterations;
            }
            let old_response = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let old = reference.hessian().unwrap();
            let old_total = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let (new, mixed) = reference
                .hessian_block_with(&BlockSettings::default(), None)
                .unwrap();
            let new_total = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let _ = reference
                .hessian_block_with(&BlockSettings::default(), Some(&mixed))
                .unwrap();
            let new_response = start.elapsed().as_secs_f64();
            // GMRES: Arnoldi products + one true-residual product per restart
            // cycle + the zero-image check + transport and finishing builds.
            let builds_old = iterations + 4 * 3 * mol.len();
            eprintln!(
                "BENCH RKS-PBE {name}/{basis_name} nbf {}: |dH| {:.1e} builds ~{builds_old} -> {} \
                 (products {} rounds {}) response {old_response:.3}s -> {new_response:.3}s \
                 total {old_total:.2}s -> {new_total:.2}s",
                basis.n_functions(),
                max_difference(&old.matrix, &new.hessian.matrix),
                new.report.fock_builds,
                new.report.products,
                new.report.rounds,
            );
        }
    }
}

#[test]
fn loose_rks_solve_keeps_the_affine_identity_and_error_estimate() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("3-21G", &mol).unwrap();
    let reference = Reference::new_second_order(
        &ctx,
        &mol,
        &basis,
        Box::new(Pbe),
        grid(&ctx, &mol),
        Spin::Restricted,
    )
    .unwrap();
    let (tight, mixed) = reference
        .hessian_block_with(
            &BlockSettings {
                tolerance: 1e-11,
                ..BlockSettings::default()
            },
            None,
        )
        .unwrap();
    for tolerance in [1e-2, 1e-3] {
        let (loose, _) = reference
            .hessian_block_with(
                &BlockSettings {
                    tolerance,
                    ..BlockSettings::default()
                },
                Some(&mixed),
            )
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
            "RKS-PBE 3-21G tol {tolerance:.0e}: |H−H*| {error:.2e}, after estimate \
             {corrected:.2e}, linear consistency {:.1e}",
            loose.report.linear_consistency
        );
        assert!(loose.report.linear_consistency < 1e-9);
        assert!(corrected <= 0.5 * error + 1e-12);
    }
}
