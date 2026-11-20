//! Brillouin-zone quadrature of a metal: the two-scale correction against a
//! self-consistent run on the dense mesh it stands for, and the star-function
//! interpolation through the coarse eigenvalues.
//!
//! Face-centred aluminium at 6 Ha, far below the pseudopotential's hints, so
//! the suite stays fast in debug; the quadrature, not the basis, is what is
//! tested, and both meshes share the basis.

#![allow(
    clippy::float_cmp,
    reason = "tests compare exact values where the code promises them"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::Crystal;
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings, Symmetry},
    twoscale::{self, Interpolation},
};

fn aluminium(ctx: &Ctx) -> Crystal {
    common::crystal(ctx, common::fcc(7.6), &[(13, [0.0; 3])])
}

fn metal(divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(6.0), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 6;
    settings.symmetry = Symmetry::SpaceGroup;
    settings.occupations = Occupations::Cold { width: 0.02 };
    settings
}

/// The mechanics the two-scale quadrature promises, on a 5×5×5 run: the
/// interpolation passes through every coarse eigenvalue; evaluated on the
/// coarse mesh itself at the coarse width it reproduces the coarse free
/// energy (same levels, same weights) with zero correction; at equal widths
/// the correction and the quadrature estimate are one number; and on the
/// 10×10×10 mesh it uses the irreducible points a self-consistent run there
/// would. How close the corrected energy comes to a dense self-consistent run
/// depends on whether the coarse mesh resolves the bands — measured, not
/// asserted, in the method card: a 5×5×5 mesh of aluminium does not.
#[test]
fn the_two_scale_quadrature_is_exact_on_its_own_mesh_and_through_its_nodes() {
    let ctx = Ctx::new();
    let crystal = aluminium(&ctx);
    let coarse = scf::run(&ctx, &crystal, &Pbe, &metal([5, 5, 5])).unwrap();
    assert!(coarse.converged);
    let interpolation = Interpolation::fit(&ctx, &coarse, twoscale::DEFAULT_STAR_RATIO).unwrap();
    for k in &coarse.kpoints {
        let levels = interpolation.eigenvalues(k.fractional);
        for (a, b) in levels[0].iter().zip(&k.eigenvalues[0]) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }
    let width = Occupations::Cold { width: 0.02 };
    let stars = twoscale::Method::Stars { ratio: 8 };
    let same = twoscale::run(&ctx, &coarse, [5, 5, 5], width, stars).unwrap();
    assert!(same.correction.abs() < 1e-8, "{}", same.correction);
    assert!((same.fermi_level - coarse.fermi_levels[0]).abs() < 1e-8);
    let dense = twoscale::run(&ctx, &coarse, [10, 10, 10], width, stars).unwrap();
    assert!((dense.correction - dense.quadrature_estimate).abs() < 1e-12);
    assert!((dense.free - (dense.total + dense.dense_entropy)).abs() < 1e-14);
    let reference = scf::run(&ctx, &crystal, &Pbe, &metal([10, 10, 10])).unwrap();
    assert_eq!(dense.irreducible, reference.kpoints.len());
}

/// The reduced-basis interpolation diagonalises the Hamiltonian in the span
/// of a closed grid's bands, so it follows the crossings a star fit cannot:
/// from the 5×5×5 run of aluminium, whose star interpolation errs by up to
/// 0.1 Ha, it reproduces the coarse eigenvalues near the Fermi level to a few
/// mHa and brings the free energy on the 10×10×10 mesh much closer to the
/// self-consistent one there than the coarse run is.
#[test]
fn the_reduced_basis_follows_aluminium_bands_and_approaches_the_dense_run() {
    let ctx = Ctx::new();
    let crystal = aluminium(&ctx);
    let coarse = scf::run(&ctx, &crystal, &Pbe, &metal([5, 5, 5])).unwrap();
    let dense = scf::run(&ctx, &crystal, &Pbe, &metal([10, 10, 10])).unwrap();
    let two = twoscale::run(
        &ctx,
        &coarse,
        [10, 10, 10],
        Occupations::Cold { width: 0.02 },
        twoscale::DEFAULT_REDUCED_BASIS,
    )
    .unwrap();
    let plain = coarse.energies.free - dense.energies.free;
    let corrected = two.free - dense.energies.free;
    println!(
        "Al fcc reduced basis: F(5³) − F(10³) = {plain:.3e} Ha, two-scale − F(10³) = {corrected:.3e} Ha, node error {:?}, basis {}",
        two.node_error, two.basis_size
    );
    assert!(two.node_error.unwrap() < 5e-3, "{:?}", two.node_error);
    assert!(
        corrected.abs() < 0.2 * plain.abs(),
        "{corrected} vs {plain}"
    );
}

/// The two-scale quadrature refuses what it does not cover.
#[test]
fn the_two_scale_quadrature_refuses_insulator_filling_and_unconverged_states() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut fixed = metal([2, 2, 2]);
    fixed.occupations = Occupations::Fixed;
    let insulator = scf::run(&ctx, &silicon, &Pbe, &fixed).unwrap();
    assert!(matches!(
        twoscale::run(
            &ctx,
            &insulator,
            [4, 4, 4],
            Occupations::Cold { width: 0.01 },
            twoscale::DEFAULT_REDUCED_BASIS
        ),
        Err(QError::InvalidInput { .. })
    ));
    let mut short = metal([3, 3, 3]);
    short.max_iterations = 1;
    let unconverged = scf::run(&ctx, &aluminium(&ctx), &Pbe, &short).unwrap();
    assert!(!unconverged.converged);
    assert!(matches!(
        twoscale::run(
            &ctx,
            &unconverged,
            [6, 6, 6],
            Occupations::Cold { width: 0.02 },
            twoscale::DEFAULT_REDUCED_BASIS
        ),
        Err(QError::InvalidInput { .. })
    ));
}
