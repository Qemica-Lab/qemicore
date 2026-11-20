//! A chain of hydrogen atoms in a box: one isolated half-filled band, the
//! source of a one-band Hubbard model. The trial function is the
//! pseudo-atomic 1s orbital of the pseudopotential file.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings},
};
use qemicore_wannier::{
    bloch, interactions, interpolate, mlwf,
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
};

#[test]
fn a_hydrogen_chain_reduces_to_a_one_band_hubbard_model_with_measured_losses() {
    let ctx = Ctx::new();
    let spacing = 3.5;
    let chain = Crystal::new(
        &ctx,
        common::lattice([[spacing, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]),
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(8.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    // The band is isolated: its top lies below the next band everywhere.
    let top = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues[0][0])
        .fold(f64::NEG_INFINITY, f64::max);
    let next = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues[0][1])
        .fold(f64::INFINITY, f64::min);
    assert!(top < next);
    let path = [
        [0.07, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.31, 0.0, 0.0],
        [0.44, 0.0, 0.0],
    ];
    let reference = model::reference(&ctx, &ground, &path, 2).unwrap();
    let subspace = Subspace::Isolated(0..1);
    let mut errors = Vec::new();
    let mut us = Vec::new();
    let mut previous: Option<interactions::Interactions> = None;
    for mesh in [4_usize, 6, 8] {
        let bloch = bloch::run(
            &ctx,
            &ground,
            &bloch::Controls {
                mesh: [mesh, 1, 1],
                bands: 1,
                davidson: None,
            },
        )
        .unwrap();
        let overlaps = overlaps::run(&ctx, &bloch, 0..1, &[Trial::atomic(0, 0, 0)]).unwrap();
        // Two steps along the chain, four whole reciprocal vectors across it.
        assert_eq!(overlaps.shells.vectors.len(), 6);
        let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
        assert!(wannier.converged);
        assert!(wannier.centres[0].iter().all(|x| x.abs() < 1e-6));
        assert!(wannier.reality.as_ref().unwrap()[0] < 1e-4);
        assert!(wannier.spread.off_diagonal == 0.0 && wannier.spread.diagonal < 1e-10);

        let tb = interpolate::run(&ctx, &bloch, &wannier).unwrap();
        // Lattice vectors along the chain only, real hoppings, t(R) = t(−R),
        // decaying with distance.
        assert!(tb.vectors.iter().all(|r| r[1] == 0 && r[2] == 0));
        let hop = |m: i32| -> f64 {
            let z = tb.hopping(tb.position([m, 0, 0]).unwrap(), 0, 0);
            assert!(z.im.abs() < 1e-10);
            z.re
        };
        assert!((hop(1) - hop(-1)).abs() < 1e-10);
        assert!(hop(1) < 0.0 && hop(1).abs() > hop(2).abs());
        if mesh >= 6 {
            assert!(hop(2).abs() > hop(3).abs());
        }

        let v =
            interactions::run(&ctx, &bloch, &wannier, &interactions::Controls::default()).unwrap();
        let u = v.density[0];
        let nearest = v.intersite[0].values[0];
        assert_eq!(v.intersite.len(), 2);
        assert!((nearest - v.intersite[1].values[0]).abs() < 1e-10);
        assert!(u > nearest && nearest > 0.0);
        // The 1s orbital of an isolated hydrogen atom has U = 5/8 Ha; the
        // band's function is a little more spread out.
        assert!(u > 0.5 && u < 0.625);

        let downfolded = model::run(
            &ctx,
            &Inputs {
                bloch: &bloch,
                wannier: &wannier,
                tight_binding: &tb,
                interactions: Some(&v),
                subspace: &subspace,
                reference: Some(&reference),
                coarser: previous.as_ref(),
            },
        )
        .unwrap();
        // Half filling, to the accuracy of a smeared Fermi surface on this mesh.
        assert!((downfolded.filling - 1.0).abs() < 1e-3);
        let hubbard = &downfolded.hubbard;
        assert_eq!(hubbard.kept_hoppings, 2);
        assert!((hubbard.nearest_distance - spacing).abs() < 1e-6);
        assert!((hubbard.energies[0] - hop(0)).abs() < 1e-14);
        assert_eq!(hubbard.u.as_ref().unwrap()[0], u);
        // What the reduction dropped: the second-neighbour hopping is the
        // largest hopping, the first-neighbour V the largest interaction.
        assert!((hubbard.dropped_hopping_max - hop(2).abs()).abs() < 1e-12);
        assert!((hubbard.dropped_interaction_max.unwrap() - nearest).abs() < 1e-12);
        assert!(hubbard.band_deviation > 0.0 && hubbard.band_deviation < 0.05);
        let inside = downfolded.error("interpolation.inside.max").unwrap();
        assert_eq!(inside.basis, Basis::Measured);
        println!(
            "H chain, {mesh} points: t1 = {:.5} Ha, t2 = {:.5} Ha, U = {:.4} Ha (isolated atom 0.6250), V1 = {:.4} Ha (point charges {:.4}), \
             Ω = {:.4} Bohr², filling {:.5}; interpolation off the mesh max {:.2} mHa; dropped hopping norm {:.2} mHa, band change {:.2} mHa; \
             image-charge excess of U stated as {:.2} mHa",
            hop(1),
            hop(2),
            u,
            nearest,
            1.0 / spacing,
            wannier.spread.total,
            downfolded.filling,
            1e3 * inside.value.unwrap(),
            1e3 * hubbard.dropped_hopping_norm,
            1e3 * hubbard.band_deviation,
            1e3 * v.density_finite_size[0]
        );
        // The change of U from the coarser mesh is a measured term; without a
        // coarser mesh the term has no number.
        let convergence = downfolded.error("interaction.mesh_convergence").unwrap();
        match &previous {
            Some(coarser) => {
                assert_eq!(convergence.basis, Basis::Measured);
                assert!(
                    (convergence.value.unwrap() - (coarser.density[0] - u).abs()).abs() < 1e-14
                );
            }
            None => assert!(convergence.value.is_none() && convergence.basis == Basis::Heuristic),
        }
        errors.push(inside.value.unwrap());
        us.push(u);
        previous = Some(v);
    }
    assert!(errors[0] > errors[1] && errors[1] > errors[2]);
    assert!(errors[2] < 0.002);
    // U falls with the mesh, and by less at each refinement.
    assert!(us[0] > us[1] && us[1] > us[2]);
    assert!(us[1] - us[2] < us[0] - us[1]);
}
