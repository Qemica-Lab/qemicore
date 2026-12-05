//! Diamond-structure silicon at a deliberately small cutoff and coarse
//! meshes: the four valence bands as bond-centred Wannier functions, eight
//! disentangled sp³ functions, interpolation measured against first-principles
//! bands at k points outside every mesh, and the bare interactions.
//!
//! Everything here is far from converged (5 Ha, meshes of 2 to 4 divisions):
//! what is asserted is symmetry, exactness at the mesh points and the
//! direction of convergence, and the measured numbers are printed.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use std::sync::OnceLock;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::scf::{self, Ground, Settings};
use qemicore_wannier::{
    bloch::{self, Bloch},
    disentangle::{self, Windows},
    interactions, interpolate, mlwf,
    model::{self, Basis, Inputs, Reference, Subspace},
    overlaps::{self, Trial},
};

const A: f64 = 10.26;
const BOHR2_TO_ANGSTROM2: f64 = 0.529_177_210_903 * 0.529_177_210_903;

fn ground() -> &'static Ground {
    static GROUND: OnceLock<Ground> = OnceLock::new();
    GROUND.get_or_init(|| {
        let ctx = Ctx::new();
        let silicon = Crystal::new(
            &ctx,
            common::fcc(A),
            [true; 3],
            vec![
                Site {
                    z: 14,
                    fractional: [0.0; 3],
                },
                Site {
                    z: 14,
                    fractional: [0.25; 3],
                },
            ],
        )
        .unwrap();
        let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
        settings.allow_low_cutoff = true;
        let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
        assert!(ground.converged);
        ground
    })
}

/// Sixteen first-principles bands at six k points that belong to none of the
/// meshes used below.
fn reference() -> &'static Reference {
    static REFERENCE: OnceLock<Reference> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let path = [
            [0.1, 0.1, 0.1],
            [0.3, 0.3, 0.3],
            [0.2, 0.0, 0.2],
            [0.4, 0.0, 0.4],
            [0.45, 0.2, 0.65],
            [0.07, 0.31, 0.17],
        ];
        model::reference(&Ctx::new(), ground(), &path, 16).unwrap()
    })
}

fn states(mesh: usize, bands: usize) -> Bloch {
    bloch::run(
        &Ctx::new(),
        ground(),
        &bloch::Controls {
            mesh: [mesh; 3],
            bands,
            davidson: None,
        },
    )
    .unwrap()
}

#[test]
fn the_valence_bands_give_four_equivalent_real_bond_centred_functions() {
    let ctx = Ctx::new();
    // s-like Gaussians at the four bond midpoints of the atom at the origin.
    let midpoints = [
        [0.125, 0.125, 0.125],
        [-0.375, 0.125, 0.125],
        [0.125, -0.375, 0.125],
        [0.125, 0.125, -0.375],
    ];
    let trials: Vec<Trial> = midpoints
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    // In Cartesian terms: a/8 times (1,1,1), (1,−1,−1), (−1,1,−1), (−1,−1,1).
    let signs = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let subspace = Subspace::Isolated(0..4);
    let mut inside = Vec::new();
    let mut hubbard_u = Vec::new();
    for mesh in [2_usize, 3, 4] {
        let bloch = states(mesh, 4);
        assert!((bloch.electrons() - 8.0).abs() < 1e-12);
        let overlaps = overlaps::run(&ctx, &bloch, 0..4, &trials).unwrap();
        assert_eq!(overlaps.shells.vectors.len(), 8);
        let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
        assert!(wannier.converged);
        for n in 0..4 {
            for axis in 0..3 {
                let expected = signs[n][axis] * A / 8.0;
                assert!(
                    (wannier.centres[n][axis] - expected).abs() < 1e-5,
                    "mesh {mesh}: centre {:?}",
                    wannier.centres[n]
                );
            }
            assert!((wannier.spreads[n] / wannier.spreads[0] - 1.0).abs() < 1e-6);
        }
        let reality = wannier.reality.as_ref().unwrap();
        assert!(reality.iter().all(|r| *r < 1e-4), "{reality:?}");
        assert!(wannier.spread.diagonal < 1e-8);
        assert!(wannier.spread.total <= wannier.history[0].total + 1e-12);

        let tb = interpolate::run(&ctx, &bloch, &wannier).unwrap();
        assert!(tb.hermiticity < 1e-12);
        // At a mesh point the interpolation is exact.
        let at_mesh = interpolate::bands(&ctx, &tb, &[bloch.kpoint(1)]).unwrap();
        for n in 0..4 {
            assert!((at_mesh[0][n] - bloch.eigenvalues(1)[n]).abs() < 1e-10);
        }
        // Bare interactions on the two smaller meshes.
        let v = (mesh < 4).then(|| {
            interactions::run(
                &ctx,
                &bloch,
                &wannier,
                &interactions::Controls {
                    shells: usize::from(mesh > 2),
                    exchange: true,
                },
            )
            .unwrap()
        });
        let downfolded = model::run(
            &ctx,
            &Inputs {
                bloch: &bloch,
                wannier: &wannier,
                tight_binding: &tb,
                interactions: v.as_ref(),
                subspace: &subspace,
                reference: Some(reference()),
                coarser: None,
            },
        )
        .unwrap();
        assert!((downfolded.filling - 8.0).abs() < 1e-9);
        let max = downfolded.error("interpolation.inside.max").unwrap();
        let rms = downfolded.error("interpolation.inside.rms").unwrap();
        assert_eq!(max.basis, Basis::Measured);
        assert_eq!(rms.basis, Basis::Measured);
        println!(
            "Si valence, {mesh}³ mesh: Ω = {:.4} Bohr² (Ω_I {:.4}, Ω_OD {:.4}), per function {:.4} Bohr² = {:.4} Å²; \
             interpolation off the mesh max {:.2} mHa, rms {:.2} mHa; largest |H(R)| by distance: {}",
            wannier.spread.total,
            wannier.spread.invariant,
            wannier.spread.off_diagonal,
            wannier.spreads[0],
            wannier.spreads[0] * BOHR2_TO_ANGSTROM2,
            1e3 * max.value.unwrap(),
            1e3 * rms.value.unwrap(),
            tb.decay
                .iter()
                .map(|s| format!("{:.2} Bohr: {:.2e} Ha", s.distance, s.largest))
                .collect::<Vec<_>>()
                .join(", ")
        );
        inside.push(max.value.unwrap());
        assert_eq!(
            downfolded.error("hamiltonian.boundary").unwrap().basis,
            Basis::Heuristic
        );
        assert!(
            downfolded
                .error("downfolding.total")
                .unwrap()
                .value
                .is_none()
        );
        // The reduction keeps the 24 hoppings between functions that share an atom.
        assert_eq!(downfolded.hubbard.kept_hoppings, 24);
        assert!(downfolded.hubbard.dropped_hopping_norm > downfolded.hubbard.dropped_hopping_max);

        if let Some(v) = &v {
            assert!(v.imaginary < 1e-10 && v.norm_defect < 1e-10);
            let (u, j) = (&v.density, &v.exchange);
            for a in 0..4 {
                // Four equivalent functions: one U.
                assert!((u[5 * a] - u[0]).abs() < 1e-7);
                for b in 0..4 {
                    // Symmetric, positive, and U ≥ U' ≥ J ≥ 0.
                    assert!((u[4 * a + b] - u[4 * b + a]).abs() < 1e-12);
                    assert!((j[4 * a + b] - j[4 * b + a]).abs() < 1e-12);
                    assert!(u[4 * a + b] > 0.0 && j[4 * a + b] >= 0.0);
                    assert!(u[5 * a] >= u[4 * a + b] && u[4 * a + b] >= j[4 * a + b]);
                }
            }
            assert_eq!(downfolded.hubbard.u.as_ref().unwrap()[0], u[0]);
            let dropped = downfolded.error("hubbard.dropped_interaction.max").unwrap();
            assert!(dropped.value.unwrap() >= u[1]);
            println!(
                "Si valence, {mesh}³ mesh, bare: U = {:.4} Ha, U' = {:.4} Ha, J = {:.4} Ha; image-charge excess of U stated as {:.4} Ha",
                u[0], u[1], j[1], v.density_finite_size[0]
            );
            if let Some(first) = v.intersite.first() {
                // Twelve nearest lattice vectors; every element below the on-site U.
                assert_eq!(v.intersite.len(), 12);
                assert!(first.values.iter().all(|x| *x > 0.0 && *x < u[0]));
                println!(
                    "   inter-site V(R = {:?}) between like functions: {:.4} Ha",
                    first.vector, first.values[0]
                );
            }
            hubbard_u.push(u[0]);
        }
    }
    // Convergence trends: the interpolation error falls with mesh density,
    // and the bare U falls towards its limit.
    assert!(inside[0] > inside[1] && inside[1] > inside[2], "{inside:?}");
    assert!(inside[2] < 0.012);
    assert!(hubbard_u[0] > hubbard_u[1]);
    println!(
        "recalled, not asserted: converged calculations of the silicon valence bands give bond-centred functions with a spread of roughly 2 Å² each; \
         the values above are at a 5 Ha cutoff and on meshes where the spread is still growing"
    );
}

#[test]
fn eight_disentangled_functions_are_atom_centred_hybrids_that_keep_the_frozen_bands() {
    let ctx = Ctx::new();
    let bloch = states(3, 16);
    let points = bloch.kpoints();
    let vbm = (0..points)
        .map(|k| bloch.eigenvalues(k)[3])
        .fold(f64::NEG_INFINITY, f64::max);
    let mut trials = Vec::new();
    trials.extend(Trial::sp3([0.0; 3], 1.5, 1.0));
    trials.extend(Trial::sp3([0.25; 3], 1.5, -1.0));
    let overlaps = overlaps::run(&ctx, &bloch, 0..16, &trials).unwrap();
    // The outer window ends below the sixteenth band everywhere and holds at
    // least eight states everywhere; the frozen window reaches 2 eV above the
    // valence maximum.
    let windows = Windows {
        outer: (-10.0, vbm + 0.58),
        frozen: Some((-10.0, vbm + 0.0735)),
    };
    let controls = disentangle::Controls::default();
    let subspace = disentangle::run(&ctx, &bloch, &overlaps, &windows, &controls).unwrap();
    assert!(subspace.converged);
    assert!(subspace.invariant_spread < subspace.history[0]);
    assert!(subspace.orthonormality < 1e-12);
    for k in 0..points {
        let energies = bloch.eigenvalues(k);
        let frozen = energies.iter().filter(|e| **e <= vbm + 0.0735).count();
        let outer = energies.iter().filter(|e| **e <= vbm + 0.58).count();
        assert_eq!(subspace.frozen[k], 0..frozen);
        assert_eq!(subspace.window[k], 0..outer);
        assert!((4..=8).contains(&frozen) && (8..16).contains(&outer));
    }
    let wannier = mlwf::run(&ctx, &bloch, &subspace.overlaps, &mlwf::Controls::default()).unwrap();
    assert!(wannier.converged);
    // Ω_I is fixed by the subspace: the localisation does not change it.
    assert!((wannier.spread.invariant - subspace.invariant_spread).abs() < 1e-9);
    let reality = wannier.reality.as_ref().unwrap();
    assert!(reality.iter().all(|r| *r < 1e-4), "{reality:?}");
    // Eight equivalent hybrids, each displaced from its atom along a bond by
    // the same distance.
    let atoms = [[0.0; 3], [0.25 * A; 3]];
    let mut displacement = Vec::new();
    for n in 0..8 {
        assert!((wannier.spreads[n] / wannier.spreads[0] - 1.0).abs() < 1e-4);
        let offset: Vec<f64> = (0..3)
            .map(|axis| wannier.centres[n][axis] - atoms[n / 4][axis])
            .collect();
        assert!((offset[0].abs() - offset[1].abs()).abs() < 1e-5);
        assert!((offset[0].abs() - offset[2].abs()).abs() < 1e-5);
        displacement.push(offset[0].abs());
    }
    assert!(
        displacement
            .iter()
            .all(|d| (d - displacement[0]).abs() < 1e-5)
    );
    assert!(displacement[0] > 0.1 && displacement[0] < A / 8.0);

    let tb = interpolate::run(&ctx, &bloch, &wannier).unwrap();
    // Every frozen eigenvalue is an eigenvalue of the model at the mesh points.
    for k in 0..points {
        let levels = interpolate::bands(&ctx, &tb, &[bloch.kpoint(k)]).unwrap();
        for &energy in &bloch.eigenvalues(k)[subspace.frozen[k].clone()] {
            let nearest = levels[0]
                .iter()
                .map(|x| (x - energy).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 1e-9, "mesh point {k}: {nearest:e}");
        }
    }
    let entangled = Subspace::Entangled(windows);
    let downfolded = model::run(
        &ctx,
        &Inputs {
            bloch: &bloch,
            wannier: &wannier,
            tight_binding: &tb,
            interactions: None,
            subspace: &entangled,
            reference: Some(reference()),
            coarser: None,
        },
    )
    .unwrap();
    // The eight functions hold the eight valence electrons.
    assert!((downfolded.filling - 8.0).abs() < 1e-8);
    let inside = downfolded.error("interpolation.inside.max").unwrap();
    let inside_rms = downfolded.error("interpolation.inside.rms").unwrap();
    let outer = downfolded.error("interpolation.outer.max").unwrap();
    println!(
        "Si sp³, 3³ mesh: Ω_I {:.4} -> {:.4} Bohr² in {} iterations; Ω = {:.4} Bohr², per function {:.4} Bohr² = {:.4} Å², displaced {:.4} Bohr from the atom; \
         off the mesh, frozen window max {:.2} mHa rms {:.2} mHa, whole model max {:.2} mHa",
        subspace.history[0],
        subspace.invariant_spread,
        subspace.history.len() - 1,
        wannier.spread.total,
        wannier.spreads[0],
        wannier.spreads[0] * BOHR2_TO_ANGSTROM2,
        displacement[0],
        1e3 * inside.value.unwrap(),
        1e3 * inside_rms.value.unwrap(),
        1e3 * outer.value.unwrap()
    );
    assert_eq!(inside.basis, Basis::Measured);
    assert_eq!(outer.basis, Basis::Measured);
    // The stated tolerance of this mesh and cutoff inside the frozen window.
    assert!(inside.value.unwrap() < 0.025 && inside_rms.value.unwrap() < 0.012);
    assert!(downfolded.error("screening.model").unwrap().value.is_none());
    // No interaction was paired with the one-body part, so nothing is
    // counted twice and the term is absent.
    assert!(downfolded.error("one_body.double_counting").is_none());

    // Windows the band counts cannot support are refused by name.
    let refused = |windows: Windows| -> String {
        format!(
            "{:?}",
            disentangle::run(&ctx, &bloch, &overlaps, &windows, &controls).unwrap_err()
        )
    };
    let too_many = refused(Windows {
        outer: windows.outer,
        frozen: Some((-10.0, vbm + 0.45)),
    });
    assert!(too_many.contains("frozen window holds"), "{too_many}");
    let too_high = refused(Windows {
        outer: (-10.0, vbm + 5.0),
        frozen: None,
    });
    assert!(
        too_high.contains("above the highest computed band"),
        "{too_high}"
    );
    let too_few = refused(Windows {
        outer: (-10.0, vbm + 0.1),
        frozen: None,
    });
    assert!(
        too_few.contains("fewer than the 8 Wannier functions"),
        "{too_few}"
    );
    let inverted = refused(Windows {
        outer: (0.5, 0.2),
        frozen: None,
    });
    assert!(inverted.contains("wannier.windows"), "{inverted}");
    // Entangled overlaps cannot be localised without a subspace.
    let direct = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap_err();
    assert!(format!("{direct:?}").contains("disentangle::run"));
}
