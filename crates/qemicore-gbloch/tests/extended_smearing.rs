//! Methfessel–Paxton and cold smearing in the self-consistent cycle.
//!
//! The references are those of `smearing.rs`, applied to the two schemes
//! whose occupations are not monotone:
//!
//! - Bloch's theorem: a hydrogen chain in 6-31G, one atom per cell, is a
//!   metal; on a four-point mesh along the chain it must give the free
//!   energy, entropy and Fermi level per cell of the four-atom supercell at
//!   Γ;
//! - the envelope theorem: the cycle minimises `F = E − σS`, so at
//!   self-consistency `dF/dσ = −S`, by extrapolated central differences of
//!   converged free energies. It fails if the occupations, the entropy and
//!   the Fock matrix do not belong to one functional — for these schemes, if
//!   the entropy column of the table were not the one the occupations imply.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::{Cell, KPoints, Occupations, Settings, rhf};

fn loose(occupations: Occupations) -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        occupations,
        ..Settings::default()
    }
}

/// `n` cells of a hydrogen chain of spacing 1.8 Bohr sampled on `m` points,
/// per primitive cell: `(F, E, S, μ)`.
fn chain(n: u32, m: u32, settings: &Settings) -> (f64, f64, f64, f64) {
    let ctx = Ctx::new();
    let vectors = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]];
    let (v, all) = replicate(vectors, &[(1, [0.2, 0.3, 0.1])], [1, 1, n]);
    let crystal = crystal(v, &all);
    let cell = Cell::open(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([1, 1, m])).expect("mesh");
    let state = rhf::run(&ctx, &cell, &kpoints, settings).expect("smeared RHF");
    let smeared = state.smearing.as_ref().expect("smeared");
    let per = f64::from(n);
    (
        smeared.energy_free / per,
        state.energy_total / per,
        smeared.entropy / per,
        smeared.fermi_levels[0],
    )
}

#[test]
fn a_metallic_chain_on_a_mesh_equals_its_supercell_with_either_scheme() {
    for scheme in [
        Occupations::MethfesselPaxton {
            order: 1,
            width: 0.05,
        },
        Occupations::Cold { width: 0.05 },
    ] {
        let settings = loose(scheme);
        let folded = chain(1, 4, &settings);
        let unfolded = chain(4, 1, &settings);
        println!("{}: mesh {folded:?}; supercell {unfolded:?}", scheme.name());
        assert!(folded.2.abs() > 1e-3, "no entropy: not a metal");
        assert!((folded.0 - unfolded.0).abs() < 1e-11);
        assert!((folded.1 - unfolded.1).abs() < 1e-11);
        assert!((folded.2 - unfolded.2).abs() < 1e-11);
        assert!((folded.3 - unfolded.3).abs() < 1e-9);
    }
}

#[test]
fn the_free_energy_falls_with_the_width_at_the_rate_of_the_entropy() {
    let h = 2e-3;
    for make in [
        (|width| Occupations::MethfesselPaxton { order: 1, width }) as fn(f64) -> Occupations,
        |width| Occupations::Cold { width },
    ] {
        let width = 0.1;
        let free = |w: f64| chain(1, 2, &loose(make(w))).0;
        let entropy = chain(1, 2, &loose(make(width))).2;
        let near = (free(width + h) - free(width - h)) / (2.0 * h);
        let far = (free(width + 2.0 * h) - free(width - 2.0 * h)) / (4.0 * h);
        let slope = (4.0 * near - far) / 3.0;
        println!(
            "{}: dF/dσ {slope:.10} −S {:.10}",
            make(width).name(),
            -entropy
        );
        assert!(entropy.abs() > 1e-3);
        assert!((slope + entropy).abs() < 1e-5 * entropy.abs());
    }
}
