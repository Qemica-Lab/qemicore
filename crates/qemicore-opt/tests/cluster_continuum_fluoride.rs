//! Water placement on F⁻ in its RHF/STO-3G electrostatic potential, checked
//! by RHF/STO-3G single points on the placed clusters.
//!
//! The one real-chemistry check of the cluster–continuum module family: the
//! potential is the SCF density's, not a point-charge model, and the placed
//! geometries are judged by the electronic energy, not by the placement's own
//! score. Single points only, five atoms at most beyond the anion; no
//! optimisation.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{Energy, Length};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::cluster_continuum::placement::{self, Contact, Settings};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, rhf};

fn settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-9,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

fn energy(ctx: &Ctx, mol: &Molecule) -> Result<f64> {
    let basis = BasisSet::build("STO-3G", mol)?;
    Ok(rhf::run(ctx, mol, &basis, &MdEngine, settings())?.energy_total)
}

fn fluoride() -> Molecule {
    Molecule::new(
        vec![Atom::new("F", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        -1,
        1,
    )
    .unwrap()
}

/// The water of an arrangement alone, at its own (rigid) geometry.
fn water_alone(mol: &Molecule, index: usize) -> Molecule {
    let start = 1 + 3 * index;
    Molecule::new(mol.atoms[start..start + 3].to_vec(), 0, 1).unwrap()
}

#[test]
fn fluoride_waters_from_the_scf_potential_bind() {
    let ctx = Ctx::new();
    let anion = fluoride();
    let basis = BasisSet::build("STO-3G", &anion).unwrap();
    let state = rhf::run(&ctx, &anion, &basis, &MdEngine, settings()).unwrap();
    let potential = |points: &[Point]| -> Result<Vec<f64>> {
        let raw: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
        let electronic =
            qemicore_ints::esp::electron_potential(&ctx, &basis, &state.density, &raw)?;
        Ok(points
            .iter()
            .zip(electronic)
            .map(|(p, e)| {
                let nuclear: f64 = anion
                    .atoms
                    .iter()
                    .map(|a| f64::from(a.z) / p.distance(&a.position))
                    .sum();
                nuclear - e
            })
            .collect())
    };
    let placed = placement::run(
        &ctx,
        &anion,
        potential,
        &Settings {
            max_waters: 2,
            candidates: 2,
            directions: 32,
            ..Settings::default()
        },
    )
    .unwrap();

    // The anion's potential is negative and pulls a water hydrogen in.
    let first = &placed.shells[0].arrangements[0];
    let w = first.waters[0];
    assert_eq!(w.contact, Contact::Donor);
    assert!(w.energy < 0.0);
    let near = w
        .hydrogens
        .iter()
        .map(|h| Length::bohr(h.distance(&anion.atoms[0].position)).as_angstrom())
        .fold(f64::INFINITY, f64::min);
    assert!((near - 0.70 * (1.47 + 1.20)).abs() < 1e-6, "{near}");

    let e_f = energy(&ctx, &anion).unwrap();
    let e_w = energy(&ctx, &water_alone(&first.molecule, 0)).unwrap();
    let e_fw = energy(&ctx, &first.molecule).unwrap();
    let bind1 = Energy::hartree(e_fw - e_f - e_w).as_kcal_per_mol();

    // The same water turned round, oxygen towards the anion at the same O
    // distance: the electrostatics the placement scored are reversed.
    let o = [w.oxygen.x, w.oxygen.y, w.oxygen.z];
    let r = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
    let out = [o[0] / r, o[1] / r, o[2] / r];
    let side = if out[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let flipped = placement::water(w.oxygen, out, side);
    let mut atoms = anion.atoms.clone();
    for (z, p) in [8, 1, 1].into_iter().zip(flipped) {
        atoms.push(Atom { z, position: p });
    }
    let reversed = Molecule::new(atoms, -1, 1).unwrap();
    let bind_reversed =
        Energy::hartree(energy(&ctx, &reversed).unwrap() - e_f - e_w).as_kcal_per_mol();

    let two = &placed.shells[1].arrangements[0];
    let e_w2 = energy(&ctx, &water_alone(&two.molecule, 1)).unwrap();
    let e_fw2 = energy(&ctx, &two.molecule).unwrap();
    let bind2 = Energy::hartree(e_fw2 - e_f - e_w - e_w2).as_kcal_per_mol();
    println!(
        "RHF/STO-3G F-: E = {e_f:.8} Ha; binding F-.H2O {bind1:.2} kcal/mol (reversed water \
         {bind_reversed:.2}); F-.(H2O)2 {bind2:.2} kcal/mol; {} potential points",
        placed.potential_points
    );
    assert!(bind1 < -5.0, "{bind1}");
    assert!(bind_reversed > bind1 + 10.0, "{bind_reversed} vs {bind1}");
    assert!(bind2 < bind1 - 5.0, "{bind2} vs {bind1}");
}
