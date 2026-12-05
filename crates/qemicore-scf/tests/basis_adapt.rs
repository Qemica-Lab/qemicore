//! Re-contracting a basis set for the molecule: the bounds the construction
//! promises, on tiny systems.
//!
//! - The adapted energy is at or below the published contraction's (the
//!   descent starts there and only accepts lower energies) and at or above
//!   the primitive basis's (the adapted functions lie in it).
//! - The adapted set has the functions of the published one, is reachable by
//!   the name its content determines, and gives the adapted energy when an
//!   ordinary SCF is run in it.
//! - Two runs write the same set to the byte.
//! - What is refused is refused by name.

#![allow(
    clippy::float_cmp,
    reason = "a rerun of a deterministic calculation is compared to the bit"
)]

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::basis_adapt::{self, Options};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::rhf;

fn molecule(atoms: &[(&str, [f64; 3])], multiplicity: u32) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|(s, c)| Atom::new(s, Point::angstrom(c[0], c[1], c[2])).expect("atom"))
        .collect();
    Molecule::new(atoms, 0, multiplicity).expect("molecule")
}

fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.117]),
            ("H", [0.0, 0.757, -0.467]),
            ("H", [0.0, -0.757, -0.467]),
        ],
        1,
    )
}

/// Water in STO-3G: the minimal basis leaves 0.199 Eh between its
/// contraction and its own primitives, and the adaptation recovers most of
/// it without adding a function.
#[test]
fn a_minimal_basis_is_lowered_towards_its_primitives_and_never_past_them() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let out = basis_adapt::run(&ctx, &mol, "STO-3G", &engine, &Options::default()).expect("adapt");
    let primitive = out.energy_primitive.expect("the bound was asked for");

    assert_eq!(out.base, "STO-3G");
    assert_eq!((out.functions, out.primitive_functions), (7, 21));
    assert!((out.energy_published - -74.962_706_63).abs() < 1e-6);
    assert!((primitive - -75.161_835_72).abs() < 1e-6);
    // Never above the published contraction, never below the primitives.
    assert!(out.energy_adapted <= out.energy_published);
    assert!(out.energy_adapted >= primitive - 1e-9);
    // And most of the way down: more than 0.15 of the 0.199 Eh.
    assert!(out.energy_published - out.energy_adapted > 0.15, "{out:?}");
    // Every accepted step lowered the energy.
    assert_eq!(out.history[0], out.energy_published);
    assert_eq!(*out.history.last().unwrap(), out.energy_adapted);
    assert!(out.history.windows(2).all(|w| w[1] < w[0]));

    // Every block of a minimal basis has more primitives than functions.
    assert_eq!(out.blocks.len(), 3);
    assert!(out.blocks.iter().all(|b| b.adapted));
    assert_eq!(
        out.blocks
            .iter()
            .map(|b| (b.z, b.l, b.primitives, b.functions))
            .collect::<Vec<_>>(),
        [(1, 0, 3, 1), (8, 0, 6, 2), (8, 1, 3, 1)]
    );

    // The set is an ordinary basis under the name its content determines.
    assert!(out.name.starts_with("adapted-"));
    assert_eq!(
        qemicore_basis::library::derived_name(&out.text).unwrap(),
        out.name
    );
    let basis = BasisSet::build(&out.name, &mol).expect("the adapted set");
    assert_eq!(basis.n_functions(), 7);
    let again = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    assert!((again.energy_total - out.energy_adapted).abs() < 1e-9);

    // Deterministic to the byte.
    let second = basis_adapt::run(&ctx, &mol, "STO-3G", &engine, &Options::default()).unwrap();
    assert_eq!(second.text, out.text);
    assert_eq!(second.energy_adapted, out.energy_adapted);
}

/// A split-valence set has less to give, and gives it: hydrogen fluoride in
/// 3-21G, where the bound is 5.6 mEh away.
#[test]
fn a_split_valence_basis_gains_within_its_bound() {
    let ctx = Ctx::new();
    let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 0.917])], 1);
    let out = basis_adapt::run(&ctx, &mol, "3-21G", &MdEngine::new(), &Options::default())
        .expect("adapt");
    let primitive = out.energy_primitive.unwrap();
    let gap = out.energy_published - primitive;
    let gain = out.energy_published - out.energy_adapted;
    assert!((gap - 5.587e-3).abs() < 1e-5, "gap {gap}");
    assert!(
        gain > 0.5 * gap && gain <= gap + 1e-9,
        "gain {gain} of {gap}"
    );
    // The uncontracted outer functions are carried over; the contracted
    // inner ones are adapted.
    assert!(out.blocks.iter().any(|b| b.adapted));
    assert_eq!((out.functions, out.primitive_functions), (11, 18));
}

/// The approximate Newton step: the minimisation meets its criterion in a
/// dozen steps, not the hundred a plain gradient needs, and gets most of what
/// a set has to give even where that is little — water in cc-pVDZ, 3.7 mEh
/// from its primitives.
#[test]
fn the_minimisation_converges_in_a_few_steps_and_reaches_most_of_the_bound() {
    let ctx = Ctx::new();
    let mol = water();
    for (name, share) in [("STO-3G", 0.85), ("cc-pVDZ", 0.85)] {
        let out =
            basis_adapt::run(&ctx, &mol, name, &MdEngine::new(), &Options::default()).unwrap();
        let gap = out.energy_published - out.energy_primitive.unwrap();
        let gain = out.energy_published - out.energy_adapted;
        assert!(out.converged, "{name}");
        assert!(
            out.history.len() - 1 <= 20,
            "{name}: {} steps",
            out.history.len() - 1
        );
        assert!(
            out.scf_runs <= 30,
            "{name}: {} SCF calculations",
            out.scf_runs
        );
        assert!(
            gain > share * gap && gain <= gap + 1e-9,
            "{name}: {gain} of {gap}"
        );
    }
}

/// A looser criterion stops earlier and still obeys the bounds; without the
/// bound no primitive calculation is run.
#[test]
fn the_criterion_and_the_bound_are_the_callers() {
    let ctx = Ctx::new();
    let mol = water();
    let loose = Options {
        tolerance: 1e-3,
        max_iterations: 3,
        primitive_bound: false,
        ..Options::default()
    };
    let out = basis_adapt::run(&ctx, &mol, "STO-3G", &MdEngine::new(), &loose).expect("adapt");
    assert!(out.energy_primitive.is_none());
    assert!(out.history.len() <= 4, "at most three accepted steps");
    assert!(out.energy_adapted < out.energy_published);
}

/// The exponents too: a few moves on water in STO-3G lower the energy well
/// past what the coefficients alone reach, the set written holds the moved
/// exponents and is an ordinary basis, and the bound is the energy in the
/// primitives of the *new* exponents.
#[test]
fn moving_the_exponents_lowers_the_energy_past_the_coefficients() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let options = Options {
        exponents: true,
        max_exponent_iterations: 4,
        ..Options::default()
    };
    let out = basis_adapt::run(&ctx, &mol, "STO-3G", &engine, &options).expect("adapt");
    assert_eq!(out.exponent_steps, 4);
    // Each gradient is two Fock builds an exponent (twelve in water's
    // STO-3G), not two SCF calculations: four gradients, and far fewer SCFs.
    assert_eq!(out.fock_builds, 4 * 2 * 12);
    assert!(out.scf_runs < 60, "{}", out.scf_runs);
    assert_eq!((out.functions, out.primitive_functions), (7, 21));
    // The coefficient stage is the one the other tests hold.
    assert!(out.energy_coefficients < out.energy_published - 0.15);
    // Four moves of the exponents are worth more than 0.2 Eh more.
    assert!(
        out.energy_adapted < out.energy_coefficients - 0.2,
        "{out:?}"
    );
    // Still above the primitives — of the exponents it ended with, which
    // are below the published primitives' energy of -75.1618.
    let primitive = out.energy_primitive.unwrap();
    assert!(out.energy_adapted >= primitive - 1e-9);
    assert!(primitive < -75.2);
    assert!(out.history.windows(2).all(|w| w[1] < w[0]));

    // The file holds exponents the published set does not.
    let published = qemicore_basis::loader::builtin_sto3g().unwrap();
    let oxygen_s = published.element(8).unwrap().shells[0].exponents[0];
    assert!(
        !out.text.contains(&format!("{oxygen_s}")),
        "the first oxygen exponent moved"
    );
    let basis = BasisSet::build(&out.name, &mol).expect("the adapted set");
    assert_eq!(basis.n_functions(), 7);
    let again = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    assert!((again.energy_total - out.energy_adapted).abs() < 1e-8);

    // Deterministic to the byte.
    let second = basis_adapt::run(&ctx, &mol, "STO-3G", &engine, &options).unwrap();
    assert_eq!(second.text, out.text);

    // Without the option nothing about the exponents is touched.
    let plain = basis_adapt::run(&ctx, &mol, "STO-3G", &engine, &Options::default()).unwrap();
    assert_eq!(plain.exponent_steps, 0);
    assert_eq!(plain.fock_builds, 0);
    assert_eq!(plain.energy_coefficients, plain.energy_adapted);
    assert_eq!(plain.energy_coefficients, out.energy_coefficients);
}

/// One set for two molecules: adapted on the pair set far apart, where the
/// energy is the sum of the two, and then an ordinary set for each alone.
#[test]
fn one_set_is_adapted_for_two_molecules_together() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let hydrogen = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.741])], 1);
    // Water away from the origin: where a species sits does not matter.
    let mut away = water();
    for atom in &mut away.atoms {
        atom.position.y += 40.0;
    }
    let species = [away, hydrogen.clone()];
    let out = basis_adapt::run_shared(&ctx, &species, "STO-3G", &engine, &Options::default())
        .expect("shared");
    assert_eq!(out.species.len(), 2);
    assert_eq!((out.species[0].functions, out.species[1].functions), (7, 2));
    assert_eq!(out.species[0].primitive_functions, 21);
    // The pair's energy is the sum of the two alone, in both sets.
    let sum = |f: fn(&basis_adapt::Species) -> f64| out.species.iter().map(f).sum::<f64>();
    assert!((out.together.energy_published - sum(|s| s.energy_published)).abs() < 1e-7);
    assert!((out.together.energy_adapted - sum(|s| s.energy_adapted)).abs() < 1e-7);
    // The sum is what is lowered, and by more than 0.15 Eh here.
    assert!(out.together.energy_adapted < out.together.energy_published - 0.15);
    for s in &out.species {
        assert!(s.energy_adapted >= s.energy_primitive.unwrap() - 1e-9);
    }
    // Water alone, where it was first put, has the same published energy.
    let alone = basis_adapt::run(&ctx, &water(), "STO-3G", &engine, &Options::default()).unwrap();
    assert!((alone.energy_published - out.species[0].energy_published).abs() < 1e-8);
    // The shared set serves both molecules, so neither is below the set
    // adapted for it alone.
    assert!(out.species[0].energy_adapted >= alone.energy_adapted - 1e-7);
    // One set: hydrogen runs in it by name.
    let basis = BasisSet::build(&out.together.name, &hydrogen).expect("the shared set");
    let again = rhf::run(&ctx, &hydrogen, &basis, &engine, ScfSettings::default()).unwrap();
    assert!((again.energy_total - out.species[1].energy_adapted).abs() < 1e-8);

    // Refused: one molecule, and an open-shell species, named by index.
    let one = basis_adapt::run_shared(&ctx, &species[..1], "STO-3G", &engine, &Options::default());
    assert!(matches!(one, Err(QError::InvalidInput { .. })));
    let oh = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 2);
    let open =
        basis_adapt::run_shared(&ctx, &[water(), oh], "STO-3G", &engine, &Options::default())
            .unwrap_err();
    assert!(open.to_string().contains("species 1"), "{open}");
}

#[test]
fn what_cannot_be_adapted_is_refused_by_name() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    // An open shell: the objective is a closed-shell energy.
    let oh = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 2);
    assert!(matches!(
        basis_adapt::run(&ctx, &oh, "STO-3G", &engine, &Options::default()),
        Err(QError::InvalidInput { .. })
    ));
    // Malformed controls.
    for bad in [
        Options {
            tolerance: 0.0,
            ..Options::default()
        },
        Options {
            max_iterations: 0,
            ..Options::default()
        },
    ] {
        assert!(matches!(
            basis_adapt::run(&ctx, &water(), "STO-3G", &engine, &bad),
            Err(QError::InvalidInput { .. })
        ));
    }
    // An unknown set is the library's refusal.
    assert!(matches!(
        basis_adapt::run(
            &ctx,
            &water(),
            "no-such-basis",
            &engine,
            &Options::default()
        ),
        Err(QError::Unsupported { .. })
    ));
}
