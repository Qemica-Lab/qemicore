//! A basis set contracted to the molecule's MP2 natural functions: what the
//! construction gives on water, and what it refuses.
//!
//! - In a split-valence set the natural contraction has the lowest MP2 total
//!   energy of the three candidates and is kept; every candidate is above
//!   the primitives in Hartree–Fock energy (variational) and, here, in MP2
//!   total energy.
//! - In a minimal set there is no function left for correlation to shape,
//!   and the Hartree–Fock-adapted contraction is kept.
//! - The kept set is an ordinary basis: registered under the name its
//!   content determines, the functions of the published set, the energies
//!   reported when RHF and MP2 are run in it. Two runs write the same set.
//! - Refused by name: an open shell, a primitive basis over the limit.

#![allow(
    clippy::float_cmp,
    reason = "a rerun of a deterministic calculation is compared to the bit"
)]

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::basis_natural::{self, Chosen, MAX_PRIMITIVE_FUNCTIONS, Options};
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::basis_adapt;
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

fn options() -> Options {
    Options {
        hartree_fock: basis_adapt::Options::default(),
    }
}

#[test]
fn a_split_valence_set_is_contracted_to_its_mp2_natural_functions() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let out = basis_natural::run(&ctx, &mol, "6-31G", &engine, &options()).expect("natural");

    assert_eq!(out.chosen, Chosen::Natural);
    assert_eq!(out.base, "6-31G");
    assert_eq!((out.functions, out.primitive_functions), (13, 30));
    assert!(out.name.starts_with("adapted-"));
    // The MP2 total energy: 7.2 mEh below the published contraction, where
    // the Hartree-Fock-adapted set is 9.1 mEh above it.
    assert!(out.natural.mp2 < out.published.mp2 - 5e-3, "{out:?}");
    assert!(out.hartree_fock_adapted.mp2 > out.published.mp2);
    assert_eq!(out.kept(), out.natural);
    // Every contraction lies in the primitives: variationally for the
    // Hartree-Fock energy, and here for the MP2 total energy too.
    for set in [out.published, out.hartree_fock_adapted, out.natural] {
        assert!(set.hartree_fock >= out.primitive.hartree_fock - 1e-9);
        assert!(set.mp2 > out.primitive.mp2);
    }
    // The Hartree-Fock-adapted set is the lowest in Hartree-Fock energy; the
    // natural one gives a little of that up and is still below the published.
    assert!(out.hartree_fock_adapted.hartree_fock <= out.natural.hartree_fock);
    assert!(out.natural.hartree_fock < out.published.hartree_fock);

    // An ordinary basis set: RHF and MP2 in it give the energies reported.
    let basis = BasisSet::build(&out.name, &mol).expect("the kept set");
    assert_eq!(basis.n_functions(), 13);
    let scf = ScfSettings {
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let reference = rhf::run(&ctx, &mol, &basis, &engine, scf).expect("scf");
    let correlation = mp2::run_exact(
        &ctx,
        reference.eri.as_ref().unwrap(),
        &reference.coefficients,
        &reference.orbital_energies,
        5,
        Mp2Settings::default(),
    )
    .expect("mp2")
    .correlation;
    assert!((reference.energy_total - out.natural.hartree_fock).abs() < 1e-8);
    assert!((reference.energy_total + correlation - out.natural.mp2).abs() < 1e-8);

    // Deterministic to the byte.
    let again = basis_natural::run(&ctx, &mol, "6-31G", &engine, &options()).unwrap();
    assert_eq!(again.text, out.text);
    assert_eq!(again.natural, out.natural);
}

#[test]
fn a_minimal_set_keeps_the_hartree_fock_contraction() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = water();
    let out = basis_natural::run(&ctx, &mol, "STO-3G", &engine, &options()).expect("natural");
    // One function a block: nothing for correlation to shape. Both adapted
    // sets are far below the published one; the Hartree-Fock one is lower.
    assert_eq!(out.chosen, Chosen::HartreeFock);
    assert_eq!(out.chosen.name(), "hartree-fock-adapted");
    assert!(out.hartree_fock_adapted.mp2 < out.natural.mp2);
    assert!(out.natural.mp2 < out.published.mp2 - 0.15);
    assert_eq!(out.name, out.adaptation.name);
    assert_eq!(out.text, out.adaptation.text);
    assert_eq!(out.kept(), out.hartree_fock_adapted);
}

#[test]
fn what_cannot_be_contracted_is_refused_by_name() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    // An open shell.
    let oh = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 2);
    let error = basis_natural::run(&ctx, &oh, "6-31G", &engine, &options()).unwrap_err();
    assert!(matches!(error, QError::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("open-shell"), "{error}");
    // A primitive basis over the limit, refused before anything is computed.
    let co2 = molecule(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 1.16]),
            ("O", [0.0, 0.0, -1.16]),
        ],
        1,
    );
    let error = basis_natural::run(&ctx, &co2, "cc-pVTZ", &engine, &options()).unwrap_err();
    assert!(matches!(error, QError::Unsupported { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&MAX_PRIMITIVE_FUNCTIONS.to_string()),
        "{error}"
    );
}
