//! What holds across basis sets, independently of any published number.
//!
//! The other golden files check computed energies against literature values.
//! This one checks relations that are true *by construction* — a strictly
//! larger basis cannot give a higher variational energy, a basis set's function
//! count follows from its definition, a non-interacting pair is exactly twice a
//! monomer. Each is a theorem, so each is asserted at a tolerance set by
//! floating-point arithmetic rather than by reference precision.
//!
//! # Why relations rather than more reference energies
//!
//! Vendoring a basis set is where a silent, plausible error enters most easily:
//! the numbers are never inspected, they are wrong by an amount that looks like
//! a method error, and a converged energy is produced either way. A literature
//! comparison catches that only where a literature value with an unambiguous
//! geometry exists, and STO-3G aside, most published energies come with a
//! geometry stated to fewer digits than the comparison needs.
//!
//! The relations below need no reference at all, and between them they exercise
//! every part of a newly vendored file: that its shells were split correctly
//! (function counts), that its exponents and coefficients form a sensible
//! contraction (variational ordering — a mangled basis is *higher*, not lower),
//! and that its two-centre integrals vanish at distance (additivity).

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, rohf};

const A: f64 = 1.889_726_124_625_770_2;

/// Every orbital basis set this build vendors.
/// Orbital basis sets. The `cc-pV[DTQ]Z-RIFIT` and `def2-universal-JKFIT` sets
/// are deliberately absent: they are auxiliary sets for density fitting, so running
/// a calculation in one would be
/// using a basis nobody fitted for that.
const VENDORED: [&str; 17] = [
    "STO-3G",
    "3-21G",
    "6-31G",
    "6-31G*",
    "6-31G**",
    "6-311G**",
    "6-311++G**",
    "cc-pVDZ",
    "cc-pVTZ",
    "cc-pVQZ",
    "cc-pV5Z",
    "aug-cc-pVDZ",
    "aug-cc-pVTZ",
    "def2-SVP",
    "def2-TZVP",
    "def2-TZVPP",
    "def2-QZVP",
];

fn molecule(atoms: &[(&str, [f64; 3])], mult: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        mult,
    )
    .expect("molecule")
}

fn rhf_energy(mol: &Molecule, basis: &str) -> f64 {
    let basis = BasisSet::build(basis, mol).expect("basis");
    rhf::run(
        &Ctx::new(),
        mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf")
    .energy_total
}

fn rohf_energy(mol: &Molecule, basis: &str) -> f64 {
    let basis = BasisSet::build(basis, mol).expect("basis");
    rohf::run(
        &Ctx::new(),
        mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf")
    .energy_total
}

/// Water at the standard experimental geometry, in Bohr.
fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.117_300 * A]),
            ("H", [0.0, 0.757_200 * A, -0.469_200 * A]),
            ("H", [0.0, -0.757_200 * A, -0.469_200 * A]),
        ],
        1,
    )
}

/// Every vendored basis set runs a real molecule to convergence.
///
/// The list is spelled out here rather than read from
/// `qemicore_basis::library::available_bases`, deliberately: a test that
/// enumerates the registry passes the moment a new basis is added to it, which
/// is exactly when someone should have to look at this file. The mismatch is the
/// notification.
#[test]
fn every_vendored_basis_runs_a_molecule() {
    let names = qemicore_basis::library::available_bases();
    // H2, not water. The dense ERI array is `nbf⁴`, and water in cc-pVQZ is 115
    // functions — 1.4 GB and minutes of unoptimized arithmetic, for a test whose
    // question is "does this basis reach an energy at all". H2 in the same set is
    // 60 functions and the question is unchanged. The *accuracy* of the large
    // sets is `golden_spherical.rs`'s job, in release.
    let h2 = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 1);
    for basis in VENDORED {
        let energy = rhf_energy(&h2, basis);
        assert!(energy.is_finite(), "{basis}: non-finite energy");
        assert!(
            energy < -1.0 && energy > -1.4,
            "{basis}: H2 at {energy:.6} Ha is not an H2 energy"
        );
    }
    // Every registered spelling resolves — including the folded aliases a user
    // never sees, which is where a typo in the registry would hide. Building the
    // basis is the whole check; no integral is computed.
    let spellings = qemicore_basis::library::accepted_spellings();
    for name in spellings.iter().chain(&names) {
        let mol = molecule(&[("C", [0.0, 0.0, 0.0])], 3);
        BasisSet::build(name, &mol).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    assert_eq!(
        names.len(),
        VENDORED.len() + 5,
        "the registry lists {names:?}; VENDORED holds the orbital sets, plus five\n         auxiliary sets (cc-pV[DTQ5]Z-RIFIT, def2-universal-JKFIT) that are not run as\n         an orbital basis"
    );
    assert_eq!(spellings.len(), 33, "spellings: {spellings:?}");
}

/// **The variational check, and the sharpest test of a newly vendored file.**
///
/// `6-31G*` is `6-31G` plus a `d` shell on every heavy atom; `6-31G**` is
/// `6-31G*` plus a `p` shell on every hydrogen. The added functions are pure
/// additions — the `s` and `p` exponents and coefficients are the same numbers —
/// so each set spans a strict superset of the previous one's space. The
/// Rayleigh–Ritz principle then says the RHF minimum cannot go *up*.
///
/// That makes this a theorem, not an observation, and it fails loudly for the
/// realistic ways a vendored file goes wrong: a coefficient column paired with
/// the wrong angular momentum, a general contraction split into the wrong number
/// of shells, an exponent transposed with its coefficient. All of them produce a
/// worse variational space, and a worse space is a *higher* energy.
///
/// It says nothing about STO-3G, which is not a subset of 6-31G — different
/// exponents entirely — so that one is checked by the literature values in
/// `golden_polyatomic.rs` instead.
#[test]
fn adding_polarization_functions_can_only_lower_the_energy() {
    // Slack for arithmetic only: these are the same integrals plus more, so the
    // inequality is exact in exact arithmetic.
    const SLACK: f64 = 1e-10;

    let mol = water();
    let plain = rhf_energy(&mol, "6-31G");
    let d = rhf_energy(&mol, "6-31G*");
    let dp = rhf_energy(&mol, "6-31G**");
    assert!(
        d <= plain + SLACK,
        "6-31G* ({d:.10}) must not be above 6-31G ({plain:.10})"
    );
    assert!(
        dp <= d + SLACK,
        "6-31G** ({dp:.10}) must not be above 6-31G* ({d:.10})"
    );

    // ...and the improvements are real rather than a numerical tie, which is
    // what would happen if the added shells were dropped on the floor.
    assert!(
        plain - d > 1e-3,
        "polarization on oxygen bought only {:.2e} Ha; the d shell is probably \
         not reaching the calculation",
        plain - d
    );
    assert!(
        d - dp > 1e-3,
        "polarization on hydrogen bought only {:.2e} Ha",
        d - dp
    );
}

/// Function counts follow from each basis set's published definition.
///
/// Split-valence structure is exactly what the converter has to get right when
/// it expands a fused `SP` block into two shells, and a miscount here reindexes
/// every matrix downstream. Carbon and sodium between them cover both the
/// second and third rows, and hydrogen covers the polarization asymmetry that
/// distinguishes `6-31G*` from `6-31G**`.
#[test]
fn function_counts_match_the_published_definitions() {
    let cases: &[(&str, &str, u32, usize)] = &[
        // STO-3G is minimal: one function per occupied atomic orbital.
        ("H", "STO-3G", 2, 1),  // 1s
        ("C", "STO-3G", 3, 5),  // 1s 2s 2p
        ("Na", "STO-3G", 2, 9), // 1s 2s 2p 3s 3p
        ("Ar", "STO-3G", 1, 9), // 1s 2s 2p 3s 3p
        // 6-31G splits the valence in two; the core stays single.
        ("H", "6-31G", 2, 2),   // 1s 1s'
        ("C", "6-31G", 3, 9),   // 1s | 2s 2p | 2s' 2p'
        ("Na", "6-31G", 2, 13), // 1s 2s 2p | 3s 3p | 3s' 3p'
        // 6-31G* adds six Cartesian d functions to heavy atoms only.
        ("H", "6-31G*", 2, 2),
        ("C", "6-31G*", 3, 15),
        ("Na", "6-31G*", 2, 19),
        // 6-31G** adds three p functions to hydrogen as well.
        ("H", "6-31G**", 2, 5),
        ("C", "6-31G**", 3, 15),
        // Diffuse s/p on H; diffuse s/p/d on first-row heavy atoms.
        ("H", "aug-cc-pVDZ", 2, 9),
        ("C", "aug-cc-pVDZ", 3, 23),
        ("O", "aug-cc-pVDZ", 3, 23),
        ("Ar", "aug-cc-pVDZ", 1, 27),
        // The 2026-10-29 families, each count equal to PySCF 2.13's for the
        // same element, basis and convention. 3-21G: split valence, Cartesian
        // d from Sc on (Br [5s4p2d], 6d).
        ("H", "3-21G", 2, 2),
        ("C", "3-21G", 3, 9),
        ("Br", "3-21G", 2, 23),
        // 6-311G**: spherical d on Li-Ne, Cartesian d on Na-Ar (S 6d).
        ("H", "6-311G**", 2, 6),
        ("O", "6-311G**", 3, 18),
        ("S", "6-311G**", 3, 27),
        ("H", "6-311++G**", 2, 7),
        ("O", "6-311++G**", 3, 22),
        ("Cl", "6-311++G**", 2, 31),
        // Karlsruhe triple zeta with two polarization sets, and quadruple zeta.
        ("H", "def2-TZVPP", 2, 14),
        ("O", "def2-TZVPP", 3, 31),
        ("Fe", "def2-TZVPP", 5, 64),
        ("H", "def2-QZVP", 2, 30),
        ("O", "def2-QZVP", 3, 57),
        ("H", "aug-cc-pVTZ", 2, 23),
        ("O", "aug-cc-pVTZ", 3, 46),
        ("Fe", "aug-cc-pVTZ", 5, 93),
    ];
    for (symbol, basis, mult, want) in cases {
        let mol = molecule(&[(symbol, [0.0, 0.0, 0.0])], *mult);
        let built = BasisSet::build(basis, &mol).expect("basis");
        assert_eq!(
            built.n_functions(),
            *want,
            "{symbol}/{basis}: {} functions, expected {want}",
            built.n_functions()
        );
    }
}

/// The `d` shell of `6-31G*` is Cartesian, which is six functions and not five.
///
/// This is the one place the harmonic convention is observable from outside the
/// basis crate, and it is worth pinning here rather than only in a unit test:
/// the day a spherical basis is vendored and the transform lands, five is the
/// answer for *that* file and six must still be the answer for this one.
#[test]
fn pople_d_shells_are_cartesian() {
    let carbon = molecule(&[("C", [0.0, 0.0, 0.0])], 3);
    let basis = BasisSet::build("6-31G*", &carbon).expect("basis");
    let d = basis
        .shells
        .iter()
        .find(|s| s.l == 2)
        .expect("6-31G* carbon has a d shell");
    assert_eq!(
        d.size(),
        6,
        "6-31G* is the 6d convention; five would mean a spherical transform \
         reached a Cartesian file"
    );
}

/// Two atoms far apart are exactly twice one atom.
///
/// Every two-centre integral over the third-row `3s` and `3p` shells is still
/// computed at this separation and must come out negligible rather than merely
/// small. Unlike a published energy this has no geometry ambiguity and no
/// reference precision to argue about, which is what makes it a good check on
/// element data the literature comparisons do not reach.
#[test]
fn distant_argon_atoms_do_not_interact() {
    let monomer = rhf_energy(&molecule(&[("Ar", [0.0, 0.0, 0.0])], 1), "STO-3G");
    for separation in [30.0, 60.0] {
        let dimer = rhf_energy(
            &molecule(
                &[("Ar", [0.0, 0.0, 0.0]), ("Ar", [0.0, 0.0, separation])],
                1,
            ),
            "STO-3G",
        );
        let deviation = (dimer - 2.0 * monomer).abs();
        assert!(
            deviation < 1e-9,
            "Ar2 at R = {separation} bohr: {dimer:.10} vs 2 x monomer {:.10} \
             (deviation {deviation:.2e})",
            2.0 * monomer
        );
    }
}

/// Every third-row element converges, in its ground-state multiplicity.
///
/// A coverage test rather than an accuracy one: it is what fails if a `.qbas`
/// element block is malformed, if the SAD guess cannot build a configuration
/// for the element, or if the `3s`/`3p` shells never reach the integral engine.
/// The energies themselves are checked against references in
/// `golden_third_row.rs`.
#[test]
fn every_third_row_element_converges() {
    for (symbol, mult) in [
        ("Na", 2),
        ("Mg", 1),
        ("Al", 2),
        ("Si", 3),
        ("P", 4),
        ("S", 3),
        ("Cl", 2),
        ("Ar", 1),
    ] {
        let mol = molecule(&[(symbol, [0.0, 0.0, 0.0])], mult);
        let energy = if mult == 1 {
            rhf_energy(&mol, "STO-3G")
        } else {
            rohf_energy(&mol, "STO-3G")
        };
        assert!(energy.is_finite(), "{symbol}: non-finite energy");
        // Two hydrogenic bounds, which is all this test claims to check — the
        // accuracy lives in the reference comparisons elsewhere. Below: `Z`
        // electrons in the `1s` level of charge `Z`, with electron repulsion and
        // the Pauli principle both switched off, is `-Z³/2`, and both of those
        // raise the energy. Above: a single `1s` pair is `-Z²`, and the
        // remaining electrons can only lower it further. Between them they catch
        // an energy that is positive, zero, or out by an order of magnitude,
        // which is what a mangled element block produces.
        let z = f64::from(qemicore_mol::element::atomic_number(symbol).expect("Z"));
        assert!(
            energy > -z * z * z / 2.0 && energy < -z * z,
            "{symbol}: {energy:.6} Ha is outside the hydrogenic bounds \
             ({:.1}, {:.1})",
            -z * z * z / 2.0,
            -z * z
        );
    }
}
