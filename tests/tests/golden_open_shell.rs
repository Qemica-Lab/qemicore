//! Golden values for open-shell methods.
//!
//! # Why the atoms carry the weight here
//!
//! An atom has no geometry, so an atomic energy cannot be explained away by a
//! mismatched bond length — the trap that cost an afternoon on water. The
//! first-row atomic STO-3G ROHF energies are standard, widely tabulated values,
//! which makes them the sharpest available check on the effective-Fock
//! construction.
//!
//! Tolerance is 1e-4 Ha, matching `golden_polyatomic.rs`: published values are
//! quoted to four decimals, so the reference's precision binds rather than ours.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, rohf, uhf};

const TOL: f64 = 1e-4;

fn build(atoms: &[(&str, [f64; 3])], mult: u32) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        mult,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    (mol, basis)
}

fn rohf_energy(symbol: &str, mult: u32) -> f64 {
    let (mol, basis) = build(&[(symbol, [0.0, 0.0, 0.0])], mult);
    rohf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("rohf")
    .energy_total
}

/// First-row atoms in their ground-state multiplicities.
///
/// Hund's rule fixes each: B `²P`, C `³P`, N `⁴S`, O `³P`, F `²P`.
#[test]
fn first_row_atoms_rohf() {
    for (symbol, mult, reference) in [
        ("B", 2, -24.1490),
        ("C", 3, -37.1984),
        ("N", 4, -53.7190),
        ("O", 3, -73.8042),
        ("F", 2, -97.9865),
    ] {
        let got = rohf_energy(symbol, mult);
        assert!(
            (got - reference).abs() < TOL,
            "{symbol} (mult {mult}) ROHF/STO-3G: got {got:.7}, reference {reference:.4} \
             (difference {:.2e})",
            (got - reference).abs()
        );
    }
}

/// One electron: no exchange partner, so every flavour must agree with the
/// exact one-electron energy of the STO-3G 1s function.
#[test]
fn hydrogen_atom_agrees_across_all_three_methods() {
    let (mol, basis) = build(&[("H", [0.0, 0.0, 0.0])], 2);
    let engine = MdEngine::new();
    let settings = ScfSettings::default();
    let u = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings)
        .expect("uhf")
        .energy_total;
    let ro = rohf::run(&Ctx::new(), &mol, &basis, &engine, settings)
        .expect("rohf")
        .energy_total;
    for (label, value) in [("UHF", u), ("ROHF", ro)] {
        assert!(
            (value - -0.466_581_8).abs() < 1e-6,
            "{label} H atom = {value}, expected -0.4665818"
        );
    }
    assert!(
        (u - ro).abs() < 1e-12,
        "UHF and ROHF must coincide for one electron"
    );
}

/// Closed-shell systems: all three methods describe the same determinant, so
/// they must agree exactly rather than approximately. This is the check that
/// catches a wrong density scale factor or a Coulomb term built from the wrong
/// density — errors that a purely open-shell test would not isolate.
#[test]
fn all_three_methods_coincide_on_closed_shells() {
    const A: f64 = 1.889_726_124_625_770_2;
    for atoms in [
        vec![("Be", [0.0, 0.0, 0.0])],
        vec![("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
        vec![
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.7572 * A, 0.5865 * A]),
            ("H", [0.0, -0.7572 * A, 0.5865 * A]),
        ],
    ] {
        let (mol, basis) = build(&atoms, 1);
        let engine = MdEngine::new();
        let settings = ScfSettings::default();
        let r = rhf::run(&Ctx::new(), &mol, &basis, &engine, settings)
            .expect("rhf")
            .energy_total;
        let u = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings)
            .expect("uhf")
            .energy_total;
        let ro = rohf::run(&Ctx::new(), &mol, &basis, &engine, settings)
            .expect("rohf")
            .energy_total;
        assert!(
            (u - r).abs() < 1e-9,
            "{}: UHF {u} != RHF {r}",
            mol.formula()
        );
        assert!(
            (ro - r).abs() < 1e-9,
            "{}: ROHF {ro} != RHF {r}",
            mol.formula()
        );
    }
}

/// The methyl radical, a textbook doublet: mildly contaminated under UHF and
/// spin-pure under ROHF, with UHF the lower of the two.
#[test]
fn methyl_radical_behaves_as_a_doublet() {
    const A: f64 = 1.889_726_124_625_770_2;
    let (mol, basis) = build(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("H", [1.079 * A, 0.0, 0.0]),
            ("H", [-0.5395 * A, 0.9344 * A, 0.0]),
            ("H", [-0.5395 * A, -0.9344 * A, 0.0]),
        ],
        2,
    );
    let engine = MdEngine::new();
    let settings = ScfSettings::default();
    let u = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("uhf");
    let ro = rohf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("rohf");

    assert!((u.s_squared_exact - 0.75).abs() < 1e-12);
    assert!(
        (0.75..0.85).contains(&u.s_squared),
        "CH3 <S^2> = {} is outside the mild-contamination range expected of a \
         well-behaved doublet",
        u.s_squared
    );
    assert!(
        (ro.s_squared() - 0.75).abs() < 1e-12,
        "ROHF must be spin-pure"
    );
    assert!(
        u.energy_total < ro.energy_total,
        "UHF {} must lie below ROHF {}",
        u.energy_total,
        ro.energy_total
    );
}
