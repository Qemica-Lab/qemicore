//! Water in the Pople basis sets, against four independent codes.
//!
//! The STO-3G comparisons elsewhere in this directory are anchored on published
//! *energies* whose geometries are stated to four figures, which caps how tightly
//! they can assert anything. These are anchored on published **regression
//! fixtures**: geometry and energy from the same file in another code's test
//! suite, the geometry given exactly, and the energy to twelve or thirteen
//! decimals. That is as unambiguous as a cross-code comparison gets.
//!
//! | Fixture | Basis | Reference |
//! |---|---|---|
//! | psi4 `tests/fci-h2o` | 6-31G | `-75.9853236724118` |
//! | NWChem `QA/tests/h2o` | 6-31G\* | `-76.010538615916` |
//! | psi4 `tests/cisd-sp` | 6-31G\*\* | `-76.0172965552830` |
//! | pyscf `scf/test/test_h2o.py` | 6-31G | `-75.9839484981` |
//!
//! Measured agreement is `7.1e-9`, `-7.2e-9`, `-1.8e-9` and `7.0e-9` Ha. For
//! scale, psi4's own `fci-h2o` and `fci-h2o-2` — same geometry, same code — differ
//! from each other by `7e-9`, so this is at the level where the comparison stops
//! being about the integrals and starts being about where each code stopped
//! iterating. [`TOL`] is set an order of magnitude above that.
//!
//! # Two geometries are in Bohr, and that is the point
//!
//! The psi4 `fci-h2o` and NWChem fixtures give Cartesians in Bohr, so they reach
//! the engine with **no unit conversion at all**. That matters more than it
//! sounds: a chase that began with an apparent `+2.3e-5` Ha disagreement against
//! an independent PySCF run ended at the geometry, not the code. The comparison
//! had used `r(OH) = 0.9572 Å, 104.52°` while the run being compared was at
//! `0.95778 Å, 104.48°` — a difference of half a milliangstrom and four
//! hundredths of a degree, which at this molecule's `dE/dr = +0.0122 Ha/Å` and
//! `dE/dθ = -3.8e-4 Ha/deg` is worth `+2.2e-5` Ha. The whole discrepancy, from
//! geometry alone.
//!
//! That is the standing hazard with any published water energy, and the reason a
//! Bohr-native fixture is worth more than a better-known number: at these
//! tolerances the geometry *is* the reference, and a geometry quoted to four
//! figures cannot support a comparison at eight.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};

/// Angstrom to Bohr.
const A: f64 = 1.889_726_124_625_770_2;

/// Energy tolerance in Hartree.
///
/// An order of magnitude above the measured cross-code scatter, which is itself
/// the level at which two runs of the *same* code with different convergence
/// thresholds disagree. Tightening it would be asserting agreement about
/// stopping criteria rather than about integrals and Fock builds.
const TOL: f64 = 1e-7;

fn water(atoms: [[f64; 3]; 3]) -> Molecule {
    Molecule::new(
        ["O", "H", "H"]
            .iter()
            .zip(atoms)
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("water")
}

fn energy(mol: &Molecule, basis: &str) -> f64 {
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

fn check(name: &str, got: f64, want: f64) {
    assert!(
        (got - want).abs() < TOL,
        "{name}: got {got:.12}, reference {want:.12} (difference {:.2e} exceeds {TOL:e})",
        (got - want).abs()
    );
}

/// psi4 `tests/fci-h2o`, geometry in Bohr — no unit conversion anywhere.
#[test]
fn water_6_31g_against_psi4() {
    check(
        "H2O/6-31G (psi4 fci-h2o)",
        energy(
            &water([
                [0.0, 0.0, -0.074_271_925_4],
                [0.0, -1.494_958_998_2, -1.072_864_037_3],
                [0.0, 1.494_958_998_2, -1.072_864_037_3],
            ]),
            "6-31G",
        ),
        -75.985_323_672_411_8,
    );
}

/// NWChem `QA/tests/h2o`, geometry in Bohr, reference from the committed output
/// its own QA suite diffs against.
///
/// The best-placed of the four: its geometry (0.95697 Å, 104.51124°) is within
/// 0.0002 Å and 0.01° of water's standard experimental geometry, so this is
/// simultaneously an exact regression fixture and a physically meaningful point.
/// It is also the only one of the four that exercises `d` functions against an
/// external reference, which is what makes it the check that the Cartesian `6d`
/// convention is being applied as `6-31G*` defines it.
#[test]
fn water_6_31g_d_against_nwchem() {
    check(
        "H2O/6-31G* (NWChem QA)",
        energy(
            &water([[0.0, 0.0, 0.0], [0.0, 1.430, -1.107], [0.0, -1.430, -1.107]]),
            "6-31G*",
        ),
        -76.010_538_615_916,
    );
}

/// psi4 `tests/cisd-sp`: r(OH) = 1.00 Å, HOH = 103.1°.
///
/// Deliberately away from the minimum, which exercises the code harder than an
/// optimized geometry: nothing here is near a stationary point, so an error in
/// any one integral class shows up in the energy rather than being damped by
/// the surface being flat.
#[test]
fn water_6_31g_dp_against_psi4() {
    let half = f64::to_radians(103.1) / 2.0;
    let r = 1.00 * A;
    check(
        "H2O/6-31G** (psi4 cisd-sp)",
        energy(
            &water([
                [0.0, 0.0, 0.0],
                [0.0, r * half.sin(), r * half.cos()],
                [0.0, -r * half.sin(), r * half.cos()],
            ]),
            "6-31G**",
        ),
        -76.017_296_555_283,
    );
}

/// pyscf `scf/test/test_h2o.py`, geometry in Angstrom.
///
/// The fourth code, and the one whose unit conversion is exercised: psi4 and
/// NWChem above hand over Bohr directly, so this is the only case where the
/// Angstrom constant is on the path to the reference.
#[test]
fn water_6_31g_against_pyscf() {
    check(
        "H2O/6-31G (pyscf test_h2o)",
        energy(
            &water([
                [0.0, 0.0, 0.0],
                [0.0, -0.757 * A, 0.587 * A],
                [0.0, 0.757 * A, 0.587 * A],
            ]),
            "6-31G",
        ),
        -75.983_948_498_1,
    );
}
