//! Golden-value validation.
//!
//! Reference values are produced **offline** and checked in as data; PySCF and
//! Psi4 are validation oracles that never run in CI and never enter the
//! dependency tree.
//!
//! Two independent anchors, so agreement is not self-confirmation:
//!
//! 1. **R = 1.4 bohr → -1.1167143 Ha** — the round-number geometry used in the
//!    Szabo & Ostlund worked example, the standard teaching reference for
//!    H2/STO-3G.
//! 2. **R = 0.7414 Å → -1.116684 Ha** — the experimental bond length, and the
//!    value Qemica's own suite already pins. Agreeing with it keeps the two
//!    projects numerically consistent at exactly the point where they
//!    interoperate.
//!
//! # Tolerance policy
//!
//! Set *before* the first comparison: choosing tolerances
//! after seeing the output turns a validation suite into a rubber stamp.
//! For a converged SCF energy against a published value quoted to 7 figures,
//! the tolerance is 1e-6 Ha — below chemical accuracy (1.6e-3 Ha) by three
//! orders of magnitude, and loose enough to absorb the reference's own rounding.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::SOnlyEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};

/// Energy tolerance against a published reference, in Hartree. Fixed by policy.
const TOL: f64 = 1e-6;
/// Bohr per Angstrom, matching `qemicore_common::units`.
const ANGSTROM: f64 = 1.889_726_124_625_770_2;

fn h2_energy(r_bohr: f64) -> f64 {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            Atom::new("H", Point::bohr(0.0, 0.0, r_bohr)).expect("H"),
        ],
        0,
        1,
    )
    .expect("h2");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &SOnlyEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf")
    .energy_total
}

#[test]
fn h2_sto3g_rhf_at_1_4_bohr() {
    let got = h2_energy(1.4);
    let want = -1.116_714_3;
    assert!(
        (got - want).abs() < TOL,
        "H2/STO-3G RHF at R = 1.4 bohr: got {got:.10}, reference {want:.7} \
         (difference {:.2e} exceeds {TOL:e})",
        (got - want).abs()
    );
}

#[test]
fn h2_sto3g_rhf_at_experimental_geometry() {
    let got = h2_energy(0.7414 * ANGSTROM);
    let want = -1.116_684;
    assert!(
        (got - want).abs() < TOL,
        "H2/STO-3G RHF at R = 0.7414 A: got {got:.10}, reference {want:.6} \
         (difference {:.2e} exceeds {TOL:e}). This anchor is shared with Qemica; \
         a mismatch means the two projects have diverged numerically.",
        (got - want).abs()
    );
}

/// The STO-3G potential curve has its minimum near 0.712 A — shorter than the
/// experimental 0.7414 A, which is the basis set's known deficiency rather than
/// an error. Pinning it guards against a change that silently reshapes the
/// surface while leaving single-point energies intact.
#[test]
fn h2_sto3g_equilibrium_bond_length() {
    let (mut a, mut b) = (1.0_f64, 2.0_f64);
    for _ in 0..200 {
        let (m1, m2) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
        if h2_energy(m1) < h2_energy(m2) {
            b = m2;
        } else {
            a = m1;
        }
    }
    let r_angstrom = a / ANGSTROM;
    assert!(
        (r_angstrom - 0.712).abs() < 2e-3,
        "STO-3G equilibrium bond length {r_angstrom:.4} A, expected ~0.712 A"
    );
}

/// Nuclear repulsion is exactly `Z_A Z_B / R`, so it is checkable in closed form
/// — the one component of the energy that needs no reference at all.
#[test]
fn nuclear_repulsion_is_exact() {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
        ],
        0,
        1,
    )
    .expect("h2");
    assert!((mol.nuclear_repulsion().expect("vnn") - 1.0 / 1.4).abs() < 1e-15);
}
