//! Third-row atoms against published values.
//!
//! Sodium through argon, each in its ground-state multiplicity, STO-3G. These
//! are the strongest anchors available for the elements this build gained when
//! the element table moved from neon to argon: **an atom has no geometry**, so a
//! mismatch cannot be explained away as a coordinate difference, and every one
//! of them exercises the `3s` and `3p` shells that no earlier test reached.
//!
//! # Source, and its precision
//!
//! NIST **CCCBDB** Release 22 (May 2022), `https://cccbdb.nist.gov`, per-species
//! calculated-energy pages, retrieved 2026-08-13. CCCBDB prints six decimals, so
//! six decimals is what these values assert — hence [`TOL`] at `1e-6`, the same
//! policy the other golden files use and for the same reason: the tolerance is
//! set by the reference's precision, not by what the code happens to produce.
//!
//! Two traps were hit while sourcing these, both of which would have baked a
//! wrong reference into this file:
//!
//! - **CCCBDB carries two different Hartree-Fock rows, and only one of them is
//!   ROHF.** For an open-shell atom they differ, and not subtly: sulfur is
//!   `-393.130219` in the ROHF row and `-393.032672` in the row labelled
//!   "hartree fock", a gap of 0.0975 Ha. The values below are all from the ROHF
//!   row, which is what [`qemicore_scf::rohf`] computes.
//!
//!   What the *other* row is has deliberately not been guessed at here. It was
//!   initially taken for UHF, which cannot be right: UHF optimizes over a
//!   strictly larger set than ROHF, so its energy can never be **above** the
//!   ROHF energy for the same state, and `-393.032672` is 0.0975 Ha above. So it
//!   is some other quantity — a different state, a different convention, or a
//!   different geometry-free averaging — and nothing in this file asserts
//!   against it. The reason to record it at all is that reading the wrong row
//!   would have put a number here that fails by 0.1 Ha on the open-shell atoms
//!   only, which is exactly the shape of failure that gets explained away as
//!   "the open-shell path needs work".
//!
//!   Magnesium and argon are closed-shell singlets and CCCBDB lists no separate
//!   ROHF entry for them; there RHF and ROHF are the same calculation.
//! - **A truncated copy of STO-3G moves the answer at this precision.** An
//!   independent cross-check with PySCF 2.14 initially disagreed on magnesium by
//!   `6.4e-7` Ha, which is inside a tolerance one might have chosen and outside
//!   this one. The cause was PySCF's bundled STO-3G storing magnesium's
//!   outermost exponent as `0.15238` where the Basis Set Exchange gives
//!   `0.1523797659` — five significant figures against ten. Refetching from BSE
//!   removed the discrepancy entirely.
//!
//!   That is the same defect, independently, that re-vendoring found in this
//!   repository's own earlier inline table (see `qemicore_basis::library`). Two
//!   codebases rounding the same basis set in the same way, and both producing
//!   errors right at the edge of a plausible tolerance, is the argument for
//!   hash-verified vendored data in one line.
//!
//! With full-precision data the same PySCF run agrees with every value below to
//! `~3e-9`. That is recorded as context rather than asserted: it is a second
//! computation, not a second publication, and the tolerance here tracks the
//! published source.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, rohf};

/// Energy tolerance in Hartree, set by CCCBDB's printed precision.
const TOL: f64 = 1e-6;

fn atom_energy(symbol: &str, mult: u32) -> f64 {
    let mol = Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
        0,
        mult,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let settings = ScfSettings::default();
    if mult == 1 {
        rhf::run(&ctx, &mol, &basis, &engine, settings)
            .expect("rhf")
            .energy_total
    } else {
        rohf::run(&ctx, &mol, &basis, &engine, settings)
            .expect("rohf")
            .energy_total
    }
}

/// Na through Ar in their Hund's-rule ground states.
///
/// Multiplicities: Na `²S`, Mg `¹S`, Al `²P`, Si `³P`, P `⁴S`, S `³P`,
/// Cl `²P`, Ar `¹S`.
#[test]
fn third_row_atoms_against_cccbdb() {
    for (symbol, mult, reference) in [
        ("Na", 2, -159.668_211),
        ("Mg", 1, -197.007_355),
        ("Al", 2, -238.858_358),
        ("Si", 3, -285.466_211),
        ("P", 4, -336.868_769),
        ("S", 3, -393.130_219),
        ("Cl", 2, -454.542_193),
        ("Ar", 1, -521.222_881),
    ] {
        let got = atom_energy(symbol, mult);
        assert!(
            (got - reference).abs() < TOL,
            "{symbol} (mult {mult}) /STO-3G: got {got:.9}, CCCBDB {reference:.6} \
             (difference {:.2e} exceeds {TOL:e})",
            (got - reference).abs()
        );
    }
}

/// UHF is at or below ROHF, and for this atom it is exactly at it.
///
/// The first half is a theorem: UHF relaxes the constraint that ROHF imposes, so
/// it optimizes over a strictly larger set and cannot come out higher. It is
/// worth asserting on a third-row open-shell atom because that is the newest and
/// least-exercised path in this build.
///
/// The second half is an observation, pinned because it is surprising enough to
/// be worth noticing if it changes: for sulfur in STO-3G the two agree to every
/// printed digit, meaning the UHF iteration settles on the restricted solution
/// rather than finding a spin-polarized one below it. That is a statement about
/// this atom in this minimal basis, not a general property — `stability.rs`
/// already demonstrates spin-symmetry breaking where it exists — and if a future
/// change to the UHF guess or convergence finds a lower solution here, this test
/// should be updated to record the new one rather than deleted.
#[test]
fn unrestricted_sulfur_does_not_fall_below_the_restricted_solution() {
    let mol = Molecule::new(
        vec![Atom::new("S", Point::bohr(0.0, 0.0, 0.0)).expect("S")],
        0,
        3,
    )
    .expect("sulfur triplet");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let restricted = rohf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("rohf")
    .energy_total;
    let unrestricted = qemicore_scf::uhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("uhf")
    .energy_total;

    assert!(
        unrestricted <= restricted + 1e-12,
        "UHF ({unrestricted:.9}) must not be above ROHF ({restricted:.9})"
    );
    assert!(
        (unrestricted - restricted).abs() < 1e-8,
        "UHF ({unrestricted:.9}) has found a solution below ROHF \
         ({restricted:.9}), which it did not before. If that is an improvement, \
         record the new value here"
    );
}
