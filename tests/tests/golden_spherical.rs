//! Spherical (pure) basis sets against published references.
//!
//! The Cartesian-to-pure transformation is the change these exist to validate,
//! and validating it needs care, because **the obvious test cannot see half the
//! bug**. A transform that is wrong but still a nonsingular recombination
//! *within* the correct span leaves the variational energy bitwise unchanged —
//! the SCF orthogonalizes through the overlap regardless — and corrupts only
//! orbitals, populations and exported files.
//!
//! So correctness is established in three independent places, and this file is
//! the last of them:
//!
//! 1. `qemicore_basis::ordering` proves `Tᵀ S T = I` and that every column is
//!    annihilated by the Laplacian — the matrix is orthonormal, and spans the
//!    right subspace rather than one still carrying an `r²` contaminant.
//! 2. `qemicore-ints` proves the *kernel* applies it: a pure `d` shell's
//!    self-overlap is the identity where a Cartesian one carries
//!    `⟨d_xx|d_yy⟩ = 1/3`. `qemicore-dft` proves the grid path applies the same
//!    matrix, by rebuilding the overlap numerically from AO values.
//! 3. Here: total energies against another code, which is the only thing that
//!    can catch all three of those agreeing on the *same* wrong convention.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};

const A: f64 = 1.889_726_124_625_770_2;

/// Energy tolerance in Hartree.
///
/// The measured agreement on the anchor below is `1.4e-11`, which is where two
/// codes stop differing about integrals and start differing about convergence
/// thresholds. `1e-8` leaves three orders of headroom without being loose enough
/// to admit anything structural.
const TOL: f64 = 1e-8;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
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

/// BH at R = 1.0 Å, from psi4's `tests/scf1`.
fn borane() -> Molecule {
    molecule(&[("B", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, A])])
}

/// **The anchor: BH / cc-pVQZ against psi4, exercising every `l` up to `g`.**
///
/// psi4 `tests/scf1` states `refenergy = -25.10354689562797` for RHF/cc-pVQZ at
/// this geometry — fourteen digits, with the geometry in the same file.
///
/// It is the strongest fixture available for this feature. cc-pVQZ on boron is
/// `5s4p3d2f1g`: the transformation is exercised at `l = 2, 3, 4` simultaneously
/// — 5, 7 and 9 pure functions against 6, 10 and 15 Cartesian ones — and a
/// transform correct at `d` but wrong at `f` or `g` (a plausible outcome for a
/// hand-transcribed coefficient table) fails here and nowhere else in the suite.
///
/// Measured difference: `1.4e-11` Ha.
///
/// **`#[ignore]`d, and run in release by the `golden` workflow.** 85 basis
/// functions against a dense `n⁴` ERI array is 640 s unoptimized and a few
/// seconds optimized; leaving it in the default debug run would make
/// `cargo test` unusable for everything else. The `correlation_consistent_*`
/// tests below stay in the default run and would catch a convention regression
/// long before this does.
#[test]
#[ignore = "85 basis functions; run in release via the golden workflow"]
fn borane_cc_pvqz_against_psi4() {
    let mol = borane();
    let basis = BasisSet::build("cc-pVQZ", &mol).expect("basis");
    // 85 = B(5s4p3d2f1g = 5+12+15+14+9 = 55) + H(4s3p2d1f = 4+9+10+7 = 30).
    // The Cartesian counts would give 60 and 34, so this alone distinguishes the
    // two conventions before a single integral is computed.
    assert_eq!(
        basis.n_functions(),
        85,
        "cc-pVQZ BH must have 85 spherical functions; 94 would mean Cartesian"
    );

    let got = energy(&mol, "cc-pVQZ");
    let want = -25.103_546_895_627_97;
    assert!(
        (got - want).abs() < TOL,
        "BH/cc-pVQZ: got {got:.12}, psi4 tests/scf1 {want:.12} \
         (difference {:.2e} exceeds {TOL:e})",
        (got - want).abs()
    );
}

/// The nuclear repulsion psi4 states for the same fixture.
///
/// Independent of the basis set entirely, so it separates "the geometry is the
/// one psi4 used" from "the electronic structure agrees" — if this fails, the
/// energy comparison above was never meaningful.
#[test]
fn the_borane_geometry_is_the_one_psi4_used() {
    let got = borane().nuclear_repulsion().expect("finite geometry");
    let want = 2.645_886_053_3;
    // 1.2e-9 apart, and the residual is not the code: it is the Bohr radius.
    // psi4's fixture predates CODATA 2018 and uses 0.529_177_210_67 Å where
    // `qemicore_common::units` uses 0.529_177_210_903. Five over that difference
    // is exactly the gap seen. So this is as tight as a cross-code geometry
    // comparison can be without agreeing on a revision of a physical constant,
    // and the energy above still agrees two orders better than this bound —
    // which is the useful thing to know about it.
    assert!(
        (got - want).abs() < 1e-8,
        "nuclear repulsion {got:.10}, psi4 states {want:.10}"
    );
}

/// Function counts for the correlation-consistent family, spherical.
///
/// The counts are a property of the convention, not of the integrals, so this
/// fails instantly and unambiguously if a set is loaded Cartesian — before any
/// energy is computed and without needing a reference value.
#[test]
fn correlation_consistent_sets_are_spherical() {
    // Water: O then two H.
    let water = molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.43, 1.1]),
        ("H", [0.0, -1.43, 1.1]),
    ]);
    for (basis, pure, cartesian) in [
        // O: 3s2p1d = 14 pure (15 cart); H: 2s1p = 5 (5).
        ("cc-pVDZ", 24, 25),
        // O: 4s3p2d1f = 30 pure (35 cart); H: 3s2p1d = 14 (15).
        ("cc-pVTZ", 58, 65),
    ] {
        let built = BasisSet::build(basis, &water).expect("basis");
        assert_eq!(
            built.n_functions(),
            pure,
            "{basis} water: {} functions; {cartesian} would mean the file's \
             `harmonic` key was ignored",
            built.n_functions()
        );
    }
}

/// A spherical basis lowers the energy as the family is climbed.
///
/// The cc-pVXZ sets are not strict supersets of one another, so this is an
/// empirical regularity rather than a theorem — but it is the regularity the
/// whole family is designed around, and a transform that was wrong at one `l`
/// would be very unlikely to preserve it. Recorded values, since the DZ and TZ
/// rungs have no published fixture here. QZ is left out because it is the
/// expensive one; the anchor above covers it.
#[test]
fn the_correlation_consistent_ladder_descends() {
    let mol = borane();
    let dz = energy(&mol, "cc-pVDZ");
    let tz = energy(&mol, "cc-pVTZ");
    assert!(dz > tz, "BH: DZ {dz:.9} must be above TZ {tz:.9}");
    // Pinned, so a change that moves them announces itself.
    assert!((dz - -25.092_390_265).abs() < 1e-7, "{dz:.12}");
    assert!((tz - -25.101_748_386).abs() < 1e-7, "{tz:.12}");
}
