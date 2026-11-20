//! The entry points that existed before the supplied-interaction path keep
//! their bits.
//!
//! The values below were printed by this file's own `record` helper on the
//! tree as it stood *before* `qemicore_scf::provider` and its consumers were
//! written, and pasted in. They are not a physical reference: they pin the
//! arithmetic of `rhf::run`, `uhf::run` and `rhf::run_with` so that adding a
//! path beside them cannot move a rounding without this test saying so.
//!
//! Bits of a quadrature depend on the platform's `exp` and `pow`, so the
//! recorded values are asserted only on the platform they were recorded on
//! (aarch64 macOS). Elsewhere the test still runs every calculation and
//! checks it against its own repetition.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};
use qemicore_tensor::dense::Matrix;

fn water(charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// FNV-1a over the bit patterns of a matrix, column-major: every bit of
/// every coefficient decides the digest.
fn digest(matrices: &[&Matrix<f64>]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for matrix in matrices {
        for value in matrix.as_slice() {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// What one calculation is pinned by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pinned {
    energy: u64,
    coefficients: u64,
    iterations: u32,
}

fn restricted(result: &rhf::RhfResult) -> Pinned {
    Pinned {
        energy: result.energy_total.to_bits(),
        coefficients: digest(&[&result.coefficients]),
        iterations: result.iterations,
    }
}

fn hartree_fock() -> Pinned {
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let result = rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("rhf");
    restricted(&result)
}

fn unrestricted_cation() -> Pinned {
    let mol = water(1, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let result = uhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("uhf");
    Pinned {
        energy: result.energy_total.to_bits(),
        coefficients: digest(&[&result.alpha.coefficients, &result.beta.coefficients]),
        iterations: result.iterations,
    }
}

fn b3lyp() -> Pinned {
    let ctx = Ctx::new();
    let mol = water(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = XcContribution::new(&ctx, &mol, &basis, Box::new(B3lyp), GridSettings::coarse())
        .expect("contribution");
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    let result =
        rhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), settings, Some(&term)).expect("rks");
    restricted(&result)
}

/// The values recorded on the unmodified tree, aarch64 macOS.
///
/// All three re-recorded on 2026-11-01 for the changes of commit bfbcde0,
/// which move every SCF in the last bits: the integral kernel applies the
/// bra contraction weight at the bra step, and the default dense Fock build
/// contracts the packed integrals. Energies moved by at most four units in
/// the last place; iteration counts are unchanged.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const RECORDED: Option<[Pinned; 3]> = Some([
    Pinned {
        energy: 13_858_347_510_405_513_289,
        coefficients: 807_078_925_522_398_968,
        iterations: 8,
    },
    Pinned {
        energy: 13_858_325_897_436_161_892,
        coefficients: 14_227_037_962_120_063_035,
        iterations: 17,
    },
    Pinned {
        // Re-recorded on 2026-10-26, when the grid stopped dropping the
        // innermost points by their product weight: the coarse B3LYP energy
        // moved from -75.27538896553665 to -75.27538896561407 Eh. Re-recorded
        // again on 2026-10-31, when the Kohn-Sham SCF quadrature moved to
        // blocked GEMMs over screened on-the-fly basis values
        // (`xc/blocked.rs`): a different summation order, four units in the
        // last place of the energy.
        energy: 13_858_369_488_380_641_144,
        coefficients: 10_212_655_685_503_212_549,
        iterations: 7,
    },
]);

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
const RECORDED: Option<[Pinned; 3]> = None;

#[test]
fn the_existing_entry_points_keep_the_bits_they_had() {
    let now = [hartree_fock(), unrestricted_cation(), b3lyp()];
    println!("RHF  water/STO-3G        {:?}", now[0]);
    println!("UHF  water+/STO-3G       {:?}", now[1]);
    println!("RKS  B3LYP water/STO-3G  {:?}", now[2]);
    // A repetition is the same to the bit on any platform.
    assert_eq!(now, [hartree_fock(), unrestricted_cation(), b3lyp()]);
    if let Some(recorded) = RECORDED {
        assert_eq!(
            now, recorded,
            "an existing SCF entry point no longer produces the bits recorded before the \
             supplied-interaction path was added"
        );
    }
}
