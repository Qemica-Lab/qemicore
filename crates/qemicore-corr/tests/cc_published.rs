//! CCSD and CCSD(T) against published numbers.
//!
//! The reference is the water molecule of the Crawford group's programming
//! projects (T. D. Crawford and co-workers, "Programming Projects", projects
//! 3–6, `github.com/CrawfordGroup/ProgrammingProjects`): STO-3G, all
//! electrons correlated, geometry in bohr
//!
//! ```text
//! O   0.000000000000  -0.143225816552   0.000000000000
//! H   1.638036840407   1.136548822547  -0.000000000000
//! H  -1.638036840407   1.136548822547  -0.000000000000
//! ```
//!
//! with the energies that project's reference outputs tabulate:
//!
//! ```text
//! E(SCF)        -74.942079928192
//! E(MP2) corr    -0.049149636120
//! E(CCSD) corr   -0.070680088376
//! E(T)           -0.000099877272
//! ```
//!
//! Those numbers come from spin-orbital codes written from Stanton, Gauss,
//! Watts and Bartlett's equations; the implementation under test is
//! spin-adapted and shares neither the formulation nor a line with them. Five
//! occupied and two virtual orbitals with non-zero singles exercise every
//! term of the singles, doubles and triples expressions at once, so agreement
//! to the digits printed is a statement about each of them.

mod cc_support;

use cc_support::{molecular, molecule, tight};
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{ccsd, triples};
use qemicore_corr::{Mp2Settings, mp2};

const E_SCF: f64 = -74.942_079_928_192;
const E_MP2: f64 = -0.049_149_636_120;
const E_CCSD: f64 = -0.070_680_088_376;
const E_T: f64 = -0.000_099_877_272;

/// Agreement on the SCF energy, in Hartree. Measured: `2.6e-8`.
///
/// Not `1e-9`, and not because of anything in the correlation treatment: the
/// native SCF itself lands in the eighth decimal of the published one. The
/// published output came from another integral code and another STO-3G
/// file; which of the two carries the rounding is not established here, and
/// the tolerance is set from what was measured rather than from what was
/// hoped. The correlation energies, which are differences, agree far better
/// than the total they are added to.
const SCF_TOL: f64 = 5e-8;

/// Agreement on the MP2 and CCSD correlation energies, in Hartree. Measured:
/// `5.7e-10` and `4.4e-10`, consistent with the same difference in the
/// reference orbitals carried to second order.
const CORRELATION_TOL: f64 = 2e-9;

/// Agreement on the `(T)` correction, in Hartree. Measured: `3.1e-12`.
const TRIPLES_TOL: f64 = 1e-10;

fn water() -> qemicore_mol::Molecule {
    molecule(
        &[
            ("O", [0.0, -0.143_225_816_552, 0.0]),
            ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ],
        0,
    )
}

#[test]
fn water_sto3g_reproduces_the_crawford_project_energies() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &water(), "STO-3G");

    // The reference underneath: a correlation energy is only as good as the
    // orbitals it was built from.
    assert!(
        (mol.scf_total - E_SCF).abs() < SCF_TOL,
        "SCF {:.12} vs {E_SCF:.12}",
        mol.scf_total
    );

    let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    println!(
        "SCF {:+.3e}  MP2 {:+.3e}  CCSD {:+.3e}  iterations {}",
        mol.scf_total - E_SCF,
        result.mp2_correlation.expect("canonical") - E_MP2,
        result.correlation - E_CCSD,
        result.iterations
    );
    // The determinant energy computed inside CCSD is the SCF's.
    assert!((result.reference_energy - mol.scf_electronic).abs() < 1e-9);
    assert!(result.canonical);
    assert!((result.mp2_correlation.expect("canonical") - E_MP2).abs() < CORRELATION_TOL);
    assert!(
        (result.correlation - E_CCSD).abs() < CORRELATION_TOL,
        "CCSD {:.12} vs {E_CCSD:.12}",
        result.correlation
    );
    assert_eq!(result.frozen_core, 0);
    assert_eq!((result.active_occupied, result.virtuals), (5, 2));

    // The first-order amplitudes' energy is MP2 by the crate's own MP2 too.
    let mp2 = mp2::run(
        &ctx,
        &mol.eri,
        &mol.coefficients,
        &mol.orbital_energies,
        mol.occupied,
        Mp2Settings::default(),
    )
    .expect("mp2");
    assert!((result.mp2_correlation.expect("canonical") - mp2.correlation).abs() < 1e-11);

    let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
    println!("(T) {:+.3e}", t.correction - E_T);
    assert!(
        (t.correction - E_T).abs() < TRIPLES_TOL,
        "(T) {:.12} vs {E_T:.12}",
        t.correction
    );
    assert!((t.correlation - (E_CCSD + E_T)).abs() < CORRELATION_TOL);
    assert_eq!(t.ccsd_correlation.to_bits(), result.correlation.to_bits());
    assert_eq!(ctx.memory().used(), 0);
}

/// A second molecule, with polarisation functions and nineteen virtual
/// orbitals: the water fixture of PySCF's regression tests — the geometry
/// and basis `tests/tests/golden_mp2.rs` already anchors MP2 on (O at the
/// origin, H at (0, ∓0.757, 0.587) Å, cc-pVDZ, all-electron).
///
/// PySCF's coupled-cluster tests (`pyscf/cc/test/`) assert, for this
/// molecule, a CCSD correlation energy of `-0.2133432312951` to eight places
/// and a `(T)` energy of `-0.003060022611584471` to nine.
///
/// Provenance, stated because it matters: both numbers were first entered
/// from memory of that suite. On 2026-10-14 the `(T)` value was read in
/// `pyscf/cc/test/test_ccsd_t.py` (`test_ccsd_t_symm`), where it stands
/// digit for digit, and the MP2 value below in `pyscf/mp/test/test_mp2.py`
/// (`test_mp2`, eight places); the CCSD value was not found in the files
/// read, so its file is still not vouched for. This implementation was
/// written and validated on the STO-3G case above before any of them was
/// compared, and reproduces `(T)` — which is computed from the converged
/// CCSD amplitudes — to `6e-14`.
/// The CCSD value differs by `2.9e-9`, inside the eight places PySCF asserts
/// and consistent with that value having been converged to PySCF's default
/// `1e-7` while this one is converged to `1e-12`.
#[test]
fn water_cc_pvdz_reproduces_the_pyscf_regression_energies() {
    const ANGSTROM: f64 = 1.889_726_124_625_770_2;
    const PYSCF_MP2: f64 = -0.204_019_967_288_338;
    const PYSCF_CCSD: f64 = -0.213_343_231_295_1;
    const PYSCF_T: f64 = -0.003_060_022_611_584_471;

    let ctx = Ctx::new();
    let mol = molecular(
        &ctx,
        &molecule(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, -0.757 * ANGSTROM, 0.587 * ANGSTROM]),
                ("H", [0.0, 0.757 * ANGSTROM, 0.587 * ANGSTROM]),
            ],
            0,
        ),
        "cc-pVDZ",
    );
    let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
    println!(
        "MP2 {:+.3e}  CCSD {:+.3e}  (T) {:+.3e}  T1 {:.5}  iterations {}",
        result.mp2_correlation.expect("canonical") - PYSCF_MP2,
        result.correlation - PYSCF_CCSD,
        t.correction - PYSCF_T,
        result.t1_diagnostic,
        result.iterations
    );
    assert_eq!((result.active_occupied, result.virtuals), (5, 19));
    // Measured: 2e-12.
    assert!((result.mp2_correlation.expect("canonical") - PYSCF_MP2).abs() < 1e-10);
    // Measured: 2.9e-9; the reference is asserted to eight places.
    assert!((result.correlation - PYSCF_CCSD).abs() < 1e-8);
    // Measured: 6e-14.
    assert!((t.correction - PYSCF_T).abs() < 1e-11);
    assert!(result.suspect_reference().is_none());
    assert_eq!(ctx.memory().used(), 0);
}
