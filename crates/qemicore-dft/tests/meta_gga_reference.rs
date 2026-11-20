//! SCAN against numbers its authors published.
//!
//! Source: J. Sun, A. Ruzsinszky and J. P. Perdew, Phys. Rev. Lett. 115,
//! 036402 (2015), read as arXiv:1504.03028v3 on 2026-10-14. Three tables and
//! one sentence of it are used:
//!
//! - **Table SIII**, exact (or accurate) exchange, correlation and
//!   exchange-correlation energies of the rare-gas atoms, in Hartree:
//!   Ne `−12.108`, `−0.391`, `−12.499`; Ar `−30.188`, `−0.723`, `−30.911`.
//! - **Table 1**, the relative errors of SCAN for those three energies, in
//!   per cent, evaluated on Hartree–Fock orbitals: Ne `0.46`, `−11.80`,
//!   `0.07`; Ar `0.25`, `−4.49`, `0.14`.
//! - The Supplementary Material's statement that `b_2c` "is fitted to
//!   `E_xc(He) = −1.068 Ha`".
//!
//! The protocol is the paper's: the functional is evaluated, not
//! self-consistently, on a Hartree–Fock density. What differs is the density
//! — theirs from Clementi–Roetti Slater-type orbitals, this one from a
//! Gaussian basis — and the brackets below are sized by that difference as
//! measured, not chosen to pass.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::scan::{Scan, ScanExchange};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

fn atom(symbol: &str) -> Molecule {
    Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
        0,
        1,
    )
    .expect("molecule")
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// One spin's Hartree–Fock density of a closed-shell atom.
fn hartree_fock(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Matrix<f64> {
    let result = rhf::run(ctx, mol, basis, &MdEngine::new(), settings()).expect("scf");
    result.density.axpy(-0.5, &result.density).expect("half")
}

/// A closed-shell atom's density is spherical, so the angular rule has
/// nothing to resolve and stays at the functional's floor; the radial rule is
/// what SCAN is sensitive to, and 500 shells leaves `6e-6` Hartree in the
/// exchange energy of argon (`1e-6` in neon) against 1200.
fn atomic_grid() -> GridSettings {
    GridSettings {
        radial: 500,
        angular_degree: 29,
        prune: true,
    }
}

fn energy(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    functional: Box<dyn Functional>,
    half: &Matrix<f64>,
) -> f64 {
    XcContribution::new(ctx, mol, basis, functional, atomic_grid())
        .expect("contribution")
        .evaluate_energy(ctx, half, half)
        .expect("energy")
}

/// Table 1, for neon and argon.
///
/// The percentages are formed exactly as the paper forms them: SCAN on a
/// Hartree–Fock density against the Table SIII reference.
///
/// Brackets, each the sum of what is known to differ:
///
/// - the table prints two decimals (`±0.005`);
/// - Table SIII prints three decimals of the reference, which is `±0.004` of a
///   per cent for neon's exchange but `±0.13` for its correlation energy
///   (`±0.0005` of `0.391`) and `±0.07` for argon's;
/// - the basis. In cc-pVTZ, as run here, neon's exchange error is `0.492`; in
///   cc-pVQZ it is `0.469` and its exchange-correlation error falls from
///   `0.108` to `0.086` — moving towards the table's `0.46` and `0.07` by
///   `0.02` per zeta. Argon does not move (`0.253`, `0.143` in both).
#[test]
fn the_rare_gas_errors_of_table_1_are_reproduced() {
    struct Row {
        symbol: &'static str,
        reference: [f64; 3],
        published: [f64; 3],
        bracket: [f64; 3],
    }
    let rows = [
        Row {
            symbol: "Ne",
            reference: [-12.108, -0.391, -12.499],
            published: [0.46, -11.80, 0.07],
            bracket: [0.04, 0.15, 0.045],
        },
        Row {
            symbol: "Ar",
            reference: [-30.188, -0.723, -30.911],
            published: [0.25, -4.49, 0.14],
            bracket: [0.01, 0.08, 0.01],
        },
    ];
    let ctx = Ctx::new();
    println!("atom  quantity   SCAN (Eh)      error %   Table 1   difference");
    for row in rows {
        let mol = atom(row.symbol);
        let basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
        let half = hartree_fock(&ctx, &mol, &basis);
        let exchange = energy(&ctx, &mol, &basis, Box::new(ScanExchange), &half);
        let total = energy(&ctx, &mol, &basis, Box::new(Scan), &half);
        let computed = [exchange, total - exchange, total];
        for (index, label) in ["E_x", "E_c", "E_xc"].into_iter().enumerate() {
            let error = 100.0 * (computed[index] - row.reference[index]) / row.reference[index];
            let difference = error - row.published[index];
            println!(
                "{:<5} {label:<8} {:>12.6}   {error:>8.3}   {:>7.2}   {difference:>+8.3}",
                row.symbol, computed[index], row.published[index]
            );
            assert!(
                difference.abs() < row.bracket[index],
                "{} {label}: {error:.3}% against the published {}%",
                row.symbol,
                row.published[index]
            );
        }
    }
}

/// `E_xc(He) = −1.068 Ha`, the number `b_2c` was fitted to.
///
/// On the Hartree–Fock/cc-pVQZ density SCAN gives `−1.0685`. The paper's
/// figure has three decimals and `b_2c = 0.0889` three figures, so the fit
/// itself is no tighter than a few times `1e-4`; the bracket is `1e-3`.
#[test]
fn the_helium_norm_is_reproduced() {
    let ctx = Ctx::new();
    let mol = atom("He");
    let basis = BasisSet::build("cc-pVQZ", &mol).expect("basis");
    let half = hartree_fock(&ctx, &mol, &basis);
    let total = energy(&ctx, &mol, &basis, Box::new(Scan), &half);
    println!("He: E_xc[SCAN] on the Hartree-Fock density = {total:.6} (paper: -1.068)");
    assert!((total + 1.068).abs() < 1e-3, "E_xc(He) = {total:.6}");
}
