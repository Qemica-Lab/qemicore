//! Stability analysis on real systems.
//!
//! The cases here are the ones textbooks use, because their answers are known
//! from theory rather than from a reference number: H2 is stable at equilibrium
//! and unstable to spin-symmetry breaking when stretched, and the instability
//! appears as the bond breaks. Nothing here needs a published energy to be
//! checkable, which is the same standard the open-shell tests are held to.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::{Classes, DEFAULT_THRESHOLD, StabilityMode};
use qemicore_scf::{rohf, uhf};

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| {
                Atom::new(symbol, Point::angstrom(*x, *y, *z)).expect("atom")
            })
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

fn hydrogen(distance: f64) -> Molecule {
    molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, distance])], 0, 1)
}

fn water(oh_scale: f64) -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757 * oh_scale, 0.587 * oh_scale]),
            ("H", [0.0, -0.757 * oh_scale, 0.587 * oh_scale]),
        ],
        0,
        1,
    )
}

fn settings(mode: StabilityMode) -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = mode;
    settings.max_iterations = 300;
    settings
}

fn run_rhf(mol: &Molecule, mode: StabilityMode) -> rhf::RhfResult {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    rhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings(mode)).expect("rhf")
}

fn run_uhf(mol: &Molecule, mode: StabilityMode) -> uhf::UhfResult {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    uhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings(mode)).expect("uhf")
}

/// H2 at equilibrium is a genuine minimum, in both classes of rotation.
///
/// The negative control for everything below: a checker that called things
/// unstable would fail here first.
#[test]
fn equilibrium_hydrogen_is_stable() {
    let result = run_rhf(&hydrogen(0.74), StabilityMode::Check);
    let report = result.stability.expect("a report");

    assert!(
        !report.is_unstable(DEFAULT_THRESHOLD),
        "equilibrium H2 reported unstable: internal {:e}, spin {:?}",
        report.internal,
        report.spin
    );
    assert!(report.converged, "the analysis did not converge");
}

/// Stretched H2 is the textbook RHF→UHF instability.
///
/// At long bond length the restricted determinant puts both electrons in the
/// same spatial orbital, which is ionic; the lower solution localizes one
/// electron on each atom and cannot be reached without breaking spin symmetry.
/// The analysis must see that specifically — a *spin* instability with the
/// restricted rotations still stable, because no closed-shell rotation helps.
#[test]
fn stretched_hydrogen_is_unstable_to_spin_symmetry_breaking() {
    let result = run_rhf(&hydrogen(3.0), StabilityMode::Check);
    let report = result.stability.expect("a report");

    let spin = report.spin.expect("RHF must check the spin channel");
    assert!(
        spin < -DEFAULT_THRESHOLD,
        "no spin instability found at 3 Å: {spin:e}"
    );
    assert!(
        report.internal > -DEFAULT_THRESHOLD,
        "the restricted rotations should be stable; got {:e}",
        report.internal
    );
    assert!(
        report.needs_unrestricted(DEFAULT_THRESHOLD),
        "the remedy should be to run unrestricted"
    );
}

/// The instability must switch on as the bond breaks, not be a constant of the
/// code. A checker stuck at "unstable" would pass the test above and fail here.
#[test]
fn the_instability_appears_only_once_the_bond_is_stretched() {
    let mut seen_stable = false;
    let mut seen_unstable = false;

    for distance in [0.74, 1.0, 1.5, 2.0, 3.0] {
        let report = run_rhf(&hydrogen(distance), StabilityMode::Check)
            .stability
            .expect("a report");
        let spin = report.spin.expect("spin channel");
        if spin < -DEFAULT_THRESHOLD {
            seen_unstable = true;
        } else {
            // Stability must not come back once lost: the curve crosses zero
            // once, so a stable point after an unstable one means the solver is
            // finding different modes at different geometries.
            assert!(
                !seen_unstable,
                "H2 at {distance} Å is stable again after going unstable"
            );
            seen_stable = true;
        }
    }
    assert!(
        seen_stable && seen_unstable,
        "the transition was not observed"
    );
}

/// Following an instability must land somewhere lower and stable.
///
/// Both halves matter. Lower alone could be a lucky jump; stable alone could be
/// a solution that never moved.
#[test]
fn following_an_instability_descends_to_a_stable_solution() {
    let stretched = water(2.7);

    let checked = run_uhf(&stretched, StabilityMode::Check);
    let checked_report = checked.stability.expect("a report");
    assert!(
        checked_report.is_unstable(DEFAULT_THRESHOLD),
        "the fixture is not unstable, so following it proves nothing"
    );

    let followed = run_uhf(&stretched, StabilityMode::Follow);
    let followed_report = followed.stability.expect("a report");

    assert!(
        followed.energy_total < checked.energy_total - 1e-6,
        "following gave {:.8}, not below the saddle at {:.8}",
        followed.energy_total,
        checked.energy_total
    );
    assert!(
        !followed_report.is_followable(DEFAULT_THRESHOLD),
        "the real instability survived following: {:e}",
        followed_report.internal
    );
    assert!(
        followed_report.follows > 0,
        "the report claims nothing was followed"
    );
}

/// Following removes what it can and the report keeps saying what it cannot.
///
/// Stretched water is the case: after descending past the real instability the
/// solution is stable among real *and* complex rotations, and still unstable to
/// spin flip — a non-collinear solution lies lower, and this SCF cannot reach
/// it. The value of the analysis here is precisely that it does not claim
/// otherwise.
#[test]
fn a_followed_solution_can_remain_unstable_in_a_class_that_cannot_be_followed() {
    let followed = run_uhf(&water(2.7), StabilityMode::Follow);
    let report = followed.stability.expect("a report");

    assert!(
        !report.is_followable(DEFAULT_THRESHOLD),
        "the real instability should be gone: {:e}",
        report.internal
    );
    let spin_flip = report.spin_flip.expect("the spin-flip class was checked");
    assert!(
        spin_flip < -DEFAULT_THRESHOLD,
        "expected a surviving spin-flip instability, got {spin_flip:e}"
    );
    assert!(
        report.is_unstable(DEFAULT_THRESHOLD),
        "the report must still call this solution unstable"
    );
    assert_eq!(report.worst().0, "spin-flip", "the worst class is misnamed");
}

/// A spin-polarized solution must have an exact spin-flip zero mode.
///
/// Its energy does not depend on which way the total spin points, so rotating
/// every spin together costs nothing — a Goldstone mode of the broken spin-
/// rotation symmetry. The eigenvalue is therefore zero by symmetry, not by
/// numerical accident, and it must land far below the instability threshold
/// without crossing it.
///
/// This is the sharpest available check on the spin-flip Hessian: an error in
/// its factor, sign or exchange contraction would move this eigenvalue off zero.
#[test]
fn a_spin_polarized_solution_has_a_spin_flip_goldstone_mode() {
    let systems = [
        (
            "O2 triplet",
            molecule(&[("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.208])], 0, 3),
        ),
        (
            "CN doublet",
            molecule(&[("C", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 1.172])], 0, 2),
        ),
    ];
    for (name, mol) in systems {
        let result = run_uhf(&mol, StabilityMode::Check);
        assert!(
            result.spin_contamination().abs() > 1e-6 || result.s_squared > 0.1,
            "{name}: not spin polarized, so there is no symmetry to break"
        );
        let spin_flip = result
            .stability
            .expect("a report")
            .spin_flip
            .expect("the spin-flip class was checked");
        assert!(
            spin_flip.abs() < 1e-6,
            "{name}: the Goldstone mode is at {spin_flip:e}, not zero"
        );
        assert!(
            spin_flip > -DEFAULT_THRESHOLD,
            "{name}: a zero mode was misreported as an instability"
        );
    }
}

/// A closed-shell solution has no such mode: nothing is broken, so nothing is
/// free. Without this the test above would pass on a Hessian that returned zero
/// for everything.
#[test]
fn a_closed_shell_solution_has_no_goldstone_mode() {
    let report = run_rhf(&water(1.0), StabilityMode::Check)
        .stability
        .expect("a report");
    let spin_flip = report.spin_flip.expect("checked");
    assert!(
        spin_flip > 0.1,
        "a closed-shell singlet should have no soft spin-flip mode; got {spin_flip:e}"
    );
}

/// Switching a class off must remove it from the report, not silently answer it.
#[test]
fn unchecked_classes_are_absent_rather_than_assumed_stable() {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Check;
    settings.stability.classes = Classes::real_only();
    settings.max_iterations = 300;

    let mol = hydrogen(3.0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let report = rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings)
        .expect("rhf")
        .stability
        .expect("a report");

    assert!(report.complex.is_none(), "complex was reported unasked");
    assert!(report.spin_flip.is_none(), "spin flip was reported unasked");
    assert!(
        report.spin.is_some(),
        "the real classes were asked for and must be present"
    );
}

/// Following must be inert where there is nothing to follow.
///
/// Same guarantee the second-order rescue carries: a feature that only acts on
/// broken cases must leave working ones bit-for-bit alone.
#[test]
fn following_changes_nothing_on_a_stable_system() {
    let checked = run_rhf(&water(1.0), StabilityMode::Check);
    let followed = run_rhf(&water(1.0), StabilityMode::Follow);

    assert_eq!(
        checked.energy_total.to_bits(),
        followed.energy_total.to_bits(),
        "following moved a stable result: {:.17} vs {:.17}",
        checked.energy_total,
        followed.energy_total
    );
    assert_eq!(followed.stability.expect("report").follows, 0);
}

/// Switching the analysis off must not change the energy, only the reporting.
#[test]
fn switching_the_analysis_off_leaves_the_energy_alone() {
    let off = run_rhf(&water(1.0), StabilityMode::Off);
    let checked = run_rhf(&water(1.0), StabilityMode::Check);

    assert!(off.stability.is_none(), "analysis ran when switched off");
    assert_eq!(
        off.energy_total.to_bits(),
        checked.energy_total.to_bits(),
        "the analysis perturbed the energy it was only supposed to inspect"
    );
}

/// A UHF solution that has collapsed onto the restricted one must be caught.
///
/// This is the case that motivated the module: stretched water converged in 7
/// iterations with a clean residual, and its energy matched ROHF to every digit
/// because the spin polarization had never developed. No convergence diagnostic
/// could see it.
#[test]
fn a_uhf_solution_that_collapsed_onto_rhf_is_reported_unstable() {
    let stretched = water(2.7);
    let unrestricted = run_uhf(&stretched, StabilityMode::Check);
    let restricted = run_rhf(&stretched, StabilityMode::Off);

    assert!(
        (unrestricted.energy_total - restricted.energy_total).abs() < 1e-8,
        "the fixture no longer collapses: UHF {:.8} vs RHF {:.8}",
        unrestricted.energy_total,
        restricted.energy_total
    );
    assert!(
        unrestricted.spin_contamination().abs() < 1e-6,
        "a collapsed solution should show no spin contamination"
    );
    assert!(
        unrestricted
            .stability
            .expect("report")
            .is_unstable(DEFAULT_THRESHOLD),
        "the collapse went unreported — the exact failure this module exists for"
    );
}

fn run_rohf(mol: &Molecule, mode: StabilityMode) -> rohf::RohfResult {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    rohf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings(mode)).expect("rohf")
}

fn dioxygen(distance: f64) -> Molecule {
    molecule(&[("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, distance])], 0, 3)
}

/// ROHF gets the same analysis as the other flavours.
///
/// It used to be excluded on the grounds that its effective Fock matrix has
/// convention-dependent diagonal blocks. That is true of the operator and not of
/// the energy: `E(κ)` is an ordinary function of the orbital rotations, and its
/// curvature is unambiguous as long as the Hessian is built from `F_α` and
/// `F_β` rather than from the effective operator.
#[test]
fn rohf_reports_every_class() {
    let report = run_rohf(&dioxygen(1.208), StabilityMode::Check)
        .stability
        .expect("a report");

    assert!(
        report.complex.is_some(),
        "the complex class was not checked"
    );
    assert!(
        report.spin_flip.is_some(),
        "the spin-flip class was not checked"
    );
    // `spin` is absent by design: "is UHF lower" is a gradient question here,
    // not a curvature one, and it is answered by running UHF.
    assert!(report.spin.is_none(), "ROHF should not report a spin class");
    assert!(report.converged, "the analysis did not converge");
}

/// O2 at equilibrium is a ROHF saddle point, and following it descends.
#[test]
fn rohf_finds_and_follows_a_real_instability() {
    let checked = run_rohf(&dioxygen(1.208), StabilityMode::Check);
    let report = checked.stability.expect("a report");
    assert!(
        report.is_followable(DEFAULT_THRESHOLD),
        "the fixture is not really unstable: internal {:e}",
        report.internal
    );

    let followed = run_rohf(&dioxygen(1.208), StabilityMode::Follow);
    let after = followed.stability.expect("a report");
    assert!(
        followed.energy_total < checked.energy_total - 1e-6,
        "following gave {:.8}, not below the saddle at {:.8}",
        followed.energy_total,
        checked.energy_total
    );
    assert!(
        !after.is_followable(DEFAULT_THRESHOLD),
        "the real instability survived: {:e}",
        after.internal
    );
    assert!(after.follows > 0, "the report claims nothing was followed");
}

/// UHF must still sit at or below the followed ROHF solution.
///
/// Following makes ROHF better, and it cannot make it better than the method
/// that has strictly more freedom. A violation would mean one of the two had
/// descended somewhere it should not.
#[test]
fn a_followed_rohf_solution_stays_above_uhf() {
    let restricted = run_rohf(&dioxygen(1.208), StabilityMode::Follow);
    let unrestricted = run_uhf(&dioxygen(1.208), StabilityMode::Follow);
    assert!(
        unrestricted.energy_total <= restricted.energy_total + 1e-9,
        "UHF {:.8} is above the followed ROHF {:.8}",
        unrestricted.energy_total,
        restricted.energy_total
    );
}

/// A spin-flip instability is reported and not followed, because ROHF cannot
/// reach the solution it names.
#[test]
fn rohf_reports_an_unfollowable_spin_flip_instability() {
    let mol = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 0, 2);
    let checked = run_rohf(&mol, StabilityMode::Check);
    let followed = run_rohf(&mol, StabilityMode::Follow);

    let report = checked.stability.expect("a report");
    let spin_flip = report.spin_flip.expect("checked");
    assert!(
        spin_flip < -DEFAULT_THRESHOLD,
        "expected a spin-flip instability on OH, got {spin_flip:e}"
    );
    assert!(
        !report.is_followable(DEFAULT_THRESHOLD),
        "this case should have no followable instability"
    );
    assert_eq!(
        followed.energy_total.to_bits(),
        checked.energy_total.to_bits(),
        "an unfollowable instability must leave the energy untouched"
    );
}

/// The OH ground state has a degenerate open shell, so rotating the hole between
/// the two π orbitals costs nothing: an exact zero mode among *real* rotations.
///
/// It must land well below the instability threshold without crossing it —
/// a symmetry zero misreported as an instability would send every ²Π radical
/// down a pointless follow.
#[test]
fn a_degenerate_open_shell_gives_a_real_zero_mode() {
    let mol = molecule(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.97])], 0, 2);
    let report = run_rohf(&mol, StabilityMode::Check)
        .stability
        .expect("a report");
    assert!(
        report.internal.abs() < 1e-9,
        "expected a zero mode from the ²Π degeneracy, got {:e}",
        report.internal
    );
    assert!(
        !report.is_followable(DEFAULT_THRESHOLD),
        "a symmetry zero was mistaken for an instability"
    );
}
