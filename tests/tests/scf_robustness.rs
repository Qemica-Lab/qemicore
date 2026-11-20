//! Convergence-reliability tests.
//!
//! The *convergence-reliability* metric is distinct from accuracy:
//! the fraction of hard cases that reach the correct SCF solution, not merely
//! *a* converged one. These are the seeds of that suite.
//!
//! The distinction is not academic. SCF is a fixed-point iteration with several
//! fixed points; convergence checks confirm stationarity and say nothing about
//! which stationary point was found. A wrong-branch result is fully converged,
//! silent, and can be wrong by hundreds of millihartree.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::{rohf, uhf};

const A: f64 = 1.889_726_124_625_770_2;

fn run(atoms: &[(&str, [f64; 3])], guess: InitialGuess) -> rhf::RhfResult {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = ScfSettings {
        guess,
        max_iterations: 200,
        ..Default::default()
    };
    rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings).expect("scf")
}

fn n2(bond_angstrom: f64) -> Vec<(&'static str, [f64; 3])> {
    vec![("N", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, bond_angstrom * A])]
}

/// The regression that motivated the GWH guess.
///
/// With the bare core Hamiltonian, N2 at 1.098 A converged cleanly — residual
/// 3e-10, no warning — to `-106.767` Ha, which is 0.73 Ha above the solution GWH
/// finds. Nothing in the convergence machinery noticed, because the wrong answer
/// *was* a converged stationary point.
#[test]
fn gwh_finds_a_lower_n2_solution_than_the_core_guess() {
    let core = run(&n2(1.098), InitialGuess::Core);
    let gwh = run(&n2(1.098), InitialGuess::Gwh);

    assert!(
        core.residual < 1e-8,
        "the core guess does converge — that is the point"
    );
    assert!(gwh.residual < 1e-8);
    assert!(
        gwh.energy_total < core.energy_total - 0.5,
        "GWH {:.6} should be far below the core-guess branch {:.6}",
        gwh.energy_total,
        core.energy_total
    );
}

/// A potential energy curve must be smooth. Branch hopping shows up as a kink
/// long before anyone thinks to check an absolute energy, which makes this a
/// cheap and general detector of the failure above.
#[test]
fn the_n2_potential_curve_is_smooth() {
    let energies: Vec<f64> = (0..9)
        .map(|i| run(&n2(0.95 + 0.05 * f64::from(i)), InitialGuess::Gwh).energy_total)
        .collect();

    // Second differences stay small on a smooth curve sampled this finely.
    for window in energies.windows(3) {
        let curvature = (window[2] - 2.0 * window[1] + window[0]).abs();
        assert!(
            curvature < 0.05,
            "kink in the N2 curve: second difference {curvature:.4} Ha across {energies:?}"
        );
    }

    // And it must actually have a minimum in the sampled range.
    let minimum = energies.iter().copied().fold(f64::MAX, f64::min);
    assert!(
        minimum < energies[0] && minimum < energies[energies.len() - 1],
        "no bound minimum found on the N2 curve"
    );
}

/// Whichever guess is used, a converged result must be the *same* result.
/// Where two guesses converge to different energies, at most one is the ground
/// state — so agreement is a necessary condition for trusting either.
#[test]
fn guesses_agree_on_well_behaved_systems() {
    let methane = {
        let r = 1.086 * A / 3.0_f64.sqrt();
        vec![
            ("C", [0.0, 0.0, 0.0]),
            ("H", [r, r, r]),
            ("H", [r, -r, -r]),
            ("H", [-r, r, -r]),
            ("H", [-r, -r, r]),
        ]
    };
    for system in [
        vec![("Ne", [0.0, 0.0, 0.0])],
        vec![("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 0.917 * A])],
        methane,
    ] {
        let core = run(&system, InitialGuess::Core).energy_total;
        let gwh = run(&system, InitialGuess::Gwh).energy_total;
        assert!(
            (core - gwh).abs() < 1e-8,
            "guesses disagree: core {core:.10} vs GWH {gwh:.10}"
        );
    }
}

/// Stretched closed-shell RHF is genuinely hard — the restricted wavefunction is
/// the wrong ansatz there — so this documents the current limit honestly rather
/// than asserting success. It records *where* the driver stops being reliable,
/// which is what the reliability metric is for.
#[test]
fn stretched_geometries_are_where_convergence_degrades() {
    let mol = Molecule::new(
        n2(2.5)
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = ScfSettings {
        max_iterations: 200,
        ..Default::default()
    };
    let outcome = rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings);

    // Either it converges or it reports a structured failure — what it must
    // never do is return a number without saying it failed.
    match outcome {
        Ok(result) => assert!(
            result.residual < 1e-8,
            "claimed success with residual {}",
            result.residual
        ),
        Err(e) => assert_eq!(e.code(), "SCF_NO_CONV", "unexpected failure mode: {e}"),
    }
}

/// The open-p-shell failure, now fixed — and pinned so it stays fixed.
///
/// UHF used to converge *cleanly* to a solution roughly half a hartree above
/// ROHF on B, C, and N: no warning, no iteration-limit failure, and on carbon a
/// badly contaminated `<S²>` of 3.000 against an exact 2.0. The mechanism was
/// the same degenerate-orbital problem behind the N2 branch-hop — a partly
/// filled p shell has many near-equivalent occupations and aufbau selection
/// among them is arbitrary.
///
/// The SAD guess resolves it by starting from a *spherically averaged* atomic
/// density, which leaves no axis privileged for the SCF to latch onto. UHF now
/// reaches ROHF's energy exactly on all five first-row atoms, in two iterations
/// rather than seven.
#[test]
fn uhf_matches_rohf_on_open_p_shell_atoms() {
    for (symbol, mult) in [("B", 2), ("C", 3), ("N", 4), ("O", 3), ("F", 2)] {
        let mol = Molecule::new(
            vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
            0,
            mult,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let settings = ScfSettings {
            max_iterations: 300,
            ..Default::default()
        };

        let u = uhf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("uhf");
        let ro = rohf::run(&Ctx::new(), &mol, &basis, &engine, settings).expect("rohf");

        assert!(
            u.energy_total <= ro.energy_total + 1e-8,
            "{symbol}: UHF ({}) must not sit above ROHF ({}) — the guess has \
             regressed to the pre-SAD behaviour",
            u.energy_total,
            ro.energy_total
        );
        // And the determinant must be spin-clean: a spherical atom has nothing
        // to be contaminated by.
        assert!(
            u.spin_contamination().abs() < 1e-6,
            "{symbol}: <S^2> = {} against an exact {}",
            u.s_squared,
            u.s_squared_exact
        );
    }
}

/// The SAD guess must not be *worse* than the alternatives where they already
/// worked. A guess that fixes hard cases by breaking easy ones is not progress.
#[test]
fn sad_agrees_with_the_other_guesses_on_well_behaved_systems() {
    const A: f64 = 1.889_726_124_625_770_2;
    let water = vec![
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.7572 * A, 0.5865 * A]),
        ("H", [0.0, -0.7572 * A, 0.5865 * A]),
    ];
    for system in [
        vec![("Ne", [0.0, 0.0, 0.0])],
        vec![("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 0.917 * A])],
        water,
        vec![("C", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.128 * A])],
    ] {
        let mol = Molecule::new(
            system
                .iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = MdEngine::new();
        let energy = |guess| {
            rhf::run(
                &Ctx::new(),
                &mol,
                &basis,
                &engine,
                ScfSettings {
                    guess,
                    max_iterations: 300,
                    ..Default::default()
                },
            )
            .expect("scf")
            .energy_total
        };
        let sad = energy(InitialGuess::Sad);
        let gwh = energy(InitialGuess::Gwh);
        assert!(
            (sad - gwh).abs() < 1e-8,
            "{}: SAD {sad} and GWH {gwh} found different solutions",
            mol.formula()
        );
    }
}

/// Spin contamination must still be measured and reported where it genuinely
/// occurs.
///
/// This used to point at the carbon atom, which SAD made spin-clean — so it now
/// points at a stretched bond instead, where contamination is real physics
/// rather than a guess artefact: a UHF determinant breaks spin symmetry as a
/// bond dissociates, and that is the regime where the diagnostic earns its keep.
#[test]
fn spin_contamination_is_reported_where_it_is_real() {
    const A: f64 = 1.889_726_124_625_770_2;
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 0.0, 2.5 * A)).expect("H"),
        ],
        0,
        2,
    )
    .expect("stretched OH");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let stretched = uhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings {
            max_iterations: 300,
            ..Default::default()
        },
    )
    .expect("uhf");

    assert!((stretched.s_squared_exact - 0.75).abs() < 1e-12);
    assert!(
        stretched.spin_contamination() > 0.5,
        "a bond stretched to 2.5 A should be heavily contaminated, got {}",
        stretched.spin_contamination()
    );

    // At equilibrium the same molecule is nearly clean, so the diagnostic
    // tracks the physics rather than reporting a constant.
    let equilibrium = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 0.0, 0.97 * A)).expect("H"),
        ],
        0,
        2,
    )
    .expect("OH");
    let basis = BasisSet::build("STO-3G", &equilibrium).expect("basis");
    // OH at equilibrium takes 62 iterations: the UHF and ROHF solutions are
    // very close here, so there is little gradient to pull the SCF along.
    let bound = uhf::run(
        &Ctx::new(),
        &equilibrium,
        &basis,
        &MdEngine::new(),
        ScfSettings {
            max_iterations: 150,
            ..ScfSettings::default()
        },
    )
    .expect("uhf");
    assert!(
        bound.spin_contamination() < 0.05,
        "OH at equilibrium should be nearly spin-pure, got {}",
        bound.spin_contamination()
    );
}
