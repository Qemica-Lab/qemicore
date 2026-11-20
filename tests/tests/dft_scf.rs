//! The SCF's behaviour when a density functional is present.
//!
//! Two things go wrong when the driver forgets that a DFT calculation is not a
//! Hartree–Fock one, and both were live until the fixes these tests pin.
//!
//! The Newton rescue builds its response operator from the two-electron
//! integrals. For Hartree–Fock that operator *is* the energy's second
//! derivative; for a pure functional it contains a full exchange coupling the
//! energy does not have. The step is then taken on the wrong surface, and the
//! measured symptom is not a slightly worse step — it is a trust radius that
//! collapses to its floor and a run that plateaus there.
//!
//! The stability analysis has the same origin and a louder symptom: it reported
//! a saddle point for every converged DFT calculation, and `Follow` then rotated
//! the orbitals along a Hartree–Fock eigenvector and failed the run outright.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;

/// A linear CH2 chain. Artificial, and chosen for exactly that: the local
/// functionals collapse its HOMO–LUMO gap to a few millihartree, which is the
/// regime where the Newton rescue has to work rather than merely be present.
fn chain(n: usize) -> Molecule {
    let mut atoms = Vec::new();
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let z = i as f64 * 1.4;
        atoms.push(Atom::new("C", Point::angstrom(0.0, 0.0, z)).expect("C"));
        atoms.push(Atom::new("H", Point::angstrom(1.0, 0.0, z)).expect("H"));
        atoms.push(Atom::new("H", Point::angstrom(-1.0, 0.0, z)).expect("H"));
    }
    Molecule::new(atoms, 0, 1).expect("molecule")
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

fn run(
    mol: &Molecule,
    functional: Box<dyn Functional>,
    settings: ScfSettings,
) -> qemicore_common::Result<rhf::RhfResult> {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let term = XcContribution::new(&ctx, mol, &basis, functional, GridSettings::medium())
        .expect("contribution");
    rhf::run_with(
        &ctx,
        mol,
        &basis,
        &MdEngine::new(),
        settings,
        Some(&term as &dyn FockContribution),
    )
}

/// The case the wrong Hessian could not converge.
///
/// It failed at 200 iterations with the residual pinned at the trust-region
/// floor. The energy is recorded rather than validated — no published STO-3G
/// SVWN value for this artificial geometry exists.
///
/// # This system has two solutions, and which one you get depends on the path
///
/// The recorded value was `-152.81529284` until the DIIS→Newton handover learned
/// to fire on a run that is merely slow. With the handover firing earlier, the
/// default path now reaches `-152.87778281` — 0.0625 hartree *lower*, so a
/// strictly better solution to the same equations. Measured:
///
/// | route | old handover | new handover |
/// |---|---|---|
/// | SAD guess, default | `-152.81529284` | `-152.87778281` |
/// | core guess, default | `-152.81529284` | `-152.87778281` |
/// | GWH guess, default | did not converge | `-152.81529284` |
/// | level shift 0.3 / 0.5 | `-152.81529284` | `-152.81529284` |
///
/// So both are genuine converged stationary points, and the old value was not
/// wrong — it was the higher of two. The assertion below is therefore written as
/// two claims rather than one number: the run must converge, and it must not
/// return a solution *worse* than the one previously recorded. That second form
/// is the one that carries meaning, because it stays true if a future change
/// finds a third solution lower still, and fails if one regresses to a higher.
#[test]
fn a_local_functional_converges_on_a_small_gap_system() {
    /// The higher of the two known solutions. Reachable from a GWH guess or
    /// with a level shift; no route may land above it.
    const HIGHER_SOLUTION: f64 = -152.815_292_84;
    /// What the default path finds.
    const LOWER_SOLUTION: f64 = -152.877_782_81;

    let result = run(&chain(4), Box::new(Svwn), ScfSettings::default()).expect("svwn");

    assert!(
        result.residual < ScfSettings::default().convergence,
        "reported convergence at residual {:e}",
        result.residual
    );
    assert!(
        result.energy_total <= HIGHER_SOLUTION,
        "converged to {:.8}, above the {HIGHER_SOLUTION:.8} solution that was \
         reachable before — the driver found a worse stationary point",
        result.energy_total
    );
    assert!(
        (result.energy_total - LOWER_SOLUTION).abs() < 1e-6,
        "converged to {:.8}, not the {LOWER_SOLUTION:.8} the default path \
         reaches from both the SAD and core guesses",
        result.energy_total
    );
}

/// Forcing the Newton path from the first iteration must converge every
/// functional, pure and hybrid alike.
///
/// This is the sharper form of the test above: with `Always` there is no DIIS to
/// carry the run, so the Hessian is the only thing steering. All four failed at
/// around `1.5e-4` before the exchange fraction reached it.
#[test]
fn the_newton_path_alone_converges_every_functional() {
    let settings = ScfSettings {
        second_order: qemicore_scf::soscf::SecondOrderSettings {
            mode: SecondOrderMode::Always,
            ..qemicore_scf::soscf::SecondOrderSettings::default()
        },
        ..ScfSettings::default()
    };

    for (name, functional) in [
        ("SVWN", Box::new(Svwn) as Box<dyn Functional>),
        ("PBE", Box::new(Pbe)),
        ("PBE0", Box::new(Pbe0)),
        ("B3LYP", Box::new(B3lyp)),
    ] {
        let result = run(&water(), functional, settings)
            .unwrap_or_else(|e| panic!("{name} on the Newton path: {e}"));
        assert!(
            result.residual < settings.convergence,
            "{name}: residual {:e}",
            result.residual
        );
    }
}

/// A converged DFT calculation must not be reported as a saddle point.
///
/// Every stability class is built from the Hartree–Fock kernel, so on a DFT
/// solution it is answering about a different energy. It said "unstable" for all
/// four functionals on water at equilibrium — a closed-shell minimum if ever
/// there was one.
#[test]
fn stability_analysis_is_declined_rather_than_answered_wrongly() {
    // A factory rather than a value: each run needs its own box, and a trait
    // object cannot be cloned.
    let functionals: [(&str, fn() -> Box<dyn Functional>); 3] = [
        ("SVWN", || Box::new(Svwn)),
        ("PBE", || Box::new(Pbe)),
        ("B3LYP", || Box::new(B3lyp)),
    ];
    for (name, make) in functionals {
        for mode in [StabilityMode::Check, StabilityMode::Follow] {
            let settings = ScfSettings {
                stability: qemicore_scf::stability::StabilitySettings {
                    mode,
                    ..qemicore_scf::stability::StabilitySettings::default()
                },
                ..ScfSettings::default()
            };
            let result = run(&water(), make(), settings)
                .unwrap_or_else(|e| panic!("{name} with stability {mode:?}: {e}"));

            assert!(
                result.stability.is_none(),
                "{name} with stability {mode:?}: a Hartree–Fock stability verdict was \
                 reported for a DFT solution"
            );
            assert!(
                result.energy_total.is_finite() && result.energy_total < 0.0,
                "{name} with stability {mode:?}: energy {}",
                result.energy_total
            );
        }
    }
}

/// And Hartree–Fock keeps its analysis: the fix must not disable a feature that
/// was working, only stop it answering the wrong question.
#[test]
fn hartree_fock_still_gets_its_stability_analysis() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let result = rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("hf");
    assert!(
        result.stability.is_some(),
        "Hartree–Fock lost its stability report"
    );
}
