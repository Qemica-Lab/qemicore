//! Density-functional theory on open shells.
//!
//! `dft_scf.rs` covers the closed-shell path and `golden_open_shell.rs` covers
//! open-shell Hartree–Fock; the intersection — a functional evaluated on two
//! unequal spin densities — had no end-to-end test at all. That is the half of
//! the exchange-correlation code where the spin channels can be swapped,
//! dropped or double-counted, and none of those show up in a closed-shell run,
//! where the two channels are equal by construction.
//!
//! # Why there are no reference energies here
//!
//! There is no published open-shell STO-3G value for any of these systems in
//! this repository, and no offline oracle runner exists here as a program, so
//! one cannot be generated the way the Hartree–Fock goldens were. Inventing a
//! number and calling it a reference would be worse than no test.
//!
//! Every assertion below is instead an *identity* the code must satisfy — one
//! side computed by a different route from the other, so neither can be right by
//! accident:
//!
//! - a closed shell run through the unrestricted path must give back the
//!   restricted answer;
//! - a functional with no beta electrons must not notice a correlation term
//!   that is defined to vanish for a fully polarized density;
//! - two atoms forty bohr apart must cost exactly two atoms;
//! - the two spin potentials of an open shell must actually differ, and the
//!   minority channel must be the one that governs the minority spin;
//! - the Newton and DIIS routes must land on the same stationary point.
//!
//! These need no external authority, and they are sensitive to exactly the
//! errors an open-shell path is prone to.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::mixture::Mixture;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;

/// Stability analysis is a Hartree–Fock kernel, so the driver declines it when a
/// functional is present. Turning it off keeps that out of these tests.
fn settings() -> ScfSettings {
    ScfSettings {
        stability: qemicore_scf::stability::StabilitySettings {
            mode: StabilityMode::Off,
            ..qemicore_scf::stability::StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

/// As [`settings`], with the Newton rescue forced from the first iteration.
fn newton_settings() -> ScfSettings {
    ScfSettings {
        second_order: qemicore_scf::soscf::SecondOrderSettings {
            mode: qemicore_scf::soscf::SecondOrderMode::Always,
            ..qemicore_scf::soscf::SecondOrderSettings::default()
        },
        ..settings()
    }
}

fn atom(symbol: &str, charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// Two hydrogens far enough apart to be two hydrogens.
fn separated_pair(distance_bohr: f64, multiplicity: u32) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            Atom::new("H", Point::bohr(0.0, 0.0, distance_bohr)).expect("H"),
        ],
        0,
        multiplicity,
    )
    .expect("molecule")
}

fn methyl() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("C", Point::angstrom(0.0, 0.0, 0.0)).expect("C"),
            Atom::new("H", Point::angstrom(1.079, 0.0, 0.0)).expect("H"),
            Atom::new("H", Point::angstrom(-0.5395, 0.9345, 0.0)).expect("H"),
            Atom::new("H", Point::angstrom(-0.5395, -0.9345, 0.0)).expect("H"),
        ],
        0,
        2,
    )
    .expect("molecule")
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

fn term(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    functional: Box<dyn Functional>,
) -> XcContribution {
    XcContribution::new(ctx, mol, basis, functional, GridSettings::medium()).expect("contribution")
}

/// An unrestricted density-functional calculation.
fn run_uhf(mol: &Molecule, functional: Box<dyn Functional>) -> qemicore_common::Result<f64> {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let xc = term(&ctx, mol, &basis, functional);
    let result = uhf::run_with(
        &ctx,
        mol,
        &basis,
        &MdEngine::new(),
        settings(),
        Some(&xc as &dyn FockContribution),
    )?;
    assert!(
        result.residual < settings().convergence,
        "unconverged at residual {:e}",
        result.residual
    );
    Ok(result.energy_total)
}

/// The four built-in functionals, as factories — a `Box<dyn Functional>` cannot
/// be cloned, and each run needs its own.
fn functionals() -> [(&'static str, fn() -> Box<dyn Functional>); 4] {
    [
        ("SVWN", || Box::new(Svwn)),
        ("PBE", || Box::new(Pbe)),
        ("PBE0", || Box::new(Pbe0)),
        ("B3LYP", || Box::new(B3lyp)),
    ]
}

/// A closed shell driven through the unrestricted code must give the restricted
/// answer back.
///
/// The broadest check available, and the one that would catch a spin channel
/// wired to the wrong potential: UHF splits the density in two, evaluates the
/// functional on the pair, and builds two Fock matrices, where RHF does none of
/// that. Agreement means the open-shell machinery reduces correctly.
///
/// Not asserted bitwise, and the reason is not slack. The two drivers evaluate
/// genuinely different energy expressions — RHF forms `½Tr(P(h+F))` while UHF
/// forms `½[Tr(P_t h) + Tr(P_α F_α) + Tr(P_β F_β)]` — so the last bits differ
/// for arithmetic reasons that have nothing to do with the functional. The
/// tolerance is set two orders above the largest measured disagreement.
#[test]
fn the_unrestricted_path_reproduces_the_restricted_one() {
    let systems = [
        ("H2", separated_pair(1.4, 1)),
        ("Be", atom("Be", 0, 1)),
        ("Ne", atom("Ne", 0, 1)),
        ("H2O", water()),
    ];

    for (system, mol) in systems {
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        for (name, make) in functionals() {
            let ctx = Ctx::new();

            let restricted = {
                let xc = term(&ctx, &mol, &basis, make());
                rhf::run_with(
                    &ctx,
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    settings(),
                    Some(&xc as &dyn FockContribution),
                )
                .unwrap_or_else(|e| panic!("{system}/{name} restricted: {e}"))
                .energy_total
            };
            let unrestricted = run_uhf(&mol, make())
                .unwrap_or_else(|e| panic!("{system}/{name} unrestricted: {e}"));

            let gap = (restricted - unrestricted).abs();
            assert!(
                gap < 1e-12,
                "{system}/{name}: restricted {restricted:.14} vs unrestricted \
                 {unrestricted:.14}, apart by {gap:e}"
            );
        }
    }
}

/// LYP is defined to vanish when one spin channel is empty, and that must
/// survive the whole calculation.
///
/// The sharpest open-shell test in the file, because it cannot be satisfied by a
/// closed-shell run at all: it asks about a density with `ρ_β = 0` exactly. A
/// functional that quietly symmetrized the two channels, or that fed the total
/// density where a spin density belonged, would give LYP something to act on and
/// the two energies would separate.
///
/// Bitwise, because the correlation term is not merely small here — it is
/// identically zero, so the two runs execute the same arithmetic.
///
/// The second half is the control: on a closed shell the same pair of
/// functionals must *disagree*, or the test would pass just as well if LYP were
/// inert everywhere.
#[test]
fn lyp_contributes_nothing_to_a_fully_polarized_density() {
    let with_lyp = || {
        Box::new(
            Mixture::new(
                "b3lyp-as-mixture",
                0.20,
                &[
                    (0.80, "slater"),
                    (0.72, "b88-gradient"),
                    (0.19, "vwn5"),
                    (0.81, "lyp"),
                ],
            )
            .expect("mixture"),
        ) as Box<dyn Functional>
    };
    let without_lyp = || {
        Box::new(
            Mixture::new(
                "b3lyp-without-lyp",
                0.20,
                &[(0.80, "slater"), (0.72, "b88-gradient"), (0.19, "vwn5")],
            )
            .expect("mixture"),
        ) as Box<dyn Functional>
    };

    for (name, mol) in [
        ("H atom", atom("H", 0, 2)),
        ("He+", atom("He", 1, 2)),
        ("H2 triplet at 40 bohr", separated_pair(40.0, 3)),
    ] {
        let a = run_uhf(&mol, with_lyp()).unwrap_or_else(|e| panic!("{name} with LYP: {e}"));
        let b = run_uhf(&mol, without_lyp()).unwrap_or_else(|e| panic!("{name} without: {e}"));
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{name}: LYP moved a fully polarized density, {a:.14} vs {b:.14}"
        );
    }

    // The control: on a closed shell LYP must do something, or the assertions
    // above are satisfied by a term that never contributes anywhere.
    let closed = separated_pair(1.4, 1);
    let a = run_uhf(&closed, with_lyp()).expect("H2 with LYP");
    let b = run_uhf(&closed, without_lyp()).expect("H2 without LYP");
    assert!(
        (a - b).abs() > 1e-3,
        "LYP changed a closed-shell energy by only {:e}; the polarized tests \
         above prove nothing if the term is inert everywhere",
        (a - b).abs()
    );
}

/// Two atoms forty bohr apart must cost exactly two atoms.
///
/// Size consistency, and for open shells specifically: the triplet pair has two
/// alpha electrons and no beta ones, so the additivity has to come out of the
/// spin-polarized branch of every functional. It is also a sharp check on the
/// grid, whose Becke weights partition space between two centres that are
/// nowhere near each other.
#[test]
fn separated_open_shell_atoms_are_additive() {
    let single = atom("H", 0, 2);
    for (name, make) in functionals() {
        let one = run_uhf(&single, make()).unwrap_or_else(|e| panic!("H/{name}: {e}"));
        let two = run_uhf(&separated_pair(40.0, 3), make())
            .unwrap_or_else(|e| panic!("H2 triplet/{name}: {e}"));

        let error = (two - 2.0 * one).abs();
        assert!(
            error < 1e-7,
            "{name}: two separated H atoms give {two:.12}, twice one gives \
             {:.12}, apart by {error:e}",
            2.0 * one
        );
    }
}

/// A doublet radical converges for every functional on the Newton path.
///
/// The plain end-to-end check that the open-shell path runs on a real molecule
/// rather than an atom. The energies are recorded rather than validated — no
/// published STO-3G value for these functionals was available — so the
/// assertions are limited to what can be established without one.
///
/// `Always` rather than the default, and this is the sharp form rather than a
/// concession: with no DIIS to carry the run, the Newton Hessian is the only
/// thing steering, so this is what tests that the response operator carries the
/// functional's exchange fraction rather than a full Hartree–Fock one. It is
/// the open-shell counterpart of `the_newton_path_alone_converges_every_
/// functional` in `dft_scf.rs`, and it failed for all four functionals until
/// `uhf::run_with` was fixed to pass `hybrid` into the Newton problem.
///
/// The default settings are covered separately, below.
#[test]
fn a_doublet_radical_converges_for_every_functional() {
    let mol = methyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    for (name, make) in functionals() {
        let ctx = Ctx::new();
        let xc = term(&ctx, &mol, &basis, make());
        let result = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            newton_settings(),
            Some(&xc as &dyn FockContribution),
        )
        .unwrap_or_else(|e| panic!("CH3/{name} on the Newton path: {e}"));

        assert!(
            result.residual < newton_settings().convergence,
            "CH3/{name}: residual {:e}",
            result.residual
        );
        assert!(
            result.energy_total.is_finite()
                && result.energy_total < -35.0
                && result.energy_total > -45.0,
            "CH3/{name}: {} is outside any plausible range for this system",
            result.energy_total
        );
    }
}

/// Every functional converges on a doublet from the default settings.
///
/// The plain thing a user does, and until the handover learned to fire on a slow
/// run it was the thing that did not work: CH3/PBE0 exhausted its sixty
/// iterations at a residual of `1.1e-6`. The iteration bound is asserted well
/// above the 22–24 measured, because this is a test that the rescue *engages*,
/// not a pin on how quickly it finishes.
#[test]
fn a_doublet_radical_converges_from_the_default_settings() {
    let mol = methyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    for (name, make) in functionals() {
        let ctx = Ctx::new();
        let xc = term(&ctx, &mol, &basis, make());
        let result = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings(),
            Some(&xc as &dyn FockContribution),
        )
        .unwrap_or_else(|e| panic!("CH3/{name} from the defaults: {e}"));

        assert!(
            result.residual < settings().convergence,
            "CH3/{name}: residual {:e}",
            result.residual
        );
        assert!(
            result.iterations <= 35,
            "CH3/{name} took {} iterations; the handover is not engaging",
            result.iterations
        );
    }
}

/// The Newton route and the DIIS route must find the same solution.
///
/// Two quite different paths to the same stationary point: one extrapolates
/// Fock matrices, the other rotates orbitals against a Hessian. Agreement is
/// evidence that the Hessian describes the energy the SCF is actually
/// minimizing — a response operator built with the wrong exchange fraction
/// converges too, but to a different place, and only a comparison like this
/// sees it.
///
/// The iteration counts are the second finding: on this system pure DIIS needs
/// 47–70 iterations where the Newton path needs 13–14. CH3/PBE0 needed about 70
/// against a 60-iteration default and so failed outright, and it was not stalled
/// — it improves by roughly 9% per iteration, never eight consecutive iterations
/// below the 5% threshold, so the stall arm correctly declined to call it stuck.
/// That gap is what the budget projection in [`qemicore_scf::soscf::Stall`] now
/// closes; all four converge from the default settings in 22–24 iterations.
#[test]
fn the_newton_and_diis_routes_reach_the_same_solution() {
    let mol = methyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    for (name, make) in functionals() {
        let solve = |settings: ScfSettings| {
            let ctx = Ctx::new();
            let xc = term(&ctx, &mol, &basis, make());
            uhf::run_with(
                &ctx,
                &mol,
                &basis,
                &MdEngine::new(),
                settings,
                Some(&xc as &dyn FockContribution),
            )
            .unwrap_or_else(|e| panic!("CH3/{name}: {e}"))
        };

        let newton = solve(newton_settings());
        // Room for the seventy PBE0 needs, so this measures where DIIS lands
        // rather than where it runs out of budget.
        let diis = solve(ScfSettings {
            max_iterations: 200,
            second_order: qemicore_scf::soscf::SecondOrderSettings {
                mode: qemicore_scf::soscf::SecondOrderMode::Off,
                ..qemicore_scf::soscf::SecondOrderSettings::default()
            },
            ..settings()
        });

        let gap = (newton.energy_total - diis.energy_total).abs();
        assert!(
            gap < 1e-9,
            "CH3/{name}: the Newton path finds {:.12} in {} iterations and DIIS \
             finds {:.12} in {}, apart by {gap:e} — the two are converging to \
             different stationary points",
            newton.energy_total,
            newton.iterations,
            diis.energy_total,
            diis.iterations
        );
        assert!(
            newton.iterations < diis.iterations,
            "CH3/{name}: the Newton path took {} iterations against DIIS's {}",
            newton.iterations,
            diis.iterations
        );
    }
}

/// An unrestricted calculation must not be able to raise its own energy by
/// being given more freedom.
///
/// UHF's variational space contains RHF's, so on the same system the
/// unrestricted energy can only be lower or equal. With a functional in the
/// loop, that inequality is a statement about the exchange-correlation term
/// too: a spin-polarized `E_xc` that came out *above* the spin-averaged one for
/// the same density would violate it.
#[test]
fn the_unrestricted_solution_is_never_above_the_restricted_one() {
    // A stretched bond, where the unrestricted solution genuinely separates
    // from the restricted one and the inequality has something to say.
    let mol = separated_pair(4.0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    for (name, make) in functionals() {
        let ctx = Ctx::new();
        let xc = term(&ctx, &mol, &basis, make());
        let restricted = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings(),
            Some(&xc as &dyn FockContribution),
        )
        .unwrap_or_else(|e| panic!("{name} restricted: {e}"))
        .energy_total;

        let unrestricted = run_uhf(&mol, make()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            unrestricted <= restricted + 1e-10,
            "{name}: unrestricted {unrestricted:.12} is above restricted \
             {restricted:.12}"
        );
    }
}

/// The two spin potentials of an open shell must differ, and each must be the
/// one that governs its own spin.
///
/// The most direct statement of the wiring this whole file exists to check, and
/// the one the other tests only reach obliquely. A `V_β` accidentally built from
/// the alpha coefficients still converges, still gives a plausible energy, and
/// still passes every closed-shell test in the suite — because on a closed shell
/// the two are equal and the substitution is invisible.
///
/// Two halves, and both are needed. The first says the channels are distinct at
/// all. The second is the discriminating one: it perturbs *only* the beta
/// density and requires the beta potential to respond while the alpha potential
/// does not. A single shared potential cannot satisfy that.
#[test]
fn the_spin_potentials_are_distinct_and_each_governs_its_own_spin() {
    use qemicore_scf::fock::Density as FockDensity;

    let mol = methyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    for (name, make) in functionals() {
        let ctx = Ctx::new();
        let xc = term(&ctx, &mol, &basis, make());
        let converged = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            newton_settings(),
            Some(&xc as &dyn FockContribution),
        )
        .unwrap_or_else(|e| panic!("CH3/{name}: {e}"));

        let (p_alpha, p_beta) = (converged.alpha.density, converged.beta.density);
        let evaluate = |alpha: &_, beta: &_| {
            xc.evaluate(&ctx, &FockDensity::Unrestricted { alpha, beta })
                .expect("xc")
                .fock
                .expect("a functional always supplies a potential")
        };

        let reference = evaluate(&p_alpha, &p_beta);
        let spread = reference
            .alpha()
            .axpy(-1.0, reference.beta())
            .expect("difference")
            .max_abs();
        assert!(
            spread > 1e-3,
            "CH3/{name}: the two spin potentials differ by only {spread:e}; a \
             doublet's exchange-correlation potential is spin dependent"
        );

        // Perturb the beta density alone. The beta potential must move; the
        // alpha potential must not, because `V_α` depends on `ρ_β` only through
        // the correlation term's cross-spin coupling, which is far smaller.
        let mut nudged = p_beta.clone();
        nudged.set(0, 0, nudged.get(0, 0) + 1e-3);
        let perturbed = evaluate(&p_alpha, &nudged);

        let beta_moved = perturbed
            .beta()
            .axpy(-1.0, reference.beta())
            .expect("difference")
            .max_abs();
        let alpha_moved = perturbed
            .alpha()
            .axpy(-1.0, reference.alpha())
            .expect("difference")
            .max_abs();
        assert!(
            beta_moved > 10.0 * alpha_moved,
            "CH3/{name}: perturbing the beta density moved V_beta by \
             {beta_moved:e} and V_alpha by {alpha_moved:e}; the two channels are \
             not independently wired"
        );
    }
}
