//! Self-consistent energies with seminumerical exchange against the same
//! calculation with exact dense `J` and `K`.
//!
//! Both sides run through the same finite-basis driver from the same
//! one-electron operators, so the difference is the two-electron
//! approximation and nothing else. Each seminumerical run also reports its
//! own measured grid term; the tests print that term beside the error it is
//! meant to indicate and say whether it covered it.

mod cosx_support;

use cosx_support::{System, water, water_cation, water_dimer};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_dft::cosx::{self, Fitting, GridLevel, Job, Outcome, Reference, Settings};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::screening::DensityScreening;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::{Direct, Repulsion, Screening, df};
use qemicore_scf::finite_basis::{self, contributed};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;

/// SCF controls for the tests: the driver's defaults with the post-SCF
/// stability analysis off, which would otherwise spend dozens of general
/// exchange builds per run on a question these tests do not ask.
fn scf_settings() -> finite_basis::Settings {
    let mut settings = finite_basis::Settings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// The same for a Kohn–Sham run: the shared driver has no response kernel
/// for a supplied contribution and requires the Newton rescue off as well.
/// Without the rescue an open shell takes the driver about a hundred
/// iterations with dense integrals too, hence the ceiling.
fn ks_settings() -> finite_basis::Settings {
    let mut settings = contributed::Settings::default().scf;
    settings.max_iterations = 200;
    settings
}

fn exchange(level: u8) -> Settings {
    Settings {
        level: GridLevel::new(level).expect("level"),
        fitting: Fitting::Overlap,
        screening: PairScreening::default(),
    }
}

fn xc(system: &System, functional: Box<dyn Functional>) -> (XcIntegrator, u64) {
    let ctx = Ctx::new();
    let grid = MolecularGrid::build(&ctx, &system.mol, GridSettings::coarse()).expect("grid");
    let workspace =
        XcIntegrator::estimate_response_workspace(system.basis.n_functions(), grid.len(), false)
            .expect("workspace");
    (
        XcIntegrator::new(&ctx, functional, grid, &system.basis).expect("integrator"),
        workspace,
    )
}

fn fitted(system: &System) -> Repulsion {
    let auxiliary = BasisSet::build("def2-universal-JKFIT", &system.mol).expect("auxiliary");
    Repulsion::Fitted(df::fit(&Ctx::new(), &system.basis, &auxiliary).expect("fit"))
}

#[allow(clippy::too_many_arguments)]
fn solve(
    system: &System,
    coulomb: &dyn TwoElectron<Value = f64>,
    term: Option<(&dyn FockContribution, u64)>,
    reference: Reference,
    level: u8,
    guess: Option<[&Matrix<f64>; 2]>,
) -> Outcome {
    cosx::run(
        &Ctx::new(),
        &Job {
            mol: &system.mol,
            basis: &system.basis,
            coulomb,
            xc: term.map(|t| t.0),
            xc_workspace_bytes: term.map_or(0, |t| t.1),
            reference,
            exchange: exchange(level),
            check: None,
            scf: if term.is_some() {
                ks_settings()
            } else {
                scf_settings()
            },
            guess,
        },
    )
    .expect("seminumerical SCF")
}

/// Print one row, check the reported term is what it says it is, and return
/// `(error, term)`.
fn report(name: &str, outcome: &Outcome, exact: f64, atoms: usize) -> (f64, f64) {
    let error = outcome.energy_total - exact;
    let term = outcome
        .budget
        .terms
        .iter()
        .find(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.contains("seminumerical"))
        })
        .expect("the budget carries the grid term");
    assert_eq!(term.kind, TermKind::Numeric);
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(
        term.source
            .as_deref()
            .is_some_and(|s| s.contains("not a bound")),
        "the term must say it is a measurement"
    );
    assert!(
        (term.magnitude() - outcome.grid.change.abs()).abs() <= 1e-18,
        "the term is the measured change"
    );
    assert!(
        outcome
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("not variationally bounded")),
        "the budget must say what the term does not cover"
    );
    println!(
        "cosx scf {name}: error {error:+.3e} Eh ({:+.1} µEh/atom), reported grid term {:.3e} Eh \
         ({}), {} exchange points",
        1e6 * error / atoms as f64,
        term.magnitude(),
        if term.magnitude() >= error.abs() {
            "covers the error"
        } else {
            "below the error"
        },
        outcome.points
    );
    (error, term.magnitude())
}

/// **RHF, water/6-31G, exact `J` with seminumerical `K`, three grid levels.**
/// The error against the dense calculation falls level by level and is
/// inside a loose bracket at the default level; the run from a core guess
/// lands on the same energy as the run from the dense orbitals.
#[test]
fn rhf_with_seminumerical_exchange_approaches_the_dense_energy() {
    let system = System::new(water(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let exact = system.rhf(&dense);
    let guess = Some([&exact.coefficients, &exact.coefficients]);

    let mut previous = f64::INFINITY;
    let mut covered = 0;
    for level in [1, 2, 3] {
        let outcome = solve(&system, &dense, None, Reference::Restricted, level, guess);
        assert!((outcome.exact_exchange - 1.0).abs() < f64::EPSILON);
        let (error, term) = report(
            &format!("RHF water/6-31G level {level}"),
            &outcome,
            exact.energy_total,
            atoms,
        );
        assert!(
            error.abs() < previous,
            "level {level}: the SCF error rose to {error:.3e}"
        );
        // The reported term is the fixed-density change to the next level:
        // the same order as the error, by construction not above it when
        // both levels err on the same side.
        assert!(
            term > 0.2 * error.abs() && term < 5.0 * error.abs().max(1e-6),
            "level {level}: term {term:.3e} against error {error:.3e}"
        );
        covered += usize::from(term >= error.abs());
        if level == GridLevel::default().number() {
            assert!(
                error.abs() < 1e-4 * atoms as f64,
                "default level: {error:.3e} Eh is outside 100 µEh per atom"
            );
            let cold = solve(&system, &dense, None, Reference::Restricted, level, None);
            assert!(
                (cold.energy_total - outcome.energy_total).abs() < 1e-7,
                "the core-guess run landed {:.3e} from the other",
                cold.energy_total - outcome.energy_total
            );
        }
        previous = error.abs();
    }
    println!(
        "cosx scf RHF water/6-31G: the reported term covered the error at {covered} of 3 levels"
    );
}

/// **RIJCOSX against dense, RHF, water/cc-pVDZ, default level**: fitted `J`
/// and seminumerical `K` together, the combination a production job would
/// run, and the two errors apart.
#[test]
fn rijcosx_rhf_is_within_the_stated_bracket_of_the_dense_energy() {
    let system = System::new(water(), "cc-pVDZ");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let exact = system.rhf(&dense);
    let guess = Some([&exact.coefficients, &exact.coefficients]);
    let level = GridLevel::default().number();

    let cosx_only = solve(&system, &dense, None, Reference::Restricted, level, guess);
    let (grid_error, _) = report(
        "RHF water/cc-pVDZ, exact J",
        &cosx_only,
        exact.energy_total,
        atoms,
    );
    let ri = fitted(&system);
    let rijcosx = solve(&system, &ri, None, Reference::Restricted, level, guess);
    let (total_error, _) = report(
        "RHF water/cc-pVDZ, RIJCOSX",
        &rijcosx,
        exact.energy_total,
        atoms,
    );
    println!(
        "cosx scf RHF water/cc-pVDZ: RI-J contributes {:+.3e} Eh of the RIJCOSX error",
        total_error - grid_error
    );
    assert!(
        grid_error.abs() < 1e-4 * atoms as f64,
        "seminumerical exchange alone: {grid_error:.3e} Eh"
    );
    assert!(
        total_error.abs() < 3e-4 * atoms as f64,
        "RIJCOSX: {total_error:.3e} Eh is outside 300 µEh per atom"
    );
}

/// **UHF, the water cation, 6-31G**: the paired spin build through the
/// unrestricted driver, at two levels.
#[test]
fn uhf_with_seminumerical_exchange_approaches_the_dense_energy() {
    let system = System::new(water_cation(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let exact = system.uhf(&dense);
    let guess = Some([&exact.alpha.coefficients, &exact.beta.coefficients]);
    let mut errors = Vec::new();
    for level in [1, 2] {
        let outcome = solve(&system, &dense, None, Reference::Unrestricted, level, guess);
        let (error, term) = report(
            &format!("UHF water cation/6-31G level {level}"),
            &outcome,
            exact.energy_total,
            atoms,
        );
        assert!(
            term > 0.2 * error.abs(),
            "term {term:.3e} against error {error:.3e}"
        );
        errors.push(error.abs());
    }
    assert!(
        errors[1] < errors[0],
        "the UHF error did not fall with the grid"
    );
    assert!(
        errors[1] < 1e-4 * atoms as f64,
        "default level: {:.3e} Eh",
        errors[1]
    );
}

/// **B3LYP, water/6-31G, restricted**: a hybrid, where the seminumerical
/// build carries a fifth of the exchange and its error scales with it. Exact
/// `J` at three levels, then RIJCOSX at the default.
#[test]
fn b3lyp_with_seminumerical_exchange_approaches_the_dense_energy() {
    let system = System::new(water(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let (integrator, workspace) = xc(&system, Box::new(B3lyp));
    let settings = contributed::Settings {
        scf: ks_settings(),
        contribution_workspace_bytes: workspace,
    };
    let exact = contributed::run_rhf(
        &Ctx::new(),
        system.hamiltonian(&dense),
        system.mol.occupation().expect("occupation").alpha,
        settings,
        None,
        &integrator,
    )
    .expect("dense B3LYP")
    .scf;
    let guess = Some([&exact.coefficients, &exact.coefficients]);
    let term = Some((&integrator as &dyn FockContribution, workspace));

    let mut previous = f64::INFINITY;
    let mut covered = 0;
    for level in [1, 2, 3] {
        let outcome = solve(&system, &dense, term, Reference::Restricted, level, guess);
        assert!(
            (outcome.exact_exchange - 0.2).abs() < 1e-12,
            "B3LYP keeps a fifth"
        );
        let (error, reported) = report(
            &format!("B3LYP water/6-31G level {level}"),
            &outcome,
            exact.energy_total,
            atoms,
        );
        assert!(
            error.abs() < previous,
            "level {level}: the error rose to {error:.3e}"
        );
        covered += usize::from(reported >= error.abs());
        previous = error.abs();
        if level == GridLevel::default().number() {
            assert!(
                error.abs() < 1e-4 * atoms as f64,
                "default level: {error:.3e} Eh"
            );
        }
    }
    println!(
        "cosx scf B3LYP water/6-31G: the reported term covered the error at {covered} of 3 levels"
    );

    let ri = fitted(&system);
    let outcome = solve(
        &system,
        &ri,
        term,
        Reference::Restricted,
        GridLevel::default().number(),
        guess,
    );
    let (error, _) = report(
        "B3LYP water/6-31G RIJCOSX",
        &outcome,
        exact.energy_total,
        atoms,
    );
    assert!(
        error.abs() < 3e-4 * atoms as f64,
        "RIJCOSX B3LYP: {error:.3e} Eh is outside 300 µEh per atom"
    );
}

/// **PBE0, the water cation, unrestricted**: a quarter of exact exchange,
/// two spin densities, through the unrestricted Kohn–Sham driver.
#[test]
fn unrestricted_pbe0_with_seminumerical_exchange_matches_the_dense_energy() {
    let system = System::new(water_cation(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let (integrator, workspace) = xc(&system, Box::new(Pbe0));
    let settings = contributed::Settings {
        scf: ks_settings(),
        contribution_workspace_bytes: workspace,
    };
    // From the Hartree–Fock orbitals: without its Newton rescue the shared
    // driver does not converge this open shell from the core guess, with
    // dense integrals or any other.
    let start = system.uhf(&dense);
    let exact = contributed::run_uhf(
        &Ctx::new(),
        system.hamiltonian(&dense),
        system.mol.occupation().expect("occupation"),
        settings,
        Some([&start.alpha.coefficients, &start.beta.coefficients]),
        &integrator,
    )
    .expect("dense PBE0")
    .scf;
    let outcome = solve(
        &system,
        &dense,
        Some((&integrator, workspace)),
        Reference::Unrestricted,
        GridLevel::default().number(),
        Some([&exact.alpha.coefficients, &exact.beta.coefficients]),
    );
    assert!(
        (outcome.exact_exchange - 0.25).abs() < 1e-12,
        "PBE0 keeps a quarter"
    );
    let (error, _) = report(
        "UKS PBE0 water cation/6-31G",
        &outcome,
        exact.energy_total,
        atoms,
    );
    assert!(
        error.abs() < 1e-4 * atoms as f64,
        "default level: {error:.3e} Eh"
    );
}

/// **A density-screened direct build under the real driver.** The handle
/// with the screening selected goes through `Repulsion::Direct` and the
/// driver's own difference-density wrapper, first as the whole interaction
/// and then as the Coulomb half beside a seminumerical exchange. In both the
/// energy is within the bound propagated from the handle's ledger of the
/// same run with nothing screened.
#[test]
fn a_density_screened_direct_build_stays_within_its_ledger_under_the_driver() {
    let ctx = Ctx::new();
    let system = System::new(water_dimer(), "STO-3G");
    let unscreened =
        Direct::new(&ctx, &system.basis, Screening { threshold: 0.0 }).expect("direct");
    let selected = DensityScreening { threshold: 1e-9 };
    let weight = |density: &Matrix<f64>| density.as_slice().iter().fold(0.0, |a, v| a + v.abs());

    // The whole interaction: J and K from the screened direct build.
    let exact = system.rhf(&Repulsion::Direct(unscreened.clone()));
    let handle = unscreened
        .clone()
        .with_density_screening(selected)
        .expect("handle");
    let screened = system.rhf(&Repulsion::Direct(handle.clone()));
    let ledger = handle.screening_ledger().expect("ledger");
    let propagated = 0.5
        * weight(&screened.density)
        * (ledger.total_coulomb_bound + 0.5 * ledger.total_exchange_bound);
    let difference = (screened.energy_total - exact.energy_total).abs();
    println!(
        "screened direct RHF (H2O)2/STO-3G τ=1e-9: {} builds, {:.1}% of quartet tests skipped, \
         |ΔE| {difference:.2e} ≤ propagated {propagated:.2e}",
        ledger.builds,
        100.0 * (1.0 - ledger.counts.evaluated as f64 / ledger.counts.quartets as f64)
    );
    assert!(ledger.builds > 3 && ledger.counts.evaluated < ledger.counts.quartets);
    assert!(
        propagated > 0.0,
        "nothing was neglected; the test shows nothing"
    );
    assert!(
        difference <= propagated + 1e-8,
        "|ΔE| {difference:.3e} above the propagated bound {propagated:.3e}"
    );

    // The Coulomb half, beside a seminumerical exchange on the same grid.
    let guess = Some([&exact.coefficients, &exact.coefficients]);
    let level = GridLevel::default().number();
    let plain = Repulsion::Direct(unscreened);
    let reference = solve(&system, &plain, None, Reference::Restricted, level, guess);
    let handle = handle
        .with_density_screening(selected)
        .expect("a fresh ledger");
    let coulomb = Repulsion::Direct(handle.clone());
    let outcome = solve(&system, &coulomb, None, Reference::Restricted, level, guess);
    let ledger = handle.screening_ledger().expect("ledger");
    assert_eq!(
        ledger.counts.exchange, 0,
        "the Coulomb provider is never asked for K"
    );
    let cosx::Converged::Restricted(state) = &outcome.state else {
        panic!("a restricted job returned an unrestricted state");
    };
    let propagated = 0.5 * weight(&state.density) * ledger.total_coulomb_bound;
    let difference = (outcome.energy_total - reference.energy_total).abs();
    println!(
        "screened direct J + seminumerical K, (H2O)2/STO-3G: {} J builds, |ΔE| {difference:.2e} \
         ≤ propagated {propagated:.2e}",
        ledger.builds
    );
    assert!(
        difference <= propagated + 1e-8,
        "|ΔE| {difference:.3e} above the propagated bound {propagated:.3e}"
    );
}

/// **The stability analysis runs on the composed provider**: the default
/// post-SCF check asks for general and antisymmetric exchange products, and
/// gets them from the grid. Small on purpose — it is dozens of builds.
#[test]
fn the_default_stability_check_runs_through_the_seminumerical_exchange() {
    let system = System::new(water(), "STO-3G");
    let dense = system.dense();
    let exact = system.rhf(&dense);
    let outcome = cosx::run(
        &Ctx::new(),
        &Job {
            mol: &system.mol,
            basis: &system.basis,
            coulomb: &dense,
            xc: None,
            xc_workspace_bytes: 0,
            reference: Reference::Restricted,
            exchange: exchange(1),
            check: Some(GridLevel::new(3).expect("3")),
            scf: finite_basis::Settings::default(),
            guess: None,
        },
    )
    .expect("seminumerical SCF with the stability check");
    let cosx::Converged::Restricted(state) = &outcome.state else {
        panic!("a restricted job returned an unrestricted state");
    };
    assert!(state.stability.is_some(), "the stability report is missing");
    assert_eq!(outcome.grid.reference, Some(GridLevel::new(3).expect("3")));
    assert!((outcome.energy_total - exact.energy_total).abs() < 5e-3);
}

/// A pure functional, an open shell under a restricted solve and a check
/// level equal to the working one are refused before anything is built.
#[test]
fn refusals() {
    let system = System::new(water(), "STO-3G");
    let dense = system.dense();
    let (pure, workspace) = xc(&system, Box::new(Pbe));
    let job = Job {
        mol: &system.mol,
        basis: &system.basis,
        coulomb: &dense,
        xc: None,
        xc_workspace_bytes: 0,
        reference: Reference::Restricted,
        exchange: exchange(1),
        check: None,
        scf: scf_settings(),
        guess: None,
    };
    let ctx = Ctx::new();
    assert_eq!(
        cosx::run(
            &ctx,
            &Job {
                xc: Some(&pure),
                xc_workspace_bytes: workspace,
                scf: ks_settings(),
                ..job
            }
        )
        .expect_err("pure functional")
        .code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        cosx::run(
            &ctx,
            &Job {
                check: Some(GridLevel::new(1).expect("1")),
                ..job
            }
        )
        .expect_err("check level")
        .code(),
        "INVALID_INPUT"
    );
    let cation = System::new(water_cation(), "STO-3G");
    let cation_dense = cation.dense();
    assert_eq!(
        cosx::run(
            &ctx,
            &Job {
                mol: &cation.mol,
                basis: &cation.basis,
                coulomb: &cation_dense,
                ..job
            }
        )
        .expect_err("open shell, restricted")
        .code(),
        "INVALID_INPUT"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        cosx::run(&cancelled, &job).expect_err("cancelled").code(),
        "CANCELLED"
    );
}
