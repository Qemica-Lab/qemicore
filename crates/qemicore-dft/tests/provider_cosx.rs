//! Seminumerical exchange through the molecular SCF drivers.
//!
//! `cosx::run_molecular` hands the same composition `cosx::run` builds — a
//! Coulomb provider beside the grid exchange — to the molecular drivers. Two
//! things are held here. The energy is the one `cosx::run` converges to (the
//! same functional, reached from another start by another iteration), and it
//! lies inside the bracket of the dense calculation that the seminumerical
//! tests already state for the default grid level, 100 µEh per atom. And the
//! capabilities the composition declares are real: the stability analysis it
//! is allowed runs on the grid exchange and agrees with the dense analysis
//! to within the grid error, while the analytic derivatives it does not
//! declare are refused by name.

mod cosx_support;

use cosx_support::{System, water, water_cation};
use qemicore_common::ctx::Ctx;
use qemicore_dft::cosx::{
    self, Converged, Fitting, GridLevel, Job, Molecular, MolecularOutcome, Outcome, Reference,
    Settings,
};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::finite_basis::{self, contributed};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::provider::{Consumer, Exchange};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};

fn exchange(level: u8) -> Settings {
    Settings {
        level: GridLevel::new(level).expect("level"),
        fitting: Fitting::Overlap,
        screening: PairScreening::default(),
    }
}

/// The finite-basis defaults with the post-SCF stability analysis off.
fn no_stability() -> finite_basis::Settings {
    let mut settings = finite_basis::Settings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// The same controls for the native dense reference.
fn native(scf: finite_basis::Settings) -> ScfSettings {
    qemicore_scf::provider::molecular_settings(scf, InitialGuess::Sad)
}

fn xc(system: &System, functional: Box<dyn Functional>) -> XcIntegrator {
    let ctx = Ctx::new();
    let grid = MolecularGrid::build(&ctx, &system.mol, GridSettings::coarse()).expect("grid");
    XcIntegrator::new(&ctx, functional, grid, &system.basis).expect("integrator")
}

fn job<'a>(
    system: &'a System,
    coulomb: &'a Repulsion,
    term: Option<&'a dyn FockContribution>,
    reference: Reference,
    level: u8,
    scf: finite_basis::Settings,
) -> Job<'a> {
    Job {
        mol: &system.mol,
        basis: &system.basis,
        coulomb,
        xc: term,
        xc_workspace_bytes: 0,
        reference,
        exchange: exchange(level),
        check: None,
        scf,
        guess: None,
    }
}

const DENSE: Molecular<'static> = Molecular {
    guess: InitialGuess::Sad,
    coulomb: "dense",
};

fn iterations(state: &Converged) -> u32 {
    match state {
        Converged::Restricted(r) => r.iterations,
        Converged::Unrestricted(r) => r.iterations,
    }
}

/// One row of the comparison, and the checks every case shares.
fn compare(name: &str, finite: &Outcome, molecular: &MolecularOutcome, dense: f64, atoms: usize) {
    let between = molecular.outcome.energy_total - finite.energy_total;
    let error = molecular.outcome.energy_total - dense;
    println!(
        "cosx {name}: molecular driver E = {:.10} Eh in {} iterations; finite-basis driver \
         (core guess) {} iterations, difference {between:+.2e} Eh; against dense {error:+.3e} Eh \
         ({:+.1} µEh/atom), measured grid term {:.3e} Eh",
        molecular.outcome.energy_total,
        iterations(&molecular.outcome.state),
        iterations(&finite.state),
        1e6 * error / atoms as f64,
        molecular.outcome.grid.change.abs(),
    );
    // Two convergences of one functional at a 1e-8 residual.
    assert!(between.abs() < 1e-7, "{name}: {between:e}");
    // The bracket the seminumerical tests state for the default level.
    assert!(
        error.abs() < 1e-4 * atoms as f64,
        "{name}: {error:e} Eh is outside 100 µEh per atom"
    );
    // The same measurement of the grid term, at densities 1e-8 apart.
    assert!((molecular.outcome.grid.change - finite.grid.change).abs() < 1e-7);
    assert_eq!(molecular.outcome.points, finite.points);
    assert!(
        molecular.outcome.budget.terms.iter().any(|t| t
            .source
            .as_deref()
            .is_some_and(|s| s.contains("seminumerical"))),
        "the budget carries the grid term"
    );
    let record = &molecular.provider;
    assert_eq!(record.exchange, Exchange::Bare);
    assert!(record.response && !record.native_kernel);
    assert!(
        record
            .identity
            .contains("seminumerical exchange (grid level 2")
    );
    assert!(record.identity.contains("beside Coulomb from dense"));
}

#[test]
fn hartree_fock_converges_to_the_finite_basis_energy_inside_the_dense_bracket() {
    let system = System::new(water(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let scf = no_stability();
    let level = GridLevel::default().number();
    let exact = rhf::run(
        &Ctx::new(),
        &system.mol,
        &system.basis,
        &MdEngine::new(),
        native(scf),
    )
    .expect("dense");

    let work = job(&system, &dense, None, Reference::Restricted, level, scf);
    let finite = cosx::run(&Ctx::new(), &work).expect("finite-basis");
    let molecular = cosx::run_molecular(&Ctx::new(), &work, DENSE).expect("molecular");
    compare(
        "RHF water/6-31G",
        &finite,
        &molecular,
        exact.energy_total,
        atoms,
    );
    assert!((molecular.provider.exact_exchange - 1.0).abs() < f64::EPSILON);
    assert_eq!(molecular.provider.contribution, None);
    println!(
        "cosx RHF water/6-31G: dense molecular driver {} iterations",
        exact.iterations
    );
}

/// A hybrid functional: the driver scales the bare seminumerical exchange by
/// the functional's fraction, once. The finite-basis driver refuses the
/// Newton rescue beside a contribution; the molecular one runs with it armed.
#[test]
fn a_hybrid_functional_converges_to_the_finite_basis_energy_inside_the_dense_bracket() {
    let system = System::new(water(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let term = xc(&system, Box::new(B3lyp));
    let level = GridLevel::default().number();
    let exact = rhf::run_with(
        &Ctx::new(),
        &system.mol,
        &system.basis,
        &MdEngine::new(),
        native(no_stability()),
        Some(&term),
    )
    .expect("dense");

    let finite = cosx::run(
        &Ctx::new(),
        &job(
            &system,
            &dense,
            Some(&term),
            Reference::Restricted,
            level,
            contributed::Settings::default().scf,
        ),
    )
    .expect("finite-basis");
    let molecular = cosx::run_molecular(
        &Ctx::new(),
        &job(
            &system,
            &dense,
            Some(&term),
            Reference::Restricted,
            level,
            no_stability(),
        ),
        DENSE,
    )
    .expect("molecular");
    compare(
        "B3LYP water/6-31G",
        &finite,
        &molecular,
        exact.energy_total,
        atoms,
    );
    let fraction = FockContribution::exact_exchange(&term);
    assert!((molecular.provider.exact_exchange - fraction).abs() < f64::EPSILON);
    assert!((molecular.outcome.exact_exchange - fraction).abs() < f64::EPSILON);
    assert_eq!(molecular.provider.second_order, SecondOrderMode::OnStall);
    assert!(molecular.provider.contribution.is_some());
}

#[test]
fn an_open_shell_converges_to_the_finite_basis_energy_inside_the_dense_bracket() {
    let system = System::new(water_cation(), "6-31G");
    let atoms = system.mol.atoms.len();
    let dense = system.dense();
    let scf = no_stability();
    let level = GridLevel::default().number();
    let exact = uhf::run(
        &Ctx::new(),
        &system.mol,
        &system.basis,
        &MdEngine::new(),
        native(scf),
    )
    .expect("dense");
    let work = job(&system, &dense, None, Reference::Unrestricted, level, scf);
    let finite = cosx::run(&Ctx::new(), &work).expect("finite-basis");
    let molecular = cosx::run_molecular(&Ctx::new(), &work, DENSE).expect("molecular");
    compare(
        "UHF water+/6-31G",
        &finite,
        &molecular,
        exact.energy_total,
        atoms,
    );
    println!(
        "cosx UHF water+/6-31G: dense molecular driver {} iterations",
        exact.iterations
    );
}

/// The response statement, exercised: the Hartree–Fock stability analysis
/// runs on the grid exchange, and its eigenvalues are the dense ones to
/// within what the grid moves them.
#[test]
fn the_stability_analysis_runs_on_the_seminumerical_exchange() {
    let system = System::new(water(), "STO-3G");
    let dense = system.dense();
    let scf = finite_basis::Settings::default();
    assert_eq!(scf.stability.mode, StabilityMode::Check);
    let exact = rhf::run(
        &Ctx::new(),
        &system.mol,
        &system.basis,
        &MdEngine::new(),
        native(scf),
    )
    .expect("dense");
    let molecular = cosx::run_molecular(
        &Ctx::new(),
        &job(&system, &dense, None, Reference::Restricted, 2, scf),
        DENSE,
    )
    .expect("molecular");
    let Converged::Restricted(state) = &molecular.outcome.state else {
        panic!("a restricted job returned an unrestricted state");
    };
    let got = state.stability.expect("the analysis ran");
    let want = exact.stability.expect("the dense analysis ran");
    println!(
        "cosx stability water/STO-3G: internal {:.6} (dense {:.6}), triplet {:.6} ({:.6}), \
         complex {:.6} ({:.6})",
        got.internal,
        want.internal,
        got.spin.expect("triplet"),
        want.spin.expect("triplet"),
        got.complex.expect("complex"),
        want.complex.expect("complex"),
    );
    for (g, w) in [
        (Some(got.internal), Some(want.internal)),
        (got.spin, want.spin),
        (got.complex, want.complex),
        (got.spin_flip, want.spin_flip),
    ] {
        let (g, w) = (g.expect("class analysed"), w.expect("class analysed"));
        assert!(w > 0.0, "the dense reference is stable");
        assert!((g - w).abs() < 2e-3, "{g} vs {w}");
    }
    assert_eq!(molecular.provider.stability, StabilityMode::Check);
}

#[test]
fn what_the_composition_does_not_declare_is_refused_by_name() {
    let system = System::new(water(), "STO-3G");
    let dense = system.dense();
    let scf = no_stability();
    let work = job(&system, &dense, None, Reference::Restricted, 1, scf);
    let molecular = cosx::run_molecular(&Ctx::new(), &work, DENSE).expect("molecular");
    for (consumer, words) in [
        (Consumer::Gradient, "an analytic nuclear gradient"),
        (Consumer::Hessian, "an analytic nuclear Hessian"),
        (
            Consumer::Polarizability,
            "an analytic polarizability response",
        ),
    ] {
        let error = molecular.provider.require(consumer).expect_err("refused");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains(words), "{text}");
        assert!(
            text.contains("seminumerical exchange (grid level 1"),
            "{text}"
        );
    }
    assert!(
        molecular
            .outcome
            .budget
            .omitted
            .iter()
            .any(|note| note.contains("supplied two-electron interaction")),
        "the state names the approximation its residue does not cover"
    );

    // Orbital frames belong to the other driver.
    let frame = &system.rhf(&dense).coefficients;
    let framed = Job {
        guess: Some([frame, frame]),
        ..work
    };
    let error = cosx::run_molecular(&Ctx::new(), &framed, DENSE).expect_err("guess");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("named guess"), "{error}");

    // A pure functional has no exchange for the grid to supply.
    let pure = xc(&system, Box::new(Pbe));
    let error = cosx::run_molecular(
        &Ctx::new(),
        &Job {
            xc: Some(&pure),
            ..work
        },
        DENSE,
    )
    .expect_err("pure");
    assert_eq!(error.code(), "UNSUPPORTED");

    // An open shell under a restricted reference.
    let cation = System::new(water_cation(), "STO-3G");
    let cation_dense = cation.dense();
    let error = cosx::run_molecular(
        &Ctx::new(),
        &job(&cation, &cation_dense, None, Reference::Restricted, 1, scf),
        DENSE,
    )
    .expect_err("open shell");
    assert_eq!(error.code(), "INVALID_INPUT");

    // Memory and cancellation, through the exchange's own admission.
    let tight = Ctx::new().with_memory_limit(1 << 12);
    let error = cosx::run_molecular(&tight, &work, DENSE).expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = cosx::run_molecular(&cancelled, &work, DENSE).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}

#[test]
fn the_molecular_seminumerical_run_is_bitwise_identical_at_one_two_and_eight_threads() {
    let system = System::new(water_cation(), "STO-3G");
    let dense = system.dense();
    let work = job(
        &system,
        &dense,
        None,
        Reference::Unrestricted,
        1,
        no_stability(),
    );
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| cosx::run_molecular(&Ctx::new(), &work, DENSE).expect("molecular"))
    };
    let reference = run(1);
    for threads in [2, 8] {
        let got = run(threads);
        assert_eq!(
            got.outcome.energy_total.to_bits(),
            reference.outcome.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(
            iterations(&got.outcome.state),
            iterations(&reference.outcome.state)
        );
        assert_eq!(
            got.outcome.grid.change.to_bits(),
            reference.outcome.grid.change.to_bits()
        );
    }
}
