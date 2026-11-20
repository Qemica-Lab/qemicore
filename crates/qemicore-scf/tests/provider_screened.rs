//! Screened direct SCF through the molecular drivers, held to its own bound.
//!
//! The reference for "what did the screening leave out" is the dense
//! four-index array, summed over in `provider_support` without any of the
//! drivers' assembly: the reported energy must lie within the returned bound
//! of the unscreened energy functional evaluated at the same density. The
//! distance to a separately converged unscreened run is checked too, with
//! the two convergence residues allowed for, and the looseness of the bound
//! is printed rather than left to be assumed.
//!
//! The system is two water molecules six ångström apart in a minimal basis:
//! far enough that a loose threshold has quartets to skip, small enough for
//! a debug build.

mod provider_support;

use provider_support::{Fraction, closed_shell_energy, dense, molecule, native, open_shell_energy};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_ints::screening::DensityScreening;
use qemicore_ints::{Direct, MdEngine, Repulsion, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::grad::analytic;
use qemicore_scf::provider::{self, Consumer, screened};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};

fn dimer(charge: i32, multiplicity: u32) -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("H", [0.0, -0.757, 0.587]),
            ("O", [6.0, 0.0, 0.0]),
            ("H", [6.0, 0.757, 0.587]),
            ("H", [6.0, -0.757, 0.587]),
        ],
        charge,
        multiplicity,
    )
}

/// The stability analysis is a few dozen more builds and asks nothing these
/// tests need; the Newton rescue stays armed.
fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// What two convergence residues at the default threshold can move an
/// energy by, generously.
const CONVERGENCE_SLACK: f64 = 1e-7;
/// Rounding of the four-index reference sum.
const ROUNDING: f64 = 1e-10;

#[test]
fn the_closed_shell_energy_lies_within_the_propagated_bound() {
    let mol = dimer(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let eri = integrals.as_dense().expect("dense");
    let unscreened = rhf::run(&Ctx::new(), &mol, &basis, &engine, settings()).expect("dense");

    let mut previous_bound = 0.0;
    // A threshold looser than the convergence asked for leaves a Fock map
    // too rough to converge on, so the loosest case asks for less.
    for (threshold, convergence) in [(1e-10, 1e-8), (1e-9, 1e-8), (1e-6, 1e-5)] {
        let scf = ScfSettings {
            convergence,
            ..settings()
        };
        let run = screened::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            scf,
            DensityScreening { threshold },
            None,
        )
        .expect("screened");
        let report = run.screening;
        let state = &run.outcome.scf;
        let at_density = closed_shell_energy(&mol, &basis, eri, &state.density, 1.0);
        let functional_error = (state.energy_total - at_density).abs();
        let converged_error = (state.energy_total - unscreened.energy_total).abs();
        println!(
            "RHF (H2O)2/STO-3G, tau = {threshold:.0e}: {} iterations, {} builds, {} of {} \
             quartet tests digested into K; |E - E_unscreened[P]| = {functional_error:.2e}, \
             |E - E_converged| = {converged_error:.2e}, bound {:.2e} Eh",
            state.iterations,
            report.ledger.builds,
            report.ledger.counts.exchange,
            report.ledger.counts.quartets,
            report.energy_bound,
        );
        assert!((report.threshold - threshold).abs() < f64::EPSILON);
        assert!(report.ledger.builds >= u64::from(state.iterations));
        assert!(
            report.ledger.counts.exchange < report.ledger.counts.quartets,
            "nothing was screened out of the exchange"
        );
        assert!(report.energy_bound > 0.0 && report.energy_bound.is_finite());
        assert!(
            functional_error <= report.energy_bound + ROUNDING,
            "{functional_error:e} exceeds the bound {:e}",
            report.energy_bound
        );
        assert!(
            converged_error <= report.energy_bound + 10.0 * convergence,
            "{converged_error:e} exceeds the bound {:e}",
            report.energy_bound
        );
        assert!(report.energy_bound > previous_bound, "a looser threshold");
        previous_bound = report.energy_bound;

        // The bound is in the budget, as a bound, with its provenance.
        let term = state.budget.terms.last().expect("a screening term");
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert!((term.plus - report.energy_bound).abs() < f64::EPSILON);
        assert!(
            term.source
                .as_deref()
                .is_some_and(|s| s.contains("density-weighted Schwarz screening"))
        );
        assert!(run.outcome.provider.identity.contains("density-weighted"));
        assert!(run.outcome.provider.density_differences);
        assert!(run.outcome.provider.native_kernel && run.outcome.provider.response);
    }
}

#[test]
fn open_shell_and_hybrid_energies_lie_within_their_bounds() {
    // A hydroxyl radical beside a distant water: an open shell whose hole
    // has one place to be.
    let cation = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("O", [6.0, 0.0, 0.0]),
            ("H", [6.0, 0.757, 0.587]),
            ("H", [6.0, -0.757, 0.587]),
        ],
        0,
        2,
    );
    let basis = BasisSet::build("STO-3G", &cation).expect("basis");
    let engine = MdEngine::new();
    let integrals = dense(&basis);
    let eri = integrals.as_dense().expect("dense");
    let screening = DensityScreening { threshold: 1e-11 };
    // The open shell converges on level-shifted DIIS in about a hundred
    // single builds; the Newton rescue would spend more builds than that,
    // and at a looser threshold the screening noise holds the residual above
    // 1e-8 altogether (3e-8 at 1e-9, measured on this system).
    let mut open = settings();
    open.second_order.mode = SecondOrderMode::Off;
    open.level_shift = 0.6;
    open.max_iterations = 200;

    for (label, fraction, term) in [
        ("UHF", 1.0, None),
        (
            "UHF with three quarters of exchange",
            0.75,
            Some(Fraction(0.75)),
        ),
    ] {
        let term = term
            .as_ref()
            .map(|t| t as &dyn qemicore_scf::fock::FockContribution);
        let run = screened::run_uhf(&Ctx::new(), &cation, &basis, &engine, open, screening, term)
            .expect("screened");
        let state = &run.outcome.scf;
        let at_density = open_shell_energy(
            &cation,
            &basis,
            eri,
            [&state.alpha.density, &state.beta.density],
            fraction,
        );
        let error = (state.energy_total - at_density).abs();
        // The unscreened reference converges on the same shifted DIIS, more
        // slowly and along a trajectory that last-bit changes in the Fock
        // build move: 175 iterations on the dense array, 244 on the packed
        // integrals the native driver holds since 2026-10-31. It is the
        // reference here, not the run under test, so it gets the headroom.
        let mut reference = open;
        reference.max_iterations = 400;
        let unscreened =
            uhf::run_with(&Ctx::new(), &cation, &basis, &engine, reference, term).expect("dense");
        let converged = (state.energy_total - unscreened.energy_total).abs();
        println!(
            "{label} OH...H2O/STO-3G, tau = 1e-11: |E - E_unscreened[P]| = {error:.2e}, \
             |E - E_converged| = {converged:.2e}, bound {:.2e} Eh",
            run.screening.energy_bound
        );
        assert!(error <= run.screening.energy_bound + ROUNDING);
        assert!(converged <= run.screening.energy_bound + CONVERGENCE_SLACK);
        assert!((run.outcome.provider.exact_exchange - fraction).abs() < f64::EPSILON);
    }

    // A closed-shell hybrid: the exchange bound enters with its fraction.
    let neutral = dimer(0, 1);
    let basis = BasisSet::build("STO-3G", &neutral).expect("basis");
    let integrals = dense(&basis);
    let eri = integrals.as_dense().expect("dense");
    let quarter = Fraction(0.25);
    let screening = DensityScreening { threshold: 1e-9 };
    let hybrid = screened::run_rhf(
        &Ctx::new(),
        &neutral,
        &basis,
        &engine,
        settings(),
        screening,
        Some(&quarter),
    )
    .expect("screened");
    let at_density = closed_shell_energy(&neutral, &basis, eri, &hybrid.outcome.scf.density, 0.25);
    let error = (hybrid.outcome.scf.energy_total - at_density).abs();
    assert!(
        error <= hybrid.screening.energy_bound + ROUNDING,
        "{error:e}"
    );
    let full = screened::run_rhf(
        &Ctx::new(),
        &neutral,
        &basis,
        &engine,
        settings(),
        screening,
        None,
    )
    .expect("screened");
    println!(
        "RKS-like a = 0.25: |E - E_unscreened[P]| = {error:.2e}, bound {:.2e} Eh (a = 1: {:.2e})",
        hybrid.screening.energy_bound, full.screening.energy_bound
    );
}

/// With a threshold nothing falls under, the screened build digests every
/// quartet in the direct build's order, and the run is the unscreened direct
/// run through the same driver, to the bit.
#[test]
fn a_vanishing_threshold_is_the_unscreened_direct_run_to_the_bit() {
    let mol = dimer(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let unscreened = Repulsion::Direct(
        Direct::new(&Ctx::new(), &basis, Screening { threshold: 0.0 }).expect("direct"),
    );
    let want = provider::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings(),
        native(&unscreened, "direct, unscreened"),
        None,
    )
    .expect("unscreened");
    let got = screened::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings(),
        DensityScreening {
            threshold: f64::MIN_POSITIVE,
        },
        None,
    )
    .expect("screened");
    let state = &got.outcome.scf;
    assert_eq!(
        state.energy_total.to_bits(),
        want.scf.energy_total.to_bits()
    );
    assert_eq!(state.iterations, want.scf.iterations);
    assert_eq!(state.residual.to_bits(), want.scf.residual.to_bits());
    for (g, w) in state
        .coefficients
        .as_slice()
        .iter()
        .zip(want.scf.coefficients.as_slice())
    {
        assert_eq!(g.to_bits(), w.to_bits());
    }
    // Only quartets whose estimate underflows are left out — a density
    // block that is zero by symmetry — and what they could have added is
    // bounded by the same vanishing number.
    let ledger = got.screening.ledger;
    println!(
        "tau -> 0: {} of {} quartet tests digested into J, {} into K; bounds J {:e}, K {:e}, \
         energy {:e} Eh",
        ledger.counts.coulomb,
        ledger.counts.quartets,
        ledger.counts.exchange,
        ledger.total_coulomb_bound,
        ledger.total_exchange_bound,
        got.screening.energy_bound
    );
    assert!(ledger.total_coulomb_bound < 1e-290);
    assert!(ledger.total_exchange_bound < 1e-290);
    assert!(got.screening.energy_bound < 1e-280);
}

/// At `1e-9`, not the `1e-7` this test used until 2026-11-01: at `1e-7` the
/// density-difference builds of this dimer leave the screened Fock map
/// history-dependent at the `1e-6` level, and since the integral kernel's
/// last-bit changes of commit bfbcde0 the run stalls there (residual 3e-6
/// after 1000 iterations) instead of reaching the default `1e-8`. The claim
/// here is the thread count, not the threshold; the screening is still asked
/// to drop work, and the test says so.
#[test]
fn the_screened_run_is_bitwise_identical_at_one_two_and_eight_threads() {
    let mol = dimer(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                screened::run_rhf(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &MdEngine::new(),
                    settings(),
                    DensityScreening { threshold: 1e-9 },
                    None,
                )
                .expect("screened")
            })
    };
    let reference = run(1);
    let counts = &reference.screening.ledger.counts;
    assert!(
        counts.exchange < counts.quartets,
        "the screening dropped nothing: {counts:?}"
    );
    for threads in [2, 8] {
        let got = run(threads);
        assert_eq!(
            got.outcome.scf.energy_total.to_bits(),
            reference.outcome.scf.energy_total.to_bits()
        );
        assert_eq!(got.screening, reference.screening, "{threads} threads");
    }
}

#[test]
fn thresholds_that_are_not_thresholds_are_refused_and_derivatives_are_allowed() {
    let mol = dimer(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    for threshold in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
        let error = screened::run_rhf(
            &Ctx::new(),
            &mol,
            &basis,
            &engine,
            settings(),
            DensityScreening { threshold },
            None,
        )
        .expect_err("threshold");
        assert_eq!(error.code(), "INVALID_INPUT", "{threshold}");
    }

    // The interaction is the Coulomb kernel: a molecular reference is handed
    // out, and its gradient is the dense run's to within what the screening
    // and the two convergences can move it.
    let run = screened::run_rhf(
        &Ctx::new(),
        &mol,
        &basis,
        &engine,
        settings(),
        DensityScreening::default(),
        None,
    )
    .expect("screened");
    let reference = run
        .outcome
        .molecular(Consumer::Gradient)
        .expect("native kernel");
    let dense_run = rhf::run(&Ctx::new(), &mol, &basis, &engine, settings()).expect("dense");
    let got = analytic::gradient(&Ctx::new(), &mol, &basis, &reference).expect("gradient");
    let want = analytic::gradient(&Ctx::new(), &mol, &basis, &dense_run).expect("gradient");
    for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
        assert!((g - w).abs() < 1e-6, "{g} vs {w}");
    }

    // Admission: the declared workspace of the paired build is checked
    // before the iteration starts.
    let tight = Ctx::new().with_memory_limit(1 << 16);
    let error = screened::run_rhf(
        &tight,
        &mol,
        &basis,
        &engine,
        settings(),
        DensityScreening::default(),
        None,
    )
    .expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
    tight.cancel_token().cancel();
    let error = screened::run_rhf(
        &tight,
        &mol,
        &basis,
        &engine,
        settings(),
        DensityScreening::default(),
        None,
    )
    .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}
