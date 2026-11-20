//! The RI-J + COSX route through the molecular drivers, against the dense
//! and the density-fitted native runs.
//!
//! What is held: the route's energy is the native energy to within the
//! exchange grid's error, which is printed per atom; the iteration count is
//! the native one to within two; the final-grid energy of a schedule is the
//! energy an SCF converged on the final grid itself reaches, to second order
//! in the difference of the grids; the split and the stored Coulomb halves
//! give the same energy; the driver applies a hybrid's fraction; and the
//! route's bits do not depend on the thread count.
//!
//! The quadratures are the fixtures of `qemicore-ints`
//! (`tests/seminumerical_support`), not production grid levels: this crate
//! sits below the grid generator. The errors printed are those of these
//! grids.

#[path = "../../qemicore-ints/tests/seminumerical_support/mod.rs"]
mod seminumerical_support;

mod provider_support;

use provider_support::Fraction;
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_ints::rij::split::SplitRij;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::Options;
use qemicore_ints::seminumerical_k::exchange::{Exchange, Fitting, Kernel, Settings};
use qemicore_ints::seminumerical_k::route::Coulomb;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Repulsion, Screening, df};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::finite_basis::RhfResult;
use qemicore_scf::provider::rijcosx::{self, Route, Scheduled};
use qemicore_scf::provider::{Consumer, Exchange as Scaling};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rhf, uhf};
use qemicore_tensor::dense::Matrix;
use seminumerical_support::{Grid, overlap, water, water_cation};

const AUXILIARY: &str = "def2-universal-JKFIT";

struct System {
    mol: Molecule,
    basis: BasisSet,
    overlap: Matrix<f64>,
}

impl System {
    fn new(mol: Molecule, basis: &str) -> Self {
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let overlap = overlap(&Ctx::new(), &mol, &basis);
        Self {
            mol,
            basis,
            overlap,
        }
    }

    fn exchange(&self, radial: usize, degree: usize, kernel: Kernel) -> Exchange {
        let ctx = Ctx::new();
        let grid = Grid::new(&ctx, &self.mol, &self.basis, radial, degree);
        Exchange::new(
            &ctx,
            &self.basis,
            grid.quadrature(),
            &self.overlap,
            Settings {
                fitting: Fitting::Overlap,
                screening: PairScreening::default(),
                kernel,
            },
            &format!("fixture grid, {radial} shells of degree {degree}"),
        )
        .expect("exchange")
    }

    fn dense(&self) -> Repulsion {
        Repulsion::Dense(
            MdEngine::new()
                .eri_dense(
                    &Ctx::new(),
                    &self.basis,
                    Screening { threshold: 1e-14 },
                    Derivative::Value,
                )
                .expect("eri"),
        )
    }

    fn fitted(&self) -> Repulsion {
        let auxiliary = BasisSet::build(AUXILIARY, &self.mol).expect("auxiliary");
        Repulsion::Fitted(df::fit(&Ctx::new(), &self.basis, &auxiliary).expect("fit"))
    }

    fn atoms(&self) -> f64 {
        self.mol.atoms.len() as f64
    }
}

fn batched() -> Kernel {
    Kernel::Batched(Options::default())
}

/// The defaults with the post-SCF stability analysis off: it is a few dozen
/// more builds and asks nothing most of these tests need.
fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

fn micro_per_atom(energy: f64, reference: f64, atoms: f64) -> f64 {
    (energy - reference) * 1e6 / atoms
}

#[test]
fn hartree_fock_on_the_route_tracks_the_dense_run() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water(), "cc-pvdz");
    let atoms = system.atoms();
    let dense = rhf::run(&ctx, &system.mol, &system.basis, &engine, settings()).expect("dense");
    let exact = system.dense();
    let small = system.exchange(16, 9, batched());
    let large = system.exchange(24, 13, batched());

    // Exact J: the exchange grid is the only approximation.
    let scheduled = rijcosx::run_rhf(
        &ctx,
        &system.mol,
        &system.basis,
        &engine,
        settings(),
        Route {
            coulomb: Coulomb::Provider(&exact),
            coulomb_label: "dense integrals",
            iterations: &small,
            last: Some(&large),
        },
        None,
    )
    .expect("scheduled");
    let schedule = scheduled.schedule.as_ref().expect("a schedule");
    let state = &scheduled.outcome.scf;
    let direct = rijcosx::run_rhf(
        &ctx,
        &system.mol,
        &system.basis,
        &engine,
        settings(),
        Route {
            coulomb: Coulomb::Provider(&exact),
            coulomb_label: "dense integrals",
            iterations: &large,
            last: None,
        },
        None,
    )
    .expect("large grid");
    assert!(direct.schedule.is_none());

    let iterations_error = micro_per_atom(schedule.energy_iterations, dense.energy_total, atoms);
    let final_error = micro_per_atom(schedule.energy_final, dense.energy_total, atoms);
    let self_consistency = schedule.energy_final - direct.outcome.scf.energy_total;
    println!(
        "RHF H2O/cc-pVDZ, exact J + COSX: dense {} iterations, route {} iterations; error \
         against dense {iterations_error:+.2} µEh/atom on {} points, {final_error:+.2} µEh/atom \
         with the final energy on {} points; final-grid energy minus the SCF converged on that \
         grid {self_consistency:+.3e} Eh; largest K element change between grids {:.3e}",
        dense.iterations,
        state.iterations,
        schedule.points_iterations,
        schedule.points_final,
        schedule.matrix_change,
    );

    // The reported energy is the final grid's.
    assert_eq!(
        state.energy_total.to_bits(),
        schedule.energy_final.to_bits()
    );
    assert!((schedule.energy_final - schedule.energy_iterations - schedule.change).abs() < 1e-12);
    assert!(
        (schedule.change - (schedule.exchange_final - schedule.exchange_iterations)).abs() < 1e-12,
        "Hartree-Fock scales the step by one"
    );
    assert!(
        (state.energy_total - state.energy_electronic - state.energy_constant).abs() < 1e-10,
        "the electronic energy moved with the total"
    );
    assert!(schedule.points_final > schedule.points_iterations);

    assert!(
        iterations_error.abs() < 500.0,
        "{iterations_error} µEh/atom"
    );
    assert!(final_error.abs() < 80.0, "{final_error} µEh/atom");
    assert!(
        final_error.abs() < iterations_error.abs(),
        "the final grid did not improve on the iteration grid"
    );
    // Second order in the difference of the two exchange operators.
    assert!(
        self_consistency.abs() < 5e-6,
        "the final-grid energy is {self_consistency:e} from that grid's own SCF"
    );
    assert!(
        state.iterations.abs_diff(dense.iterations) <= 2,
        "{} iterations against the dense run's {}",
        state.iterations,
        dense.iterations
    );

    assert_recorded(&scheduled);
}

/// The step is in the budget as a measurement, and the record says what the
/// route is and what cannot be derived from it.
fn assert_recorded(scheduled: &Scheduled<RhfResult>) {
    let schedule = scheduled.schedule.as_ref().expect("a schedule");
    let state = &scheduled.outcome.scf;
    let term = state.budget.terms.last().expect("a schedule term");
    assert_eq!(term.kind, TermKind::Numeric);
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!((term.plus - schedule.change.abs()).abs() < 1e-15);
    assert!(
        term.source
            .as_deref()
            .is_some_and(|s| s.contains("grid schedule") && s.contains("not a bound"))
    );
    assert!(
        state
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("quadrature error"))
    );
    let record = &scheduled.outcome.provider;
    assert!(record.identity.contains("16 shells of degree 9"));
    assert!(record.identity.contains("final energy with"));
    assert!(record.identity.contains("24 shells of degree 13"));
    assert!(record.identity.contains("dense integrals"));
    assert_eq!(record.exchange, Scaling::Bare);
    assert!(record.response && !record.native_kernel);
    assert!(matches!(
        record.require(Consumer::Gradient),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn the_fitted_coulomb_half_is_the_fitted_run_and_split_is_stored() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water(), "cc-pvdz");
    let atoms = system.atoms();
    let fitted_native = rhf::run(
        &ctx,
        &system.mol,
        &system.basis,
        &engine,
        ScfSettings {
            fock: FockBuild::DensityFitted {
                auxiliary: AUXILIARY,
            },
            ..settings()
        },
    )
    .expect("fitted");
    let stored = system.fitted();
    let auxiliary = BasisSet::build(AUXILIARY, &system.mol).expect("auxiliary");
    let split = SplitRij::new(&ctx, &system.basis, &auxiliary).expect("split");
    let small = system.exchange(16, 9, batched());
    let large = system.exchange(24, 13, batched());
    let run = |coulomb: Coulomb<'_>| {
        rijcosx::run_rhf(
            &ctx,
            &system.mol,
            &system.basis,
            &engine,
            settings(),
            Route {
                coulomb,
                coulomb_label: AUXILIARY,
                iterations: &small,
                last: Some(&large),
            },
            None,
        )
        .expect("route")
    };
    let on_stored = run(Coulomb::Stored(&stored));
    let on_split = run(Coulomb::Split(&split));
    let error = micro_per_atom(
        on_stored.outcome.scf.energy_total,
        fitted_native.energy_total,
        atoms,
    );
    let apart = on_split.outcome.scf.energy_total - on_stored.outcome.scf.energy_total;
    println!(
        "RHF H2O/cc-pVDZ, RI-J + COSX against RI-JK ({AUXILIARY}): {error:+.2} µEh/atom, {} \
         iterations against {}; split against stored Coulomb half {apart:+.3e} Eh",
        on_stored.outcome.scf.iterations, fitted_native.iterations,
    );
    assert!(error.abs() < 60.0, "{error} µEh/atom against RI-JK");
    assert!(
        on_stored
            .outcome
            .scf
            .iterations
            .abs_diff(fitted_native.iterations)
            <= 2
    );
    assert!(apart.abs() < 1e-8, "split and stored differ by {apart:e}");
    assert!(
        on_stored
            .outcome
            .provider
            .identity
            .contains("RI-J from the stored fitted tensor")
    );
    assert!(on_split.outcome.provider.identity.contains("split RI-J"));
    assert!(on_split.outcome.provider.identity.contains(AUXILIARY));
}

#[test]
fn the_driver_scales_the_exchange_of_a_hybrid() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water(), "cc-pvdz");
    let atoms = system.atoms();
    let fraction = Fraction(0.25);
    let dense = rhf::run_with(
        &ctx,
        &system.mol,
        &system.basis,
        &engine,
        settings(),
        Some(&fraction),
    )
    .expect("dense");
    let exact = system.dense();
    let small = system.exchange(16, 9, batched());
    let large = system.exchange(24, 13, batched());
    let run = rijcosx::run_rhf(
        &ctx,
        &system.mol,
        &system.basis,
        &engine,
        settings(),
        Route {
            coulomb: Coulomb::Provider(&exact),
            coulomb_label: "dense integrals",
            iterations: &small,
            last: Some(&large),
        },
        Some(&fraction),
    )
    .expect("route");
    let schedule = run.schedule.as_ref().expect("a schedule");
    let error = micro_per_atom(schedule.energy_final, dense.energy_total, atoms);
    println!(
        "quarter-exchange model, H2O/cc-pVDZ: {error:+.2} µEh/atom against dense, {} iterations \
         against {}",
        run.outcome.scf.iterations, dense.iterations
    );
    assert!((run.outcome.provider.exact_exchange - 0.25).abs() < f64::EPSILON);
    assert!(
        (schedule.change - 0.25 * (schedule.exchange_final - schedule.exchange_iterations)).abs()
            < 1e-12
    );
    assert!(error.abs() < 10.0, "{error} µEh/atom");
    assert!(run.outcome.scf.iterations.abs_diff(dense.iterations) <= 2);
}

#[test]
fn the_unrestricted_route_tracks_the_dense_run() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water_cation(), "6-31G");
    let atoms = system.atoms();
    let dense = uhf::run(&ctx, &system.mol, &system.basis, &engine, settings()).expect("dense");
    let stored = system.fitted();
    let exact = system.dense();
    let small = system.exchange(16, 9, batched());
    let large = system.exchange(24, 13, batched());
    let run = |coulomb: Coulomb<'_>, label: &str| {
        rijcosx::run_uhf(
            &ctx,
            &system.mol,
            &system.basis,
            &engine,
            settings(),
            Route {
                coulomb,
                coulomb_label: label,
                iterations: &small,
                last: Some(&large),
            },
            None,
        )
        .expect("route")
    };
    let on_exact = run(Coulomb::Provider(&exact), "dense integrals");
    let on_fit = run(Coulomb::Stored(&stored), AUXILIARY);
    let schedule = on_exact.schedule.as_ref().expect("a schedule");
    let error = micro_per_atom(schedule.energy_final, dense.energy_total, atoms);
    let coarse = micro_per_atom(schedule.energy_iterations, dense.energy_total, atoms);
    let with_fit = micro_per_atom(on_fit.outcome.scf.energy_total, dense.energy_total, atoms);
    println!(
        "UHF H2O+/6-31G: exact J + COSX {coarse:+.2} µEh/atom on the iteration grid, \
         {error:+.2} µEh/atom on the final grid; RI-J + COSX {with_fit:+.2} µEh/atom; {} \
         iterations against {}; <S²> {:.6} against {:.6}",
        on_exact.outcome.scf.iterations,
        dense.iterations,
        on_exact.outcome.scf.s_squared,
        dense.s_squared,
    );
    assert!(error.abs() < 80.0, "{error} µEh/atom");
    assert!(
        coarse.abs() < 300.0,
        "{coarse} µEh/atom on the iteration grid"
    );
    assert!(with_fit.abs() < 120.0, "{with_fit} µEh/atom with the fit");
    assert!(on_exact.outcome.scf.iterations.abs_diff(dense.iterations) <= 2);
    assert!((on_exact.outcome.scf.s_squared - dense.s_squared).abs() < 1e-3);
}

#[test]
fn the_route_does_not_depend_on_the_thread_count() {
    let engine = MdEngine::new();
    let system = System::new(water(), "STO-3G");
    let stored = system.fitted();
    let small = system.exchange(8, 5, batched());
    let large = system.exchange(12, 7, batched());
    let run = || {
        let state = rijcosx::run_rhf(
            &Ctx::new(),
            &system.mol,
            &system.basis,
            &engine,
            settings(),
            Route {
                coulomb: Coulomb::Stored(&stored),
                coulomb_label: AUXILIARY,
                iterations: &small,
                last: Some(&large),
            },
            None,
        )
        .expect("route");
        let density: Vec<u64> = state
            .outcome
            .scf
            .density
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (
            state.outcome.scf.energy_total.to_bits(),
            state.outcome.scf.iterations,
            density,
        )
    };
    let reference = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(run);
    for threads in [2, 6] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(run);
        assert_eq!(got, reference, "{threads} threads changed the run");
    }
}

#[test]
fn the_kernels_converge_to_the_same_state_and_the_stability_analysis_runs() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water(), "STO-3G");
    let stored = system.fitted();
    let run = |kernel: Kernel, settings: ScfSettings| {
        let exchange = system.exchange(12, 7, kernel);
        rijcosx::run_rhf(
            &ctx,
            &system.mol,
            &system.basis,
            &engine,
            settings,
            Route {
                coulomb: Coulomb::Stored(&stored),
                coulomb_label: AUXILIARY,
                iterations: &exchange,
                last: None,
            },
            None,
        )
        .expect("route")
    };
    let per_point = run(Kernel::PerPoint, settings());
    let fast = run(batched(), settings());
    let apart = fast.outcome.scf.energy_total - per_point.outcome.scf.energy_total;
    assert!(apart.abs() < 1e-10, "the kernels end {apart:e} apart");
    assert_eq!(
        fast.outcome.scf.iterations,
        per_point.outcome.scf.iterations
    );

    // The response statement is used: the default stability analysis takes
    // its products from the grid exchange.
    let analysed = run(batched(), ScfSettings::default());
    assert!(
        analysed.outcome.scf.stability.is_some(),
        "the default settings analyse a Hartree-Fock state"
    );
    assert!(
        (analysed.outcome.scf.energy_total - fast.outcome.scf.energy_total).abs() < 1e-9,
        "the analysis found another state"
    );
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let system = System::new(water(), "STO-3G");
    let exact = system.dense();
    let exchange = system.exchange(8, 5, batched());
    let other = System::new(water(), "6-31G").exchange(8, 5, batched());
    let attempt = |route: Route<'_>, fraction: Option<&Fraction>| {
        rijcosx::run_rhf(
            &ctx,
            &system.mol,
            &system.basis,
            &engine,
            settings(),
            route,
            fraction.map(|f| f as &dyn qemicore_scf::fock::FockContribution),
        )
        .expect_err("refused")
    };
    let route = Route {
        coulomb: Coulomb::Provider(&exact),
        coulomb_label: "dense integrals",
        iterations: &exchange,
        last: None,
    };

    // No exact exchange: there is nothing for the grid to build.
    assert!(matches!(
        attempt(route, Some(&Fraction(0.0))),
        QError::Unsupported { .. }
    ));
    let field = |err: QError| match err {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected InvalidInput, got {other:?}"),
    };
    assert_eq!(
        field(attempt(
            Route {
                coulomb_label: " ",
                ..route
            },
            None
        )),
        "scf.provider.rijcosx.coulomb_label"
    );
    assert_eq!(
        field(attempt(
            Route {
                last: Some(&exchange),
                ..route
            },
            None
        )),
        "scf.provider.rijcosx.last"
    );
    assert_eq!(
        field(attempt(
            Route {
                last: Some(&other),
                ..route
            },
            None
        )),
        "scf.provider.rijcosx.last"
    );
    assert_eq!(
        field(attempt(
            Route {
                coulomb: Coulomb::Stored(&exact),
                ..route
            },
            None
        )),
        "integrals.seminumerical_exchange.coulomb"
    );
}
