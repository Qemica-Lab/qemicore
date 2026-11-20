//! The quasi-Newton and second-order CASSCF optimisers
//! (`casscf::Settings::optimizer`) against the default iteration.
//!
//! All three minimise one function with one exact gradient, so what is
//! tested is that they arrive at the same point — the default's energy to
//! the convergence threshold, its natural occupations, a stationary point
//! with no descending mode — in no more macro-iterations, on the cases the
//! default is slow on: an open-shell state and a state average, where the
//! orbital–configuration coupling it leaves out is large (measured tail
//! contraction 0.77 and 0.79 per iteration against 0.35 for closed-shell
//! LiH). The coupled Hessian of the second-order optimiser is checked
//! against the Hessian of the relaxed energy by central differences of the
//! exact gradient over every rotation, for one state, an equal-weight
//! average and an unequal-weight one, and by the convergence order it
//! gives. Then the contract: both configuration solvers, dense and
//! factorised integrals, cancellation, non-convergence with its history,
//! memory admission at the stated figure, the stored Hessian refused by
//! name, and bits that do not depend on the thread count.
//!
//! Every calculation is at most four electrons in four orbitals. Run with
//! `--nocapture` for the table of iterations, products and wall time.

mod factorized_support;
mod mr_factorized_support;

use std::sync::{Arc, Mutex};
use std::time::Instant;

use factorized_support::rotated;
use mr_factorized_support::{System, closed, lithium_hydride};
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_corr::active::ActiveSpace;
use qemicore_corr::casci::{Sector, Solver};
use qemicore_corr::casscf::{
    self, CasscfResult, Optimizer, OrbitalHessian, Settings, StateAverage, factorized,
};
use qemicore_corr::cc::factorized::Factors;
use qemicore_tensor::dense::Matrix;

const ACCELERATED: [Optimizer; 2] = [Optimizer::QuasiNewton, Optimizer::SecondOrder];

/// Agreement required of converged energies, in Hartree: the default
/// tolerances stop at a gradient of `1e-6`, which is an energy error of
/// `½|g|²/λ ≈ 1e-11` at the curvatures here.
const ENERGY: f64 = 1e-9;

/// Water at the geometry the multireference job tests use, in bohr.
fn water() -> [(&'static str, [f64; 3]); 3] {
    let b = 1.0 / 0.529_177_210_903;
    [
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.757 * b, 0.587 * b]),
        ("H", [0.0, -0.757 * b, 0.587 * b]),
    ]
}

const TRIPLET: Sector = Sector { alpha: 3, beta: 1 };

fn with(optimizer: Optimizer) -> Settings {
    Settings {
        optimizer,
        ..Settings::default()
    }
}

fn run(
    ctx: &Ctx,
    system: &System,
    space: &ActiveSpace,
    sector: Sector,
    average: Option<&StateAverage>,
    settings: Settings,
) -> (CasscfResult, f64) {
    let reference = system.dense(&system.mol.coefficients);
    let start = Instant::now();
    let result = match average {
        None => casscf::run(ctx, &reference, space, sector, settings),
        Some(average) => {
            casscf::run_state_averaged(ctx, &reference, space, sector, average, settings)
        }
    }
    .expect("casscf");
    (result, start.elapsed().as_secs_f64())
}

/// Evaluations at trial orbitals: one per macro-iteration and one per
/// rejected step, and the relaxed check's own.
fn evaluations(result: &CasscfResult) -> u32 {
    let rejected: u32 = result.history.iter().map(|step| step.rejected_steps).sum();
    result.iterations + rejected + result.relaxed.map_or(0, |check| check.evaluations)
}

fn row(name: &str, optimizer: Optimizer, result: &CasscfResult, seconds: f64, base: f64) {
    let products: u32 = result.history.iter().map(|s| s.hessian_products).sum();
    let sigma: u32 = result.history.iter().map(|s| s.ci_products).sum();
    println!(
        "| {name} | {} | {} | {} | {products} | {sigma} | {seconds:.2} | {:+.1e} |",
        optimizer.name(),
        result.iterations,
        evaluations(result),
        result.energy_total - base,
    );
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The three optimisers on one case: the accelerated ones reach the
/// default's point. Returns the iteration counts, default first.
fn compare(
    ctx: &Ctx,
    name: &str,
    system: &System,
    space: &ActiveSpace,
    sector: Sector,
    average: Option<&StateAverage>,
) -> [u32; 3] {
    let (default, seconds) = run(
        ctx,
        system,
        space,
        sector,
        average,
        with(Optimizer::FixedDensity),
    );
    row(
        name,
        Optimizer::FixedDensity,
        &default,
        seconds,
        default.energy_total,
    );
    assert!(default.history.iter().all(|step| step.ci_products == 0));
    let mut counts = [default.iterations, 0, 0];
    for (slot, optimizer) in ACCELERATED.into_iter().enumerate() {
        let (result, seconds) = run(ctx, system, space, sector, average, with(optimizer));
        row(name, optimizer, &result, seconds, default.energy_total);
        let gap = (result.energy_total - default.energy_total).abs();
        assert!(gap < ENERGY, "{name} {}: {gap:e}", optimizer.name());
        // The same state, not another stationary point at that energy.
        assert!(
            largest_difference(&result.natural_occupations, &default.natural_occupations) < 1e-5,
            "{name} {}",
            optimizer.name()
        );
        assert!((result.spin_squared - default.spin_squared).abs() < 1e-6);
        assert!(result.gradient_norm <= Settings::default().gradient_tolerance);
        let lowest = result.lowest_curvature.expect("curvature");
        let reference = default.lowest_curvature.expect("curvature");
        match optimizer {
            // The convergence test is the default's: the fixed-density
            // Hessian at the same point.
            Optimizer::QuasiNewton => assert!((lowest - reference).abs() < 1e-4, "{name}"),
            // The relaxed energy curves below the fixed-density one, and
            // the point is a minimum of it.
            _ => assert!(
                lowest > 0.0 && lowest < reference + 1e-6,
                "{name}: {lowest}"
            ),
        }
        if let Some(states) = &result.state_average {
            for (state, expected) in states
                .iter()
                .zip(default.state_average.as_ref().expect("sa"))
            {
                assert!((state.energy_total - expected.energy_total).abs() < 1e-7);
            }
        }
        assert!(
            result.iterations <= default.iterations,
            "{name} {}: {} against {}",
            optimizer.name(),
            result.iterations,
            default.iterations
        );
        counts[slot + 1] = result.iterations;
    }
    counts
}

fn heading() {
    println!(
        "| case | optimiser | macro-iterations | evaluations (CI solves) | Hessian products | \
         CI products | wall s (debug) | E − E(default) |"
    );
    println!("|---|---|---|---|---|---|---|---|");
}

#[test]
fn each_optimiser_reaches_the_default_energy_in_no_more_iterations() {
    let ctx = Ctx::new();
    heading();
    let lih = System::new(&ctx, &lithium_hydride(), "STO-3G");
    let counts = compare(
        &ctx,
        "LiH/STO-3G CAS(2,2)",
        &lih,
        &lih.window(2, 2),
        closed(2),
        None,
    );
    assert_eq!(counts[0], 12);

    let water = System::new(&ctx, &water(), "6-31G");
    let counts = compare(
        &ctx,
        "water/6-31G CAS(2,2)",
        &water,
        &water.window(2, 2),
        closed(2),
        None,
    );
    assert_eq!(counts[0], 13);
    let counts = compare(
        &ctx,
        "water/6-31G CAS(4,4)",
        &water,
        &water.window(4, 4),
        closed(4),
        None,
    );
    assert_eq!(counts[0], 15);
    assert!(counts[2] <= 10, "{counts:?}");

    // The slow case: an open shell, where the default contracts by 0.77 per
    // iteration. Both accelerated optimisers take a third of its steps.
    let counts = compare(
        &ctx,
        "water/6-31G CAS(4,4) triplet",
        &water,
        &water.window(4, 4),
        TRIPLET,
        None,
    );
    assert_eq!(counts[0], 43);
    assert!(counts[1] <= 20 && counts[2] <= 20, "{counts:?}");
}

#[test]
fn a_state_average_converges_in_a_third_of_the_default_iterations() {
    let ctx = Ctx::new();
    heading();
    let water = System::new(&ctx, &water(), "6-31G");
    let average = StateAverage::equal(2).expect("weights");
    let counts = compare(
        &ctx,
        "water/6-31G CAS(4,4) two singlets",
        &water,
        &water.window(4, 4),
        closed(4),
        Some(&average),
    );
    assert_eq!(counts[0], 41);
    assert!(counts[1] <= 20 && counts[2] <= 14, "{counts:?}");
}

/// The lowest eigenvalue of the Hessian of the relaxed energy at
/// `coefficients`, by central differences of the exact gradient over every
/// rotation.
fn relaxed_curvature(
    ctx: &Ctx,
    system: &System,
    space: &ActiveSpace,
    sector: Sector,
    average: Option<&StateAverage>,
    coefficients: &Matrix<f64>,
) -> f64 {
    let gradient = |c: &Matrix<f64>| {
        let reference = system.dense(c);
        match average {
            None => casscf::orbital_gradient(ctx, &reference, space, sector, 0),
            Some(average) => {
                casscf::state_averaged_orbital_gradient(ctx, &reference, space, sector, average, 0)
            }
        }
        .expect("gradient")
    };
    let pairs = gradient(coefficients).rotations;
    let r = pairs.len();
    let h = 1e-4;
    let mut hessian = Matrix::zeros(r, r);
    for (j, &(a, p)) in pairs.iter().enumerate() {
        let plus = gradient(&rotated(coefficients, p, a, h)).values;
        let minus = gradient(&rotated(coefficients, p, a, -h)).values;
        for i in 0..r {
            hessian.set(i, j, (plus[i] - minus[i]) / (2.0 * h));
        }
    }
    let mut symmetric = Matrix::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            symmetric.set(i, j, 0.5 * (hessian.get(i, j) + hessian.get(j, i)));
        }
    }
    qemicore_tensor::linalg::eigh(ctx, &symmetric)
        .expect("eigh")
        .0[0]
}

#[test]
fn the_coupled_hessian_is_the_hessian_of_the_relaxed_energy() {
    let ctx = Ctx::new();
    let water = System::new(&ctx, &water(), "STO-3G");
    let space = water.window(4, 4);
    let equal = StateAverage::equal(2).expect("weights");
    let unequal = StateAverage::new(&[2.0, 1.0]).expect("weights");
    for (name, sector, average) in [
        ("triplet", TRIPLET, None),
        ("two singlets", closed(4), Some(&equal)),
        ("two singlets, weights 2:1", closed(4), Some(&unequal)),
    ] {
        let tight = Settings {
            energy_tolerance: 1e-11,
            gradient_tolerance: 1e-8,
            ..with(Optimizer::SecondOrder)
        };
        let (result, _) = run(&ctx, &water, &space, sector, average, tight);
        let coupled = result.lowest_curvature.expect("curvature");
        let differenced =
            relaxed_curvature(&ctx, &water, &space, sector, average, &result.coefficients);
        println!("{name}: coupled {coupled:.8}, differenced {differenced:.8}");
        assert!((coupled - differenced).abs() < 2e-6, "{name}");

        // The fixed-density model is stiffer, by the coupling: the default
        // iteration at the same point reports a larger lowest curvature.
        let (default, _) = run(
            &ctx,
            &water,
            &space,
            sector,
            average,
            Settings {
                max_iterations: 200,
                ..with(Optimizer::FixedDensity)
            },
        );
        assert!((default.energy_total - result.energy_total).abs() < ENERGY);
        assert!(default.lowest_curvature.expect("curvature") > coupled + 1e-3);

        // For an average the result carries the coupled curvature as its
        // relaxed check, with no difference taken.
        match (average, result.relaxed) {
            (None, None) => {}
            (Some(_), Some(check)) => {
                assert_eq!(check.lowest_curvature.to_bits(), coupled.to_bits());
                assert_eq!((check.escapes, check.evaluations), (0, 0));
            }
            other => panic!("{name}: {other:?}"),
        }

        // Second order: once the gradient is small each step squares it
        // (measured: |g'| ≈ 54 |g|² on the average), which a Hessian wrong
        // in any direction the path excites does not.
        let norms: Vec<f64> = result.history.iter().map(|s| s.gradient_norm).collect();
        let k = norms.iter().position(|g| *g < 1e-3).expect("converged");
        assert!(k + 1 < norms.len(), "{name}: {norms:?}");
        assert!(norms[k + 1] < 5e-2 * norms[k], "{name}: {norms:?}");
        if k + 2 < norms.len() && norms[k + 1] > 1e-7 {
            assert!(norms[k + 2] < 1e-3 * norms[k + 1], "{name}: {norms:?}");
        }
        assert!(result.history.iter().any(|step| step.ci_products > 0));
    }
}

#[test]
fn factorised_integrals_and_the_direct_solver_take_both_optimisers() {
    let ctx = Ctx::new();
    let water = System::new(&ctx, &water(), "STO-3G");
    let space = water.window(4, 4);
    let cholesky = water.mol.cholesky(&ctx, 1e-12);
    let factors = Factors::from_cholesky(&cholesky, 1e-12);
    let reference = water.factorised(factors, &water.mol.coefficients);
    let (dense, _) = run(
        &ctx,
        &water,
        &space,
        TRIPLET,
        None,
        with(Optimizer::FixedDensity),
    );
    assert_eq!(dense.iterations, 54);

    let factorised = |settings: Settings| {
        factorized::run(&ctx, &reference, &space, TRIPLET, settings).expect("factorised")
    };
    let default = factorised(with(Optimizer::FixedDensity));
    assert!(default.iterations > 40, "{}", default.iterations);
    heading();
    for optimizer in ACCELERATED {
        for hessian in [OrbitalHessian::Automatic, OrbitalHessian::Stored] {
            if optimizer == Optimizer::SecondOrder && hessian == OrbitalHessian::Stored {
                continue;
            }
            let start = Instant::now();
            let result = factorised(Settings {
                hessian,
                ..with(optimizer)
            });
            let products: u32 = result.history.iter().map(|s| s.hessian_products).sum();
            let sigma: u32 = result.history.iter().map(|s| s.ci_products).sum();
            println!(
                "| water/STO-3G CAS(4,4) triplet, factorised, {hessian:?} | {} | {} | – | \
                 {products} | {sigma} | {:.2} | {:+.1e} |",
                optimizer.name(),
                result.iterations,
                start.elapsed().as_secs_f64(),
                result.energy_total - default.energy_total,
            );
            assert!((result.energy_total - default.energy_total).abs() < ENERGY);
            assert!((result.energy_total - dense.energy_total).abs() < 1e-8);
            assert!(result.iterations <= 20, "{}", result.iterations);
            assert!(
                largest_difference(&result.natural_occupations, &default.natural_occupations)
                    < 1e-5
            );
        }
    }

    // The direct configuration solver: the same optimisation, its states,
    // densities and — for the coupled step — products from string tables.
    for optimizer in ACCELERATED {
        let (direct, _) = run(
            &ctx,
            &water,
            &space,
            TRIPLET,
            None,
            Settings {
                ci: Solver::Direct,
                ..with(optimizer)
            },
        );
        assert!((direct.energy_total - dense.energy_total).abs() < ENERGY);
        assert!(direct.iterations <= 20, "{}", direct.iterations);
    }
    let average = StateAverage::equal(2).expect("weights");
    let (dense, _) = run(
        &ctx,
        &water,
        &space,
        closed(4),
        Some(&average),
        with(Optimizer::SecondOrder),
    );
    let (direct, _) = run(
        &ctx,
        &water,
        &space,
        closed(4),
        Some(&average),
        Settings {
            ci: Solver::Direct,
            ..with(Optimizer::SecondOrder)
        },
    );
    assert!((direct.energy_total - dense.energy_total).abs() < ENERGY);
    assert!(direct.iterations <= 12, "{}", direct.iterations);
}

/// A progress sink that cancels the run when it sees iteration 2.
struct CancelAt {
    ctx: Ctx,
    seen: Mutex<Vec<u64>>,
}
impl ProgressSink for CancelAt {
    fn emit(&self, progress: &Progress) {
        if let Some(iteration) = progress.iteration {
            self.seen.lock().expect("lock").push(iteration);
            if iteration == 2 {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one contract per optimiser, read together"
)]
fn cancellation_non_convergence_and_memory_admission_are_honoured() {
    let setup = Ctx::new();
    let water = System::new(&setup, &water(), "STO-3G");
    let space = water.window(4, 4);
    let reference = water.dense(&water.mol.coefficients);
    let (n, core) = (water.mol.nmo(), space.core.len());

    for optimizer in ACCELERATED {
        let name = optimizer.name();
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        let error = casscf::run(&cancelled, &reference, &space, TRIPLET, with(optimizer))
            .expect_err("cancelled");
        assert_eq!(error.code(), "CANCELLED", "{name}");

        let base = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: base.clone(),
            seen: Mutex::new(Vec::new()),
        });
        let ctx = base.with_progress(sink.clone());
        let error = casscf::run(&ctx, &reference, &space, TRIPLET, with(optimizer))
            .expect_err("cancelled mid-run");
        assert_eq!(error.code(), "CANCELLED", "{name}");
        assert_eq!(*sink.seen.lock().expect("lock"), [1, 2], "{name}");
        assert_eq!(ctx.memory().used(), 0, "{name}");

        // Too few iterations: an error with every record, never an energy.
        let ctx = Ctx::new();
        let error = casscf::run(
            &ctx,
            &reference,
            &space,
            TRIPLET,
            Settings {
                max_iterations: 3,
                ..with(optimizer)
            },
        )
        .expect_err("unconverged");
        assert_eq!(error.code(), "NUMERIC", "{name}");
        let message = error.to_string();
        assert!(
            message.contains("did not converge in 3 macro-iterations"),
            "{message}"
        );
        assert_eq!(message.matches('[').count(), 3, "{message}");
        assert_eq!(ctx.memory().used(), 0, "{name}");

        // Memory: the default's figure plus the optimiser's own, to the
        // byte. The default's is not enough, and nothing stays reserved.
        let stored = optimizer == Optimizer::QuasiNewton;
        let base = casscf::workspace_bytes(n, n, core, 4, 0, TRIPLET).expect("workspace");
        let extra =
            casscf::optimizer_workspace_bytes(n, core, 4, 0, TRIPLET, optimizer, Solver::Dense)
                .expect("optimiser workspace");
        assert!(extra > 0, "{name}");
        if stored {
            let need = base + extra;
            let starved = Ctx::new().with_memory_limit(need - 1);
            let error = casscf::run(&starved, &reference, &space, TRIPLET, with(optimizer))
                .expect_err("over budget");
            assert_eq!(error.code(), "MEM_EXCEEDED", "{name}");
            assert_eq!(starved.memory().used(), 0);
            let exact = Ctx::new().with_memory_limit(need);
            casscf::run(&exact, &reference, &space, TRIPLET, with(optimizer))
                .expect("fits the stated workspace");
            assert_eq!(exact.memory().used(), 0);
        } else {
            // The coupled Hessian is applied: the stored form's figure is
            // not its base, so the bound is found from the refusal.
            let starved = Ctx::new().with_memory_limit(extra);
            let error = casscf::run(&starved, &reference, &space, TRIPLET, with(optimizer))
                .expect_err("over budget");
            assert_eq!(error.code(), "MEM_EXCEEDED", "{name}");
            assert_eq!(starved.memory().used(), 0);
            let roomy = Ctx::new().with_memory_limit(base + extra + (64 << 20));
            casscf::run(&roomy, &reference, &space, TRIPLET, with(optimizer))
                .expect("fits a roomy budget");
            assert_eq!(roomy.memory().used(), 0);
        }
    }
    assert_eq!(
        casscf::optimizer_workspace_bytes(
            n,
            core,
            4,
            0,
            TRIPLET,
            Optimizer::FixedDensity,
            Solver::Dense
        )
        .expect("default"),
        0
    );
    assert!(
        casscf::optimizer_workspace_bytes(
            n,
            n,
            4,
            0,
            TRIPLET,
            Optimizer::QuasiNewton,
            Solver::Dense
        )
        .is_err()
    );

    // The coupled Hessian is never stored: asking for both is refused by
    // name, in both forms of the integrals, before anything is computed.
    let both = Settings {
        hessian: OrbitalHessian::Stored,
        ..with(Optimizer::SecondOrder)
    };
    let error = casscf::run(&setup, &reference, &space, TRIPLET, both).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("second-order"), "{error}");
    let cholesky = water.mol.cholesky(&setup, 1e-12);
    let factorised = water.factorised(
        Factors::from_cholesky(&cholesky, 1e-12),
        &water.mol.coefficients,
    );
    let error = factorized::run(&setup, &factorised, &space, TRIPLET, both).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");

    for optimizer in [
        Optimizer::FixedDensity,
        Optimizer::QuasiNewton,
        Optimizer::SecondOrder,
    ] {
        assert_eq!(Optimizer::parse(optimizer.name()), Some(optimizer));
    }
    assert_eq!(
        Optimizer::parse("Quasi-Newton"),
        Some(Optimizer::QuasiNewton)
    );
    assert_eq!(Optimizer::parse("newton"), None);
    assert_eq!(Settings::default().optimizer, Optimizer::FixedDensity);
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let water = System::new(&ctx, &water(), "STO-3G");
    let space = water.window(4, 4);
    let average = StateAverage::equal(2).expect("weights");
    for optimizer in ACCELERATED {
        for (sector, average, hessian) in [
            (TRIPLET, None, OrbitalHessian::Automatic),
            (TRIPLET, None, OrbitalHessian::Applied),
            (closed(4), Some(&average), OrbitalHessian::Automatic),
        ] {
            let on = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool")
                    .install(|| {
                        let settings = Settings {
                            hessian,
                            ..with(optimizer)
                        };
                        run(&ctx, &water, &space, sector, average, settings).0
                    })
            };
            let one = on(1);
            for threads in [2, 8] {
                let many = on(threads);
                assert_eq!(many.energy_total.to_bits(), one.energy_total.to_bits());
                assert_eq!(many.iterations, one.iterations);
                assert_eq!(many.gradient_norm.to_bits(), one.gradient_norm.to_bits());
                assert_eq!(many.history, one.history);
                for (a, b) in many
                    .coefficients
                    .as_slice()
                    .iter()
                    .zip(one.coefficients.as_slice())
                {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }
}
