//! The contract of the factored CASPT2 evaluation: what it refuses, where
//! its ceilings are and where they are not, memory admission, cancellation
//! inside its iterations, non-convergence and determinism.

mod cc_support;
mod mrpt_support;

use std::sync::{Arc, Mutex};

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::mrpt::caspt2::{self, Evaluation, Shift};
use qemicore_corr::mrpt::{self, Reference};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };
const TRIPLE: Sector = Sector { alpha: 3, beta: 3 };

fn chain(ctx: &Ctx, count: usize) -> Molecular {
    let atoms: Vec<_> = (0..count)
        .map(|k| ("H", [0.0, 0.0, 1.8 * k as f64]))
        .collect();
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn factored() -> caspt2::Settings {
    caspt2::Settings {
        evaluation: Evaluation::Factored,
        ..caspt2::Settings::default()
    }
}

fn in_frame() -> caspt2::Settings {
    caspt2::Settings {
        evaluation: Evaluation::Frame,
        ..caspt2::Settings::default()
    }
}

/// An empty Hamiltonian of the given size: enough for every refusal that is
/// decided by the shape alone.
fn blank(orbitals: usize) -> ActiveHamiltonian {
    ActiveHamiltonian {
        one_body: Matrix::square(orbitals),
        two_body: vec![0.0; orbitals.pow(4)],
        core_energy: 0.0,
    }
}

/// H6 in a minimal basis with CAS(4,4): every class, 100 unknowns.
struct Case {
    h: ActiveHamiltonian,
    space: ActiveSpace,
    sector: Sector,
}

impl Case {
    fn new() -> Self {
        let quiet = Ctx::new();
        let mol = chain(&quiet, 6);
        let sector = Sector { alpha: 2, beta: 2 };
        Self {
            h: orbital_hamiltonian(&quiet, &mol.core, &mol.eri, &mol.coefficients),
            space: window(1, 4, sector),
            sector,
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference {
            hamiltonian: &self.h,
            space: &self.space,
            sector: self.sector,
        }
    }
}

#[test]
fn the_default_evaluation_is_the_factored_one() {
    assert_eq!(caspt2::Settings::default().evaluation, Evaluation::Factored);
    assert_eq!(Evaluation::default(), Evaluation::Factored);
    assert_eq!(
        caspt2::Settings::default().tolerance.to_bits(),
        caspt2::TOLERANCE.to_bits()
    );
    assert_eq!(
        caspt2::Settings::default().max_iterations,
        caspt2::MAX_ITERATIONS
    );
    // The report says which evaluation ran and, for the factored one, what
    // its iterations did.
    let case = Case::new();
    let ctx = Ctx::new();
    let report = caspt2::run_report(&ctx, &case.reference(), &factored()).expect("factored");
    assert_eq!(report.evaluation, Evaluation::Factored);
    let solve = report.solve.expect("iterations");
    assert_eq!(solve.unknowns, report.result.retained);
    assert!(solve.iterations > 1 && solve.iterations < 30);
    assert_eq!(solve.history.len(), solve.iterations + 1);
    assert_eq!(solve.history[0].to_bits(), 1.0_f64.to_bits());
    assert!(solve.residual <= solve.tolerance);
    assert!(solve.denominator_iterations > 0);
    assert!(solve.denominator_residual < 1e-5);
    // The diagonal denominators are another quantity than the coupled
    // one, and close to it here.
    let smallest = report.result.smallest_denominator.expect("coupled");
    let diagonal = solve
        .diagonal_denominators
        .iter()
        .flatten()
        .fold(f64::INFINITY, |least, &value| least.min(value));
    assert!(
        (diagonal - smallest).abs() < 0.1,
        "{smallest} against {diagonal}"
    );
    assert!((diagonal - smallest).abs() > 1e-9);
    let report = caspt2::run_report(&ctx, &case.reference(), &in_frame()).expect("frame");
    assert_eq!(report.evaluation, Evaluation::Frame);
    assert!(report.solve.is_none());
}

#[test]
fn malformed_requests_are_refused_by_name() {
    let case = Case::new();
    let ctx = Ctx::new();
    let refused = |settings: caspt2::Settings, field: &str| {
        let error = caspt2::run(&ctx, &case.reference(), &settings).expect_err(field);
        assert_eq!(error.code(), "INVALID_INPUT", "{field}");
        assert!(error.to_string().contains(field), "{error}");
        let error = caspt2::workspace_bytes(6, &case.space, case.sector, &settings)
            .expect_err("from the shape");
        assert_eq!(error.code(), "INVALID_INPUT", "{field}");
    };
    for tolerance in [0.0, -1e-9, 1.0, f64::NAN] {
        refused(
            caspt2::Settings {
                tolerance,
                ..factored()
            },
            "corr.mrpt.caspt2.tolerance",
        );
    }
    refused(
        caspt2::Settings {
            max_iterations: 0,
            ..factored()
        },
        "corr.mrpt.caspt2.max_iterations",
    );
    for threshold in [0.0, 1.0, f64::NAN] {
        refused(
            caspt2::Settings {
                overlap_threshold: threshold,
                ..factored()
            },
            "corr.mrpt.caspt2.overlap_threshold",
        );
    }
    for shift in [0.0, -0.1, f64::INFINITY] {
        for shift in [Shift::Real(shift), Shift::Imaginary(shift)] {
            refused(
                caspt2::Settings {
                    shift,
                    ..factored()
                },
                "corr.mrpt.caspt2.shift",
            );
        }
    }
    refused(
        caspt2::Settings {
            frozen_core: 2,
            ..factored()
        },
        "corr.mrpt.frozen_core",
    );
    // The frame does not iterate and does not read the two iteration
    // settings.
    let ignored = caspt2::Settings {
        tolerance: 0.0,
        max_iterations: 0,
        ..in_frame()
    };
    caspt2::run(&ctx, &case.reference(), &ignored).expect("the frame ignores them");
    // A partition that is not one.
    let overlapping = ActiveSpace {
        core: vec![0, 1],
        active: vec![1, 2],
        electrons: 2,
    };
    let bad = Reference {
        hamiltonian: &case.h,
        space: &overlapping,
        sector: SINGLET_PAIR,
    };
    let error = caspt2::run(&ctx, &bad, &factored()).expect_err("overlap");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_ceiling_is_memory_and_the_active_space_and_not_the_orbital_count() {
    // Where the frame refuses the orbital count or the function count, the
    // factored evaluation states a workspace.
    let space = window(1, 2, SINGLET_PAIR);
    let error = caspt2::workspace_bytes(33, &space, SINGLET_PAIR, &in_frame()).expect_err("word");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(caspt2::workspace_bytes(33, &space, SINGLET_PAIR, &factored()).is_ok());
    let space = window(4, 6, TRIPLE);
    let error = caspt2::workspace_bytes(28, &space, TRIPLE, &in_frame()).expect_err("functions");
    assert!(
        error
            .to_string()
            .contains("internally contracted functions")
    );
    let small = caspt2::workspace_bytes(28, &space, TRIPLE, &factored()).expect("admitted");
    let large = caspt2::workspace_bytes(120, &space, TRIPLE, &factored()).expect("admitted");
    assert!(large > small);

    // The admission grows with the orbital count and the ceiling is where
    // it crosses the budget.
    let mut last = 0;
    for orbitals in [12, 16, 24, 32, 33, 48, 64, 96, 128] {
        let bytes = caspt2::workspace_bytes(orbitals, &space, TRIPLE, &factored()).expect("bytes");
        assert!(bytes > last, "{orbitals} orbitals");
        last = bytes;
    }
    for budget in [64_u64 << 20, 1 << 30, 8 << 30] {
        let ceiling = caspt2::orbital_ceiling(budget, &space, TRIPLE, &factored()).expect("fits");
        let at = caspt2::workspace_bytes(ceiling, &space, TRIPLE, &factored()).expect("bytes");
        let above =
            caspt2::workspace_bytes(ceiling + 1, &space, TRIPLE, &factored()).expect("bytes");
        assert!(at <= budget && above > budget, "{budget}: {ceiling}");
        println!(
            "CAS(6,6) with 4 core orbitals in {} MiB: {ceiling} orbitals",
            budget >> 20
        );
        assert!(ceiling > mrpt::FRAME_ORBITALS);
    }
    let frame = caspt2::orbital_ceiling(
        8 << 30,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        &in_frame(),
    )
    .expect("frame");
    assert!(frame <= mrpt::FRAME_ORBITALS);
    let error = caspt2::orbital_ceiling(1 << 10, &space, TRIPLE, &factored()).expect_err("tiny");
    assert_eq!(error.code(), "MEM_EXCEEDED");

    // The active space keeps its ceiling: (3,3) in eight orbitals fits,
    // (4,4) — two core electrons promoted — does not.
    let error = caspt2::workspace_bytes(10, &window(1, 8, TRIPLE), TRIPLE, &factored())
        .expect_err("sector");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("perturber sector"), "{error}");
    assert!(caspt2::workspace_bytes(10, &window(0, 8, TRIPLE), TRIPLE, &factored()).is_ok());
    // And a run refuses what the shape refuses, before anything is built.
    let ctx = Ctx::new();
    let large = blank(10);
    let space = window(1, 8, TRIPLE);
    let reference = Reference {
        hamiltonian: &large,
        space: &space,
        sector: TRIPLE,
    };
    let error = caspt2::run(&ctx, &reference, &factored()).expect_err("sector");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn memory_is_admitted_at_exactly_the_stated_workspace() {
    let case = Case::new();
    let need = caspt2::workspace_bytes(6, &case.space, case.sector, &factored()).expect("bytes");
    let starved = Ctx::new().with_memory_limit(need - 1);
    let error = caspt2::run(&starved, &case.reference(), &factored()).expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(need);
    let c = caspt2::run(&exact, &case.reference(), &factored()).expect("fits");
    assert!(c.correction < 0.0);
    assert_eq!(exact.memory().used(), 0);
    println!("H6 CAS(4,4): {need} bytes admitted");
}

/// A progress sink that records the iterations reported under one scope
/// and cancels the run when it sees iteration `at`.
struct CancelAt {
    ctx: Ctx,
    scope: &'static str,
    at: u64,
    seen: Mutex<Vec<u64>>,
}

impl ProgressSink for CancelAt {
    fn emit(&self, progress: &Progress) {
        if let Some(iteration) = progress.iteration
            && progress.stage.ends_with(self.scope)
        {
            self.seen.lock().expect("lock").push(iteration);
            if iteration == self.at {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn cancellation_is_honoured_before_between_and_inside_the_iterations() {
    let case = Case::new();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = caspt2::run(&cancelled, &case.reference(), &factored()).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);

    let cancel_at = |scope: &'static str, at: u64| {
        let base = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: base.clone(),
            scope,
            at,
            seen: Mutex::new(Vec::new()),
        });
        let ctx = base.with_progress(sink.clone());
        let outcome = caspt2::run(&ctx, &case.reference(), &factored());
        assert_eq!(ctx.memory().used(), 0);
        let seen = sink.seen.lock().expect("lock").clone();
        (outcome, seen)
    };
    // Between the stages.
    for at in 1..=6 {
        let (outcome, seen) = cancel_at("corr/mrpt/caspt2", at);
        assert_eq!(
            outcome.expect_err("mid-run").code(),
            "CANCELLED",
            "stage {at}"
        );
        assert_eq!(seen, (1..=at).collect::<Vec<u64>>());
    }
    // Inside the conjugate-gradient iteration of the first-order equations:
    // the third iteration is the last one reported, and the error names the
    // iteration's own scope.
    let (outcome, seen) = cancel_at("caspt2/equations", 3);
    let error = outcome.expect_err("inside the solve");
    assert_eq!(error.code(), "CANCELLED");
    assert!(error.to_string().contains("caspt2/equations"), "{error}");
    assert_eq!(seen, [1, 2, 3]);
    // Inside the search for the smallest denominator.
    let (outcome, seen) = cancel_at("caspt2/denominator", 2);
    let error = outcome.expect_err("inside the search");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(seen, [1, 2]);
    // Left alone it reports every stage and returns.
    let (outcome, seen) = cancel_at("corr/mrpt/caspt2", u64::MAX);
    outcome.expect("uncancelled");
    assert_eq!(seen, [1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn a_solve_that_does_not_converge_is_refused_with_its_residual_history() {
    let case = Case::new();
    let ctx = Ctx::new();
    let needed = caspt2::run_report(&ctx, &case.reference(), &factored())
        .expect("converges")
        .solve
        .expect("iterations")
        .iterations;
    assert!(needed > 2);
    let short = caspt2::Settings {
        max_iterations: 2,
        ..factored()
    };
    let error = caspt2::run(&ctx, &case.reference(), &short).expect_err("two iterations");
    assert_eq!(error.code(), "NUMERIC");
    let text = error.to_string();
    assert!(text.contains("did not converge in 2 iterations"), "{text}");
    // The starting residual and the two after it.
    let history = text.split("Residual history: ").nth(1).expect("history");
    let entries: Vec<f64> = history
        .split_whitespace()
        .map(|entry| entry.parse().expect("a number"))
        .collect();
    assert_eq!(entries.len(), 3, "{text}");
    assert_eq!(entries[0].to_bits(), 1.0_f64.to_bits());
    assert!(entries[2] < entries[0] && entries[2] > caspt2::TOLERANCE);
    // Exactly as many as it needs is enough.
    let enough = caspt2::Settings {
        max_iterations: needed,
        ..factored()
    };
    caspt2::run(&ctx, &case.reference(), &enough).expect("just enough");
    // A tolerance under the roundoff of the equations cannot be met, and
    // that is said rather than a number returned.
    let unreachable = caspt2::Settings {
        tolerance: 1e-300,
        ..factored()
    };
    let error = caspt2::run(&ctx, &case.reference(), &unreachable).expect_err("roundoff");
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("did not converge"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let case = Case::new();
    let ctx = Ctx::new();
    let on = |threads: usize, shift: Shift| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let settings = caspt2::Settings {
                    shift,
                    ..factored()
                };
                let report =
                    caspt2::run_report(&ctx, &case.reference(), &settings).expect("caspt2");
                let (c, solve) = (report.result, report.solve.expect("iterations"));
                let mut bits = vec![
                    c.reference_energy.to_bits(),
                    c.zeroth_order_energy.to_bits(),
                    c.correction.to_bits(),
                    c.first_order_norm.to_bits(),
                    c.reference_weight.to_bits(),
                    c.smallest_denominator.expect("gap").to_bits(),
                    solve.residual.to_bits(),
                    solve.denominator_residual.to_bits(),
                    solve.iterations as u64,
                    solve.denominator_iterations as u64,
                ];
                bits.extend(c.classes.iter().map(|e| e.to_bits()));
                bits.extend(solve.history.iter().map(|r| r.to_bits()));
                bits.extend(
                    solve
                        .diagonal_denominators
                        .iter()
                        .map(|d| d.map_or(0, f64::to_bits)),
                );
                bits
            })
    };
    for shift in [Shift::None, Shift::Real(0.25), Shift::Imaginary(0.1)] {
        let one = on(1, shift);
        for threads in [2, 8] {
            assert_eq!(on(threads, shift), one, "{threads} threads, {shift:?}");
        }
    }
}
