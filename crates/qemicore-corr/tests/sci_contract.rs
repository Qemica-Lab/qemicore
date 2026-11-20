//! What selected CI refuses, and what it promises about how it runs:
//! malformed input is named, every ceiling is an error and never a
//! truncation, memory is admitted, cancellation is honoured, and the result
//! does not depend on the thread count.

mod cc_support;
mod sci_support;

use std::sync::{Arc, Mutex};

use cc_support::{Molecular, molecular, molecule};
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::sci::{self, Criterion, SciResult, Settings};
use qemicore_tensor::dense::Matrix;
use sci_support::random_hamiltonian;

fn nitrogen(ctx: &Ctx) -> (Molecular, ActiveHamiltonian, Sector) {
    let atoms = [("N", [0.0; 3]), ("N", [0.0, 0.0, 2.074])];
    let mol = molecular(ctx, &molecule(&atoms, 0), "STO-3G");
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..mol.nmo()).collect(),
        electrons: 14,
    };
    let h = active::hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
        .expect("active Hamiltonian");
    (mol, h, Sector { alpha: 7, beta: 7 })
}

const SECTOR: Sector = Sector { alpha: 2, beta: 2 };

fn refuse(h: &ActiveHamiltonian, sector: Sector, start: &[u64], settings: &Settings) -> String {
    let error = sci::run(&Ctx::new(), h, sector, start, settings).expect_err("must be refused");
    format!("{} {error}", error.code())
}

#[test]
fn malformed_hamiltonians_sectors_and_starts_are_refused_by_name() {
    let h = random_hamiltonian(4, 41);
    let default = Settings::default();

    // More electrons of one spin than orbitals.
    let crowded = refuse(&h, Sector { alpha: 5, beta: 1 }, &[], &default);
    assert!(crowded.starts_with("INVALID_INPUT") && crowded.contains("do not fit 4 orbitals"));
    // Starting determinants: wrong particle number, wrong spin projection,
    // an orbital the Hamiltonian does not have.
    for bad in [0b0111_u64, 0b0101_0101, 0b11_0000_0011] {
        let message = refuse(&h, SECTOR, &[0b1111, bad], &default);
        assert!(
            message.starts_with("INVALID_INPUT") && message.contains("is not in the (2, 2) sector"),
            "{message}"
        );
    }
    // More starting determinants than the space may hold.
    let small = Settings {
        max_determinants: 2,
        ..default
    };
    let message = refuse(&h, SECTOR, &[0b1111, 0b11_0011, 0b1100_0011], &small);
    assert!(
        message.contains("3 starting determinants exceed"),
        "{message}"
    );

    // A Hamiltonian the dense solver would refuse: asymmetric, non-finite,
    // misshapen, empty.
    let mut skewed = h.clone();
    skewed.one_body.set(0, 1, skewed.one_body.get(0, 1) + 1e-3);
    let mut poisoned = h.clone();
    poisoned.two_body[5] = f64::NAN;
    let mut short = h.clone();
    short.two_body.pop();
    let mut unpaired = h.clone();
    unpaired.two_body[1] += 0.5;
    let empty = ActiveHamiltonian {
        one_body: Matrix::square(0),
        two_body: Vec::new(),
        core_energy: 0.0,
    };
    for bad in [&skewed, &poisoned, &short, &unpaired] {
        assert!(refuse(bad, SECTOR, &[], &default).starts_with("INVALID_INPUT"));
    }
    let nothing = Sector { alpha: 0, beta: 0 };
    assert!(refuse(&empty, nothing, &[], &default).starts_with("INVALID_INPUT"));

    // More orbitals than a 64-bit determinant holds.
    let wide = ActiveHamiltonian {
        one_body: Matrix::square(33),
        two_body: vec![0.0; 33_usize.pow(4)],
        core_energy: 0.0,
    };
    let message = refuse(&wide, Sector { alpha: 1, beta: 1 }, &[], &default);
    assert!(
        message.starts_with("UNSUPPORTED") && message.contains("at most 32"),
        "{message}"
    );
}

#[test]
fn settings_out_of_range_are_refused() {
    let h = random_hamiltonian(4, 43);
    let default = Settings::default();
    for (settings, field) in [
        (
            Settings {
                epsilon_variational: -1e-3,
                ..default
            },
            "corr.sci.epsilon_variational",
        ),
        (
            Settings {
                epsilon_perturbative: f64::NAN,
                ..default
            },
            "corr.sci.epsilon_perturbative",
        ),
        (
            Settings {
                residual_tolerance: 0.0,
                ..default
            },
            "corr.sci.residual_tolerance",
        ),
        (
            Settings {
                max_determinants: 0,
                ..default
            },
            "corr.sci.max_determinants",
        ),
        (
            Settings {
                max_determinants: sci::MAX_SELECTED + 1,
                ..default
            },
            "corr.sci.max_determinants",
        ),
        (
            Settings {
                max_iterations: 0,
                ..default
            },
            "corr.sci.max_iterations",
        ),
        (
            Settings {
                max_solver_iterations: 0,
                ..default
            },
            "corr.sci.max_iterations",
        ),
    ] {
        let message = refuse(&h, SECTOR, &[], &settings);
        assert!(
            message.starts_with("INVALID_INPUT") && message.contains(field),
            "{message}"
        );
    }
}

#[test]
fn every_ceiling_is_an_error_and_never_a_truncation() {
    let h = random_hamiltonian(5, 45);
    let loose = Settings {
        epsilon_variational: 1e-3,
        ..Settings::default()
    };
    let full = sci::run(&Ctx::new(), &h, SECTOR, &[], &loose).expect("sci");
    assert!(full.determinants.len() > 20);

    // A selected space one determinant too small.
    let cramped = Settings {
        max_determinants: full.determinants.len() - 1,
        ..loose
    };
    let message = refuse(&h, SECTOR, &[], &cramped);
    assert!(
        message.starts_with("UNSUPPORTED") && message.contains("corr.sci.max_determinants"),
        "{message}"
    );
    // Exactly enough is enough, and is the same calculation.
    let exact = Settings {
        max_determinants: full.determinants.len(),
        ..loose
    };
    let again = sci::run(&Ctx::new(), &h, SECTOR, &[], &exact).expect("sci");
    assert_eq!(again.energy_total.to_bits(), full.energy_total.to_bits());

    // A perturbative stage one external determinant too small.
    let single = Settings {
        epsilon_variational: 10.0,
        epsilon_perturbative: 0.0,
        ..Settings::default()
    };
    let alone = sci::run(&Ctx::new(), &h, SECTOR, &[], &single).expect("sci");
    assert_eq!(alone.determinants.len(), 1);
    assert!(alone.external_determinants > 30);
    let starved = Settings {
        max_external: alone.external_determinants - 1,
        ..single
    };
    let message = refuse(&h, SECTOR, &[], &starved);
    assert!(
        message.starts_with("UNSUPPORTED")
            && message.contains("corr.sci.max_external")
            && message.contains("nothing was truncated"),
        "{message}"
    );
    let enough = Settings {
        max_external: alone.external_determinants,
        ..single
    };
    let again = sci::run(&Ctx::new(), &h, SECTOR, &[], &enough).expect("sci");
    assert_eq!(again.energy_pt2.to_bits(), alone.energy_pt2.to_bits());

    // A space that is still growing when the iterations run out carries
    // its history in the error.
    let hurried = Settings {
        max_iterations: 2,
        ..loose
    };
    let message = refuse(&h, SECTOR, &[], &hurried);
    assert!(message.starts_with("NUMERIC"), "{message}");
    assert!(
        message.contains("still growing after 2 iterations at") && message.contains("corr/sci")
    );
    assert_eq!(message.matches('[').count(), 2);

    // A diagonalisation that is not given enough products says so.
    let impatient = Settings {
        max_solver_iterations: 1,
        ..loose
    };
    let message = refuse(&h, SECTOR, &[], &impatient);
    assert!(message.starts_with("NUMERIC") && message.contains("no convergence in 1 products"));
}

#[test]
fn an_external_determinant_degenerate_with_the_state_is_refused() {
    // One electron, two degenerate orbitals coupled by t, and a threshold
    // that keeps the second outside: its denominator is exactly zero.
    let h = ActiveHamiltonian {
        one_body: Matrix::from_col_major(2, 2, vec![0.3, 0.05, 0.05, 0.3]).expect("matrix"),
        two_body: vec![0.0; 16],
        core_energy: 0.0,
    };
    let settings = Settings {
        epsilon_variational: 0.1,
        ..Settings::default()
    };
    let message = refuse(&h, Sector { alpha: 1, beta: 0 }, &[], &settings);
    assert!(
        message.starts_with("NUMERIC") && message.contains("second-order theory does not apply"),
        "{message}"
    );
    // Selected instead, it is simply diagonalised.
    let tight = Settings {
        epsilon_variational: 0.01,
        ..Settings::default()
    };
    let result = sci::run(&Ctx::new(), &h, Sector { alpha: 1, beta: 0 }, &[], &tight).expect("sci");
    assert!((result.energy_variational - 0.25).abs() < 1e-14);
}

#[test]
fn the_dense_matrix_and_the_spin_helper_validate_their_input() {
    let ctx = Ctx::new();
    let h = random_hamiltonian(4, 47);
    let code = |determinants: &[u64]| {
        sci::hamiltonian_matrix(&ctx, &h, SECTOR, determinants)
            .expect_err("refused")
            .code()
    };
    assert_eq!(code(&[0b1111, 0b1111]), "INVALID_INPUT");
    assert_eq!(code(&[0b1111, 0b0111]), "INVALID_INPUT");
    let matrix = sci::hamiltonian_matrix(&ctx, &h, SECTOR, &[0b11_0011, 0b1111]).expect("matrix");
    assert_eq!((matrix.rows(), matrix.cols()), (2, 2));
    assert_eq!(matrix.get(0, 1).to_bits(), matrix.get(1, 0).to_bits());
    let too_many: Vec<u64> = (0..=sci::MAX_DENSE as u64).collect();
    assert_eq!(code(&too_many), "UNSUPPORTED");

    let spin = |determinants: &[u64], coefficients: &[f64]| {
        sci::spin_squared(&ctx, 4, determinants, coefficients).map_err(|error| error.code())
    };
    assert_eq!(spin(&[0b1111], &[1.0]), Ok(0.0));
    assert_eq!(spin(&[0b1111], &[1.0, 0.0]), Err("INVALID_INPUT"));
    assert_eq!(
        spin(&[0b11_0011, 0b1111], &[0.6, 0.8]),
        Err("INVALID_INPUT")
    );
    assert_eq!(spin(&[0b1111, 0b0111], &[0.6, 0.8]), Err("INVALID_INPUT"));
    assert_eq!(spin(&[0b1111], &[f64::INFINITY]), Err("INVALID_INPUT"));
    assert_eq!(
        sci::spin_squared(&ctx, 33, &[0b1111], &[1.0])
            .expect_err("refused")
            .code(),
        "UNSUPPORTED"
    );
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
fn cancellation_and_memory_admission_are_honoured() {
    let (_, h, sector) = nitrogen(&Ctx::new());
    let settings = Settings {
        epsilon_variational: 3e-3,
        ..Settings::default()
    };

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = sci::run(&cancelled, &h, sector, &[], &settings).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert!(error.to_string().contains("corr/sci"), "{error}");

    // Cancelled from outside while selecting: the sink sees the progress
    // event of iteration 2 and pulls the token; no later one reports.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error = sci::run(&ctx, &h, sector, &[], &settings).expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(*sink.seen.lock().expect("lock"), [1, 2]);
    assert_eq!(ctx.memory().used(), 0);

    // Admission. The sparse matrix is accounted entry by entry, sixteen
    // bytes each, so a budget of half its entries cannot hold it — and a
    // budget of four times that holds the whole calculation.
    let tight = Settings {
        epsilon_variational: 1e-4,
        ..Settings::default()
    };
    let roomy = Ctx::new();
    let result = sci::run(&roomy, &h, sector, &[], &tight).expect("sci");
    assert_eq!(roomy.memory().used(), 0);
    let stored = 16 * result.hamiltonian_entries as u64;
    assert!(stored > 1 << 20, "{stored} bytes of matrix");
    let starved = Ctx::new().with_memory_limit(stored / 2);
    let error = sci::run(&starved, &h, sector, &[], &tight).expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(starved.memory().used(), 0);
    let enough = Ctx::new().with_memory_limit(4 * stored);
    let again = sci::run(&enough, &h, sector, &[], &tight).expect("fits");
    assert_eq!(again.energy_total.to_bits(), result.energy_total.to_bits());
    assert_eq!(enough.memory().used(), 0);
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let (_, h, sector) = nitrogen(&ctx);
    for criterion in [Criterion::HeatBath, Criterion::Perturbative] {
        let settings = Settings {
            criterion,
            epsilon_variational: match criterion {
                Criterion::HeatBath => 3e-4,
                Criterion::Perturbative => 1e-7,
            },
            ..Settings::default()
        };
        let on = |threads: usize| -> SciResult {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| sci::run(&ctx, &h, sector, &[], &settings).expect("sci"))
        };
        let one = on(1);
        // Large enough to cross the fixed block of the external expansion
        // in both cases, and the row chunk of the matrix build in the
        // first, where a scheduling dependence would show.
        assert!(
            one.determinants.len() > 400 && one.external_determinants > 500,
            "{criterion:?}: {} selected, {} external",
            one.determinants.len(),
            one.external_determinants
        );
        for threads in [2, 8] {
            let many = on(threads);
            assert_eq!(many.determinants, one.determinants, "{threads} threads");
            assert_eq!(many.history, one.history);
            assert_eq!(
                many.energy_variational.to_bits(),
                one.energy_variational.to_bits()
            );
            assert_eq!(many.energy_pt2.to_bits(), one.energy_pt2.to_bits());
            assert_eq!(many.spin_squared.to_bits(), one.spin_squared.to_bits());
            let same =
                |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(&many.coefficients, &one.coefficients));
            assert!(same(&many.natural_occupations, &one.natural_occupations));
        }
    }
}
