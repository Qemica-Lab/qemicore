//! What the coupled-cluster entry points promise besides an energy: what
//! they refuse and how, what they record, and that the answer does not
//! depend on the thread count.

mod cc_support;

use std::sync::Arc;

use cc_support::{Molecular, molecular, molecule, rotated, tight};
use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_tensor::dense::Matrix;

fn water(ctx: &Ctx) -> Molecular {
    molecular(
        ctx,
        &molecule(
            &[
                ("O", [0.0, -0.143_225_816_552, 0.0]),
                ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
                ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ],
            0,
        ),
        "STO-3G",
    )
}

fn helium(ctx: &Ctx) -> Molecular {
    molecular(ctx, &molecule(&[("He", [0.0; 3])], 0), "6-31G")
}

#[test]
fn an_open_shell_reference_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let open = cc::Reference {
        beta: mol.occupied - 1,
        ..mol.reference()
    };
    let error = ccsd::run(&ctx, &open, CcsdSettings::default()).expect_err("open shell");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("open-shell") && what.contains("5 alpha and 4 beta"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("closed-shell")));

    // The triples entry point refuses the same reference the same way,
    // whatever amplitudes it is handed.
    let closed = ccsd::run(&ctx, &mol.reference(), CcsdSettings::default()).expect("ccsd");
    assert_eq!(
        triples::run(&ctx, &open, &closed)
            .expect_err("open shell")
            .code(),
        "UNSUPPORTED"
    );
}

#[test]
fn amplitudes_that_do_not_converge_are_an_error_carrying_the_history() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let settings = CcsdSettings {
        max_iterations: 3,
        ..tight()
    };
    let error = ccsd::run(&ctx, &mol.reference(), settings).expect_err("three iterations");
    let QError::Numeric { operation, message } = &error else {
        panic!("expected NUMERIC, got {error:?}");
    };
    assert_eq!(operation, "ccsd");
    assert!(message.contains("did not converge in 3 iterations"));
    assert!(message.contains("corr/ccsd"));
    // The starting amplitudes and each of the three updates, in order.
    assert_eq!(message.matches('[').count(), 4);
    for iteration in 0..4 {
        assert!(message.contains(&format!(" [{iteration} -0.")), "{message}");
    }
    assert_eq!(ctx.memory().used(), 0);

    // The same problem, allowed to finish, records the same first steps.
    let done = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    assert!(done.iterations > 3);
    assert!(message.contains(&format!("{:.12}", done.history[3].correlation)));
}

#[test]
fn the_history_starts_at_mp2_and_ends_inside_both_tolerances() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    for frozen_core in [None, Some(1)] {
        let settings = CcsdSettings {
            frozen_core,
            ..CcsdSettings::default()
        };
        let result = ccsd::run(&ctx, &mol.reference(), settings).expect("ccsd");
        let first = result.history[0];
        let last = result.history[result.history.len() - 1];
        assert_eq!(first.iteration, 0);
        assert_eq!(first.energy_change.to_bits(), first.correlation.to_bits());
        assert_eq!(result.history.len(), result.iterations as usize + 1);
        assert_eq!(last.correlation.to_bits(), result.correlation.to_bits());
        assert!(last.energy_change.abs() <= settings.energy_tolerance);
        assert!(last.residual_norm <= settings.residual_tolerance);
        assert!(first.residual_norm > 1e-3);

        // The first-order energy is MP2, by an implementation that shares
        // nothing with this one beyond the integral transformation.
        let mp2 = mp2::run(
            &ctx,
            &mol.eri,
            &mol.coefficients,
            &mol.orbital_energies,
            mol.occupied,
            Mp2Settings {
                frozen_core,
                ..Mp2Settings::default()
            },
        )
        .expect("mp2");
        let first_order = result.mp2_correlation.expect("canonical reference");
        assert_eq!(first_order.to_bits(), first.correlation.to_bits());
        assert!((first_order - mp2.correlation).abs() < 1e-11);

        // Default tolerances and tight ones agree to well inside the default.
        let converged = ccsd::run(
            &ctx,
            &mol.reference(),
            CcsdSettings {
                frozen_core,
                ..tight()
            },
        )
        .expect("ccsd");
        assert!((result.correlation - converged.correlation).abs() < 1e-8);
    }
}

#[test]
fn frozen_core_changes_the_excitations_and_not_the_reference() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let all = ccsd::run(&ctx, &mol.reference(), tight()).expect("all-electron");
    let frozen = ccsd::run(
        &ctx,
        &mol.reference(),
        CcsdSettings {
            frozen_core: Some(1),
            ..tight()
        },
    )
    .expect("frozen core");
    assert_eq!(
        (all.frozen_core, all.active_occupied, all.virtuals),
        (0, 5, 2)
    );
    assert_eq!(
        (frozen.frozen_core, frozen.active_occupied, frozen.virtuals),
        (1, 4, 2)
    );
    assert_eq!((all.t1.len(), all.t2.len()), (10, 100));
    assert_eq!((frozen.t1.len(), frozen.t2.len()), (8, 64));
    // One determinant, one Fock matrix.
    assert_eq!(
        all.reference_energy.to_bits(),
        frozen.reference_energy.to_bits()
    );
    // The oxygen 1s pair's correlation is small in a minimal basis, and real.
    let core = all.correlation - frozen.correlation;
    assert!(core < -1e-5 && core > -1e-3, "{core:e}");

    // Reported orbitals are columns of the coefficient matrix, so a frozen
    // calculation never names orbital 0 and never a virtual below 5.
    for single in &frozen.largest_singles {
        assert!((1..5).contains(&single.occupied) && (5..7).contains(&single.virtual_orbital));
    }
    for double in &frozen.largest_doubles {
        assert!(double.occupied.iter().all(|i| (1..5).contains(i)));
        assert!(double.virtual_orbitals.iter().all(|a| (5..7).contains(a)));
    }

    let all_t = triples::run(&ctx, &mol.reference(), &all).expect("(T)");
    let frozen_t = triples::run(&ctx, &mol.reference(), &frozen).expect("(T)");
    // i ≤ j ≤ k without i = j = k: 35 − 5 and 20 − 4.
    assert_eq!((all_t.triples, frozen_t.triples), (30, 16));
    assert_eq!((all_t.frozen_core, frozen_t.frozen_core), (0, 1));
    // The core's share of the triples is tiny in a minimal basis and of no
    // fixed sign (measured: frozen -9.9957e-5, all-electron -9.9877e-5), so
    // what is pinned is that the two differ, and by little.
    let core_triples = all_t.correction - frozen_t.correction;
    assert!(frozen_t.correction < -5e-5);
    assert!(
        core_triples != 0.0 && core_triples.abs() < 1e-6,
        "{core_triples:e}"
    );
    assert_eq!(
        frozen_t.correlation.to_bits(),
        (frozen.correlation + frozen_t.correction).to_bits()
    );

    // Amplitudes from one frozen-core setting are not amplitudes for another.
    let mismatched = cc::CcsdResult {
        frozen_core: 0,
        ..frozen.clone()
    };
    let error = triples::run(&ctx, &mol.reference(), &mismatched).expect_err("mismatch");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("4 correlated occupied") && message.contains("has 5 and 2")));
}

#[test]
fn freezing_every_occupied_orbital_correlates_nothing() {
    let ctx = Ctx::new();
    let mol = helium(&ctx);
    let settings = CcsdSettings {
        frozen_core: Some(1),
        ..CcsdSettings::default()
    };
    let result = ccsd::run(&ctx, &mol.reference(), settings).expect("ccsd");
    assert_eq!(result.correlation.to_bits(), 0.0_f64.to_bits());
    assert_eq!((result.active_occupied, result.iterations), (0, 0));
    assert!(result.t1.is_empty() && result.t2.is_empty() && result.history.is_empty());
    assert!((result.reference_energy - mol.scf_electronic).abs() < 1e-9);
    let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
    assert_eq!(
        (t.correction.to_bits(), t.correlation.to_bits(), t.triples),
        (0.0_f64.to_bits(), 0.0_f64.to_bits(), 0)
    );

    let error = ccsd::run(
        &ctx,
        &mol.reference(),
        CcsdSettings {
            frozen_core: Some(2),
            ..settings
        },
    )
    .expect_err("more frozen than occupied");
    assert!(matches!(&error, QError::InvalidInput { field, .. } if field == "corr.frozen_core"));
}

#[test]
fn diagnostics_describe_the_amplitudes_they_come_with() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let (o, v) = (result.active_occupied, result.virtuals);

    // ‖t₁‖ over the root of the number of correlated electrons.
    let norm = result.t1.iter().map(|t| t * t).sum::<f64>().sqrt();
    assert!((result.t1_diagnostic - norm / (2.0 * o as f64).sqrt()).abs() < 1e-15);
    assert!(result.t1_diagnostic > 1e-4 && result.t1_diagnostic < ccsd::T1_DIAGNOSTIC_THRESHOLD);
    assert_eq!(result.suspect_reference(), None);

    // The listed amplitudes are the stored ones, largest first, and nothing
    // stored is larger than the first listed.
    assert_eq!(result.largest_singles.len(), ccsd::LARGEST_AMPLITUDES);
    assert_eq!(result.largest_doubles.len(), ccsd::LARGEST_AMPLITUDES);
    let largest_single = result.t1.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
    let largest_double = result.t2.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
    assert_eq!(
        result.largest_singles[0].amplitude.abs().to_bits(),
        largest_single.to_bits()
    );
    assert_eq!(
        result.largest_doubles[0].amplitude.abs().to_bits(),
        largest_double.to_bits()
    );
    for pair in result.largest_singles.windows(2) {
        assert!(pair[0].amplitude.abs() >= pair[1].amplitude.abs());
    }
    for pair in result.largest_doubles.windows(2) {
        assert!(pair[0].amplitude.abs() >= pair[1].amplitude.abs());
    }
    for single in &result.largest_singles {
        let stored = result.t1[single.occupied * v + (single.virtual_orbital - o)];
        assert_eq!(stored.to_bits(), single.amplitude.to_bits());
    }
    for double in &result.largest_doubles {
        let [i, j] = double.occupied;
        let [a, b] = double.virtual_orbitals.map(|a| a - o);
        let stored = result.t2[((i * o + j) * v + a) * v + b];
        assert_eq!(stored.to_bits(), double.amplitude.to_bits());
        // Each symmetry-equivalent pair is listed once.
        assert!(i * v + a <= j * v + b);
        assert!((result.t2[((j * o + i) * v + b) * v + a] - stored).abs() < 1e-12);
    }

    // Budget: an uncalibrated method term and a convergence term for CCSD; a
    // method term scaled by the correction for CCSD(T).
    let kinds: Vec<_> = result.budget.terms.iter().map(|t| t.kind).collect();
    assert_eq!(kinds, [TermKind::Method, TermKind::Numeric]);
    let method = &result.budget.terms[0];
    assert_eq!(method.basis, ConfidenceBasis::Heuristic);
    assert!((method.plus - ccsd::METHOD_ERROR_FRACTION * result.correlation.abs()).abs() < 1e-15);
    let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
    let method = &t.budget.terms[0];
    assert_eq!(
        (method.kind, method.basis),
        (TermKind::Method, ConfidenceBasis::Heuristic)
    );
    assert!((method.plus - triples::METHOD_ERROR_FRACTION * t.correction.abs()).abs() < 1e-18);
    assert_eq!(t.budget.terms[1], result.budget.terms[1]);
}

#[test]
fn triples_refuse_a_reference_that_is_not_canonical_hartree_fock() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    // Occupied orbitals mixed among themselves: CCSD is unchanged, but the
    // non-iterative triples formula no longer applies.
    let mixed = rotated(&mol.coefficients, 1, 2, 0.3);
    let result = ccsd::run(&ctx, &mol.reference_with(&mixed), tight()).expect("ccsd");
    let error = triples::run(&ctx, &mol.reference_with(&mixed), &result).expect_err("mixed");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("not canonical Hartree-Fock"));
    assert!(
        hint.as_deref()
            .is_some_and(|h| h.contains("semicanonicalise"))
    );

    // An occupied-virtual mixture breaks the Brillouin condition instead.
    let mixed = rotated(&mol.coefficients, 4, 5, 0.05);
    let result = ccsd::run(&ctx, &mol.reference_with(&mixed), tight()).expect("ccsd");
    assert!(result.brillouin_violation > 1e-3);
    assert_eq!(
        triples::run(&ctx, &mol.reference_with(&mixed), &result)
            .expect_err("mixed")
            .code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn triples_refuse_amplitudes_that_belong_to_another_calculation() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");

    let mut tampered = result.clone();
    tampered.t2[7] += 1e-6;
    let error = triples::run(&ctx, &mol.reference(), &tampered).expect_err("tampered");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("belong to another calculation")));

    let mut short = result.clone();
    short.t1.pop();
    assert_eq!(
        triples::run(&ctx, &mol.reference(), &short)
            .expect_err("short")
            .code(),
        "INVALID_INPUT"
    );

    let mut poisoned = result;
    poisoned.t1[0] = f64::NAN;
    assert_eq!(
        triples::run(&ctx, &mol.reference(), &poisoned)
            .expect_err("poisoned")
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn a_malformed_reference_is_refused_before_any_work() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let good = mol.reference();
    let nbf = mol.coefficients.rows();
    let settings = CcsdSettings::default();
    let refused = |reference: cc::Reference<'_>, needle: &str| {
        let error = ccsd::run(&ctx, &reference, settings).expect_err(needle);
        assert!(
            matches!(&error, QError::InvalidInput { message, .. } if message.contains(needle)),
            "expected a refusal mentioning {needle:?}, got {error:?}"
        );
    };

    refused(
        cc::Reference {
            eri: &mol.eri[1..],
            ..good
        },
        "not nbf^4",
    );
    let small = Matrix::zeros(nbf - 1, nbf - 1);
    refused(
        cc::Reference {
            core_hamiltonian: &small,
            ..good
        },
        "core Hamiltonian matrix is 6x6",
    );
    let mut lopsided = mol.overlap.clone();
    lopsided.set(0, 1, lopsided.get(0, 1) + 1e-3);
    refused(
        cc::Reference {
            overlap: &lopsided,
            ..good
        },
        "overlap matrix is not symmetric",
    );
    let mut poisoned = mol.coefficients.clone();
    poisoned.set(2, 3, f64::INFINITY);
    refused(
        cc::Reference {
            coefficients: &poisoned,
            ..good
        },
        "non-finite",
    );
    refused(
        cc::Reference {
            alpha: nbf,
            beta: nbf,
            ..good
        },
        "at least one virtual",
    );
    refused(
        cc::Reference {
            alpha: 0,
            beta: 0,
            ..good
        },
        "no electrons to correlate",
    );

    // Orbitals that are not orthonormal in the overlap they came with: one
    // column stretched by a percent.
    let mut stretched = mol.coefficients.clone();
    for row in 0..nbf {
        stretched.set(row, 6, 1.01 * stretched.get(row, 6));
    }
    refused(
        cc::Reference {
            coefficients: &stretched,
            ..good
        },
        "not orthonormal",
    );

    // A virtual orbital swapped below an occupied one is not a ground state.
    let mut inverted = mol.coefficients.clone();
    for row in 0..nbf {
        inverted.set(row, 0, mol.coefficients.get(row, 6));
        inverted.set(row, 6, mol.coefficients.get(row, 0));
    }
    let error = ccsd::run(
        &ctx,
        &cc::Reference {
            coefficients: &inverted,
            ..good
        },
        settings,
    )
    .expect_err("inverted");
    assert!(matches!(&error, QError::Numeric { message, .. } if message.contains("aufbau")));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_problem_above_the_dense_ceiling_is_refused_by_size_alone() {
    let ctx = Ctx::new();
    let n = cc::MAX_ACTIVE_ORBITALS + 1;
    let (zeros, identity) = (Matrix::zeros(n, n), Matrix::identity(n));
    // No integral array of that size exists here, and none is needed: the
    // ceiling is decided from the orbital count before the array is looked at.
    let reference = cc::Reference {
        core_hamiltonian: &zeros,
        overlap: &identity,
        eri: &[],
        coefficients: &identity,
        alpha: 5,
        beta: 5,
    };
    let error = ccsd::run(&ctx, &reference, CcsdSettings::default()).expect_err("too large");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("129 correlated orbitals") && what.contains("ceiling is 128"));
    assert!(
        hint.as_deref()
            .is_some_and(|h| h.contains("density-fitted"))
    );

    // Freezing one orbital brings it to the ceiling, where the size is
    // accepted and the missing integrals are the next thing noticed.
    let frozen = CcsdSettings {
        frozen_core: Some(1),
        ..CcsdSettings::default()
    };
    assert_eq!(
        ccsd::run(&ctx, &reference, frozen)
            .expect_err("no integrals")
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn the_memory_budget_admits_the_stated_workspace_and_nothing_less() {
    let mol = water(&Ctx::new());
    let settings = CcsdSettings::default();
    let need = ccsd::workspace_bytes(5, 2, settings.diis_space).expect("workspace");
    assert_eq!(need, 1 << 20);

    let short = Ctx::new().with_memory_limit(need - 1);
    let error = ccsd::run(&short, &mol.reference(), settings).expect_err("one byte short");
    assert!(matches!(
        error,
        QError::MemoryExceeded { requested_bytes, available_bytes }
            if requested_bytes == need && available_bytes == need - 1
    ));
    assert_eq!(short.memory().used(), 0);

    let exact = Ctx::new().with_memory_limit(need);
    let result = ccsd::run(&exact, &mol.reference(), settings).expect("exact fit");
    assert_eq!(exact.memory().used(), 0);

    // A budget someone else already holds part of counts as that much less.
    let held = Ctx::new().with_memory_limit(2 * need);
    held.memory().reserve(need + 1).expect("hold");
    assert_eq!(
        ccsd::run(&held, &mol.reference(), settings)
            .expect_err("held")
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(held.memory().used(), need + 1);

    let threads = rayon::current_num_threads();
    let need = triples::workspace_bytes(5, 2, threads).expect("workspace");
    let short = Ctx::new().with_memory_limit(need - 1);
    assert_eq!(
        triples::run(&short, &mol.reference(), &result)
            .expect_err("one byte short")
            .code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(need);
    triples::run(&exact, &mol.reference(), &result).expect("exact fit");
    assert_eq!((short.memory().used(), exact.memory().used()), (0, 0));
}

/// A progress sink that cancels the run when it sees iteration 2.
struct CancelAt {
    ctx: Ctx,
    seen: std::sync::Mutex<Vec<u64>>,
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
fn cancellation_stops_both_methods_before_and_during_the_work() {
    let mol = water(&Ctx::new());
    let result = ccsd::run(&Ctx::new(), &mol.reference(), tight()).expect("ccsd");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    for error in [
        ccsd::run(&cancelled, &mol.reference(), tight()).expect_err("cancelled"),
        triples::run(&cancelled, &mol.reference(), &result).expect_err("cancelled"),
    ] {
        assert!(matches!(&error, QError::Cancelled { stage } if stage.contains("corr/ccsd")));
    }

    // Cancelled from outside while iterating: the sink sees the progress
    // event of iteration 2 and pulls the token; no later iteration reports.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error = ccsd::run(&ctx, &mol.reference(), tight()).expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(*sink.seen.lock().expect("lock"), [0, 1, 2]);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn energies_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
                let t = triples::run(&ctx, &mol.reference(), &result).expect("(T)");
                (result, t)
            })
    };
    let (one, one_t) = on(1);
    assert!(one_t.correction < -5e-5 && one_t.triples == 30);
    for threads in [2, 8] {
        let (many, many_t) = on(threads);
        assert_eq!(many.correlation.to_bits(), one.correlation.to_bits());
        assert_eq!(many.iterations, one.iterations);
        assert_eq!(many.residual_norm.to_bits(), one.residual_norm.to_bits());
        assert!(
            many.t2
                .iter()
                .zip(&one.t2)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(
            many_t.correction.to_bits(),
            one_t.correction.to_bits(),
            "{threads} threads"
        );
    }
}
