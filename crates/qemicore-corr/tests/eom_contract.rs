//! What the EOM-CCSD entry point promises besides excitation energies: what
//! it refuses and how, what it records, and that the answer does not depend
//! on the thread count.

mod cc_support;
mod eom_support;

use std::sync::Arc;

use cc_support::{Molecular, molecular, molecule, tight};
use eom_support::{excited, of_spin, position, sharp};
use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, TermKind};
use qemicore_corr::cc::eom::{self, EomSettings, Spin};
use qemicore_corr::cc::{self, CcsdResult, CcsdSettings, ccsd};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

fn water_molecule() -> Molecule {
    molecule(
        &[
            ("O", [0.0, -0.143_225_816_552, 0.0]),
            ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ],
        0,
    )
}

fn water(ctx: &Ctx) -> Molecular {
    molecular(ctx, &water_molecule(), "STO-3G")
}

fn hydrogen(ctx: &Ctx) -> Molecular {
    molecular(
        ctx,
        &molecule(&[("H", [0.0; 3]), ("H", [1.4, 0.0, 0.0])], 0),
        "STO-3G",
    )
}

fn code(
    ctx: &Ctx,
    reference: &cc::Reference<'_>,
    ground: &CcsdResult,
    settings: &EomSettings,
) -> &'static str {
    eom::run(ctx, reference, ground, None, settings)
        .expect_err("refused")
        .code()
}

#[test]
fn an_open_shell_reference_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let ground = ccsd::run(&ctx, &mol.reference(), CcsdSettings::default()).expect("ccsd");
    let open = cc::Reference {
        beta: mol.occupied - 1,
        ..mol.reference()
    };
    let error =
        eom::run(&ctx, &open, &ground, None, &EomSettings::default()).expect_err("open shell");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("open-shell") && what.contains("5 alpha and 4 beta"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("closed-shell")));
}

#[test]
fn amplitudes_that_are_not_converged_or_not_these_are_refused() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let settings = EomSettings::default();

    // Converged to a thousandth of a Hartree: an energy, but not amplitudes
    // an excited state can be built on.
    let loose = ccsd::run(
        &ctx,
        &mol.reference(),
        CcsdSettings {
            energy_tolerance: 1e-2,
            residual_tolerance: 1e-2,
            ..CcsdSettings::default()
        },
    )
    .expect("loose ccsd");
    assert!(loose.residual_norm > 1e-4);
    let error = eom::run(&ctx, &mol.reference(), &loose, None, &settings).expect_err("loose");
    let QError::InvalidInput { field, message } = &error else {
        panic!("expected INVALID_INPUT, got {error:?}");
    };
    assert_eq!(field, "corr.eom");
    assert!(message.contains("do not solve the CCSD equations") && message.contains("1e-6"));

    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    // One amplitude nudged: the energy no longer matches.
    let mut nudged = ground.clone();
    nudged.t2[3] += 1e-3;
    let error = eom::run(&ctx, &mol.reference(), &nudged, None, &settings).expect_err("nudged");
    assert!(
        matches!(&error, QError::InvalidInput { message, .. } if message.contains("another calculation"))
    );
    // Wrong shape, wrong frozen core, non-finite.
    let mut short = ground.clone();
    short.t1.pop();
    assert_eq!(
        code(&ctx, &mol.reference(), &short, &settings),
        "INVALID_INPUT"
    );
    let mut frozen = ground.clone();
    frozen.frozen_core = 1;
    assert_eq!(
        code(&ctx, &mol.reference(), &frozen, &settings),
        "INVALID_INPUT"
    );
    let mut poisoned = ground.clone();
    poisoned.t2[0] = f64::NAN;
    assert_eq!(
        code(&ctx, &mol.reference(), &poisoned, &settings),
        "INVALID_INPUT"
    );
    // The amplitudes of another molecule.
    let other = hydrogen(&ctx);
    assert_eq!(
        code(&ctx, &other.reference(), &ground, &settings),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn more_roots_than_the_space_holds_and_nothing_to_excite_are_refused() {
    let ctx = Ctx::new();
    // One occupied and one virtual orbital: two excited singlets (the
    // single and the double) and one triplet. That is all there is.
    let mol = hydrogen(&ctx);
    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let all = eom::run(&ctx, &mol.reference(), &ground, None, &sharp(2, 1)).expect("all");
    assert_eq!(all.states.len(), 3);
    for (singlets, triplets, field) in [(3, 0, "corr.eom.singlets"), (1, 2, "corr.eom.triplets")] {
        let error = eom::run(
            &ctx,
            &mol.reference(),
            &ground,
            None,
            &sharp(singlets, triplets),
        )
        .expect_err("too many");
        let QError::InvalidInput {
            field: got,
            message,
        } = &error
        else {
            panic!("expected INVALID_INPUT, got {error:?}");
        };
        assert_eq!(got, field);
        assert!(message.contains("span only"));
    }
    assert_eq!(
        code(&ctx, &mol.reference(), &ground, &sharp(0, 0)),
        "INVALID_INPUT"
    );

    // The second singlet is the double excitation, and says so; for two
    // electrons the model is exact all the same.
    let singlets = of_spin(&all, Spin::Singlet);
    assert!(singlets[0].singles_weight > 0.99);
    assert!(singlets[0].double_excitation_character().is_none());
    assert!(singlets[1].singles_weight < 1e-6);
    assert_eq!(
        singlets[1].double_excitation_character(),
        Some(singlets[1].singles_weight)
    );
    assert_eq!(singlets[1].largest_doubles[0].occupied, [0, 0]);
    assert_eq!(singlets[1].largest_doubles[0].virtual_orbitals, [1, 1]);
    assert!(!singlets[1].largest_doubles[0].same_spin);

    // Every occupied orbital frozen: CCSD has nothing to correlate, and
    // there is nothing to excite.
    let water = water(&ctx);
    let nothing = ccsd::run(
        &ctx,
        &water.reference(),
        CcsdSettings {
            frozen_core: Some(5),
            ..CcsdSettings::default()
        },
    )
    .expect("uncorrelated");
    let error = eom::run(
        &ctx,
        &water.reference(),
        &nothing,
        None,
        &EomSettings::default(),
    )
    .expect_err("nothing");
    assert!(
        matches!(&error, QError::InvalidInput { message, .. } if message.contains("no electron to excite"))
    );
}

#[test]
fn a_problem_above_the_ceiling_is_refused_by_size_alone() {
    let ctx = Ctx::new();
    let n = eom::MAX_CORRELATED_ORBITALS + 1;
    let (zeros, identity) = (Matrix::zeros(n, n), Matrix::identity(n));
    // No integral array of that size exists here, and none is needed.
    let reference = cc::Reference {
        core_hamiltonian: &zeros,
        overlap: &identity,
        eri: &[],
        coefficients: &identity,
        alpha: 5,
        beta: 5,
    };
    let ground = CcsdResult {
        correlation: 0.0,
        reference_energy: 0.0,
        mp2_correlation: None,
        t1_diagnostic: 0.0,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        t1: Vec::new(),
        t2: Vec::new(),
        active_occupied: 5,
        virtuals: n - 5,
        frozen_core: 0,
        iterations: 0,
        residual_norm: 0.0,
        history: Vec::new(),
        brillouin_violation: 0.0,
        off_diagonal_fock: 0.0,
        canonical: true,
        budget: Budget::new(),
    };
    let error =
        eom::run(&ctx, &reference, &ground, None, &EomSettings::default()).expect_err("too large");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("65 correlated orbitals") && what.contains("ceiling is 64"));
    assert!(what.contains("5 occupied, 60 virtual"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("spin-adapted")));

    // One frozen orbital brings it to the ceiling, where the size is
    // accepted and the missing integrals are the next thing noticed.
    let frozen = CcsdResult {
        frozen_core: 1,
        active_occupied: 4,
        ..ground
    };
    assert_eq!(
        code(&ctx, &reference, &frozen, &EomSettings::default()),
        "INVALID_INPUT"
    );
}

#[test]
fn malformed_dipole_integrals_are_refused() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let good = position(&ctx, &water_molecule(), "STO-3G");
    let settings = EomSettings::default();
    let mut small = good.clone();
    small[1] = Matrix::zeros(3, 3);
    let mut skew = good.clone();
    skew[2].set(0, 1, skew[2].get(0, 1) + 0.1);
    let mut poisoned = good.clone();
    poisoned[0].set(0, 0, f64::INFINITY);
    for bad in [&small, &skew, &poisoned] {
        let error = eom::run(&ctx, &mol.reference(), &ground, Some(bad), &settings)
            .expect_err("bad dipole");
        assert!(
            matches!(&error, QError::InvalidInput { field, .. } if field == "corr.eom.dipole"),
            "{error:?}"
        );
    }
}

#[test]
fn the_memory_budget_admits_the_stated_workspace_and_nothing_less() {
    let mol = water(&Ctx::new());
    let ground = ccsd::run(&Ctx::new(), &mol.reference(), tight()).expect("ccsd");
    let settings = EomSettings::default();
    let need = eom::workspace_bytes(5, 2, &settings).expect("workspace");
    assert_eq!(need, 1 << 20);

    let short = Ctx::new().with_memory_limit(need - 1);
    let error =
        eom::run(&short, &mol.reference(), &ground, None, &settings).expect_err("one byte short");
    assert!(matches!(
        error,
        QError::MemoryExceeded { requested_bytes, available_bytes }
            if requested_bytes == need && available_bytes == need - 1
    ));
    assert_eq!(short.memory().used(), 0);

    let exact = Ctx::new().with_memory_limit(need);
    eom::run(&exact, &mol.reference(), &ground, None, &settings).expect("exact fit");
    assert_eq!(exact.memory().used(), 0);

    // A budget someone else already holds part of counts as that much less.
    let held = Ctx::new().with_memory_limit(2 * need);
    held.memory().reserve(need + 1).expect("hold");
    assert_eq!(
        code(&held, &mol.reference(), &ground, &settings),
        "MEM_EXCEEDED"
    );
    assert_eq!(held.memory().used(), need + 1);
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
fn cancellation_stops_the_run_before_and_during_the_iteration() {
    let mol = water(&Ctx::new());
    let ground = ccsd::run(&Ctx::new(), &mol.reference(), tight()).expect("ccsd");
    let settings = EomSettings::default();

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        eom::run(&cancelled, &mol.reference(), &ground, None, &settings).expect_err("cancelled");
    assert!(matches!(&error, QError::Cancelled { stage } if stage.contains("corr/eom-ccsd")));

    // Cancelled from outside while iterating: the sink sees the progress
    // event of iteration 2 and pulls the token; no later iteration reports.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error =
        eom::run(&ctx, &mol.reference(), &ground, None, &settings).expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(*sink.seen.lock().expect("lock"), [0, 1, 2]);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn roots_that_do_not_converge_are_an_error_carrying_the_history() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let settings = EomSettings {
        max_iterations: 2,
        ..sharp(2, 0)
    };
    let error = eom::run(&ctx, &mol.reference(), &ground, None, &settings).expect_err("short");
    let QError::Numeric { operation, message } = &error else {
        panic!("expected NUMERIC, got {error:?}");
    };
    assert_eq!(operation, "eom/davidson");
    assert!(message.contains("did not converge 2 roots in 2 iterations"));
    assert!(message.contains("corr/eom-ccsd/singlet"));
    // Every iteration is in the message, with its subspace size.
    for step in ["[0 n=", "[1 n=", "[2 n="] {
        assert!(message.contains(step), "{message}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Three singlets and two triplets of water over a frozen core, with
/// oscillator strengths.
fn recorded(ctx: &Ctx) -> (EomSettings, CcsdResult, eom::EomResult) {
    let mol = water(ctx);
    let r = position(ctx, &water_molecule(), "STO-3G");
    let settings = EomSettings {
        singlets: 3,
        triplets: 2,
        ..EomSettings::default()
    };
    let (ground, result) = excited(ctx, &mol, Some(1), Some(&r), &settings);
    (settings, ground, result)
}

#[test]
fn the_result_records_what_was_computed_and_how() {
    let ctx = Ctx::new();
    let (settings, ground, result) = recorded(&ctx);
    assert_eq!(
        (result.frozen_core, result.active_occupied, result.virtuals),
        (1, 4, 2)
    );
    assert!(
        (result.ground_state_energy - ground.reference_energy - ground.correlation).abs() < 1e-12
    );
    assert!(result.amplitude_residual < 1e-9);
    assert_eq!(result.states.len(), 5);
    assert!(
        result
            .states
            .windows(2)
            .all(|w| w[0].excitation_energy <= w[1].excitation_energy)
    );
    assert_eq!(
        result
            .convergence
            .iter()
            .map(|c| c.spin)
            .collect::<Vec<_>>(),
        [Spin::Singlet, Spin::Triplet]
    );
    for block in &result.convergence {
        let last = block.history.last().expect("history");
        assert_eq!(last.iteration, block.iterations);
        assert!(
            last.residuals
                .iter()
                .all(|r| *r <= settings.residual_tolerance)
        );
        assert!(block.products >= last.subspace);
        // The guess space: max(2n, n + 4) vectors.
        let roots = if block.spin == Spin::Singlet { 3 } else { 2 };
        assert_eq!(block.history[0].subspace, (2 * roots).max(roots + 4));
        for state in result.states.iter().filter(|s| s.spin == block.spin) {
            assert_eq!(state.iterations, block.iterations);
        }
    }
    let lambda = result.lambda.as_ref().expect("dipole supplied");
    assert!(lambda.residual_norm <= settings.residual_tolerance && lambda.iterations > 0);

    for state in &result.states {
        // Orbital labels are columns of the coefficient matrix: occupied
        // ones above the frozen core, virtual ones above the occupied.
        for single in &state.largest_singles {
            assert!((1..5).contains(&single.occupied) && (5..7).contains(&single.virtual_orbital));
        }
        for double in &state.largest_doubles {
            assert!(double.occupied.iter().all(|i| (1..5).contains(i)));
            assert!(double.virtual_orbitals.iter().all(|a| (5..7).contains(a)));
            assert!(state.spin == Spin::Triplet || !double.same_spin);
        }
        assert!(
            state.largest_singles[0].amplitude > 0.0,
            "the phase convention"
        );
        assert!(
            state
                .largest_singles
                .windows(2)
                .all(|w| w[0].amplitude.abs() >= w[1].amplitude.abs())
        );
        assert_eq!(state.transition.is_some(), state.spin == Spin::Singlet);

        // The budget: a heuristic method term and a numeric one.
        let [method, numeric] = state.budget.terms.as_slice() else {
            panic!("two terms expected");
        };
        assert_eq!(
            (method.kind, numeric.kind),
            (TermKind::Method, TermKind::Numeric)
        );
        assert_eq!(method.basis, ConfidenceBasis::Heuristic);
        assert!(method.calibration.is_none() && method.coverage.is_none());
        assert!((method.plus - eom::METHOD_ERROR_EV / 27.211_386_245_988).abs() < 1e-12);
        assert!(
            method
                .source
                .as_deref()
                .is_some_and(|s| s.contains("uncalibrated"))
        );
        assert!(numeric.plus >= state.residual_norm);
    }
}

/// The amplitudes a state returns are normalised as documented: the norm is
/// re-derived here from the three arrays and the stated spin structure.
#[test]
fn the_returned_amplitudes_have_the_stated_layout_and_norm() {
    let ctx = Ctx::new();
    let (_, _, result) = recorded(&ctx);
    let (o, v) = (4, 2);
    for state in &result.states {
        let triplet = state.spin == Spin::Triplet;
        assert_eq!(state.singles.len(), o * v);
        assert_eq!(state.doubles.len(), o * o * v * v);
        assert_eq!(
            state.same_spin_doubles.len(),
            if triplet { o * o * v * v } else { 0 }
        );
        // Two spins of each single; each opposite-spin double once; the
        // same-spin doubles over distinct pairs, for both spins.
        let singles: f64 = 2.0 * state.singles.iter().map(|x| x * x).sum::<f64>();
        let opposite: f64 = state.doubles.iter().map(|x| x * x).sum();
        let index = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let mut same = 0.0;
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let amplitude = if triplet {
                            state.same_spin_doubles[index(i, j, a, b)]
                        } else {
                            state.doubles[index(i, j, a, b)] - state.doubles[index(i, j, b, a)]
                        };
                        same += 0.5 * amplitude * amplitude;
                        // And the pair symmetry of the opposite-spin block.
                        let sign = if triplet { -1.0 } else { 1.0 };
                        assert!(
                            (state.doubles[index(i, j, a, b)]
                                - sign * state.doubles[index(j, i, b, a)])
                            .abs()
                                < 1e-14
                        );
                    }
                }
            }
        }
        assert!((singles + opposite + same - 1.0).abs() < 1e-12);
        assert!((state.singles_weight - singles).abs() < 1e-12);
    }
}

#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let r = position(&ctx, &water_molecule(), "STO-3G");
    let ground = ccsd::run(&ctx, &mol.reference(), tight()).expect("ccsd");
    let settings = EomSettings {
        singlets: 2,
        triplets: 2,
        ..EomSettings::default()
    };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                eom::run(&ctx, &mol.reference(), &ground, Some(&r), &settings).expect("eom")
            })
    };
    let one = on(1);
    assert!(one.states.iter().any(|s| s.transition.is_some()));
    for threads in [2, 8] {
        let many = on(threads);
        assert_eq!(many.states.len(), one.states.len());
        for (a, b) in many.states.iter().zip(&one.states) {
            assert_eq!(a.excitation_energy.to_bits(), b.excitation_energy.to_bits());
            assert_eq!(a.r0.to_bits(), b.r0.to_bits());
            assert_eq!(a.residual_norm.to_bits(), b.residual_norm.to_bits());
            assert_eq!(a.iterations, b.iterations);
            assert!(
                a.doubles
                    .iter()
                    .zip(&b.doubles)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
            assert_eq!(
                a.transition.map(|t| t.oscillator_strength.to_bits()),
                b.transition.map(|t| t.oscillator_strength.to_bits()),
                "{threads} threads"
            );
        }
    }
}
