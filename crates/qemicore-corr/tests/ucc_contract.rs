//! What the unrestricted coupled-cluster entry points promise besides an
//! energy: what they refuse and how, what they record, the identities an
//! open-shell energy must satisfy — the two spins are interchangeable, the
//! orbitals within a space are a choice, distant fragments add — and that
//! the answer does not depend on the thread count.

mod cc_support;
mod ucc_support;

use std::sync::Arc;

use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::cc::unrestricted::{
    self, MAX_ACTIVE_ORBITALS, SpinOrbitals, UccsdResult, ccsd as uccsd, triples as utriples,
};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_tensor::dense::Matrix;
use ucc_support::{Open, molecule, restricted_open, rotated, tight, unrestricted};

/// The amidogen radical in a minimal basis from UHF: five α and four β
/// electrons, two α and three β virtual orbitals.
fn amidogen(ctx: &Ctx) -> Open {
    let atoms = [
        ("N", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.517_8, 1.193_7]),
        ("H", [0.0, -1.517_8, 1.193_7]),
    ];
    unrestricted(ctx, &molecule(&atoms, 0, 2), "STO-3G", false)
}

fn with_frozen(frozen_core: usize) -> CcsdSettings {
    CcsdSettings {
        frozen_core: Some(frozen_core),
        ..tight()
    }
}

#[test]
fn the_closed_shell_entry_point_refuses_what_this_one_accepts() {
    let ctx = Ctx::new();
    let atoms = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.833])];
    let mol = restricted_open(&ctx, &molecule(&atoms, 0, 2), "STO-3G");
    // One orbital set, five α and four β electrons: an ROHF determinant in
    // the closed-shell reference type.
    let restricted = cc::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients[0],
        alpha: 5,
        beta: 4,
    };
    let error = ccsd::run(&ctx, &restricted, CcsdSettings::default()).expect_err("open shell");
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("open-shell")));

    let reference = unrestricted::Reference::from_restricted(&restricted);
    assert_eq!((reference.alpha.occupied, reference.beta.occupied), (5, 4));
    let result = uccsd::run(&ctx, &reference, CcsdSettings::default()).expect("UCCSD");
    assert!(result.correlation < -0.02);
    assert_eq!(result.active_occupied, [5, 4]);
}

#[test]
fn a_malformed_reference_is_refused_before_any_work() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let good = mol.reference();
    let (nbf, nmo) = (mol.coefficients[0].rows(), mol.nmo());
    let settings = CcsdSettings::default();
    let refused = |reference: unrestricted::Reference<'_>, needle: &str| {
        let error = uccsd::run(&ctx, &reference, settings).expect_err(needle);
        assert!(
            matches!(&error, QError::InvalidInput { message, .. } if message.contains(needle)),
            "expected a refusal mentioning {needle:?}, got {error:?}"
        );
    };
    let beta = |coefficients| SpinOrbitals {
        coefficients,
        ..good.beta
    };

    // The two orbital sets disagree about the basis, or about the space.
    let fewer_rows = Matrix::zeros(nbf - 1, nmo);
    refused(
        unrestricted::Reference {
            beta: beta(&fewer_rows),
            ..good
        },
        "must be over one basis and span one space",
    );
    let fewer_columns = Matrix::zeros(nbf, nmo - 1);
    refused(
        unrestricted::Reference {
            beta: beta(&fewer_columns),
            ..good
        },
        "the beta orbitals 7x6",
    );
    refused(
        unrestricted::Reference {
            eri: &mol.eri[1..],
            ..good
        },
        "not nbf^4",
    );
    let small = Matrix::zeros(nbf - 1, nbf - 1);
    refused(
        unrestricted::Reference {
            core_hamiltonian: &small,
            ..good
        },
        "core Hamiltonian matrix is 6x6",
    );
    let mut lopsided = mol.overlap.clone();
    lopsided.set(0, 1, lopsided.get(0, 1) + 1e-3);
    refused(
        unrestricted::Reference {
            overlap: &lopsided,
            ..good
        },
        "overlap matrix is not symmetric",
    );
    let mut poisoned = mol.coefficients[1].clone();
    poisoned.set(2, 3, f64::INFINITY);
    refused(
        unrestricted::Reference {
            beta: beta(&poisoned),
            ..good
        },
        "beta orbital coefficients have a non-finite element",
    );
    refused(
        unrestricted::Reference {
            alpha: SpinOrbitals {
                occupied: nmo + 1,
                ..good.alpha
            },
            ..good
        },
        "8 occupied alpha orbitals out of 7",
    );
    refused(
        unrestricted::Reference {
            alpha: SpinOrbitals {
                occupied: 0,
                ..good.alpha
            },
            beta: SpinOrbitals {
                occupied: 0,
                ..good.beta
            },
            ..good
        },
        "no electrons to correlate",
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// Refusals that take arithmetic to reach, each naming the spin at fault.
#[test]
fn orbitals_that_do_not_fit_the_hamiltonian_are_refused_by_spin() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let good = mol.reference();
    let nbf = mol.coefficients[0].rows();
    let settings = CcsdSettings::default();
    let beta = |coefficients| SpinOrbitals {
        coefficients,
        ..good.beta
    };

    // One spin's orbitals not orthonormal in the overlap they came with: a
    // β column stretched by a percent. The α set is fine and is not blamed.
    let mut stretched = mol.coefficients[1].clone();
    for row in 0..nbf {
        stretched.set(row, 6, 1.01 * stretched.get(row, 6));
    }
    let error = uccsd::run(
        &ctx,
        &unrestricted::Reference {
            beta: beta(&stretched),
            ..good
        },
        settings,
    )
    .expect_err("stretched");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("the beta orbitals are not orthonormal")));

    // A frozen core is one count for both spins, and cannot exceed either.
    let error = uccsd::run(&ctx, &good, with_frozen(5)).expect_err("five frozen, four beta");
    assert!(matches!(&error, QError::InvalidInput { field, message }
        if field == "corr.frozen_core"
            && message.contains("5 alpha and 4 beta")
            && message.contains("same number of lowest orbitals of both spins")));
    uccsd::run(&ctx, &good, with_frozen(4)).expect("four frozen");

    // A β virtual orbital swapped below an occupied one is not a ground
    // state, and the message says which spin.
    let mut inverted = mol.coefficients[1].clone();
    for row in 0..nbf {
        inverted.set(row, 0, mol.coefficients[1].get(row, 6));
        inverted.set(row, 6, mol.coefficients[1].get(row, 0));
    }
    let error = uccsd::run(
        &ctx,
        &unrestricted::Reference {
            beta: beta(&inverted),
            ..good
        },
        settings,
    )
    .expect_err("inverted");
    assert!(matches!(&error, QError::Numeric { message, .. }
        if message.contains("aufbau") && message.contains("virtual beta")));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn settings_out_of_range_are_refused_as_for_the_closed_shell() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    for (settings, field) in [
        (
            CcsdSettings {
                energy_tolerance: 0.0,
                ..CcsdSettings::default()
            },
            "corr.ccsd.energy_tolerance",
        ),
        (
            CcsdSettings {
                max_iterations: 0,
                ..CcsdSettings::default()
            },
            "corr.ccsd.max_iterations",
        ),
        (
            CcsdSettings {
                diis_space: ccsd::MAX_DIIS_SPACE + 1,
                ..CcsdSettings::default()
            },
            "corr.ccsd.diis_space",
        ),
    ] {
        let error = uccsd::run(&ctx, &mol.reference(), settings).expect_err(field);
        assert!(matches!(&error, QError::InvalidInput { field: named, .. } if named == field));
    }
    // Without DIIS the same equations converge to the same energy, slower.
    let plain = uccsd::run(
        &ctx,
        &mol.reference(),
        CcsdSettings {
            diis_space: 0,
            ..tight()
        },
    )
    .expect("no DIIS");
    let accelerated = uccsd::run(&ctx, &mol.reference(), tight()).expect("DIIS");
    assert!((plain.correlation - accelerated.correlation).abs() < 1e-10);
    assert!(plain.iterations > accelerated.iterations);
}

#[test]
fn a_problem_above_the_dense_ceiling_is_refused_by_size_alone() {
    let ctx = Ctx::new();
    let n = MAX_ACTIVE_ORBITALS + 1;
    let (zeros, identity) = (Matrix::zeros(n, n), Matrix::identity(n));
    let orbitals = |occupied| SpinOrbitals {
        coefficients: &identity,
        occupied,
    };
    // No integral array of that size exists here, and none is needed: the
    // ceiling is decided from the orbital count before the array is read.
    let reference = unrestricted::Reference {
        core_hamiltonian: &zeros,
        overlap: &identity,
        eri: &[],
        alpha: orbitals(5),
        beta: orbitals(4),
    };
    let error = uccsd::run(&ctx, &reference, CcsdSettings::default()).expect_err("too large");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("97 correlated orbitals") && what.contains("ceiling is 96"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("factorised")));

    // Freezing one orbital of each spin brings it to the ceiling, where the
    // size is accepted and the missing integrals are the next thing noticed.
    let frozen = CcsdSettings {
        frozen_core: Some(1),
        ..CcsdSettings::default()
    };
    assert_eq!(
        uccsd::run(&ctx, &reference, frozen)
            .expect_err("no integrals")
            .code(),
        "INVALID_INPUT"
    );
}

#[test]
fn the_memory_budget_admits_the_stated_workspace_and_nothing_less() {
    let mol = amidogen(&Ctx::new());
    let settings = CcsdSettings::default();
    let need = uccsd::workspace_bytes([5, 4], [2, 3], settings.diis_space).expect("workspace");
    assert_eq!(need, 1 << 20);

    let short = Ctx::new().with_memory_limit(need - 1);
    let error = uccsd::run(&short, &mol.reference(), settings).expect_err("one byte short");
    assert!(matches!(
        error,
        QError::MemoryExceeded { requested_bytes, available_bytes }
            if requested_bytes == need && available_bytes == need - 1
    ));
    assert_eq!(short.memory().used(), 0);

    let exact = Ctx::new().with_memory_limit(need);
    let result = uccsd::run(&exact, &mol.reference(), settings).expect("exact fit");
    assert_eq!(exact.memory().used(), 0);

    // A budget someone else already holds part of counts as that much less.
    let held = Ctx::new().with_memory_limit(2 * need);
    held.memory().reserve(need + 1).expect("hold");
    assert_eq!(
        uccsd::run(&held, &mol.reference(), settings)
            .expect_err("held")
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(held.memory().used(), need + 1);

    let threads = rayon::current_num_threads();
    let need = utriples::workspace_bytes([5, 4], [2, 3], threads).expect("workspace");
    let short = Ctx::new().with_memory_limit(need - 1);
    assert_eq!(
        utriples::run(&short, &mol.reference(), &result)
            .expect_err("one byte short")
            .code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(need);
    utriples::run(&exact, &mol.reference(), &result).expect("exact fit");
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
    let mol = amidogen(&Ctx::new());
    let result = uccsd::run(&Ctx::new(), &mol.reference(), tight()).expect("UCCSD");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    for error in [
        uccsd::run(&cancelled, &mol.reference(), tight()).expect_err("cancelled"),
        utriples::run(&cancelled, &mol.reference(), &result).expect_err("cancelled"),
    ] {
        assert!(matches!(&error, QError::Cancelled { stage } if stage.contains("corr/uccsd")));
    }

    // Cancelled from outside while iterating: the sink sees the progress
    // event of iteration 2 and pulls the token; no later iteration reports.
    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error = uccsd::run(&ctx, &mol.reference(), tight()).expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(*sink.seen.lock().expect("lock"), [0, 1, 2]);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn amplitudes_that_do_not_converge_are_an_error_carrying_the_history() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let settings = CcsdSettings {
        max_iterations: 3,
        ..tight()
    };
    let error = uccsd::run(&ctx, &mol.reference(), settings).expect_err("three iterations");
    let QError::Numeric { operation, message } = &error else {
        panic!("expected NUMERIC, got {error:?}");
    };
    assert_eq!(operation, "uccsd");
    assert!(message.contains("UCCSD amplitude equations did not converge in 3 iterations"));
    assert!(message.contains("corr/uccsd"));
    // The starting amplitudes and each of the three updates, in order.
    assert_eq!(message.matches('[').count(), 4);
    for iteration in 0..4 {
        assert!(message.contains(&format!(" [{iteration} -0.")), "{message}");
    }
    assert_eq!(ctx.memory().used(), 0);

    // The same problem, allowed to finish, records the same first steps.
    let done = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
    assert!(done.iterations > 3);
    assert!(message.contains(&format!("{:.12}", done.history[3].correlation)));
}

/// The first-order energy is UMP2, by an implementation that shares nothing
/// with this one — its own integral transformation, the SCF's orbital
/// energies where this code rebuilds the Fock matrices — in total and by
/// spin component.
#[test]
fn the_history_starts_at_ump2_and_ends_inside_both_tolerances() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    for frozen_core in [None, Some(1)] {
        let settings = CcsdSettings {
            frozen_core,
            ..CcsdSettings::default()
        };
        let result = uccsd::run(&ctx, &mol.reference(), settings).expect("UCCSD");
        let first = result.history[0];
        let last = result.history[result.history.len() - 1];
        assert_eq!(first.iteration, 0);
        assert_eq!(first.energy_change.to_bits(), first.correlation.to_bits());
        assert_eq!(result.history.len(), result.iterations as usize + 1);
        assert_eq!(last.correlation.to_bits(), result.correlation.to_bits());
        assert!(last.energy_change.abs() <= settings.energy_tolerance);
        assert!(last.residual_norm <= settings.residual_tolerance);
        assert!(first.residual_norm > 1e-3);

        let spin = |index: usize| mp2::Reference {
            coefficients: &mol.coefficients[index],
            orbital_energies: &mol.orbital_energies[index],
            occupied: mol.occupied[index],
        };
        let ump2 = mp2::run_unrestricted(
            &ctx,
            &mol.eri,
            spin(0),
            spin(1),
            Mp2Settings {
                frozen_core,
                ..Mp2Settings::default()
            },
        )
        .expect("UMP2");
        let first_order = result.mp2_correlation.expect("canonical UHF reference");
        println!(
            "NH2 frozen {frozen_core:?}: UMP2 {:.10} (same spin {:.10}, opposite {:.10})  \
             first-order - UMP2 {:+.2e}  UCCSD {:.10}",
            ump2.correlation,
            ump2.same_spin,
            ump2.opposite_spin,
            first_order - ump2.correlation,
            result.correlation
        );
        assert_eq!(first_order.to_bits(), first.correlation.to_bits());
        assert!((first_order - ump2.correlation).abs() < 1e-10);
        assert!(ump2.correlation < -0.02 && result.correlation < ump2.correlation);

        // Default tolerances and tight ones agree to well inside the default.
        let converged = uccsd::run(
            &ctx,
            &mol.reference(),
            CcsdSettings {
                frozen_core,
                ..tight()
            },
        )
        .expect("UCCSD");
        assert!((result.correlation - converged.correlation).abs() < 1e-8);
    }
}

#[test]
fn frozen_core_changes_the_excitations_and_not_the_reference() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let all = uccsd::run(&ctx, &mol.reference(), tight()).expect("all-electron");
    let frozen = uccsd::run(&ctx, &mol.reference(), with_frozen(1)).expect("frozen core");
    assert_eq!(
        (all.frozen_core, all.active_occupied, all.virtuals),
        (0, [5, 4], [2, 3])
    );
    assert_eq!(
        (frozen.frozen_core, frozen.active_occupied, frozen.virtuals),
        (1, [4, 3], [2, 3])
    );
    assert_eq!(
        (all.t1[0].len(), all.t1[1].len(), all.t2_opposite_spin.len()),
        (10, 12, 5 * 4 * 2 * 3)
    );
    assert_eq!(
        (all.t2_same_spin[0].len(), all.t2_same_spin[1].len()),
        (100, 144)
    );
    assert_eq!(
        (
            frozen.t1[0].len(),
            frozen.t1[1].len(),
            frozen.t2_opposite_spin.len()
        ),
        (8, 9, 4 * 3 * 2 * 3)
    );
    // One determinant, two Fock matrices, one spin expectation value.
    assert_eq!(
        all.reference_energy.to_bits(),
        frozen.reference_energy.to_bits()
    );
    assert_eq!(
        all.s_squared_reference.to_bits(),
        frozen.s_squared_reference.to_bits()
    );
    // The nitrogen 1s pair's correlation is small in a minimal basis, and
    // real.
    let core = all.correlation - frozen.correlation;
    assert!(core < -1e-5 && core > -1e-3, "{core:e}");

    // Reported orbitals are columns of their spin's coefficient matrix, so
    // a frozen calculation never names orbital 0, nor an α virtual below 5
    // or a β virtual below 4.
    for (spin, first_virtual) in [(0, 5), (1, 4)] {
        for single in &frozen.largest_singles[spin] {
            assert!((1..first_virtual).contains(&single.occupied));
            assert!((first_virtual..7).contains(&single.virtual_orbital));
        }
        for double in &frozen.largest_same_spin_doubles[spin] {
            assert!(
                double
                    .occupied
                    .iter()
                    .all(|i| (1..first_virtual).contains(i))
            );
            assert!(
                double
                    .virtual_orbitals
                    .iter()
                    .all(|a| (first_virtual..7).contains(a))
            );
        }
    }
    for double in &frozen.largest_opposite_spin_doubles {
        assert!((1..5).contains(&double.occupied[0]) && (1..4).contains(&double.occupied[1]));
        assert!((5..7).contains(&double.virtual_orbitals[0]));
        assert!((4..7).contains(&double.virtual_orbitals[1]));
    }

    let all_t = utriples::run(&ctx, &mol.reference(), &all).expect("(T)");
    let frozen_t = utriples::run(&ctx, &mol.reference(), &frozen).expect("(T)");
    // C(5,3), C(5,2)·4, 5·C(4,2), C(4,3); then the same for four and three.
    assert_eq!(all_t.triples, [10, 40, 30, 4]);
    assert_eq!(frozen_t.triples, [4, 18, 12, 1]);
    assert_eq!((all_t.frozen_core, frozen_t.frozen_core), (0, 1));
    println!(
        "NH2 (T): all-electron {:.6e} {:?}; frozen core {:.6e}",
        all_t.correction, all_t.by_spin_case, frozen_t.correction
    );
    assert!(frozen_t.correction < -1e-5);
    let core_triples = all_t.correction - frozen_t.correction;
    assert!(
        core_triples != 0.0 && core_triples.abs() < 1e-6,
        "{core_triples:e}"
    );
    assert_eq!(
        frozen_t.correlation.to_bits(),
        (frozen.correlation + frozen_t.correction).to_bits()
    );

    // Amplitudes from one frozen-core setting are not amplitudes for another.
    let mismatched = UccsdResult {
        frozen_core: 0,
        ..frozen.clone()
    };
    let error = utriples::run(&ctx, &mol.reference(), &mismatched).expect_err("mismatch");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("[4, 3] correlated occupied") && message.contains("has [5, 4] and [2, 3]")));
}

#[test]
fn a_reference_with_nothing_to_excite_has_exactly_zero_correlation() {
    let ctx = Ctx::new();
    // A hydrogen atom in a minimal basis: one α electron, one orbital.
    let atom = molecule(&[("H", [0.0; 3])], 0, 2);
    let mol = unrestricted(&ctx, &atom, "STO-3G", false);
    let result = uccsd::run(&ctx, &mol.reference(), CcsdSettings::default()).expect("UCCSD");
    assert_eq!(result.correlation.to_bits(), 0.0_f64.to_bits());
    assert_eq!((result.active_occupied, result.virtuals), ([1, 0], [0, 1]));
    assert_eq!(result.iterations, 0);
    assert!(result.history.is_empty() && result.t1[0].is_empty());
    assert!((result.reference_energy - mol.scf_electronic).abs() < 1e-10);
    assert!((result.s_squared_reference - 0.75).abs() < 1e-12);
    assert_eq!(
        result.s_squared_projected.to_bits(),
        result.s_squared_reference.to_bits()
    );
    let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
    assert_eq!(
        (t.correction.to_bits(), t.correlation.to_bits(), t.triples),
        (0.0_f64.to_bits(), 0.0_f64.to_bits(), [0; 4])
    );

    // The same atom with room to move: one electron has singles and no
    // correlation, and from its own Hartree–Fock orbital the singles vanish.
    let mol = unrestricted(&ctx, &atom, "6-31G", false);
    let result = uccsd::run(&ctx, &mol.reference(), CcsdSettings::default()).expect("UCCSD");
    assert_eq!((result.active_occupied, result.virtuals), ([1, 0], [1, 2]));
    assert!(result.correlation.abs() < 1e-12 && result.t1_diagnostic < 1e-6);
    // From another orbital, the singles put it back: one electron is exact.
    let alpha = rotated(&mol.coefficients[0], 0, 1, 0.3);
    let reference = mol.reference_with(&alpha, &mol.coefficients[1], mol.occupied);
    let moved = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
    assert!(moved.reference_energy > mol.scf_electronic + 1e-3);
    assert!((moved.reference_energy + moved.correlation - mol.scf_electronic).abs() < 1e-9);
    assert_eq!(moved.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());

    // Every occupied orbital frozen: helium's pair.
    let helium = unrestricted(&ctx, &molecule(&[("He", [0.0; 3])], 0, 1), "6-31G", false);
    let result = uccsd::run(&ctx, &helium.reference(), with_frozen(1)).expect("UCCSD");
    assert_eq!(result.correlation.to_bits(), 0.0_f64.to_bits());
    assert_eq!((result.active_occupied, result.iterations), ([0, 0], 0));
    assert!(result.budget.terms.is_empty());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn diagnostics_describe_the_amplitudes_they_come_with() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
    let (o, v) = (result.active_occupied, result.virtuals);

    // √[(‖t₁α‖² + ‖t₁β‖²) / 2N] over the nine correlated electrons.
    let norm_squared: f64 = result.t1.iter().flatten().map(|t| t * t).sum();
    assert!((result.t1_diagnostic - (norm_squared / 18.0).sqrt()).abs() < 1e-15);
    assert!(result.t1_diagnostic > 1e-4 && result.t1_diagnostic < ccsd::T1_DIAGNOSTIC_THRESHOLD);
    assert_eq!(result.suspect_reference(), None);

    // Spin: a slightly contaminated doublet determinant, a wavefunction two
    // orders of magnitude closer to a doublet.
    assert!((result.s_squared_reference - mol.s_squared).abs() < 1e-8);
    assert_eq!(result.s_squared_exact.to_bits(), 0.75_f64.to_bits());
    assert!(result.spin_contamination() > 1e-3 && result.spin_contamination() < 0.05);
    assert!((result.s_squared_projected - 0.75).abs() < 0.02 * result.spin_contamination());

    // The listed amplitudes are the stored ones, largest first, and nothing
    // stored is larger than the first listed.
    for spin in 0..2 {
        let largest = result.t1[spin].iter().fold(0.0_f64, |m, t| m.max(t.abs()));
        let listed = &result.largest_singles[spin];
        assert_eq!(listed.len(), ccsd::LARGEST_AMPLITUDES);
        assert_eq!(listed[0].amplitude.abs().to_bits(), largest.to_bits());
        assert!(
            listed
                .windows(2)
                .all(|p| p[0].amplitude.abs() >= p[1].amplitude.abs())
        );
        for single in listed {
            let stored = result.t1[spin]
                [single.occupied * v[spin] + (single.virtual_orbital - mol.occupied[spin])];
            assert_eq!(stored.to_bits(), single.amplitude.to_bits());
        }

        let stored = &result.t2_same_spin[spin];
        let largest = stored.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
        let listed = &result.largest_same_spin_doubles[spin];
        assert!(!listed.is_empty() && listed.len() <= ccsd::LARGEST_AMPLITUDES);
        assert!((listed[0].amplitude.abs() - largest).abs() < 1e-12);
        for double in listed {
            let [i, j] = double.occupied;
            let [a, b] = double.virtual_orbitals.map(|a| a - mol.occupied[spin]);
            // Each antisymmetry-equivalent set of four is listed once.
            assert!(i < j && a < b);
            let at = |i: usize, j: usize, a: usize, b: usize| {
                stored[((i * o[spin] + j) * v[spin] + a) * v[spin] + b]
            };
            assert_eq!(at(i, j, a, b).to_bits(), double.amplitude.to_bits());
            assert!((at(j, i, a, b) + double.amplitude).abs() < 1e-12);
            assert!((at(i, j, b, a) + double.amplitude).abs() < 1e-12);
        }
    }
    let largest = result
        .t2_opposite_spin
        .iter()
        .fold(0.0_f64, |m, t| m.max(t.abs()));
    let listed = &result.largest_opposite_spin_doubles;
    assert_eq!(listed.len(), ccsd::LARGEST_AMPLITUDES);
    assert_eq!(listed[0].amplitude.abs().to_bits(), largest.to_bits());
    for double in listed {
        let [i, j] = double.occupied;
        let (a, b) = (
            double.virtual_orbitals[0] - mol.occupied[0],
            double.virtual_orbitals[1] - mol.occupied[1],
        );
        let stored = result.t2_opposite_spin[((i * o[1] + j) * v[0] + a) * v[1] + b];
        assert_eq!(stored.to_bits(), double.amplitude.to_bits());
    }

    // Budget: an uncalibrated method term and a convergence term for UCCSD;
    // a method term scaled by the correction for UCCSD(T).
    let kinds: Vec<_> = result.budget.terms.iter().map(|t| t.kind).collect();
    assert_eq!(kinds, [TermKind::Method, TermKind::Numeric]);
    let method = &result.budget.terms[0];
    assert_eq!(method.basis, ConfidenceBasis::Heuristic);
    assert!((method.plus - ccsd::METHOD_ERROR_FRACTION * result.correlation.abs()).abs() < 1e-15);
    let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
    let method = &t.budget.terms[0];
    assert_eq!(
        (method.kind, method.basis),
        (TermKind::Method, ConfidenceBasis::Heuristic)
    );
    assert!((method.plus - triples::METHOD_ERROR_FRACTION * t.correction.abs()).abs() < 1e-18);
    assert_eq!(t.budget.terms[1], result.budget.terms[1]);
    assert!((t.by_spin_case.iter().sum::<f64>() - t.correction).abs() < 1e-15);
}

#[test]
fn triples_refuse_amplitudes_that_belong_to_another_calculation() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");

    let mut tampered = result.clone();
    tampered.t2_opposite_spin[7] += 1e-6;
    let error = utriples::run(&ctx, &mol.reference(), &tampered).expect_err("tampered");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("belong to another calculation")));

    let mut short = result.clone();
    short.t1[1].pop();
    assert_eq!(
        utriples::run(&ctx, &mol.reference(), &short)
            .expect_err("short")
            .code(),
        "INVALID_INPUT"
    );

    let mut poisoned = result.clone();
    poisoned.t2_same_spin[0][3] = f64::NAN;
    assert_eq!(
        utriples::run(&ctx, &mol.reference(), &poisoned)
            .expect_err("poisoned")
            .code(),
        "INVALID_INPUT"
    );

    // Amplitudes of the determinant with the spins exchanged are not these.
    assert_eq!(
        utriples::run(&ctx, &mol.spin_flipped(), &result)
            .expect_err("other spins")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// Which spin is called α is a convention. The determinant with four α and
/// five β electrons — more β than α — is the same state, and every number
/// comes out the same with the spin blocks exchanged.
#[test]
fn exchanging_the_two_spins_changes_nothing() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
    let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
    let flipped = uccsd::run(&ctx, &mol.spin_flipped(), tight()).expect("UCCSD");
    let flipped_t = utriples::run(&ctx, &mol.spin_flipped(), &flipped).expect("(T)");
    println!(
        "NH2 spin flip: UCCSD {:+.2e}  (T) {:+.2e}  <S2> {:+.2e}  projected {:+.2e}",
        flipped.correlation - result.correlation,
        flipped_t.correction - t.correction,
        flipped.s_squared_reference - result.s_squared_reference,
        flipped.s_squared_projected - result.s_squared_projected
    );
    assert_eq!(flipped.active_occupied, [4, 5]);
    assert_eq!(flipped.virtuals, [3, 2]);
    assert!((flipped.reference_energy - result.reference_energy).abs() < 1e-11);
    assert!((flipped.correlation - result.correlation).abs() < 1e-10);
    assert!((flipped.t1_diagnostic - result.t1_diagnostic).abs() < 1e-9);
    assert!((flipped.s_squared_reference - result.s_squared_reference).abs() < 1e-11);
    assert!((flipped.s_squared_projected - result.s_squared_projected).abs() < 1e-9);
    assert_eq!(flipped.s_squared_exact.to_bits(), 0.75_f64.to_bits());
    assert!((flipped_t.correction - t.correction).abs() < 1e-10);
    // ααα ↔ βββ and ααβ ↔ αββ.
    for case in 0..4 {
        assert!((flipped_t.by_spin_case[case] - t.by_spin_case[3 - case]).abs() < 1e-10);
        assert_eq!(flipped_t.triples[case], t.triples[3 - case]);
    }
    // The singles blocks are each other's.
    for (x, y) in flipped.t1[0].iter().zip(&result.t1[1]) {
        assert!((x - y).abs() < 1e-8);
    }
}

/// UCCSD depends on each spin's occupied and virtual spaces, not on the
/// orbitals chosen to span them: mixing two occupied α orbitals, two
/// virtual β ones, or all of those at once leaves the energy where it was.
/// `(T)` is not invariant and refuses the mixed orbitals.
#[test]
fn rotations_within_a_spin_s_occupied_or_virtual_space_leave_uccsd_unchanged() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let canonical = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
    let [alpha, beta] = &mol.coefficients;
    let occupied_alpha = rotated(alpha, 2, 4, 0.6);
    let virtual_alpha = rotated(alpha, 5, 6, -0.9);
    let occupied_beta = rotated(beta, 1, 3, 0.4);
    let virtual_beta = rotated(&rotated(beta, 4, 6, 0.8), 5, 6, 0.3);
    let both_alpha = rotated(&occupied_alpha, 5, 6, -0.9);
    for (name, a, b) in [
        ("occupied alpha", &occupied_alpha, beta),
        ("virtual alpha", &virtual_alpha, beta),
        ("occupied beta", alpha, &occupied_beta),
        ("virtual beta", alpha, &virtual_beta),
        ("all four spaces", &both_alpha, &virtual_beta),
    ] {
        let reference = mol.reference_with(a, b, mol.occupied);
        let result = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
        println!(
            "NH2 rotated {name}: UCCSD - canonical {:+.2e}, off-diagonal Fock {:.3}, {} iterations",
            result.correlation - canonical.correlation,
            result.off_diagonal_fock,
            result.iterations
        );
        assert!(result.off_diagonal_fock > 1e-2 && result.brillouin_violation < 1e-7);
        assert!(!result.canonical && result.mp2_correlation.is_none());
        assert!((result.reference_energy - canonical.reference_energy).abs() < 1e-10);
        assert!(
            (result.correlation - canonical.correlation).abs() < 1e-9,
            "{name}"
        );
        // The determinant is the same one, and so is its spin.
        assert!((result.s_squared_reference - canonical.s_squared_reference).abs() < 1e-10);
        assert!((result.s_squared_projected - canonical.s_squared_projected).abs() < 1e-8);
        let error = utriples::run(&ctx, &reference, &result).expect_err("not canonical");
        let QError::Unsupported { what, hint } = &error else {
            panic!("expected UNSUPPORTED, got {error:?}");
        };
        assert!(what.contains("not canonical unrestricted Hartree-Fock"));
        assert!(hint.as_deref().is_some_and(|h| h.contains("ROHF")));
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Size consistency with an open shell: a lithium atom and a beryllium atom
/// a hundred bohr apart. The reference energy, the UCCSD correlation energy
/// and the `(T)` correction of the pair are the sums of lithium's — from the
/// unrestricted code — and beryllium's — from the *closed-shell* code, which
/// the pair calculation never calls.
#[test]
fn a_radical_and_a_distant_closed_shell_atom_add_up() {
    let ctx = Ctx::new();
    let basis = "6-31G";
    let pair = unrestricted(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("Be", [0.0, 0.0, 100.0])], 0, 2),
        basis,
        false,
    );
    let lithium = unrestricted(&ctx, &molecule(&[("Li", [0.0; 3])], 0, 2), basis, false);
    let beryllium =
        cc_support::molecular(&ctx, &cc_support::molecule(&[("Be", [0.0; 3])], 0), basis);

    let pair_ccsd = uccsd::run(&ctx, &pair.reference(), tight()).expect("UCCSD");
    let pair_t = utriples::run(&ctx, &pair.reference(), &pair_ccsd).expect("(T)");
    let radical = uccsd::run(&ctx, &lithium.reference(), tight()).expect("UCCSD");
    let radical_t = utriples::run(&ctx, &lithium.reference(), &radical).expect("(T)");
    let closed = ccsd::run(&ctx, &beryllium.reference(), tight()).expect("CCSD");
    let closed_t = triples::run(&ctx, &beryllium.reference(), &closed).expect("(T)");
    println!(
        "Li...Be: UHF pair - sum {:+.2e}; UCCSD {:.10} = {:.10} + {:.10} ({:+.2e}); (T) {:.6e} \
         = {:.6e} + {:.6e} ({:+.2e}); triples {:?}",
        pair.scf_total - lithium.scf_total - beryllium.scf_total,
        pair_ccsd.correlation,
        radical.correlation,
        closed.correlation,
        pair_ccsd.correlation - radical.correlation - closed.correlation,
        pair_t.correction,
        radical_t.correction,
        closed_t.correction,
        pair_t.correction - radical_t.correction - closed_t.correction,
        pair_t.triples
    );
    // The SCF found the two neutral atoms.
    assert!((pair.scf_total - lithium.scf_total - beryllium.scf_total).abs() < 1e-8);
    assert_eq!(pair.occupied, [4, 3]);
    // Both fragments correlate, beryllium much the more, and both have
    // triples; the pair has triples that span the two atoms and must vanish.
    assert!(radical.correlation < -1e-4 && closed.correlation < -1e-2);
    assert!(radical_t.correction < -1e-7 && closed_t.correction < -1e-6);
    assert!(pair_t.triples.iter().sum::<usize>() > radical_t.triples.iter().sum::<usize>() + 4);
    assert!(
        (pair_ccsd.correlation - radical.correlation - closed.correlation).abs() < 1e-8,
        "UCCSD is not additive"
    );
    assert!(
        (pair_t.correction - radical_t.correction - closed_t.correction).abs() < 1e-9,
        "(T) is not additive"
    );
    // The spin of the pair is the radical's.
    assert!((pair_ccsd.s_squared_reference - radical.s_squared_reference).abs() < 1e-8);
    assert!((pair_ccsd.s_squared_projected - radical.s_squared_projected).abs() < 1e-7);
}

#[test]
fn energies_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = amidogen(&ctx);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = uccsd::run(&ctx, &mol.reference(), tight()).expect("UCCSD");
                let t = utriples::run(&ctx, &mol.reference(), &result).expect("(T)");
                (result, t)
            })
    };
    let (one, one_t) = on(1);
    assert!(one_t.correction < -1e-5 && one_t.triples == [10, 40, 30, 4]);
    for threads in [2, 8] {
        let (many, many_t) = on(threads);
        assert_eq!(many.correlation.to_bits(), one.correlation.to_bits());
        assert_eq!(
            many.reference_energy.to_bits(),
            one.reference_energy.to_bits()
        );
        assert_eq!(many.iterations, one.iterations);
        assert_eq!(many.residual_norm.to_bits(), one.residual_norm.to_bits());
        assert_eq!(
            many.s_squared_projected.to_bits(),
            one.s_squared_projected.to_bits()
        );
        let same = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same(&many.t2_opposite_spin, &one.t2_opposite_spin));
        for spin in 0..2 {
            assert!(same(&many.t1[spin], &one.t1[spin]));
            assert!(same(&many.t2_same_spin[spin], &one.t2_same_spin[spin]));
        }
        assert_eq!(
            many_t.correction.to_bits(),
            one_t.correction.to_bits(),
            "{threads} threads"
        );
        assert!(same(&many_t.by_spin_case, &one_t.by_spin_case));
    }
}
