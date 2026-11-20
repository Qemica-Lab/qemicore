//! Coefficient splitting against the partition it starts from and against
//! the published variances of Yen, Ganeshram and Izmaylov
//! (arXiv:2201.01471; npj Quantum Information 9, 14 (2023)).
//!
//! The figure of merit is `(Σ_g σ_g)²`, the variance of the energy
//! estimate times the number of shots at the optimal allocation, with the
//! exact variances of the ground state — the quantity of their Tables 1,
//! 3 and 4, in Hartree squared. Their molecules are H2 and LiH in STO-3G
//! at 1 Å; the fully commuting figures do not depend on the
//! fermion-to-qubit mapping (theirs is Bravyi–Kitaev, this one
//! Jordan–Wigner, and the two differ by a Clifford circuit, which
//! preserves commutation), the qubit-wise ones do. Systems here: H2
//! (4 qubits) and linear H4 (8 qubits); LiH (12 qubits) is ignored by
//! default and was run in an optimised build.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "bitwise comparisons, small test counts and tests that list their cases"
)]

mod molecule_support;
mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::Observable;
use qemicore_estim::coefficient_splitting::{self as splitting, Options, Overlap};
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::pauli_estimation::{self as pe, Allocation};

fn options(commutation: Commutation) -> Options {
    Options {
        grouping: grouping::Options { commutation },
        ..Options::default()
    }
}

/// Minimal-basis H2 at 1 Å: 0.136 in every column of the published
/// tables, for both relations, because nothing can be gained by sharing.
#[test]
fn hydrogen_has_the_published_variance_and_nothing_to_gain() {
    let ctx = Ctx::new();
    let system = molecule_support::h2(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    assert!((observable.exact(&state).unwrap() - system.energy).abs() < 1e-10);
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let out = splitting::run(
            &ctx,
            &observable,
            &state,
            &Options {
                regularisation: 0.0,
                ..options(commutation)
            },
        )
        .unwrap();
        let partition = splitting::variance_factor(&ctx, &state, &out.partition, None).unwrap();
        let split = splitting::variance_factor(&ctx, &state, &out.plan, None).unwrap();
        assert!(
            (partition - 0.136).abs() < 1e-3,
            "{commutation:?}: {partition}"
        );
        assert!((split - 0.136).abs() < 1e-3, "{commutation:?}: {split}");
        // At zero regularisation the proxy's figures are the state's.
        assert!((out.partition_factor - partition).abs() < 1e-12);
        assert!(out.split_factor <= out.partition_factor + 1e-12);
    }
}

/// Linear H4: the split lowers the true variance by more than a quarter
/// under full commutation and more than a third qubit-wise, with a proxy
/// that is not the state measured and the default regularisation.
#[test]
fn splitting_lowers_the_variance_of_a_hydrogen_chain() {
    let ctx = Ctx::new();
    let system = molecule_support::h4(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    let proxy = system.singles_doubles(&ctx);
    assert!(state.fidelity(&proxy).unwrap() < 1.0 - 1e-6);
    for (commutation, partition_expected, ceiling) in [
        (Commutation::General, 1.015, 0.72),
        (Commutation::QubitWise, 3.993, 2.50),
    ] {
        let out = splitting::run(
            &ctx,
            &observable,
            &proxy,
            &Options {
                max_sweeps: 150,
                ..options(commutation)
            },
        )
        .unwrap();
        assert!(out.shared > 0 && out.memberships > out.strings);
        assert_eq!(out.strings, observable.terms().len());
        assert!(out.split_factor < out.partition_factor);
        assert!((out.fractions.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let partition = splitting::variance_factor(&ctx, &state, &out.partition, None).unwrap();
        assert!(
            (partition - partition_expected).abs() < 2e-3,
            "{commutation:?}: {partition}"
        );
        // What a run would see: the true variances at the proxy's allocation.
        let split =
            splitting::variance_factor(&ctx, &state, &out.plan, Some(&out.fractions)).unwrap();
        assert!(split < ceiling, "{commutation:?}: {split}");
        // The plan is a function of its inputs.
        let again = splitting::run(
            &ctx,
            &observable,
            &proxy,
            &Options {
                max_sweeps: 150,
                ..options(commutation)
            },
        )
        .unwrap();
        assert_eq!(out, again);
    }
}

/// The split plan goes through the existing estimator: its estimate is
/// unbiased — the shares of a string sum to its coefficient — and its
/// error bar is the one the exact variances predict, below the
/// partition's at the same shots.
#[test]
fn a_split_plan_is_estimated_within_its_error_bar() {
    let ctx = Ctx::new();
    let system = molecule_support::h4(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    let out = splitting::run(
        &ctx,
        &observable,
        &system.singles_doubles(&ctx),
        &Options {
            max_sweeps: 150,
            ..options(Commutation::General)
        },
    )
    .unwrap();
    let shots = 30_000;
    let predicted = (splitting::variance_factor(&ctx, &state, &out.plan, Some(&out.fractions))
        .unwrap()
        / shots as f64)
        .sqrt();
    let partition =
        (splitting::variance_factor(&ctx, &state, &out.partition, Some(&out.partition_fractions))
            .unwrap()
            / shots as f64)
            .sqrt();
    assert!(
        predicted < 0.86 * partition,
        "{predicted} against {partition}"
    );
    let mut pulls = Vec::new();
    for seed in 0..12 {
        let sampling = pe::Options {
            seed: Some(seed),
            allocation: Allocation::Fractions(out.fractions.clone()),
            ..pe::Options::new(shots)
        };
        let sample = pe::estimate(&ctx, &state, &out.plan, &sampling).unwrap();
        let estimate = sample.estimates[0];
        assert!(
            (estimate.standard_error / predicted - 1.0).abs() < 0.06,
            "{} against {predicted}",
            estimate.standard_error
        );
        // A string appears once for every group that reads it.
        assert_eq!(sample.strings.len(), out.memberships);
        pulls.push((estimate.value - system.energy) / estimate.standard_error);
        // The same shots through the partition's reader of counts.
        let histograms = pe::sample_histograms(&ctx, &state, &out.plan, &sampling).unwrap();
        assert_eq!(pe::read_histograms(&out.plan, &histograms).unwrap(), sample);
    }
    assert!(pulls.iter().all(|p| p.abs() < 4.0), "{pulls:?}");
    let mean_square = pulls.iter().map(|p| p * p).sum::<f64>() / pulls.len() as f64;
    assert!((0.25..2.6).contains(&mean_square), "{mean_square}");

    // Bitwise the same at every thread count, as every plan is.
    let sampling = pe::Options {
        seed: Some(3),
        allocation: Allocation::Fractions(out.fractions.clone()),
        ..pe::Options::new(5_000)
    };
    let one = support::with_threads(1, || pe::estimate(&ctx, &state, &out.plan, &sampling));
    let many = support::with_threads(5, || pe::estimate(&ctx, &state, &out.plan, &sampling));
    assert_eq!(one.unwrap(), many.unwrap());
}

/// With no overlap the plan is the partition of the existing estimator,
/// and its estimates are that estimator's to the bit.
#[test]
fn without_overlap_the_plan_is_the_partition() {
    let ctx = Ctx::new();
    let system = molecule_support::h4(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let out = splitting::run(
            &ctx,
            &observable,
            &state,
            &Options {
                overlap: Overlap::None,
                ..options(commutation)
            },
        )
        .unwrap();
        assert_eq!((out.shared, out.sweeps, out.converged), (0, 0, true));
        assert_eq!(out.memberships, out.strings);
        assert_eq!(out.split_factor, out.partition_factor);
        let existing = pe::plan(
            &ctx,
            std::slice::from_ref(&observable),
            &grouping::Options { commutation },
        )
        .unwrap();
        assert_eq!(existing.groups(), out.plan.groups());
        let sampling = pe::Options {
            seed: Some(11),
            allocation: Allocation::Uniform,
            ..pe::Options::new(40 * existing.groups())
        };
        let reference = pe::estimate(&ctx, &state, &existing, &sampling).unwrap();
        for plan in [&out.plan, &out.partition] {
            let sample = pe::estimate(&ctx, &state, plan, &sampling).unwrap();
            assert_eq!(sample, reference, "{commutation:?}");
        }
    }
}

#[test]
fn what_cannot_be_split_is_refused() {
    let ctx = Ctx::new();
    let system = molecule_support::h2(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    // A determinant gives every Z string variance zero: an allocation that
    // followed it would starve the group that reads them.
    let determinant = system.hartree_fock(&ctx);
    let bare = Options {
        regularisation: 0.0,
        ..Options::default()
    };
    assert_eq!(
        field(splitting::run(&ctx, &observable, &determinant, &bare).unwrap_err()),
        "coefficient_splitting.regularisation"
    );
    // With the default regularisation the same proxy gives a plan, and the
    // plan still measures the observable: its true variance is finite.
    let out = splitting::run(&ctx, &observable, &determinant, &Options::default()).unwrap();
    let factor = splitting::variance_factor(&ctx, &state, &out.plan, Some(&out.fractions)).unwrap();
    assert!(factor.is_finite() && factor > 0.1);

    let constant = Observable::new(4, 1.5, &[]).unwrap();
    assert_eq!(
        field(splitting::run(&ctx, &constant, &state, &Options::default()).unwrap_err()),
        "coefficient_splitting.observable"
    );
    let wide = molecule_support::h4(&ctx).ground_statevector(&ctx);
    assert!(matches!(
        splitting::run(&ctx, &observable, &wide, &Options::default()),
        Err(QError::InvalidInput { .. })
    ));
    assert_eq!(
        field(
            splitting::run(
                &ctx,
                &observable,
                &state,
                &Options {
                    regularisation: 2.0,
                    ..Options::default()
                }
            )
            .unwrap_err()
        ),
        "coefficient_splitting.regularisation"
    );
    assert_eq!(
        field(splitting::variance_factor(&ctx, &state, &out.plan, Some(&[1.0])).unwrap_err()),
        "coefficient_splitting.fractions"
    );
    let two = pe::plan(
        &ctx,
        &[observable.clone(), observable.clone()],
        &grouping::Options::default(),
    )
    .unwrap();
    assert_eq!(
        field(splitting::variance_factor(&ctx, &state, &two, None).unwrap_err()),
        "coefficient_splitting.plan"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        splitting::run(&cancelled, &observable, &state, &Options::default()),
        Err(QError::Cancelled { .. })
    ));
}

/// LiH at 1 Å, 12 qubits, against Tables 1, 2 and 4 of Yen et al.: 42
/// fully commuting groups and 1466 further memberships; sorted insertion
/// 0.882; iterative coefficient splitting 0.232 with exact covariances.
/// Ignored: about ten seconds in an optimised build, minutes in a debug
/// one.
#[test]
#[ignore = "12 qubits and 2000 sweeps: run in an optimised build"]
fn lithium_hydride_reproduces_the_published_variances() {
    let ctx = Ctx::new();
    let system = molecule_support::lih(&ctx);
    let observable = system.observable();
    let state = system.ground_statevector(&ctx);
    let exact = splitting::run(
        &ctx,
        &observable,
        &state,
        &Options {
            regularisation: 0.0,
            max_sweeps: 2000,
            ..options(Commutation::General)
        },
    )
    .unwrap();
    assert_eq!(exact.plan.groups(), 42);
    assert_eq!(exact.memberships - exact.strings, 1466);
    let partition = splitting::variance_factor(&ctx, &state, &exact.partition, None).unwrap();
    let split = splitting::variance_factor(&ctx, &state, &exact.plan, None).unwrap();
    println!(
        "LiH fully commuting, exact covariances: sorted insertion {partition:.4} (published \
         0.882), split {split:.4} after {} sweeps (published 0.232)",
        exact.sweeps
    );
    assert!((partition - 0.882).abs() < 1e-3, "{partition}");
    assert!((split - 0.232).abs() < 1e-3, "{split}");

    for (label, proxy, regularisation) in [
        ("exact state", system.ground_statevector(&ctx), 0.01),
        ("singles and doubles", system.singles_doubles(&ctx), 0.01),
        ("singles and doubles", system.singles_doubles(&ctx), 0.001),
        ("Hartree-Fock", system.hartree_fock(&ctx), 0.01),
    ] {
        for commutation in [Commutation::General, Commutation::QubitWise] {
            let out = splitting::run(
                &ctx,
                &observable,
                &proxy,
                &Options {
                    regularisation,
                    ..options(commutation)
                },
            )
            .unwrap();
            let partition = splitting::variance_factor(
                &ctx,
                &state,
                &out.partition,
                Some(&out.partition_fractions),
            )
            .unwrap();
            let split =
                splitting::variance_factor(&ctx, &state, &out.plan, Some(&out.fractions)).unwrap();
            println!(
                "LiH {commutation:?}, proxy {label}, regularisation {regularisation}: {} groups, \
                 partition {partition:.4}, split {split:.4} at the proxy's allocation, {} sweeps, \
                 converged {}",
                out.plan.groups(),
                out.sweeps,
                out.converged
            );
            assert!(split < partition);
        }
    }
}
