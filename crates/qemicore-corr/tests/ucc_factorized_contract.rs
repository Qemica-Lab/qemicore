//! What the factorised unrestricted coupled-cluster entry points promise
//! besides an energy: what is admitted and refused and how, that
//! cancellation is honoured, and that the answer does not depend on the
//! thread count or on which spin is called α.

mod ucc_support;

use std::sync::Arc;

use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::TermKind;
use qemicore_corr::cc::CcsdSettings;
use qemicore_corr::cc::factorized::{Factors, MAX_WORKSPACE_BYTES, Origin};
use qemicore_corr::cc::unrestricted::factorized::{self, Dimensions, MeanField};
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals, ccsd as uccsd};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_tensor::dense::Matrix;
use ucc_support::{Open, molecule, restricted_open, tight, unrestricted};

/// Cholesky threshold for tests that are about something else.
const THRESHOLD: f64 = 1e-8;

const HYDROXYL: [(&str, [f64; 3]); 2] = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.833])];

/// The hydroxyl radical in a minimal basis: five α and four β electrons in
/// six orbitals.
fn small(ctx: &Ctx) -> Open {
    unrestricted(ctx, &molecule(&HYDROXYL, 0, 2), "STO-3G", false)
}

fn decompose(ctx: &Ctx, mol: &Open, threshold: f64) -> Cholesky {
    cholesky::decompose(ctx, &mol.eri, mol.coefficients[0].rows(), threshold).expect("cholesky")
}

fn canonical(mol: &Open) -> MeanField<'_> {
    MeanField::Canonical {
        orbital_energies: [&mol.orbital_energies[0], &mol.orbital_energies[1]],
    }
}

fn factorised<'a>(
    mol: &'a Open,
    cholesky: &'a Cholesky,
    threshold: f64,
    mean_field: MeanField<'a>,
) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_cholesky(cholesky, threshold),
        mean_field,
        alpha: SpinOrbitals {
            coefficients: &mol.coefficients[0],
            occupied: mol.occupied[0],
        },
        beta: SpinOrbitals {
            coefficients: &mol.coefficients[1],
            occupied: mol.occupied[1],
        },
    }
}

fn dimensions(mol: &Open, frozen: usize, vectors: usize) -> Dimensions {
    let nmo = mol.nmo();
    Dimensions {
        basis_functions: mol.coefficients[0].rows(),
        orbitals: nmo,
        active_occupied: mol.occupied.map(|o| o - frozen),
        virtuals: mol.occupied.map(|o| nmo - o),
        vectors,
    }
}

#[test]
fn the_memory_budget_admits_the_stated_workspace_and_nothing_less() {
    let mol = small(&Ctx::new());
    let cholesky = decompose(&Ctx::new(), &mol, THRESHOLD);
    let reference = factorised(&mol, &cholesky, THRESHOLD, canonical(&mol));
    let settings = CcsdSettings::default();
    let threads = rayon::current_num_threads();
    let sizes = dimensions(&mol, 0, cholesky.rank);
    let need =
        factorized::ccsd::workspace_bytes(sizes, settings.diis_space, threads).expect("count");
    assert_eq!(need, 1 << 20);

    let short = Ctx::new().with_memory_limit(need - 1);
    let error = factorized::ccsd::run(&short, &reference, settings).expect_err("one byte short");
    assert!(matches!(
        error,
        QError::MemoryExceeded { requested_bytes, available_bytes }
            if requested_bytes == need && available_bytes == need - 1
    ));
    assert_eq!(short.memory().used(), 0);

    let exact = Ctx::new().with_memory_limit(need);
    let result = factorized::ccsd::run(&exact, &reference, settings).expect("exact fit");
    assert_eq!(exact.memory().used(), 0);

    let need = factorized::triples::workspace_bytes(sizes, threads).expect("count");
    let short = Ctx::new().with_memory_limit(need - 1);
    assert_eq!(
        factorized::triples::run(&short, &reference, &result.ccsd)
            .expect_err("one byte short")
            .code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(need);
    factorized::triples::run(&exact, &reference, &result.ccsd).expect("exact fit");
    assert_eq!((short.memory().used(), exact.memory().used()), (0, 0));
}

/// A reference too large for the ceiling, built from nothing but its sizes:
/// the refusal comes before any factor is read.
#[test]
fn a_problem_above_the_workspace_ceiling_is_refused_by_size_alone() {
    let ctx = Ctx::new();
    let n = 601;
    let (zeros, identity) = (Matrix::zeros(n, n), Matrix::identity(n));
    let (vector, diagonal) = (vec![0.0; n * n], vec![0.0; n * n]);
    let reference = |occupied: [usize; 2]| factorized::Reference {
        core_hamiltonian: &zeros,
        overlap: &identity,
        factors: Factors {
            nbf: n,
            vectors: 1,
            data: &vector,
            origin: Origin::Cholesky {
                threshold: 1e-6,
                remaining_diagonal: &diagonal,
            },
        },
        mean_field: MeanField::Factors,
        alpha: SpinOrbitals {
            coefficients: &identity,
            occupied: occupied[0],
        },
        beta: SpinOrbitals {
            coefficients: &identity,
            occupied: occupied[1],
        },
    };
    let sizes = |occupied: [usize; 2]| Dimensions {
        basis_functions: n,
        orbitals: n,
        active_occupied: occupied,
        virtuals: occupied.map(|o| n - o),
        vectors: 1,
    };
    let settings = CcsdSettings::default();
    let threads = rayon::current_num_threads();
    let ccsd_need = |occupied: [usize; 2]| {
        factorized::ccsd::workspace_bytes(sizes(occupied), settings.diis_space, threads)
            .expect("count")
    };
    // Nothing with three virtual indices is held: one electron of each spin
    // beside six hundred virtual orbitals fits.
    assert!(ccsd_need([1, 1]) < MAX_WORKSPACE_BYTES);
    let need = ccsd_need([40, 39]);
    assert!(need > MAX_WORKSPACE_BYTES);
    let error = factorized::ccsd::run(&ctx, &reference([40, 39]), settings).expect_err("large");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("factorised unrestricted CCSD over [40, 39] correlated occupied"));
    assert!(what.contains(&format!("{need} bytes")) && what.contains("ceiling is 4294967296"));
    assert!(
        hint.as_deref()
            .is_some_and(|h| h.contains("local treatment"))
    );
    assert_eq!(ctx.memory().used(), 0);
    // The dense form refuses the same orbital count at its own, lower one.
    assert!(n > unrestricted::MAX_ACTIVE_ORBITALS);
}

/// The `(code, message)` of what CCSD says about a reference.
fn refusal(ctx: &Ctx, reference: &factorized::Reference<'_>) -> (String, String) {
    let error = factorized::ccsd::run(ctx, reference, CcsdSettings::default())
        .expect_err("the reference is refused");
    (error.code().to_string(), error.to_string())
}

#[test]
fn factors_and_mean_fields_that_do_not_describe_the_reference_are_refused() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = decompose(&ctx, &mol, THRESHOLD);
    let good = factorised(&mol, &cholesky, THRESHOLD, canonical(&mol));
    let nbf = cholesky.nbf;

    // Factors over another basis.
    let other = Factors {
        nbf: nbf + 1,
        ..good.factors
    };
    let (code, message) = refusal(
        &ctx,
        &factorized::Reference {
            factors: other,
            ..good
        },
    );
    assert_eq!(code, "INVALID_INPUT");
    assert!(
        message.contains("the factors are over 7 basis functions"),
        "{message}"
    );

    // More vectors than symmetric products.
    let many = nbf * (nbf + 1) / 2 + 1;
    let data = vec![0.0; many * nbf * nbf];
    let dependent = Factors {
        vectors: many,
        data: &data,
        ..good.factors
    };
    let (code, message) = refusal(
        &ctx,
        &factorized::Reference {
            factors: dependent,
            ..good
        },
    );
    assert_eq!(code, "UNSUPPORTED");
    assert!(message.contains("linearly dependent factors"), "{message}");

    // A threshold the decomposition did not reach.
    let coarse = decompose(&ctx, &mol, 1e-3);
    let (code, message) = refusal(
        &ctx,
        &factorized::Reference {
            factors: Factors::from_cholesky(&coarse, 1e-9),
            ..good
        },
    );
    assert_eq!(code, "INVALID_INPUT");
    assert!(message.contains("did not reach it"), "{message}");

    // Orbital energies of the wrong length, and a Fock matrix that is not
    // symmetric.
    let short = &mol.orbital_energies[1][1..];
    let (code, message) = refusal(
        &ctx,
        &factorized::Reference {
            mean_field: MeanField::Canonical {
                orbital_energies: [&mol.orbital_energies[0], short],
            },
            ..good
        },
    );
    assert_eq!(code, "INVALID_INPUT");
    assert!(message.contains("beta orbital energies"), "{message}");
    let mut skew = mol.core.clone();
    skew.set(0, 1, skew.get(0, 1) + 1.0);
    let (code, message) = refusal(
        &ctx,
        &factorized::Reference {
            mean_field: MeanField::Fock {
                alpha: &mol.core,
                beta: &skew,
            },
            ..good
        },
    );
    assert_eq!(code, "INVALID_INPUT");
    assert!(message.contains("beta Fock matrix"), "{message}");

    // A frozen core above the β occupation, as the dense form refuses it.
    let error = factorized::ccsd::run(
        &ctx,
        &good,
        CcsdSettings {
            frozen_core: Some(5),
            ..CcsdSettings::default()
        },
    )
    .expect_err("frozen core");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn freezing_every_occupied_orbital_of_one_spin_still_correlates_the_other() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = decompose(&ctx, &mol, 1e-12);
    let reference = factorised(&mol, &cholesky, 1e-12, MeanField::Factors);
    let settings = CcsdSettings {
        frozen_core: Some(4),
        ..tight()
    };
    // One α electron left and one virtual orbital of that spin.
    let here = factorized::ccsd::run(&ctx, &reference, settings).expect("factorised");
    let dense = uccsd::run(&ctx, &mol.reference(), settings).expect("dense");
    assert_eq!(here.ccsd.active_occupied, [1, 0]);
    assert!((here.ccsd.correlation - dense.correlation).abs() < 1e-10);
    let t = factorized::triples::run(&ctx, &reference, &here.ccsd).expect("(T)");
    assert_eq!(t.triples.correction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(t.triples.triples, [0; 4]);
}

/// ROHF orbitals: UCCSD is the dense ROHF-based UCCSD, and `(T)` refuses
/// them by name, pointing at the semicanonical entry point.
#[test]
fn rohf_orbitals_are_correlated_by_ccsd_and_refused_by_the_canonical_triples() {
    let ctx = Ctx::new();
    let mol = restricted_open(&ctx, &molecule(&HYDROXYL, 0, 2), "STO-3G");
    let cholesky = decompose(&ctx, &mol, 1e-12);
    let reference = factorised(&mol, &cholesky, 1e-12, MeanField::Factors);
    let here = factorized::ccsd::run(&ctx, &reference, tight()).expect("factorised");
    let dense = uccsd::run(&ctx, &mol.reference(), tight()).expect("dense");
    assert!((here.ccsd.correlation - dense.correlation).abs() < 1e-9);
    assert!(!here.ccsd.canonical && here.ccsd.brillouin_violation > 1e-3);
    assert!(here.ccsd.mp2_correlation.is_none());
    let error = factorized::triples::run(&ctx, &reference, &here.ccsd).expect_err("ROHF");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("not canonical unrestricted Hartree-Fock"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("semicanonical")));
}

#[test]
fn triples_refuse_amplitudes_that_belong_to_another_calculation() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = decompose(&ctx, &mol, THRESHOLD);
    let reference = factorised(&mol, &cholesky, THRESHOLD, canonical(&mol));
    let result = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");

    // The largest amplitude, so that its integral is not one that vanishes.
    let mut tampered = result.ccsd.clone();
    let largest = (0..tampered.t2_opposite_spin.len())
        .max_by(|x, y| {
            tampered.t2_opposite_spin[*x]
                .abs()
                .total_cmp(&tampered.t2_opposite_spin[*y].abs())
        })
        .expect("an amplitude");
    tampered.t2_opposite_spin[largest] += 1e-3;
    let error = factorized::triples::run(&ctx, &reference, &tampered).expect_err("tampered");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("these factors"));

    let mut truncated = result.ccsd.clone();
    truncated.t1[0].pop();
    assert_eq!(
        factorized::triples::run(&ctx, &reference, &truncated)
            .expect_err("truncated")
            .code(),
        "INVALID_INPUT"
    );

    // Amplitudes of the exact Hamiltonian do not belong to coarse factors.
    let coarse = decompose(&ctx, &mol, 1e-3);
    let other = factorised(&mol, &coarse, 1e-3, canonical(&mol));
    assert_eq!(
        factorized::triples::run(&ctx, &other, &result.ccsd)
            .expect_err("other factors")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// The budget carries the factorisation term beside the method and
/// convergence terms, once in each result.
#[test]
fn the_budget_carries_the_factorisation_term() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = decompose(&ctx, &mol, 1e-4);
    let reference = factorised(&mol, &cholesky, 1e-4, canonical(&mol));
    let result = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
    let t = factorized::triples::run(&ctx, &reference, &result.ccsd).expect("(T)");
    for budget in [&result.ccsd.budget, &t.triples.budget] {
        let kinds: Vec<TermKind> = budget.terms.iter().map(|term| term.kind).collect();
        assert_eq!(
            kinds,
            [TermKind::Method, TermKind::Numeric, TermKind::Factorization]
        );
    }
    let residual = cholesky
        .remaining_diagonal
        .iter()
        .fold(0.0_f64, |m, d| m.max(*d));
    // The scale: the residual times the mean correlated occupation, 4.5.
    assert!((result.factorization.error_estimate - 4.5 * residual).abs() < 1e-18);
    assert!(t.factorization.error_estimate > result.factorization.error_estimate);
    // The error observed against the dense method lies below both bounds
    // that are bounds, at the amplitudes returned.
    let dense = uccsd::run(&ctx, &mol.reference(), tight()).expect("dense");
    let error = (result.ccsd.correlation - dense.correlation).abs();
    println!(
        "OH/STO-3G at 1e-4: {} vectors, residual {residual:.2e}, error {error:.2e}, estimate \
         {:.2e}, fixed-amplitude bound {:.2e}",
        cholesky.rank,
        result.factorization.error_estimate,
        result.factorization.fixed_amplitude_bound.expect("bound")
    );
    assert!(error < result.factorization.fixed_amplitude_bound.expect("bound"));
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
    let free = Ctx::new();
    let mol = small(&free);
    let cholesky = decompose(&free, &mol, THRESHOLD);
    let reference = factorised(&mol, &cholesky, THRESHOLD, canonical(&mol));
    let result = factorized::ccsd::run(&free, &reference, tight()).expect("ccsd");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    for error in [
        factorized::ccsd::run(&cancelled, &reference, tight()).expect_err("cancelled"),
        factorized::triples::run(&cancelled, &reference, &result.ccsd).expect_err("cancelled"),
    ] {
        assert!(matches!(&error, QError::Cancelled { stage }
            if stage.contains("corr/uccsd") && stage.contains("factorized")));
    }

    let base = Ctx::new();
    let sink = Arc::new(CancelAt {
        ctx: base.clone(),
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let ctx = base.with_progress(sink.clone());
    let error = factorized::ccsd::run(&ctx, &reference, tight()).expect_err("cancelled mid-run");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(*sink.seen.lock().expect("lock"), [0, 1, 2]);
    assert_eq!(ctx.memory().used(), 0);
}

/// Exchanging which spin is called α changes nothing but the order of the
/// spin cases.
#[test]
fn the_energy_does_not_depend_on_which_spin_is_called_alpha() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = decompose(&ctx, &mol, 1e-6);
    let reference = factorised(&mol, &cholesky, 1e-6, canonical(&mol));
    let flipped = factorized::Reference {
        mean_field: MeanField::Canonical {
            orbital_energies: [&mol.orbital_energies[1], &mol.orbital_energies[0]],
        },
        alpha: reference.beta,
        beta: reference.alpha,
        ..reference
    };
    let one = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
    let one_t = factorized::triples::run(&ctx, &reference, &one.ccsd).expect("(T)");
    let two = factorized::ccsd::run(&ctx, &flipped, tight()).expect("flipped ccsd");
    let two_t = factorized::triples::run(&ctx, &flipped, &two.ccsd).expect("flipped (T)");
    assert!((one.ccsd.correlation - two.ccsd.correlation).abs() < 1e-11);
    assert!((one_t.triples.correction - two_t.triples.correction).abs() < 1e-12);
    for case in 0..4 {
        let (a, b) = (
            one_t.triples.by_spin_case[case],
            two_t.triples.by_spin_case[3 - case],
        );
        assert!((a - b).abs() < 1e-12);
        assert_eq!(one_t.triples.triples[case], two_t.triples.triples[3 - case]);
    }
    assert!(one_t.triples.correction < -1e-7);
}

#[test]
fn energies_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = unrestricted(&ctx, &molecule(&HYDROXYL, 0, 2), "6-31G", false);
    let cholesky = decompose(&ctx, &mol, 1e-6);
    let reference = factorised(&mol, &cholesky, 1e-6, canonical(&mol));
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
                let t = factorized::triples::run(&ctx, &reference, &result.ccsd).expect("(T)");
                (result, t)
            })
    };
    let (one, one_t) = on(1);
    assert!(one_t.triples.correction < -5e-5);
    assert_eq!(one_t.triples.triples.iter().sum::<usize>(), 84);
    for threads in [2, 8] {
        let (many, many_t) = on(threads);
        assert_eq!(
            many.ccsd.correlation.to_bits(),
            one.ccsd.correlation.to_bits()
        );
        assert_eq!(
            many.ccsd.reference_energy.to_bits(),
            one.ccsd.reference_energy.to_bits()
        );
        assert_eq!(many.ccsd.iterations, one.ccsd.iterations);
        assert_eq!(
            many.ccsd.residual_norm.to_bits(),
            one.ccsd.residual_norm.to_bits()
        );
        for (a, b) in [
            (&many.ccsd.t1[0], &one.ccsd.t1[0]),
            (&many.ccsd.t1[1], &one.ccsd.t1[1]),
            (&many.ccsd.t2_same_spin[0], &one.ccsd.t2_same_spin[0]),
            (&many.ccsd.t2_same_spin[1], &one.ccsd.t2_same_spin[1]),
            (&many.ccsd.t2_opposite_spin, &one.ccsd.t2_opposite_spin),
        ] {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        assert_eq!(
            many_t.triples.correction.to_bits(),
            one_t.triples.correction.to_bits(),
            "{threads} threads"
        );
        for (a, b) in many_t
            .triples
            .by_spin_case
            .iter()
            .zip(one_t.triples.by_spin_case)
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(many.factorization, one.factorization);
        assert_eq!(many_t.factorization, one_t.factorization);
    }
}
