//! What the factorised coupled-cluster entry points promise besides an
//! energy: that neither the `nbf⁴` array nor the `v⁴` block is allocated,
//! what they refuse and how, and that the answer does not depend on the
//! thread count.

mod factorized_support;

use std::sync::Arc;

use factorized_support::{Molecular, molecular, molecule, tight, water};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_common::schema::error_term::{Budget, TermKind};
use qemicore_corr::cc::factorized::{
    self, Dimensions, Factors, MAX_WORKSPACE_BYTES, MeanField, Origin,
};
use qemicore_corr::cc::{self, CcsdResult, CcsdSettings, ccsd, triples};
use qemicore_ints::cholesky::Cholesky;
use qemicore_ints::df;
use qemicore_tensor::dense::Matrix;

/// Cholesky threshold for tests that are about something else.
const THRESHOLD: f64 = 1e-8;

fn small(ctx: &Ctx) -> Molecular {
    molecular(ctx, &molecule(&water(0.0), 0), "STO-3G")
}

fn dimensions(mol: &Molecular, frozen: usize, vectors: usize) -> Dimensions {
    Dimensions {
        basis_functions: mol.nbf(),
        orbitals: mol.nmo(),
        active_occupied: mol.occupied - frozen,
        virtuals: mol.nmo() - mol.occupied,
        vectors,
    }
}

/// Beryllium in cc-pVTZ: two occupied orbitals beside twenty-eight virtual
/// ones, so the `v⁴` block (4.9 MB) and the `nbf⁴` array (6.5 MB) are each
/// larger than everything the factorised methods need together.
///
/// The fit, CCSD and `(T)` all run under a memory limit one byte below the
/// smaller of the two arrays. Every allocation of a mebibyte or more is
/// admitted against that limit, so success is the proof that neither array
/// was allocated; the dense method is refused under the same limit.
#[test]
fn neither_the_ao_array_nor_the_v4_block_is_allocated() {
    const AUXILIARY: &str = "cc-pVTZ-RIFIT";
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&[("Be", [0.0; 3])], 0), "cc-pVTZ");
    let (nbf, o, v) = (mol.nbf(), mol.occupied, mol.nmo() - mol.occupied);
    assert_eq!((nbf, o, v), (30, 2, 28));
    let ao_array = 8 * (nbf as u64).pow(4);
    let v4_block = 8 * (v as u64).pow(4);
    let limit = ao_array.min(v4_block) - 1;

    // Two threads: the (T) workspace is per thread.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("pool");
    pool.install(|| {
        let ctx = Ctx::new().with_memory_limit(limit);
        let auxiliary = BasisSet::build(AUXILIARY, &mol.molecule).expect("auxiliary basis");
        let fitted = df::fit(&ctx, &mol.basis, &auxiliary).expect("fit under the limit");
        let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(AUXILIARY)));
        let settings = tight();

        let sizes = dimensions(&mol, 0, fitted.naux);
        let need = factorized::ccsd::workspace_bytes(sizes, settings.diis_space, 2).expect("count");
        let need_t = factorized::triples::workspace_bytes(sizes, 2).expect("count");
        let dense_need = ccsd::workspace_bytes(o, v, settings.diis_space).expect("count");
        let dense_need_t = triples::workspace_bytes(o, v, 2).expect("count");
        println!(
            "Be/cc-pVTZ over {AUXILIARY} ({} vectors): nbf^4 {ao_array} B, v^4 {v4_block} B, \
             limit {limit} B; admitted CCSD {need} B (dense {dense_need} B), (T) {need_t} B \
             (dense {dense_need_t} B)",
            fitted.naux
        );
        assert!(need <= limit && need_t <= limit);
        assert!(dense_need > limit && dense_need_t > limit);

        let here = factorized::ccsd::run(&ctx, &reference, settings).expect("ccsd under the limit");
        let here_t =
            factorized::triples::run(&ctx, &reference, &here.ccsd).expect("(T) under the limit");
        assert_eq!(ctx.memory().used(), 0);

        // The dense methods need the arrays, and say so.
        let error = ccsd::run(&ctx, &mol.dense(), settings).expect_err("dense under the limit");
        assert!(
            matches!(error, QError::MemoryExceeded { requested_bytes, .. }
            if requested_bytes == dense_need)
        );
        // With room they give the answer the factorised ones approximate.
        let dense = ccsd::run(&free, &mol.dense(), settings).expect("dense ccsd");
        let dense_t = triples::run(&free, &mol.dense(), &dense).expect("dense (T)");
        assert_eq!(
            triples::run(&ctx, &mol.dense(), &dense)
                .expect_err("dense (T) under the limit")
                .code(),
            "MEM_EXCEEDED"
        );
        println!(
            "  CCSD {:.9} (dense {:.9}), (T) {:.3e} (dense {:.3e})",
            here.ccsd.correlation, dense.correlation, here_t.triples.correction, dense_t.correction
        );
        assert!(dense_t.correction < -1e-5);
        assert!(
            (here.ccsd.correlation - dense.correlation).abs() < here.factorization.error_estimate
        );
        assert!((here_t.triples.correction - dense_t.correction).abs() < 1e-5);
    });
}

/// What `factorized::ccsd::workspace_bytes` charged while the `(ia|bc)`
/// block was stored (until 2026-10-15), written out from that version's
/// documented formula, in doubles: kept `o⁴ + o³v + 2o²v² + o·v³ + N·v²`;
/// while preparing `N·nmo² + N·(o² + o·v + v²) + t·nbf·nmo`; per residual
/// `18 o²v² + 3 o·v³ + 5 o³v + 3 o⁴ + t·v²`, plus the DIIS history
/// `2 (diis_space + 1)(o·v + o²v²)`; the kept part plus the larger of the
/// other two, rounded up to a mebibyte.
fn former_ccsd_workspace_bytes(sizes: Dimensions, diis_space: usize, threads: usize) -> u64 {
    let (o, v, n) = (
        sizes.active_occupied as u64,
        sizes.virtuals as u64,
        sizes.vectors as u64,
    );
    let (nbf, nmo, t, d) = (
        sizes.basis_functions as u64,
        sizes.orbitals as u64,
        threads as u64,
        diis_space as u64,
    );
    let (o2, v2) = (o * o, v * v);
    let kept = o2 * o2 + o2 * o * v + 2 * o2 * v2 + o * v * v2 + n * v2;
    let preparing = n * nmo * nmo + n * (o2 + o * v + v2) + t * nbf * nmo;
    let residual = 18 * o2 * v2 + 3 * o * v * v2 + 5 * o2 * o * v + 3 * o2 * o2 + t * v2;
    let diis = 2 * (d + 1) * (o * v + o2 * v2);
    let bytes = 8 * (kept + preparing.max(residual + diis));
    bytes.div_ceil(1 << 20) * (1 << 20)
}

/// Beryllium in cc-pVTZ over cc-pVTZ-RIFIT, two threads: with the `(ia|bc)`
/// block stored, its copies in the residual made CCSD's workspace 3 MiB;
/// with the block's terms contracted from the factors it is 2 MiB. Under a
/// limit of the present count — which the former one exceeds, so this run
/// was refused before — CCSD runs, and gives the energy the stored-block
/// version printed for this molecule, `-0.050704737` Eh to the nine digits
/// it printed. One byte less is refused.
#[test]
fn ccsd_runs_under_a_limit_the_stored_three_virtual_block_was_refused_by() {
    const AUXILIARY: &str = "cc-pVTZ-RIFIT";
    let free = Ctx::new();
    let mol = molecular(&free, &molecule(&[("Be", [0.0; 3])], 0), "cc-pVTZ");
    let fitted = mol.fitted(&free, AUXILIARY);
    let settings = tight();
    let threads = 2;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let sizes = dimensions(&mol, 0, fitted.naux);
        let need =
            factorized::ccsd::workspace_bytes(sizes, settings.diis_space, threads).expect("count");
        let former = former_ccsd_workspace_bytes(sizes, settings.diis_space, threads);
        let (o, v) = (sizes.active_occupied as u64, sizes.virtuals as u64);
        println!(
            "Be/cc-pVTZ over {AUXILIARY} ({} vectors), o {o} v {v}: CCSD admitted {need} B; \
             with the o v^3 block stored {former} B (the block alone {} B)",
            fitted.naux,
            8 * o * v.pow(3)
        );
        assert_eq!((need, former), (2 << 20, 3 << 20));

        let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(AUXILIARY)));
        let ctx = Ctx::new().with_memory_limit(need);
        assert!(former > need);
        let here = factorized::ccsd::run(&ctx, &reference, settings).expect("under the limit");
        assert_eq!(ctx.memory().used(), 0);
        println!("  CCSD {:.12} Eh", here.ccsd.correlation);
        assert!((here.ccsd.correlation - -0.050_704_737).abs() < 1e-9);

        let short = Ctx::new().with_memory_limit(need - 1);
        assert!(matches!(
            factorized::ccsd::run(&short, &reference, settings).expect_err("one byte short"),
            QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == need
        ));
    });
}

#[test]
fn the_memory_budget_admits_the_stated_workspace_and_nothing_less() {
    let mol = small(&Ctx::new());
    let cholesky = mol.cholesky(&Ctx::new(), THRESHOLD);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, THRESHOLD));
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
///
/// CCSD holds nothing with three virtual indices, so one occupied orbital
/// beside six hundred virtual ones fits its ceiling; sixty occupied ones do
/// not, through the `o²v²` arrays. `(T)` builds its slabs per thread and is
/// refused at one.
#[test]
fn a_problem_above_the_workspace_ceiling_is_refused_by_size_alone() {
    let ctx = Ctx::new();
    let n = 601;
    let (zeros, identity) = (Matrix::zeros(n, n), Matrix::identity(n));
    let (vector, diagonal) = (vec![0.0; n * n], vec![0.0; n * n]);
    let reference = |occupied: usize| factorized::Reference {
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
        coefficients: &identity,
        alpha: occupied,
        beta: occupied,
    };
    let sizes = |occupied: usize| Dimensions {
        basis_functions: n,
        orbitals: n,
        active_occupied: occupied,
        virtuals: n - occupied,
        vectors: 1,
    };
    let settings = CcsdSettings::default();
    let threads = rayon::current_num_threads();
    let ccsd_need = |occupied: usize| {
        factorized::ccsd::workspace_bytes(sizes(occupied), settings.diis_space, threads)
            .expect("count")
    };
    assert!(ccsd_need(1) < MAX_WORKSPACE_BYTES);
    let need = ccsd_need(60);
    assert!(need > MAX_WORKSPACE_BYTES);
    let error = factorized::ccsd::run(&ctx, &reference(60), settings).expect_err("too large");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("factorised CCSD over 601 correlated orbitals (60 occupied"));
    assert!(what.contains(&format!("{need} bytes")) && what.contains("ceiling is 4294967296"));
    assert!(
        hint.as_deref()
            .is_some_and(|h| h.contains("pair-natural-orbital"))
    );
    let (sizes, reference) = (sizes(1), reference(1));

    // (T) is refused on its own count, which is per thread.
    let amplitudes = CcsdResult {
        correlation: 0.0,
        reference_energy: 0.0,
        mp2_correlation: None,
        t1_diagnostic: 0.0,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        t1: vec![0.0; n - 1],
        t2: vec![0.0; (n - 1) * (n - 1)],
        active_occupied: 1,
        virtuals: n - 1,
        frozen_core: 0,
        iterations: 0,
        residual_norm: 0.0,
        history: Vec::new(),
        brillouin_violation: 0.0,
        off_diagonal_fock: 0.0,
        canonical: true,
        budget: Budget::new(),
    };
    assert!(factorized::triples::workspace_bytes(sizes, 1).expect("count") > MAX_WORKSPACE_BYTES);
    let error = factorized::triples::run(&ctx, &reference, &amplitudes).expect_err("too large");
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("factorised (T)")));
    assert_eq!(ctx.memory().used(), 0);

    // The dense form refuses the same orbital count at its own, lower one.
    assert!(n > cc::MAX_ACTIVE_ORBITALS);
}

#[test]
fn an_open_shell_reference_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let closed = mol.factorised(Factors::from_cholesky(&cholesky, THRESHOLD));
    let open = factorized::Reference {
        beta: mol.occupied - 1,
        ..closed
    };
    let error = factorized::ccsd::run(&ctx, &open, CcsdSettings::default()).expect_err("open");
    let QError::Unsupported { what, hint } = &error else {
        panic!("expected UNSUPPORTED, got {error:?}");
    };
    assert!(what.contains("open-shell") && what.contains("5 alpha and 4 beta"));
    assert!(hint.as_deref().is_some_and(|h| h.contains("closed-shell")));
    let result = factorized::ccsd::run(&ctx, &closed, CcsdSettings::default()).expect("ccsd");
    assert_eq!(
        factorized::triples::run(&ctx, &open, &result.ccsd)
            .expect_err("open")
            .code(),
        "UNSUPPORTED"
    );
}

/// The refusal a set of factors earns, as `(code, field or what)`.
fn refusal(ctx: &Ctx, reference: &factorized::Reference<'_>) -> (String, String) {
    match factorized::ccsd::run(ctx, reference, CcsdSettings::default()) {
        Err(QError::InvalidInput { field, message }) => {
            ("INVALID_INPUT".into(), format!("{field}: {message}"))
        }
        Err(QError::Unsupported { what, .. }) => ("UNSUPPORTED".into(), what),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn factors_that_do_not_describe_the_reference_are_refused() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let good = Factors::from_cholesky(&cholesky, THRESHOLD);
    let nbf = mol.nbf();
    let expect = |factors: Factors<'_>, code: &str, text: &str| {
        let (got, said) = refusal(&ctx, &mol.factorised(factors));
        assert_eq!(got, code, "{said}");
        assert!(said.contains(text), "{said:?} does not mention {text:?}");
    };

    // Mismatched: another basis size, an array of the wrong length, none.
    expect(
        Factors {
            nbf: nbf + 1,
            ..good
        },
        "INVALID_INPUT",
        "8 basis functions and the orbitals over 7",
    );
    expect(
        Factors {
            data: &good.data[1..],
            ..good
        },
        "INVALID_INPUT",
        "vectors x nbf^2 elements",
    );
    expect(
        Factors {
            vectors: 0,
            data: &[],
            ..good
        },
        "INVALID_INPUT",
        "at least one vector",
    );

    // Corrupt: a vector that is not symmetric, or not finite.
    let mut skewed = cholesky.vectors.clone();
    skewed[nbf * nbf + 1] += 1e-6;
    expect(
        Factors {
            data: &skewed,
            ..good
        },
        "INVALID_INPUT",
        "vector 1 is not symmetric",
    );
    let mut poisoned = cholesky.vectors.clone();
    poisoned[2 * nbf * nbf] = f64::INFINITY;
    expect(
        Factors {
            data: &poisoned,
            ..good
        },
        "INVALID_INPUT",
        "vector 2 has a non-finite element",
    );

    // Linearly dependent by count: a correlation-fitting set fitted for a
    // double-zeta basis offers 84 functions for the 28 products of a
    // minimal one.
    let fitted = mol.fitted(&ctx, "cc-pVDZ-RIFIT");
    assert_eq!((fitted.naux, nbf * (nbf + 1) / 2), (84, 28));
    let dependent = Factors::from_fitted(&fitted, mol.fitting("cc-pVDZ-RIFIT"));
    expect(
        dependent,
        "UNSUPPORTED",
        "linearly dependent factors: 84 vectors",
    );
    // (T) reads the same reference and refuses it the same way.
    let result = factorized::ccsd::run(&ctx, &mol.factorised(good), tight()).expect("ccsd");
    assert_eq!(
        factorized::triples::run(&ctx, &mol.factorised(dependent), &result.ccsd)
            .expect_err("dependent")
            .code(),
        "UNSUPPORTED"
    );

    // A fit that does not say what it is.
    let fit = |auxiliary: &'static str, offered: usize, n_atoms: usize| Factors {
        origin: Origin::DensityFitting {
            auxiliary,
            offered,
            n_atoms,
        },
        ..good
    };
    for unnamed in [
        fit("", 28, 3),
        fit("some-RIFIT", 28, 0),
        fit("some-RIFIT", 3, 3),
    ] {
        expect(unnamed, "INVALID_INPUT", "a fit names its auxiliary basis");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_cholesky_threshold_out_of_range_or_not_reached_is_refused() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, 1e-4);
    let field = |factors: Factors<'_>| match factorized::ccsd::run(
        &ctx,
        &mol.factorised(factors),
        CcsdSettings::default(),
    ) {
        Err(QError::InvalidInput { field, message }) => (field, message),
        other => panic!("expected INVALID_INPUT, got {other:?}"),
    };
    for threshold in [0.0, -1e-6, f64::NAN, f64::INFINITY, 2e-2] {
        let (name, message) = field(Factors::from_cholesky(&cholesky, threshold));
        assert_eq!(name, "corr.factors.threshold", "{threshold:e}");
        assert!(message.contains("at most 1e-2"), "{message}");
    }
    // Vectors made at 1e-4 presented as vectors made at 1e-8.
    assert!(cholesky.residual > 1e-8);
    let (name, message) = field(Factors::from_cholesky(&cholesky, 1e-8));
    assert_eq!(name, "corr.factors.threshold");
    assert!(message.contains("did not reach it"), "{message}");

    // A remaining diagonal that is not one.
    let stated = |remaining: &[f64]| {
        field(Factors {
            origin: Origin::Cholesky {
                threshold: 1e-4,
                remaining_diagonal: remaining,
            },
            ..Factors::from_cholesky(&cholesky, 1e-4)
        })
    };
    assert!(
        stated(&cholesky.remaining_diagonal[1..])
            .1
            .contains("not nbf^2")
    );
    let mut negative = cholesky.remaining_diagonal.clone();
    negative[3] = -1e-9;
    assert!(stated(&negative).1.contains("non-negative self-repulsion"));

    // The largest threshold accepted is accepted.
    let coarse = mol.cholesky(&ctx, factorized::MAX_CHOLESKY_THRESHOLD);
    factorized::ccsd::run(
        &ctx,
        &mol.factorised(Factors::from_cholesky(
            &coarse,
            factorized::MAX_CHOLESKY_THRESHOLD,
        )),
        CcsdSettings::default(),
    )
    .expect("at the ceiling of the range");
}

#[test]
fn a_malformed_reference_is_refused_before_any_work() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let good = mol.canonical(Factors::from_cholesky(&cholesky, THRESHOLD));
    let code = |reference: &factorized::Reference<'_>, settings: CcsdSettings| {
        factorized::ccsd::run(&ctx, reference, settings)
            .expect_err("refused")
            .code()
    };
    let default = CcsdSettings::default();

    // Orbital energies that do not belong to the orbitals.
    let short = &mol.orbital_energies[1..];
    let mut poisoned = mol.orbital_energies.clone();
    poisoned[0] = f64::NAN;
    for energies in [short, &poisoned[..]] {
        let reference = factorized::Reference {
            mean_field: MeanField::Canonical {
                orbital_energies: energies,
            },
            ..good
        };
        assert_eq!(code(&reference, default), "INVALID_INPUT");
    }
    // A virtual orbital asserted below an occupied one.
    let mut inverted = mol.orbital_energies.clone();
    inverted.swap(mol.occupied - 1, mol.occupied);
    let reference = factorized::Reference {
        mean_field: MeanField::Canonical {
            orbital_energies: &inverted,
        },
        ..good
    };
    assert_eq!(code(&reference, default), "NUMERIC");

    // Orbitals that are not orthonormal in the overlap.
    let mut scaled = mol.coefficients.clone();
    for row in 0..scaled.rows() {
        scaled.set(row, 0, 1.001 * scaled.get(row, 0));
    }
    let reference = factorized::Reference {
        coefficients: &scaled,
        ..good
    };
    let error = factorized::ccsd::run(&ctx, &reference, default).expect_err("not orthonormal");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("not orthonormal")));

    // What the dense module refuses about sizes and settings, refused here.
    assert_eq!(
        code(
            &good,
            CcsdSettings {
                frozen_core: Some(mol.occupied + 1),
                ..default
            }
        ),
        "INVALID_INPUT"
    );
    assert_eq!(
        code(
            &good,
            CcsdSettings {
                max_iterations: 0,
                ..default
            }
        ),
        "INVALID_INPUT"
    );
    let asymmetric = {
        let mut h = mol.core.clone();
        h.set(0, 1, h.get(0, 1) + 1e-3);
        h
    };
    let reference = factorized::Reference {
        core_hamiltonian: &asymmetric,
        ..good
    };
    assert_eq!(code(&reference, default), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn amplitudes_that_do_not_converge_are_an_error_carrying_the_history() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, THRESHOLD));
    let settings = CcsdSettings {
        max_iterations: 3,
        ..tight()
    };
    let error = factorized::ccsd::run(&ctx, &reference, settings).expect_err("three iterations");
    let QError::Numeric { operation, message } = &error else {
        panic!("expected NUMERIC, got {error:?}");
    };
    assert_eq!(operation, "ccsd");
    assert!(message.contains("did not converge in 3 iterations"));
    assert!(message.contains("corr/ccsd/factorized"));
    assert_eq!(message.matches('[').count(), 4);
    for iteration in 0..4 {
        assert!(message.contains(&format!(" [{iteration} -0.")), "{message}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn freezing_every_occupied_orbital_correlates_nothing() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let reference = mol.factorised(Factors::from_cholesky(&cholesky, THRESHOLD));
    let settings = CcsdSettings {
        frozen_core: Some(mol.occupied),
        ..CcsdSettings::default()
    };
    let result = factorized::ccsd::run(&ctx, &reference, settings).expect("nothing to correlate");
    assert_eq!(result.ccsd.correlation.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        (result.ccsd.active_occupied, result.ccsd.iterations),
        (0, 0)
    );
    assert!(result.ccsd.budget.terms.is_empty());
    assert!((result.ccsd.reference_energy - mol.scf_electronic).abs() < 1e-7);
    let t = factorized::triples::run(&ctx, &reference, &result.ccsd).expect("no triples");
    assert_eq!(t.triples.correction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(t.triples.triples, 0);
    assert!(
        t.triples
            .budget
            .terms
            .iter()
            .all(|term| term.kind != TermKind::Factorization)
    );
}

#[test]
fn triples_refuse_amplitudes_that_belong_to_another_calculation() {
    let ctx = Ctx::new();
    let mol = small(&ctx);
    let cholesky = mol.cholesky(&ctx, THRESHOLD);
    let reference = mol.canonical(Factors::from_cholesky(&cholesky, THRESHOLD));
    let result = factorized::ccsd::run(&ctx, &reference, tight())
        .expect("ccsd")
        .ccsd;

    // Amplitudes converged with other factors: the energy they give with
    // these is not the one recorded with them.
    let coarse = mol.cholesky(&ctx, 1e-3);
    assert!(coarse.rank < cholesky.rank);
    let other = mol.canonical(Factors::from_cholesky(&coarse, 1e-3));
    let error = factorized::triples::run(&ctx, &other, &result).expect_err("other factors");
    assert!(matches!(&error, QError::InvalidInput { message, .. }
        if message.contains("belong to another calculation")));

    let mut short = result.clone();
    short.t1.pop();
    let mut poisoned = result.clone();
    poisoned.t1[0] = f64::NAN;
    let mut refrozen = result;
    refrozen.frozen_core = 1;
    for wrong in [short, poisoned, refrozen] {
        assert_eq!(
            factorized::triples::run(&ctx, &reference, &wrong)
                .expect_err("wrong amplitudes")
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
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
    let cholesky: Cholesky = mol.cholesky(&free, THRESHOLD);
    let reference = mol.canonical(Factors::from_cholesky(&cholesky, THRESHOLD));
    let result = factorized::ccsd::run(&free, &reference, tight()).expect("ccsd");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    for error in [
        factorized::ccsd::run(&cancelled, &reference, tight()).expect_err("cancelled"),
        factorized::triples::run(&cancelled, &reference, &result.ccsd).expect_err("cancelled"),
    ] {
        assert!(matches!(&error, QError::Cancelled { stage }
            if stage.contains("corr/ccsd") && stage.contains("factorized")));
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

#[test]
fn energies_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cholesky = mol.cholesky(&ctx, 1e-6);
    let reference = mol.canonical(Factors::from_cholesky(&cholesky, 1e-6));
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
    assert!(one_t.triples.correction < -5e-5 && one_t.triples.triples == 30);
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
        for (a, b) in [(&many.ccsd.t1, &one.ccsd.t1), (&many.ccsd.t2, &one.ccsd.t2)] {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        assert_eq!(
            many_t.triples.correction.to_bits(),
            one_t.triples.correction.to_bits(),
            "{threads} threads"
        );
        assert_eq!(many.factorization, one.factorization);
        assert_eq!(many_t.factorization, one_t.factorization);
    }
}
