//! Coupled cluster in frozen natural orbitals against the canonical methods
//! of this crate: the limit, the error against the threshold with and
//! without the second-order correction, the three entry points against one
//! another, natural auxiliary functions, and the refusals.

mod factorized_support;
mod ucc_support;

use factorized_support::{Molecular, molecular, molecule, tight, water};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_corr::cc::factorized::{self, Dimensions, Factors};
use qemicore_corr::cc::frozen_natural::{
    self as fno, ERROR_FRACTION, FnoSettings, NAF_ERROR_PER_OCCUPIED,
};
use qemicore_corr::cc::unrestricted::{self, ccsd as uccsd, triples as utriples};
use qemicore_corr::cc::{CcsdSettings, ccsd, triples};

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

/// A threshold below every virtual occupation of the test molecules: the
/// kept space is the whole virtual space, rotated and rotated back.
const KEEP_ALL: f64 = 1e-14;

fn ammonia() -> [(&'static str, [f64; 3]); 4] {
    [
        ("N", [0.0, 0.0, 0.2200]),
        ("H", [0.0, 1.7700, -0.5100]),
        ("H", [1.5330, -0.8850, -0.5100]),
        ("H", [-1.5330, -0.8850, -0.5100]),
    ]
}

fn hydrogen_fluoride() -> [(&'static str, [f64; 3]); 2] {
    [("F", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.7328])]
}

fn settings(threshold: f64) -> FnoSettings {
    FnoSettings {
        threshold,
        auxiliary_threshold: None,
        triples: true,
    }
}

fn frozen(count: usize) -> CcsdSettings {
    CcsdSettings {
        frozen_core: Some(count),
        ..tight()
    }
}

fn pooled<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(work)
}

/// Canonical CCSD(T) correlation and its MP2.
fn canonical(ctx: &Ctx, mol: &Molecular, settings: CcsdSettings) -> (f64, f64, f64) {
    let singles_doubles = ccsd::run(ctx, &mol.dense(), settings).expect("ccsd");
    let perturbative = triples::run(ctx, &mol.dense(), &singles_doubles).expect("(T)");
    (
        singles_doubles.correlation,
        perturbative.correlation,
        singles_doubles.mp2_correlation.expect("canonical"),
    )
}

/// With every virtual kept the calculation is the canonical one in rotated
/// virtuals. Not to the bit: the naturals are diagonalised, the Fock
/// operator is diagonalised again among them, and the integrals are
/// transformed with the product of the two rotations, so the kept orbitals
/// are the canonical ones to rounding and the amplitudes converge to the
/// same solution within the iteration's tolerance.
#[test]
fn a_threshold_below_every_occupation_recovers_the_canonical_energy() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    for frozen_core in [None, Some(1)] {
        let cc = CcsdSettings {
            frozen_core,
            ..tight()
        };
        let (ccsd_reference, ccsd_t_reference, mp2) = canonical(&ctx, &mol, cc);

        let dense = fno::run(
            &ctx,
            &mol.dense(),
            &mol.orbital_energies,
            cc,
            settings(KEEP_ALL),
        )
        .expect("dense");
        let cholesky = mol.cholesky(&ctx, EXACT);
        let factors = Factors::from_cholesky(&cholesky, EXACT);
        let factorised = fno::run_factorized(&ctx, &mol.canonical(factors), cc, settings(KEEP_ALL))
            .expect("factorised");
        let open = unrestricted::Reference::from_restricted(&mol.dense());
        let unrestricted = fno::run_unrestricted(
            &ctx,
            &open,
            [&mol.orbital_energies, &mol.orbital_energies],
            cc,
            settings(KEEP_ALL),
        )
        .expect("unrestricted");

        let rows = [
            (
                "dense",
                dense.ccsd.correlation,
                dense.correlation,
                dense.truncation,
            ),
            (
                "factorised",
                factorised.ccsd.ccsd.correlation,
                factorised.correlation,
                factorised.truncation,
            ),
            (
                "unrestricted",
                unrestricted.ccsd.correlation,
                unrestricted.correlation,
                unrestricted.truncation,
            ),
        ];
        for (name, singles_doubles, total, truncation) in rows {
            println!(
                "{name} fc {frozen_core:?}: dE(CCSD) {:+.2e}  dE(CCSD(T)) {:+.2e}  dMP2(full) \
                 {:+.2e}  correction {:+.2e}  kept {:?}/{:?}",
                singles_doubles - ccsd_reference,
                total - ccsd_t_reference,
                truncation.mp2_full - mp2,
                truncation.correction,
                truncation.kept,
                truncation.virtuals,
            );
            assert_eq!(truncation.kept, truncation.virtuals, "{name}");
            assert!((singles_doubles - ccsd_reference).abs() < 1e-9, "{name}");
            assert!((total - ccsd_t_reference).abs() < 1e-9, "{name}");
            assert!((truncation.mp2_full - mp2).abs() < 1e-10, "{name}");
            assert!(truncation.correction.abs() < 1e-10, "{name}");
            assert!(truncation.discarded_occupation.abs() < 1e-12, "{name}");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// One row of the threshold table.
struct Row {
    kept: usize,
    uncorrected: f64,
    corrected: f64,
    correction: f64,
}

fn table(ctx: &Ctx, name: &str, mol: &Molecular, cc: CcsdSettings) -> Vec<Row> {
    let (_, reference, _) = canonical(ctx, mol, cc);
    println!("{name}: canonical CCSD(T) correlation {reference:.10}");
    [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
        .into_iter()
        .map(|threshold| {
            let result = fno::run(
                ctx,
                &mol.dense(),
                &mol.orbital_energies,
                cc,
                settings(threshold),
            )
            .expect("fno");
            let truncation = result.truncation;
            let row = Row {
                kept: truncation.kept[0],
                uncorrected: result.correlation - truncation.correction - reference,
                corrected: result.correlation - reference,
                correction: truncation.correction,
            };
            println!(
                "{name}  {threshold:.0e}  kept {:>2}/{:<2}  uncorrected {:+.3e}  corrected \
                 {:+.3e}  dMP2 {:+.3e}  |corrected|/|dMP2| {:.3}",
                row.kept,
                truncation.virtuals[0],
                row.uncorrected,
                row.corrected,
                row.correction,
                if row.correction == 0.0 {
                    0.0
                } else {
                    (row.corrected / row.correction).abs()
                },
            );
            // The budget term is the stated share of the correction, labelled
            // a heuristic, and on these molecules it covers the error left.
            let term = truncation.error_term();
            assert_eq!(term.basis, ConfidenceBasis::Heuristic);
            assert!((term.plus - ERROR_FRACTION * row.correction.abs()).abs() < 1e-15);
            assert!(
                row.corrected.abs() <= term.plus + 1e-9,
                "{name} {threshold:e}"
            );
            row
        })
        .collect()
}

/// The error against the canonical CCSD(T) energy falls as the threshold is
/// tightened — without the second-order correction on every molecule here,
/// and with it on every one but hydrogen fluoride in 6-31G, where three of
/// six virtuals kept happen to leave `1e-4` Eh after the correction and four
/// leave `1e-3`: the corrected error is a difference of two larger numbers
/// and is not monotone in general. The correction lowers the error at every
/// threshold of these molecules.
#[test]
fn the_error_falls_with_the_threshold_with_and_without_the_correction() {
    let ctx = Ctx::new();
    let cases: [(&str, Molecular, CcsdSettings); 5] = [
        (
            "water/cc-pVDZ fc",
            molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ"),
            frozen(1),
        ),
        (
            "ammonia/6-31G",
            molecular(&ctx, &molecule(&ammonia(), 0), "6-31G"),
            tight(),
        ),
        (
            "HF/cc-pVDZ fc",
            molecular(&ctx, &molecule(&hydrogen_fluoride(), 0), "cc-pVDZ"),
            frozen(1),
        ),
        // Unpolarised and all-electron: where the correction recovers least,
        // and where its remainder is not monotone.
        (
            "water/6-31G",
            molecular(&ctx, &molecule(&water(0.0), 0), "6-31G"),
            tight(),
        ),
        (
            "HF/6-31G",
            molecular(&ctx, &molecule(&hydrogen_fluoride(), 0), "6-31G"),
            tight(),
        ),
    ];
    for (name, mol, cc) in &cases {
        let rows = table(&ctx, name, mol, *cc);
        for pair in rows.windows(2) {
            assert!(pair[1].kept >= pair[0].kept, "{name}: kept count");
            assert!(
                pair[1].uncorrected.abs() <= pair[0].uncorrected.abs() + 1e-9,
                "{name}: uncorrected error"
            );
        }
        let corrected_falls = rows
            .windows(2)
            .all(|pair| pair[1].corrected.abs() <= pair[0].corrected.abs() + 1e-9);
        assert_eq!(
            corrected_falls,
            *name != "HF/6-31G",
            "{name}: corrected error"
        );
        for row in &rows {
            // Truncation removes correlation: the uncorrected energy lies
            // above the canonical one and the correction is negative.
            assert!(
                row.uncorrected >= -1e-9 && row.correction <= 1e-12,
                "{name}"
            );
            assert!(
                row.corrected.abs() <= row.uncorrected.abs() + 1e-9,
                "{name}"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The three entry points are one method: over factors that are the
/// integrals to rounding the factorised result is the dense one, and a
/// closed shell through the unrestricted entry point keeps what the
/// closed-shell one keeps and finds its energy.
#[test]
fn the_three_entry_points_agree_on_a_closed_shell() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ");
    let cc = frozen(1);
    let fno_settings = settings(1e-4);
    let dense =
        fno::run(&ctx, &mol.dense(), &mol.orbital_energies, cc, fno_settings).expect("dense");
    let cholesky = mol.cholesky(&ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    let factorised =
        fno::run_factorized(&ctx, &mol.canonical(factors), cc, fno_settings).expect("factorised");
    let open = unrestricted::Reference::from_restricted(&mol.dense());
    let unrestricted = fno::run_unrestricted(
        &ctx,
        &open,
        [&mol.orbital_energies, &mol.orbital_energies],
        cc,
        fno_settings,
    )
    .expect("unrestricted");
    println!(
        "water/cc-pVDZ fc at 1e-4: kept {:?} of {:?}; factorised − dense {:+.2e}, unrestricted \
         − dense {:+.2e}",
        dense.truncation.kept,
        dense.truncation.virtuals,
        factorised.correlation - dense.correlation,
        unrestricted.correlation - dense.correlation,
    );
    assert!(dense.truncation.kept[0] < dense.truncation.virtuals[0]);
    for other in [factorised.truncation, unrestricted.truncation] {
        assert_eq!(other.kept, dense.truncation.kept);
        assert_eq!(other.virtuals, dense.truncation.virtuals);
        assert!((other.mp2_full - dense.truncation.mp2_full).abs() < 1e-9);
        assert!((other.mp2_truncated - dense.truncation.mp2_truncated).abs() < 1e-9);
        assert!((other.discarded_occupation - dense.truncation.discarded_occupation).abs() < 1e-9);
    }
    assert!((factorised.correlation - dense.correlation).abs() < 1e-8);
    assert!((unrestricted.correlation - dense.correlation).abs() < 1e-8);
    let triples = |x: f64, y: f64| (x - y).abs() < 1e-8;
    let dense_t = dense.triples.as_ref().expect("(T)").correction;
    assert!(triples(
        factorised.triples.as_ref().expect("(T)").triples.correction,
        dense_t
    ));
    assert!(triples(
        unrestricted.triples.as_ref().expect("(T)").correction,
        dense_t
    ));

    // CCSD alone: no triples, the same truncation.
    let alone = fno::run(
        &ctx,
        &mol.dense(),
        &mol.orbital_energies,
        cc,
        FnoSettings {
            triples: false,
            ..fno_settings
        },
    )
    .expect("ccsd alone");
    assert!(alone.triples.is_none());
    assert_eq!(
        alone.correlation.to_bits(),
        (dense.ccsd.correlation + dense.truncation.correction).to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// An open shell: each spin's naturals from its own density, one orbital
/// count for both, the canonical UCCSD(T) in the limit and a falling error.
#[test]
fn an_open_shell_converges_to_the_canonical_unrestricted_energy() {
    let ctx = Ctx::new();
    let hydroxyl = [("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.8324])];
    let mol = ucc_support::unrestricted(
        &ctx,
        &ucc_support::molecule(&hydroxyl, 0, 2),
        "cc-pVDZ",
        false,
    );
    let cc = frozen(1);
    let reference = mol.reference();
    let singles_doubles = uccsd::run(&ctx, &reference, cc).expect("uccsd");
    let canonical = utriples::run(&ctx, &reference, &singles_doubles)
        .expect("(T)")
        .correlation;
    let energies = [&mol.orbital_energies[0][..], &mol.orbital_energies[1][..]];
    let mut previous: Option<(f64, f64)> = None;
    for threshold in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, KEEP_ALL] {
        let result = fno::run_unrestricted(&ctx, &reference, energies, cc, settings(threshold))
            .expect("fno");
        let truncation = result.truncation;
        let corrected = result.correlation - canonical;
        let uncorrected = corrected - truncation.correction;
        println!(
            "OH/cc-pVDZ fc  {threshold:.0e}  kept {:?}/{:?}  uncorrected {uncorrected:+.3e}  \
             corrected {corrected:+.3e}  dMP2 {:+.3e}",
            truncation.kept, truncation.virtuals, truncation.correction
        );
        // One orbital count for both spins.
        assert_eq!(
            mol.occupied[0] + truncation.kept[0],
            mol.occupied[1] + truncation.kept[1]
        );
        assert!(corrected.abs() <= truncation.error_estimate + 1e-9);
        if let Some((before_uncorrected, before_corrected)) = previous {
            assert!(uncorrected.abs() <= before_uncorrected + 1e-9);
            assert!(corrected.abs() <= before_corrected + 1e-9);
        }
        previous = Some((uncorrected.abs(), corrected.abs()));
        if threshold == KEEP_ALL {
            assert_eq!(truncation.kept, truncation.virtuals);
            assert!(corrected.abs() < 1e-9);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Natural auxiliary functions on a density fit: with a threshold below
/// every eigenvalue nothing is dropped and the energy is the FNO one; as it
/// is raised functions go, the second-order correction itemises their part,
/// and the error they leave stays inside their own budget term. The
/// correction's auxiliary part does not track that error — it changes sign
/// between thresholds — which is why the term is not built from it.
#[test]
fn natural_auxiliary_functions_truncate_the_fit_and_are_itemised() {
    let ctx = Ctx::new();
    let cc = frozen(1);
    let auxiliary = "cc-pVDZ-RIFIT";
    for (name, mol) in [
        (
            "water",
            molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVDZ"),
        ),
        (
            "HF",
            molecular(&ctx, &molecule(&hydrogen_fluoride(), 0), "cc-pVDZ"),
        ),
    ] {
        let fitted = mol.fitted(&ctx, auxiliary);
        let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(auxiliary)));
        let base = fno::run_factorized(&ctx, &reference, cc, settings(1e-4)).expect("fno alone");
        assert!(base.truncation.auxiliary.is_none());
        println!(
            "{name}/cc-pVDZ/{auxiliary} fc, FNO 1e-4: {} vectors, kept {:?}/{:?}, E {:.10}",
            fitted.naux, base.truncation.kept, base.truncation.virtuals, base.correlation
        );
        let mut kept_before = usize::MAX;
        for (step, threshold) in [1e-12, 1e-4, 1e-3, 1e-2, 5e-2].into_iter().enumerate() {
            let result = fno::run_factorized(
                &ctx,
                &reference,
                cc,
                FnoSettings {
                    auxiliary_threshold: Some(threshold),
                    ..settings(1e-4)
                },
            )
            .expect("naf");
            let truncation = result.truncation;
            let naf = truncation.auxiliary.expect("account");
            let corrected = result.correlation - base.correlation;
            let occupied = result.ccsd.ccsd.active_occupied as f64;
            println!(
                "  NAF {threshold:.0e}: kept {:>3}/{}  largest dropped {:.2e}  E − E(FNO) \
                 uncorrected {:+.3e}  corrected {corrected:+.3e}  dMP2(NAF) {:+.3e}  \
                 |corrected|/(dropped·o) {:.1e}",
                naf.kept,
                naf.vectors,
                naf.largest_discarded,
                corrected - naf.correction,
                naf.correction,
                if naf.largest_discarded > 0.0 {
                    corrected.abs() / (naf.largest_discarded * occupied)
                } else {
                    0.0
                },
            );
            assert_eq!(naf.vectors, fitted.naux);
            assert_eq!(result.ccsd.factorization.vectors, naf.kept);
            assert!(naf.kept <= kept_before);
            kept_before = naf.kept;
            assert_eq!(truncation.kept, base.truncation.kept);
            // The virtual-space MP2 over every vector is the FNO-only one.
            assert!((naf.mp2_all_vectors - base.truncation.mp2_truncated).abs() < 1e-10);
            assert!((truncation.mp2_full - base.truncation.mp2_full).abs() < 1e-12);
            // The correction is its two parts, and so is the estimate.
            let virtual_part = truncation.mp2_full - naf.mp2_all_vectors;
            assert!((truncation.correction - virtual_part - naf.correction).abs() < 1e-13);
            assert!(
                (naf.error_estimate - NAF_ERROR_PER_OCCUPIED * naf.largest_discarded * occupied)
                    .abs()
                    < 1e-18
            );
            assert!(
                (truncation.error_estimate
                    - ERROR_FRACTION * truncation.correction.abs()
                    - naf.error_estimate)
                    .abs()
                    < 1e-15
            );
            if step == 0 {
                assert_eq!(naf.kept, naf.vectors);
                assert!(corrected.abs() < 1e-9);
            } else {
                assert!(naf.largest_discarded < threshold);
                assert!(
                    corrected.abs() <= naf.error_estimate,
                    "{name} {threshold:e}"
                );
            }
        }
        assert!(
            kept_before < fitted.naux,
            "the loosest threshold dropped nothing"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The cost of the truncation, measured: water in cc-pVTZ with a frozen
/// core over cc-pVTZ-RIFIT, canonical against the published thresholds.
/// Timing only, and only meaningful optimised: `cargo test --release -p
/// qemicore-corr --test fno_cc -- --ignored --nocapture`.
#[test]
#[ignore = "a timing, to be run optimised"]
fn timing_water_cc_pvtz() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "cc-pVTZ");
    let cc = frozen(1);
    let auxiliary = "cc-pVTZ-RIFIT";
    let fitted = mol.fitted(&ctx, auxiliary);
    let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(auxiliary)));
    let timed = |label: &str, work: &dyn Fn() -> (f64, String)| -> f64 {
        let start = std::time::Instant::now();
        let (energy, note) = work();
        println!(
            "{label:<34} {:>8.2} s  E(corr) {energy:.8}  {note}",
            start.elapsed().as_secs_f64()
        );
        energy
    };
    println!(
        "water/cc-pVTZ fc, {} basis functions, {} vectors, {} threads",
        mol.nbf(),
        fitted.naux,
        rayon::current_num_threads()
    );
    let canonical_df = timed("DF-CCSD(T) canonical", &|| {
        let singles_doubles = factorized::ccsd::run(&ctx, &reference, cc).expect("ccsd");
        let perturbative =
            factorized::triples::run(&ctx, &reference, &singles_doubles.ccsd).expect("(T)");
        (perturbative.triples.correlation, String::new())
    });
    for (threshold, naf) in [(1e-5, None), (5e-5, None), (1e-4, None), (5e-5, Some(5e-2))] {
        let label = format!("DF-FNO-CCSD(T) {threshold:.0e} NAF {naf:?}");
        let energy = timed(&label, &|| {
            let result = fno::run_factorized(
                &ctx,
                &reference,
                cc,
                FnoSettings {
                    auxiliary_threshold: naf,
                    ..settings(threshold)
                },
            )
            .expect("fno");
            let t = result.truncation;
            (
                result.correlation,
                format!(
                    "kept {}/{} virtuals, {} vectors, dMP2 {:+.3e}, budget {:.1e}",
                    t.kept[0],
                    t.virtuals[0],
                    t.auxiliary.map_or(fitted.naux, |a| a.kept),
                    t.correction,
                    t.error_estimate
                ),
            )
        });
        println!(
            "    error against canonical DF-CCSD(T): {:+.3e} Eh",
            energy - canonical_df
        );
    }
    let canonical_dense = timed("CCSD(T) canonical, dense", &|| {
        (canonical(&ctx, &mol, cc).1, String::new())
    });
    let energy = timed("FNO-CCSD(T) 5e-5, dense", &|| {
        let result = fno::run(
            &ctx,
            &mol.dense(),
            &mol.orbital_energies,
            cc,
            settings(5e-5),
        )
        .expect("fno");
        (result.correlation, String::new())
    });
    println!(
        "    error against canonical dense CCSD(T): {:+.3e} Eh",
        energy - canonical_dense
    );
}

/// One thread and four give the same bits, on every entry point.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "6-31G");
    let cc = CcsdSettings::default();
    let auxiliary = "cc-pVDZ-RIFIT";
    let fitted = mol.fitted(&ctx, auxiliary);
    let run = || {
        let dense = fno::run(
            &ctx,
            &mol.dense(),
            &mol.orbital_energies,
            cc,
            settings(1e-3),
        )
        .expect("dense");
        let reference = mol.canonical(Factors::from_fitted(&fitted, mol.fitting(auxiliary)));
        let factorised = fno::run_factorized(
            &ctx,
            &reference,
            cc,
            FnoSettings {
                auxiliary_threshold: Some(1e-2),
                ..settings(1e-3)
            },
        )
        .expect("factorised");
        let open = unrestricted::Reference::from_restricted(&mol.dense());
        let unrestricted = fno::run_unrestricted(
            &ctx,
            &open,
            [&mol.orbital_energies, &mol.orbital_energies],
            cc,
            settings(1e-3),
        )
        .expect("unrestricted");
        assert!(dense.truncation.kept[0] < dense.truncation.virtuals[0]);
        let naf = factorised.truncation.auxiliary.expect("naf");
        assert!(naf.kept < naf.vectors);
        [
            dense.correlation,
            dense.truncation.correction,
            factorised.correlation,
            factorised.truncation.correction,
            naf.correction,
            unrestricted.correlation,
            unrestricted.truncation.correction,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(pooled(1, run), pooled(4, run));
}

/// What is refused, by name, and what the admission figures count.
#[test]
fn settings_out_of_range_and_unsupported_references_are_refused() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(0.0), 0), "STO-3G");
    let cc = CcsdSettings::default();
    for threshold in [0.0, -1e-4, 1.0, f64::NAN] {
        let error = fno::run(
            &ctx,
            &mol.dense(),
            &mol.orbital_energies,
            cc,
            settings(threshold),
        )
        .expect_err("threshold");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("corr.fno_threshold"), "{error}");
    }
    let with_naf = FnoSettings {
        auxiliary_threshold: Some(1e-2),
        ..settings(1e-4)
    };
    let error = fno::run(&ctx, &mol.dense(), &mol.orbital_energies, cc, with_naf)
        .expect_err("naf on dense");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("natural auxiliary functions"),
        "{error}"
    );

    let cholesky = mol.cholesky(&ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    let error = fno::run_factorized(&ctx, &mol.factorised(factors), cc, settings(1e-4))
        .expect_err("mean field from factors");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("mean field"), "{error}");
    for value in [0.0, -1.0, f64::INFINITY] {
        let error = fno::run_factorized(
            &ctx,
            &mol.canonical(factors),
            cc,
            FnoSettings {
                auxiliary_threshold: Some(value),
                ..settings(1e-4)
            },
        )
        .expect_err("naf threshold");
        assert!(error.to_string().contains("corr.naf_threshold"), "{error}");
    }
    // Every occupied orbital frozen: nothing to build a density from.
    let error = fno::run(
        &ctx,
        &mol.dense(),
        &mol.orbital_energies,
        CcsdSettings {
            frozen_core: Some(mol.occupied),
            ..cc
        },
        settings(1e-4),
    )
    .expect_err("all frozen");
    assert_eq!(error.code(), "INVALID_INPUT");
    // Energies that are not the orbitals' own.
    let error = fno::run(
        &ctx,
        &mol.dense(),
        &mol.orbital_energies[1..],
        cc,
        settings(1e-4),
    )
    .expect_err("energies");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);

    // The preparation holds nothing quartic in the virtual count and the
    // kept-space coupled cluster is admitted at the kept count.
    let shape = |v: usize| Dimensions {
        basis_functions: 8 + v,
        orbitals: 8 + v,
        active_occupied: 8,
        virtuals: v,
        vectors: 600,
    };
    let (one, two) = (
        fno::preparation_bytes(shape(100), 4).expect("v = 100"),
        fno::preparation_bytes(shape(200), 4).expect("v = 200"),
    );
    assert!(two <= 4 * one + (1 << 20), "{one} -> {two}");
    let full = factorized::ccsd::workspace_bytes(shape(200), 8, 4).expect("full");
    let kept = factorized::ccsd::workspace_bytes(
        Dimensions {
            virtuals: 130,
            orbitals: 138,
            ..shape(200)
        },
        8,
        4,
    )
    .expect("kept");
    assert!(kept < full / 2, "{kept} against {full}");
    assert!(fno::auxiliary_bytes(shape(130), 4).expect("naf") > 0);
    assert_eq!(
        fno::preparation_bytes(shape(usize::MAX / 4), 1)
            .expect_err("overflow")
            .code(),
        "INVALID_INPUT"
    );
}
