//! Domain-based PNO-LCCSD(T): the zero-threshold limit against canonical
//! factorised CCSD(T); the dipole estimate against exact semicanonical pair energies; the energy
//! error and the counted work along a chain of hydrogen molecules; and what
//! the entry point promises besides an energy — refusals, memory admission,
//! cancellation, thread independence.

mod cc_support;
mod pno_support;

use cc_support::Molecular;
use pno_support::{Local, converged, hydrogen_chain, water};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::ccsd::CcsdSettings;
use qemicore_corr::cc::factorized::{self, Dimensions, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainResult, DomainSettings, DomainTruncationSource, LocalData,
};
use qemicore_corr::cc::pno::{Evidence, PnoSettings, Preset, Triples};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_tensor::dense::Matrix;

/// Cholesky threshold at which the factors are the integrals to rounding.
const EXACT: f64 = 1e-12;

/// Cholesky threshold of the chains and the standard-threshold runs.
const COARSE: f64 = 1e-8;

/// Spacing of the hydrogen molecules in the chains, in bohr: neighbours
/// interact, second neighbours weakly, the rest are distant.
const SPACING: f64 = 4.5;

/// A decomposition and the threshold it was asked for.
struct Decomposed {
    cholesky: Cholesky,
    threshold: f64,
}

fn decompose(ctx: &Ctx, mol: &Molecular, threshold: f64) -> Decomposed {
    Decomposed {
        cholesky: cholesky::decompose(ctx, &mol.eri, mol.coefficients.rows(), threshold)
            .expect("cholesky"),
        threshold,
    }
}

/// The factorised reference with the SCF's canonical orbital energies
/// asserted as the mean field.
fn factorised<'a>(mol: &'a Molecular, factors: &'a Decomposed) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_cholesky(&factors.cholesky, factors.threshold),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    }
}

fn local_data(system: &Local) -> LocalData<'_> {
    LocalData {
        atom_of_function: &system.atoms,
        dipole: [&system.dipole[0], &system.dipole[1], &system.dipole[2]],
    }
}

fn untruncated(triples: Triples) -> DomainSettings {
    DomainSettings {
        pno: pno_support::untruncated(triples),
        ..DomainSettings::untruncated()
    }
}

fn standard(preset: Preset, triples: Triples) -> DomainSettings {
    DomainSettings {
        pno: converged(PnoSettings {
            triples,
            ..PnoSettings::preset(preset)
        }),
        ..DomainSettings::preset(preset)
    }
}

/// The method on a system with Foster–Boys orbitals.
fn run(ctx: &Ctx, system: &Local, factors: &Decomposed, settings: &DomainSettings) -> DomainResult {
    domain::run(
        ctx,
        &factorised(&system.mol, factors),
        &system.foster_boys(),
        &local_data(system),
        settings,
    )
    .expect("domain")
}

/// Canonical factorised CCSD and (T) on the same factors.
fn canonical(
    ctx: &Ctx,
    reference: &factorized::Reference<'_>,
    frozen_core: Option<usize>,
) -> (f64, f64) {
    let ccsd = factorized::ccsd::run(
        ctx,
        reference,
        CcsdSettings {
            frozen_core,
            ..cc_support::tight()
        },
    )
    .expect("ccsd");
    let t = factorized::triples::run(ctx, reference, &ccsd.ccsd).expect("(T)");
    (ccsd.ccsd.correlation, t.triples.correction)
}

/// With every threshold zero the domains are the whole virtual space, no
/// pair is screened, every pair is strong and every sparse map admits
/// everything: the calculation is canonical CCSD(T). Water/6-31G with Foster–Boys
/// orbitals, all electrons and with the oxygen 1s frozen, and a chain of
/// three hydrogen molecules with Pipek–Mezey orbitals.
#[test]
fn with_zero_thresholds_it_is_canonical_ccsd_t() {
    let ctx = Ctx::new();
    let molecules = [
        ("water/6-31G", water(&ctx, "6-31G"), true),
        (
            "(H2)3/6-31G",
            hydrogen_chain(&ctx, 3, SPACING, "6-31G"),
            false,
        ),
    ];
    for (name, system, boys) in &molecules {
        let factors = decompose(&ctx, &system.mol, EXACT);
        let reference = factorised(&system.mol, &factors);
        let localization = if *boys {
            system.foster_boys()
        } else {
            system.pipek_mezey()
        };
        let frozen_options: &[Option<usize>] = if *boys { &[None, Some(1)] } else { &[None] };
        for &frozen_core in frozen_options {
            let mut settings = untruncated(Triples::Canonical);
            settings.pno.frozen_core = frozen_core;
            let here = domain::run(
                &ctx,
                &reference,
                &localization,
                &local_data(system),
                &settings,
            )
            .expect("domain");
            let (ccsd, t) = canonical(&ctx, &reference, frozen_core);
            let against = [
                here.ccsd_correlation - ccsd,
                here.triples.expect("triples").correction - t,
            ];
            println!(
                "{name} frozen {frozen_core:?}: CCSD {:.12} (T) {t:.12}; difference from \
                 canonical CCSD and (T) {:.1e} {:.1e}; {} evaluations of {} multiply-adds",
                here.ccsd_correlation,
                against[0],
                against[1],
                here.history.len(),
                here.work.per_iteration
            );
            assert!(against.iter().all(|d| d.abs() < 1e-9));
            assert_eq!(here.distant_pairs + here.weak_pairs, 0);
            assert!(here.pairs.iter().all(|p| p.pnos == here.virtuals));
            assert!(here.pno_correction.abs() < 1e-12);
            assert!(here.truncation_uncertainty() < 1e-12);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Coarse domains: the error against canonical CCSD(T) is dominated by the
/// domains, the measured domain term sees it, and the account covers it.
/// Water/6-31G at `T_CutMKN = 1e-2`, which leaves two of the four valence
/// orbitals on the oxygen alone; at the default threshold every domain of a
/// molecule this small is complete.
#[test]
fn the_domain_error_is_measured_and_the_account_covers_it() {
    let ctx = Ctx::new();
    let system = water(&ctx, "6-31G");
    let factors = decompose(&ctx, &system.mol, COARSE);
    let reference = factorised(&system.mol, &factors);
    let (ccsd, t) = canonical(&ctx, &reference, Some(1));
    let mut settings = standard(Preset::Normal, Triples::Canonical);
    settings.pno.frozen_core = Some(1);
    let mut errors = Vec::new();
    for cut in [1e-2, DomainSettings::default().cut_mulliken] {
        settings.cut_mulliken = cut;
        let mut terms = Vec::new();
        let mut energies = Vec::new();
        for full in [false, true] {
            settings.measure_full_space = full;
            let here = run(&ctx, &system, &factors, &settings);
            let error = here.correlation - ccsd - t;
            let measured = here
                .truncation
                .iter()
                .find(|term| term.source == DomainTruncationSource::Domains)
                .expect("domain term")
                .clone();
            assert_eq!(measured.evidence, Evidence::Measured);
            println!(
                "water/6-31G T_CutMKN {cut:e}, {}: domains {:?}; error against canonical \
                 CCSD(T) {error:+.2e}, domain term {:.2e}, account {:.2e}; measurement work {}",
                if full {
                    "full-space measurement"
                } else {
                    "local probe"
                },
                here.orbital_domains,
                measured.uncertainty,
                here.truncation_uncertainty(),
                here.work.measurement
            );
            assert!(error.abs() <= here.truncation_uncertainty(), "{error:e}");
            assert_eq!(here.work.measurement == 0, !full);
            terms.push(measured.uncertainty);
            energies.push(here.correlation);
            if !full {
                errors.push((error, measured.uncertainty));
            }
        }
        // The probe domain at a tenth of the threshold holds every atom of
        // water: the probe is the full-space measurement here, and asking
        // for the measurement changes nothing else.
        assert!((terms[0] - terms[1]).abs() < 1e-12, "{terms:?}");
        assert_eq!(energies[0].to_bits(), energies[1].to_bits());
    }
    assert!(errors[0].0.abs() > 10.0 * errors[1].0.abs());
    assert!(errors[0].1 > 0.5 * errors[0].0.abs());
    assert!(errors[1].1 < 1e-12);
}

/// The dipole estimate against the exact semicanonical pair energy of two
/// hydrogen molecules — computed from the integrals, sharing nothing with
/// the multipole formula but the orbitals — as they separate. The ratio
/// tends to one, and its deviation falls as `R⁻²`, the order of the first
/// multipole term the estimate leaves out; the exact energy itself falls as
/// `R⁻⁶`.
#[test]
fn the_dipole_estimate_tends_to_the_exact_pair_energy_as_the_pair_separates() {
    let ctx = Ctx::new();
    let mut settings = standard(Preset::Normal, Triples::None);
    settings.cut_distant = 0.0;
    settings.pno.cut_pairs = 0.0;
    settings.measure_full_space = true;
    let mut points = Vec::new();
    for r in [12.0, 16.0, 24.0] {
        let system = hydrogen_chain(&ctx, 2, r, "6-31G");
        let factors = decompose(&ctx, &system.mol, 1e-10);
        let here = run(&ctx, &system, &factors, &settings);
        let pair = &here.pairs[1];
        assert_eq!(pair.orbitals, [0, 1]);
        let estimate = pair.dipole_estimate.expect("disjoint domains");
        let exact = pair.full_semicanonical.expect("unscreened");
        println!(
            "two H2 at {r} bohr: dipole estimate {estimate:.6e}, exact semicanonical \
             {exact:.6e}, ratio {:.5}",
            estimate / exact
        );
        points.push((r, estimate, exact));
    }
    let deviation = |p: &(f64, f64, f64)| p.1 / p.2 - 1.0;
    for pair in points.windows(2) {
        let (near, far) = (&pair[0], &pair[1]);
        let order = (deviation(near) / deviation(far)).ln() / (far.0 / near.0).ln();
        let decay = (near.2 / far.2).ln() / (far.0 / near.0).ln();
        println!(
            "{} to {} bohr: deviation falls as R^-{order:.2}, the energy as R^-{decay:.2}",
            near.0, far.0
        );
        assert!((order - 2.0).abs() < 0.2, "{order}");
        assert!((decay - 6.0).abs() < 0.05, "{decay}");
    }
    assert!(deviation(&points[2]).abs() < 0.01);
}

/// A chain of hydrogen molecules at the Normal thresholds against canonical
/// CCSD(T) on the same factors: the error and the account.
#[test]
fn along_a_chain_the_error_stays_small_and_the_account_covers_it() {
    let ctx = Ctx::new();
    for count in [2, 4, 6] {
        let system = hydrogen_chain(&ctx, count, SPACING, "6-31G");
        let factors = decompose(&ctx, &system.mol, COARSE);
        let reference = factorised(&system.mol, &factors);
        let settings = standard(Preset::Normal, Triples::Canonical);
        let here = run(&ctx, &system, &factors, &settings);
        let (ccsd, t) = canonical(&ctx, &reference, None);
        let error = here.correlation - ccsd - t;
        println!(
            "(H2){count}: {} strong, {} weak, {} distant pairs; error against canonical \
             CCSD(T) {error:+.2e}; account {:.2e}",
            here.strong_pairs,
            here.weak_pairs,
            here.distant_pairs,
            here.truncation_uncertainty()
        );
        assert!(error.abs() < 2e-6);
        assert!(error.abs() <= here.truncation_uncertainty());
        if count == 6 {
            assert!(here.distant_pairs > 0 && here.weak_pairs > 0);
        }
    }
}

/// The work of one evaluation of the projected CCSD equations, counted,
/// along a chain of four to twelve hydrogen molecules at the Normal
/// thresholds. The canonical particle ladder alone grows as `o²v⁴`, the
/// sixth power; the counted work grows below the third, because the number
/// of strong pairs per molecule, the orbitals touching each pair space and
/// the pair spaces themselves stop growing, and what remains is the number
/// of pairs times the factor count `N`. The one-time steps that are not
/// local — the transformation of the factors and the measurement of the
/// domain error — grow as the fourth power and are printed beside it.
#[test]
fn the_counted_work_of_an_iteration_grows_below_the_fourth_power() {
    let ctx = Ctx::new();
    let settings = standard(Preset::Normal, Triples::None);
    let mut rows = Vec::new();
    for count in [4, 6, 8, 10, 12] {
        let system = hydrogen_chain(&ctx, count, SPACING, "6-31G");
        let factors = decompose(&ctx, &system.mol, COARSE);
        let here = run(&ctx, &system, &factors, &settings);
        let w = here.work;
        println!(
            "(H2){count:<2} N {:>3}: pairs {:>2}/{:>2}/{:>2} (strong/weak/distant), PNOs \
             {:.1} (max {}), domain PAOs {:.1} (max {}), touching {:.2} (max {}), coupled \
             spaces {:>3}; per iteration {:>9}, canonical ladder {:>9}, domains {:>9}, local \
             MP2 {:>8}, measurement {:>8}, transformation {:>9}",
            factors.cholesky.rank,
            here.strong_pairs,
            here.weak_pairs,
            here.distant_pairs,
            w.mean_pnos,
            w.largest_pnos,
            w.mean_domain_paos,
            w.largest_domain_paos,
            w.mean_touching,
            w.largest_touching,
            w.coupled_spaces,
            w.per_iteration,
            w.canonical_ladder,
            w.domains,
            w.local_mp2,
            w.measurement,
            w.transformation
        );
        rows.push((count as f64, here));
    }
    let slope = |f: &dyn Fn(&DomainResult) -> f64| {
        let (a, b) = (&rows[rows.len() - 2], &rows[rows.len() - 1]);
        (f(&b.1) / f(&a.1)).ln() / (b.0 / a.0).ln()
    };
    let iteration = slope(&|r| r.work.per_iteration as f64);
    let ladder = slope(&|r| r.work.canonical_ladder as f64);
    let domains = slope(&|r| r.work.domains as f64);
    let mp2 = slope(&|r| r.work.local_mp2 as f64);
    let measurement = slope(&|r| r.work.measurement as f64);
    let transformation = slope(&|r| r.work.transformation as f64);
    println!(
        "growth from 10 to 12 molecules: per iteration n^{iteration:.2}, canonical ladder \
         n^{ladder:.2}, domains n^{domains:.2}, local MP2 n^{mp2:.2}; not local: measurement \
         n^{measurement:.2}, transformation n^{transformation:.2}"
    );
    assert!(iteration < 3.0 && domains < 3.0 && mp2 < 3.0);
    assert!(ladder > 5.5);
    let last = &rows[rows.len() - 1].1;
    assert!(last.strong_pairs <= 2 * last.active_occupied);
    assert!(last.work.largest_pnos <= rows[0].1.work.largest_pnos + 2);
    assert!(last.work.per_iteration < last.work.canonical_ladder);
}

/// What the method does not cover, and settings out of range, are refused by
/// name before any work.
#[test]
fn what_is_not_covered_is_refused_by_name() {
    let ctx = Ctx::new();
    let system = water(&ctx, "STO-3G");
    let mol = &system.mol;
    let factors = decompose(&ctx, mol, EXACT);
    let reference = factorised(mol, &factors);
    let data = local_data(&system);
    let settings = standard(Preset::Normal, Triples::Canonical);
    let attempt = |reference: &factorized::Reference<'_>,
                   data: &LocalData<'_>,
                   settings: &DomainSettings| {
        domain::run(&ctx, reference, &system.foster_boys(), data, settings).expect_err("refused")
    };
    let field_of = |error: &QError| match error {
        QError::InvalidInput { field, .. } => field.clone(),
        other => panic!("{other:?}"),
    };

    let open = factorized::Reference {
        beta: mol.occupied - 1,
        ..reference
    };
    let error = attempt(&open, &data, &settings);
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("open-shell")));

    let short_atoms = LocalData {
        atom_of_function: &system.atoms[1..],
        ..data
    };
    assert_eq!(
        field_of(&attempt(&reference, &short_atoms, &settings)),
        "corr.pno.domain.atoms"
    );
    let wrong = Matrix::zeros(2, 2);
    let short_dipole = LocalData {
        dipole: [&wrong, data.dipole[1], data.dipole[2]],
        ..data
    };
    assert_eq!(
        field_of(&attempt(&reference, &short_dipole, &settings)),
        "corr.pno.domain.dipole"
    );

    // Orbitals that are not canonical: two virtual orbitals mixed.
    let rotated = cc_support::rotated(&mol.coefficients, mol.occupied, mol.occupied + 1, 0.3);
    let not_canonical = factorized::Reference {
        coefficients: &rotated,
        mean_field: MeanField::Factors,
        ..reference
    };
    let error = attempt(&not_canonical, &data, &settings);
    assert!(
        matches!(&error, QError::Unsupported { what, .. } if what.contains("canonical virtual")),
        "{error:?}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// Settings out of range are refused by the field that holds them, before
/// any work; so is a Mulliken threshold no atom of an O-H bond orbital
/// reaches.
#[test]
fn settings_out_of_range_are_refused_by_field() {
    let ctx = Ctx::new();
    let system = water(&ctx, "STO-3G");
    let factors = decompose(&ctx, &system.mol, EXACT);
    let reference = factorised(&system.mol, &factors);
    let data = local_data(&system);
    let settings = standard(Preset::Normal, Triples::Canonical);
    let attempt = |settings: &DomainSettings| {
        domain::run(&ctx, &reference, &system.foster_boys(), &data, settings).expect_err("refused")
    };
    let field_of = |error: &QError| match error {
        QError::InvalidInput { field, .. } => field.clone(),
        other => panic!("{other:?}"),
    };
    for (bad, field) in [
        (
            DomainSettings {
                cut_distant: 2.0 * settings.pno.cut_pairs,
                ..settings
            },
            "corr.pno.domain.cut_distant",
        ),
        (
            DomainSettings {
                cut_orthogonal: 0.0,
                ..settings
            },
            "corr.pno.domain.cut_orthogonal",
        ),
        (
            DomainSettings {
                cut_mulliken: 1.0,
                ..settings
            },
            "corr.pno.domain.cut_mulliken",
        ),
        (
            DomainSettings {
                pno: PnoSettings {
                    cut_pno: -1.0,
                    ..settings.pno
                },
                ..settings
            },
            "corr.pno.cut_pno",
        ),
        // A threshold no atom of an O-H bond orbital reaches.
        (
            DomainSettings {
                cut_mulliken: 0.95,
                ..settings
            },
            "corr.pno.domain.cut_mulliken",
        ),
    ] {
        assert_eq!(field_of(&attempt(&bad)), field);
    }

    assert_eq!(ctx.memory().used(), 0);
}

/// The preparation is admitted for exactly [`domain::workspace_bytes`] and
/// refused one byte below it; the pair spaces are admitted on top once they
/// are known and refused when they do not fit; nothing stays reserved.
#[test]
fn memory_is_admitted_in_two_steps_and_released() {
    let free = Ctx::new();
    let system = hydrogen_chain(&free, 3, SPACING, "6-31G");
    let mol = &system.mol;
    let factors = decompose(&free, mol, COARSE);
    let reference = factorised(mol, &factors);
    let settings = standard(Preset::Normal, Triples::None);
    let o = mol.occupied;
    let need = domain::workspace_bytes(Dimensions {
        basis_functions: mol.coefficients.rows(),
        orbitals: mol.nmo(),
        active_occupied: o,
        virtuals: mol.nmo() - o,
        vectors: factors.cholesky.rank,
    })
    .expect("count");
    let attempt = |limit: u64| {
        let ctx = Ctx::new().with_memory_limit(limit);
        let result = domain::run(
            &ctx,
            &reference,
            &system.foster_boys(),
            &local_data(&system),
            &settings,
        );
        assert_eq!(ctx.memory().used(), 0);
        result
    };
    let error = attempt(need - 1).expect_err("one byte short");
    assert!(
        matches!(error, QError::MemoryExceeded { requested_bytes, available_bytes }
            if requested_bytes == need && available_bytes == need - 1),
        "{error:?}"
    );
    // The preparation is admitted and holds the whole budget; the pair
    // spaces' own admission is what refuses.
    let error = attempt(need).expect_err("the pair spaces do not fit");
    assert!(
        matches!(
            error,
            QError::MemoryExceeded {
                available_bytes: 0,
                ..
            }
        ),
        "{error:?}"
    );
    let fits = attempt(need + (64 << 20)).expect("fits");
    println!(
        "(H2)3: preparation {need} B; correlation {:.10}",
        fits.correlation
    );
}

#[test]
fn cancellation_stops_the_run() {
    let ctx = Ctx::new();
    let system = water(&ctx, "STO-3G");
    let factors = decompose(&ctx, &system.mol, EXACT);
    let reference = factorised(&system.mol, &factors);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = domain::run(
        &cancelled,
        &reference,
        &system.foster_boys(),
        &local_data(&system),
        &DomainSettings::default(),
    )
    .expect_err("cancelled");
    assert!(matches!(error, QError::Cancelled { .. }), "{error:?}");
    assert_eq!(cancelled.memory().used(), 0);
}

/// Every phase is one task per orbital, pair or space collected in order:
/// energies, histories, pair reports and work counters are bitwise the same
/// on one, two and eight threads. (H2)4 at the Normal thresholds has strong,
/// weak and distant pairs and truncated domains.
#[test]
fn results_are_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let system = hydrogen_chain(&ctx, 4, SPACING, "6-31G");
    let factors = decompose(&ctx, &system.mol, COARSE);
    let settings = standard(Preset::Normal, Triples::Canonical);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(&ctx, &system, &factors, &settings))
    };
    let one = on(1);
    assert!(one.strong_pairs > 0 && one.weak_pairs > 0 && one.distant_pairs > 0);
    let atoms = system.atoms.iter().max().map_or(0, |a| a + 1);
    assert!(one.orbital_domains.iter().all(|d| d.len() < atoms));
    for threads in [2, 8] {
        let many = on(threads);
        assert_eq!(many.correlation.to_bits(), one.correlation.to_bits());
        assert_eq!(many.history, one.history);
        assert_eq!(many.pairs, one.pairs);
        assert_eq!(many.work, one.work);
        assert_eq!(many.truncation, one.truncation);
    }
}
