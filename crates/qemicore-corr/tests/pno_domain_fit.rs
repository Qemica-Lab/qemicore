//! Domain-based PNO-LCCSD(T) with domain-local density fitting and `(T0)` in
//! triple natural orbitals: the local fit against the global fit of the
//! same integrals, `(T0)` against canonical `(T)`, and the counted work of
//! the local-fit path along a chain.

mod cc_support;
mod pno_support;

use cc_support::{Molecular, molecule};
use pno_support::{Local, converged, local, water_atoms};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::ccsd::CcsdSettings;
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainResult, DomainSettings, FittedReference, LocalData,
};
use qemicore_corr::cc::pno::{Localization, PnoSettings, Preset, Triples};
use qemicore_corr::mp2::Fitting;
use qemicore_ints::cholesky;
use qemicore_ints::df::{self, Fitted, ThreeCentre};

const AUXILIARY: &str = "cc-pVDZ-RIFIT";

/// A molecule with its localisation data, the raw three-centre integrals
/// over the auxiliary basis, and their global fit.
struct System {
    local: Local,
    raw: ThreeCentre,
    fitted: Fitted,
    atoms: usize,
}

fn system(ctx: &Ctx, atoms: &[(&'static str, [f64; 3])], basis: &str) -> System {
    let mol = molecule(atoms, 0);
    let orbital = BasisSet::build(basis, &mol).expect("basis");
    let auxiliary = BasisSet::build(AUXILIARY, &mol).expect("auxiliary");
    System {
        local: local(ctx, &mol, basis),
        raw: df::three_centre(ctx, &orbital, &auxiliary).expect("three-centre"),
        fitted: df::fit(ctx, &orbital, &auxiliary).expect("fit"),
        atoms: atoms.len(),
    }
}

/// `count` hydrogen molecules, bond along z, stacked along x at 4.5 bohr.
fn chain(count: usize) -> Vec<(&'static str, [f64; 3])> {
    let mut atoms = Vec::new();
    for n in 0..count {
        let x = 4.5 * n as f64;
        atoms.push(("H", [x, 0.0, -0.7]));
        atoms.push(("H", [x, 0.0, 0.7]));
    }
    atoms
}

fn local_data(system: &Local) -> LocalData<'_> {
    LocalData {
        atom_of_function: &system.atoms,
        dipole: [&system.dipole[0], &system.dipole[1], &system.dipole[2]],
    }
}

/// The global fit as factors, the SCF's orbital energies asserted.
fn global<'a>(mol: &'a Molecular, system: &'a System) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_fitted(
            &system.fitted,
            Fitting {
                auxiliary: AUXILIARY,
                n_atoms: system.atoms,
            },
        ),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    }
}

/// The raw integrals for a local fit, the same mean field asserted.
fn fitted<'a>(mol: &'a Molecular, system: &'a System) -> FittedReference<'a> {
    FittedReference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        coefficients: &mol.coefficients,
        orbital_energies: &mol.orbital_energies,
        alpha: mol.occupied,
        beta: mol.occupied,
        three_centre: &system.raw.three,
        metric: &system.raw.metric,
        auxiliary_atoms: &system.raw.auxiliary_atoms,
        auxiliary: AUXILIARY,
    }
}

fn settings(preset: Option<Preset>, triples: Triples) -> DomainSettings {
    let base = preset.map_or_else(DomainSettings::untruncated, DomainSettings::preset);
    DomainSettings {
        pno: converged(PnoSettings {
            triples,
            cut_tno: if preset.is_some() { 1e-7 } else { 0.0 },
            ..base.pno
        }),
        ..base
    }
}

fn both(
    ctx: &Ctx,
    system: &System,
    localization: &Localization<'_>,
    settings: &DomainSettings,
) -> (DomainResult, DomainResult) {
    let mol = &system.local.mol;
    let data = local_data(&system.local);
    let global =
        domain::run(ctx, &global(mol, system), localization, &data, settings).expect("global fit");
    let local = domain::run_local_fit(ctx, &fitted(mol, system), localization, &data, settings)
        .expect("local fit");
    (global, local)
}

fn largest_difference(a: &DomainResult, b: &DomainResult) -> f64 {
    assert_eq!(a.strong_pairs, b.strong_pairs);
    assert_eq!(a.weak_pairs, b.weak_pairs);
    assert_eq!(a.distant_pairs, b.distant_pairs);
    let t = |r: &DomainResult| r.triples.map_or(0.0, |t| t.correction);
    [
        a.correlation - b.correlation,
        a.ccsd_correlation - b.ccsd_correlation,
        a.pno_correction - b.pno_correction,
        a.mp2.domain - b.mp2.domain,
        t(a) - t(b),
        a.reference_energy - b.reference_energy,
    ]
    .iter()
    .fold(0.0_f64, |m, d| m.max(d.abs()))
}

/// With every atom in every fitting domain the local fit inverts the whole
/// metric over the whole basis — the global fit, which
/// `qemicore_ints::df::fit` absorbs into its factors the same way — so the
/// two paths give the same numbers: at zero thresholds, and at the Normal
/// thresholds with complete domains. Water/6-31G over cc-pVDZ-RIFIT, frozen
/// core, Foster–Boys, `(T0)`.
#[test]
fn with_complete_fitting_domains_the_local_fit_is_the_global_fit() {
    let ctx = Ctx::new();
    let water = system(&ctx, &water_atoms([0.0; 3]), "6-31G");
    for preset in [None, Some(Preset::Normal)] {
        let mut settings = settings(preset, Triples::SemicanonicalTno);
        settings.pno.frozen_core = Some(1);
        settings.cut_mulliken = 0.0;
        settings.cut_distant = 0.0;
        let (global, local) = both(&ctx, &water, &water.local.foster_boys(), &settings);
        let worst = largest_difference(&global, &local);
        println!(
            "water/6-31G {preset:?}, complete domains: correlation {:.12} (global fit) and \
             {:.12} (local fit), largest difference {worst:.1e}; {} contexts of {:.1} atoms",
            global.correlation,
            local.correlation,
            local.work.contexts,
            local.work.mean_fitting_atoms
        );
        assert!(worst < 1e-12, "{worst:e}");
        assert_eq!(global.work.contexts, 1);
        assert!(local.work.contexts > 1);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// At the standard thresholds the fitting domains are local, and the local
/// fit differs from the global one by the fitting-domain truncation: printed
/// for chains of hydrogen molecules and water, and held well inside the
/// account and below the PNO truncation itself.
#[test]
fn at_standard_thresholds_the_local_fit_error_is_small() {
    let ctx = Ctx::new();
    let cases = [
        ("(H2)4", chain(4)),
        ("(H2)6", chain(6)),
        ("water", water_atoms([0.0; 3])),
    ];
    for (name, atoms) in cases {
        let system = system(&ctx, &atoms, "6-31G");
        let settings = settings(Some(Preset::Normal), Triples::SemicanonicalTno);
        let (global, local) = both(&ctx, &system, &system.local.foster_boys(), &settings);
        let difference = local.correlation - global.correlation;
        println!(
            "{name}/6-31G Normal: local fit {:.10}, global fit {:.10}, difference \
             {difference:+.2e}; account {:.2e}, ΔE_PNO {:.2e}; fitting domains {:.1} atoms \
             (max {}) of {}",
            local.correlation,
            global.correlation,
            local.truncation_uncertainty(),
            local.pno_correction,
            local.work.mean_fitting_atoms,
            local.work.largest_fitting_atoms,
            atoms.len()
        );
        assert!(difference.abs() < 1e-6, "{difference:e}");
        assert!(difference.abs() < local.truncation_uncertainty());
    }
}

/// `(T0)` with canonical occupied orbitals, complete domains and a zero
/// `T_CutTNO` is canonical `(T)`: the denominators are exact and the triple
/// spaces are the whole virtual space. Against `cc::factorized::triples` on
/// the same Cholesky factors, water/6-31G frozen core.
#[test]
fn t0_with_canonical_orbitals_and_complete_spaces_is_canonical_t() {
    let ctx = Ctx::new();
    let water = local(&ctx, &molecule(&water_atoms([0.0; 3]), 0), "6-31G");
    let mol = &water.mol;
    let decomposed =
        cholesky::decompose(&ctx, &mol.eri, mol.coefficients.rows(), 1e-12).expect("cholesky");
    let reference = factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_cholesky(&decomposed, 1e-12),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    };
    let mut settings = settings(None, Triples::SemicanonicalTno);
    settings.pno.frozen_core = Some(1);
    let here = domain::run(
        &ctx,
        &reference,
        &Localization::AsSupplied,
        &local_data(&water),
        &settings,
    )
    .expect("domain");
    let ccsd = factorized::ccsd::run(
        &ctx,
        &reference,
        CcsdSettings {
            frozen_core: Some(1),
            ..cc_support::tight()
        },
    )
    .expect("ccsd");
    let canonical = factorized::triples::run(&ctx, &reference, &ccsd.ccsd).expect("(T)");
    let report = here.triples.expect("triples");
    let difference = report.correction - canonical.triples.correction;
    println!(
        "water/6-31G canonical orbitals, complete spaces: (T0) {:.12}, canonical (T) {:.12}, \
         difference {difference:+.1e}; {} triples, spaces {:?}",
        report.correction, canonical.triples.correction, report.evaluated, report.spaces
    );
    assert!(difference.abs() < 1e-9, "{difference:e}");
    assert_eq!(report.spaces.1, here.virtuals);
}

/// The local-fit path along chains of four to twelve hydrogen molecules at
/// the Normal thresholds with `(T0)`: one CCSD evaluation, the fitting
/// contexts, the domain construction and the triples are each a sum over
/// pairs, contexts or triples of work bounded by the domains, and grow close
/// to linearly; the preparation is the PAO metric and Fock matrix, `O(nbf³)`.
#[test]
fn on_the_local_fit_path_the_counted_work_grows_close_to_linearly() {
    let ctx = Ctx::new();
    let settings = settings(Some(Preset::Normal), Triples::SemicanonicalTno);
    let mut rows = Vec::new();
    for count in [6, 8, 10, 12] {
        let system = system(&ctx, &chain(count), "6-31G");
        let here = domain::run_local_fit(
            &ctx,
            &fitted(&system.local.mol, &system),
            &system.local.foster_boys(),
            &local_data(&system.local),
            &settings,
        )
        .expect("local fit");
        let w = here.work;
        let t = here.triples.expect("triples");
        println!(
            "(H2){count:<2} N_aux {:>3}: pairs {:>2}/{:>2}/{:>2}, contexts {:>2} of {:.1} atoms \
             (max {}), triples {:>2} (TNOs {:.1}); per iteration {:>9}, fitting {:>9}, domains \
             {:>9}, local MP2 {:>8}, triples {:>9}, preparation {:>8}, canonical ladder {:>9}",
            system.raw.naux,
            here.strong_pairs,
            here.weak_pairs,
            here.distant_pairs,
            w.contexts,
            w.mean_fitting_atoms,
            w.largest_fitting_atoms,
            t.evaluated,
            t.spaces.2,
            w.per_iteration,
            w.fitting,
            w.domains,
            w.local_mp2,
            w.triples,
            w.transformation,
            w.canonical_ladder
        );
        println!(
            "      local MP2 iterations {} and {}, CCSD evaluations {}",
            here.mp2.domain_iterations,
            here.mp2.truncated_iterations,
            here.history.len()
        );
        rows.push((count as f64, here));
    }
    let slope = |f: &dyn Fn(&DomainResult) -> f64| {
        let (a, b) = (&rows[rows.len() - 2], &rows[rows.len() - 1]);
        (f(&b.1) / f(&a.1)).ln() / (b.0 / a.0).ln()
    };
    let iteration = slope(&|r| r.work.per_iteration as f64);
    let fitting = slope(&|r| r.work.fitting as f64);
    let domains = slope(&|r| r.work.domains as f64);
    let mp2 = slope(&|r| r.work.local_mp2 as f64);
    // Local MP2 per evaluation: its count grows by one at twelve molecules.
    let mp2_evaluation = slope(&|r| {
        r.work.local_mp2 as f64
            / f64::from(r.mp2.domain_iterations + r.mp2.truncated_iterations + 2)
    });
    let triples = slope(&|r| r.work.triples as f64);
    let preparation = slope(&|r| r.work.transformation as f64);
    let ladder = slope(&|r| r.work.canonical_ladder as f64);
    println!(
        "growth from 10 to 12 molecules: per iteration n^{iteration:.2}, fitting \
         n^{fitting:.2}, domains n^{domains:.2}, local MP2 n^{mp2:.2} (per evaluation \
         n^{mp2_evaluation:.2}), triples n^{triples:.2}, preparation n^{preparation:.2}; \
         canonical ladder n^{ladder:.2}"
    );
    for (name, value) in [
        ("per iteration", iteration),
        ("fitting", fitting),
        ("domains", domains),
        ("local MP2 per evaluation", mp2_evaluation),
        ("triples", triples),
    ] {
        assert!(value < 2.0, "{name}: n^{value:.2}");
    }
    assert!(preparation < 3.2);
    // The fitting domains have stopped growing in the interior of the chain;
    // what still grows is the share of interior contexts, and one evaluation
    // per context is nearly constant.
    let (a, b) = (&rows[rows.len() - 2].1, &rows[rows.len() - 1].1);
    assert_eq!(a.work.largest_fitting_atoms, b.work.largest_fitting_atoms);
    let per_context = |r: &DomainResult| r.work.per_iteration as f64 / r.work.contexts as f64;
    println!(
        "one evaluation per context: {:.0} and {:.0} multiply-adds",
        per_context(a),
        per_context(b)
    );
    assert!(per_context(b) < 1.2 * per_context(a));
}

/// Contexts, pairs and triples are evaluated one per task and collected in
/// order: the local-fit result, its `(T0)` and its counters are bitwise the
/// same on one and four threads; and canonical `(T)`, which needs global
/// factors, is refused on this path, as are raw integrals that do not match
/// the basis.
#[test]
fn the_local_fit_path_is_thread_independent_and_refuses_what_it_cannot_do() {
    let ctx = Ctx::new();
    let system = system(&ctx, &chain(4), "6-31G");
    let settings = settings(Some(Preset::Normal), Triples::SemicanonicalTno);
    let reference = fitted(&system.local.mol, &system);
    let data = local_data(&system.local);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                domain::run_local_fit(
                    &ctx,
                    &reference,
                    &system.local.foster_boys(),
                    &data,
                    &settings,
                )
                .expect("local fit")
            })
    };
    let (one, four) = (on(1), on(4));
    assert_eq!(one.correlation.to_bits(), four.correlation.to_bits());
    assert_eq!(one.history, four.history);
    assert_eq!(one.pairs, four.pairs);
    assert_eq!(one.work, four.work);
    assert!(one.distant_pairs > 0 && one.weak_pairs > 0);

    let canonical = DomainSettings {
        pno: PnoSettings {
            triples: Triples::Canonical,
            ..settings.pno
        },
        ..settings
    };
    let error = domain::run_local_fit(
        &ctx,
        &reference,
        &system.local.foster_boys(),
        &data,
        &canonical,
    )
    .expect_err("canonical (T)");
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("canonical (T)")));
    let short = FittedReference {
        three_centre: &system.raw.three[1..],
        ..reference
    };
    let error = domain::run_local_fit(&ctx, &short, &system.local.foster_boys(), &data, &settings)
        .expect_err("short");
    assert!(matches!(&error, QError::InvalidInput { field, .. } if field == "corr.fit"));
    assert_eq!(ctx.memory().used(), 0);
}
