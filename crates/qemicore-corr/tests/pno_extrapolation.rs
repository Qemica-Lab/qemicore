//! The two-point extrapolation to the complete pair natural orbital space,
//! on the domain routes: that its components are the single calculations,
//! that it is the published form with its stated account, that the factor's
//! limits return the single calculations, and what it refuses.

mod cc_support;
mod pno_support;

use cc_support::{Molecular, molecule};
use pno_support::{Local, converged, local, same, water, water_atoms};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainCriterion, DomainResult, DomainSettings, FittedReference, LocalData,
};
use qemicore_corr::cc::pno::extrapolation::{
    self, DEFAULT_FACTOR, Extrapolation, ExtrapolationSettings, MAX_FACTOR,
};
use qemicore_corr::cc::pno::{Evidence, PnoSettings, Preset, Triples};
use qemicore_ints::cholesky;
use qemicore_ints::df;

fn points(loose: f64, tight: f64, factor: f64) -> ExtrapolationSettings {
    ExtrapolationSettings {
        cut_pno_loose: loose,
        cut_pno_tight: tight,
        factor,
    }
}

fn local_data(system: &Local) -> LocalData<'_> {
    LocalData {
        atom_of_function: &system.atoms,
        dipole: [&system.dipole[0], &system.dipole[1], &system.dipole[2]],
    }
}

/// The extrapolation `e` of the single calculations `x` (looser) and `y`
/// (tighter) with the published factor: the formula, the step, and the
/// budget.
fn the_published_form_and_its_account(e: &Extrapolation, x: &DomainResult, y: &DomainResult) {
    // The published formula, CCSD and triples separately.
    let (tx, ty) = (
        x.triples.expect("triples").correction,
        y.triples.expect("triples").correction,
    );
    let ccsd = x.ccsd_correlation + 1.5 * (y.ccsd_correlation - x.ccsd_correlation);
    let triples = tx + 1.5 * (ty - tx);
    assert!((e.ccsd_correlation - ccsd).abs() < 1e-15);
    assert!((e.triples.expect("triples") - triples).abs() < 1e-15);
    assert!(same(
        e.correlation,
        e.ccsd_correlation + e.triples.expect("triples")
    ));
    assert!(same(e.factor, 1.5));
    assert!(
        same(e.cut_pno[0], x.settings.pno.cut_pno) && same(e.cut_pno[1], y.settings.pno.cut_pno)
    );
    assert!(same(e.ccsd_step, e.ccsd_correlation - y.ccsd_correlation));
    assert!(same(
        e.triples_step.expect("triples"),
        e.triples.expect("triples") - ty
    ));
    assert!(same(
        e.uncertainty,
        e.ccsd_step.abs() + e.triples_step.expect("triples").abs()
    ));
    assert!(e.uncertainty > 0.0);
    assert_eq!(e.evidence, Evidence::Heuristic);
    assert!(e.note.contains("heuristic") && e.note.contains("not calibrated"));

    // The budget: the tighter calculation's terms, then the step and the
    // amplified residue, both heuristic.
    let own = y.budget.terms.len();
    assert_eq!(e.budget.terms.len(), own + 2);
    assert_eq!(e.budget.terms[..own], y.budget.terms[..]);
    let step = &e.budget.terms[own];
    assert_eq!(
        (step.kind, step.basis),
        (TermKind::ActiveSpace, ConfidenceBasis::Heuristic)
    );
    assert!(same(step.plus, e.uncertainty) && same(step.minus, e.uncertainty));
    assert!(
        step.source
            .as_deref()
            .expect("source")
            .contains("extrapolation")
    );
    let numeric = &e.budget.terms[own + 1];
    assert_eq!(
        (numeric.kind, numeric.basis),
        (TermKind::Numeric, ConfidenceBasis::Heuristic)
    );
    assert!(numeric.plus >= 0.0 && numeric.plus < 1e-9);
}

#[test]
fn nonsense_is_refused_by_field_before_any_work() {
    let ctx = Ctx::new();
    let system = water(&ctx, "STO-3G");
    let mol = &system.mol;
    let vectors =
        cholesky::decompose(&ctx, &mol.eri, mol.coefficients.rows(), 1e-12).expect("cholesky");
    let reference = factorised(mol, &vectors);
    let data = local_data(&system);
    let settings = PnoSettings::default();
    let field = |settings: &PnoSettings, extrapolation: ExtrapolationSettings| {
        let error = extrapolation::run(
            &ctx,
            &reference,
            &system.pipek_mezey(),
            &data,
            &DomainSettings {
                pno: *settings,
                ..DomainSettings::default()
            },
            &DomainCriterion::Mulliken,
            &extrapolation,
        )
        .expect_err("refused");
        match error {
            QError::InvalidInput { field, .. } => field,
            other => panic!("expected INVALID_INPUT, got {other:?}"),
        }
    };
    let (loose, tight, factor) = (
        "corr.pno.extrapolation.cut_pno_loose",
        "corr.pno.extrapolation.cut_pno_tight",
        "corr.pno.extrapolation.factor",
    );
    assert_eq!(field(&settings, points(0.0, 1e-7, 1.5)), loose);
    assert_eq!(field(&settings, points(1.5, 1e-7, 1.5)), loose);
    assert_eq!(field(&settings, points(f64::NAN, 1e-7, 1.5)), loose);
    // Zero keeps the complete space: nothing to extrapolate.
    assert_eq!(field(&settings, points(1e-6, 0.0, 1.5)), tight);
    assert_eq!(field(&settings, points(1e-6, -1e-7, 1.5)), tight);
    // Not strictly tighter.
    assert_eq!(field(&settings, points(1e-6, 1e-6, 1.5)), tight);
    assert_eq!(field(&settings, points(1e-7, 1e-6, 1.5)), tight);
    assert_eq!(field(&settings, points(1e-6, 1e-7, -0.1)), factor);
    assert_eq!(
        field(&settings, points(1e-6, 1e-7, MAX_FACTOR + 1e-9)),
        factor
    );
    assert_eq!(field(&settings, points(1e-6, 1e-7, f64::INFINITY)), factor);
    // The settings both points share are checked as the single run checks
    // them.
    let bad = PnoSettings {
        cut_pairs: 2.0,
        ..settings
    };
    assert_eq!(
        field(&bad, ExtrapolationSettings::default()),
        "corr.pno.cut_pairs"
    );
    let published = ExtrapolationSettings::default();
    assert!(same(published.cut_pno_loose, 1e-6));
    assert!(same(published.cut_pno_tight, 1e-7));
    assert!(same(published.factor, 1.5));
    assert_eq!(ctx.memory().used(), 0);
}

/// The factorised reference with the SCF's canonical orbital energies
/// asserted as the mean field.
fn factorised<'a>(
    mol: &'a Molecular,
    vectors: &'a cholesky::Cholesky,
) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_cholesky(vectors, 1e-12),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    }
}

#[test]
fn the_domain_route_extrapolates_its_own_single_runs() {
    let ctx = Ctx::new();
    let system = water(&ctx, "6-31G");
    let mol = &system.mol;
    let vectors =
        cholesky::decompose(&ctx, &mol.eri, mol.coefficients.rows(), 1e-12).expect("cholesky");
    let reference = factorised(mol, &vectors);
    let localization = system.foster_boys();
    let (loose, tight) = (1e-5, 1e-6);
    let schedule = points(loose, tight, DEFAULT_FACTOR);
    let settings = converged(PnoSettings {
        cut_pairs: 0.0,
        ..PnoSettings::default()
    });
    // The domain route: two whole calculations, each the single one.
    let domains = DomainSettings {
        pno: PnoSettings {
            cut_pairs: 1e-4,
            ..settings
        },
        ..DomainSettings::preset(Preset::Normal)
    };
    let domains_at = |cut: f64| DomainSettings {
        pno: PnoSettings {
            cut_pno: cut,
            ..domains.pno
        },
        ..domains
    };
    let data = local_data(&system);
    let got = extrapolation::run(
        &ctx,
        &reference,
        &localization,
        &data,
        &domains,
        &DomainCriterion::Mulliken,
        &schedule,
    )
    .expect("domain");
    for (component, cut) in [(&got.loose, loose), (&got.tight, tight)] {
        let alone =
            domain::run(&ctx, &reference, &localization, &data, &domains_at(cut)).expect("single");
        assert!(same(component.correlation, alone.correlation));
        assert!(same(component.ccsd_correlation, alone.ccsd_correlation));
        assert_eq!(component.orbital_domains, alone.orbital_domains);
        assert!(same(component.settings.pno.cut_pno, cut));
    }
    let e = &got.extrapolation;
    the_published_form_and_its_account(e, &got.loose, &got.tight);
    for (factor, alone) in [(0.0, &got.loose), (1.0, &got.tight)] {
        let limit =
            extrapolation::extrapolate(&points(loose, tight, factor), &got.loose, &got.tight)
                .expect("limit");
        assert!(same(limit.correlation, alone.correlation));
    }
    // A refusal about the extrapolation comes before the first calculation.
    let error = extrapolation::run(
        &ctx,
        &reference,
        &localization,
        &data,
        &domains,
        &DomainCriterion::Mulliken,
        &points(tight, loose, 1.5),
    )
    .expect_err("swapped");
    assert!(matches!(
        &error,
        QError::InvalidInput { field, .. } if field == "corr.pno.extrapolation.cut_pno_tight"
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_local_fit_route_extrapolates_its_own_single_runs() {
    const AUXILIARY: &str = "cc-pVDZ-RIFIT";
    let ctx = Ctx::new();
    let atoms = water_atoms([0.0; 3]);
    let mol = molecule(&atoms, 0);
    let orbital = BasisSet::build("6-31G", &mol).expect("basis");
    let auxiliary = BasisSet::build(AUXILIARY, &mol).expect("auxiliary");
    let system = local(&ctx, &mol, "6-31G");
    let raw = df::three_centre(&ctx, &orbital, &auxiliary).expect("three-centre");
    let reference = FittedReference {
        core_hamiltonian: &system.mol.core,
        overlap: &system.mol.overlap,
        coefficients: &system.mol.coefficients,
        orbital_energies: &system.mol.orbital_energies,
        alpha: system.mol.occupied,
        beta: system.mol.occupied,
        three_centre: &raw.three,
        metric: &raw.metric,
        auxiliary_atoms: &raw.auxiliary_atoms,
        auxiliary: AUXILIARY,
    };
    let settings = DomainSettings {
        pno: converged(PnoSettings {
            triples: Triples::SemicanonicalTno,
            cut_tno: 1e-7,
            ..PnoSettings::default()
        }),
        ..DomainSettings::preset(Preset::Normal)
    };
    let data = local_data(&system);
    let localization = system.foster_boys();
    let (loose, tight) = (1e-5, 1e-6);
    let got = extrapolation::run_local_fit(
        &ctx,
        &reference,
        &localization,
        &data,
        &settings,
        &DomainCriterion::Mulliken,
        &points(loose, tight, DEFAULT_FACTOR),
    )
    .expect("local fit");
    for (component, cut) in [(&got.loose, loose), (&got.tight, tight)] {
        let at = DomainSettings {
            pno: PnoSettings {
                cut_pno: cut,
                ..settings.pno
            },
            ..settings
        };
        let alone =
            domain::run_local_fit(&ctx, &reference, &localization, &data, &at).expect("single");
        assert!(same(component.correlation, alone.correlation));
    }
    let e = &got.extrapolation;
    let total = got.loose.correlation + 1.5 * (got.tight.correlation - got.loose.correlation);
    assert!((e.correlation - total).abs() < 1e-14);
    assert_eq!(e.evidence, Evidence::Heuristic);
    // Canonical triples are refused by the route itself, as for one run.
    let canonical = DomainSettings {
        pno: PnoSettings {
            triples: Triples::Canonical,
            ..settings.pno
        },
        ..settings
    };
    let error = extrapolation::run_local_fit(
        &ctx,
        &reference,
        &localization,
        &data,
        &canonical,
        &DomainCriterion::Mulliken,
        &ExtrapolationSettings::default(),
    )
    .expect_err("canonical triples");
    assert!(matches!(error, QError::Unsupported { .. }));
}
