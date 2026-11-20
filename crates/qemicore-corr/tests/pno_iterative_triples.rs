//! `(T1)`: triples in triple natural orbitals with the occupied Fock
//! coupling solved iteratively. With complete spaces it is canonical `(T)`
//! in localised orbitals — where `(T0)` is not — on the domain code with a
//! local fit; what it adds to `(T0)` at the standard thresholds is measured
//! on small chains.

mod cc_support;
mod pno_support;

use cc_support::{Molecular, molecule};
use pno_support::{Local, converged, local, water_atoms};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainResult, DomainSettings, DomainTruncationSource, FittedReference, LocalData,
};
use qemicore_corr::cc::pno::{
    PnoSettings, Preset, TNO_TRUNCATION_FRACTION, Triples, TriplesReport,
};
use qemicore_corr::mp2::Fitting;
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

/// Domain settings at a preset (or untruncated), tightly converged, with
/// the given triples and `T_CutTNO`.
fn settings(preset: Option<Preset>, triples: Triples, cut_tno: f64) -> DomainSettings {
    let base = preset.map_or_else(DomainSettings::untruncated, DomainSettings::preset);
    DomainSettings {
        pno: converged(PnoSettings {
            triples,
            cut_tno,
            ..base.pno
        }),
        ..base
    }
}

fn with_triples(settings: &DomainSettings, triples: Triples) -> DomainSettings {
    DomainSettings {
        pno: PnoSettings {
            triples,
            ..settings.pno
        },
        ..*settings
    }
}

fn report(result: &DomainResult) -> TriplesReport {
    result.triples.expect("triples")
}

/// The domain code with a local fit, water/6-31G frozen core, Foster–Boys,
/// every threshold zero: `(T1)` equals canonical `(T)` evaluated on the
/// same amplitudes through the global fit of the same integrals (the two
/// fits agree to rounding with complete fitting domains), `(T0)` does not.
#[test]
fn on_the_domain_path_with_complete_spaces_t1_is_canonical_t() {
    let ctx = Ctx::new();
    let water = system(&ctx, &water_atoms([0.0; 3]), "6-31G");
    let mol = &water.local.mol;
    let data = local_data(&water.local);
    let mut t1 = settings(None, Triples::IterativeTno, 0.0);
    t1.pno.frozen_core = Some(1);
    let localization = water.local.foster_boys();
    let local =
        domain::run_local_fit(&ctx, &fitted(mol, &water), &localization, &data, &t1).expect("(T1)");
    let t0 = domain::run_local_fit(
        &ctx,
        &fitted(mol, &water),
        &localization,
        &data,
        &with_triples(&t1, Triples::SemicanonicalTno),
    )
    .expect("(T0)");
    let canonical = domain::run(
        &ctx,
        &global(mol, &water),
        &localization,
        &data,
        &with_triples(&t1, Triples::Canonical),
    )
    .expect("canonical (T)");
    let (r1, r0, want) = (report(&local), report(&t0), report(&canonical).correction);
    println!(
        "water/6-31G Foster-Boys, local fit, complete spaces: (T1) {:.12} in {} updates, \
         (T0) {:.12}, canonical (T) {want:.12}; (T1) - (T) {:+.1e}, (T0) - (T) {:+.2e}; \
         {} triple multiply-adds",
        r1.correction,
        r1.iterations,
        r0.correction,
        r1.correction - want,
        r0.correction - want,
        local.work.triples
    );
    assert!((r1.correction - want).abs() < 1e-9);
    assert!((r0.correction - want).abs() > 1e-2 * want.abs());
    assert!((r1.semicanonical.expect("first") - r0.correction).abs() < 1e-11);
    assert!(local.work.triples > t0.work.triples);
    assert_eq!(ctx.memory().used(), 0);
}

/// What the occupied coupling adds at the standard thresholds, measured on
/// the local-fit path: `(T1)`, `(T0)` and canonical `(T)` of the same
/// truncated amplitudes (global fit) on chains of hydrogen molecules and
/// water, 6-31G, Foster–Boys, Normal, `T_CutTNO = 1e-7`. Printed; the one
/// assertion is that solving the coupling moves the correction towards the
/// canonical expression on the same amplitudes.
#[test]
fn t1_minus_t0_on_small_systems_at_normal_thresholds() {
    let ctx = Ctx::new();
    let cases = [
        ("(H2)4", chain(4)),
        ("(H2)6", chain(6)),
        ("water", water_atoms([0.0; 3])),
    ];
    for (name, atoms) in cases {
        let system = system(&ctx, &atoms, "6-31G");
        let mol = &system.local.mol;
        let data = local_data(&system.local);
        let localization = system.local.foster_boys();
        let t1 = settings(Some(Preset::Normal), Triples::IterativeTno, 1e-7);
        let one = domain::run_local_fit(&ctx, &fitted(mol, &system), &localization, &data, &t1)
            .expect("(T1)");
        let canonical = domain::run(
            &ctx,
            &global(mol, &system),
            &localization,
            &data,
            &with_triples(&t1, Triples::Canonical),
        )
        .expect("canonical (T)");
        let r = report(&one);
        let (t0, want) = (
            r.semicanonical.expect("first"),
            report(&canonical).correction,
        );
        println!(
            "{name}/6-31G Normal: (T1) {:.9}, (T0) {t0:.9}, (T1) - (T0) {:+.2e} ({:+.1} %), \
             canonical (T) of the same amplitudes {want:.9}: (T1) off by {:+.1e}, (T0) by \
             {:+.1e}; {} triples ({} skipped), spaces {:?}, {} updates, largest f_ij {:.3}",
            r.correction,
            r.correction - t0,
            100.0 * (r.correction - t0) / t0,
            r.correction - want,
            t0 - want,
            r.evaluated,
            r.skipped,
            r.spaces,
            r.iterations,
            r.neglected_fock
        );
        assert!((r.correction - want).abs() < (t0 - want).abs(), "{name}");
    }
}

/// Triples are prepared one per task and the iterate of each written from
/// the previous one, every sum serial: the `(T1)` result and its counters
/// are bitwise the same on one and four threads. The account budgets the
/// triple-natural-orbital truncation and not the `(T0)` neglect.
#[test]
fn t1_is_thread_independent_and_accounts_for_the_tno_truncation_only() {
    let ctx = Ctx::new();
    let system = system(&ctx, &chain(4), "6-31G");
    let settings = settings(Some(Preset::Normal), Triples::IterativeTno, 1e-7);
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
    assert_eq!(one.triples, four.triples);
    assert_eq!(one.work, four.work);
    let r = report(&one);
    let term = one
        .truncation
        .iter()
        .find(|term| term.source == DomainTruncationSource::Triples)
        .expect("triples term");
    assert!(term.note.contains("triple natural orbital truncation"));
    assert!(!term.note.contains("neglected occupied Fock"));
    assert!(term.uncertainty >= TNO_TRUNCATION_FRACTION * r.correction.abs());
    assert_eq!(ctx.memory().used(), 0);
}
