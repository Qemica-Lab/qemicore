//! The pair-density guess (version 3) against its committed weights: the
//! file refits from its own records bit for bit, a version-2 file is
//! refused by name, the guess is accepted where its benchmark admitted it
//! and converges to SAD's energy, it is refused everywhere else, and its
//! measured benefit is what the card says and no more.

use std::sync::OnceLock;

use qemicore_ai::model;
use qemicore_ai::pair_density::{self, Class, PairDensityGuess};
use qemicore_ai::training::{iterate, iterate_spin};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::{Prepared, prepare};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::guess::provider::{GuessInputs, InitialGuessProvider, seed};
use qemicore_scf::{ScfSettings, rhf};

/// The committed provider, loaded (and so refitted) once for every test.
fn provider() -> &'static PairDensityGuess {
    static LOADED: OnceLock<PairDensityGuess> = OnceLock::new();
    LOADED.get_or_init(|| PairDensityGuess::committed(&Ctx::new()).expect("weights"))
}

/// The (basis, class) combinations the committed benchmark admitted: the
/// envelope, as `models/README.md` states it. A regeneration that changes
/// this list changes the provider's reach and must change the documents.
const ADMITTED: &[(&str, Class)] = &[
    ("STO-3G", Class::Neutral),
    ("6-31G", Class::Neutral),
    ("6-31G", Class::Ion),
    ("6-31G*", Class::Neutral),
    ("6-31G*", Class::Ion),
    ("def2-SVP", Class::Ion),
    ("cc-pVDZ", Class::Neutral),
    ("cc-pVDZ", Class::Ion),
];

fn molecule(name: &str, scale: f64) -> Molecule {
    pair_density::molecules(scale)
        .expect("molecules")
        .into_iter()
        .chain(pair_density::held_out_molecules(scale).expect("held out"))
        .find(|(n, _)| n.split('@').next() == Some(name))
        .expect("molecule")
        .1
}

struct Setup {
    mol: Molecule,
    basis: BasisSet,
    engine: MdEngine,
    prep: Prepared,
}

fn setup(ctx: &Ctx, mol: Molecule, basis: &str) -> Setup {
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let occ = mol.occupation().expect("occupation");
    let prep = prepare(
        ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        occ.alpha,
    )
    .expect("prep");
    Setup {
        mol,
        basis,
        engine,
        prep,
    }
}

impl Setup {
    fn inputs(&self) -> GuessInputs<'_> {
        GuessInputs {
            mol: &self.mol,
            basis: &self.basis,
            engine: &self.engine,
            h_core: &self.prep.h_core,
            overlap: &self.prep.overlap,
            x: &self.prep.x,
            occ: self.mol.occupation().expect("occupation"),
        }
    }
}

#[test]
fn the_committed_weights_refit_from_their_records_bit_for_bit() {
    let ctx = Ctx::new();
    // The file keeps the records and a hash of the weights they give; every
    // basis refits to that hash, and resealing gives the same bytes.
    let provider = provider();
    provider.model().verify(&ctx).expect("every basis refits");
    let resealed = model::seal(provider.model(), pair_density::SCHEMA).expect("seal");
    assert!(
        resealed == pair_density::COMMITTED,
        "the committed file is not its own model resealed"
    );
    assert_eq!(provider.model().version, pair_density::VERSION);
    for basis in &provider.model().bases {
        assert!(
            !provider
                .model()
                .groups(&ctx, &basis.basis)
                .expect("groups")
                .is_empty()
        );
    }
    // A record altered by one unit, under a fresh content hash, loads (the
    // weights are not in the file) and is refused where it is used: one
    // basis is enough to show it.
    let mut altered: pair_density::PairDensityModel =
        model::open(pair_density::COMMITTED, pair_density::SCHEMA)
            .expect("open")
            .0;
    altered.bases.truncate(1);
    let basis = altered.bases[0].basis.clone();
    assert!(altered.groups(&ctx, &basis).is_ok(), "untouched, it refits");
    let mut altered: pair_density::PairDensityModel =
        model::open(pair_density::COMMITTED, pair_density::SCHEMA)
            .expect("open")
            .0;
    altered.bases.truncate(1);
    altered.bases[0].records[0].pairs[0] += 1;
    let loaded = PairDensityGuess::from_model(&ctx, altered).expect("loads");
    let error = loaded
        .model()
        .groups(&ctx, &basis)
        .expect_err("altered record");
    assert!(
        error.to_string().contains("not what their records give"),
        "{error}"
    );
    assert!(loaded.model().verify(&ctx).is_err());
    // And so it proposes nothing: SAD runs.
    let s = setup(&ctx, molecule("H2O", 1.05), &basis);
    let out = loaded.recorded(&ctx, &s.inputs()).expect("recorded");
    assert!(matches!(
        out.record().outcome,
        Outcome::ProviderError { .. }
    ));
    assert_eq!(
        out.value(),
        &seed(&ctx, InitialGuess::Sad, &s.inputs()).expect("sad")
    );
}

#[test]
fn a_version_two_file_is_refused_by_name() {
    let ctx = Ctx::new();
    let old = format!(
        "{{\"schema\":\"{}\",\"hash\":\"0\",\"model\":{{}}}}\n",
        pair_density::SCHEMA_V2
    );
    let error = PairDensityGuess::from_json(&ctx, &old).expect_err("version 2");
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(
        text.contains("version-2") && text.contains(pair_density::SCHEMA),
        "{text}"
    );
}

#[test]
fn the_card_states_the_six_things_and_the_version() {
    let provider = provider();
    let card = provider.card();
    let (_, hash): (pair_density::PairDensityModel, String) =
        model::open(pair_density::COMMITTED, pair_density::SCHEMA).expect("open");
    assert_eq!(card.weights_hash, hash);
    assert_eq!(card.deterministic_default, "qemicore.scf.guess.sad");
    assert_eq!(card.model_id, pair_density::model_id(pair_density::VERSION));
    assert_eq!(pair_density::VERSION, "v3");
    assert!(card.training_data.contains("benchmark"));
    assert!(card.out_of_distribution.contains("refused"));
    assert!(!card.validity_domain.is_empty() && !card.fallback_conditions.is_empty());
    // Every class of every basis is on the card with its verdict.
    for basis in &provider.model().bases {
        for range in &basis.ranges {
            let verdict = if basis.admission(range.class).is_some_and(|a| a.admitted) {
                "(admitted)"
            } else {
                "refused)"
            };
            let line = format!("{}, {} ", basis.basis, range.class.name());
            assert!(
                card.validity_domain
                    .iter()
                    .any(|v| v.starts_with(&line) && v.contains(verdict)),
                "{line}"
            );
        }
    }
    assert_eq!(provider.identity().kind, ProviderKind::Learned);
    assert_eq!(provider.identity().version, pair_density::VERSION);
    assert!(provider.model().provenance.is_none());
}

/// A training molecule of each class at a held-out scaling.
fn example(class: Class) -> &'static str {
    match class {
        Class::Neutral => "H2O",
        Class::Ion => "H3O+",
        Class::Open => "OH[2]",
    }
}

#[test]
fn an_admitted_molecule_is_accepted_and_converges_to_the_sad_energy() {
    let ctx = Ctx::new();
    let provider = provider();
    assert!(!ADMITTED.is_empty());
    for &(basis, class) in ADMITTED {
        let name = example(class);
        let s = setup(&ctx, molecule(name, 1.05), basis);
        let out = provider.recorded(&ctx, &s.inputs()).expect("recorded");
        let record = out.record();
        assert_eq!(
            record.outcome,
            Outcome::Accepted,
            "{name}/{basis}: {record:?}"
        );
        assert_eq!(
            record.provider.model_card,
            Some(provider.card().reference().expect("reference"))
        );
        let occ = s.mol.occupation().unwrap();
        let sad = seed(&ctx, InitialGuess::Sad, &s.inputs()).expect("sad");
        let (e_learned, e_sad) = if occ.alpha == occ.beta {
            let total = |g: &qemicore_scf::guess::Guess| g.alpha.axpy(1.0, &g.beta).unwrap();
            (
                iterate(&ctx, &s.prep, occ.alpha, &total(out.value()))
                    .expect("learned")
                    .0,
                iterate(&ctx, &s.prep, occ.alpha, &total(&sad))
                    .expect("sad")
                    .0,
            )
        } else {
            let run = |g: &qemicore_scf::guess::Guess| {
                iterate_spin(&ctx, &s.prep, occ, [&g.alpha, &g.beta])
                    .expect("uhf")
                    .0
            };
            (run(out.value()), run(&sad))
        };
        assert!(
            (e_learned - e_sad).abs() < 1e-9,
            "{name}/{basis}: {e_learned} {e_sad}"
        );
        if class == Class::Neutral && basis == "STO-3G" {
            let production =
                rhf::run(&ctx, &s.mol, &s.basis, &s.engine, ScfSettings::default()).expect("rhf");
            assert!((e_learned - production.energy_total).abs() < 1e-8, "{name}");
        }
    }
}

#[test]
fn outside_the_envelope_sad_runs() {
    let ctx = Ctx::new();
    let provider = provider();
    let diatomic = |a: &str, b: &str, r: f64, charge: i32, mult: u32| {
        Molecule::new(
            vec![
                Atom::new(a, Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new(b, Point::bohr(0.0, 0.0, r)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap()
    };
    let mut cation = molecule("H2O", 1.0);
    cation.charge = 1;
    cation.multiplicity = 2;
    for (mol, basis, why) in [
        // An element no record holds, and a pair never seen bonded.
        (diatomic("Ne", "Ne", 5.8, 0, 1), "STO-3G", "element"),
        (diatomic("Mg", "O", 3.3, 0, 1), "STO-3G", "never seen"),
        // A bond compressed past its training minimum.
        (molecule("H2O", 0.7), "STO-3G", "shorter"),
        // A basis with no model.
        (molecule("H2O", 1.0), "def2-TZVP", "basis"),
        // A charged open shell, a dication, a quartet.
        (cation, "STO-3G", "charged open-shell"),
        (diatomic("C", "O", 2.13, 2, 1), "6-31G", "charge 2"),
        (diatomic("C", "H", 2.12, 0, 4), "6-31G", "multiplicity 4"),
    ] {
        let s = setup(&ctx, mol, basis);
        let out = provider.recorded(&ctx, &s.inputs()).expect("recorded");
        match &out.record().outcome {
            Outcome::ProviderError { code, message } => {
                assert_eq!(code, "UNSUPPORTED", "{why}");
                assert!(message.contains(why), "{why}: {message}");
            }
            other => panic!("{why}: {other:?}"),
        }
        let sad = seed(&ctx, InitialGuess::Sad, &s.inputs()).expect("sad");
        assert_eq!(out.value(), &sad, "{why}");
    }
    // A class the benchmark did not admit in a basis is refused there, and
    // the refusal says what was measured; an admitted one is not.
    for basis in &provider.model().bases {
        for class in Class::ALL {
            let mol = molecule(example(class), 1.05);
            let built = BasisSet::build(&basis.basis, &mol).unwrap();
            let verdict = provider.model().admits(&mol, &built);
            if ADMITTED.contains(&(basis.basis.as_str(), class)) {
                assert!(verdict.is_ok(), "{} {class:?}: {verdict:?}", basis.basis);
            } else {
                let text = verdict.expect_err("refused").to_string();
                assert!(
                    text.contains("not admitted") || text.contains("not trained"),
                    "{} {class:?}: {text}",
                    basis.basis
                );
            }
        }
    }
}

/// The committed benchmark, asserted only as far as it was measured: see
/// `models/README.md` for the figures. The envelope is the acceptance rule
/// applied to the stored comparisons, nothing more and nothing less.
#[test]
fn the_envelope_is_what_was_measured() {
    let provider = provider();
    let own = format!("learned:{}", pair_density::VERSION);
    let mut admitted = Vec::new();
    for basis in &provider.model().bases {
        assert!(!basis.benchmark.is_empty() && !basis.probes.is_empty());
        assert_eq!(
            basis.admissions,
            pair_density::admissions(&basis.benchmark, &own),
            "{}",
            basis.basis
        );
        for admission in &basis.admissions {
            let cases: Vec<_> = basis
                .benchmark
                .iter()
                .filter(|c| c.class == admission.class)
                .collect();
            assert_eq!(cases.len(), admission.cases);
            if !admission.admitted {
                continue;
            }
            admitted.push((basis.basis.as_str(), admission.class));
            // Admitted: on no held-out case more Fock builds than SAD's,
            // every converged energy SAD's, fewer on average. Recorded,
            // not promised beyond this benchmark.
            assert!(admission.learned < admission.sad, "{}", basis.basis);
            // The starting density is closer than SAD's, on average.
            let owned: Vec<_> = cases.iter().map(|c| (*c).clone()).collect();
            let (_, sad_error, _, _) = pair_density::summary(&owned, "sad").unwrap();
            let (_, error, _, _) = pair_density::summary(&owned, &own).unwrap();
            assert!(error < sad_error, "{}: {error} vs {sad_error}", basis.basis);
            for c in cases {
                let start = |g: &str| c.starts.iter().find(|s| s.guess == g).unwrap();
                let (sad, mine) = (start("sad"), start(&own));
                assert!(
                    mine.iterations.unwrap() <= sad.iterations.unwrap(),
                    "{}",
                    c.id
                );
                assert!(mine.shift.abs() < 1e-7, "{}", c.id);
            }
        }
    }
    assert_eq!(admitted, ADMITTED);
}
