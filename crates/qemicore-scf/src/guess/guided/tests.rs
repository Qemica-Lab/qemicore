use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{ProviderIdentity, ProviderKind};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Point};

use super::*;
use crate::guess::InitialGuess;
use crate::guess::provider::{Deterministic, id};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 1.4309, -0.8867)).expect("H"),
            Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water")
}

fn lithium() -> Molecule {
    Molecule::new(
        vec![Atom::new("Li", Point::bohr(0.0, 0.0, 0.0)).expect("Li")],
        0,
        2,
    )
    .expect("Li")
}

/// An external provider proposing one deterministic guess under its own
/// name, with a card, so the boundary judges it rather than running it as
/// the default.
struct Proposing {
    identity: ProviderIdentity,
    inner: Deterministic,
}

impl Proposing {
    fn new(guess: InitialGuess) -> Self {
        let card = ModelCard {
            schema: MODEL_CARD_SCHEMA.into(),
            model_id: "test.proposing/1".into(),
            weights_hash: "0".repeat(64),
            runtime: "a deterministic guess under another name".into(),
            training_data: "none".into(),
            validity_domain: vec!["this test".into()],
            out_of_distribution: "not measured".into(),
            fallback_conditions: vec!["never-worse refusal".into(), "SCF_NO_CONV".into()],
            deterministic_default: id(InitialGuess::Sad).into(),
            detail_schema: None,
        };
        Self {
            identity: ProviderIdentity {
                id: "test.proposing".into(),
                version: "1".into(),
                kind: ProviderKind::External,
                model_card: Some(card.reference().expect("card")),
            },
            inner: Deterministic::new(guess),
        }
    }
}

impl InitialGuessProvider for Proposing {
    fn identity(&self) -> &qemicore_common::provenance::record::ProviderIdentity {
        &self.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        self.inner.propose(ctx, inputs)
    }
}

fn same_rhf(a: &RhfResult, b: &RhfResult) {
    assert_eq!(a.energy_total.to_bits(), b.energy_total.to_bits());
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(a.density.as_slice(), b.density.as_slice());
    assert_eq!(a.coefficients.as_slice(), b.coefficients.as_slice());
}

#[test]
fn the_default_provider_is_the_plain_driver_bit_for_bit() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let settings = ScfSettings::default();
    let plain = crate::rhf::run_with(&ctx, &mol, &basis, &engine, settings, None).expect("plain");
    let default = Deterministic::new(settings.guess);
    let guided = rhf(&ctx, &mol, &basis, &engine, settings, None, &default).expect("guided");
    same_rhf(&plain, &guided.result);
    assert_eq!(guided.records.len(), 1);
    assert_eq!(guided.records[0].outcome, Outcome::Default);

    let plain = crate::uhf::run_with(&ctx, &mol, &basis, &engine, settings, None).expect("plain");
    let guided = uhf(&ctx, &mol, &basis, &engine, settings, None, &default).expect("guided");
    assert_eq!(
        plain.energy_total.to_bits(),
        guided.result.energy_total.to_bits()
    );
    assert_eq!(plain.iterations, guided.result.iterations);
    assert_eq!(guided.records[0].outcome, Outcome::Default);

    let mol = lithium();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let plain = crate::rohf::run(&ctx, &mol, &basis, &engine, settings).expect("plain");
    let guided = rohf(&ctx, &mol, &basis, &engine, settings, &default).expect("guided");
    assert_eq!(
        plain.energy_total.to_bits(),
        guided.result.energy_total.to_bits()
    );
    assert_eq!(plain.iterations, guided.result.iterations);
    assert_eq!(
        plain.density_alpha.as_slice(),
        guided.result.density_alpha.as_slice()
    );
}

#[test]
fn an_accepted_start_that_does_not_converge_is_run_again_from_the_default() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let sad = ScfSettings::default();
    let core = ScfSettings {
        guess: InitialGuess::Core,
        ..sad
    };
    // The core Hamiltonian is the worse start for water: more iterations
    // than SAD's. A ceiling at SAD's count fails it and admits SAD.
    let from_sad = crate::rhf::run_with(&ctx, &mol, &basis, &engine, sad, None).expect("sad");
    let from_core = crate::rhf::run_with(&ctx, &mol, &basis, &engine, core, None).expect("core");
    assert!(
        from_core.iterations > from_sad.iterations,
        "core {} vs SAD {}",
        from_core.iterations,
        from_sad.iterations
    );
    let ceiling = ScfSettings {
        max_iterations: from_sad.iterations,
        ..sad
    };
    let plain = crate::rhf::run_with(&ctx, &mol, &basis, &engine, ceiling, None).expect("plain");
    let provider = Proposing::new(InitialGuess::Core);
    let guided = rhf(&ctx, &mol, &basis, &engine, ceiling, None, &provider).expect("guided");
    same_rhf(&plain, &guided.result);
    assert_eq!(guided.records.len(), 2, "{:#?}", guided.records);
    assert_eq!(guided.records[0].outcome, Outcome::Accepted);
    let Outcome::Refused { reason } = &guided.records[1].outcome else {
        panic!("{:?}", guided.records[1].outcome);
    };
    assert!(reason.contains("SCF_NO_CONV"), "{reason}");
    assert_eq!(
        guided.records[1].proposal.as_ref(),
        Some(&guided.records[0].decision)
    );
    assert_eq!(guided.records[1].input_hash, guided.records[0].input_hash);

    // UHF takes the same way back.
    let plain = crate::uhf::run_with(&ctx, &mol, &basis, &engine, ceiling, None).expect("plain");
    let guided = uhf(&ctx, &mol, &basis, &engine, ceiling, None, &provider).expect("guided");
    assert_eq!(
        plain.energy_total.to_bits(),
        guided.result.energy_total.to_bits()
    );
    assert_eq!(guided.records.len(), 2);
}

#[test]
fn a_converging_proposal_is_used_and_recorded_once() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let settings = ScfSettings::default();
    let core = ScfSettings {
        guess: InitialGuess::Core,
        ..settings
    };
    let from_core = crate::rhf::run_with(&ctx, &mol, &basis, &engine, core, None).expect("core");
    let provider = Proposing::new(InitialGuess::Core);
    let guided = rhf(&ctx, &mol, &basis, &engine, settings, None, &provider).expect("guided");
    assert_eq!(guided.records.len(), 1);
    assert_eq!(guided.records[0].outcome, Outcome::Accepted);
    assert!(guided.records[0].deterministic.is_some());
    // The core start under the SAD fallback runs the core start's SCF.
    same_rhf(&from_core, &guided.result);
}
