use qemicore_common::QError;
use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Point};

use super::*;
use crate::driver::{ScfSettings, prepare};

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

/// A learned-kind provider whose proposal is whatever the closure makes.
struct Dummy<F> {
    identity: ProviderIdentity,
    make: F,
}

impl<F: Fn(&Ctx, &GuessInputs<'_>) -> Result<Guess> + Send + Sync> Dummy<F> {
    fn new(make: F) -> Self {
        let card = ModelCard {
            schema: MODEL_CARD_SCHEMA.into(),
            model_id: "test.dummy/1".into(),
            weights_hash: "0".repeat(64),
            runtime: "test closure".into(),
            training_data: "none".into(),
            validity_domain: vec!["this test".into()],
            out_of_distribution: "not measured".into(),
            fallback_conditions: vec!["never-worse refusal".into(), "provider error".into()],
            deterministic_default: id(InitialGuess::Sad).into(),
            detail_schema: None,
        };
        Self {
            identity: ProviderIdentity {
                id: "test.dummy".into(),
                version: "1".into(),
                kind: ProviderKind::Learned,
                model_card: Some(card.reference().expect("card")),
            },
            make,
        }
    }
}

impl<F: Fn(&Ctx, &GuessInputs<'_>) -> Result<Guess> + Send + Sync> InitialGuessProvider
    for Dummy<F>
{
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        (self.make)(ctx, inputs)
    }
}

fn with_inputs(test: impl FnOnce(&Ctx, &GuessInputs<'_>)) {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let prep = prepare(&ctx, &mol, &basis, &engine, ScfSettings::default(), 5).expect("prep");
    let inputs = GuessInputs {
        mol: &mol,
        basis: &basis,
        engine: &engine,
        h_core: &prep.h_core,
        overlap: &prep.overlap,
        x: &prep.x,
        occ: mol.occupation().expect("occ"),
    };
    test(&ctx, &inputs);
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn every_default_is_the_old_function_bit_for_bit() {
    with_inputs(|ctx, inputs| {
        for guess in [InitialGuess::Core, InitialGuess::Gwh, InitialGuess::Sad] {
            let (alpha, beta) = initial_density(
                ctx,
                guess,
                inputs.mol,
                inputs.basis,
                inputs.engine,
                inputs.h_core,
                inputs.overlap,
                inputs.x,
                inputs.occ,
            )
            .expect("old");
            let seeded = seed(ctx, guess, inputs).expect("seed");
            assert_eq!(bits(&seeded.alpha), bits(&alpha), "{guess:?}");
            assert_eq!(bits(&seeded.beta), bits(&beta), "{guess:?}");
            let default = Deterministic::new(guess);
            let out = recorded(ctx, &default, guess, inputs).expect("recorded");
            assert_eq!(out.record().outcome, Outcome::Default);
            assert_eq!(out.record().provider.id, id(guess));
            assert_eq!(bits(&out.value().alpha), bits(&alpha), "{guess:?}");
        }
    });
}

#[test]
fn another_admissible_guess_is_accepted_and_the_default_kept_on_record() {
    with_inputs(|ctx, inputs| {
        let provider =
            Dummy::new(|ctx: &Ctx, inputs: &GuessInputs<'_>| seed(ctx, InitialGuess::Gwh, inputs));
        let out = recorded(ctx, &provider, InitialGuess::Sad, inputs).expect("recorded");
        assert_eq!(
            out.record().outcome,
            Outcome::Accepted,
            "{:?}",
            out.record()
        );
        let gwh = seed(ctx, InitialGuess::Gwh, inputs).expect("gwh");
        assert_eq!(bits(&out.value().alpha), bits(&gwh.alpha));
        let overridden = out
            .record()
            .deterministic
            .as_ref()
            .expect("default on record");
        let sad = seed(ctx, InitialGuess::Sad, inputs).expect("sad");
        assert_eq!(
            overridden["alpha_hash"],
            InputHash::new(DecisionSite::InitialGuess)
                .floats(sad.alpha.as_slice())
                .finish()
                .to_hex()
        );
    });
}

#[test]
fn a_bad_guess_is_refused_and_the_default_used() {
    with_inputs(|ctx, inputs| {
        let sad = seed(ctx, InitialGuess::Sad, inputs).expect("sad");
        // Twice the electrons: a density, but not this molecule's.
        let doubled = Dummy::new(|ctx: &Ctx, inputs: &GuessInputs<'_>| {
            let g = seed(ctx, InitialGuess::Gwh, inputs)?;
            Ok(Guess {
                alpha: g.alpha.axpy(1.0, &g.alpha)?,
                beta: g.beta.axpy(1.0, &g.beta)?,
            })
        });
        let out = recorded(ctx, &doubled, InitialGuess::Sad, inputs).expect("recorded");
        assert!(
            matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("electrons")),
            "{:?}",
            out.record()
        );
        assert!(out.record().proposal.is_some());
        assert_eq!(bits(&out.value().alpha), bits(&sad.alpha));
        // Not a density at all.
        let broken = Dummy::new(|_: &Ctx, inputs: &GuessInputs<'_>| {
            let n = inputs.overlap.rows();
            let mut alpha = Matrix::zeros(n, n);
            alpha.set(0, 1, f64::NAN);
            Ok(Guess {
                beta: alpha.clone(),
                alpha,
            })
        });
        let out = recorded(ctx, &broken, InitialGuess::Sad, inputs).expect("recorded");
        assert!(
            matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("finite"))
        );
        assert_eq!(bits(&out.value().beta), bits(&sad.beta));
    });
}

#[test]
fn a_failing_provider_falls_back() {
    with_inputs(|ctx, inputs| {
        let failing = Dummy::new(|_: &Ctx, _: &GuessInputs<'_>| {
            Err(QError::Numeric {
                operation: "dummy".into(),
                message: "out of distribution".into(),
            })
        });
        let out = recorded(ctx, &failing, InitialGuess::Core, inputs).expect("recorded");
        assert!(
            matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "NUMERIC")
        );
        let core = seed(ctx, InitialGuess::Core, inputs).expect("core");
        assert_eq!(bits(&out.value().alpha), bits(&core.alpha));
        assert_eq!(out.record().default_provider, id(InitialGuess::Core));
    });
}
