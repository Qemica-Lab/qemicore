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

#[test]
fn a_pair_gives_the_plain_reference_to_the_bit_and_the_second_state_by_a_shorter_path() {
    /// A fixed one-electron potential as a Fock term: `E = Tr(P V)`, `F = V`.
    /// The term a second field of a pair carries and its reference does not.
    struct Potential(Matrix<f64>);

    impl FockContribution for Potential {
        fn name(&self) -> &'static str {
            "test-potential"
        }

        fn evaluate(
            &self,
            _ctx: &Ctx,
            density: &crate::fock::Density<'_>,
        ) -> Result<crate::fock::Evaluated> {
            let total = density.total()?;
            Ok(crate::fock::Evaluated {
                energy: crate::driver::trace_product(&total, &self.0),
                fock: Some(crate::fock::Contribution::Restricted(self.0.clone())),
            })
        }
    }

    /// A smooth symmetric perturbation of the size a continuum's is.
    fn potential(nbf: usize) -> Potential {
        let mut v = Matrix::zeros(nbf, nbf);
        for i in 0..nbf {
            for j in 0..=i {
                let value = 0.02 * ((i * 3 + j * 5) % 7) as f64 / 7.0 - 0.01;
                v.set(i, j, value);
                v.set(j, i, value);
            }
        }
        Potential(v)
    }

    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let reference_ctx = ctx.child("reference");
    let settings = ScfSettings::default();

    let mol = water();
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = potential(basis.n_functions());
    let (reference, second) = rhf_after_reference(
        &ctx,
        &reference_ctx,
        &mol,
        &basis,
        &engine,
        settings,
        None,
        Some(&term),
    )
    .expect("pair");
    // The reference is the plain driver's, whatever follows it.
    let plain = crate::rhf::run_with(&reference_ctx, &mol, &basis, &engine, settings, None)
        .expect("plain reference");
    same_rhf(&plain, &reference);
    // The second state is its term's own, reached from the reference.
    let alone = crate::rhf::run_with(&ctx, &mol, &basis, &engine, settings, Some(&term))
        .expect("plain second");
    assert!(
        (second.result.energy_total - alone.energy_total).abs() < 1e-9,
        "{} against {}",
        second.result.energy_total,
        alone.energy_total
    );
    assert!(
        second.result.iterations < alone.iterations,
        "{} iterations from the reference, {} from the guess",
        second.result.iterations,
        alone.iterations
    );
    assert_eq!(second.records.len(), 1);
    assert_eq!(second.records[0].outcome, Outcome::Accepted);
    assert_eq!(second.records[0].provider.id, ReferenceOrbitals::ID);

    let mol = lithium();
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = potential(basis.n_functions());
    let (reference, second) = uhf_after_reference(
        &ctx,
        &reference_ctx,
        &mol,
        &basis,
        &engine,
        settings,
        None,
        Some(&term),
    )
    .expect("pair");
    let plain = crate::uhf::run_with(&reference_ctx, &mol, &basis, &engine, settings, None)
        .expect("plain reference");
    assert_eq!(
        plain.energy_total.to_bits(),
        reference.energy_total.to_bits()
    );
    assert_eq!(plain.iterations, reference.iterations);
    assert_eq!(
        plain.alpha.density.as_slice(),
        reference.alpha.density.as_slice()
    );
    let alone = crate::uhf::run_with(&ctx, &mol, &basis, &engine, settings, Some(&term))
        .expect("plain second");
    assert!((second.result.energy_total - alone.energy_total).abs() < 1e-9);
    assert!(second.result.iterations <= alone.iterations);
    assert_eq!(second.records[0].outcome, Outcome::Accepted);
}
