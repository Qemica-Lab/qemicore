use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_ints::{MdEngine, Screening};
use qemicore_mol::{Atom, Point};
use qemicore_scf::{ScfSettings, rhf};

use super::*;
use crate::active;

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
            Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water")
}

struct Fixture {
    ctx: Ctx,
    mol: Molecule,
    basis: BasisSet,
    engine: MdEngine,
    eri: Vec<f64>,
    scf: RhfResult,
}

fn fixture() -> Fixture {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    Fixture {
        ctx,
        mol,
        basis,
        engine,
        eri,
        scf,
    }
}

impl Fixture {
    fn inputs(&self) -> SelectionInputs<'_> {
        SelectionInputs {
            mol: &self.mol,
            basis: &self.basis,
            engine: &self.engine,
            integrals: Integrals::Dense(&self.eri),
            reference: &self.scf,
        }
    }
}

/// The dispatch the workflow held before the trait, copied verbatim with its
/// settings replaced by the request: what the default must reproduce.
fn previous(f: &Fixture, request: &Request) -> (Matrix<f64>, ActiveSpace, Option<Vec<f64>>) {
    let reference = &f.scf;
    let nmo = reference.coefficients.cols();
    match &request.rule {
        Rule::Avas {
            functions,
            threshold,
        } => {
            let overlap = f
                .engine
                .one_electron(
                    &f.ctx,
                    &f.mol,
                    &f.basis,
                    OneElectronOperator::Overlap,
                    Derivative::Value,
                )
                .expect("s");
            let chosen = active::avas(
                &f.ctx,
                &overlap,
                &reference.coefficients,
                reference.n_occupied,
                functions,
                *threshold,
            )
            .expect("avas");
            (chosen.coefficients, chosen.space, Some(chosen.projections))
        }
        Rule::Natural => {
            let natural = active::natural_orbitals(
                &f.ctx,
                &f.eri,
                &reference.coefficients,
                &reference.orbital_energies,
                reference.n_occupied,
            )
            .expect("natural");
            let space =
                active::by_occupation(&natural, request.electrons, request.orbitals).expect("occ");
            let occupations = space
                .active
                .iter()
                .map(|&k| natural.occupations[k])
                .collect();
            (natural.coefficients, space, Some(occupations))
        }
        Rule::Entropy { fraction } => {
            let natural = active::natural_orbitals(
                &f.ctx,
                &f.eri,
                &reference.coefficients,
                &reference.orbital_energies,
                reference.n_occupied,
            )
            .expect("natural");
            let (space, entropies) = active::by_entropy(&natural, *fraction).expect("entropy");
            (natural.coefficients, space, Some(entropies))
        }
        // The minimal-reference form has no dispatch before the trait either; its own
        // test compares it with the plain rule.
        Rule::AvasMinimal { .. } => panic!("no previous dispatch for a minimal reference"),
        // A pick has no dispatch before the trait: the rule is its function.
        Rule::Picked { orbitals } => {
            let chosen = active::picked(&reference.coefficients, reference.n_occupied, orbitals)
                .expect("picked");
            (chosen.coefficients, chosen.space, None)
        }
        Rule::Window => (
            reference.coefficients.clone(),
            active::window(
                reference.n_occupied,
                nmo,
                request.electrons,
                request.orbitals,
            )
            .expect("window"),
            None,
        ),
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn requests() -> Vec<Request> {
    let sized = |rule| Request {
        electrons: 4,
        orbitals: 4,
        rule,
    };
    vec![
        sized(Rule::Window),
        sized(Rule::Natural),
        sized(Rule::Avas {
            functions: vec![2, 3, 4],
            threshold: 0.2,
        }),
        sized(Rule::Entropy { fraction: 0.1 }),
        // Water / STO-3G has five occupied orbitals: HOMO−1 and the LUMO.
        Request {
            electrons: 2,
            orbitals: 2,
            rule: Rule::Picked {
                orbitals: vec![3, 5],
            },
        },
    ]
}

#[test]
fn every_rule_is_the_previous_dispatch_bit_for_bit() {
    let f = fixture();
    let inputs = f.inputs();
    for request in requests() {
        let (coefficients, space, extra) = previous(&f, &request);
        let chosen = Deterministic::default()
            .select(&f.ctx, &inputs, &request)
            .expect("select");
        let name = request.rule.name();
        assert_eq!(
            bits(chosen.coefficients.as_slice()),
            bits(coefficients.as_slice()),
            "{name}"
        );
        assert_eq!(chosen.space, space, "{name}");
        let extra = extra.map(|v| bits(&v));
        match &request.rule {
            Rule::Avas { .. } | Rule::AvasMinimal { .. } => {
                assert_eq!(chosen.projections.map(|v| bits(&v)), extra);
            }
            Rule::Entropy { .. } => assert_eq!(chosen.entropies.map(|v| bits(&v)), extra),
            Rule::Natural => assert_eq!(chosen.occupations.map(|v| bits(&v)), extra),
            Rule::Window | Rule::Picked { .. } => {
                assert!(chosen.occupations.is_none() && extra.is_none());
            }
        }
        let out = recorded(&f.ctx, &Deterministic::default(), &inputs, &request).expect("rec");
        assert_eq!(out.record().outcome, Outcome::Default, "{name}");
        assert_eq!(
            bits(out.value().coefficients.as_slice()),
            bits(coefficients.as_slice())
        );
    }
}

/// A selector that proposes whatever its closure makes.
/// **A minimal reference that is the working basis is the plain rule.**
///
/// Water in STO-3G: projecting on functions 2–4 of the working basis, or on
/// functions 2–4 of an STO-3G reference laid over it, spans the same atomic
/// orbitals, so both choose the same space with the same overlaps. What the
/// reference adds is that it stays this set when the working basis grows.
#[test]
fn a_minimal_reference_equal_to_the_working_basis_is_the_plain_rule() {
    let f = fixture();
    let inputs = f.inputs();
    let sized = |rule| Request {
        electrons: 0,
        orbitals: 0,
        rule,
    };
    let plain = Deterministic::default()
        .select(
            &f.ctx,
            &inputs,
            &sized(Rule::Avas {
                functions: vec![2, 3, 4],
                threshold: 0.2,
            }),
        )
        .expect("plain");
    let minimal = Deterministic::default()
        .select(
            &f.ctx,
            &inputs,
            &sized(Rule::AvasMinimal {
                basis: "STO-3G".into(),
                functions: vec![2, 3, 4],
                threshold: 0.2,
            }),
        )
        .expect("minimal");
    assert_eq!(minimal.space, plain.space);
    let (a, b) = (
        minimal.projections.expect("projections"),
        plain.projections.expect("projections"),
    );
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-10, "{x} against {y}");
    }
    // A function the reference does not have is refused, not ignored.
    let missing = Deterministic::default().select(
        &f.ctx,
        &inputs,
        &sized(Rule::AvasMinimal {
            basis: "STO-3G".into(),
            functions: vec![99],
            threshold: 0.2,
        }),
    );
    assert!(missing.is_err());
}

struct Dummy<F> {
    identity: ProviderIdentity,
    make: F,
}

impl<F> Dummy<F> {
    fn new(make: F) -> Self {
        let card = ModelCard {
            schema: MODEL_CARD_SCHEMA.into(),
            model_id: "test.selector/1".into(),
            weights_hash: "0".repeat(64),
            runtime: "test closure".into(),
            training_data: "none".into(),
            validity_domain: vec!["this test".into()],
            out_of_distribution: "not measured".into(),
            fallback_conditions: vec!["never-worse refusal".into()],
            deterministic_default: DETERMINISTIC_ID.into(),
            detail_schema: None,
        };
        Self {
            identity: ProviderIdentity {
                id: "test.selector".into(),
                version: "1".into(),
                kind: ProviderKind::Learned,
                model_card: Some(card.reference().expect("card")),
            },
            make,
        }
    }
}

impl<F> ActiveSpaceSelector for Dummy<F>
where
    F: Fn(&Ctx, &SelectionInputs<'_>, &Request) -> Result<Selection> + Send + Sync,
{
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn select(
        &self,
        ctx: &Ctx,
        inputs: &SelectionInputs<'_>,
        request: &Request,
    ) -> Result<Selection> {
        (self.make)(ctx, inputs, request)
    }
}

#[test]
fn another_admissible_space_is_accepted() {
    let f = fixture();
    let inputs = f.inputs();
    // The canonical window where the job asked for natural orbitals.
    let window = Dummy::new(
        |ctx: &Ctx, inputs: &SelectionInputs<'_>, request: &Request| {
            let mut asked = request.clone();
            asked.rule = Rule::Window;
            Deterministic::default().select(ctx, inputs, &asked)
        },
    );
    let natural = &requests()[1];
    let out = recorded(&f.ctx, &window, &inputs, natural).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    assert_eq!(
        out.value().space,
        active::window(5, 7, 4, 4).expect("window")
    );
    assert!(out.record().deterministic.is_some());
}

#[test]
fn a_bad_space_is_refused_and_the_rule_used() {
    let f = fixture();
    let inputs = f.inputs();
    let window = &requests()[0];
    let expected = Deterministic::default()
        .select(&f.ctx, &inputs, window)
        .expect("default");
    // Too small.
    let small = Dummy::new(|ctx: &Ctx, inputs: &SelectionInputs<'_>, _: &Request| {
        Deterministic::default().select(
            ctx,
            inputs,
            &Request {
                electrons: 2,
                orbitals: 2,
                rule: Rule::Window,
            },
        )
    });
    let out = recorded(&f.ctx, &small, &inputs, window).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("(2, 2)"))
    );
    assert_eq!(out.value(), &expected);
    // The right size, but a virtual orbital in the core: the reference
    // determinant is no longer a configuration of the space.
    let hollow = Dummy::new(
        |ctx: &Ctx, inputs: &SelectionInputs<'_>, request: &Request| {
            let mut chosen = Deterministic::default().select(ctx, inputs, request)?;
            chosen.space.core = vec![0, 1, 6];
            chosen.space.active = vec![2, 3, 4, 5];
            Ok(chosen)
        },
    );
    let out = recorded(&f.ctx, &hollow, &inputs, window).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("occupied space")),
        "{:?}",
        out.record()
    );
    assert_eq!(out.value(), &expected);
    assert!(out.record().proposal.is_some());
    // Not orthonormal.
    let skewed = Dummy::new(
        |ctx: &Ctx, inputs: &SelectionInputs<'_>, request: &Request| {
            let mut chosen = Deterministic::default().select(ctx, inputs, request)?;
            let v = chosen.coefficients.get(0, 3);
            chosen.coefficients.set(0, 3, v + 0.1);
            Ok(chosen)
        },
    );
    let out = recorded(&f.ctx, &skewed, &inputs, window).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("metric"))
    );
}

#[test]
fn a_failing_selector_falls_back() {
    let f = fixture();
    let inputs = f.inputs();
    let failing = Dummy::new(|_: &Ctx, _: &SelectionInputs<'_>, _: &Request| {
        Err(QError::Unsupported {
            what: "test".into(),
            hint: None,
        })
    });
    let window = &requests()[0];
    let out = recorded(&f.ctx, &failing, &inputs, window).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "UNSUPPORTED")
    );
    assert_eq!(
        out.value().space,
        active::window(5, 7, 4, 4).expect("window")
    );
}
