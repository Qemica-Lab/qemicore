//! Answer jobs through the job layer: `task.prop = "rate"`,
//! `"equilibrium"`, `"pka"` and `"redox"`.
//!
//! The relations are validated where they live, in `qemicore_opt::answers`,
//! and the interval arithmetic in `qemicore_uq::propagate`. What is held
//! here is the wiring: that a job document's species records reach the
//! relation as the records it describes, that the numbers the relation
//! returns are the numbers the result, its JSON and its report carry, that
//! error terms are shared between species exactly where the document says,
//! and that every request an answer job cannot evaluate is refused in words
//! that say so.
//!
//! # The references
//!
//! - **Direct.** A rate job is held, to the bit, to `tst::run` called on
//!   records built here.
//! - **Closed form.** The interval of a rate whose barrier is uncertain by
//!   one and by two kilocalories per mole is `exp(ε/RT)` either way: 5.408
//!   and 29.24 at 298.15 K, evaluated here from the gas constant and nothing
//!   else. The pKa and the potential that one kilocalorie per mole moves are
//!   `1/(RT ln 10)` and `1/F`.
//! - **Identity.** Forward and reverse rate jobs over one saddle obey
//!   detailed balance against the equilibrium job of the same two minima; a
//!   reaction whose species share one error source with coefficients that
//!   sum to zero has an interval of exactly zero width.

use std::path::PathBuf;
use std::process::Command;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{AnswerInfo, CalcResult, Status};
use qemicore::workflow;
use qemicore_opt::answers::{StandardState, State, transmission, tst};
use qemicore_uq::propagate::Source;
use serde_json::{Value, json};

const T: f64 = 298.15;
const BAR: f64 = 100_000.0;
/// One kilocalorie per mole in Hartree: 4184 J over the Avogadro constant
/// and the Hartree in joules (CODATA 2018), written out so that nothing here
/// goes through the engine's own unit table.
const KCAL: f64 = 4184.0 / (6.022_140_76e23 * 4.359_744_722_207_1e-18);
/// `RT` at 298.15 K in kcal/mol, from the exact SI gas constant.
const RT_KCAL: f64 = 8.314_462_618_153_24 * T / 4184.0;

/// One species: label, electronic energy, zero-point energy, `H − E`, and
/// entropy, in atomic units. `G − E` is `H − TS`, as a consistent record's is.
#[derive(Clone, Copy)]
struct Record {
    label: &'static str,
    energy: f64,
    zero_point: f64,
    enthalpy: f64,
    entropy: f64,
}

const A: Record = Record {
    label: "A",
    energy: -100.000,
    zero_point: 0.020,
    enthalpy: 0.025,
    entropy: 8.0e-5,
};
const SADDLE: Record = Record {
    label: "TS",
    energy: -99.970,
    zero_point: 0.018,
    enthalpy: 0.023,
    entropy: 8.2e-5,
};
const B: Record = Record {
    label: "B",
    energy: -100.010,
    zero_point: 0.021,
    enthalpy: 0.026,
    entropy: 7.9e-5,
};
const IMAGINARY: f64 = -1200.0;

impl Record {
    fn gibbs(self) -> f64 {
        self.enthalpy - T * self.entropy
    }

    /// The species as a job document carries it.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "every call site builds the value in place"
    )]
    fn json(self, extra: Value) -> Value {
        let mut species = json!({
            "label": self.label,
            "temperature": T,
            "pressure": BAR,
            "electronic_energy": self.energy,
            "zero_point_energy": self.zero_point,
            "enthalpy_correction": self.enthalpy,
            "gibbs_correction": self.gibbs(),
            "entropy": self.entropy,
        });
        for (key, value) in extra.as_object().expect("an object").clone() {
            species[key] = value;
        }
        species
    }

    /// The species as the relation takes it.
    fn state(self, sources: Vec<Source>) -> State {
        State {
            label: self.label.to_owned(),
            temperature: T,
            standard_state: StandardState::Gas { pressure: BAR },
            electronic_energy: self.energy,
            zero_point_energy: self.zero_point,
            enthalpy_correction: self.enthalpy,
            gibbs_correction: self.gibbs(),
            entropy: self.entropy,
            rotational_symmetry_number: 1,
            sources,
            omitted: Vec::new(),
        }
    }
}

fn method_term(kcal: f64) -> ErrorTerm {
    ErrorTerm::symmetric(TermKind::Method, kcal * KCAL, ConfidenceBasis::Heuristic)
}

fn terms(list: &[ErrorTerm]) -> Value {
    Value::Array(list.iter().map(|term| json!({ "term": term })).collect())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value in place"
)]
fn job(prop: &str, answer: Value, target: Option<&str>) -> JobSpec {
    let mut task = json!({ "prop": prop });
    if let Some(target) = target {
        task["target"] = json!(target);
    }
    let document = json!({ "mol": { "geom": "" }, "task": task, "answer": answer });
    JobSpec::from_json(&document.to_string()).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn answer(result: &CalcResult) -> &AnswerInfo {
    result.answer.as_ref().expect("the answer block")
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// A unimolecular rate A → TS, with optional products, tunnelling and terms.
fn rate_block(
    reactant: Record,
    product: Option<Record>,
    tunnelling: &str,
    saddle_terms: &[ErrorTerm],
) -> Value {
    let mut species = vec![
        reactant.json(json!({ "role": "reactant" })),
        SADDLE.json(json!({
            "role": "saddle",
            "imaginary_wavenumber": IMAGINARY,
            "terms": terms(saddle_terms),
        })),
    ];
    if let Some(product) = product {
        species.push(product.json(json!({ "role": "product" })));
    }
    json!({ "species": species, "molecularity": 1, "tunnelling": tunnelling })
}

/// **A rate job is the relation called directly.** The same three records,
/// built here as the relation's own type, with the same error sources under
/// the identities the job layer gives them by default; every number the job
/// reports is `tst::run`'s, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn a_rate_job_is_the_direct_library_call_bit_for_bit() {
    let block = json!({
        "species": [
            A.json(json!({ "role": "reactant", "terms": terms(&[method_term(0.5)]) })),
            SADDLE.json(json!({
                "role": "saddle",
                "imaginary_wavenumber": IMAGINARY,
                "terms": terms(&[method_term(1.0), ErrorTerm::asymmetric(
                    TermKind::Basis, 0.2 * KCAL, 0.4 * KCAL, ConfidenceBasis::Heuristic)]),
            })),
            B.json(json!({ "role": "product" })),
        ],
        "molecularity": 1,
        "tunnelling": "eckart",
    });
    let result = run(&job("rate", block, None));
    let got = answer(&result);

    let ctx = Ctx::new();
    let reactants = [A.state(vec![Source::from_term("A/method", &method_term(0.5))])];
    let saddle = SADDLE.state(vec![
        Source::from_term("TS/method", &method_term(1.0)),
        Source::from_term(
            "TS/basis",
            &ErrorTerm::asymmetric(
                TermKind::Basis,
                0.2 * KCAL,
                0.4 * KCAL,
                ConfidenceBasis::Heuristic,
            ),
        ),
    ]);
    let products = [B.state(Vec::new())];
    let input = tst::Input {
        reactants: &reactants,
        saddle: &saddle,
        products: Some(&products),
        molecularity: 1,
        imaginary_wavenumber: IMAGINARY,
        symmetry: tst::Symmetry::InPartitionFunctions,
        tunnelling: tst::Tunnelling::Eckart,
        combination: Combination::Linear,
    };
    let direct = tst::run(&ctx, &input).expect("tst");
    // The records' error terms fix the Eckart barrier, so the rate carries
    // them into κ as well as through the exponential: the job is the
    // transmission route, and its parts are the rate's.
    let carried = transmission::run(
        &ctx,
        &transmission::Input {
            rate: input,
            wavenumber_sources: &[],
        },
    )
    .expect("transmission");

    assert_eq!(got.kind, "rate");
    assert_eq!(got.answer.label, "k");
    assert_eq!(got.answer.units, "s^-1");
    for (job_value, library) in [
        (got.answer.value, carried.constant.value),
        (got.answer.minus, carried.constant.minus),
        (got.answer.plus, carried.constant.plus),
        (got.free_energy.value, carried.effective_barrier.value),
        (got.free_energy.minus, carried.effective_barrier.minus),
        (got.free_energy.plus, carried.effective_barrier.plus),
    ] {
        assert_eq!(job_value.to_bits(), library.to_bits());
    }
    // κ grows with the barrier and partly offsets the exponential: the
    // carried interval is narrower than the one with κ held fixed.
    assert!(got.answer.plus < direct.constant.plus);
    assert_eq!(got.free_energy.label, "ΔG‡ − k_BT ln κ");
    let rate = got.rate.as_ref().expect("rate parts");
    assert_eq!(
        rate.transmission.to_bits(),
        direct.tunnelling.kappa.to_bits()
    );
    assert_eq!(
        rate.activation_energy.to_bits(),
        direct.arrhenius.activation_energy.to_bits()
    );
    assert_eq!(
        rate.prefactor.to_bits(),
        direct.arrhenius.prefactor.to_bits()
    );
    assert_eq!(
        rate.enthalpy_of_activation.to_bits(),
        direct.enthalpy_of_activation.to_bits()
    );
    assert_eq!(
        rate.reverse_barrier.map(f64::to_bits),
        direct.reverse_barrier.map(f64::to_bits)
    );
    assert_eq!(rate.tunnelling, "eckart");
    assert!(rate.transmission > 1.0, "tunnelling raises the rate");
    let kappa = rate.kappa_interval.expect("kappa interval");
    assert_eq!(kappa[1].to_bits(), carried.kappa.value.to_bits());
    assert_eq!(kappa[0].to_bits(), carried.kappa.lower().to_bits());
    let forward = rate.forward_barrier_interval.expect("forward");
    assert_eq!(
        forward[2].to_bits(),
        carried.forward_barrier.upper().to_bits()
    );
    assert!(rate.reverse_barrier_interval.is_some());
    assert_eq!(
        rate.transmission_uncertainty.as_deref(),
        Some(carried.carried.statement().as_str())
    );
    assert!(
        rate.cm3_per_molecule_second.is_none(),
        "a unimolecular rate has no such unit"
    );

    // The interval, the basis and the dominant term are the relation's.
    assert!(
        got.answer.plus > got.answer.minus,
        "a rate's interval is asymmetric"
    );
    assert_eq!(got.basis, Some(ConfidenceBasis::Heuristic));
    assert_eq!(got.propagation, "monotone_endpoints");
    assert_eq!(got.combination, Combination::Linear);
    let ids: Vec<&str> = got.contributions.iter().map(|c| c.id.as_str()).collect();
    let direct_ids: Vec<&str> = carried
        .constant
        .contributions
        .iter()
        .map(|c| c.source.id.as_str())
        .collect();
    assert_eq!(ids, direct_ids);
    assert_eq!(got.dominant.as_deref(), Some("TS/method"));
    let shares: f64 = got.contributions.iter().map(|c| c.fraction).sum();
    assert!(
        (shares - 1.0).abs() < 1e-12,
        "the shares sum to one: {shares}"
    );

    // The job's own budget is the governing free energy's, in Hartree.
    assert_eq!(result.unc.terms.len(), 3);
    // The same terms summed in the report's order: equal to the last place.
    let (minus, plus) = result.unc.total();
    assert!((minus - got.free_energy.minus).abs() <= 4.0 * f64::EPSILON * minus);
    assert!((plus - got.free_energy.plus).abs() <= 4.0 * f64::EPSILON * plus);
    assert_eq!(result.run.engine, workflow::answers::ENGINE);
    // No energy was computed, and the result says so by carrying none.
    assert!(result.energy.total.is_nan() && result.energy.scf.is_nan());
    assert_eq!(result.formula, "");
    assert_eq!(result.plan.level, "TST/eckart");
    println!(
        "k = {:.6e} s^-1 (-{:.3e} / +{:.3e}), kappa = {:.4}, Ea = {:.3} kcal/mol",
        got.answer.value,
        got.answer.minus,
        got.answer.plus,
        rate.transmission,
        rate.activation_energy / KCAL
    );
}

/// **The uncertainty factors.** A barrier uncertain by one kilocalorie per
/// mole is a rate uncertain by a factor of 5.4 at 298.15 K, and by two, a
/// factor of 29: `exp(ε/RT)`, evaluated here from the gas constant alone.
/// The same kilocalorie is 0.73 pKa units and 43 mV.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn the_intervals_are_the_factors_of_the_plan() {
    for (kcal, expected) in [(1.0_f64, 5.408), (2.0, 29.24)] {
        let block = rate_block(A, None, "none", &[method_term(kcal)]);
        let result = run(&job("rate", block, None));
        let got = &answer(&result).answer;
        let closed_form = (kcal / RT_KCAL).exp();
        let up = (got.value + got.plus) / got.value;
        let down = got.value / (got.value - got.minus);
        println!("±{kcal} kcal/mol: ×{up:.4} / ÷{down:.4} (closed form {closed_form:.4})");
        assert!(
            (up / closed_form - 1.0).abs() < 1e-9,
            "{up} vs {closed_form}"
        );
        assert!(
            (down / closed_form - 1.0).abs() < 1e-9,
            "{down} vs {closed_form}"
        );
        assert!(
            (closed_form - expected).abs() < 5e-3,
            "{closed_form} vs {expected}"
        );
    }

    // One kilocalorie per mole on the deprotonation free energy: 1/(RT ln 10)
    // pKa units; and on a one-electron reduction: 1/F volts.
    let solvation = |free_energy: f64, list: &[ErrorTerm]| {
        json!({ "solvation": {
            "free_energy": free_energy,
            "convention": "fixed_concentration",
            "terms": terms(list),
        }})
    };
    let with = |record: Record, role: &str, extra: Value| {
        let mut all = extra;
        all["role"] = json!(role);
        record.json(all)
    };
    let acid = Record { label: "HA", ..A };
    let base = Record {
        label: "A-",
        energy: -99.46,
        ..B
    };
    let pka = run(&job(
        "pka",
        json!({
            "species": [
                with(acid, "acid", solvation(-0.010, &[method_term(1.0)])),
                with(base, "base", solvation(-0.110, &[])),
            ],
            "proton": {
                "pressure": BAR,
                "solvation": { "free_energy": -0.4225, "convention": "fixed_concentration" },
            },
        }),
        None,
    ));
    let got = answer(&pka);
    let closed_form = 1.0 / (RT_KCAL * 10.0_f64.ln());
    println!(
        "pKa {:.3} ± {:.4} (closed form {closed_form:.4})",
        got.answer.value, got.answer.plus
    );
    assert_eq!(got.answer.units, "pKa units");
    assert_eq!(got.propagation, "linear");
    assert!((got.answer.plus - closed_form).abs() < 1e-9);
    assert!((got.answer.minus - closed_form).abs() < 1e-9);
    assert!((closed_form - 0.733).abs() < 1e-3);
    let acidity = got.acidity.as_ref().expect("acidity parts");
    assert!(acidity.proton_free_energy.is_some());
    // The 1 bar → 1 mol/L correction of the direct cycle: one net mole,
    // RT ln(RT/p°V°), 1.89 kcal/mol from one atmosphere and 1.90 from one bar.
    let expected = RT_KCAL * (8.314_462_618_153_24 * T / BAR * 1000.0).ln();
    assert!(
        (acidity.standard_state_correction / KCAL - expected).abs() < 1e-6,
        "{} vs {expected}",
        acidity.standard_state_correction / KCAL
    );

    let oxidized = Record { label: "Ox", ..A };
    let reduced = Record {
        label: "Red",
        energy: -100.16,
        ..B
    };
    let redox = run(&job(
        "redox",
        json!({
            "species": [
                with(oxidized, "oxidized", solvation(-0.090, &[method_term(1.0)])),
                with(reduced, "reduced", solvation(-0.005, &[])),
            ],
            "electrons": 1,
            "electron_convention": "ion",
            "reference_electrode": {
                "label": "SHE, 4.28 V",
                "absolute_potential": { "value": 4.28 },
                "convention": "ion",
            },
        }),
        None,
    ));
    let got = answer(&redox);
    // 1 kcal/mol over the Faraday constant, in volts.
    let closed_form = 4184.0 / 96_485.332_123_310_02;
    println!(
        "E = {:.4} V ± {:.5} (closed form {closed_form:.5})",
        got.answer.value, got.answer.plus
    );
    assert_eq!(got.answer.units, "V");
    assert!((got.answer.plus - closed_form).abs() < 1e-9);
    assert!((closed_form - 0.0434).abs() < 1e-4);
    let parts = got.redox.as_ref().expect("redox parts");
    assert_eq!(parts.electron_convention, "ion");
    assert!((parts.absolute.value - got.answer.value - 4.28).abs() < 1e-12);
}

/// **Detailed balance through two jobs.** The forward and reverse rate
/// constants over one saddle, each from its own job, have the ratio the
/// equilibrium job of the two minima reports — with the same tunnelling
/// correction on both, which a one-dimensional barrier gives.
#[test]
fn forward_and_reverse_rate_jobs_obey_detailed_balance() {
    for tunnelling in ["none", "wigner", "eckart"] {
        let forward = run(&job("rate", rate_block(A, Some(B), tunnelling, &[]), None));
        let reverse = run(&job("rate", rate_block(B, Some(A), tunnelling, &[]), None));
        let equilibrium = run(&job(
            "equilibrium",
            json!({ "species": [
                A.json(json!({ "coefficient": -1 })),
                B.json(json!({ "coefficient": 1 })),
            ]}),
            None,
        ));
        let (kf, kr) = (answer(&forward).answer.value, answer(&reverse).answer.value);
        let k = answer(&equilibrium).answer.value;
        println!("{tunnelling}: kf/kr = {:.12e}, K = {k:.12e}", kf / kr);
        assert!(
            (kf / kr / k - 1.0).abs() < 1e-12,
            "{tunnelling}: {} vs {k}",
            kf / kr
        );
        // With no error terms the interval is zero by assumption, and the
        // result says that nothing was supplied rather than claiming a basis.
        assert_eq!(answer(&forward).answer.plus.to_bits(), 0.0_f64.to_bits());
        assert_eq!(answer(&forward).basis, None);
        let parts = answer(&equilibrium).equilibrium.as_ref().expect("parts");
        assert_eq!(parts.delta_nu, 0);
        assert!(parts.pressure_constant.is_some(), "both species are gases");
    }
}

/// **A shared error cancels where the relation says it does.** Four species
/// with the same method error: as four private sources the reaction free
/// energy is uncertain by their sum; declared one source across the species,
/// with coefficients that sum to zero, it is uncertain by exactly nothing —
/// and the cancelled source is still what the confidence basis rests on.
#[test]
fn a_reaction_whose_species_share_a_source_has_a_zero_width_interval() {
    let species = |label: &'static str, record: Record, coefficient: i32| {
        Record { label, ..record }.json(json!({
            "coefficient": coefficient,
            "terms": terms(&[method_term(1.0)]),
        }))
    };
    let block = |sharing: Value| {
        json!({
            "species": [
                species("A", A, -1),
                species("B", B, -1),
                species("C", A, 1),
                species("D", B, 1),
            ],
            "error_sharing": sharing,
        })
    };
    let private = run(&job("equilibrium", block(json!([])), None));
    let got = answer(&private);
    assert_eq!(got.contributions.len(), 4);
    assert!((got.free_energy.plus - 4.0 * KCAL).abs() < 1e-15);
    assert!(got.answer.plus > 0.0);

    let shared = run(&job("equilibrium", block(json!(["method"])), None));
    let got = answer(&shared);
    assert_eq!(got.free_energy.minus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(got.free_energy.plus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(got.answer.minus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(got.answer.plus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(got.contributions.len(), 1, "one source, named by its kind");
    assert_eq!(got.contributions[0].id, "method");
    assert_eq!(
        got.basis,
        Some(ConfidenceBasis::Heuristic),
        "the cancellation is the caller's assumption, and its basis is kept"
    );
    assert_ne!(
        private.run.id, shared.run.id,
        "the sharing is part of the identity"
    );

    // An explicit identity on a term decides for that term alone.
    let mut named = block(json!(["method"]));
    named["species"][3]["terms"][0]["id"] = json!("another-functional");
    let got = run(&job("equilibrium", named, None));
    let got = answer(&got);
    assert_eq!(got.contributions.len(), 2);
    assert!((got.free_energy.plus - 2.0 * KCAL).abs() < 1e-15);
}

/// **A target in the answer's units** is resolved to a tolerance on the
/// governing free energy and compared with the budget supplied: met, or not
/// met with the term to improve and how far. Nothing is recomputed.
#[test]
fn a_target_in_the_answers_units_is_assessed_against_the_supplied_budget() {
    let block = || {
        json!({
            "species": [
                A.json(json!({ "role": "reactant", "terms": terms(&[method_term(0.2)]) })),
                SADDLE.json(json!({
                    "role": "saddle",
                    "imaginary_wavenumber": IMAGINARY,
                    "terms": terms(&[method_term(1.0)]),
                })),
            ],
            "molecularity": 1,
        })
    };
    // A factor of two is RT ln 2 = 0.41 kcal/mol; the budget is 1.2.
    let missed = run(&job("rate", block(), Some("factor of 2 in k(298.15 K)")));
    let verdict = answer(&missed).target.as_ref().expect("target");
    assert_eq!(verdict.requested, "factor of 2 in k(298.15 K)");
    assert!(!verdict.met);
    assert!((verdict.tolerance / KCAL - RT_KCAL * 2.0_f64.ln()).abs() < 1e-9);
    assert!((verdict.achieved.expect("half-width") / KCAL - 1.2).abs() < 1e-9);
    let first = &verdict.requirements[0];
    assert_eq!(first.id, "TS/method", "the term to improve first");
    let required = first.required.expect("shrinking it alone suffices") / KCAL;
    assert!(
        (required - (RT_KCAL * 2.0_f64.ln() - 0.2)).abs() < 1e-6,
        "{required}"
    );
    assert_eq!(missed.status, Status::Warn);
    let warning = missed
        .warnings
        .iter()
        .find(|w| w.code == workflow::answers::TARGET_WARNING)
        .expect("the verdict is a warning");
    assert!(
        warning.message.contains("\"TS/method\""),
        "{}",
        warning.message
    );
    assert!(
        warning.message.contains("Nothing was recomputed"),
        "{}",
        warning.message
    );
    assert!(
        missed
            .remediation
            .iter()
            .any(|r| r.trigger == workflow::answers::TARGET_WARNING),
        "{:?}",
        missed.remediation
    );

    // A factor of ten is 1.36 kcal/mol, which 1.2 meets.
    let met = run(&job("rate", block(), Some("factor of 10 in k")));
    let verdict = answer(&met).target.as_ref().expect("target");
    assert!(verdict.met);
    assert!(verdict.requirements.is_empty());
    assert_eq!(met.status, Status::Ok);
    assert_ne!(
        met.run.id, missed.run.id,
        "the target is part of the identity"
    );

    // A target in another answer's units, and one at another temperature:
    // more than half a kelvin from the rate's. `k(298 K)` itself now
    // resolves against 298.15 K (`answer_solvation_jobs` holds that case).
    for (target, names) in [
        ("0.5 pKa", "pKa"),
        ("30 mV", "V"),
        ("factor of 2 in k(299 K)", "299"),
    ] {
        let spec = job("rate", block(), Some(target));
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{target}: {error}");
        assert!(error.to_string().contains(names), "{target}: {error}");
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(planned.code(), "INVALID_INPUT", "{target}: {planned}");
    }
}

/// **What an answer job cannot evaluate is refused by name**, by the run,
/// the plan and the identity alike: a missing species, records at different
/// temperatures or standard states, a member of another relation, a
/// structure or a level of theory it would not read, and the block on a job
/// that is not an answer.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn what_an_answer_job_cannot_evaluate_is_refused_by_name() {
    let hot = Record { label: "A", ..A }.json(json!({ "role": "reactant", "temperature": 350.0,
        "gibbs_correction": A.enthalpy - 350.0 * A.entropy }));
    let molar = {
        let mut species = A.json(json!({ "role": "reactant", "molarity": 1.0 }));
        species.as_object_mut().expect("object").remove("pressure");
        species
    };
    let saddle = SADDLE.json(json!({ "role": "saddle", "imaginary_wavenumber": IMAGINARY }));
    let reactant = A.json(json!({ "role": "reactant" }));
    let cases: Vec<(&str, Value, &str, Vec<&str>)> = vec![
        (
            "rate",
            json!({ "species": [reactant.clone()], "molecularity": 1 }),
            "INVALID_INPUT",
            vec!["exactly 1 species of role \"saddle\"; found 0"],
        ),
        (
            "rate",
            json!({ "species": [saddle.clone()], "molecularity": 1 }),
            "INVALID_INPUT",
            vec!["at least one species of role \"reactant\""],
        ),
        (
            "rate",
            json!({ "species": [reactant.clone(), saddle.clone()], "molecularity": 2 }),
            "INVALID_INPUT",
            vec!["molecularity 2 with 1 reactant record"],
        ),
        (
            "rate",
            json!({ "species": [reactant.clone(), saddle.clone()] }),
            "INVALID_INPUT",
            vec!["answer.molecularity"],
        ),
        (
            "rate",
            json!({ "species": [hot, saddle.clone()], "molecularity": 1 }),
            "INVALID_INPUT",
            vec!["350", "298.15", "one temperature"],
        ),
        (
            "rate",
            json!({ "species": [molar, saddle.clone()], "molecularity": 1 }),
            "INVALID_INPUT",
            vec!["standard state"],
        ),
        (
            "rate",
            json!({ "species": [reactant.clone(), saddle.clone()], "molecularity": 1,
                    "tunnelling": "eckart" }),
            "INVALID_INPUT",
            vec!["product"],
        ),
        (
            "rate",
            json!({ "species": [reactant.clone(), saddle.clone()], "molecularity": 1,
                    "electrons": 1 }),
            "INVALID_INPUT",
            vec!["`electrons` is a control of a redox job"],
        ),
        (
            "equilibrium",
            json!({ "species": [reactant.clone()] }),
            "INVALID_INPUT",
            vec!["stoichiometric `coefficient`"],
        ),
        (
            "equilibrium",
            json!({ "species": [A.json(json!({ "coefficient": -1 }))] }),
            "INVALID_INPUT",
            vec!["a reactant", "a product"],
        ),
        (
            "pka",
            json!({ "species": [A.json(json!({ "role": "acid" }))] }),
            "INVALID_INPUT",
            vec!["`solvation`"],
        ),
        (
            "redox",
            json!({ "species": [] }),
            "INVALID_INPUT",
            vec!["between 1 and 64 species"],
        ),
    ];
    for (prop, block, code, names) in cases {
        let spec = job(prop, block, None);
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), code, "{prop}: {error}");
        let text = error.to_string();
        for name in names {
            assert!(text.contains(name), "{prop}: missing {name:?} in {text}");
        }
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(planned.to_string(), text, "{prop}");
    }

    // What an answer job does not read.
    let block = json!({ "species": [reactant, saddle], "molecularity": 1 });
    for (extra, names) in [
        (
            json!({ "mol": { "geom": "H 0 0 0\nH 0 0 0.74" } }),
            "a structure (mol.geom)",
        ),
        (
            json!({ "method": { "method": "MP2", "basis": "cc-pVDZ" } }),
            "a level of theory (method)",
        ),
        (
            json!({ "engine": { "convergence": 1e-9 } }),
            "engine settings",
        ),
    ] {
        let mut document =
            json!({ "mol": { "geom": "" }, "task": { "prop": "rate" }, "answer": block });
        for (key, value) in extra.as_object().expect("object").clone() {
            document[key] = value;
        }
        let spec = JobSpec::from_json(&document.to_string()).expect("document");
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
        assert!(error.to_string().contains(names), "{names}: {error}");
        assert!(error.to_string().contains("on an answer job"), "{error}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            error.to_string()
        );
        assert_eq!(
            workflow::settings::canonical_spec(&spec)
                .expect_err("identity")
                .to_string(),
            error.to_string()
        );
    }

    // The block on a job that is not an answer, and an answer with no block.
    let misplaced = JobSpec::from_json(
        &json!({ "mol": { "geom": "H 0 0 0\nH 0 0 0.74" }, "answer": block }).to_string(),
    )
    .expect("document");
    let error = refusal(workflow::execute(&Ctx::new(), &misplaced));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(
        error.to_string().contains("task.prop is \"energy\""),
        "{error}"
    );
    let empty =
        JobSpec::from_json(r#"{"mol":{"geom":""},"task":{"prop":"pka"}}"#).expect("document");
    let error = refusal(workflow::execute(&Ctx::new(), &empty));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(
        error.to_string().contains("qemicore answer-species"),
        "{error}"
    );
}

/// **Identity, the plan and the document.** The canonical document writes
/// the resolved controls back, so a default spelled out is one job; the run
/// id is over the species' numbers; the plan names the same run and prices
/// nothing; and the result round-trips through JSON with its block.
#[test]
fn identity_plan_and_round_trip() {
    let spec = job(
        "rate",
        rate_block(A, None, "none", &[method_term(1.0)]),
        None,
    );
    let result = run(&spec);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, "TST/none");
    assert_eq!(plan.basis.functions, 0);
    assert_eq!(plan.memory.fock, "not_applicable/answer");
    assert!(plan.memory.fits);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("no electronic structure"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("an answer plan quoted {seconds} s"),
    }
    let canonical = plan.spec.answer.as_ref().expect("block");
    assert_eq!(canonical.tunnelling.as_deref(), Some("none"));
    assert_eq!(canonical.combination.as_deref(), Some("linear"));

    // A default left out, and the same default spelled differently.
    let mut sparse = rate_block(A, None, "none", &[method_term(1.0)]);
    sparse.as_object_mut().expect("object").remove("tunnelling");
    assert_eq!(
        workflow::plan(&job("rate", sparse, None), u64::MAX)
            .expect("plan")
            .run_id,
        result.run.id
    );
    let mut spelled = rate_block(A, None, "None", &[method_term(1.0)]);
    spelled["combination"] = json!("Linear");
    assert_eq!(
        workflow::plan(&job("rate", spelled, None), u64::MAX)
            .expect("plan")
            .run_id,
        result.run.id
    );
    // A different number is a different job; so is another combination rule.
    let other = Record {
        energy: A.energy - 1e-6,
        ..A
    };
    assert_ne!(
        workflow::plan(
            &job(
                "rate",
                rate_block(other, None, "none", &[method_term(1.0)]),
                None
            ),
            u64::MAX
        )
        .expect("plan")
        .run_id,
        result.run.id
    );
    let mut quadrature = rate_block(A, None, "none", &[method_term(1.0)]);
    quadrature["combination"] = json!("quadrature");
    assert_ne!(
        workflow::plan(&job("rate", quadrature, None), u64::MAX)
            .expect("plan")
            .run_id,
        result.run.id
    );

    let text = result.to_json().expect("json");
    let back = CalcResult::from_json(&text).expect("parse");
    assert_eq!(back.answer, result.answer);
    assert!(text.contains(r#""answer""#));
    // No other job gains the key.
    let energy = workflow::execute(
        &Ctx::new(),
        &JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).expect("document"),
    )
    .expect("an energy job");
    let json = energy.to_json().expect("json");
    assert!(
        !json.contains("\"answer\"") && !json.contains("\"anharmonic\""),
        "{json}"
    );
}

/// **An incomplete budget has no interval.** A species that names a
/// contribution nobody estimated leaves the answer with its value, no
/// interval and no basis, and the report says so.
#[test]
fn an_omitted_contribution_leaves_the_answer_without_an_interval() {
    let block = json!({
        "species": [
            A.json(json!({ "role": "reactant", "terms": terms(&[method_term(1.0)]),
                           "omitted": ["basis-set incompleteness"] })),
            SADDLE.json(json!({ "role": "saddle", "imaginary_wavenumber": IMAGINARY })),
        ],
        "molecularity": 1,
        "tunnelling": "wigner",
    });
    let result = run(&job("rate", block, Some("factor of 2 in k")));
    let got = answer(&result);
    assert!(got.answer.value.is_finite() && got.answer.value > 0.0);
    assert!(got.answer.minus.is_nan() && got.answer.plus.is_nan());
    assert_eq!(got.basis, None);
    assert_eq!(got.omitted, ["basis-set incompleteness"]);
    assert_eq!(result.unc.omitted, ["basis-set incompleteness"]);
    let verdict = got.target.as_ref().expect("target");
    assert!(!verdict.met, "an incomplete budget never meets a target");
    assert_eq!(verdict.achieved, None);

    // hν/kT = 5.79 at 1200 cm^-1 and 298.15 K: beyond the Wigner range.
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "TUNNEL_WIGNER_RANGE"),
        "{:?}",
        result.warnings
    );
    let eckart = result
        .remediation
        .iter()
        .find(|r| r.trigger == "TUNNEL_WIGNER_RANGE")
        .expect("a way through the Wigner warning");
    assert!(eckart.effect.contains("Eckart"), "{}", eckart.effect);

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    for line in [
        "## Answer",
        "| **k** |",
        "not estimated",
        "Unestimated: basis-set incompleteness",
        "Tunnelling `wigner`",
        "Target `factor of 2 in k`",
        "**not met**",
        "| TS | saddle |",
    ] {
        assert!(report.contains(line), "missing {line:?} in\n{report}");
    }
    assert!(!report.contains("E(scf)"), "no energy table: {report}");
    // The embedded payload parses: the absent interval is null, not NaN text.
    let payload = report
        .split("```json qemicore-result\n")
        .nth(1)
        .and_then(|rest| rest.split("\n```").next())
        .expect("payload");
    let parsed = CalcResult::from_json(payload).expect("payload parses");
    assert!(parsed.answer.expect("block").answer.plus.is_nan());
}

/// **A stored answer is served, and audited, with its block**, and the
/// capabilities document states what an answer job reads.
#[test]
fn a_stored_answer_is_served_and_audited_and_the_capabilities_say_what_is_read() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    let ctx = Ctx::new();
    let spec = job(
        "rate",
        rate_block(A, Some(B), "eckart", &[method_term(1.0)]),
        None,
    );
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert!(!first.run.cached);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.answer, first.answer);
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert_eq!(audit.compared_fields, 51);
    assert_eq!(ctx.memory().used(), 0);

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["answers"];
    assert_eq!(
        block["properties"],
        json!(["rate", "equilibrium", "pka", "redox"])
    );
    assert_eq!(block["species"]["max"], workflow::answers::MAX_SPECIES);
    assert_eq!(block["target"]["recomputes"], false);
    assert_eq!(
        block["rate"]["tunnelling"],
        json!(["none", "wigner", "eckart"])
    );
    assert_eq!(block["intervals"]["combination_default"], "linear");
    assert_eq!(block["intervals"]["certified_error_bound"], false);
    for property in workflow::answers::PROPERTIES {
        assert!(workflow::PROPERTIES.contains(&property), "{property}");
    }
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **From stored runs to an answer.** Two frequency jobs are run into a
/// store; `species_from_result` — the function behind `qemicore
/// answer-species` — fills a record from each, carrying its run id, its
/// conditions and its error terms; and the equilibrium job over the two
/// records has the free energy the two stored results differ by. The command
/// itself prints the same record, and names a run id the store does not hold.
#[test]
fn species_are_filled_from_stored_frequency_results() {
    use qemicore_workflow::store::{SqliteStore, execute_cached};
    let dir = std::env::temp_dir().join(format!("qemicore-answers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("store.qdb");
    let _ = std::fs::remove_file(&path);
    let ctx = Ctx::new();
    let frequencies = |basis: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.7122"}},"method":{{"method":"RHF","basis":"{basis}"}},"task":{{"prop":"frequencies"}}}}"#
        ))
        .expect("document")
    };
    let (small, large) = {
        let mut store = SqliteStore::open(&path).expect("store");
        (
            execute_cached(&ctx, &frequencies("STO-3G"), Some(&mut store)).expect("STO-3G"),
            execute_cached(&ctx, &frequencies("6-31G"), Some(&mut store)).expect("6-31G"),
        )
    };
    let record = |result: &CalcResult, label: &str, coefficient: i32| {
        workflow::answers::species_from_result(result, label, None, Some(coefficient))
            .expect("a species record")
    };
    let a = record(&small, "minimal", -1);
    let thermo = small.thermo.as_ref().expect("thermochemistry");
    assert_eq!(a.run_id.as_deref(), Some(small.run.id.as_str()));
    assert_eq!(a.electronic_energy.to_bits(), small.energy.total.to_bits());
    assert_eq!(a.gibbs_correction.to_bits(), thermo.gibbs.to_bits());
    assert_eq!(a.temperature.to_bits(), thermo.temperature.to_bits());
    assert_eq!(a.pressure, Some(thermo.pressure));
    assert_eq!(a.symmetry_number, thermo.symmetry_number);
    assert_eq!(a.terms.len(), small.unc.terms.len());
    assert_eq!(a.imaginary_wavenumber, None);

    let block = json!({ "species": [a, record(&large, "split-valence", 1)] });
    let result = run(&job("equilibrium", block, None));
    let got = answer(&result);
    let expected = (large.energy.total + large.thermo.as_ref().expect("thermo").gibbs)
        - (small.energy.total + thermo.gibbs);
    assert!(
        (got.free_energy.value - expected).abs() < 1e-13,
        "{}",
        got.free_energy.value
    );
    assert_eq!(
        got.species[0].run_id.as_deref(),
        Some(small.run.id.as_str())
    );
    assert_eq!(got.species[1].role, "coefficient +1");

    // A minimum is not a saddle, and a result with no thermochemistry is no
    // species at all.
    let error = workflow::answers::species_from_result(&small, "x", Some("saddle"), None)
        .expect_err("not a saddle");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains(&small.run.id), "{error}");
    assert!(error.to_string().contains("0 imaginary modes"), "{error}");
    let energy = workflow::execute(
        &ctx,
        &JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).expect("document"),
    )
    .expect("energy");
    let error = workflow::answers::species_from_result(&energy, "x", None, None)
        .expect_err("no thermochemistry");
    assert!(
        error.to_string().contains("carries no thermochemistry"),
        "{error}"
    );

    let Some(bin) = binary() else { return };
    let out = Command::new(&bin)
        .args(["answer-species", "--db"])
        .arg(&path)
        .args([
            "--run",
            &small.run.id,
            "--label",
            "minimal",
            "--coefficient",
            "-1",
        ])
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let printed: Value = serde_json::from_slice(&out.stdout).expect("a species record");
    assert_eq!(
        printed,
        serde_json::to_value(record(&small, "minimal", -1)).expect("json")
    );
    let missing = Command::new(&bin)
        .args(["answer-species", "--db"])
        .arg(&path)
        .args(["--run", "00000000", "--label", "x"])
        .output()
        .expect("spawn");
    assert!(!missing.status.success());
    let stderr = String::from_utf8_lossy(&missing.stderr);
    assert!(
        stderr.contains("INVALID_INPUT") && stderr.contains("\"00000000\""),
        "{stderr}"
    );
}

/// **A termolecular rate job is the library, to the bit**, in
/// `L² mol⁻² s⁻¹`: one-bar records give `(RT/p)²` as the standard-state
/// factor. A fourth reactant is refused by name.
#[test]
fn a_termolecular_rate_job_is_the_direct_library_call() {
    // Three reactants whose energies sum to 0.05 Eh below the saddle's.
    let first = Record {
        label: "A1",
        energy: -33.34,
        ..A
    };
    let second = Record {
        label: "A2",
        ..first
    };
    let third = Record {
        label: "M",
        ..first
    };
    let block = json!({
        "species": [
            first.json(json!({ "role": "reactant" })),
            second.json(json!({ "role": "reactant" })),
            third.json(json!({ "role": "reactant" })),
            SADDLE.json(json!({ "role": "saddle", "imaginary_wavenumber": IMAGINARY })),
        ],
        "molecularity": 3,
    });
    let result = run(&job("rate", block, None));
    let got = answer(&result);
    assert_eq!(got.answer.units, "L^2 mol^-2 s^-1");
    let ctx = Ctx::new();
    let reactants = [
        first.state(Vec::new()),
        second.state(Vec::new()),
        third.state(Vec::new()),
    ];
    let saddle = SADDLE.state(Vec::new());
    let direct = tst::run(
        &ctx,
        &tst::Input {
            reactants: &reactants,
            saddle: &saddle,
            products: None,
            molecularity: 3,
            imaginary_wavenumber: IMAGINARY,
            symmetry: tst::Symmetry::InPartitionFunctions,
            tunnelling: tst::Tunnelling::None,
            combination: Combination::Linear,
        },
    )
    .expect("tst");
    assert_eq!(direct.units, tst::Units::PerMolarSquaredPerSecond);
    assert_eq!(got.answer.value.to_bits(), direct.constant.value.to_bits());
    let litres_per_mole = 8.314_462_618_153_24 * T / BAR * 1000.0;
    assert!((direct.standard_state_factor / litres_per_mole.powi(2) - 1.0).abs() < 1e-9);
    let parts = got.rate.as_ref().expect("rate parts");
    assert_eq!(parts.molecularity, 3);
    assert!(parts.cm3_per_molecule_second.is_none());

    let fourth = Record {
        label: "N",
        ..first
    };
    let block = json!({
        "species": [
            first.json(json!({ "role": "reactant" })),
            second.json(json!({ "role": "reactant" })),
            third.json(json!({ "role": "reactant" })),
            fourth.json(json!({ "role": "reactant" })),
            SADDLE.json(json!({ "role": "saddle", "imaginary_wavenumber": IMAGINARY })),
        ],
        "molecularity": 4,
    });
    let error = workflow::execute(&Ctx::new(), &job("rate", block, None)).expect_err("four");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("1, 2 or 3"), "{error}");
}
