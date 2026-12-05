//! Answer jobs fed by the solvation model, named reference values, and
//! targets in the answer's units climbed against the contract's ladder.
//!
//! # The references
//!
//! - **Hand assembly.** A pKa whose species are given as structures equals,
//!   to the bit, the pKa job over records filled here from the same three
//!   ordinary jobs per species — optimisation, frequencies at the optimised
//!   structure, continuum single point there — run here by hand.
//! - **Closed form.** The standard-state correction of the direct cycle from
//!   one-atmosphere records is `RT ln(RT/p° · 1000 L/m³)`, `RT ln 24.46`,
//!   1.89 kcal/mol at 298.15 K, from the exact SI gas constant. The Wigner
//!   transmission coefficient is `1 + (hcν̃/k_BT)²/24`, from the SI
//!   constants, so a rate whose only error is on `ν̃` has the interval
//!   `κ(ν̃ ± δ)/κ(ν̃)` exactly.
//! - **Cited values.** The proton's solvation free energy, −265.9 kcal/mol
//!   with no less than 2 kcal/mol of uncertainty (Tissandier et al., J. Phys.
//!   Chem. A 102, 7787 (1998); Kelly, Cramer and Truhlar, J. Phys. Chem. B
//!   110, 16066 (2006)), and the hydrogen electrode's 4.28 V absolute
//!   potential (Kelly et al. 2006), ranging to Trasatti's 4.44 V (Pure Appl.
//!   Chem. 58, 955 (1986)), appear in the answer's contributions at those
//!   widths.
//! - **Experiment, labelled.** The computed pKa of HCN is printed beside the
//!   tabulated 9.21 at 25 °C (CRC Handbook of Chemistry and Physics, 84th
//!   ed., 2004, dissociation constants of inorganic acids). Not asserted: a
//!   minimal-basis Hartree–Fock anion in a bare electrostatic continuum is
//!   not expected near it, and the answer carries no interval because the
//!   model's error is a named omission.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{AnswerInfo, CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const T: f64 = 298.15;
const ATM: f64 = 101_325.0;
/// The exact SI gas constant, J/(mol K).
const R: f64 = 8.314_462_618_153_24;
/// One kilocalorie per mole in Hartree, from CODATA 2018 written out here.
const KCAL: f64 = 4184.0 / (6.022_140_76e23 * 4.359_744_722_207_1e-18);
/// `RT` at 298.15 K in kcal/mol.
const RT_KCAL: f64 = R * T / 4184.0;

fn job(prop: &str, answer: &Value, target: Option<&str>) -> JobSpec {
    let mut task = json!({ "prop": prop });
    if let Some(target) = target {
        task["target"] = json!(target);
    }
    let document = json!({ "mol": { "geom": "" }, "task": task, "answer": answer });
    JobSpec::from_json(&document.to_string()).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

fn answer(result: &CalcResult) -> &AnswerInfo {
    result.answer.as_ref().expect("the answer block")
}

fn refused(spec: &JobSpec) -> String {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error.to_string(),
        Ok(result) => result.error.expect("the job was refused").to_string(),
    }
}

/// A consistent gas-phase record at 298.15 K: `G − E = H − TS`.
fn record(label: &str, energy: f64, pressure: f64, extra: &Value) -> Value {
    let (zero_point, enthalpy, entropy) = (0.02, 0.025, 8.0e-5);
    let mut species = json!({
        "label": label,
        "temperature": T,
        "pressure": pressure,
        "electronic_energy": energy,
        "zero_point_energy": zero_point,
        "enthalpy_correction": enthalpy,
        "gibbs_correction": enthalpy - T * entropy,
        "entropy": entropy,
    });
    for (key, value) in extra.as_object().expect("an object") {
        species[key] = value.clone();
    }
    species
}

fn term(kind: TermKind, minus: f64, plus: f64) -> Value {
    json!({ "term": ErrorTerm::asymmetric(kind, minus, plus, ConfidenceBasis::Heuristic) })
}

fn solvation(free_energy: f64) -> Value {
    json!({ "free_energy": free_energy, "convention": "fixed_concentration" })
}

/// **A named proton is the same job as its numbers, and its range is in the
/// budget.** −265.9 kcal/mol at fixed concentration with ±2 kcal/mol: the
/// two spellings share a run id and a pKa to the bit, the contribution is
/// `2/(RT ln 10)` pKa units either way, and the job's budget carries the
/// term at 2 kcal/mol in Hartree.
#[test]
fn a_named_proton_reference_is_its_cited_numbers_with_their_width() {
    let species = json!([
        record(
            "HA",
            -100.0,
            ATM,
            &json!({ "role": "acid", "solvation": solvation(-0.01) })
        ),
        record(
            "A-",
            -99.46,
            ATM,
            &json!({ "role": "base", "solvation": solvation(-0.11) })
        ),
    ]);
    let named = job(
        "pka",
        &json!({ "species": species, "proton_reference": "tissandier1998" }),
        None,
    );
    let source = "absolute aqueous solvation free energy of the proton, -265.9 kcal/mol at 1 M \
        (gas) -> 1 M (aq): Tissandier et al., J. Phys. Chem. A 102, 7787 (1998), as adopted by \
        Kelly, Cramer and Truhlar, J. Phys. Chem. B 110, 16066 (2006), whose stated \
        uncertainty of no less than 2 kcal/mol this term is";
    let mut proton_term = ErrorTerm::symmetric(
        TermKind::Method,
        2.0 * qemicore::common::units::HARTREE_PER_KCAL_MOL,
        ConfidenceBasis::Heuristic,
    );
    proton_term.source = Some(source.into());
    let written = job(
        "pka",
        &json!({
            "species": species,
            "proton": {
                "pressure": ATM,
                "solvation": {
                    "free_energy": -265.9 * qemicore::common::units::HARTREE_PER_KCAL_MOL,
                    "convention": "fixed_concentration",
                    "terms": [{
                        "id": "reference:proton-solvation/tissandier1998",
                        "term": proton_term,
                    }],
                },
            },
        }),
        None,
    );
    let (by_name, by_value) = (run(&named), run(&written));
    assert_eq!(by_name.run.id, by_value.run.id);
    let got = answer(&by_name);
    assert_eq!(
        got.answer.value.to_bits(),
        answer(&by_value).answer.value.to_bits()
    );
    let width = 2.0 / (RT_KCAL * 10.0_f64.ln());
    let proton = got
        .contributions
        .iter()
        .find(|c| c.id == "reference:proton-solvation/tissandier1998")
        .expect("the proton's reference term");
    assert!((proton.at_upper.abs() - width).abs() < 1e-6, "{proton:?}");
    assert!((proton.at_lower.abs() - width).abs() < 1e-6);
    assert!((got.answer.plus - width).abs() < 1e-6, "the only source");
    let budget = by_name
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Method)
        .expect("the budget carries it");
    assert!((budget.plus / KCAL - 2.0).abs() < 1e-6);
    println!(
        "pKa {:.3} ± {:.3} with the proton at -265.9 ± 2 kcal/mol",
        got.answer.value, got.answer.plus
    );

    let mut both = named.clone();
    both.answer.as_mut().expect("block").proton = written.answer.expect("block").proton;
    assert!(refused(&both).contains("given twice"), "{}", refused(&both));
    let unknown = job(
        "pka",
        &json!({ "species": species, "proton_reference": "marcus1991" }),
        None,
    );
    assert!(refused(&unknown).contains("tissandier1998"));
    let misplaced = job(
        "redox",
        &json!({ "species": species, "proton_reference": "tissandier1998" }),
        None,
    );
    assert!(refused(&misplaced).contains("proton_reference"));
}

/// **A named electrode carries its range.** 4.28 V absolute, down by the
/// proton's 2 kcal/mol over the Faraday constant and up to 4.44 V: on a
/// reduction potential, measured against it, the reference moves `E` the
/// other way by those amounts.
#[test]
fn a_named_electrode_reference_carries_the_literature_range() {
    let species = json!([
        record(
            "Ox",
            -100.0,
            ATM,
            &json!({ "role": "oxidized", "solvation": solvation(-0.09) })
        ),
        record(
            "Red",
            -100.16,
            ATM,
            &json!({ "role": "reduced", "solvation": solvation(-0.005) })
        ),
    ]);
    let result = run(&job(
        "redox",
        &json!({
            "species": species,
            "electrons": 1,
            "electron_convention": "boltzmann",
            "electrode_reference": "she-kelly2006",
        }),
        None,
    ));
    let got = answer(&result);
    let electrode = got
        .contributions
        .iter()
        .find(|c| c.id == "reference:electrode/she-kelly2006")
        .expect("the electrode's reference term");
    let below = 2.0 * 4184.0 / 96_485.332_12;
    let (low, high) = (
        electrode.at_upper.min(electrode.at_lower),
        electrode.at_upper.max(electrode.at_lower),
    );
    assert!((low + 0.16).abs() < 1e-9, "{electrode:?}");
    assert!((high - below).abs() < 1e-6, "{electrode:?}");
    let parts = got.redox.as_ref().expect("redox parts");
    assert!((parts.absolute.value - got.answer.value - 4.28).abs() < 1e-12);
    assert!(parts.reference.contains("4.28 V"));
    // The reference was derived with the electron by Boltzmann statistics,
    // so a job counting it otherwise is refused, as for a supplied electrode.
    let other = job(
        "redox",
        &json!({
            "species": species,
            "electrons": 1,
            "electron_convention": "ion",
            "electrode_reference": "she-kelly2006",
        }),
        None,
    );
    let refusal = refused(&other);
    assert!(refusal.contains("convention"), "{refusal}");
}

fn rate(target: Option<&str>, wavenumber_terms: &Value, tunnelling: &str) -> JobSpec {
    job(
        "rate",
        &json!({
            "species": [
                record("A", -100.0, 100_000.0, &json!({ "role": "reactant" })),
                record("TS", -99.97, 100_000.0, &json!({
                    "role": "saddle",
                    "imaginary_wavenumber": -1200.0,
                    "imaginary_wavenumber_terms": wavenumber_terms,
                })),
            ],
            "molecularity": 1,
            "tunnelling": tunnelling,
        }),
        target,
    )
}

/// **A rate target string at the default temperature.** `factor of 2 in
/// k(298 K)` resolves against a rate at 298.15 K, to `k_BT ln 2` at
/// 298.15 K, and says that the temperatures differed; half a kelvin further
/// is a different rate and is refused.
#[test]
fn a_target_at_298_kelvin_resolves_against_a_rate_at_298_15() {
    let result = run(&rate(Some("factor of 2 in k(298 K)"), &json!([]), "none"));
    let target = answer(&result).target.as_ref().expect("the verdict");
    let expected = R * T * 2.0_f64.ln() / 4184.0 * KCAL;
    assert!(
        (target.tolerance / expected - 1.0).abs() < 1e-9,
        "{} vs {expected}",
        target.tolerance
    );
    let note = target.temperature_match.as_deref().expect("the statement");
    assert!(
        note.contains("298 K") && note.contains("298.15 K"),
        "{note}"
    );
    let exact = run(&rate(
        Some("factor of 2 in k(298.15 K)"),
        &json!([]),
        "none",
    ));
    let exact_target = answer(&exact).target.as_ref().expect("the verdict");
    assert_eq!(exact_target.tolerance.to_bits(), target.tolerance.to_bits());
    assert_eq!(exact_target.temperature_match, None);
    let far = refused(&rate(Some("factor of 2 in k(299 K)"), &json!([]), "none"));
    assert!(far.contains("299 K"), "{far}");
}

/// **κ carries the wavenumber's error.** With the barrier exact and ±50
/// cm⁻¹ on a 1200i cm⁻¹ mode under the Wigner correction, the rate's
/// interval is `κ(1250)/κ(1200)` up and `κ(1150)/κ(1200)` down, from the SI
/// constants; without the terms κ is held fixed and the result says so.
#[test]
fn the_transmission_coefficient_carries_the_wavenumber_error() {
    let wavenumber_terms = json!([term(TermKind::Numeric, 50.0, 50.0)]);
    let carried = run(&rate(None, &wavenumber_terms, "wigner"));
    let fixed = run(&rate(None, &json!([]), "wigner"));
    let (got, held) = (answer(&carried), answer(&fixed));
    let kappa = |wavenumber: f64| {
        let u = 6.626_070_15e-34 * 299_792_458.0 * 100.0 * wavenumber / (1.380_649e-23 * T);
        1.0 + u * u / 24.0
    };
    let up = (got.answer.value + got.answer.plus) / got.answer.value;
    let down = (got.answer.value - got.answer.minus) / got.answer.value;
    println!("kappa interval x{up:.6} / x{down:.6}");
    assert!(
        (up / (kappa(1250.0) / kappa(1200.0)) - 1.0).abs() < 1e-9,
        "{up}"
    );
    assert!(
        (down / (kappa(1150.0) / kappa(1200.0)) - 1.0).abs() < 1e-9,
        "{down}"
    );
    assert!((got.answer.value / held.answer.value - 1.0).abs() < 1e-12);
    assert!(
        got.contributions
            .iter()
            .any(|c| c.id == "TS/imaginary_wavenumber:numeric")
    );
    assert_eq!(held.answer.plus.to_bits(), 0.0_f64.to_bits());
    let parts = |info: &AnswerInfo| {
        info.rate
            .as_ref()
            .and_then(|rate| rate.transmission_uncertainty.clone())
            .expect("a statement")
    };
    assert!(parts(got).starts_with("carried"), "{}", parts(got));
    assert!(parts(held).starts_with("not propagated"), "{}", parts(held));
    // A term that reaches a real wavenumber has no saddle to describe.
    let reaching = refused(&rate(
        None,
        &json!([term(TermKind::Numeric, 50.0, 1300.0)]),
        "wigner",
    ));
    assert!(reaching.contains("real wavenumber"), "{reaching}");
}

/// An equilibrium A ⇌ B with a method term on each species and the given
/// further terms on A.
fn equilibrium(target: &str, extra_terms: &[Value], omitted: &[&str]) -> CalcResult {
    let mut a_terms = vec![term(TermKind::Method, 3.0 * KCAL, 3.0 * KCAL)];
    a_terms.extend_from_slice(extra_terms);
    run(&job(
        "equilibrium",
        &json!({ "species": [
            record("A", -100.0, 100_000.0, &json!({
                "coefficient": -1, "terms": a_terms, "omitted": omitted,
            })),
            record("B", -100.002, 100_000.0, &json!({
                "coefficient": 1,
                "terms": [term(TermKind::Method, 3.0 * KCAL, 3.0 * KCAL)],
            })),
        ]}),
        Some(target),
    ))
}

/// **The contract climbs to a target in the answer's units.** A factor in
/// `K` is `k_BT ln f` on `ΔG°`; each rung of the ladder replaces the
/// species' method terms by its own figure, the other terms kept, composed
/// linearly — a sum checked here by hand. With the target between the
/// cheapest rung and a better one, the cheapest misses, every rung is kept,
/// and the verdict names the cheapest rung that meets it. A floor above the
/// target is `not_met` naming the term; an omission is `incomplete`.
#[test]
fn the_contract_climbs_the_ladder_to_an_answer_unit_target() {
    let numeric = 0.1 * KCAL;
    let errors: Vec<f64> = workflow::contract::LADDER
        .iter()
        .map(workflow::contract::effective_error)
        .collect();
    let best = errors
        .iter()
        .copied()
        .filter(|e| e.is_finite())
        .fold(f64::INFINITY, f64::min);
    assert!(errors[0].is_finite() && best < errors[0], "{errors:?}");
    let tolerance = numeric + 0.5 * (best + errors[0]);
    let factor = (tolerance / (R * T / 4184.0 * KCAL)).exp();
    let target = format!("factor of {factor} in K(298 K)");
    let result = equilibrium(&target, &[term(TermKind::Numeric, numeric, numeric)], &[]);
    let verdict = answer(&result).target.as_ref().expect("the verdict");
    let contract = verdict.contract.as_ref().expect("the ladder");
    assert!((contract.tolerance / tolerance - 1.0).abs() < 1e-9);
    assert!(verdict.temperature_match.is_some());
    assert_eq!(contract.rungs.len(), errors.len());
    assert_eq!(contract.method_sources, ["A/method", "B/method"]);
    assert!((contract.floor - numeric).abs() < 1e-15);
    for (rung, error) in contract.rungs.iter().zip(&errors) {
        if error.is_finite() {
            assert!(
                (rung.predicted - (numeric + error)).abs() < 1e-12,
                "{rung:?}"
            );
            assert_eq!(rung.met, numeric + error <= contract.tolerance, "{rung:?}");
        } else {
            assert!(rung.predicted.is_nan() && !rung.met);
        }
    }
    assert!(!contract.rungs[0].met, "the cheapest rung misses");
    let first = contract
        .rungs
        .iter()
        .find(|rung| rung.met)
        .expect("one meets");
    assert_eq!(contract.verdict, "met");
    assert_eq!(contract.level.as_deref(), Some(first.level.as_str()));
    println!("{}", contract.statement);

    let floor = equilibrium(
        &target,
        &[term(TermKind::Numeric, 100.0 * KCAL, 100.0 * KCAL)],
        &[],
    );
    let contract = answer(&floor)
        .target
        .as_ref()
        .and_then(|t| t.contract.clone())
        .expect("the ladder");
    assert_eq!(contract.verdict, "not_met");
    assert_eq!(contract.dominant.as_deref(), Some("A/numeric"));
    assert!(contract.rungs.iter().all(|rung| !rung.met));

    let incomplete = equilibrium(&target, &[], &["an unestimated term"]);
    let contract = answer(&incomplete)
        .target
        .as_ref()
        .and_then(|t| t.contract.clone())
        .expect("the ladder");
    assert_eq!(contract.verdict, "incomplete");
    assert!(contract.statement.contains("an unestimated term"));
}

const HCN: &str = "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n";
const CN: &str = "C 0 0 0\nN 0 0 1.18\n";
const LEVEL: &str = r#"{"method":"RHF","basis":"STO-3G"}"#;
const DIELECTRIC: f64 = 78.39;

/// The computed pKa job of HCN.
fn computed_pka() -> JobSpec {
    let method: Value = serde_json::from_str(LEVEL).expect("level");
    job(
        "pka",
        &json!({
            "computed": [
                { "label": "HCN", "role": "acid", "mol": { "geom": HCN }, "method": method },
                { "label": "CN-", "role": "base", "mol": { "geom": CN, "charge": -1 },
                  "method": method },
            ],
            "solvation_model": { "solvent": "cpcm", "dielectric": DIELECTRIC },
            "proton_reference": "tissandier1998",
        }),
        None,
    )
}

/// One species by hand: its three jobs, written out here, and the record.
fn by_hand(label: &str, role: &str, geom: &str, charge: i32) -> (Value, [String; 3]) {
    let ctx = Ctx::new();
    let ran = |document: &Value| {
        let spec = JobSpec::from_json(&document.to_string()).expect("job");
        let result = workflow::execute(&ctx, &spec).expect("runs");
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        result
    };
    let method: Value = serde_json::from_str(LEVEL).expect("level");
    let optimized = ran(&json!({
        "mol": { "geom": geom, "charge": charge },
        "method": method,
        "task": { "prop": "optimize" },
    }));
    let block = optimized.opt.as_ref().expect("an optimisation");
    let at = json!({
        "geom": workflow::graph::geometry_text(&block.symbols, &block.geometry),
        "charge": charge,
        "format": "xyz",
    });
    let frequencies = ran(&json!({
        "mol": at,
        "method": method,
        "engine": { "thermo": { "temperature": T, "pressure": ATM } },
        "task": { "prop": "frequencies" },
    }));
    let mut solvent = method.clone();
    solvent["solvent"] = json!("cpcm");
    solvent["dielectric"] = json!(DIELECTRIC);
    let solvated = ran(&json!({ "mol": at, "method": solvent, "task": { "prop": "energy" } }));
    let thermo = frequencies.thermo.as_ref().expect("thermochemistry");
    let solvation = solvated.solvation.as_ref().expect("a solvation block");
    assert_eq!(
        solvation.free_energy_electrostatic.to_bits(),
        (solvation.energy_solvated - solvation.energy_gas).to_bits()
    );
    let species = json!({
        "label": label,
        "role": role,
        "temperature": thermo.temperature,
        "pressure": thermo.pressure,
        "electronic_energy": frequencies.energy.total,
        "zero_point_energy": thermo.zero_point_energy,
        "enthalpy_correction": thermo.enthalpy,
        "gibbs_correction": thermo.gibbs,
        "entropy": thermo.entropy,
        "symmetry_number": thermo.symmetry_number,
        "solvation": solvation_of(solvation.free_energy_electrostatic),
    });
    (
        species,
        [
            optimized.run.id.clone(),
            frequencies.run.id.clone(),
            solvated.run.id.clone(),
        ],
    )
}

fn solvation_of(free_energy: f64) -> Value {
    solvation(free_energy)
}

/// **A pKa fed by the solvation model is its jobs' numbers.** HCN → CN⁻ at
/// RHF/STO-3G in C-PCM water: the job's pKa, cycle free energy and
/// standard-state correction equal, to the bit, those of the pKa job over
/// records filled by hand from the same three jobs per species; the
/// correction is `RT ln(RT/p° · 1000)` from one atmosphere; the proton's
/// cited range is in the contributions; the answer has no interval, because
/// the continuum's own error is a named omission; and the pKa is printed
/// beside experiment.
#[test]
fn a_pka_from_structures_is_its_jobs_numbers_bit_for_bit() {
    let spec = computed_pka();
    let plan = workflow::plan(&spec, 4 << 30).expect("a plan");
    assert!(
        matches!(&plan.cost, CostEstimate::NotYet { not_yet } if not_yet.contains("computed species"))
    );
    assert!(plan.memory.required_bytes > 0);

    let result = run(&spec);
    let got = answer(&result);
    let (acid, acid_runs) = by_hand("HCN", "acid", HCN, 0);
    let (base, base_runs) = by_hand("CN-", "base", CN, -1);
    let hand = run(&job(
        "pka",
        &json!({ "species": [acid, base], "proton_reference": "tissandier1998" }),
        None,
    ));
    let reference = answer(&hand);
    assert_eq!(got.answer.value.to_bits(), reference.answer.value.to_bits());
    assert_eq!(
        got.free_energy.value.to_bits(),
        reference.free_energy.value.to_bits()
    );
    let correction = got
        .acidity
        .as_ref()
        .expect("parts")
        .standard_state_correction;
    assert_eq!(
        correction.to_bits(),
        reference
            .acidity
            .as_ref()
            .expect("parts")
            .standard_state_correction
            .to_bits()
    );
    let closed_form = RT_KCAL * (R * T / ATM * 1000.0).ln();
    assert!(
        (correction / KCAL - closed_form).abs() < 1e-9,
        "{correction}"
    );
    assert!((closed_form - RT_KCAL * 24.46_f64.ln()).abs() < 1e-3);

    for (label, runs) in [("HCN", acid_runs), ("CN-", base_runs)] {
        let species = got
            .species
            .iter()
            .find(|s| s.label == label)
            .expect("listed");
        let record = species.computed.as_ref().expect("provenance");
        assert_eq!(
            [
                record.optimize_run.clone(),
                record.frequencies_run.clone(),
                record.solvation_run.clone().expect("a continuum run")
            ],
            runs
        );
        assert!(record.level.contains("C-PCM"), "{}", record.level);
    }
    assert!(
        got.answer.plus.is_nan(),
        "the model's error is not estimated"
    );
    assert!(
        got.omitted
            .iter()
            .any(|o| o == workflow::answers::computed::MODEL_OMISSION)
    );
    assert!(
        got.contributions
            .iter()
            .any(|c| c.id == "reference:proton-solvation/tissandier1998")
    );
    // The job's identity is its structures, level and model: the same job
    // again is the same run id, and a different dielectric is not.
    assert_eq!(run(&computed_pka()).run.id, result.run.id);
    println!(
        "pKa(HCN), RHF/STO-3G, C-PCM (eps = {DIELECTRIC}), proton -265.9 kcal/mol: {:.2} \
         (experiment 9.21 at 25 C, CRC Handbook 84th ed.); dG(aq) = {:.2} kcal/mol, \
         standard-state correction {:.3} kcal/mol",
        got.answer.value,
        got.free_energy.value / KCAL,
        correction / KCAL
    );
}

/// **What a computed species may not carry.** Computed species on a rate
/// job, without a solvation model, with a continuum of their own, with a
/// label another species has, and a model without species.
#[test]
fn computed_species_are_refused_where_they_do_not_belong() {
    let method: Value = serde_json::from_str(LEVEL).expect("level");
    let entry = json!({ "label": "HCN", "role": "acid", "mol": { "geom": HCN }, "method": method });
    let model = json!({ "solvent": "cpcm", "dielectric": DIELECTRIC });
    let base = record(
        "CN-",
        -92.0,
        ATM,
        &json!({ "role": "base", "solvation": solvation(-0.1) }),
    );
    for (answer, says) in [
        (
            json!({ "computed": [entry], "solvation_model": model,
                    "species": [record("TS", -1.0, ATM, &json!({ "role": "saddle",
                    "imaginary_wavenumber": -100.0 }))], "molecularity": 1 }),
            "belong to a pka, redox or equilibrium job",
        ),
        (
            json!({ "computed": [entry], "species": [base], "proton_reference": "tissandier1998" }),
            "solvation_model",
        ),
        (
            json!({ "computed": [{ "label": "HCN", "role": "acid", "mol": { "geom": HCN },
                    "method": { "method": "RHF", "basis": "STO-3G", "solvent": "cpcm" } }],
                    "solvation_model": model, "species": [base],
                    "proton_reference": "tissandier1998" }),
            "the continuum is the job's",
        ),
        (
            json!({ "computed": [{ "label": "CN-", "role": "acid", "mol": { "geom": HCN },
                    "method": method }], "solvation_model": model, "species": [base],
                    "proton_reference": "tissandier1998" }),
            "unique across",
        ),
        (
            json!({ "solvation_model": model, "species": [base],
                    "proton_reference": "tissandier1998" }),
            "there are none",
        ),
    ] {
        let prop = if answer.get("molecularity").is_some() {
            "rate"
        } else {
            "pka"
        };
        let refusal = refused(&job(prop, &answer, None));
        assert!(refusal.contains(says), "{says}: {refusal}");
    }
}

/// **The electrode counts in the target's verdict.** The species carry no
/// error term, so the free energy alone has zero width and would meet any
/// tolerance; the named electrode's range (−0.16 V, +0.087 V on the absolute
/// scale) does not fit ±100 mV, so the verdict is not met and names the
/// electrode as the dominant source. Against ±200 mV it is met, still naming
/// it.
#[test]
fn the_reference_electrode_counts_in_the_target_verdict() {
    let species = json!([
        record(
            "Ox",
            -100.0,
            ATM,
            &json!({ "role": "oxidized", "solvation": solvation(-0.09) })
        ),
        record(
            "Red",
            -100.16,
            ATM,
            &json!({ "role": "reduced", "solvation": solvation(-0.005) })
        ),
    ]);
    let block = json!({
        "species": species,
        "electrons": 1,
        "electron_convention": "boltzmann",
        "electrode_reference": "she-kelly2006",
    });
    let electrode = "reference:electrode/she-kelly2006";
    let missed = run(&job("redox", &block, Some("100 mV")));
    let verdict = answer(&missed).target.as_ref().expect("target");
    assert!(!verdict.met, "{verdict:?}");
    assert_eq!(verdict.dominant.as_deref(), Some(electrode));
    assert!(
        verdict.requirements.iter().any(|r| r.id == electrode),
        "{verdict:?}"
    );
    let met = run(&job("redox", &block, Some("200 mV")));
    let verdict = answer(&met).target.as_ref().expect("target");
    assert!(verdict.met, "{verdict:?}");
    assert_eq!(verdict.dominant.as_deref(), Some(electrode));
}

// ---------------------------------------------------------------------------
// Climbing the contract from an answer job: `answer.climb = true`.
//
// The reference is the hand assembly again: the climbed answer equals the
// same relation over records filled here from the same ordinary jobs —
// optimisation, frequencies, and the single point at the share of the
// tolerance with `task.target` — each written out here by hand.
// ---------------------------------------------------------------------------

const H2: &str = "H 0 0 0\nH 0 0 0.71\n";
const LI2: &str = "Li 0 0 0\nLi 0 0 2.70\n";
const LIH: &str = "Li 0 0 0\nH 0 0 1.51\n";

/// A tolerance on ΔG° of `H2 + Li2 → 2 LiH` a twentieth above the cheapest
/// rung's claim for a closed shell, in Hartree, and the target that spells
/// it. Under the one-level rule the claim is taken once for the relation, so
/// this is met at the cheapest rung; the split rule needed four times it.
fn loose() -> (f64, String) {
    use qemicore::workflow::contract::{LADDER, SpinClass, effective_error_for};
    let tolerance = effective_error_for(&LADDER[0], Some(SpinClass::ClosedShell)) * 1.05;
    (tolerance, format!("{tolerance} Ha"))
}

/// A gas-phase equilibrium whose species are given as structures.
fn computed_equilibrium(species: &[(&str, &str, i32)], target: &str, climb: bool) -> JobSpec {
    let method: Value = serde_json::from_str(LEVEL).expect("level");
    let computed: Vec<Value> = species
        .iter()
        .map(|(label, geom, coefficient)| {
            json!({ "label": label, "coefficient": coefficient, "mol": { "geom": geom },
                    "method": method })
        })
        .collect();
    let mut block = json!({ "computed": computed });
    if climb {
        block["climb"] = json!(true);
    }
    job("equilibrium", &block, Some(target))
}

/// One gas-phase species by hand: its optimisation, its frequencies and a
/// single point with `task.target` and `task.level` at the optimised
/// structure, and the record those give: the thermal corrections of the
/// frequencies job, the energy, terms and omissions of the single point.
fn climbed_by_hand(
    label: &str,
    geom: &str,
    coefficient: i32,
    target: &str,
    level: &str,
) -> (Value, CalcResult) {
    let ctx = Ctx::new();
    let ran = |document: &Value| {
        let spec = JobSpec::from_json(&document.to_string()).expect("job");
        let result = workflow::execute(&ctx, &spec).expect("runs");
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        result
    };
    let method: Value = serde_json::from_str(LEVEL).expect("level");
    let optimized = ran(&json!({
        "mol": { "geom": geom }, "method": method, "task": { "prop": "optimize" },
    }));
    let block = optimized.opt.as_ref().expect("an optimisation");
    let at = json!({
        "geom": workflow::graph::geometry_text(&block.symbols, &block.geometry),
        "format": "xyz",
    });
    let frequencies = ran(&json!({
        "mol": at,
        "method": method,
        "engine": { "thermo": { "temperature": T, "pressure": ATM } },
        "task": { "prop": "frequencies" },
    }));
    let single = ran(&json!({
        "mol": at,
        "task": { "prop": "energy", "target": target, "level": level },
    }));
    let thermo = frequencies.thermo.as_ref().expect("thermochemistry");
    let record = json!({
        "label": label,
        "coefficient": coefficient,
        "temperature": thermo.temperature,
        "pressure": thermo.pressure,
        "electronic_energy": single.energy.total,
        "zero_point_energy": thermo.zero_point_energy,
        "enthalpy_correction": thermo.enthalpy,
        "gibbs_correction": thermo.gibbs,
        "entropy": thermo.entropy,
        "symmetry_number": thermo.symmetry_number,
        "terms": single.unc.terms.iter().map(|term| json!({ "term": term })).collect::<Vec<_>>(),
        "omitted": single.unc.omitted,
    });
    (record, single)
}

/// **A gas-phase answer from structures climbs to its target, and is its
/// jobs' numbers.** `H2 + Li2 → 2 LiH` from structures at RHF/STO-3G, a
/// pinned level the contract claims nothing for, with a tolerance on ΔG°
/// just above the cheapest rung's claim: the first pass is not met under the
/// contract, one level is chosen for the relation, each species is re-run as
/// a single point with that level named, and the climbed equilibrium equals,
/// to the bit, the equilibrium job over records filled here by hand from the
/// same jobs, whose single points have the climb's run ids. Afterwards the
/// target is met under the contract, at one level, with its claim taken
/// once. Without `climb` the job is the job it was: `climb = false` is not
/// in its document and does not move its run id.
#[test]
fn a_gas_phase_answer_from_structures_climbs_to_its_target() {
    let (tolerance, target) = loose();
    let species = [("H2", H2, -1), ("Li2", LI2, -1), ("LiH", LIH, 2)];
    let plain = computed_equilibrium(&species, &target, false);
    let mut off = plain.clone();
    off.answer.as_mut().expect("block").climb = false;
    assert!(!off.to_json().expect("json").contains("climb"));
    let climbing = computed_equilibrium(&species, &target, true);
    let budget = 4 << 30;
    let id = |spec: &JobSpec| workflow::plan(spec, budget).expect("a plan").run_id;
    assert_eq!(id(&plain), id(&off));
    assert_ne!(id(&plain), id(&climbing));

    let result = run(&climbing);
    let got = answer(&result);
    let climb = got.climb.as_ref().expect("a climb report");
    assert!(climb.climbed, "{:?}", climb.reason);
    assert!(
        climb.rule.contains("taken once for the relation"),
        "{}",
        climb.rule
    );
    // Every species is held against the relation's tolerance, not a share.
    assert_eq!(
        climb.species_tolerance.to_bits(),
        got.target.as_ref().expect("target").tolerance.to_bits()
    );
    assert!((climb.species_tolerance - tolerance).abs() <= 1e-15 * tolerance);
    assert!(!climb.before.met);
    assert_eq!(climb.before.unclaimed, ["H2", "Li2", "LiH"]);
    let level = climb.level.as_deref().expect("one level");
    assert_eq!(level, "RHF/6-31G", "the cheapest that claims the tolerance");
    assert!(climb.abandoned.is_empty());
    let after = climb.after.as_ref().expect("after");
    assert!(after.met && after.unclaimed.is_empty(), "{after:?}");
    assert_eq!(after.level.as_deref(), Some(level));
    assert!(after.levels.is_empty());
    // The claim once: the level's, not four of them.
    let claimed = after.claimed.expect("a claim");
    assert!(
        claimed <= tolerance && claimed > 0.9 * tolerance / 1.05,
        "{claimed}"
    );

    let text = format!("{} Ha", climb.species_tolerance);
    let mut records = Vec::new();
    for (label, geom, coefficient) in species {
        let (record, single) = climbed_by_hand(label, geom, coefficient, &text, level);
        let climbed = climb
            .species
            .iter()
            .find(|found| found.name == label)
            .expect("re-run");
        assert_eq!(climbed.target, text);
        assert_eq!(
            climbed.run_id.as_deref(),
            Some(single.run.id.as_str()),
            "{label}"
        );
        assert_eq!(climbed.level.as_deref(), Some(level), "{label}");
        assert_eq!(single.plan.level, level, "{label}");
        assert_eq!(climbed.claim.expect("a claim").to_bits(), claimed.to_bits());
        assert!(
            climbed.escalated_from.is_empty(),
            "a named level never climbs"
        );
        assert!(
            single.plan.rationale.starts_with("named <- task.level"),
            "{}",
            single.plan.rationale
        );
        records.push(record);
    }
    let hand = run(&job(
        "equilibrium",
        &json!({ "species": records }),
        Some(&target),
    ));
    let reference = answer(&hand);
    assert_eq!(got.answer.value.to_bits(), reference.answer.value.to_bits());
    assert_eq!(
        got.free_energy.value.to_bits(),
        reference.free_energy.value.to_bits()
    );
    assert_eq!(
        got.free_energy.plus.to_bits(),
        reference.free_energy.plus.to_bits()
    );
    assert_eq!(
        got.target.as_ref().map(|t| t.met),
        reference.target.as_ref().map(|t| t.met)
    );
}

/// **A tolerance the split rule refused is met, and the species climb
/// together.** The tolerance is set between `MP2/cc-pVTZ`'s claim and that
/// claim plus half the runs' own terms: a quarter of it is below every
/// rung's claim, so under the split rule every species was refused. Under
/// the one-level rule the relation is run at `MP2/cc-pVTZ`; its runs' own
/// terms push it past the tolerance; and all three species are re-run at the
/// next level that holds. The report names the level abandoned, and no
/// species is left behind on it.
#[test]
fn the_species_of_a_relation_climb_together() {
    use qemicore::common::schema::error_term::TermKind;
    use qemicore::workflow::contract::{JobClass, LADDER, Row, SpinClass, effective_error_in};
    let rung = LADDER
        .iter()
        .find(|rung| rung.method == "MP2" && rung.basis == "cc-pVTZ")
        .expect("the rung");
    // Every species is a closed shell of the first row: the relation's claim
    // is that class's, the widest over three alike.
    let class = JobClass {
        spin: Some(SpinClass::ClosedShell),
        row: Some(Row::FirstRow),
    };
    let claim = effective_error_in(rung, class);
    let species = [("H2", H2, -1), ("Li2", LI2, -1), ("LiH", LIH, 2)];
    // The runs' own terms at that level, through the relation: every term
    // but the method and basis ones, times |ν|.
    let own: f64 = species
        .iter()
        .map(|(label, geom, coefficient)| {
            let (_, single) = climbed_by_hand(label, geom, *coefficient, "1 Ha", "MP2/cc-pVTZ");
            let own: f64 = single
                .unc
                .terms
                .iter()
                .filter(|term| !matches!(term.kind, TermKind::Method | TermKind::Basis))
                .map(|term| term.minus.max(term.plus))
                .sum();
            f64::from(coefficient.unsigned_abs()) * own
        })
        .sum();
    assert!(own > 0.0);
    let tolerance = claim + 0.5 * own;
    let result = run(&computed_equilibrium(
        &species,
        &format!("{tolerance} Ha"),
        true,
    ));
    let got = answer(&result);
    let climb = got.climb.as_ref().expect("a climb report");
    assert!(climb.climbed, "{:?}", climb.reason);
    assert_eq!(climb.abandoned, ["MP2/cc-pVTZ"]);
    let level = climb.level.as_deref().expect("one level");
    assert_ne!(level, "MP2/cc-pVTZ");
    let after = climb.after.as_ref().expect("after");
    assert!(after.met, "{after:?}");
    assert_eq!(after.level.as_deref(), Some(level));
    assert!(after.claimed.expect("a claim") < claim);
    assert_eq!(climb.species.len(), 3);
    for found in &climb.species {
        assert_eq!(found.level.as_deref(), Some(level), "{}", found.name);
        assert!(found.refused.is_none());
    }
    println!("abandoned MP2/cc-pVTZ for {level} at a tolerance of {tolerance:.6e} Eh");
}

/// **What an answer job may not climb, refused by name.** A pKa from
/// structures is solvated, and the continuum refuses the contract in its own
/// words — no fallback to a gas-phase climb beside a continuum energy at the
/// entry's level. A climb without a target, and one over supplied records,
/// are refused at the door too.
#[test]
fn a_climb_is_refused_where_the_contract_cannot_go() {
    let mut solvated = computed_pka();
    solvated.answer.as_mut().expect("block").climb = true;
    solvated.task.target = Some("1 pKa".into());
    let refusal = refused(&solvated);
    assert!(refusal.contains("solvated (cpcm)"), "{refusal}");
    assert!(refusal.contains("accuracy contract"), "{refusal}");
    assert!(refusal.contains("No fallback"), "{refusal}");

    let species = [("H2", H2, -1), ("Li2", LI2, -1), ("LiH", LIH, 2)];
    let mut untargeted = computed_equilibrium(&species, "1 Ha", true);
    untargeted.task.target = None;
    assert!(refused(&untargeted).contains("towards task.target"));
    let supplied = job(
        "equilibrium",
        &json!({ "climb": true, "species": [
            record("A", -1.0, ATM, &json!({ "coefficient": -1 })),
            record("B", -1.1, ATM, &json!({ "coefficient": 1 })),
        ] }),
        Some("1 Ha"),
    );
    assert!(refused(&supplied).contains("over supplied records"));
}

/// **A tolerance no level claims is refused by name, and the first answer
/// stands.** Two hydrogen molecules from different starting structures, a
/// factor of two in `K`: `k_BT ln 2` is below every level's claim on a
/// relative energy, so no level is chosen; the report names both species
/// with the refusal and the narrowest claim there is, nothing is re-run, and
/// the answer is the first pass's.
#[test]
fn an_answer_climb_refuses_an_unreachable_tolerance_by_name() {
    let result = run(&computed_equilibrium(
        &[("H2a", H2, -1), ("H2b", "H 0 0 0\nH 0 0 0.76\n", 1)],
        "factor of 2 in K",
        true,
    ));
    let got = answer(&result);
    let climb = got.climb.as_ref().expect("a climb report");
    assert!(!climb.climbed && climb.after.is_none());
    assert!(
        climb
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("first answer stands"))
    );
    assert_eq!(climb.species.len(), 2);
    for species in &climb.species {
        let refusal = species.refused.as_deref().expect("refused");
        assert!(refusal.starts_with("TARGET_UNREACHABLE"), "{refusal}");
        assert!(
            refusal.contains("the narrowest claim of a level every species"),
            "{refusal}"
        );
        assert!(
            refusal.contains("focal-point"),
            "the composite, for closed shells: {refusal}"
        );
        assert!(species.run_id.is_none());
    }
    // The interval is NaN, the budget being incomplete: compared as JSON.
    assert_eq!(
        serde_json::to_string(&climb.first_answer).expect("json"),
        serde_json::to_string(&got.answer).expect("json")
    );
}
