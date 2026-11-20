//! Targets in the answer's units: the inverse of each relation, checked by
//! running the relation forward again and against tolerances worked out in
//! kcal/mol from SI constants.

mod answers_support;

use answers_support::{CHARGE, NA, kcal, record, rt_kcal, source, with_source};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_opt::answers::redox::{self, ElectronConvention, Reference};
use qemicore_opt::answers::references;
use qemicore_opt::answers::solution::{Solvated, Solvation, SolvationConvention};
use qemicore_opt::answers::target::{self, Relation, Target};
use qemicore_opt::answers::tst::{self, Symmetry, Tunnelling};
use qemicore_opt::answers::{StandardState, State};
use qemicore_uq::propagate::{Propagated, Quantity, linear, monotone};

const T: f64 = 298.15;

/// An energy in Hartree with these `(id, kcal/mol)` terms, composed by
/// `combination`.
fn budget(ctx: &Ctx, terms: &[(&str, f64)], combination: Combination) -> Propagated {
    let quantity = Quantity::with_terms(
        "ΔG",
        15.0 * kcal(),
        terms.iter().map(|(id, magnitude)| {
            (
                *id,
                ErrorTerm::symmetric(
                    TermKind::Method,
                    magnitude * kcal(),
                    ConfidenceBasis::Calibrated,
                ),
            )
        }),
    );
    linear::run(ctx, "ΔG", &[(1.0, &quantity)], 0.0, combination).unwrap()
}

/// Each target resolves to the tolerance its relation implies, in kcal/mol
/// from SI constants: `RT ln f`, `x RT ln 10`, `n F V`.
#[test]
fn each_target_resolves_to_its_energy_tolerance() {
    let in_kcal = |text: &str, relation: Relation| {
        target::resolve(&target::parse(text).unwrap(), &relation).unwrap() / kcal()
    };
    let rate = Relation::Rate { temperature: T };
    let two = rt_kcal(T) * 2.0_f64.ln();
    assert!((two - 0.4107).abs() < 1e-4);
    assert!((in_kcal("factor of 2 in k(298.15 K)", rate) - two).abs() < 1e-8);
    assert!((in_kcal("factor of 2 in k", rate) - two).abs() < 1e-8);
    // The plan's own example runs the other way: 1 kcal/mol is a factor 5.4.
    let tolerance = in_kcal("factor of 5.4076 in k", rate);
    assert!((tolerance - 1.0).abs() < 1e-5);
    let hot = Relation::Equilibrium { temperature: 600.0 };
    let ten = rt_kcal(600.0) * std::f64::consts::LN_10;
    assert!((in_kcal("factor of 10 in K(600 K)", hot) - ten).abs() < 1e-8);

    let pka = Relation::Pka { temperature: T };
    let half = 0.5 * rt_kcal(T) * std::f64::consts::LN_10;
    assert!((half - 0.682).abs() < 1e-3);
    assert!((in_kcal("±0.5 pKa units", pka) - half).abs() < 1e-8);

    let faraday = CHARGE * NA / 4184.0;
    for electrons in [1_u32, 2] {
        let relation = Relation::Potential { electrons };
        let expected = f64::from(electrons) * 0.030 * faraday;
        assert!((in_kcal("±30 mV", relation) - expected).abs() < 1e-8);
    }
    assert!((0.030 * faraday - 0.6918).abs() < 1e-4);

    // An energy target is itself, whatever the answer.
    for relation in [
        Relation::Energy,
        rate,
        pka,
        Relation::Potential { electrons: 2 },
    ] {
        assert!((in_kcal("1 kcal/mol", relation) - 1.0).abs() < 1e-9);
    }
    assert!((in_kcal("4.184 kJ/mol", Relation::Energy) - 1.0).abs() < 1e-9);
}

/// The inverse is exact: a budget of exactly the resolved tolerance, carried
/// forward through the relation, lands on the target.
#[test]
fn the_resolved_tolerance_carried_forward_is_the_target() {
    let ctx = Ctx::new();
    let kt = 1.380_649e-23 * T / answers_support::HARTREE_J;
    for factor in [1.5, 2.0, 10.0] {
        let wanted = Target::RateFactor {
            factor,
            temperature: Some(T),
        };
        let relation = Relation::Rate { temperature: T };
        let tolerance = target::resolve(&wanted, &relation).unwrap();
        let exact = budget(&ctx, &[("method", tolerance / kcal())], Combination::Linear);
        let rate = monotone::boltzmann(&ctx, "k", &exact, kt, 1.0e13).unwrap();
        assert!((rate.factor_up() / factor - 1.0).abs() < 1e-8);
        assert!((rate.factor_down() / factor - 1.0).abs() < 1e-8);

        // On the tolerance the target is met; a part in a million over, not.
        let verdict = target::run(&ctx, &wanted, &relation, &exact).unwrap();
        assert!(verdict.met && verdict.requirements.is_empty());
        let over = budget(
            &ctx,
            &[("method", tolerance / kcal() * (1.0 + 1e-6))],
            Combination::Linear,
        );
        let verdict = target::run(&ctx, &wanted, &relation, &over).unwrap();
        assert!(!verdict.met);
        assert!((verdict.uniform_scale.unwrap() - 1.0 / (1.0 + 1e-6)).abs() < 1e-12);
    }
}

fn requirement<'a>(assessment: &'a target::Assessment, id: &str) -> &'a target::Requirement {
    assessment
        .requirements
        .iter()
        .find(|r| r.id == id)
        .expect("a requirement per source")
}

/// Which term must shrink, and to what, by closed form under each rule:
/// method 1.0, basis 0.3, grid 0.05 kcal/mol against a 1 kcal/mol target.
#[test]
fn an_unmet_target_says_which_term_must_shrink_and_by_how_much() {
    let ctx = Ctx::new();
    let terms = [("method", 1.0), ("basis", 0.3), ("grid", 0.05)];
    let wanted = target::parse("1 kcal/mol").unwrap();
    let assess = |target: &Target, combination| {
        target::run(
            &ctx,
            target,
            &Relation::Energy,
            &budget(&ctx, &terms, combination),
        )
        .unwrap()
    };
    let in_kcal = |value: Option<f64>| value.map(|v| v / kcal());

    // Linear: 1.35 achieved. Method alone must come down to 1 − 0.35.
    let linear = assess(&wanted, Combination::Linear);
    assert!(!linear.met);
    assert!((linear.achieved.unwrap() / kcal() - 1.35).abs() < 1e-9);
    assert!((linear.uniform_scale.unwrap() - 1.0 / 1.35).abs() < 1e-12);
    assert_eq!(linear.requirements[0].id, "method");
    let method = requirement(&linear, "method");
    assert!((method.current / kcal() - 1.0).abs() < 1e-9);
    assert!((in_kcal(method.required).unwrap() - 0.65).abs() < 1e-9);
    assert!((method.floor / kcal() - 0.35).abs() < 1e-9);
    // Removing the basis term entirely still leaves 1.05: not enough alone.
    let basis = requirement(&linear, "basis");
    assert!(basis.required.is_none());
    assert!((basis.floor / kcal() - 1.05).abs() < 1e-9);
    assert_eq!(linear.basis, Some(ConfidenceBasis::Calibrated));

    // Quadrature: √(1 + 0.09 + 0.0025) achieved; method to √(1 − 0.0925).
    let quadrature = assess(&wanted, Combination::Quadrature);
    assert!((quadrature.achieved.unwrap() / kcal() - 1.0925_f64.sqrt()).abs() < 1e-9);
    let method = requirement(&quadrature, "method");
    assert!((in_kcal(method.required).unwrap() - 0.9075_f64.sqrt()).abs() < 1e-9);
    assert!(requirement(&quadrature, "basis").required.is_none());

    // Worst case: the largest term is the budget, so anything above
    // 1 kcal/mol is met and half of it needs the method term at 0.5 and no
    // other.
    let above = target::parse("1.001 kcal/mol").unwrap();
    assert!(assess(&above, Combination::WorstCase).met);
    assert!(!assess(&above, Combination::Linear).met);
    let half = target::parse("0.5 kcal/mol").unwrap();
    let worst = assess(&half, Combination::WorstCase);
    assert!((in_kcal(requirement(&worst, "method").required).unwrap() - 0.5).abs() < 1e-9);
    assert!(requirement(&worst, "grid").required.is_none());

    // Making the stated change meets the target (a hair inside it, the two
    // sides of the comparison having been converted from kcal/mol separately).
    let improved = [("method", 0.65 - 1e-9), ("basis", 0.3), ("grid", 0.05)];
    let verdict = target::run(
        &ctx,
        &wanted,
        &Relation::Energy,
        &budget(&ctx, &improved, Combination::Linear),
    )
    .unwrap();
    assert!(verdict.met);
}

fn rate_with(ctx: &Ctx, method_kcal: f64) -> tst::Rate {
    let molar = StandardState::MOLAR;
    let method = |kcal_per_mol| {
        source(
            "method",
            TermKind::Method,
            kcal_per_mol,
            ConfidenceBasis::Heuristic,
        )
    };
    let grid = source("grid", TermKind::Numeric, 0.05, ConfidenceBasis::Bound);
    // The method error is larger at the saddle than at the minimum; the part
    // they share cancels and the difference is what the barrier carries.
    let reactant: [State; 1] = [with_source(record("R", T, molar, 0.0, 0.0), method(1.0))];
    let saddle = with_source(
        with_source(
            record("TS", T, molar, 18.0, 20.0),
            method(1.0 + method_kcal),
        ),
        grid,
    );
    tst::run(
        ctx,
        &tst::Input {
            reactants: &reactant,
            saddle: &saddle,
            products: None,
            molecularity: 1,
            imaginary_wavenumber: -800.0,
            symmetry: Symmetry::InPartitionFunctions,
            tunnelling: Tunnelling::Wigner,
            combination: Combination::Linear,
        },
    )
    .unwrap()
}

/// The loop the contract will run: a rate misses "factor of 2", the
/// assessment names the barrier's method term and the size it must reach, and
/// a rate rebuilt with that term is within the factor — exactly.
#[test]
fn a_rate_target_closes_the_loop_through_the_barrier() {
    let ctx = Ctx::new();
    let wanted = target::parse("factor of 2 in k(298.15 K)").unwrap();
    let rate = rate_with(&ctx, 1.0);
    let relation = Relation::Rate {
        temperature: rate.temperature,
    };
    assert!(rate.constant.factor_up() > 5.0);
    let verdict = target::run(&ctx, &wanted, &relation, &rate.free_energy_of_activation).unwrap();
    assert!(!verdict.met);
    assert_eq!(verdict.basis, Some(ConfidenceBasis::Heuristic));
    let method = &verdict.requirements[0];
    assert_eq!(
        (method.id.as_str(), method.kind),
        ("method", TermKind::Method)
    );
    let required = method.required.unwrap() / kcal();
    assert!((required - (rt_kcal(T) * 2.0_f64.ln() - 0.05)).abs() < 1e-8);
    // The grid term cannot do it: with it gone the barrier is still ±1.
    let grid = requirement(&verdict, "grid");
    assert!(grid.required.is_none() && (grid.floor / kcal() - 1.0).abs() < 1e-9);

    let improved = rate_with(&ctx, required);
    assert!((improved.constant.factor_up() / 2.0 - 1.0).abs() < 1e-8);
    let again = target::run(
        &ctx,
        &wanted,
        &relation,
        &improved.free_energy_of_activation,
    )
    .unwrap();
    assert!(again.met || (again.uniform_scale.unwrap() - 1.0).abs() < 1e-12);

    // The rate constant itself is not the governing energy, and is refused.
    assert!(matches!(
        target::run(&ctx, &wanted, &relation, &rate.constant),
        Err(QError::Unsupported { .. })
    ));
    // A target naming another temperature is a different rate: more than
    // half a kelvin away (`k(298 K)` resolves against 298.15 K, within
    // `TEMPERATURE_MATCH_KELVIN`).
    let elsewhere = target::parse("factor of 2 in k(299 K)").unwrap();
    assert!(matches!(
        target::run(&ctx, &elsewhere, &relation, &rate.free_energy_of_activation),
        Err(QError::InvalidInput { .. })
    ));
}

/// A linear answer brings its reference's uncertainty along on the energy
/// scale: a relative pKa of ±(0.3 computed + 0.1 reference) against ±0.5.
#[test]
fn a_linear_answer_is_assessed_with_every_source_that_acts_on_it() {
    let ctx = Ctx::new();
    let relation = Relation::Pka { temperature: T };
    let per_unit = target::energy_per_unit(&relation).unwrap();
    assert!((per_unit / kcal() - rt_kcal(T) * std::f64::consts::LN_10).abs() < 1e-8);
    let term = |magnitude: f64| {
        ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Calibrated)
    };
    let pka = Quantity::with_terms("pKa", 4.5, [("cycle", term(0.3)), ("reference", term(0.1))]);
    let pka = linear::run(&ctx, "pKa", &[(1.0, &pka)], 0.0, Combination::Linear).unwrap();
    let energy = target::energy_equivalent(&ctx, &relation, &pka).unwrap();
    assert!((energy.plus / per_unit - 0.4).abs() < 1e-12);
    let half = target::parse("±0.5 pKa units").unwrap();
    assert!(target::run(&ctx, &half, &relation, &energy).unwrap().met);
    let third = target::parse("0.3 pKa").unwrap();
    let verdict = target::run(&ctx, &third, &relation, &energy).unwrap();
    assert!(!verdict.met);
    let cycle = requirement(&verdict, "cycle");
    assert!((cycle.required.unwrap() / per_unit - 0.2).abs() < 1e-12);
    // A potential: 20 mV computed plus 25 mV of reference against ±30 mV.
    let volts = Relation::Potential { electrons: 1 };
    let potential = Quantity::with_terms("E", 0.49, [("cycle", term(0.020)), ("SHE", term(0.025))]);
    let potential = linear::run(&ctx, "E", &[(1.0, &potential)], 0.0, Combination::Linear).unwrap();
    let energy = target::energy_equivalent(&ctx, &volts, &potential).unwrap();
    let verdict = target::run(&ctx, &target::parse("30 mV").unwrap(), &volts, &energy).unwrap();
    assert!(!verdict.met);
    assert_eq!(verdict.requirements[0].id, "SHE");
    let per_volt = target::energy_per_unit(&volts).unwrap();
    assert!((verdict.requirements[0].required.unwrap() / per_volt - 0.010).abs() < 1e-12);
}

/// A one-electron couple against the named SHE (4.28 V, `−2 kcal/mol / F`,
/// `+0.16 V`), with ±0.5 kcal/mol of method error on the reduced form, and a
/// ±50 mV target. Worked by hand with `F = e N_A` = 23.06 kcal/(mol·V): the
/// free energy alone is ±21.7 mV and meets it; with the electrode the budget
/// on `ΔG° + F·E_ref` is `−(0.5 + 2.0)` and `+(0.5 + 0.16 F)` kcal/mol, the
/// electrode dominates, and it alone would have to come down to
/// `50 mV − 0.5/F`.
#[test]
fn the_reference_electrode_counts_in_a_potential_target() {
    let ctx = Ctx::new();
    let faraday = CHARGE * NA / 4184.0;
    let solvated = |label: &str, gas: f64, solvation: f64| Solvated {
        gas: record(label, T, StandardState::ATMOSPHERE, gas, gas),
        solvation: Solvation {
            free_energy: Quantity::exact(format!("ΔGsolv({label})"), solvation * kcal()),
            convention: SolvationConvention::FixedConcentration,
        },
    };
    let oxidized = solvated("Ox", 0.0, -10.0);
    let mut reduced = solvated("Red", -60.0, -60.0);
    reduced.gas = with_source(
        reduced.gas,
        source("method", TermKind::Method, 0.5, ConfidenceBasis::Calibrated),
    );
    let she = references::electrode("she-kelly2006").unwrap();
    let electrode_id = "reference:electrode/she-kelly2006";
    let reference = Reference {
        label: she.label.into(),
        absolute_potential: Quantity::with_terms(
            "E(SHE)",
            she.absolute_potential,
            [(electrode_id, she.term.clone())],
        ),
        convention: ElectronConvention::Boltzmann,
    };
    let found = redox::run(
        &ctx,
        &redox::Input {
            oxidized: &oxidized,
            reduced: &reduced,
            electrons: 1,
            convention: ElectronConvention::Boltzmann,
            reference: &reference,
            combination: Combination::Linear,
        },
    )
    .unwrap();
    let relation = Relation::Potential { electrons: 1 };
    let wanted = target::parse("±50 mV").unwrap();

    // The free energy alone: 0.5/F = 21.7 mV against 50, met — the electrode
    // is not in it.
    let alone = target::run(&ctx, &wanted, &relation, &found.free_energy).unwrap();
    assert!(alone.met && alone.dominant.as_deref() == Some("method"));

    // Every source on the answer, oriented as ΔG°: the electrode's upper side
    // stays on the upper side.
    let budget =
        target::answer_budget(&ctx, &relation, &found.relative, &found.free_energy).unwrap();
    let below = 2.0 * 4184.0 / (CHARGE * NA);
    assert!((she.term.minus - below).abs() < 1e-9);
    assert!((budget.plus / kcal() - (0.5 + 0.16 * faraday)).abs() < 1e-7);
    assert!((budget.minus / kcal() - (0.5 + below * faraday)).abs() < 1e-7);
    // E = −ΔG/F − E_ref, so −F·E is ΔG + F·E_ref.
    let cell = found.free_energy.value + she.absolute_potential * faraday * kcal();
    assert!((budget.value - cell).abs() < 1e-9 * cell.abs());

    let verdict = target::assess(
        &ctx,
        &wanted,
        &relation,
        &found.relative,
        &found.free_energy,
    )
    .unwrap();
    assert!(!verdict.met);
    assert_eq!(verdict.dominant.as_deref(), Some(electrode_id));
    assert_eq!(verdict.requirements[0].id, electrode_id);
    let tolerance = 0.050 * faraday;
    assert!((verdict.tolerance / kcal() - tolerance).abs() < 1e-7);
    assert!((verdict.achieved.unwrap() / kcal() - (0.5 + 0.16 * faraday)).abs() < 1e-7);
    let electrode = requirement(&verdict, electrode_id);
    assert!((electrode.current / kcal() - 0.16 * faraday).abs() < 1e-7);
    assert!((electrode.required.unwrap() / kcal() - (tolerance - 0.5)).abs() < 1e-7);
    assert!(
        (electrode.required.unwrap() / kcal() / faraday - (0.050 - 0.5 / faraday)).abs() < 1e-9
    );
    // The method term cannot meet it: without it the electrode's 160 mV stays.
    let method = requirement(&verdict, "method");
    assert!(method.required.is_none());
    assert!((method.floor / kcal() - 0.16 * faraday).abs() < 1e-7);

    // A target the electrode fits inside is met, and still names it.
    let wide = target::parse("200 mV").unwrap();
    let verdict =
        target::assess(&ctx, &wide, &relation, &found.relative, &found.free_energy).unwrap();
    assert!(verdict.met && verdict.requirements.is_empty());
    assert_eq!(verdict.dominant.as_deref(), Some(electrode_id));

    // A rate is assessed on its governing energy exactly as before.
    let rate = rate_with(&ctx, 1.0);
    let k = Relation::Rate {
        temperature: rate.temperature,
    };
    let two = target::parse("factor of 2 in k").unwrap();
    assert_eq!(
        target::assess(
            &ctx,
            &two,
            &k,
            &rate.constant,
            &rate.free_energy_of_activation
        )
        .unwrap(),
        target::run(&ctx, &two, &k, &rate.free_energy_of_activation).unwrap()
    );
    // A potential whose answer is not a linear quantity is refused.
    assert!(matches!(
        target::assess(&ctx, &wanted, &relation, &rate.constant, &found.free_energy),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn an_incomplete_budget_never_meets_a_target() {
    let ctx = Ctx::new();
    let mut quantity = Quantity::exact("ΔG", 0.02);
    quantity.omitted.push("basis-set incompleteness".into());
    let open = linear::run(&ctx, "ΔG", &[(1.0, &quantity)], 0.0, Combination::Linear).unwrap();
    let wanted = target::parse("100 kcal/mol").unwrap();
    let verdict = target::run(&ctx, &wanted, &Relation::Energy, &open).unwrap();
    assert!(!verdict.met && verdict.achieved.is_none() && verdict.basis.is_none());
    assert!(verdict.uniform_scale.is_none() && verdict.requirements.is_empty());

    // An exact energy meets any target, on no basis at all.
    let exact = budget(&ctx, &[], Combination::Linear);
    let verdict = target::run(&ctx, &wanted, &Relation::Energy, &exact).unwrap();
    assert!(verdict.met && verdict.basis.is_none() && verdict.uniform_scale.is_none());

    ctx.cancel_token().cancel();
    assert!(matches!(
        target::run(&ctx, &wanted, &Relation::Energy, &exact),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn targets_in_unknown_units_are_refused_with_the_forms_that_work() {
    for text in ["2 furlongs", "factor of 2 in q", "30 mA", "5 %", "twice"] {
        let QError::InvalidInput { field, message } = target::parse(text).unwrap_err() else {
            panic!("{text:?} must be an input error");
        };
        assert_eq!(field, "task.target");
        assert!(message.contains("pKa units") && message.contains("factor of 2 in k"));
    }
}
