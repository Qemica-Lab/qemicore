//! Equilibrium constants and populations against closed forms from SI
//! constants, the ideal-gas law, and finite differences of the crate's own
//! thermochemistry.

mod answers_support;

use answers_support::{ATM, BAR, R, hydrogen_exchange, kcal, record, rt_kcal, source, with_source};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_opt::answers::equilibrium::{self, Conformer, Equilibrium, Input, Participant};
use qemicore_opt::answers::{StandardState, State};
use qemicore_uq::propagate::{Quantity, Remainder, Route, linear};

fn constant(ctx: &Ctx, species: &[(i32, &State)]) -> qemicore_common::Result<Equilibrium> {
    let participants: Vec<Participant<'_>> = species
        .iter()
        .map(|(coefficient, state)| Participant {
            coefficient: *coefficient,
            state,
        })
        .collect();
    equilibrium::run(
        ctx,
        &Input {
            participants: &participants,
            combination: Combination::Linear,
        },
    )
}

#[test]
fn k_is_the_boltzmann_factor_of_the_reaction_free_energy() {
    let ctx = Ctx::new();
    let t = 298.15;
    let molar = StandardState::MOLAR;
    let a = record("A", t, molar, 0.0, 0.0);
    let b = with_source(
        record("B", t, molar, -3.0, -1.5),
        source("method", TermKind::Method, 1.0, ConfidenceBasis::Calibrated),
    );
    let k = constant(&ctx, &[(-1, &a), (1, &b)]).unwrap();
    let expected = (1.5 / rt_kcal(t)).exp();
    assert!((k.constant.value / expected - 1.0).abs() < 1e-8);
    assert!((k.free_energy.value / kcal() - -1.5).abs() < 1e-9);
    assert!((k.enthalpy / kcal() - -3.0).abs() < 1e-9);
    // ΔS° = (ΔH° − ΔG°)/T.
    assert!((k.entropy / kcal() * t - -1.5).abs() < 1e-9);
    // Δν = 0: all three forms are one number, and K_p needs gases.
    assert_eq!(k.delta_nu, 0);
    assert!((k.concentration_constant.value / k.constant.value - 1.0).abs() < 1e-14);
    assert!(k.pressure_constant.is_none());
    // ±1 kcal/mol on ΔG° is the same factor of 5.4 on K, either way.
    let factor = (1.0 / rt_kcal(t)).exp();
    assert!((k.constant.factor_up() / factor - 1.0).abs() < 1e-8);
    assert!((k.constant.factor_down() / factor - 1.0).abs() < 1e-8);
    assert_eq!(k.constant.route, Route::MonotoneEndpoints);
    assert_eq!(k.constant.basis, Some(ConfidenceBasis::Calibrated));
    assert_eq!(k.standard_states.len(), 2);
    assert_eq!(k.standard_states[1], ("B".to_owned(), 1, molar));
}

/// `A ⇌ 2B` in the gas phase: `K_p = K (p°/bar)^{Δn}` and
/// `K_c = K_p / (RT)^{Δn}`, with `R` in L·bar/(mol·K) from SI constants.
#[test]
fn kp_and_kc_follow_from_the_standard_states() {
    let ctx = Ctx::new();
    let t = 350.0;
    let litre_bar = R * t / BAR * 1000.0;
    for (pressure, bars) in [(BAR, 1.0), (ATM, 1.013_25)] {
        let gas = StandardState::Gas { pressure };
        let a = record("A", t, gas, 0.0, 0.0);
        let b = record("B", t, gas, 4.0, 0.6);
        let k = constant(&ctx, &[(-1, &a), (2, &b)]).unwrap();
        let thermodynamic = (-1.2 / rt_kcal(t)).exp();
        assert!((k.constant.value / thermodynamic - 1.0).abs() < 1e-8);
        assert_eq!(k.delta_nu, 1);
        let kp = k.pressure_constant.as_ref().unwrap().value;
        assert!((kp / (thermodynamic * bars) - 1.0).abs() < 1e-8);
        let kc = k.concentration_constant.value;
        assert!(
            (kc / (kp / litre_bar) - 1.0).abs() < 1e-8,
            "{kc} vs {}",
            kp / litre_bar
        );

        // The same species referred to 1 M: K is then K_c itself.
        let molar = StandardState::MOLAR;
        let (a, b) = (
            a.at_standard_state(molar).unwrap(),
            b.at_standard_state(molar).unwrap(),
        );
        let in_solution = constant(&ctx, &[(-1, &a), (2, &b)]).unwrap();
        assert!((in_solution.constant.value / kc - 1.0).abs() < 1e-12);
        assert!((in_solution.concentration_constant.value / kc - 1.0).abs() < 1e-12);
        assert!(in_solution.pressure_constant.is_none());
        // ΔH° does not depend on the standard state of an ideal system.
        assert!((in_solution.enthalpy - k.enthalpy).abs() < 1e-15);
    }
}

/// `d ln K/dT = ΔH°/RT²`, checked by differencing constants built from fresh
/// `thermo` records either side — the synthetic H + H₂ ⇌ H₃ association, with
/// the saddle's record standing in for a bound adduct.
#[test]
fn the_van_t_hoff_slope_is_the_temperature_derivative_of_ln_k() {
    let ctx = Ctx::new();
    let at = |t: f64| {
        let (h, h2, h3) = hydrogen_exchange(&ctx, t, BAR);
        constant(&ctx, &[(-1, &h), (-1, &h2), (1, &h3)]).unwrap()
    };
    let (t, d) = (400.0, 0.05);
    let (below, centre, above) = (at(t - d), at(t), at(t + d));
    let numerical = (above.constant.value.ln() - below.constant.value.ln()) / (2.0 * d);
    assert!(
        (centre.van_t_hoff_slope / numerical - 1.0).abs() < 1e-6,
        "{} vs {numerical}",
        centre.van_t_hoff_slope
    );
    // The integrated form is exact at the records' own temperature…
    let here = equilibrium::van_t_hoff(&centre, t).unwrap();
    assert!((here / centre.constant.value - 1.0).abs() < 1e-14);
    // …good to the neglected heat-capacity change ten Kelvin away…
    let near = equilibrium::van_t_hoff(&centre, t + 10.0).unwrap();
    assert!((near / at(t + 10.0).constant.value - 1.0).abs() < 2e-3);
    // …and its closed form otherwise: ln K₂/K₁ = −(ΔH°/R)(1/T₂ − 1/T₁).
    let enthalpy_kcal = centre.enthalpy / kcal();
    let expected = centre.constant.value
        * (-enthalpy_kcal * 1000.0 * 4.184 / R * (1.0 / 500.0 - 1.0 / t)).exp();
    let far = equilibrium::van_t_hoff(&centre, 500.0).unwrap();
    assert!((far / expected - 1.0).abs() < 1e-7);
    assert!(equilibrium::van_t_hoff(&centre, 0.0).is_err());
}

/// A → B → C → A: the free energies sum to zero, the constants multiply to
/// one, and the propagated interval of the cycle is exactly nothing because
/// every species' error enters once with each sign.
#[test]
fn a_cycle_of_reactions_closes() {
    let ctx = Ctx::new();
    let t = 310.0;
    let molar = StandardState::MOLAR;
    let species = |label: &str, h: f64, g: f64, own: f64| {
        let state = with_source(
            record(label, t, molar, h, g),
            source(
                &format!("species:{label}"),
                TermKind::Method,
                own,
                ConfidenceBasis::Heuristic,
            ),
        );
        with_source(
            state,
            source("method", TermKind::Method, 2.0, ConfidenceBasis::Heuristic),
        )
    };
    let (a, b, c) = (
        species("A", 0.0, 0.0, 0.5),
        species("B", 2.0, 1.3, 0.25),
        species("C", -4.0, -2.9, 1.0),
    );
    let steps = [
        constant(&ctx, &[(-1, &a), (1, &b)]).unwrap(),
        constant(&ctx, &[(-1, &b), (1, &c)]).unwrap(),
        constant(&ctx, &[(-1, &c), (1, &a)]).unwrap(),
    ];
    let product: f64 = steps.iter().map(|k| k.constant.value).product();
    assert!((product - 1.0).abs() < 1e-12);
    // One step: the shared method error is gone, the two species' remain.
    assert!((steps[0].free_energy.plus / kcal() - 0.75).abs() < 1e-9);

    let legs: Vec<Quantity> = steps
        .iter()
        .map(|k| k.free_energy.as_quantity().unwrap())
        .collect();
    let terms: Vec<(f64, &Quantity)> = legs.iter().map(|q| (1.0, q)).collect();
    let cycle = linear::run(&ctx, "cycle", &terms, 0.0, Combination::Linear).unwrap();
    assert!(cycle.value.abs() < 1e-15);
    assert_eq!((cycle.minus.to_bits(), cycle.plus.to_bits()), (0, 0));
}

fn conformer(label: &str, kcal_per_mol: f64, degeneracy: u32, id: &str, error: f64) -> Conformer {
    let term = ErrorTerm::symmetric(
        TermKind::Method,
        error * kcal(),
        ConfidenceBasis::Calibrated,
    );
    Conformer {
        free_energy: Quantity::with_terms(label, -154.0 + kcal_per_mol * kcal(), [(id, term)]),
        degeneracy,
    }
}

#[test]
fn populations_are_boltzmann_weights_with_degeneracies() {
    let ctx = Ctx::new();
    let t = 298.15;
    // trans/gauche butane-like: one anti, two gauche 0.9 kcal/mol higher.
    let pair = [
        conformer("anti", 0.0, 1, "anti", 0.1),
        conformer("gauche", 0.9, 2, "gauche", 0.1),
    ];
    let p = equilibrium::populations(&ctx, &pair, t, Combination::Linear).unwrap();
    let ratio = 2.0 * (-0.9 / rt_kcal(t)).exp();
    assert!((p[0].fraction.value - 1.0 / (1.0 + ratio)).abs() < 1e-9);
    assert!((p[1].fraction.value - ratio / (1.0 + ratio)).abs() < 1e-9);
    assert!((p[0].fraction.value + p[1].fraction.value - 1.0).abs() < 1e-15);
    assert_eq!(p[0].label, "anti");

    // The interval is first order and says so, with a bound on what it omits.
    // For two states the exact interval is known — the population is monotone
    // in the energy gap, which the two independent ±0.1 move by ±0.2.
    let exact = |gap: f64| 1.0 / (1.0 + 2.0 * (-gap / rt_kcal(t)).exp());
    let (low, high) = (exact(0.7), exact(1.1));
    let anti = &p[0].fraction;
    assert_eq!(anti.route, Route::FirstOrder);
    let Remainder::Bounded(bound) = anti.first_order.as_ref().unwrap().remainder else {
        panic!("populations supply a curvature bound");
    };
    assert!(bound > 0.0);
    assert!(
        (anti.upper() - high).abs() <= bound,
        "{} vs {high}",
        anti.upper()
    );
    assert!(
        (anti.lower() - low).abs() <= bound,
        "{} vs {low}",
        anti.lower()
    );
    // First order, the slope is p(1−p)/RT per unit of gap.
    let slope = anti.value * (1.0 - anti.value) / rt_kcal(t);
    assert!((anti.plus - 0.2 * slope).abs() < 1e-9);
    assert_eq!(anti.basis, Some(ConfidenceBasis::Calibrated));

    // An error common to every conformer moves no population.
    let shared = [
        conformer("anti", 0.0, 1, "method", 3.0),
        conformer("gauche", 0.9, 2, "method", 3.0),
        conformer("eclipsed", 3.4, 2, "method", 3.0),
    ];
    let p = equilibrium::populations(&ctx, &shared, t, Combination::Linear).unwrap();
    let total: f64 = p.iter().map(|x| x.fraction.value).sum();
    assert!((total - 1.0).abs() < 1e-15);
    for population in &p {
        assert!(population.fraction.plus < 1e-12 && population.fraction.minus < 1e-12);
    }
    // Three states by hand.
    let weights = [
        1.0,
        2.0 * (-0.9 / rt_kcal(t)).exp(),
        2.0 * (-3.4 / rt_kcal(t)).exp(),
    ];
    let z: f64 = weights.iter().sum();
    for (population, weight) in p.iter().zip(weights) {
        assert!((population.fraction.value - weight / z).abs() < 1e-9);
    }
}

#[test]
fn ill_posed_equilibria_and_ensembles_are_refused() {
    let ctx = Ctx::new();
    let t = 298.15;
    let molar = StandardState::MOLAR;
    let (a, b) = (
        record("A", t, molar, 0.0, 0.0),
        record("B", t, molar, 1.0, 1.0),
    );
    let refused = |species: &[(i32, &State)]| {
        assert!(matches!(
            constant(&ctx, species),
            Err(QError::InvalidInput { .. })
        ));
    };
    refused(&[]);
    refused(&[(1, &a), (1, &b)]);
    refused(&[(-1, &a), (-2, &b)]);
    refused(&[(-1, &a), (0, &b), (1, &b)]);
    refused(&[(-1, &a), (1, &a)]);
    let hot = record("B", 500.0, molar, 1.0, 1.0);
    refused(&[(-1, &a), (1, &hot)]);
    let cold = record("B", -1.0, molar, 1.0, 1.0);
    refused(&[(-1, &a), (1, &cold)]);
    let nowhere = record("B", t, StandardState::Solution { molarity: 0.0 }, 1.0, 1.0);
    refused(&[(-1, &a), (1, &nowhere)]);

    let one = [conformer("a", 0.0, 1, "a", 0.1)];
    let alone = equilibrium::populations(&ctx, &one, t, Combination::Linear).unwrap();
    assert!((alone[0].fraction.value - 1.0).abs() < 1e-15 && alone[0].fraction.plus < 1e-15);
    assert!(equilibrium::populations(&ctx, &[], t, Combination::Linear).is_err());
    assert!(equilibrium::populations(&ctx, &one, 0.0, Combination::Linear).is_err());
    let unweighted = [conformer("a", 0.0, 0, "a", 0.1)];
    assert!(equilibrium::populations(&ctx, &unweighted, t, Combination::Linear).is_err());
    let twice = [
        conformer("a", 0.0, 1, "a", 0.1),
        conformer("a", 1.0, 1, "b", 0.1),
    ];
    assert!(equilibrium::populations(&ctx, &twice, t, Combination::Linear).is_err());
    let many: Vec<Conformer> = (0..65)
        .map(|at| conformer(&format!("c{at}"), f64::from(at) * 0.1, 1, "m", 0.1))
        .collect();
    assert!(matches!(
        equilibrium::populations(&ctx, &many, t, Combination::Linear),
        Err(QError::Unsupported { .. })
    ));
    ctx.cancel_token().cancel();
    assert!(matches!(
        constant(&ctx, &[(-1, &a), (1, &b)]),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        equilibrium::populations(&ctx, &one, t, Combination::Linear),
        Err(QError::Cancelled { .. })
    ));
}
