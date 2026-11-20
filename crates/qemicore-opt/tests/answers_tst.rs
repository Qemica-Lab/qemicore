//! Transition-state-theory rates against closed forms and against the
//! partition-function formulation of the same theory.
//!
//! The module under test works from free energies. The end-to-end reference
//! here works from molecular partition functions per unit volume, in SI, with
//! constants typed in `answers_support` — a different route to the same number
//! that shares no arithmetic with it, and in particular none of its
//! standard-state bookkeeping: a per-volume partition function yields
//! `cm³ molecule⁻¹ s⁻¹` directly, with no standard state anywhere.

mod answers_support;

use answers_support::{
    AMU, BAR, BOHR_M, E_H, E_H2, E_H3, HARTREE_J, KB, LIGHT, NA, NU_H2, NU_H3, PLANCK, R, R_H2,
    R_H3, hydrogen_exchange, kcal, record, rt_kcal, source, with_source,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, TermKind};
use qemicore_opt::answers::equilibrium::{self, Participant};
use qemicore_opt::answers::tst::{self, Derivative, Input, Symmetry, Tunnelling, Units};
use qemicore_opt::answers::{StandardState, State};
use qemicore_uq::propagate::Route;

fn input<'a>(reactants: &'a [State], saddle: &'a State) -> Input<'a> {
    Input {
        reactants,
        saddle,
        products: None,
        molecularity: reactants.len(),
        imaginary_wavenumber: -1506.0,
        symmetry: Symmetry::InPartitionFunctions,
        tunnelling: Tunnelling::None,
        combination: Combination::Linear,
    }
}

/// The Eyring equation for a stated barrier, straight from SI constants:
/// `k = (k_BT/h) exp(−ΔG‡/RT)`, 20 kcal/mol at 298.15 K.
#[test]
fn a_stated_barrier_gives_the_eyring_rate() {
    let ctx = Ctx::new();
    let t = 298.15;
    let expected = KB * t / PLANCK * (-20.0 / rt_kcal(t)).exp();
    assert!((KB * t / PLANCK / 6.2124e12 - 1.0).abs() < 1e-4);

    let molar = StandardState::MOLAR;
    let reactant = [record("R", t, molar, 0.0, 0.0)];
    let saddle = record("TS", t, molar, 18.0, 20.0);
    let rate = tst::run(&ctx, &input(&reactant, &saddle)).unwrap();
    assert_eq!(rate.units, Units::PerSecond);
    assert!((rate.constant.value / expected - 1.0).abs() < 1e-8);
    assert!((rate.frequency_factor / (KB * t / PLANCK) - 1.0).abs() < 1e-9);
    assert_eq!(rate.standard_state_factor.to_bits(), 1.0_f64.to_bits());
    assert_eq!(rate.path_degeneracy.to_bits(), 1.0_f64.to_bits());
    assert!((rate.free_energy_of_activation.value / kcal() - 20.0).abs() < 1e-9);
    assert!((rate.enthalpy_of_activation / kcal() - 18.0).abs() < 1e-9);
    // ΔS‡ = (ΔH‡ − ΔG‡)/T = −2 kcal/mol / 298.15 K = −6.708 cal/(mol·K).
    let entropy_cal = rate.entropy_of_activation / kcal() * 1000.0;
    assert!((entropy_cal - -2000.0 / t).abs() < 1e-6);
    // Unimolecular: E_a = ΔH‡ + RT, and A exp(−E_a/RT) is k again.
    let ea = rate.arrhenius.activation_energy / kcal();
    assert!((ea - (18.0 + rt_kcal(t))).abs() < 1e-8);
    let back = rate.arrhenius.prefactor * (-ea / rt_kcal(t)).exp();
    assert!((back / rate.constant.value - 1.0).abs() < 1e-8);
    assert_eq!(rate.arrhenius.tunnelling_derivative, Derivative::NotApplied);
    assert!(rate.cm3_per_molecule_second().is_err());

    // The same barrier for a bimolecular step at 1 M is the same number per
    // molar; referred to a one-bar gas it gains the stated factor RT/p.
    let pair = [
        record("A", t, molar, 0.0, 0.0),
        record("B", t, molar, 0.0, 0.0),
    ];
    let bimolecular = tst::run(&ctx, &input(&pair, &saddle)).unwrap();
    assert_eq!(bimolecular.units, Units::PerMolarPerSecond);
    assert!((bimolecular.constant.value / expected - 1.0).abs() < 1e-8);
    // In solution at fixed concentration E_a is ΔH‡ + RT for any molecularity.
    let ea = bimolecular.arrhenius.activation_energy / kcal();
    assert!((ea - (18.0 + rt_kcal(t))).abs() < 1e-8);

    let bar = StandardState::BAR;
    let gas_pair = [record("A", t, bar, 0.0, 0.0), record("B", t, bar, 0.0, 0.0)];
    let gas_saddle = record("TS", t, bar, 18.0, 20.0);
    let gas = tst::run(&ctx, &input(&gas_pair, &gas_saddle)).unwrap();
    let litres_per_mole = R * t / BAR * 1000.0;
    assert!((litres_per_mole - 24.79).abs() < 5e-3);
    assert!((gas.standard_state_factor / litres_per_mole - 1.0).abs() < 1e-9);
    assert!((gas.standard_concentration * litres_per_mole - 1.0).abs() < 1e-9);
    assert!((gas.constant.value / (expected * litres_per_mole) - 1.0).abs() < 1e-8);
    // Gas phase, concentration units: E_a = ΔH‡ + 2RT.
    let ea = gas.arrhenius.activation_energy / kcal();
    assert!((ea - (18.0 + 2.0 * rt_kcal(t))).abs() < 1e-8);
    // And the same free energies moved to 1 M by the explicit conversion give
    // the same rate constant: the standard state is bookkeeping, not physics.
    let moved: Vec<State> = gas_pair
        .iter()
        .map(|s| s.at_standard_state(molar).unwrap())
        .collect();
    let moved_saddle = gas_saddle.at_standard_state(molar).unwrap();
    let same = tst::run(&ctx, &input(&moved, &moved_saddle)).unwrap();
    assert!((same.constant.value / gas.constant.value - 1.0).abs() < 1e-12);
}

/// A termolecular step: `(c°)^{1−m}` is `(RT/p)²` for one-bar gas records,
/// so the rate is the Eyring rate times `24.79²` in `L² mol⁻² s⁻¹`, and in
/// concentration units `E_a = ΔH‡ + 3RT` (`ΔH‡ + RT` at fixed molarity).
#[test]
fn a_termolecular_step_carries_the_square_of_the_standard_state_factor() {
    let ctx = Ctx::new();
    let t = 298.15;
    let expected = KB * t / PLANCK * (-20.0 / rt_kcal(t)).exp();
    let bar = StandardState::BAR;
    let three = [
        record("A", t, bar, 0.0, 0.0),
        record("B", t, bar, 0.0, 0.0),
        record("M", t, bar, 0.0, 0.0),
    ];
    let saddle = record("TS", t, bar, 18.0, 20.0);
    let gas = tst::run(&ctx, &input(&three, &saddle)).unwrap();
    assert_eq!(gas.units, Units::PerMolarSquaredPerSecond);
    assert_eq!(gas.molecularity, 3);
    let litres_per_mole = R * t / BAR * 1000.0;
    assert!((gas.standard_state_factor / litres_per_mole.powi(2) - 1.0).abs() < 1e-9);
    assert!((gas.constant.value / (expected * litres_per_mole.powi(2)) - 1.0).abs() < 1e-8);
    let ea = gas.arrhenius.activation_energy / kcal();
    assert!((ea - (18.0 + 3.0 * rt_kcal(t))).abs() < 1e-8);
    let back = gas.arrhenius.prefactor * (-ea / rt_kcal(t)).exp();
    assert!((back / gas.constant.value - 1.0).abs() < 1e-8);
    assert!(gas.cm3_per_molecule_second().is_err());

    let molar = StandardState::MOLAR;
    let solution: Vec<State> = three
        .iter()
        .map(|s| s.at_standard_state(molar).unwrap())
        .collect();
    let solution_saddle = saddle.at_standard_state(molar).unwrap();
    let same = tst::run(&ctx, &input(&solution, &solution_saddle)).unwrap();
    assert_eq!(same.standard_state_factor.to_bits(), 1.0_f64.to_bits());
    assert!((same.constant.value / gas.constant.value - 1.0).abs() < 1e-12);
    let ea = same.arrhenius.activation_energy / kcal();
    assert!((ea - (18.0 + rt_kcal(t))).abs() < 1e-8);
}

/// `±1 kcal/mol` on the barrier is a factor of 5.4 on the rate, and the rate
/// inherits the barrier's basis and names the term to improve.
#[test]
fn the_rate_carries_the_barriers_interval_basis_and_dominant_term() {
    let ctx = Ctx::new();
    let t = 298.15;
    let molar = StandardState::MOLAR;
    let method = |kcal_per_mol| {
        source(
            "method",
            TermKind::Method,
            kcal_per_mol,
            ConfidenceBasis::Heuristic,
        )
    };
    let basis = source(
        "basis:TS",
        TermKind::Basis,
        0.2,
        ConfidenceBasis::Calibrated,
    );
    let reactant = [record("R", t, molar, 0.0, 0.0)];
    let saddle = with_source(record("TS", t, molar, 18.0, 20.0), method(1.0));
    let rate = tst::run(&ctx, &input(&reactant, &saddle)).unwrap();
    let factor = (1.0 / rt_kcal(t)).exp();
    assert!((factor - 5.4076).abs() < 1e-4);
    assert!((rate.constant.factor_up() / factor - 1.0).abs() < 1e-8);
    assert!((rate.constant.factor_down() / factor - 1.0).abs() < 1e-8);
    assert_eq!(rate.constant.route, Route::MonotoneEndpoints);
    assert_eq!(rate.constant.basis, Some(ConfidenceBasis::Heuristic));
    assert_eq!(rate.constant.dominant().unwrap().source.id, "method");

    // The same method error on the reactant cancels in the barrier; what is
    // left is the saddle's own basis-set term, and that is now the one to fix.
    let reactant = [with_source(record("R", t, molar, 0.0, 0.0), method(1.0))];
    let saddle = with_source(saddle, basis);
    let rate = tst::run(&ctx, &input(&reactant, &saddle)).unwrap();
    let factor = (0.2 / rt_kcal(t)).exp();
    assert!((rate.constant.factor_up() / factor - 1.0).abs() < 1e-8);
    assert_eq!(rate.constant.dominant().unwrap().source.id, "basis:TS");
    let fractions: f64 = rate.constant.contributions.iter().map(|c| c.fraction).sum();
    assert!((fractions - 1.0).abs() < 1e-15);
    // Still a Heuristic rate: the cancellation rests on the shared-error
    // assumption, which is no stronger than the term it removes.
    assert_eq!(rate.constant.basis, Some(ConfidenceBasis::Heuristic));
}

/// Molecular partition functions per cubic metre for the synthetic H + H₂
/// model, and from them the bimolecular rate constant in m³ molecule⁻¹ s⁻¹:
/// `k = (k_BT/h) · q‡ / (q_H q_H₂) · exp(−ΔE₀/k_BT)`.
fn partition_function_rate(temperature: f64, sigma_h2: f64, sigma_saddle: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mass = qemicore_mol::element::mass(1).unwrap() * AMU;
    let kt = KB * temperature;
    let translation = |m: f64| (2.0 * pi * m * kt / (PLANCK * PLANCK)).powf(1.5);
    let rotation =
        |inertia: f64, sigma: f64| 8.0 * pi * pi * inertia * kt / (sigma * PLANCK * PLANCK);
    let quantum = |wavenumber: f64| PLANCK * LIGHT * 100.0 * wavenumber;
    let vibration = |wavenumbers: &[f64]| -> f64 {
        wavenumbers
            .iter()
            .map(|w| 1.0 / (1.0 - (-quantum(*w) / kt).exp()))
            .product()
    };
    let real = &NU_H3[1..];
    let inertia_h2 = 0.5 * mass * (R_H2 * BOHR_M).powi(2);
    let inertia_saddle = 2.0 * mass * (R_H3 * BOHR_M).powi(2);
    // Electronic degeneracies: doublet atom, singlet molecule, doublet saddle.
    let q_atom = translation(mass) * 2.0;
    let q_h2 = translation(2.0 * mass) * rotation(inertia_h2, sigma_h2) * vibration(&[NU_H2]);
    let q_saddle =
        translation(3.0 * mass) * rotation(inertia_saddle, sigma_saddle) * vibration(real) * 2.0;
    let zero_point = 0.5 * (real.iter().map(|w| quantum(*w)).sum::<f64>() - quantum(NU_H2));
    let barrier = (E_H3 - E_H - E_H2) * HARTREE_J + zero_point;
    kt / PLANCK * q_saddle / (q_atom * q_h2) * (-barrier / kt).exp()
}

/// End to end on the crate's own thermochemistry (a **synthetic** H + H₂
/// model: typed-in geometry, frequencies and energies).
#[test]
fn a_rate_from_thermo_records_equals_the_partition_function_rate() {
    let ctx = Ctx::new();
    for temperature in [300.0, 600.0, 1000.0] {
        // The pressure must not matter to a rate constant in concentration
        // units; one bar and one atmosphere must agree.
        let mut by_pressure = Vec::new();
        for pressure in [BAR, answers_support::ATM] {
            let (h, h2, saddle) = hydrogen_exchange(&ctx, temperature, pressure);
            assert_eq!(
                (
                    h2.rotational_symmetry_number,
                    saddle.rotational_symmetry_number
                ),
                (2, 2)
            );
            let reactants = [h, h2];
            let rate = tst::run(&ctx, &input(&reactants, &saddle)).unwrap();
            let (lower, value, upper) = rate.cm3_per_molecule_second().unwrap();
            assert_eq!(
                (lower.to_bits(), upper.to_bits()),
                (value.to_bits(), value.to_bits())
            );
            let expected = partition_function_rate(temperature, 2.0, 2.0);
            assert!(
                (value * 1e-6 / expected - 1.0).abs() < 1e-7,
                "{temperature} K, {pressure} Pa: {} vs {expected}",
                value * 1e-6
            );
            // And the molar unit is that times N_A and 1000 L/m³.
            assert!((rate.constant.value / (expected * NA * 1000.0) - 1.0).abs() < 1e-7);
            // Gas-phase bimolecular: E_a = ΔH‡ + 2RT.
            let ea = rate.arrhenius.activation_energy;
            let two_rt = 2.0 * KB * temperature / HARTREE_J;
            assert!((ea - rate.enthalpy_of_activation - two_rt).abs() < 1e-12);
            by_pressure.push(rate.constant.value);

            // Symmetry counted the other way: every σ divided out of the
            // records and a reaction-path degeneracy of 2 supplied instead.
            let explicit = Input {
                symmetry: Symmetry::PathDegeneracy(2.0),
                ..input(&reactants, &saddle)
            };
            let counted = tst::run(&ctx, &explicit).unwrap();
            let expected = 2.0 * partition_function_rate(temperature, 1.0, 1.0);
            let (_, value, _) = counted.cm3_per_molecule_second().unwrap();
            assert!((value * 1e-6 / expected - 1.0).abs() < 1e-7);
            // σ(H₂)/σ(H₃) = 2/2: a path degeneracy of one reproduces the
            // records' own counting exactly, so nothing is counted twice.
            let unit = Input {
                symmetry: Symmetry::PathDegeneracy(1.0),
                ..input(&reactants, &saddle)
            };
            let unit = tst::run(&ctx, &unit).unwrap();
            assert!((unit.constant.value / rate.constant.value - 1.0).abs() < 1e-12);
        }
        assert!((by_pressure[0] / by_pressure[1] - 1.0).abs() < 1e-12);
    }
}

fn shifted(state: &State, label: &str, kcal_per_mol: f64) -> State {
    let mut product = state.clone();
    label.clone_into(&mut product.label);
    product.electronic_energy += kcal_per_mol * kcal();
    product
}

/// `k_f / k_r = K_c` when both directions cross the same saddle, tunnelling
/// included — which requires `κ` to be the same number both ways.
#[test]
fn forward_over_reverse_is_the_equilibrium_constant() {
    let ctx = Ctx::new();
    for tunnelling in [Tunnelling::None, Tunnelling::Wigner, Tunnelling::Eckart] {
        for temperature in [250.0, 298.15, 800.0] {
            let (h, h2, saddle) = hydrogen_exchange(&ctx, temperature, BAR);
            let left = [h.clone(), h2.clone()];
            let right = [shifted(&h, "H'", -1.2), shifted(&h2, "H2'", -2.3)];
            let forward = Input {
                products: Some(&right),
                tunnelling,
                ..input(&left, &saddle)
            };
            let reverse = Input {
                products: Some(&left),
                tunnelling,
                ..input(&right, &saddle)
            };
            let (kf, kr) = (
                tst::run(&ctx, &forward).unwrap(),
                tst::run(&ctx, &reverse).unwrap(),
            );
            assert_eq!(kf.tunnelling.kappa.to_bits(), kr.tunnelling.kappa.to_bits());
            if tunnelling != Tunnelling::None {
                assert!(kf.tunnelling.kappa > 1.0);
            }
            assert!((kf.reverse_barrier.unwrap() - kr.forward_barrier).abs() < 1e-15);

            let participants = [
                Participant {
                    coefficient: -1,
                    state: &left[0],
                },
                Participant {
                    coefficient: -1,
                    state: &left[1],
                },
                Participant {
                    coefficient: 1,
                    state: &right[0],
                },
                Participant {
                    coefficient: 1,
                    state: &right[1],
                },
            ];
            let k = equilibrium::run(
                &ctx,
                &equilibrium::Input {
                    participants: &participants,
                    combination: Combination::Linear,
                },
            )
            .unwrap();
            let ratio = kf.constant.value / kr.constant.value;
            assert!(
                (ratio / k.concentration_constant.value - 1.0).abs() < 1e-12,
                "{tunnelling:?} at {temperature} K: {ratio} vs {}",
                k.concentration_constant.value
            );
        }
    }
}

/// A ⇌ B + C: s⁻¹ over M⁻¹ s⁻¹ is `K_c` in mol/L, the standard-state factor
/// of the bimolecular direction included.
#[test]
fn dissociation_over_association_is_kc_in_moles_per_litre() {
    let ctx = Ctx::new();
    let t = 350.0;
    let bar = StandardState::BAR;
    let a = [record("A", t, bar, 1.0, -4.0)];
    let bc = [
        record("B", t, bar, 9.0, 2.5),
        record("C", t, bar, 3.0, -1.5),
    ];
    let saddle = record("TS", t, bar, 24.0, 21.0);
    let dissociation = Input {
        tunnelling: Tunnelling::Wigner,
        ..input(&a, &saddle)
    };
    let association = Input {
        tunnelling: Tunnelling::Wigner,
        ..input(&bc, &saddle)
    };
    let (kf, kr) = (
        tst::run(&ctx, &dissociation).unwrap(),
        tst::run(&ctx, &association).unwrap(),
    );
    assert_eq!(
        (kf.units, kr.units),
        (Units::PerSecond, Units::PerMolarPerSecond)
    );
    let participants = [
        Participant {
            coefficient: -1,
            state: &a[0],
        },
        Participant {
            coefficient: 1,
            state: &bc[0],
        },
        Participant {
            coefficient: 1,
            state: &bc[1],
        },
    ];
    let k = equilibrium::run(
        &ctx,
        &equilibrium::Input {
            participants: &participants,
            combination: Combination::Linear,
        },
    )
    .unwrap();
    assert_eq!(k.delta_nu, 1);
    let ratio = kf.constant.value / kr.constant.value;
    assert!((ratio / k.concentration_constant.value - 1.0).abs() < 1e-12);
}

/// The analytic activation energy against a two-point fit of rate constants
/// recomputed from fresh thermochemistry either side of the temperature: the
/// analytic route's Gibbs–Helmholtz step, checked on `thermo`'s own output.
#[test]
fn the_analytic_activation_energy_is_the_slope_of_a_temperature_scan() {
    let ctx = Ctx::new();
    let temperature = 500.0;
    for tunnelling in [Tunnelling::None, Tunnelling::Wigner, Tunnelling::Eckart] {
        let at = |t: f64| {
            let (h, h2, saddle) = hydrogen_exchange(&ctx, t, BAR);
            let left = [h.clone(), h2.clone()];
            let right = [shifted(&h, "H'", -1.2), shifted(&h2, "H2'", -2.3)];
            let request = Input {
                products: Some(&right),
                tunnelling,
                ..input(&left, &saddle)
            };
            tst::run(&ctx, &request).unwrap()
        };
        let centre = at(temperature);
        let scan: Vec<(f64, f64)> = [-0.5, 0.5]
            .iter()
            .map(|d| (temperature + d, at(temperature + d).constant.value))
            .collect();
        let fit = tst::arrhenius_from_scan(&scan).unwrap();
        assert_eq!(fit.len(), 1);
        assert!((fit[0].lower_temperature - 499.5).abs() < 1e-12);
        assert!((fit[0].upper_temperature - 500.5).abs() < 1e-12);
        let (analytic, fitted) = (centre.arrhenius.activation_energy, fit[0].activation_energy);
        assert!(
            (fitted / analytic - 1.0).abs() < 2e-6,
            "{tunnelling:?}: {fitted} vs {analytic}"
        );
        assert!((fit[0].prefactor / centre.arrhenius.prefactor - 1.0).abs() < 1e-4);
        match tunnelling {
            Tunnelling::None => {
                assert_eq!(
                    centre.arrhenius.tunnelling_term.to_bits(),
                    0.0_f64.to_bits()
                );
            }
            Tunnelling::Wigner => {
                // κ = 1 + u²/24 ⇒ kT² d ln κ/dT = −kT (u²/12)/κ.
                let u = centre.tunnelling.reduced_frequency.unwrap();
                let kt = KB * temperature / HARTREE_J;
                let expected = -kt * (u * u / 12.0) / centre.tunnelling.kappa;
                assert!((centre.arrhenius.tunnelling_term / expected - 1.0).abs() < 1e-8);
                assert_eq!(centre.arrhenius.tunnelling_derivative, Derivative::Analytic);
            }
            Tunnelling::Eckart => {
                assert!(centre.arrhenius.tunnelling_term < 0.0);
                assert_eq!(
                    centre.arrhenius.tunnelling_derivative,
                    Derivative::CentralDifference {
                        relative_step: tst::TUNNELLING_TEMPERATURE_STEP
                    }
                );
            }
        }
    }
    // A scan of an exactly Arrhenius rate returns its parameters.
    let (a, ea_kcal) = (3.0e11_f64, 12.5);
    let points: Vec<(f64, f64)> = [280.0, 300.0, 340.0, 400.0]
        .iter()
        .map(|t| (*t, a * (-ea_kcal / rt_kcal(*t)).exp()))
        .collect();
    for segment in tst::arrhenius_from_scan(&points).unwrap() {
        assert!((segment.activation_energy / kcal() / ea_kcal - 1.0).abs() < 1e-8);
        assert!((segment.prefactor / a - 1.0).abs() < 1e-7);
    }
}

#[test]
fn what_is_not_a_well_posed_rate_is_refused() {
    let ctx = Ctx::new();
    let t = 298.15;
    let bar = StandardState::BAR;
    let pair = [record("A", t, bar, 0.0, 0.0), record("B", t, bar, 0.0, 0.0)];
    let saddle = record("TS", t, bar, 18.0, 20.0);
    let good = input(&pair, &saddle);
    tst::run(&ctx, &good).unwrap();
    let refused = |request: Input<'_>| {
        let outcome = tst::run(&ctx, &request);
        assert!(
            matches!(outcome, Err(QError::InvalidInput { .. })),
            "{outcome:?}"
        );
    };

    // Molecularity: stated two with one record, stated one with two, zero.
    refused(Input {
        molecularity: 2,
        ..input(&pair[..1], &saddle)
    });
    refused(Input {
        molecularity: 1,
        ..good
    });
    refused(Input {
        molecularity: 0,
        ..input(&[], &saddle)
    });
    let four = [
        pair[0].clone(),
        pair[1].clone(),
        record("C", t, bar, 0.0, 0.0),
        record("D", t, bar, 0.0, 0.0),
    ];
    assert!(matches!(
        tst::run(&ctx, &input(&four, &saddle)),
        Err(QError::Unsupported { .. })
    ));
    // An imaginary frequency that is not imaginary.
    for wavenumber in [1506.0, 0.0, f64::NAN] {
        refused(Input {
            imaginary_wavenumber: wavenumber,
            ..good
        });
    }
    // Temperature: non-positive, or not shared.
    let frozen = record("TS", 0.0, bar, 18.0, 20.0);
    refused(input(&pair, &frozen));
    let warm = record("TS", 310.0, bar, 18.0, 20.0);
    refused(input(&pair, &warm));
    // Standard states that differ, and one that is missing its pressure.
    let molar_saddle = record("TS", t, StandardState::MOLAR, 18.0, 20.0);
    refused(input(&pair, &molar_saddle));
    let nowhere = record("TS", t, StandardState::Gas { pressure: 0.0 }, 18.0, 20.0);
    refused(input(&pair, &nowhere));
    // The same species listed twice under one label.
    let twice = [pair[0].clone(), pair[0].clone()];
    refused(input(&twice, &saddle));
    // An inconsistent record: G is not H − TS.
    let mut broken = saddle.clone();
    broken.entropy += 1e-3;
    refused(input(&pair, &broken));
    // Symmetry and tunnelling that cannot be evaluated.
    refused(Input {
        symmetry: Symmetry::PathDegeneracy(0.0),
        ..good
    });
    refused(Input {
        symmetry: Symmetry::PathDegeneracy(f64::NAN),
        ..good
    });
    refused(Input {
        tunnelling: Tunnelling::Eckart,
        ..good
    });
    // Eckart with products above the saddle: no barrier on that side.
    let high = [record("P", t, bar, 30.0, 30.0)];
    let mut tall = high[0].clone();
    tall.electronic_energy = 1.0;
    refused(Input {
        tunnelling: Tunnelling::Eckart,
        products: Some(&[tall]),
        ..good
    });
    // Products at another temperature.
    let late = [record("P", 400.0, bar, 0.0, 0.0)];
    refused(Input {
        products: Some(&late),
        ..good
    });

    assert!(tst::arrhenius_from_scan(&[(300.0, 1.0)]).is_err());
    assert!(tst::arrhenius_from_scan(&[(300.0, 1.0), (300.0, 2.0)]).is_err());
    assert!(tst::arrhenius_from_scan(&[(300.0, 1.0), (310.0, 0.0)]).is_err());
    assert!(tst::arrhenius_from_scan(&[(300.0, 1.0), (-310.0, 2.0)]).is_err());

    ctx.cancel_token().cancel();
    assert!(matches!(
        tst::run(&ctx, &good),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn symmetry_is_counted_once_whichever_way_it_is_stated() {
    let ctx = Ctx::new();
    let t = 298.15;
    let bar = StandardState::BAR;
    // A reactant of symmetry number 12 and a saddle of 3, with σ inside the
    // records: the rate carries 12/3.
    let with_sigma = |label: &str, sigma: u32, h: f64, g: f64| {
        let mut state = record(label, t, bar, h, g);
        state.rotational_symmetry_number = sigma;
        state
    };
    let reactant = [with_sigma("R", 12, 0.0, 0.0)];
    let saddle = with_sigma("TS", 3, 18.0, 20.0);
    let inside = tst::run(&ctx, &input(&reactant, &saddle)).unwrap();
    let explicit = tst::run(
        &ctx,
        &Input {
            symmetry: Symmetry::PathDegeneracy(4.0),
            ..input(&reactant, &saddle)
        },
    )
    .unwrap();
    assert!((explicit.constant.value / inside.constant.value - 1.0).abs() < 1e-12);
    assert_eq!(explicit.path_degeneracy.to_bits(), 4.0_f64.to_bits());
    // With the symmetry numbers divided out, ΔG‡ changes by −RT ln(12/3)
    // and the explicit factor restores it: stated either way, never both.
    let shift = explicit.free_energy_of_activation.value - inside.free_energy_of_activation.value;
    assert!((shift / kcal() - rt_kcal(t) * 4.0_f64.ln()).abs() < 1e-8);
    // Supplying σ on top of records that already hold it is a different
    // number — by exactly the factor that would have been double counted.
    let doubled = inside.constant.value * 4.0;
    assert!((doubled / explicit.constant.value - 4.0).abs() < 1e-11);
}

#[test]
fn the_rate_is_a_pure_function_of_its_records() {
    let ctx = Ctx::new();
    let build = || {
        let (h, h2, saddle) = hydrogen_exchange(&ctx, 298.15, BAR);
        let left = [h.clone(), h2.clone()];
        let right = [shifted(&h, "H'", -1.2), shifted(&h2, "H2'", -2.3)];
        let request = Input {
            products: Some(&right),
            tunnelling: Tunnelling::Eckart,
            ..input(&left, &saddle)
        };
        tst::run(&ctx, &request).unwrap()
    };
    let (first, second) = (build(), build());
    assert_eq!(
        first.constant.value.to_bits(),
        second.constant.value.to_bits()
    );
    assert_eq!(format!("{first:?}"), format!("{second:?}"));
}
