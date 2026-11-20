//! pKa and reduction potentials against cycles summed by hand in kcal/mol
//! and volts from SI constants, and the proton's gas-phase free energy against
//! the Sackur–Tetrode equation written out in SI.

mod answers_support;

use answers_support::{
    AMU, ATM, BAR, CHARGE, KB, NA, PLANCK, kcal, record, rt_kcal, source, with_source,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_opt::answers::acidity::{self, Route, Scheme};
use qemicore_opt::answers::redox::{self, ElectronConvention, Reference};
use qemicore_opt::answers::solution::{Solvated, Solvation, SolvationConvention};
use qemicore_opt::answers::{StandardState, State};
use qemicore_uq::propagate::Quantity;

const T: f64 = 298.15;

fn solvation(label: &str, kcal_per_mol: f64, convention: SolvationConvention) -> Solvation {
    Solvation {
        free_energy: Quantity::exact(format!("ΔGsolv({label})"), kcal_per_mol * kcal()),
        convention,
    }
}

/// A species from a one-atmosphere gas-phase free energy and a
/// fixed-concentration solvation free energy, both in kcal/mol.
fn species(label: &str, gas_kcal: f64, solvation_kcal: f64) -> Solvated {
    Solvated {
        gas: record(label, T, StandardState::ATMOSPHERE, gas_kcal, gas_kcal),
        solvation: solvation(
            label,
            solvation_kcal,
            SolvationConvention::FixedConcentration,
        ),
    }
}

/// `RT ln(RT/p)` for one atmosphere to one molar, kcal/mol, from SI.
fn to_molar() -> f64 {
    rt_kcal(T) * (KB * NA * T / ATM * 1000.0).ln()
}

/// G°(H⁺, gas) from the translational partition function of an ideal gas:
/// `S = R[ln((2πmkT/h²)^{3/2} kT/p) + 5/2]`, `H = 5/2 RT`, with the CODATA
/// proton mass. At 298.15 K and 1 atm that is −6.274 kcal/mol; the −6.28
/// usually quoted is the same number with its two terms rounded first,
/// `1.48 − 7.76`.
#[test]
fn the_protons_gas_phase_free_energy_is_sackur_tetrode() {
    let proton_mass = 1.007_276_466_621 * AMU;
    let free_energy = |temperature: f64, pressure: f64| -> (f64, f64) {
        let kt = KB * temperature;
        let per_volume =
            (2.0 * std::f64::consts::PI * proton_mass * kt / (PLANCK * PLANCK)).powf(1.5);
        let entropy = KB * NA * ((per_volume * kt / pressure).ln() + 2.5);
        let enthalpy = 2.5 * KB * NA * temperature;
        (entropy, (enthalpy - temperature * entropy) / 4184.0)
    };
    let (entropy, g) = free_energy(T, ATM);
    assert!((g - -6.274).abs() < 1e-3, "{g}");
    let (h_kcal, ts_kcal) = (2.5 * rt_kcal(T), T * entropy / 4184.0);
    assert!((h_kcal - 1.48).abs() < 5e-3 && (ts_kcal - 7.76).abs() < 5e-3);
    let quoted = 1.48 - 7.76;
    assert!((g - quoted).abs() < 0.01);
    // 26.01 cal/(mol·K), the tabulated translational entropy of H⁺.
    assert!(
        (entropy / 4.184 - 26.01).abs() < 0.01,
        "{}",
        entropy / 4.184
    );

    let state = acidity::proton_gas(T, ATM).unwrap();
    assert!((state.gibbs() / kcal() - g).abs() < 1e-6);
    assert!((state.enthalpy() / kcal() - 2.5 * rt_kcal(T)).abs() < 1e-9);
    assert!(state.standard_state.matches(&StandardState::ATMOSPHERE));
    assert!(state.sources.is_empty());
    state.validate().unwrap();
    // Other conditions follow the same formula, not a table.
    for (temperature, pressure) in [(273.15, BAR), (350.0, ATM)] {
        let expected = free_energy(temperature, pressure).1;
        let got = acidity::proton_gas(temperature, pressure).unwrap().gibbs() / kcal();
        assert!((got - expected).abs() < 1e-6);
    }
    assert!(acidity::proton_gas(0.0, ATM).is_err());
    assert!(acidity::proton_gas(T, -1.0).is_err());
}

/// An acetic-acid-sized cycle summed by hand. The numbers are inputs to the
/// arithmetic, not claims about acetic acid: gas-phase deprotonation free
/// energy 341.0 kcal/mol, solvation free energies −6.7 (HA), −77.6 (A⁻) and
/// −265.9 (H⁺, 1 M → 1 M).
#[test]
fn the_direct_cycle_is_its_hand_sum() {
    let ctx = Ctx::new();
    let proton_gas = acidity::proton_gas(T, ATM).unwrap();
    let proton_g = proton_gas.gibbs() / kcal();
    // Choose G(A⁻) so that ΔG_gas = G(A⁻) + G(H⁺) − G(HA) = 341.0.
    let acid = species("HA", 0.0, -6.7);
    let base = species("A-", 341.0 - proton_g, -77.6);
    let proton = Solvated {
        gas: proton_gas.clone(),
        solvation: solvation("H+", -265.9, SolvationConvention::FixedConcentration),
    };
    let direct = |proton: &Solvated| {
        acidity::run(
            &ctx,
            &acidity::Input {
                scheme: Scheme::Direct {
                    acid: &acid,
                    base: &base,
                    proton,
                },
                combination: Combination::Linear,
            },
        )
    };
    let result = direct(&proton).unwrap();

    // Δn = +1: one standard-state correction of RT ln 24.465 = 1.894.
    assert!((to_molar() - 1.894).abs() < 1e-3);
    let aqueous = 341.0 + (-77.6 - 265.9 + 6.7) + to_molar();
    let pka = aqueous / (rt_kcal(T) * std::f64::consts::LN_10);
    assert!((pka - 4.47).abs() < 0.01, "{pka}");
    assert!((result.free_energy.value / kcal() - aqueous).abs() < 1e-7);
    assert!((result.pka.value - pka).abs() < 1e-7);
    assert!((result.standard_state_correction / kcal() - to_molar()).abs() < 1e-8);
    assert_eq!(result.route, Route::Direct);
    assert!(result.standard_state.matches(&StandardState::MOLAR));
    let used = result.proton_free_energy.unwrap() / kcal();
    assert!((used - (proton_g - 265.9 + to_molar())).abs() < 1e-7);
    assert!(result.pka.minus == 0.0 && result.pka.plus == 0.0 && result.pka.basis.is_none());

    // The same proton quoted as 1 atm (gas) → 1 M (aq) is 1.894 less
    // negative, and gives the same pKa: the correction is counted once.
    let stated = SolvationConvention::GasToSolution {
        pressure: ATM,
        molarity: 1.0,
    };
    let tabulated = Solvated {
        gas: proton_gas.clone(),
        solvation: solvation("H+", -265.9 + to_molar(), stated),
    };
    let same = direct(&tabulated).unwrap();
    assert!((same.pka.value - pka).abs() < 1e-7);
    assert!((same.standard_state_correction / kcal()).abs() < 1e-8);
    // With the proton's record at one bar that table entry no longer fits it.
    let mismatched = Solvated {
        gas: acidity::proton_gas(T, BAR).unwrap(),
        solvation: solvation("H+", -264.0, stated),
    };
    assert!(matches!(
        direct(&mismatched),
        Err(QError::InvalidInput { .. })
    ));
    // One bar with a fixed-concentration value is fine, and equal again.
    let bar = Solvated {
        gas: acidity::proton_gas(T, BAR).unwrap(),
        solvation: solvation("H+", -265.9, SolvationConvention::FixedConcentration),
    };
    assert!((direct(&bar).unwrap().pka.value - pka).abs() < 1e-7);
}

#[test]
fn the_pka_interval_is_linear_and_names_the_proton() {
    let ctx = Ctx::new();
    let heuristic = ConfidenceBasis::Heuristic;
    let smd = |kcal_per_mol| source("solvation model", TermKind::Method, kcal_per_mol, heuristic);
    let mut acid = species("HA", 0.0, -6.7);
    let mut base = species("A-", 347.28, -77.6);
    // The solvation model errs more on the ion: 3 against 1, same sign.
    acid.gas = with_source(acid.gas, smd(1.0));
    base.gas = with_source(base.gas, smd(3.0));
    let mut proton = Solvated {
        gas: acidity::proton_gas(T, ATM).unwrap(),
        solvation: solvation("H+", -265.9, SolvationConvention::FixedConcentration),
    };
    proton.solvation.free_energy = Quantity::with_terms(
        "ΔGsolv(H+)",
        -265.9 * kcal(),
        [(
            "proton solvation",
            ErrorTerm::symmetric(TermKind::Method, 2.5 * kcal(), heuristic),
        )],
    );
    let result = acidity::run(
        &ctx,
        &acidity::Input {
            scheme: Scheme::Direct {
                acid: &acid,
                base: &base,
                proton: &proton,
            },
            combination: Combination::Linear,
        },
    )
    .unwrap();
    // (3 − 1) + 2.5 kcal/mol, and 1 kcal/mol is 0.733 pKa units.
    let per_kcal = 1.0 / (rt_kcal(T) * std::f64::consts::LN_10);
    assert!((per_kcal - 0.733).abs() < 1e-3);
    assert!((result.free_energy.plus / kcal() - 4.5).abs() < 1e-8);
    assert!((result.pka.plus - 4.5 * per_kcal).abs() < 1e-8);
    assert!((result.pka.minus - result.pka.plus).abs() < 1e-12);
    assert_eq!(result.pka.basis, Some(heuristic));
    assert_eq!(result.pka.dominant().unwrap().source.id, "proton solvation");
    assert!((result.pka.dominant().unwrap().fraction - 2.5 / 4.5).abs() < 1e-12);
}

#[test]
fn the_relative_cycle_drops_the_proton_and_closes_against_the_direct_one() {
    let ctx = Ctx::new();
    let heuristic = ConfidenceBasis::Heuristic;
    let smd = |kcal_per_mol| source("solvation model", TermKind::Method, kcal_per_mol, heuristic);
    let dress = |mut species: Solvated, error: f64| {
        species.gas = with_source(species.gas, smd(error));
        species
    };
    let acid = dress(species("HA", 0.0, -6.7), 1.0);
    let base = dress(species("A-", 347.28, -77.6), 3.0);
    let reference_acid = dress(species("HRef", -40.0, -7.9), 1.0);
    let reference_base = dress(species("Ref-", 305.9, -76.2), 3.0);
    let reference_pka = Quantity::with_terms(
        "pKa(HRef)",
        3.75,
        [(
            "experiment",
            ErrorTerm::symmetric(TermKind::Numeric, 0.02, ConfidenceBasis::Calibrated),
        )],
    );
    let run = |scheme| {
        acidity::run(
            &ctx,
            &acidity::Input {
                scheme,
                combination: Combination::Linear,
            },
        )
        .unwrap()
    };
    let relative = run(Scheme::Relative {
        acid: &acid,
        base: &base,
        reference_acid: &reference_acid,
        reference_base: &reference_base,
        reference_pka: &reference_pka,
    });
    // By hand: ΔG_exch = [G(A⁻) + G(HRef)] − [G(HA) + G(Ref⁻)], gas plus
    // solvation; the mole numbers balance, so no standard-state term.
    let exchange = (347.28 - 77.6) + (-40.0 - 7.9) - (0.0 - 6.7) - (305.9 - 76.2);
    let per_kcal = 1.0 / (rt_kcal(T) * std::f64::consts::LN_10);
    assert!((relative.free_energy.value / kcal() - exchange).abs() < 1e-7);
    assert!((relative.pka.value - (3.75 + exchange * per_kcal)).abs() < 1e-7);
    assert!(relative.standard_state_correction.abs() < 1e-15);
    assert_eq!(relative.route, Route::Relative);
    assert!(relative.proton_free_energy.is_none());
    // The solvation model's error cancels between like species — (3 − 1) on
    // each side of the exchange — and only the reference's ±0.02 is left.
    assert!(relative.free_energy.plus.abs() < 1e-15);
    assert!((relative.pka.plus - 0.02).abs() < 1e-12);
    assert_eq!(relative.pka.dominant().unwrap().source.id, "experiment");
    assert_eq!(relative.pka.basis, Some(heuristic));

    // Closure: the difference of two direct pKa values with any one proton
    // is the relative pKa less the reference's.
    let proton = Solvated {
        gas: acidity::proton_gas(T, ATM).unwrap(),
        solvation: solvation("H+", -265.9, SolvationConvention::FixedConcentration),
    };
    let direct = run(Scheme::Direct {
        acid: &acid,
        base: &base,
        proton: &proton,
    });
    let reference = run(Scheme::Direct {
        acid: &reference_acid,
        base: &reference_base,
        proton: &proton,
    });
    let difference = direct.pka.value - reference.pka.value;
    assert!((difference - (relative.pka.value - 3.75)).abs() < 1e-9);
}

#[test]
fn a_cycle_with_a_repeated_species_or_two_temperatures_is_refused() {
    let ctx = Ctx::new();
    let acid = species("HA", 0.0, -6.7);
    let base = species("A-", 347.28, -77.6);
    let reference_base = species("Ref-", 305.9, -76.2);
    let reference_pka = Quantity::exact("pKa(HRef)", 3.75);
    let proton = Solvated {
        gas: acidity::proton_gas(T, ATM).unwrap(),
        solvation: solvation("H+", -265.9, SolvationConvention::FixedConcentration),
    };
    let twice = acidity::run(
        &ctx,
        &acidity::Input {
            scheme: Scheme::Relative {
                acid: &acid,
                base: &base,
                reference_acid: &acid,
                reference_base: &reference_base,
                reference_pka: &reference_pka,
            },
            combination: Combination::Linear,
        },
    );
    assert!(matches!(twice, Err(QError::InvalidInput { .. })));
    let mut warm = species("A-", 347.28, -77.6);
    warm.gas = record("A-", 310.0, StandardState::ATMOSPHERE, 347.28, 347.28);
    let mixed = acidity::run(
        &ctx,
        &acidity::Input {
            scheme: Scheme::Direct {
                acid: &acid,
                base: &warm,
                proton: &proton,
            },
            combination: Combination::Linear,
        },
    );
    assert!(matches!(mixed, Err(QError::InvalidInput { .. })));
    ctx.cancel_token().cancel();
    let cancelled = acidity::run(
        &ctx,
        &acidity::Input {
            scheme: Scheme::Direct {
                acid: &acid,
                base: &base,
                proton: &proton,
            },
            combination: Combination::Linear,
        },
    );
    assert!(matches!(cancelled, Err(QError::Cancelled { .. })));
}

fn she(volts: f64, convention: ElectronConvention) -> Reference {
    Reference {
        label: "SHE (test input)".into(),
        absolute_potential: Quantity::with_terms(
            "E(SHE)",
            volts,
            [(
                "SHE",
                ErrorTerm::symmetric(TermKind::Method, 0.05, ConfidenceBasis::Heuristic),
            )],
        ),
        convention,
    }
}

fn couple<'a>(
    oxidized: &'a Solvated,
    reduced: &'a Solvated,
    reference: &'a Reference,
) -> redox::Input<'a> {
    redox::Input {
        oxidized,
        reduced,
        electrons: 1,
        convention: reference.convention,
        reference,
        combination: Combination::Linear,
    }
}

/// A one-electron couple summed by hand: gas-phase electron attachment
/// −60 kcal/mol, solvation −50 kcal/mol more favourable for the reduced form,
/// against a reference at 4.28 V. `F` is `e N_A`: 23.0605 kcal/(mol·V).
#[test]
fn a_reduction_potential_is_its_hand_sum() {
    let ctx = Ctx::new();
    let faraday = CHARGE * NA / 4184.0;
    assert!((faraday - 23.0605).abs() < 1e-4);
    let oxidized = species("Ox", 0.0, -10.0);
    let reduced = species("Red", -60.0, -60.0);
    let reference = she(4.28, ElectronConvention::Ion);
    let result = redox::run(&ctx, &couple(&oxidized, &reduced, &reference)).unwrap();
    // Δn = 0 between Ox and Red: the standard-state corrections cancel.
    let absolute = 110.0 / faraday;
    assert!((result.free_energy.value / kcal() - -110.0).abs() < 1e-7);
    assert!((result.absolute.value - absolute).abs() < 1e-8);
    assert!((result.relative.value - (absolute - 4.28)).abs() < 1e-8);
    assert!((result.relative.value - 0.490).abs() < 1e-3);
    assert_eq!(result.electron.free_energy.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.reference, "SHE (test input)");
    // The absolute potential has no error source; the relative one has the
    // reference's ±50 mV and names it.
    assert!(result.absolute.plus == 0.0 && result.absolute.basis.is_none());
    assert!((result.relative.plus - 0.05).abs() < 1e-15);
    assert_eq!(result.relative.dominant().unwrap().source.id, "SHE");

    // Two electrons halve the potential of the same free energy.
    let two = redox::Input {
        electrons: 2,
        ..couple(&oxidized, &reduced, &reference)
    };
    let two = redox::run(&ctx, &two).unwrap();
    assert!((two.absolute.value - absolute / 2.0).abs() < 1e-8);

    // ±1 kcal/mol on the reduced form is ±43.4 mV for one electron.
    let mut uncertain = reduced.clone();
    uncertain.gas = with_source(
        uncertain.gas,
        source("method", TermKind::Method, 1.0, ConfidenceBasis::Calibrated),
    );
    let result = redox::run(&ctx, &couple(&oxidized, &uncertain, &reference)).unwrap();
    assert!((result.absolute.plus - 1.0 / faraday).abs() < 1e-9);
    assert!((result.absolute.plus - 0.04336).abs() < 1e-5);
    assert!((result.relative.plus - (1.0 / faraday + 0.05)).abs() < 1e-9);
    assert_eq!(result.relative.basis, Some(ConfidenceBasis::Heuristic));
}

/// The electron convention cancels when the reference shares it, shifts the
/// absolute potential by `G(e⁻)/F` when it is changed, and is refused when the
/// reference was derived under another.
#[test]
fn the_electron_convention_is_stated_checked_and_cancels() {
    let ctx = Ctx::new();
    let oxidized = species("Ox", 0.0, -10.0);
    let reduced = species("Red", -60.0, -60.0);
    let ion = redox::run(
        &ctx,
        &couple(&oxidized, &reduced, &she(4.28, ElectronConvention::Ion)),
    )
    .unwrap();
    for convention in [
        ElectronConvention::Boltzmann,
        ElectronConvention::FermiDirac,
    ] {
        let electron = redox::electron(&ctx, convention, T).unwrap();
        // The electron's free energy in volts per electron.
        let shift = electron.free_energy * answers_support::HARTREE_J / CHARGE;
        // A reference re-derived under the same convention moves with it.
        let reference = she(4.28 + shift, convention);
        let result = redox::run(&ctx, &couple(&oxidized, &reduced, &reference)).unwrap();
        assert_eq!(result.electron.convention, convention);
        assert!((result.absolute.value - (ion.absolute.value + shift)).abs() < 1e-9);
        assert!((result.relative.value - ion.relative.value).abs() < 1e-9);
        // Fermi–Dirac: −3.63 kJ/mol is −37.7 mV; Boltzmann is under 1 mV.
        if convention == ElectronConvention::FermiDirac {
            assert!((shift - -0.0377).abs() < 1e-4, "{shift}");
        } else {
            assert!(shift.abs() < 1e-3);
        }
        // A reference left in the ion convention is refused, not shifted.
        let ion_reference = she(4.28, ElectronConvention::Ion);
        let mismatched = redox::Input {
            convention,
            ..couple(&oxidized, &reduced, &ion_reference)
        };
        assert!(matches!(
            redox::run(&ctx, &mismatched),
            Err(QError::InvalidInput { .. })
        ));
    }

    let reference = she(4.28, ElectronConvention::Ion);
    let good = couple(&oxidized, &reduced, &reference);
    assert!(
        redox::run(
            &ctx,
            &redox::Input {
                electrons: 0,
                ..good
            }
        )
        .is_err()
    );
    let unknown = she(f64::NAN, ElectronConvention::Ion);
    assert!(redox::run(&ctx, &couple(&oxidized, &reduced, &unknown)).is_err());
    let mut warm = reduced.clone();
    warm.gas = record("Red", 320.0, StandardState::ATMOSPHERE, -60.0, -60.0);
    assert!(redox::run(&ctx, &couple(&oxidized, &warm, &reference)).is_err());
    assert!(redox::run(&ctx, &couple(&oxidized, &oxidized, &reference)).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        redox::run(&ctx, &good),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn a_gas_record_is_not_silently_treated_as_a_solution() {
    // The same couple from one-bar and one-atmosphere records: identical
    // potential, because each side's standard-state term is computed from its
    // own record and the two cancel.
    let ctx = Ctx::new();
    let reference = she(4.28, ElectronConvention::Ion);
    let at = |state: StandardState| -> State { record("x", T, state, 0.0, 0.0) };
    let build = |state: StandardState| {
        let mut oxidized = species("Ox", 0.0, -10.0);
        let mut reduced = species("Red", -60.0, -60.0);
        oxidized.gas = State {
            label: "Ox".into(),
            ..at(state)
        };
        reduced.gas = State {
            label: "Red".into(),
            ..record("Red", T, state, -60.0, -60.0)
        };
        redox::run(&ctx, &couple(&oxidized, &reduced, &reference)).unwrap()
    };
    let (bar, atmosphere) = (build(StandardState::BAR), build(StandardState::ATMOSPHERE));
    assert!((bar.relative.value - atmosphere.relative.value).abs() < 1e-12);
}
