//! The transmission coefficient's uncertainty carried into the rate, against
//! an Eckart thermal average written here from scratch.
//!
//! The reference `κ` shares nothing with the module: the transmission
//! probability is Eckart's `2 sinh A sinh B / (cosh(A+B) + cosh D)` in the
//! Johnston–Heicklen variables `α₁, α₂, ξ` (the module works in a logarithmic
//! form measured from the higher asymptote), integrated over energy by
//! tanh–sinh quadrature on uniform panels (the module uses adaptive
//! Gauss–Legendre in `√ε` over graded panels); the energy and temperature
//! scales are the module's own (see [`kt`]). Rate intervals are then rebuilt
//! by hand from that
//! `κ`: `k = (k_BT/h) κ exp(−ΔG‡/k_BT)` with each source moved to its ends.

#![allow(
    clippy::too_many_lines,
    reason = "each test builds a reaction, a hand-computed reference and the module's answer side by side"
)]

mod answers_support;

use answers_support::{KB, PLANCK, kcal, record, source, with_source};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, TermKind};
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_opt::answers::transmission::{self, Carried, Input};
use qemicore_opt::answers::tst::{self, Symmetry, Tunnelling};
use qemicore_opt::answers::tunnelling::{self, Model};
use qemicore_opt::answers::{StandardState, State};
use qemicore_uq::propagate::{Route, Source};

const T: f64 = 300.0;
const NU: f64 = 1500.0;

/// `hν` in Hartree for a wavenumber in cm⁻¹, and `k_BT` in Hartree, by the
/// module's own constants. What is independent here is the integral, not the
/// constants: `BOLTZMANN_HARTREE_PER_KELVIN` is rounded to ten digits, 1.4e-10
/// from the exact SI ratio, and at `V/k_BT ≈ 20` that alone moves `κ` by
/// 1e-9, a thousand times the `1e-12` this file asserts.
fn quantum(wavenumber: f64) -> f64 {
    wavenumber / WAVENUMBERS_PER_HARTREE
}

fn kt(temperature: f64) -> f64 {
    qemicore_opt::answers::kt(temperature)
}

/// Eckart's transmission probability at `energy` above the reactants, in the
/// Johnston–Heicklen variables, as the ratio of hyperbolic functions.
fn transmission_probability(energy: f64, hv: f64, v1: f64, v2: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let (alpha1, alpha2, xi) = (tau * v1 / hv, tau * v2 / hv, energy / v1);
    let beyond_products = (xi - 1.0) * alpha1 + alpha2;
    if xi <= 0.0 || beyond_products <= 0.0 {
        return 0.0;
    }
    let scale = alpha1.sqrt().recip() + alpha2.sqrt().recip();
    let a = 2.0 * (alpha1 * xi).sqrt() / scale;
    let b = 2.0 * beyond_products.sqrt() / scale;
    let under = alpha1 * alpha2 - tau * tau / 16.0;
    let cosh_d = if under >= 0.0 {
        (2.0 * under.sqrt()).cosh()
    } else {
        (2.0 * (-under).sqrt()).cos()
    };
    2.0 * a.sinh() * b.sinh() / ((a + b).cosh() + cosh_d)
}

/// `∫_a^b f` by the tanh–sinh rule at step `h`.
fn tanh_sinh(f: &dyn Fn(f64) -> f64, a: f64, b: f64, h: f64) -> f64 {
    let half_pi = std::f64::consts::FRAC_PI_2;
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    #[allow(clippy::cast_possible_truncation)]
    let reach = (3.5 / h).ceil() as i32;
    let mut sum = 0.0;
    for k in -reach..=reach {
        let t = f64::from(k) * h;
        let s = half_pi * t.sinh();
        let x = middle + half * s.tanh();
        if x <= a || x >= b {
            continue;
        }
        sum += half_pi * t.cosh() / s.cosh().powi(2) * f(x);
    }
    sum * h * half
}

/// `κ(T) = (1/k_BT) ∫ P(E) exp(−(E − V₁)/k_BT) dE` from the higher asymptote
/// to 60 thermal energies above the top, on panels no wider than half the
/// smaller of `k_BT` and `hν/2π`.
fn reference_kappa(wavenumber: f64, v1: f64, v2: f64, temperature: f64, h: f64) -> f64 {
    let (hv, kt) = (quantum(wavenumber), kt(temperature));
    let lower = (v1 - v2).max(0.0);
    let upper = v1 + 60.0 * kt;
    let width = 0.5 * kt.min(hv / std::f64::consts::TAU);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let panels = ((upper - lower) / width).ceil() as u32;
    let step = (upper - lower) / f64::from(panels);
    let f = |e: f64| transmission_probability(e, hv, v1, v2) * ((v1 - e) / kt).exp() / kt;
    (0..panels)
        .map(|p| {
            let a = lower + step * f64::from(p);
            tanh_sinh(&f, a, a + step, h)
        })
        .sum()
}

/// The reference `κ`, with its own convergence checked by halving the step.
fn kappa(wavenumber: f64, v1: f64, v2: f64, temperature: f64) -> f64 {
    let fine = reference_kappa(wavenumber, v1, v2, temperature, 1.0 / 16.0);
    let coarse = reference_kappa(wavenumber, v1, v2, temperature, 1.0 / 8.0);
    assert!(
        (fine / coarse - 1.0).abs() < 1e-12,
        "reference not converged: {fine} vs {coarse}"
    );
    fine
}

/// A record at `T`, 1 M, with an electronic energy and a zero-point energy
/// (kcal/mol) on top of the thermal corrections `record` builds.
fn species(label: &str, electronic: f64, zero_point: f64, h: f64, g: f64) -> State {
    let mut state = record(label, T, StandardState::MOLAR, h, g);
    state.electronic_energy = electronic * kcal();
    state.zero_point_energy = zero_point * kcal();
    state
}

/// A unimolecular step: `ΔG‡ = 13.4`, `V₁ = 11.7`, `V₂ = 17.2` kcal/mol.
fn reaction() -> (State, State, State) {
    (
        species("R", 0.0, 20.0, 21.0, 8.0),
        species("TS", 12.5, 19.2, 20.4, 8.9),
        species("P", -6.0, 20.5, 21.4, 8.2),
    )
}

fn eckart_input<'a>(
    reactants: &'a [State],
    saddle: &'a State,
    products: &'a [State],
    tunnelling: Tunnelling,
    combination: Combination,
    wavenumber_sources: &'a [Source],
) -> Input<'a> {
    Input {
        rate: tst::Input {
            reactants,
            saddle,
            products: Some(products),
            molecularity: reactants.len(),
            imaginary_wavenumber: -NU,
            symmetry: Symmetry::InPartitionFunctions,
            tunnelling,
            combination,
        },
        wavenumber_sources,
    }
}

fn close(got: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (got / expected - 1.0).abs() < tolerance,
        "{what}: {got} vs {expected} ({:e})",
        got / expected - 1.0
    );
}

/// The module's thermal average against the reference, to `1e-12`, over
/// exothermic, endothermic, symmetric and deep-tunnelling barriers.
#[test]
fn the_eckart_kappa_is_the_independent_thermal_average() {
    let ctx = Ctx::new();
    for (wavenumber, v1, v2, temperature) in [
        (1500.0, 11.7, 17.2, 300.0),
        (1500.0, 17.2, 11.7, 300.0),
        (1200.0, 8.0, 8.0, 250.0),
        (2000.0, 5.0, 25.0, 400.0),
        (1500.0, 11.7, 17.2, 150.0),
    ] {
        let (v1, v2) = (v1 * kcal(), v2 * kcal());
        let model = Model::Eckart {
            imaginary_wavenumber: -wavenumber,
            forward_barrier: v1,
            reverse_barrier: v2,
        };
        let got = tunnelling::run(&ctx, model, temperature).unwrap().kappa;
        let expected = kappa(wavenumber, v1, v2, temperature);
        close(
            got,
            expected,
            1e-12,
            &format!("κ at {wavenumber}, {temperature} K"),
        );
        assert!(got > 1.0);
    }
}

/// One method term on the saddle moves `ΔG‡`, `V₁` and `V₂` together. The
/// rate's ends are the hand-built rates at the source's two ends, `κ` moving
/// with the barrier, and the interval is narrower than with `κ` fixed: a
/// taller barrier tunnels more.
#[test]
fn a_saddle_term_moves_the_exponential_and_kappa_together() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let delta = 1.0;
    let ts = with_source(
        ts,
        source(
            "method:TS",
            TermKind::Method,
            delta,
            ConfidenceBasis::Heuristic,
        ),
    );
    let (reactants, products) = ([r], [p]);
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    let carried = transmission::run(&ctx, &input).unwrap();
    let rate = &carried.rate;
    let (v1, v2) = (11.7, 17.2);
    assert!((rate.forward_barrier / kcal() - v1).abs() < 1e-9);
    assert!((rate.reverse_barrier.unwrap() / kcal() - v2).abs() < 1e-9);
    assert!((rate.free_energy_of_activation.value / kcal() - 13.4).abs() < 1e-9);

    let kt = kt(T);
    let k = |energy_shift: f64| {
        let g = (13.4 + energy_shift) * kcal();
        let kappa = kappa(
            NU,
            (v1 + energy_shift) * kcal(),
            (v2 + energy_shift) * kcal(),
            T,
        );
        (KB * T / PLANCK * kappa * (-g / kt).exp(), kappa)
    };
    let ((centre, kappa0), (slow, kappa_up), (fast, kappa_down)) = (k(0.0), k(delta), k(-delta));
    close(carried.constant.value, centre, 1e-8, "k");
    close(
        carried.constant.lower() / carried.constant.value,
        slow / centre,
        1e-12,
        "k lower",
    );
    close(
        carried.constant.upper() / carried.constant.value,
        fast / centre,
        1e-12,
        "k upper",
    );
    assert_eq!(carried.constant.route, Route::MonotoneEndpoints);
    assert_eq!(carried.constant.dominant().unwrap().source.id, "method:TS");

    // κ's own interval and the record of the shift.
    close(carried.kappa.value, kappa0, 1e-12, "κ");
    close(carried.kappa.upper(), kappa_up, 1e-12, "κ upper");
    close(carried.kappa.lower(), kappa_down, 1e-12, "κ lower");
    let shift = &carried.barrier_shifts[0];
    assert_eq!(shift.id, "method:TS");
    close(
        shift.kappa.0,
        kappa_up,
        1e-12,
        "κ at the source's upper end",
    );
    close(
        shift.kappa.1,
        kappa_down,
        1e-12,
        "κ at the source's lower end",
    );
    for moved in [
        shift.forward.0,
        shift.reverse.0,
        -shift.forward.1,
        -shift.reverse.1,
    ] {
        assert!((moved / kcal() - delta).abs() < 1e-12);
    }
    // The barrier intervals: ±δ on each, values the rate's own to the bit.
    assert_eq!(
        carried.forward_barrier.value.to_bits(),
        rate.forward_barrier.to_bits()
    );
    let reverse = carried.reverse_barrier.as_ref().unwrap();
    for side in [
        carried.forward_barrier.minus,
        carried.forward_barrier.plus,
        reverse.minus,
        reverse.plus,
    ] {
        assert!((side / kcal() - delta).abs() < 1e-12);
    }

    // κ partly compensates the exponential: narrower than with κ fixed.
    assert!(kappa_up > kappa0 && kappa0 > kappa_down);
    assert!(carried.constant.factor_up() < rate.constant.factor_up());
    assert!(carried.constant.factor_down() < rate.constant.factor_down());
    assert_eq!(
        carried.carried,
        Carried::Eckart {
            wavenumber_sources: 0,
            barrier_sources: 1
        }
    );
}

/// A term on the products alone does not touch `ΔG‡`, so with `κ` fixed the
/// rate has no width at all; carried, its whole width is `κ`'s through `V₂`.
#[test]
fn a_product_term_reaches_the_rate_only_through_kappa() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let delta = 1.5;
    let p = with_source(
        p,
        source(
            "method:P",
            TermKind::Method,
            delta,
            ConfidenceBasis::Heuristic,
        ),
    );
    let (reactants, products) = ([r], [p]);
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    let carried = transmission::run(&ctx, &input).unwrap();
    assert_eq!(carried.rate.constant.plus.to_bits(), 0.0_f64.to_bits());
    assert_eq!(carried.rate.constant.minus.to_bits(), 0.0_f64.to_bits());
    // The product rising lowers V₂: κ falls and the rate with it.
    let kappa0 = kappa(NU, 11.7 * kcal(), 17.2 * kcal(), T);
    let lowered = kappa(NU, 11.7 * kcal(), (17.2 - delta) * kcal(), T);
    let raised = kappa(NU, 11.7 * kcal(), (17.2 + delta) * kcal(), T);
    close(
        carried.constant.lower() / carried.constant.value,
        lowered / kappa0,
        1e-12,
        "lower",
    );
    close(
        carried.constant.upper() / carried.constant.value,
        raised / kappa0,
        1e-12,
        "upper",
    );
    assert!(
        carried.forward_barrier.plus.abs() < 1e-300,
        "{:?}",
        carried.forward_barrier
    );
    let reverse = carried.reverse_barrier.as_ref().unwrap();
    assert!((reverse.plus / kcal() - delta).abs() < 1e-12);
    let shift = &carried.barrier_shifts[0];
    assert_eq!((shift.forward.0, shift.forward.1), (0.0, 0.0));
    assert!((shift.reverse.0 / kcal() + delta).abs() < 1e-12);
}

/// A wavenumber term and a saddle term together, composed by each rule from
/// deviations worked out by hand; and the Wigner coefficient's interval in
/// closed form.
#[test]
fn wavenumber_and_barrier_terms_compose_by_the_budgets_rule() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let delta = 0.8;
    let ts = with_source(
        ts,
        source(
            "method:TS",
            TermKind::Method,
            delta,
            ConfidenceBasis::Heuristic,
        ),
    );
    let nu_term = Source {
        id: "TS/imaginary_wavenumber".into(),
        kind: TermKind::Numeric,
        basis: ConfidenceBasis::Calibrated,
        coverage: None,
        at_upper: 60.0,
        at_lower: -45.0,
    };
    let (reactants, products) = ([r], [p]);
    let terms = [nu_term.clone()];
    let kt = kt(T);
    let (v1, v2) = (11.7 * kcal(), 17.2 * kcal());
    let kappa0 = kappa(NU, v1, v2, T);
    let on_energy = |kappa: f64| -kt * (kappa / kappa0).ln();
    // Signed deviations of ΔG‡ − kT ln κ at each source's two ends.
    let barrier = [
        delta * kcal() + on_energy(kappa(NU, v1 + delta * kcal(), v2 + delta * kcal(), T)),
        -delta * kcal() + on_energy(kappa(NU, v1 - delta * kcal(), v2 - delta * kcal(), T)),
    ];
    // ν‡ + 60 is −1440 cm⁻¹: a smaller magnitude, a smaller κ.
    let wavenumber = [
        on_energy(kappa(NU - 60.0, v1, v2, T)),
        on_energy(kappa(NU + 45.0, v1, v2, T)),
    ];
    let reach = |pair: [f64; 2]| {
        (
            pair[0].max(pair[1]).max(0.0),
            (-pair[0]).max(-pair[1]).max(0.0),
        )
    };
    let ((b_plus, b_minus), (w_plus, w_minus)) = (reach(barrier), reach(wavenumber));
    for (combination, plus, minus) in [
        (Combination::Linear, b_plus + w_plus, b_minus + w_minus),
        (
            Combination::Quadrature,
            b_plus.hypot(w_plus),
            b_minus.hypot(w_minus),
        ),
    ] {
        let input = eckart_input(
            &reactants,
            &ts,
            &products,
            Tunnelling::Eckart,
            combination,
            &terms,
        );
        let carried = transmission::run(&ctx, &input).unwrap();
        let effective = &carried.effective_barrier;
        close(effective.plus, plus, 1e-12, "G_eff plus");
        close(effective.minus, minus, 1e-12, "G_eff minus");
        close(
            carried.constant.upper() / carried.constant.value,
            (minus / kt).exp(),
            1e-12,
            "k upper",
        );
        close(
            carried.constant.lower() / carried.constant.value,
            (-plus / kt).exp(),
            1e-12,
            "k lower",
        );
        assert_eq!(effective.basis, Some(ConfidenceBasis::Heuristic));
        assert_eq!(
            carried.carried,
            Carried::Eckart {
                wavenumber_sources: 1,
                barrier_sources: 1
            }
        );
    }

    // Wigner: κ = 1 + u²/24 at the two ends of the wavenumber term, exactly;
    // the barrier term leaves κ alone.
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Wigner,
        Combination::Linear,
        &terms,
    );
    let carried = transmission::run(&ctx, &input).unwrap();
    let u = |wavenumber: f64| quantum(wavenumber) / kt;
    let wigner = |wavenumber: f64| 1.0 + u(wavenumber).powi(2) / 24.0;
    close(carried.kappa.value, wigner(NU), 1e-12, "Wigner κ");
    close(
        carried.kappa.lower(),
        wigner(NU - 60.0),
        1e-12,
        "Wigner κ lower",
    );
    close(
        carried.kappa.upper(),
        wigner(NU + 45.0),
        1e-12,
        "Wigner κ upper",
    );
    assert!(carried.barrier_shifts.is_empty());
    assert_eq!(
        carried.carried,
        Carried::Wigner {
            wavenumber_sources: 1
        }
    );
    let barrier_only = carried
        .effective_barrier
        .contributions
        .iter()
        .find(|c| c.source.id == "method:TS")
        .unwrap();
    assert!((barrier_only.source.at_upper / kcal() - delta).abs() < 1e-12);
}

/// `ΔG‡ − kT ln κ` along each kind of source, on a grid of 41 points — five
/// times the module's probes — for exothermic and endothermic barriers, at
/// room temperature and far below the crossover: monotone every time, so the
/// interval's ends are the source's ends, and the module's deviations are the
/// grid's end values.
#[test]
fn the_extremes_lie_at_the_ends_of_every_source() {
    let ctx = Ctx::new();
    let points: u32 = 41;
    let last = usize::try_from(points - 1).unwrap();
    for temperature in [300.0, 150.0] {
        for flip in [false, true] {
            for (role, delta) in [("TS", 2.0), ("R", 2.0), ("P", 2.0)] {
                let (mut r, mut ts, mut p) = reaction();
                for state in [&mut r, &mut ts, &mut p] {
                    *state = State {
                        temperature,
                        gibbs_correction: state.enthalpy_correction - temperature * state.entropy,
                        ..state.clone()
                    };
                }
                if flip {
                    std::mem::swap(&mut r, &mut p);
                    std::mem::swap(&mut r.label, &mut p.label);
                }
                let term = source("term", TermKind::Method, delta, ConfidenceBasis::Heuristic);
                let target = match role {
                    "TS" => &mut ts,
                    "R" => &mut r,
                    _ => &mut p,
                };
                target.sources.push(term);
                let (v1, v2) = (
                    ts.zero_point_level() - r.zero_point_level(),
                    ts.zero_point_level() - p.zero_point_level(),
                );
                // Saddle +δ: all three rise. Reactant +δ: ΔG‡ and V₁ fall.
                // Product +δ: V₂ falls.
                let (dg, d1, d2) = match role {
                    "TS" => (1.0, 1.0, 1.0),
                    "R" => (-1.0, -1.0, 0.0),
                    _ => (0.0, 0.0, -1.0),
                };
                let kt = kt(temperature);
                let kappa0 = reference_kappa(NU, v1, v2, temperature, 1.0 / 16.0);
                let grid: Vec<f64> = (0..points)
                    .map(|i| {
                        let u = f64::from(i) / f64::from(points - 1) * 2.0 - 1.0;
                        let x = u * delta * kcal();
                        if i == (points - 1) / 2 {
                            return 0.0;
                        }
                        let k =
                            reference_kappa(NU, v1 + d1 * x, v2 + d2 * x, temperature, 1.0 / 16.0);
                        dg * x - kt * (k / kappa0).ln()
                    })
                    .collect();
                let rising = grid[last] > grid[0];
                let monotone = grid
                    .windows(2)
                    .all(|w| if rising { w[1] >= w[0] } else { w[1] <= w[0] });
                assert!(monotone, "{role} at {temperature} K, flip {flip}: {grid:?}");

                let (reactants, products) = ([r], [p]);
                let input = eckart_input(
                    &reactants,
                    &ts,
                    &products,
                    Tunnelling::Eckart,
                    Combination::Linear,
                    &[],
                );
                let carried = transmission::run(&ctx, &input).unwrap();
                let source = &carried.effective_barrier.contributions[0].source;
                let ends = (grid[last], grid[0]);
                for (got, expected) in [(source.at_upper, ends.0), (source.at_lower, ends.1)] {
                    assert!(
                        (got - expected).abs() < 1e-10 * expected.abs(),
                        "{role} at {temperature} K, flip {flip}: {got} vs {expected}"
                    );
                }
            }
        }
    }
}

/// Distinct sources compose additively by the budget's rule; `κ` does not.
/// The joint corner — both terms at the ends that slow the rate — measured
/// against the composed bound shows the size of what is not represented.
#[test]
fn the_interaction_of_two_sources_inside_kappa_is_second_order() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let ts = with_source(
        ts,
        source(
            "method:TS",
            TermKind::Method,
            1.0,
            ConfidenceBasis::Heuristic,
        ),
    );
    let p = with_source(
        p,
        source(
            "method:P",
            TermKind::Method,
            1.0,
            ConfidenceBasis::Heuristic,
        ),
    );
    let (reactants, products) = ([r], [p]);
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    let carried = transmission::run(&ctx, &input).unwrap();
    let kt = kt(T);
    let (v1, v2) = (11.7 * kcal(), 17.2 * kcal());
    let kappa0 = kappa(NU, v1, v2, T);
    // Slowest corner: saddle up (ΔG‡ +1) and product up (V₂ −1), together.
    let d = kcal();
    let corner = d - kt * (kappa(NU, v1 + d, v2 + d - d, T) / kappa0).ln();
    let composed = carried.effective_barrier.plus;
    let interaction = (composed - corner).abs() / composed;
    // 5.2e-4 of the half-width for two 1 kcal/mol terms at 300 K.
    assert!(interaction < 2e-3, "interaction {interaction:e}");
    assert!(interaction > 0.0);
}

#[test]
fn without_a_correction_or_without_terms_the_rate_is_unchanged() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let ts = with_source(
        ts,
        source(
            "method:TS",
            TermKind::Method,
            1.0,
            ConfidenceBasis::Heuristic,
        ),
    );
    let (reactants, products) = ([r], [p]);
    let none = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::None,
        Combination::Linear,
        &[],
    );
    let carried = transmission::run(&ctx, &none).unwrap();
    assert_eq!(carried.carried, Carried::NoCorrection);
    for (got, expected) in [
        (carried.constant.value, carried.rate.constant.value),
        (carried.constant.minus, carried.rate.constant.minus),
        (carried.constant.plus, carried.rate.constant.plus),
        (carried.kappa.value, 1.0),
    ] {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    // Wigner with no wavenumber term: κ has no width and the rate's interval
    // is the barrier's, to rounding.
    let wigner = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Wigner,
        Combination::Linear,
        &[],
    );
    let carried = transmission::run(&ctx, &wigner).unwrap();
    assert_eq!(carried.kappa.plus.to_bits(), 0.0_f64.to_bits());
    close(
        carried.constant.value,
        carried.rate.constant.value,
        1e-12,
        "k",
    );
    close(
        carried.constant.factor_up(),
        carried.rate.constant.factor_up(),
        1e-12,
        "factor",
    );
    // And the result is a pure function of its input.
    let eckart = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    let (first, second) = (
        transmission::run(&ctx, &eckart).unwrap(),
        transmission::run(&ctx, &eckart).unwrap(),
    );
    assert_eq!(format!("{first:?}"), format!("{second:?}"));
}

#[test]
fn sources_that_leave_no_saddle_or_no_barrier_are_refused() {
    let ctx = Ctx::new();
    let (r, ts, p) = reaction();
    let (reactants, products) = ([r.clone()], [p.clone()]);
    let field_of = |input: &Input<'_>| match transmission::run(&ctx, input) {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    // A wavenumber term that reaches a real frequency.
    let real = [Source {
        id: "nu".into(),
        kind: TermKind::Numeric,
        basis: ConfidenceBasis::Calibrated,
        coverage: None,
        at_upper: 1600.0,
        at_lower: -10.0,
    }];
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &real,
    );
    assert_eq!(field_of(&input), "answers.transmission.wavenumber_sources");
    let nan = [Source {
        at_upper: f64::NAN,
        ..real[0].clone()
    }];
    let input = Input {
        wavenumber_sources: &nan,
        ..input
    };
    assert_eq!(field_of(&input), "answers.transmission.wavenumber_sources");

    // A product term of 20 kcal/mol lifts the product above the saddle.
    let high = [with_source(
        p.clone(),
        source(
            "method:P",
            TermKind::Method,
            20.0,
            ConfidenceBasis::Heuristic,
        ),
    )];
    let input = eckart_input(
        &reactants,
        &ts,
        &high,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    assert_eq!(field_of(&input), "answers.transmission.barrier_sources");

    // One identity on the wavenumber and on a record.
    let ts_term = with_source(
        ts.clone(),
        source("shared", TermKind::Numeric, 0.5, ConfidenceBasis::Heuristic),
    );
    let clash = [Source {
        id: "shared".into(),
        ..real[0].clone()
    }];
    let clash = [Source {
        at_upper: 30.0,
        ..clash[0].clone()
    }];
    let input = eckart_input(
        &reactants,
        &ts_term,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &clash,
    );
    assert!(matches!(
        transmission::run(&ctx, &input),
        Err(QError::InvalidInput { .. })
    ));

    // The rate's own refusals come through: Eckart without products.
    let mut no_products = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    no_products.rate.products = None;
    assert!(matches!(
        transmission::run(&ctx, &no_products),
        Err(QError::InvalidInput { .. })
    ));

    ctx.cancel_token().cancel();
    let input = eckart_input(
        &reactants,
        &ts,
        &products,
        Tunnelling::Eckart,
        Combination::Linear,
        &[],
    );
    assert!(matches!(
        transmission::run(&ctx, &input),
        Err(QError::Cancelled { .. })
    ));
}
