//! Wigner and Eckart tunnelling against references written a different way.
//!
//! Three independent checks on the Eckart transmission probability and its
//! thermal average, none of which shares code or parametrization with the
//! module under test:
//!
//! - the Johnston–Heicklen (1962) form in `α₁, α₂, ξ`, where the module works
//!   in `A, B, C` measured from the higher asymptote;
//! - a direct numerical solution of the Schrödinger equation on the Eckart
//!   potential itself, which also tests that fitting the curvature to the
//!   imaginary frequency makes the mass drop out;
//! - a brute-force Simpson average over energy, where the module uses adaptive
//!   Gauss–Legendre in `√ε`.

mod answers_support;

use answers_support::{KB, LIGHT, PLANCK, kcal};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::answers::tunnelling::{self, Model};

/// `hν` in Hartree for a wavenumber in cm⁻¹, from SI constants.
fn quantum(wavenumber: f64) -> f64 {
    PLANCK * LIGHT * 100.0 * wavenumber / answers_support::HARTREE_J
}

/// `k_B T` in Hartree, from SI constants.
fn kt(temperature: f64) -> f64 {
    KB * temperature / answers_support::HARTREE_J
}

/// Johnston & Heicklen, J. Phys. Chem. 66, 532 (1962): the transmission
/// probability at `energy` above the reactants, in their reduced variables.
fn johnston_heicklen(energy: f64, hv: f64, v1: f64, v2: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let (alpha1, alpha2, xi) = (tau * v1 / hv, tau * v2 / hv, energy / v1);
    let below_products = (xi - 1.0) * alpha1 + alpha2;
    if xi <= 0.0 || below_products <= 0.0 {
        return 0.0;
    }
    let denominator = alpha1.sqrt().recip() + alpha2.sqrt().recip();
    let two_pi_a = 2.0 * (alpha1 * xi).sqrt() / denominator;
    let two_pi_b = 2.0 * below_products.sqrt() / denominator;
    let under = alpha1 * alpha2 - tau * tau / 16.0;
    let cosh_d = if under >= 0.0 {
        (2.0 * under.sqrt()).cosh()
    } else {
        (2.0 * (-under).sqrt()).cos()
    };
    1.0 - ((two_pi_a - two_pi_b).cosh() + cosh_d) / ((two_pi_a + two_pi_b).cosh() + cosh_d)
}

fn eckart(wavenumber: f64, forward: f64, reverse: f64) -> Model {
    Model::Eckart {
        imaginary_wavenumber: -wavenumber,
        forward_barrier: forward,
        reverse_barrier: reverse,
    }
}

#[test]
fn the_transmission_probability_is_the_johnston_heicklen_formula() {
    // Exothermic, endothermic and symmetric barriers, and one so low and thin
    // that the formula's `cosh` turns into a cosine.
    for (wavenumber, v1_kcal, v2_kcal) in [
        (1500.0, 10.0, 16.0),
        (1500.0, 16.0, 10.0),
        (900.0, 7.5, 7.5),
        (1500.0, 0.2, 0.2),
        (2500.0, 0.4, 1.1),
    ] {
        let (hv, v1, v2) = (quantum(wavenumber), v1_kcal * kcal(), v2_kcal * kcal());
        for fraction in [0.4, 0.7, 0.95, 1.0, 1.05, 1.5, 3.0] {
            let energy = fraction * v1.max(v1 - v2 + 1e-3 * v2);
            let expected = johnston_heicklen(energy, hv, v1, v2);
            let got = tunnelling::eckart_transmission(energy, -wavenumber, v1, v2).unwrap();
            if expected > 1e-3 {
                assert!(
                    (got / expected - 1.0).abs() < 1e-8,
                    "ν={wavenumber} V=({v1_kcal},{v2_kcal}) E={fraction}V1: {got} vs {expected}"
                );
            } else {
                // The reference form subtracts two nearly equal numbers here.
                assert!((got - expected).abs() < 1e-11);
            }
            assert!((0.0..=1.0).contains(&got));
        }
        // Nothing is transmitted below the higher asymptote.
        let threshold = (v1 - v2).max(0.0);
        let below = tunnelling::eckart_transmission(threshold - 1e-6, -wavenumber, v1, v2);
        assert_eq!(below.unwrap().to_bits(), 0.0_f64.to_bits());
    }
}

/// The Eckart potential `A y/(1+y) + B y/(1+y)²`, `y = exp(x/a)`, with `a`
/// chosen so that a particle of mass `mass` has imaginary frequency `hv` at the
/// top; atomic units.
struct Potential {
    a: f64,
    b: f64,
    length: f64,
    mass: f64,
}

impl Potential {
    fn fitted(mass: f64, hv: f64, v1: f64, v2: f64) -> Self {
        let a = v1 - v2;
        let b = (v1.sqrt() + v2.sqrt()).powi(2);
        // |V″| at the maximum is (B²−A²)²/(8 a² B³), and it must equal μω².
        let length = ((b * b - a * a).powi(2) / (8.0 * b.powi(3) * mass * hv * hv)).sqrt();
        Self { a, b, length, mass }
    }

    fn at(&self, x: f64) -> f64 {
        let y = (x / self.length).exp();
        self.a * y / (1.0 + y) + self.b * y / (1.0 + y).powi(2)
    }

    /// Transmission at `energy` by integrating `ψ″ = 2μ(V − E)ψ` with RK4 from
    /// a purely outgoing wave on the product side back to the reactant side.
    fn transmission(&self, energy: f64) -> f64 {
        let reach = 45.0 * self.length;
        let steps = 60_000_u32;
        let h = -2.0 * reach / f64::from(steps);
        let k_in = (2.0 * self.mass * energy).sqrt();
        let k_out = (2.0 * self.mass * (energy - self.a)).sqrt();
        // Real and imaginary parts evolve independently: [ψ, ψ′] twice.
        let phase = k_out * reach;
        let mut waves = [
            [phase.cos(), -k_out * phase.sin()],
            [phase.sin(), k_out * phase.cos()],
        ];
        let slope = |x: f64, s: [f64; 2]| [s[1], 2.0 * self.mass * (self.at(x) - energy) * s[0]];
        let mut x = reach;
        for _ in 0..steps {
            for wave in &mut waves {
                let s = *wave;
                let k1 = slope(x, s);
                let k2 = slope(
                    x + 0.5 * h,
                    [s[0] + 0.5 * h * k1[0], s[1] + 0.5 * h * k1[1]],
                );
                let k3 = slope(
                    x + 0.5 * h,
                    [s[0] + 0.5 * h * k2[0], s[1] + 0.5 * h * k2[1]],
                );
                let k4 = slope(x + h, [s[0] + h * k3[0], s[1] + h * k3[1]]);
                for i in 0..2 {
                    wave[i] = s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                }
            }
            x += h;
        }
        // ψ = I e^{ikx} + R e^{−ikx}  ⇒  |I|² = ¼ |ψ − iψ′/k|².
        let [[re, d_re], [im, d_im]] = waves;
        let incident = 0.25 * ((re + d_im / k_in).powi(2) + (im - d_re / k_in).powi(2));
        (k_out / k_in) / incident
    }
}

#[test]
fn the_closed_form_is_the_solution_of_the_schrodinger_equation() {
    for (mass, wavenumber, v1_kcal, v2_kcal) in [
        (1836.15, 1500.0, 10.0, 16.0),
        (1836.15, 1500.0, 16.0, 10.0),
        // A heavier particle with the same frequency: a different width, the
        // same transmission — the mass has dropped out of the fitted form.
        (3672.3, 1500.0, 10.0, 16.0),
        (1836.15, 1500.0, 0.2, 0.2),
    ] {
        let (hv, v1, v2) = (quantum(wavenumber), v1_kcal * kcal(), v2_kcal * kcal());
        let potential = Potential::fitted(mass, hv, v1, v2);
        // The fit itself, by finite differences on the potential: the top is
        // at V₁ and its curvature is −μ(hν)².
        let top =
            potential.length * ((potential.b + potential.a) / (potential.b - potential.a)).ln();
        assert!((potential.at(top) / v1 - 1.0).abs() < 1e-12);
        let d = 1e-3 * potential.length;
        let curvature = (potential.at(top + d) - 2.0 * v1 + potential.at(top - d)) / (d * d);
        assert!((-curvature / (mass * hv * hv) - 1.0).abs() < 1e-5);

        for fraction in [0.6, 0.9, 1.0, 1.3] {
            let energy = fraction * v1.max(v1 - v2) + if v1 > v2 { 0.1 * v2 } else { 0.0 };
            let numerical = potential.transmission(energy);
            let closed = tunnelling::eckart_transmission(energy, -wavenumber, v1, v2).unwrap();
            assert!(
                (closed / numerical - 1.0).abs() < 1e-6,
                "μ={mass} V=({v1_kcal},{v2_kcal}) E={energy}: {closed} vs {numerical}"
            );
        }
    }
}

/// `κ(T)` by composite Simpson in energy with the Johnston–Heicklen form.
fn simpson_kappa(hv: f64, v1: f64, v2: f64, kt: f64) -> f64 {
    let (lower, upper) = ((v1 - v2).max(0.0), v1 + 45.0 * kt);
    let intervals = 2_000_000_u32;
    let h = (upper - lower) / f64::from(intervals);
    let f = |e: f64| johnston_heicklen(e, hv, v1, v2) * (-(e - v1) / kt).exp();
    let mut sum = f(lower) + f(upper);
    for at in 1..intervals {
        let weight = if at % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * f(lower + h * f64::from(at));
    }
    sum * h / 3.0 / kt
}

#[test]
fn the_thermal_average_agrees_with_an_independent_quadrature() {
    let ctx = Ctx::new();
    for (wavenumber, v1_kcal, v2_kcal, temperature) in [
        (1500.0, 10.0, 16.0, 1000.0),
        (1500.0, 10.0, 16.0, 500.0),
        (1500.0, 16.0, 10.0, 500.0),
        (900.0, 7.5, 7.5, 400.0),
    ] {
        let (hv, v1, v2) = (quantum(wavenumber), v1_kcal * kcal(), v2_kcal * kcal());
        let expected = simpson_kappa(hv, v1, v2, kt(temperature));
        let got = tunnelling::run(&ctx, eckart(wavenumber, v1, v2), temperature).unwrap();
        assert!(
            (got.kappa / expected - 1.0).abs() < 1e-6,
            "ν={wavenumber} V=({v1_kcal},{v2_kcal}) T={temperature}: {} vs {expected}",
            got.kappa
        );
        assert!((got.reduced_frequency.unwrap() - hv / kt(temperature)).abs() < 1e-8);
        assert!(got.evaluations > 0 && got.quadrature_error < 1e-10 * got.kappa);
    }
}

#[test]
fn the_correction_vanishes_when_the_temperature_is_high_or_the_barrier_wide() {
    let ctx = Ctx::new();
    let (v1, v2) = (10.0 * kcal(), 16.0 * kcal());
    // T → ∞ at fixed barrier.
    let excess: Vec<f64> = [300.0, 3_000.0, 30_000.0, 300_000.0]
        .iter()
        .map(|t| {
            (tunnelling::run(&ctx, eckart(1500.0, v1, v2), *t)
                .unwrap()
                .kappa
                - 1.0)
                .abs()
        })
        .collect();
    assert!(excess.windows(2).all(|w| w[1] < w[0]), "{excess:?}");
    assert!(excess[3] < 1e-3, "{excess:?}");
    // ν‡ → 0 at fixed temperature: a wide barrier is a classical one.
    let excess: Vec<f64> = [1000.0, 100.0, 10.0, 1.0]
        .iter()
        .map(|nu| {
            (tunnelling::run(&ctx, eckart(*nu, v1, v2), 300.0)
                .unwrap()
                .kappa
                - 1.0)
                .abs()
        })
        .collect();
    assert!(excess.windows(2).all(|w| w[1] < w[0]), "{excess:?}");
    assert!(excess[3] < 1e-5, "{excess:?}");
}

/// For a tall barrier (`V ≫ kT`) and a small `u = hν/kT`, the exact average
/// must reduce to Wigner's `1 + u²/24`: the correction scales as `u²` and its
/// coefficient is `1/24` up to terms of order `kT/V` and `u²`.
#[test]
fn eckart_reduces_to_wigner_at_small_reduced_frequency() {
    let ctx = Ctx::new();
    let temperature = 300.0;
    let barrier = 100.0 * kt(temperature);
    let excess = |wavenumber: f64| -> (f64, f64) {
        let c = tunnelling::run(&ctx, eckart(wavenumber, barrier, barrier), temperature).unwrap();
        (c.reduced_frequency.unwrap(), c.kappa - 1.0)
    };
    let (u1, e1) = excess(20.0);
    let (u2, e2) = excess(40.0);
    let (u4, e4) = excess(80.0);
    assert!(u1 < 0.1 && (u4 / u1 - 4.0).abs() < 1e-12);
    // The right order: doubling u quadruples the correction.
    assert!((e2 / e1 - 4.0).abs() < 0.02, "{}", e2 / e1);
    assert!((e4 / e2 - 4.0).abs() < 0.05, "{}", e4 / e2);
    // The right coefficient: 1/24 to within the O(kT/V) = 1% it is good to.
    for (u, e) in [(u1, e1), (u2, e2)] {
        assert!(
            (e / (u * u / 24.0) - 1.0).abs() < 0.03,
            "{}",
            e / (u * u / 24.0)
        );
        let wigner = tunnelling::wigner(u);
        assert!((wigner - 1.0 - u * u / 24.0).abs() < 1e-16);
    }
    // And the Wigner model through the entry point gives the same number.
    let model = Model::Wigner {
        imaginary_wavenumber: -20.0,
    };
    let wigner = tunnelling::run(&ctx, model, temperature).unwrap();
    assert!((wigner.kappa - 1.0 - e1).abs() < 0.03 * e1);
    assert!(wigner.warnings.is_empty());
}

#[test]
fn deep_tunnelling_is_finite_warned_about_and_refused_only_when_unrepresentable() {
    let ctx = Ctx::new();
    let (v1, v2) = (10.0 * kcal(), 16.0 * kcal());
    // 60 K: V/kT = 84 and u = 36, far below the crossover temperature.
    let cold = tunnelling::run(&ctx, eckart(1500.0, v1, v2), 60.0).unwrap();
    assert!(cold.kappa.is_finite() && cold.kappa > 1e6, "{}", cold.kappa);
    assert_eq!(cold.warnings.len(), 1);
    assert_eq!(cold.warnings[0].code, "TUNNEL_BELOW_CROSSOVER");
    // The same average by brute force, to the accuracy Simpson reaches on an
    // integrand this peaked.
    let expected = simpson_kappa(quantum(1500.0), v1, v2, kt(60.0));
    assert!(
        (cold.kappa / expected - 1.0).abs() < 1e-4,
        "{} vs {expected}",
        cold.kappa
    );
    // At 7 K the Boltzmann factor alone, exp(V/kT) = exp(719), overflows a
    // double; the logarithmic form keeps the product finite.
    assert!((v1 / kt(7.0)).exp().is_infinite());
    let colder = tunnelling::run(&ctx, eckart(1500.0, v1, v2), 7.0).unwrap();
    assert!(colder.kappa.is_finite() && colder.kappa > cold.kappa);
    // At 5 K the coefficient itself is beyond a double, and that is an error
    // rather than an infinity.
    assert!(matches!(
        tunnelling::run(&ctx, eckart(1500.0, v1, v2), 5.0),
        Err(QError::Numeric { .. })
    ));

    for (model, temperature) in [
        (eckart(1500.0, v1, v2), -300.0),
        (eckart(-1500.0, v1, v2), 300.0),
        (eckart(1500.0, v1, 0.0), 300.0),
        (eckart(1500.0, f64::NAN, v2), 300.0),
    ] {
        let refusal = tunnelling::run(&ctx, model, temperature);
        assert!(
            matches!(refusal, Err(QError::InvalidInput { .. })),
            "{model:?}"
        );
    }
}

#[test]
fn the_average_is_deterministic_to_the_bit() {
    let ctx = Ctx::new();
    let model = eckart(1321.0, 8.3 * kcal(), 21.9 * kcal());
    let first = tunnelling::run(&ctx, model, 273.15).unwrap();
    let second = tunnelling::run(&ctx, model, 273.15).unwrap();
    assert_eq!(first.kappa.to_bits(), second.kappa.to_bits());
    assert_eq!(first, second);
}
