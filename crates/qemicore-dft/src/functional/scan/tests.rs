//! SCAN against the constraints it was built to satisfy.
//!
//! Almost nothing here compares SCAN with another implementation of SCAN. The
//! functional was constructed from exact conditions, and each of those is a
//! check that shares no code with the thing checked: the uniform gas is the
//! LSDA already in this crate, the hydrogen atom's exchange energy is `−5/16`,
//! a one-electron density has no correlation energy. A transcription error in
//! any constant breaks at least one of them.

use super::super::lda::{Pw92Correlation, Slater};
use super::*;

const PI: f64 = std::f64::consts::PI;

/// A point described the way the paper describes one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Point {
    pub(crate) density: Density,
    pub(crate) kinetic: Kinetic,
}

/// A spin-unpolarised point of total density `n`, reduced gradient `s` and
/// iso-orbital indicator `alpha`.
pub(crate) fn unpolarised(n: f64, s: f64, alpha: f64) -> Point {
    let scale = fermi_scale();
    let gradient = s * s * 4.0 * scale * n.powf(8.0 / 3.0);
    let tau = gradient / (8.0 * n) + alpha * 0.3 * scale * n.powf(5.0 / 3.0);
    Point {
        density: Density::restricted(n, gradient),
        kinetic: Kinetic::restricted(tau),
    }
}

/// A polarised point in which each spin, taken as the unpolarised density
/// `2n_σ`, has reduced gradient `s` and indicator `alpha`. The two spin
/// gradients make an angle whose cosine is `cosine`.
pub(crate) fn polarised(n: f64, zeta: f64, s: f64, alpha: f64, cosine: f64) -> Point {
    let scale = fermi_scale();
    let channel = |rho: f64| {
        let doubled = 2.0 * rho;
        // 4σ_σσ = s² 4 (3π²)^{2/3} (2n_σ)^{8/3}, and 2τ_σ likewise.
        let sigma = s * s * scale * doubled.powf(8.0 / 3.0);
        let tau = if rho > 0.0 {
            sigma / (8.0 * rho) + alpha * 0.15 * scale * doubled.powf(5.0 / 3.0)
        } else {
            0.0
        };
        (sigma, tau)
    };
    let rho_alpha = 0.5 * n * (1.0 + zeta);
    let rho_beta = 0.5 * n * (1.0 - zeta);
    let (sigma_aa, tau_alpha) = channel(rho_alpha);
    let (sigma_bb, tau_beta) = channel(rho_beta);
    Point {
        density: Density {
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab: cosine * (sigma_aa * sigma_bb).sqrt(),
            sigma_bb,
        },
        kinetic: Kinetic {
            tau_alpha,
            tau_beta,
        },
    }
}

fn exchange_enhancement(s: f64, alpha: f64) -> f64 {
    let n = 0.7;
    let point = unpolarised(n, s, alpha);
    ScanExchange
        .evaluate_kinetic(&point.density, &point.kinetic)
        .value
        .e
        / (-DIRAC * n.powf(4.0 / 3.0))
}

/// The seven inputs and the seven derivative outputs, in one order.
pub(crate) fn inputs(point: &Point) -> [f64; 7] {
    [
        point.density.rho_alpha,
        point.density.rho_beta,
        point.density.sigma_aa,
        point.density.sigma_ab,
        point.density.sigma_bb,
        point.kinetic.tau_alpha,
        point.kinetic.tau_beta,
    ]
}

pub(crate) fn from_inputs(x: [f64; 7]) -> Point {
    Point {
        density: Density {
            rho_alpha: x[0],
            rho_beta: x[1],
            sigma_aa: x[2],
            sigma_ab: x[3],
            sigma_bb: x[4],
        },
        kinetic: Kinetic {
            tau_alpha: x[5],
            tau_beta: x[6],
        },
    }
}

pub(crate) fn outputs(value: &MetaValue) -> [f64; 7] {
    [
        value.value.v_rho_alpha,
        value.value.v_rho_beta,
        value.value.v_sigma_aa,
        value.value.v_sigma_ab,
        value.value.v_sigma_bb,
        value.v_tau_alpha,
        value.v_tau_beta,
    ]
}

pub(crate) const LABELS: [&str; 7] = [
    "v_rho_alpha",
    "v_rho_beta",
    "v_sigma_aa",
    "v_sigma_ab",
    "v_sigma_bb",
    "v_tau_alpha",
    "v_tau_beta",
];

/// Relative steps tried when differencing. See [`worst_derivative_error`].
pub(crate) const STEPS: [f64; 4] = [1e-3, 1e-4, 1e-5, 1e-6];

/// Largest disagreement between the returned derivatives and a fourth-order
/// central difference of the returned energy, and the label of the worst one.
///
/// The disagreement is measured on the logarithmic derivative `x ∂e/∂x`,
/// relative to its own size or to `1e-4 |e|`, whichever is larger. The floor
/// matters where a derivative all but vanishes — `∂e/∂τ` of correlation on the
/// flat part of the switch is `1e-10` of the energy scale, and differencing
/// cannot resolve a number that small relative to itself. Where the energy
/// itself vanishes (correlation of a one-electron point) the floor falls back
/// to `1e-10` of the point's Slater exchange energy.
///
/// Each variable is differenced at every step in `steps` and the best
/// agreement is kept. No single step serves this functional: `α` is a small
/// difference of large numbers at large gradient (`τ_W/τ_unif = (5/3)s²`), so
/// a step that is small in the density can carry `α` across the whole switch,
/// while a step small enough for that drowns a minority spin channel's
/// derivative in the rounding of the total energy. A wrong derivative agrees
/// at no step; a right one agrees at the step that suits the point.
///
/// Variables that are exactly zero are not differenced: an empty spin channel
/// and a vanishing gradient are edges of the domain.
pub(crate) fn worst_derivative_error(
    functional: &dyn Functional,
    point: &Point,
    steps: &[f64],
) -> (f64, usize) {
    let x = inputs(point);
    let analytic = outputs(&functional.evaluate_kinetic(&point.density, &point.kinetic));
    let energy = |y: [f64; 7]| {
        let p = from_inputs(y);
        functional.evaluate_kinetic(&p.density, &p.kinetic).value.e
    };
    let floor = (1e-4 * energy(x).abs()).max(1e-10 * Slater.evaluate(&point.density).e.abs());
    let mut worst = (0.0, 0);
    for index in 0..7 {
        if x[index] == 0.0 {
            continue;
        }
        let mut best = f64::INFINITY;
        for step in steps {
            let h = step * x[index].abs();
            let at = |k: f64| {
                let mut y = x;
                y[index] += k * h;
                energy(y)
            };
            let numeric = (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * h);
            let scale = (numeric.abs().max(analytic[index].abs()) * x[index].abs()).max(floor);
            best = best.min((analytic[index] - numeric).abs() * x[index].abs() / scale);
        }
        if best > worst.0 {
            worst = (best, index);
        }
    }
    worst
}

/// The constants the paper derives agree with the values its own table prints.
///
/// Table SI lists `b_1`, `b_2`, `b_4` and `μ_AK` to four figures and the text
/// gives the formulas; the text gives `χ_∞(0)` to six and its formula. A
/// formula typed wrongly disagrees with the table, so this is the paper
/// checking the transcription of the paper. The four correlation constants
/// that carry libxc's digits instead (`γ`, `β(0)`, `χ_∞`, the `G_c` slope;
/// see the module documentation) are checked against the formula or the
/// printed value they stand for.
#[test]
fn the_derived_constants_reproduce_the_published_table() {
    for (label, derived, printed) in [
        ("b1", b1(), 0.1566),
        ("b2", b2(), 0.1208),
        ("b4", b4(), 0.1218),
        ("mu_AK", MU_AK, 0.1234),
    ] {
        assert!(
            (derived - printed).abs() < 6e-5,
            "{label}: the formula gives {derived:.6}, Table SI prints {printed}"
        );
    }
    // Table SII rounds the correlation parameters the text gives in full.
    for (label, full, printed) in [
        ("b1c", B1C, 0.028_58),
        ("b2c", B2C, 0.0889),
        ("b3c", B3C, 0.1255),
    ] {
        assert!(
            (full - printed).abs() < 6e-5,
            "{label}: {full} vs {printed}"
        );
    }

    // χ_∞(ζ=0) = (3π²/16)^{2/3} β(r_s→∞) φ / [c_x(0) − f_0], with f_0 = −0.9
    // and c_x(0) = −(3/4π)(9π/4)^{1/3} (text after Eq. S16), on the paper's
    // β(0) = 0.066725 as libxc forms it: the constant is that formula in full,
    // and it rounds to the 0.128026 the paper prints.
    let beta_infinity = 0.066_725 * BETA_NUMERATOR / BETA_DENOMINATOR;
    let c_x = -(3.0 / (4.0 * PI)) * (9.0 * PI / 4.0).cbrt();
    let chi = (3.0 * PI * PI / 16.0).powf(2.0 / 3.0) * beta_infinity / (c_x + 0.9);
    assert!(
        (chi - CHI_INFINITY).abs() < 1e-15 * CHI_INFINITY,
        "the formula gives {chi:.17}, the constant is {CHI_INFINITY}"
    );
    assert!(
        (CHI_INFINITY - 0.128_026).abs() < 5e-7,
        "{CHI_INFINITY} does not round to the printed 0.128026"
    );
    // γ is (1 − ln 2)/π², which the paper prints as 0.031091.
    let gamma = (1.0 - std::f64::consts::LN_2) / (PI * PI);
    assert!(
        (gamma - GAMMA).abs() < 1e-16,
        "(1 - ln 2)/pi^2 = {gamma:.17}, GAMMA = {GAMMA}"
    );
    for (label, value, printed) in [
        ("gamma", GAMMA, 0.031_091),
        ("beta(0)", BETA_0, 0.066_725),
        ("G_c slope", GC_SLOPE, 2.3631),
    ] {
        assert!(
            (value - printed).abs() <= 1e-4 * printed,
            "{label}: {value} is more than 1e-4 of itself from the printed {printed}"
        );
    }
}

/// At `s = 0`, `α = 1` SCAN is the local spin density approximation.
///
/// Appropriate norm (a). Both switching functions vanish, the gradient
/// corrections vanish, and what is left must be Slater exchange and PW92
/// correlation — functionals that already exist here and share nothing with
/// this file but the PW92 routine.
#[test]
fn the_uniform_electron_gas_is_the_lsda() {
    let mut worst: f64 = 0.0;
    for rs in [0.2_f64, 1.0, 2.0, 5.0, 20.0, 100.0] {
        let n = 3.0 / (4.0 * PI * rs.powi(3));
        for zeta in [0.0_f64, 0.3, 0.8, 1.0, -0.5] {
            let point = polarised(n, zeta, 0.0, 1.0, 1.0);
            let exchange = ScanExchange
                .evaluate_kinetic(&point.density, &point.kinetic)
                .value
                .e;
            let correlation = ScanCorrelation
                .evaluate_kinetic(&point.density, &point.kinetic)
                .value
                .e;
            let slater = Slater.evaluate(&point.density).e;
            let pw92 = Pw92Correlation.evaluate(&point.density).e;
            for (label, got, want) in [
                ("exchange", exchange, slater),
                ("correlation", correlation, pw92),
            ] {
                let error = ((got - want) / want).abs();
                worst = worst.max(error);
                assert!(
                    error < 1e-10,
                    "{label} at rs={rs}, ζ={zeta}: SCAN gives {got:.15e}, the LSDA {want:.15e}"
                );
            }
        }
    }
    println!("uniform gas: largest relative deviation from the LSDA {worst:.2e}");
}

/// `0 < F_x ≤ 1.174` everywhere, and the bound is reached.
///
/// Constraints (1) and (6): exchange is negative, and the enhancement factor
/// never exceeds the tight bound for two-electron densities — which SCAN obeys
/// for every `α`, not only at `α = 0`.
#[test]
fn the_exchange_enhancement_factor_obeys_the_tight_bound() {
    let mut largest: f64 = 0.0;
    let mut smallest = f64::INFINITY;
    let mut gradients = vec![0.0];
    let mut indicators = vec![0.0];
    for k in 0..=120 {
        gradients.push(10.0_f64.powf(-4.0 + 0.06 * f64::from(k)));
        indicators.push(10.0_f64.powf(-4.0 + 0.06 * f64::from(k)));
    }
    // The neighbourhood of α = 1, where the switch turns on.
    for k in 0..=80 {
        indicators.push(0.8 + 0.005 * f64::from(k));
    }
    for &s in &gradients {
        for &alpha in &indicators {
            let f = exchange_enhancement(s, alpha);
            assert!(f > 0.0 && f <= H0X + 1e-12, "F_x({s}, {alpha}) = {f:.15}");
            largest = largest.max(f);
            smallest = smallest.min(f);
        }
    }
    assert!(
        (largest - H0X).abs() < 1e-12,
        "the largest enhancement factor found is {largest:.15}"
    );
    println!("F_x over the scan: {smallest:.6} to {largest:.6}");
}

/// The slowly varying limit recovers the fourth-order gradient expansion.
///
/// Constraint (4), Eq. (5): for small `s` and `α` near one the enhancement
/// factor is one plus `(10/81)s²`, minus `(1606/18225)s⁴`, plus
/// `(511/13500)s²(1−α)`, plus `(5913/405000)(1−α)²`. Each coefficient is read
/// off numerically: `μ_AK` from two small gradients at `α = 1`, the `s⁴` term
/// from what is left, and the two `α` terms from displacements about `α = 1`,
/// where the switching function contributes nothing at any order.
#[test]
fn the_slowly_varying_limit_recovers_the_gradient_expansion() {
    // (F − 1)/s² = μ + c₄ s² + O(s⁴): Richardson on two gradients.
    let ratio = |s: f64| (exchange_enhancement(s, 1.0) - 1.0) / (s * s);
    let (coarse, fine) = (ratio(0.02), ratio(0.01));
    let mu = (4.0 * fine - coarse) / 3.0;
    assert!(
        (mu - 10.0 / 81.0).abs() < 1e-8,
        "second-order coefficient {mu:.10}, expected {:.10}",
        10.0 / 81.0
    );
    let quartic = (coarse - fine) / (0.02_f64.powi(2) - 0.01_f64.powi(2));
    assert!(
        (quartic + 1606.0 / 18_225.0).abs() < 2e-4,
        "fourth-order coefficient {quartic:.6}, expected {:.6}",
        -1606.0 / 18_225.0
    );

    // (1−α)² at s = 0, by a symmetric second difference.
    let d = 0.01;
    let curvature = (exchange_enhancement(0.0, 1.0 - d) + exchange_enhancement(0.0, 1.0 + d)
        - 2.0 * exchange_enhancement(0.0, 1.0))
        / (2.0 * d * d);
    assert!(
        (curvature - 5913.0 / 405_000.0).abs() < 1e-5,
        "(1−α)² coefficient {curvature:.8}, expected {:.8}",
        5913.0 / 405_000.0
    );

    // s²(1−α): the antisymmetric part in α of (F − 1)/s².
    let s = 0.02;
    let slope =
        (exchange_enhancement(s, 1.0 - d) - exchange_enhancement(s, 1.0 + d)) / (2.0 * d * s * s);
    assert!(
        (slope - 511.0 / 13_500.0).abs() < 2e-4,
        "s²(1−α) coefficient {slope:.6}, expected {:.6}",
        511.0 / 13_500.0
    );
    println!(
        "gradient expansion: mu {mu:.10}, s^4 {quartic:.6}, (1-a)^2 {curvature:.8}, s^2(1-a) {slope:.6}"
    );
}

/// Exchange scales as `γ⁴` pointwise under `n(r) → γ³ n(γr)`.
///
/// Constraint (3). The density scales by `γ³`, each gradient invariant by `γ⁸`
/// and each kinetic-energy density by `γ⁵`; `s` and `α` are unchanged, so the
/// exchange energy density scales by `γ⁴` and its integral by `γ`.
#[test]
fn exchange_obeys_uniform_coordinate_scaling() {
    for point in sample() {
        let reference = ScanExchange
            .evaluate_kinetic(&point.density, &point.kinetic)
            .value
            .e;
        for gamma in [0.3_f64, 0.9, 2.0, 7.0] {
            let x = inputs(&point);
            let (g3, g5, g8) = (gamma.powi(3), gamma.powi(5), gamma.powi(8));
            let scaled = from_inputs([
                g3 * x[0],
                g3 * x[1],
                g8 * x[2],
                g8 * x[3],
                g8 * x[4],
                g5 * x[5],
                g5 * x[6],
            ]);
            if scaled.density.rho_alpha.min(scaled.density.rho_beta) < 1e-9
                && scaled.density.total() > 0.0
                && point.density.rho_alpha.min(point.density.rho_beta) > 0.0
            {
                // A channel pushed under the density cutoff is not the scaled
                // functional; skip rather than compare a screened point.
                continue;
            }
            let got = ScanExchange
                .evaluate_kinetic(&scaled.density, &scaled.kinetic)
                .value
                .e;
            let want = gamma.powi(4) * reference;
            assert!(
                (got - want).abs() <= 1e-11 * want.abs(),
                "γ={gamma}: {got:.15e} vs {want:.15e} at {point:?}"
            );
        }
    }
}

/// `E_x[n↑, n↓] = ½(E_x[2n↑] + E_x[2n↓])`.
///
/// Constraint (2). The right-hand side is evaluated through the closed-shell
/// entry — the density and `τ` halved between two equal spins — so a factor
/// lost on `σ` (four) or on `τ` (two) in the spin-resolved path shows.
#[test]
fn exchange_obeys_the_spin_scaling_relation() {
    for point in sample() {
        let mixed = ScanExchange
            .evaluate_kinetic(&point.density, &point.kinetic)
            .value
            .e;
        let doubled = |rho: f64, sigma: f64, tau: f64| {
            ScanExchange
                .evaluate_kinetic(
                    &Density::restricted(2.0 * rho, 4.0 * sigma),
                    &Kinetic::restricted(2.0 * tau),
                )
                .value
                .e
        };
        let scaled = 0.5
            * (doubled(
                point.density.rho_alpha,
                point.density.sigma_aa,
                point.kinetic.tau_alpha,
            ) + doubled(
                point.density.rho_beta,
                point.density.sigma_bb,
                point.kinetic.tau_beta,
            ));
        assert!(
            (mixed - scaled).abs() <= 1e-12 * mixed.abs(),
            "{mixed:.15e} vs {scaled:.15e} at {point:?}"
        );
    }
}

/// The correlation energy density is never positive.
///
/// Constraint (7), scanned over density, polarisation, gradient and `α`
/// including the extrapolation `α ≫ 1`, where the switching function is
/// negative and the claim is not obvious from the form.
///
/// Strict for `α > 0`. At `α = 0` with full polarisation the exact value is
/// zero, and the computed one is the rounding of `α` itself: `τ − τ_W` is a
/// difference of two numbers that are equal there and `(5/3)s²` times larger
/// than `τ_unif`, so `α` comes out as `±ε(5/3)s²` and the energy per electron
/// as that times `|ε_c¹|`. The bound allows exactly that and no more.
#[test]
fn correlation_is_non_positive() {
    let mut most_positive = f64::NEG_INFINITY;
    for rs in [0.01_f64, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 200.0, 2000.0] {
        let n = 3.0 / (4.0 * PI * rs.powi(3));
        for zeta in [0.0_f64, 0.2, 0.6, 0.95, 1.0] {
            for s in [0.0_f64, 0.05, 0.3, 1.0, 3.0, 10.0, 100.0] {
                for alpha in [0.0_f64, 0.2, 0.9, 1.0, 1.1, 2.0, 5.0, 50.0, 1e4] {
                    let point = polarised(n, zeta, s, alpha, 1.0);
                    let e = ScanCorrelation
                        .evaluate_kinetic(&point.density, &point.kinetic)
                        .value
                        .e;
                    most_positive = most_positive.max(e / n);
                    let rounding = if alpha == 0.0 {
                        8.0 * f64::EPSILON * (1.0 + 5.0 * s * s)
                    } else {
                        0.0
                    };
                    assert!(
                        e / n <= rounding,
                        "ε_c = {:.6e} at rs={rs}, ζ={zeta}, s={s}, α={alpha}",
                        e / n
                    );
                }
            }
        }
    }
    println!("largest correlation energy per electron in the scan: {most_positive:.3e}");
}

/// A one-electron density has no correlation energy, and the fully polarised
/// limit is approached continuously.
///
/// Constraint (11). `ζ = 1` with `α = 0` is any one-electron density: the
/// switching function is one, `G_c(1) = 0`, and the energy is zero to the
/// rounding of `α`. The spin-swapped point must give the swapped result, and a
/// vanishing minority density must give the polarised value in the limit.
#[test]
fn the_spin_limits_are_consistent() {
    for n in [1e-3_f64, 0.2, 4.0] {
        for s in [0.0_f64, 0.4, 2.0, 9.0] {
            let one_electron = polarised(n, 1.0, s, 0.0, 1.0);
            let value =
                ScanCorrelation.evaluate_kinetic(&one_electron.density, &one_electron.kinetic);
            // Zero up to the rounding of α (see `correlation_is_non_positive`).
            assert!(
                (value.value.e / n).abs() <= 8.0 * f64::EPSILON * (1.0 + 5.0 * s * s),
                "one-electron correlation energy per electron {:.3e} at n={n}, s={s}",
                value.value.e / n
            );

            for alpha in [0.0_f64, 0.7, 1.5] {
                // ζ → 1 continuously.
                let limit = polarised(n, 1.0, s, alpha, 1.0);
                let near = polarised(n, 1.0 - 1e-9, s, alpha, 1.0);
                let at = |p: &Point| Scan.evaluate_kinetic(&p.density, &p.kinetic).value.e;
                assert!(
                    (at(&limit) - at(&near)).abs() < 1e-6 * at(&limit).abs(),
                    "ζ→1 at n={n}, s={s}, α={alpha}: {:.12e} vs {:.12e}",
                    at(&limit),
                    at(&near)
                );

                // ζ = 0 through the polarised constructor is the closed shell.
                let open = polarised(n, 0.0, s, alpha, 1.0);
                let closed = unpolarised(n, s, alpha);
                assert!(
                    (at(&open) - at(&closed)).abs() <= 1e-13 * at(&closed).abs(),
                    "ζ=0 at n={n}, s={s}, α={alpha}"
                );

                // Exchanging the spins exchanges the outputs.
                let mixed = polarised(n, 0.4, s, alpha, 0.6);
                let x = inputs(&mixed);
                let swapped = from_inputs([x[1], x[0], x[4], x[3], x[2], x[6], x[5]]);
                let a = Scan.evaluate_kinetic(&mixed.density, &mixed.kinetic);
                let b = Scan.evaluate_kinetic(&swapped.density, &swapped.kinetic);
                let (oa, ob) = (outputs(&a), outputs(&b));
                assert!((a.value.e - b.value.e).abs() <= 1e-14 * a.value.e.abs());
                for (i, j) in [(0, 1), (2, 4), (3, 3), (5, 6)] {
                    assert!(
                        (oa[i] - ob[j]).abs() <= 1e-12 * oa[i].abs().max(1e-12),
                        "{} vs swapped {}: {:.14e} vs {:.14e}",
                        LABELS[i],
                        LABELS[j],
                        oa[i],
                        ob[j]
                    );
                }
            }
        }
    }
}

/// Simpson's rule for `∫ 4π r² f(n(r)) dr` over the exact hydrogen `1s`
/// density `n = e^{−2r}/π`.
fn hydrogen_integral(f: impl Fn(f64) -> f64) -> f64 {
    let (upper, intervals) = (40.0_f64, 80_000_u32);
    let h = upper / f64::from(intervals);
    let mut total = 0.0;
    for k in 0..=intervals {
        let r = h * f64::from(k);
        let simpson = if k == 0 || k == intervals {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        total += simpson * h / 3.0 * 4.0 * PI * r * r * f((-2.0 * r).exp() / PI);
    }
    total
}

/// The hydrogen atom: `E_x = −5/16` and `E_c = 0`.
///
/// Appropriate norm (c) and constraint (11), on the exact `1s` density, for
/// which `|∇n| = 2n` and `τ = τ_W = n/2` — one electron, one spin, `α = 0`.
/// The radial integral is Simpson's rule on a grid that resolves it far below
/// the numbers quoted, so what is measured is the functional.
///
/// **The exchange energy is not `−0.3125` to `1e-6`.** With the printed
/// constants (`a_1 = 4.9479`, `h_x^0 = 1.174`) it is `−0.3124985`, `1.5e-6`
/// above the exact value. Three things are established here so that number is
/// a property of the published functional and not of this code or this
/// quadrature: Simpson's rule reproduces the closed-form LSDA exchange energy
/// of the same density; at `α = 0` the enhancement factor is the closed form
/// `h_x^0 (1 − exp(−a_1 s^{−1/2}))`, which is integrated independently of the
/// implementation and agrees with it to `1e-12`; and the same closed form at
/// both ends of the interval that rounds to the printed `a_1` moves the energy
/// by `9e-8` only, so rounding of the printed constant does not account for
/// the difference (`a_1 ≈ 4.9487` would). The remainder is the precision of
/// the fit the paper reports, which cannot be examined from here.
#[test]
fn the_hydrogen_atom_has_its_exact_exchange_energy_and_no_correlation() {
    let point = |n: f64| {
        (
            Density {
                rho_alpha: n,
                sigma_aa: 4.0 * n * n,
                ..Density::default()
            },
            Kinetic {
                tau_alpha: 0.5 * n,
                tau_beta: 0.0,
            },
        )
    };
    let exchange = hydrogen_integral(|n| {
        let (density, kinetic) = point(n);
        ScanExchange.evaluate_kinetic(&density, &kinetic).value.e
    });
    let correlation = hydrogen_integral(|n| {
        let (density, kinetic) = point(n);
        ScanCorrelation.evaluate_kinetic(&density, &kinetic).value.e
    });

    // ½ e_x(2n) at α = 0, written out: the spin-scaled density is 2n with
    // |∇(2n)| = 4n, so s = 4n / (2 (3π²)^{1/3} (2n)^{4/3}).
    let closed_form = |a1: f64| {
        hydrogen_integral(|n| {
            if n < DENSITY_CUTOFF {
                return 0.0;
            }
            let doubled = 2.0 * n;
            let s = 4.0 * n / (2.0 * (3.0 * PI * PI).cbrt() * doubled.powf(4.0 / 3.0));
            -0.5 * DIRAC * doubled.powf(4.0 / 3.0) * 1.174 * (1.0 - (-a1 / s.sqrt()).exp())
        })
    };
    let printed = closed_form(4.9479);
    let (below, above) = (closed_form(4.947_85), closed_form(4.947_95));

    // The quadrature against a closed form: Slater exchange of the same
    // density is −(3/4)(3/π)^{1/3} 2^{1/3} ∫n^{4/3}, and
    // ∫n^{4/3} = π^{−4/3} 4π · 2/(8/3)³.
    let slater = hydrogen_integral(|n| {
        Slater
            .evaluate(&Density {
                rho_alpha: n,
                ..Density::default()
            })
            .e
    });
    let slater_exact = -DIRAC * 2.0_f64.cbrt() * 4.0 * PI.powf(-1.0 / 3.0) * 27.0 / 256.0;
    assert!(
        (slater - slater_exact).abs() < 1e-11,
        "quadrature check: {slater:.13} vs {slater_exact:.13}"
    );

    println!(
        "hydrogen atom: E_x = {exchange:.10} (exact -0.3125, deviation {:.3e}); closed form at \
         a1 = 4.94785, 4.9479, 4.94795: {below:.10}, {printed:.10}, {above:.10}; \
         E_c = {correlation:.2e}; LSDA quadrature error {:.1e}",
        exchange + 0.3125,
        slater - slater_exact
    );
    assert!(
        (exchange - printed).abs() < 1e-12,
        "the implementation gives {exchange:.13}, the closed form {printed:.13}"
    );
    assert!(
        (below - above).abs() < 2e-7,
        "rounding of a1 moves the energy by {:.2e}",
        (below - above).abs()
    );
    assert!(
        (exchange + 0.3125).abs() < 2e-6,
        "E_x[SCAN] of the hydrogen atom is {exchange:.10}"
    );
    assert!(
        correlation.abs() < 1e-14,
        "E_c[SCAN] of the hydrogen atom is {correlation:e}"
    );
}

/// A spread of points: densities over six decades, every polarisation
/// including full, gradients from uniform to the tail, and `α` from the
/// single-orbital limit through the switch at one to the extrapolation.
fn sample() -> Vec<Point> {
    let mut out = Vec::new();
    for n in [1e-4_f64, 1e-2, 0.3, 3.0, 50.0] {
        for zeta in [0.0_f64, 0.3, 0.9, 1.0] {
            for s in [0.0_f64, 0.1, 0.5, 1.5, 5.0, 30.0] {
                for alpha in [0.0_f64, 0.05, 0.4, 0.8, 1.3, 2.5, 12.0] {
                    for cosine in [1.0_f64, 0.6] {
                        out.push(polarised(n, zeta, s, alpha, cosine));
                    }
                }
            }
        }
    }
    out
}

/// Every returned derivative is the derivative of the returned energy.
///
/// The dual arithmetic cannot misapply the chain rule; what this catches is a
/// variable seeded in one slot and read from another, a lost factor of two or
/// four in the spin scaling, or `τ_α` wired to `v_tau_beta`. Exchange and
/// correlation are checked apart so one cannot hide the other.
#[test]
fn derivatives_match_finite_differences_away_from_the_switch() {
    let functionals: [&dyn Functional; 3] = [&ScanExchange, &ScanCorrelation, &Scan];
    for functional in functionals {
        let mut worst = (0.0, 0, None);
        for point in sample() {
            let (error, index) = worst_derivative_error(functional, &point, &STEPS);
            if error > worst.0 {
                worst = (error, index, Some(point));
            }
        }
        println!(
            "{}: worst derivative error {:.2e} ({}) at {:?}",
            functional.name(),
            worst.0,
            LABELS[worst.1],
            worst.2
        );
        assert!(
            worst.0 < 1e-7,
            "{}: {} disagrees by {:.2e} at {:?}",
            functional.name(),
            LABELS[worst.1],
            worst.0,
            worst.2
        );
    }
}

/// The derivatives stay consistent through `α = 1`, and the switch has the
/// shape the published form implies.
///
/// The first half repeats the finite-difference check on a fine sweep of `α`
/// across the switch. The second half pins down what is awkward about the
/// published function, from closed forms that share nothing with the dual
/// arithmetic. `f(α) = exp[−c₁α/(1−α)]` has `f′ = −c₁ f/(1−α)²`, steepest at
/// `α = 1 − c₁/2` where `f′ = −(4/c₁)e^{−(2−c₁)}`; its mirror above one is
/// steepest at `α = 1 + c₂/2` where `f′ = −(4d/c₂)e^{−2}`; and between them
/// `f′` is zero to every order at `α = 1`. For exchange that is a slope of
/// `−1.58` at `α = 0.67`, under `1e-3` for `0.95 ≤ α ≤ 1.05`, and `−0.84`
/// at `α = 1.4`: `∂e/∂τ` switches off and on again across a density region
/// where nothing else changes quickly. This is the feature the quadrature has
/// to resolve, and it is left exactly as published.
#[test]
fn the_switch_is_consistent_and_has_its_published_shape() {
    let mut worst: f64 = 0.0;
    for k in 0..=400 {
        let alpha = 0.6 + 0.002 * f64::from(k);
        for (n, zeta, s) in [(0.3, 0.0, 0.5), (2.0, 0.4, 1.2), (0.02, 1.0, 0.2)] {
            let point = polarised(n, zeta, s, alpha, 1.0);
            let (error, _) = worst_derivative_error(&Scan, &point, &STEPS);
            worst = worst.max(error);
            let value = Scan.evaluate_kinetic(&point.density, &point.kinetic);
            assert!(outputs(&value).iter().all(|v| v.is_finite()));
        }
    }
    println!("through the switch: worst derivative disagreement {worst:.2e}");
    assert!(worst < 1e-7, "disagreement {worst:.2e}");

    for (label, c1, c2, d) in [("exchange", C1X, C2X, DX), ("correlation", C1C, C2C, DC)] {
        let slope = |alpha: f64| switching(Dual::variable(alpha, 0), c1, c2, d).partials[0];
        let below = 1.0 - 0.5 * c1;
        let above = 1.0 + 0.5 * c2;
        let (deepest_below, deepest_above) = (
            -(4.0 / c1) * (-(2.0 - c1)).exp(),
            -(4.0 * d / c2) * (-2.0_f64).exp(),
        );
        assert!((slope(below) - deepest_below).abs() < 1e-13);
        assert!((slope(above) - deepest_above).abs() < 1e-13);
        // Those are the extremes, and the plateau between them is flat.
        let mut flat: f64 = 0.0;
        for k in 0..=4000 {
            let alpha = 1e-3 * f64::from(k);
            let value = slope(alpha);
            let bound = if alpha < 1.0 {
                deepest_below
            } else {
                deepest_above
            };
            assert!(
                value <= 0.0 && value >= bound - 1e-12,
                "{label}: f'({alpha}) = {value}"
            );
            if (alpha - 1.0).abs() <= 0.05 {
                flat = flat.max(value.abs());
            }
        }
        println!(
            "{label}: f' is {deepest_below:.4} at alpha = {below:.4}, at most {flat:.1e} in \
             magnitude for |alpha - 1| <= 0.05, and {deepest_above:.4} at alpha = {above:.4}"
        );
        assert!(flat < 1e-2 * deepest_above.abs());
    }
}

/// At `α = 1` exactly, and within rounding of it, every output is finite and
/// the switching function is exactly zero.
#[test]
fn the_switch_is_exactly_zero_at_one() {
    for (c1, c2, d) in [(C1X, C2X, DX), (C1C, C2C, DC)] {
        for alpha in [
            1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON,
            1.0 + 1e-200,
            1.0 - 5e-4,
            1.0 + 5e-4,
        ] {
            let f = switching(Dual::variable(alpha, 0), c1, c2, d);
            assert!(f.value == 0.0, "f({alpha}) = {:e}", f.value);
            assert!(f.partials.iter().all(|p| *p == 0.0));
        }
        // The ends of the range the paper plots (Figure S2).
        let at = |alpha: f64| switching(Dual::variable(alpha, 0), c1, c2, d).value;
        assert!((at(0.0) - 1.0).abs() < 1e-15);
        assert!(at(1e12) > -d && at(1e12) < -d * (1.0 - 1e-10));
    }
    for n in [1e-3_f64, 1.0] {
        for zeta in [0.0_f64, 0.5, 1.0] {
            let point = polarised(n, zeta, 0.7, 1.0, 1.0);
            let value = Scan.evaluate_kinetic(&point.density, &point.kinetic);
            assert!(value.value.e.is_finite());
            assert!(outputs(&value).iter().all(|v| v.is_finite()));
        }
    }
}

/// SCAN is its exchange plus its correlation, in every output.
#[test]
fn scan_is_the_sum_of_its_parts() {
    for point in sample() {
        let x = ScanExchange.evaluate_kinetic(&point.density, &point.kinetic);
        let c = ScanCorrelation.evaluate_kinetic(&point.density, &point.kinetic);
        let total = Scan.evaluate_kinetic(&point.density, &point.kinetic);
        assert_eq!(total.value.e.to_bits(), (x.value.e + c.value.e).to_bits());
        for ((t, a), b) in outputs(&total).iter().zip(outputs(&x)).zip(outputs(&c)) {
            assert_eq!(t.to_bits(), (a + b).to_bits());
        }
    }
}

/// Without `τ` there is no value: every field is NaN, and the refusal helper
/// names the functional and the consumer.
#[test]
fn asking_without_the_kinetic_energy_density_gives_no_number() {
    let functionals: [&dyn Functional; 3] = [&ScanExchange, &ScanCorrelation, &Scan];
    for functional in functionals {
        assert!(functional.needs_kinetic() && functional.needs_gradient());
        let value = functional.evaluate(&Density::restricted(0.3, 0.1));
        for field in [
            value.e,
            value.v_rho_alpha,
            value.v_rho_beta,
            value.v_sigma_aa,
            value.v_sigma_ab,
            value.v_sigma_bb,
        ] {
            assert!(field.is_nan(), "{} returned {field}", functional.name());
        }
        let error = super::super::kinetic::refuse(functional, "a test consumer")
            .expect_err("a meta-GGA must be refused");
        assert_eq!(error.code(), "UNSUPPORTED");
        let message = error.to_string();
        assert!(
            message.contains(functional.name()) && message.contains("a test consumer"),
            "{message}"
        );
        // No response kernel either, by name.
        let kernel = functional
            .linearize(&Density::restricted(0.3, 0.1), &Density::default())
            .expect_err("no kernel");
        assert!(kernel.to_string().contains(functional.name()));
    }
    assert!(super::super::kinetic::refuse(&Slater, "a test consumer").is_ok());
    assert!(!Slater.needs_kinetic());
}

/// The default kinetic entry of a functional that does not read `τ` is its
/// ordinary value, bit for bit, with zero `τ` derivatives.
#[test]
fn a_functional_of_the_density_alone_ignores_the_channel() {
    use super::super::b3lyp::B3lyp;
    use super::super::pbe::{Pbe, Pbe0};
    let functionals: [&dyn Functional; 4] = [&Slater, &Pbe, &Pbe0, &B3lyp];
    for functional in functionals {
        for point in sample().into_iter().step_by(17) {
            let plain = functional.evaluate(&point.density);
            let meta = functional.evaluate_kinetic(&point.density, &point.kinetic);
            assert_eq!(plain.e.to_bits(), meta.value.e.to_bits());
            assert_eq!(
                plain.v_rho_alpha.to_bits(),
                meta.value.v_rho_alpha.to_bits()
            );
            assert_eq!(plain.v_sigma_ab.to_bits(), meta.value.v_sigma_ab.to_bits());
            assert!(meta.v_tau_alpha == 0.0 && meta.v_tau_beta == 0.0);
        }
    }
}

/// Noise a quadrature can produce — a slightly negative spin channel, a
/// vanishing total, a `τ` below the von Weizsäcker value — never yields a
/// non-finite output.
#[test]
fn quadrature_noise_never_produces_a_non_finite_value() {
    let probes = [
        from_inputs([-1e-9, 1e-3, 1e-8, -1e-8, 1e-6, 1e-9, 1e-4]),
        from_inputs([1e-3, -1e-9, 1e-6, -1e-8, 1e-8, 1e-4, 1e-9]),
        from_inputs([-1e-14, -1e-14, 0.0, 0.0, 0.0, 0.0, 0.0]),
        from_inputs([0.2, 0.1, 0.5, 0.3, 0.4, 0.0, 0.0]),
        from_inputs([0.2, 0.1, 0.5, 0.3, 0.4, -1e-6, 1e-3]),
        from_inputs([1e-11, 1e-11, 1e-9, 1e-9, 1e-9, 1e-12, 1e-12]),
        from_inputs([3e-12, 0.0, 1e-30, 0.0, 0.0, 1e-20, 0.0]),
    ];
    let functionals: [&dyn Functional; 3] = [&ScanExchange, &ScanCorrelation, &Scan];
    for functional in functionals {
        for (index, probe) in probes.iter().enumerate() {
            let value = functional.evaluate_kinetic(&probe.density, &probe.kinetic);
            assert!(
                value.value.e.is_finite() && outputs(&value).iter().all(|v| v.is_finite()),
                "{} probe {index}: {value:?}",
                functional.name()
            );
        }
    }
}
