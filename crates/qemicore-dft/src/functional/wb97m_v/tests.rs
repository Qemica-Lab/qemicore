//! ωB97M-V's semilocal part against what the paper states about it.
//!
//! The functional is a fit, not a construction from exact conditions, so the
//! independent checks are of a different kind from SCAN's: the attenuation
//! function against the integral over the exchange hole it is the closed
//! form of (Eqs. 6, 7, 10 against Eq. 11); the uniform-gas limits the paper
//! states, and the one it does not have; the bounds its own selection
//! procedure imposed on the three power series (Section 5); and every
//! derivative against finite differences of the energy.

use super::super::composite;
use super::super::lda::{Pw92Correlation, Slater};
use super::*;

const PI: f64 = std::f64::consts::PI;

/// Gauss–Legendre nodes and weights on `[a, b]`.
fn gauss_legendre(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let k = k as f64;
                let p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / derivative;
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        out.push((0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * weight));
    }
    out
}

/// `erfc(x) = (2/√π) ∫_x^∞ e^{−t²} dt`, by quadrature of the definition.
fn erfc_by_quadrature(x: f64, nodes: &[(f64, f64)]) -> f64 {
    // `nodes` are on [0, 1]; the tail beyond x + 7 is below e^{−49}.
    let sum: f64 = nodes
        .iter()
        .map(|&(t, w)| {
            let y = x + 7.0 * t;
            7.0 * w * (-y * y).exp()
        })
        .sum();
    2.0 / PI.sqrt() * sum
}

/// The attenuation of LSDA exchange from the integral it is the closed form
/// of. Eqs. (6) and (7) give the exchange energy as an integral of
/// `|ρ^UEG(s)|²/s` over the interelectronic distance, with
/// `ρ^UEG ∝ j(k_F s)`, `j(y) = 3(sin y − y cos y)/y³`; Eq. (10) replaces `1/s`
/// by `erfc(ω s)/s`. In `y = k_F s`:
///
/// ```text
/// F_x(a) = ∫₀^∞ y erfc(a y) j(y)² dy / ∫₀^∞ y j(y)² dy,     ∫₀^∞ y j(y)² dy = 9/4.
/// ```
fn attenuation_by_quadrature(a: f64) -> f64 {
    let unit = gauss_legendre(40, 0.0, 1.0);
    let j = |y: f64| {
        if y < 0.05 {
            // 1 − y²/10 + y⁴/280 − y⁶/15120.
            let y2 = y * y;
            1.0 - y2 / 10.0 + y2 * y2 / 280.0 - y2 * y2 * y2 / 15120.0
        } else {
            3.0 * (y.sin() - y * y.cos()) / (y * y * y)
        }
    };
    // erfc(a y) is below 1e-17 beyond a y = 6.2.
    let upper = 6.2 / a;
    // Panels no wider than half a unit of y, and at least eight of them.
    let width = (upper / 8.0).min(0.5);
    let (mut total, mut lo) = (0.0, 0.0);
    while lo < upper {
        let step = width.min(upper - lo);
        for &(t, w) in &unit {
            let y = lo + step * t;
            total += step * w * y * erfc_by_quadrature(a * y, &unit) * j(y) * j(y);
        }
        lo += width;
    }
    total * 4.0 / 9.0
}

/// Eq. (11), and the series that replaces it at large `a`, both reproduce the
/// integral over the attenuated exchange hole.
#[test]
fn the_attenuation_is_the_integral_over_the_attenuated_exchange_hole() {
    let mut worst = 0.0_f64;
    for a in [0.04, 0.1, 0.3, 0.7, 0.99, 1.0, 1.01, 1.6, 3.0, 12.0, 150.0] {
        let want = attenuation_by_quadrature(a);
        let got = attenuation(a).0;
        worst = worst.max((got - want).abs() / want);
        assert!(
            (got - want).abs() < 2e-12 * want,
            "a = {a}: F_x = {got:.15e}, quadrature of the definition {want:.15e}"
        );
    }
    println!("worst relative |F_x − quadrature| = {worst:.1e}");
}

/// The closed form and the series are the same function where both are
/// accurate, in value and in slope, so the switch at `a = 1` is seamless.
#[test]
fn the_closed_form_and_the_series_agree_across_the_switch() {
    let mut a = 0.55;
    while a < 2.2 {
        let (closed, closed_slope) = attenuation_closed(a);
        let (series, series_slope) = attenuation_series(a);
        assert!(
            (closed - series).abs() < 2e-13 * series.abs(),
            "a = {a}: closed {closed:.16e}, series {series:.16e}"
        );
        assert!(
            (closed_slope - series_slope).abs() < 5e-13 * series_slope.abs(),
            "a = {a}: slopes {closed_slope:.16e}, {series_slope:.16e}"
        );
        a += 0.0371;
    }
    let below = attenuation(SERIES_FROM * (1.0 - 1e-15));
    let above = attenuation(SERIES_FROM);
    assert!((below.0 - above.0).abs() < 1e-14 && (below.1 - above.1).abs() < 1e-13);
}

/// `ω → 0` (or high density): `F_x → 1`, the unattenuated LSDA. Low density:
/// `F_x → 1/(9a²) − 1/(60a⁴)`, where the closed form has no figures left.
/// The derivative against a central difference throughout.
#[test]
fn the_attenuation_has_its_limits_and_its_derivative() {
    for a in [1e-8, 1e-5, 1e-3] {
        let (f, slope) = attenuation(a);
        // 1 − (4√π/3) a + 2a² − …
        let want = 1.0 - 4.0 * PI.sqrt() / 3.0 * a + 2.0 * a * a;
        assert!(
            (f - want).abs() < 2.0 * a * a * a * a + 1e-15,
            "a = {a}: {f}"
        );
        assert!(
            (slope + 4.0 * PI.sqrt() / 3.0 - 4.0 * a).abs() < 1e-6,
            "a = {a}: {slope}"
        );
    }
    for a in [30.0, 1e3, 1e6, 1e9] {
        let (f, slope) = attenuation(a);
        let a2 = a * a;
        let want = 1.0 / (9.0 * a2) - 1.0 / (60.0 * a2 * a2);
        assert!(
            (f - want).abs() < 3e-3 * want / a2 + 1e-15 * want,
            "a = {a}: {f:e} vs {want:e}"
        );
        assert!((slope + 2.0 * f / a).abs() < 1e-2 * f / a, "a = {a}");
        assert!(f > 0.0 && f.is_finite());
    }
    // Monotone decreasing from one to zero, and never outside [0, 1].
    let mut previous = 1.0;
    let mut a = 1e-3;
    while a < 1e4 {
        let (f, slope) = attenuation(a);
        assert!(
            f < previous && f > 0.0 && slope < 0.0,
            "a = {a}: F = {f}, F' = {slope}"
        );
        let h = 2e-3 * a;
        let f_at = |k: f64| attenuation(a + k * h).0;
        let numeric = (8.0 * (f_at(1.0) - f_at(-1.0)) - (f_at(2.0) - f_at(-2.0))) / (12.0 * h);
        assert!(
            (numeric - slope).abs() < 1e-8 * slope.abs(),
            "a = {a}: F' = {slope:e}, finite difference {numeric:e}"
        );
        previous = f;
        a *= 1.17;
    }
}

/// The bounds the paper's selection imposed on the three series (Section 5,
/// the first set of filters): `0 ≤ g_x ≤ 2.273` (negative exchange and the
/// local Lieb–Oxford bound), `−10 ≤ g_c,ss ≤ 10`, `−10 ≤ g_c,os ≤ 10`, over
/// the whole domain `w ∈ [−1, 1]`, `u ∈ [0, 1]`. And the one constraint it
/// enforced: `c_x,00 + c_x = 1`.
#[test]
fn the_series_obey_the_bounds_the_paper_filtered_on() {
    assert!((CX_00 + SHORT_RANGE_EXACT_EXCHANGE - 1.0).abs() < 1e-15);
    let (mut x_range, mut ss_range, mut os_range) = (
        (f64::MAX, f64::MIN),
        (f64::MAX, f64::MIN),
        (f64::MAX, f64::MIN),
    );
    for i in 0..=200 {
        for j in 0..=100 {
            let w = Dual::constant(-1.0 + 0.01 * f64::from(i));
            let u = Dual::constant(0.01 * f64::from(j));
            for (range, value) in [
                (&mut x_range, exchange_series(w, u).value),
                (&mut ss_range, same_spin_series(w, u).value),
                (&mut os_range, opposite_spin_series(w, u).value),
            ] {
                range.0 = range.0.min(value);
                range.1 = range.1.max(value);
            }
        }
    }
    println!(
        "g_x in [{:.3}, {:.3}]; g_css in [{:.3}, {:.3}]; g_cos in [{:.3}, {:.3}]",
        x_range.0, x_range.1, ss_range.0, ss_range.1, os_range.0, os_range.1
    );
    assert!(x_range.0 >= 0.0 && x_range.1 <= 2.273);
    assert!(ss_range.0 >= -10.0 && ss_range.1 <= 10.0);
    assert!(os_range.0 >= -10.0 && os_range.1 <= 10.0);
    // The extremes of the exchange series are at the corners.
    assert!((x_range.0 - (CX_00 - CX_10)).abs() < 1e-12);
    assert!((x_range.1 - (CX_00 + CX_10 + CX_01)).abs() < 1e-12);
}

/// `τ` of the uniform gas for one spin, in this crate's convention.
fn uniform_tau(rho: f64) -> f64 {
    0.3 * (6.0 * PI * PI).powf(2.0 / 3.0) * rho.powf(5.0 / 3.0)
}

/// A point with each spin at reduced gradient `s_σ = |∇ρ_σ|/ρ_σ^{4/3}` and
/// kinetic ratio `t_σ = τ_σ^UEG/τ_σ`.
fn point(rho: [f64; 2], s: [f64; 2], t: [f64; 2]) -> (Density, Kinetic) {
    let sigma = |k: usize| s[k] * s[k] * rho[k].powf(8.0 / 3.0);
    let tau = |k: usize| {
        if rho[k] > 0.0 {
            uniform_tau(rho[k]) / t[k]
        } else {
            0.0
        }
    };
    (
        Density {
            rho_alpha: rho[0],
            rho_beta: rho[1],
            sigma_aa: sigma(0),
            sigma_ab: 0.3 * (sigma(0) * sigma(1)).sqrt(),
            sigma_bb: sigma(1),
        },
        Kinetic {
            tau_alpha: tau(0),
            tau_beta: tau(1),
        },
    )
}

/// The uniform electron gas (`s = 0`, `t = 1`, so `w = u = 0`).
///
/// Exchange is `c_x,00 F_x(a)` times the LSDA, which with `c_x` of
/// short-range and all of long-range exact exchange is the exact uniform-gas
/// exchange: the one constraint the paper enforces. Opposite-spin correlation
/// is the PW92 opposite-spin energy (`c_cos,00 = 1`). Same-spin correlation is
/// `c_css,00 = 0.443` of PW92's, so the functional does **not** reproduce the
/// correlation energy of the uniform gas, and the test says by how much.
#[test]
fn the_uniform_gas_limits_are_the_ones_the_paper_states() {
    for total in [1e-5, 1e-3, 0.03, 0.4, 5.0, 80.0] {
        for zeta in [0.0_f64, 0.3, -0.75, 0.999] {
            let rho = [0.5 * total * (1.0 + zeta), 0.5 * total * (1.0 - zeta)];
            let (density, kinetic) = point(rho, [0.0, 0.0], [1.0, 1.0]);

            let exchange = short_range_exchange(&density, &kinetic).value.e;
            let mut want = 0.0;
            for &r in &rho {
                let one_spin = Density {
                    rho_alpha: r,
                    ..Density::default()
                };
                let a = OMEGA / (6.0 * PI * PI * r).cbrt();
                want += CX_00 * attenuation(a).0 * Slater.evaluate(&one_spin).e;
            }
            assert!(
                (exchange - want).abs() < 1e-13 * want.abs(),
                "n = {total}, ζ = {zeta}: e_x = {exchange:e}, 0.85 F_x e_x^LSDA = {want:e}"
            );

            let polarised = |r: f64| {
                Pw92Correlation
                    .evaluate(&Density {
                        rho_alpha: r,
                        ..Density::default()
                    })
                    .e
            };
            let pw92 = Pw92Correlation.evaluate(&density).e;
            let same_want = polarised(rho[0]) + polarised(rho[1]);
            let same = same_spin_correlation(&density, &kinetic).value.e;
            let opposite = opposite_spin_correlation(&density, &kinetic).value.e;
            assert!(
                (same - CSS_00 * same_want).abs() < 1e-12 * same_want.abs(),
                "n = {total}, ζ = {zeta}: same-spin {same:e} vs 0.443 × {same_want:e}"
            );
            assert!(
                (opposite - (pw92 - same_want)).abs() < 1e-11 * pw92.abs(),
                "n = {total}, ζ = {zeta}: opposite-spin {opposite:e} vs {:e}",
                pw92 - same_want
            );
            // Not the uniform gas's correlation energy: short by 0.557 of the
            // same-spin part.
            let defect = same + opposite - pw92;
            assert!((defect - (CSS_00 - 1.0) * same_want).abs() < 1e-11 * pw92.abs());
            assert!(defect > 0.0, "the same-spin part is under-weighted");
        }
    }
    // High density: a → 0, F_x → 1, and exchange is 0.85 of the unattenuated
    // LSDA; at low density it is attenuated away.
    let dense = point([4e8, 4e8], [0.0, 0.0], [1.0, 1.0]);
    let ratio = short_range_exchange(&dense.0, &dense.1).value.e / Slater.evaluate(&dense.0).e;
    assert!((ratio - CX_00).abs() < 5e-4, "{ratio}");
    let thin = point([1e-9, 1e-9], [0.0, 0.0], [1.0, 1.0]);
    let ratio = short_range_exchange(&thin.0, &thin.1).value.e / Slater.evaluate(&thin.0).e;
    assert!(ratio > 0.0 && ratio < 2e-5, "{ratio}");
}

/// A wide deterministic sample: densities over eight decades, every
/// polarisation, reduced gradients from zero to the tail, kinetic ratios from
/// the tail (`t → 0`) to beyond the uniform gas.
fn sample() -> Vec<(Density, Kinetic)> {
    let mut out = Vec::new();
    for &total in &[3e-7, 2e-5, 1e-3, 0.02, 0.3, 4.0, 60.0] {
        for &zeta in &[0.0, 0.2, -0.6, 0.97] {
            for &(sa, sb) in &[
                (0.0, 0.0),
                (0.4, 0.9),
                (3.0, 1.5),
                (12.0, 30.0),
                (150.0, 60.0),
            ] {
                for &(ta, tb) in &[(1.0, 1.0), (0.02, 0.3), (0.6, 0.9), (3.0, 1.4), (25.0, 8.0)] {
                    let rho = [0.5 * total * (1.0 + zeta), 0.5 * total * (1.0 - zeta)];
                    out.push(point(rho, [sa, sb], [ta, tb]));
                }
            }
        }
    }
    // Fully polarised, either way.
    for &r in &[1e-4, 0.05, 2.0] {
        out.push(point([r, 0.0], [1.1, 0.0], [0.7, 1.0]));
        out.push(point([0.0, r], [0.0, 2.3], [1.0, 0.4]));
    }
    out
}

type Part = fn(&Density, &Kinetic) -> MetaValue;

fn whole(density: &Density, kinetic: &Kinetic) -> MetaValue {
    Wb97mV.evaluate_kinetic(density, kinetic)
}

/// Every returned derivative of every part against a fourth-order central
/// difference of that part's energy, in all seven variables.
#[test]
fn derivatives_match_finite_differences() {
    let parts: [(&str, Part); 4] = [
        ("exchange", short_range_exchange),
        ("same-spin", same_spin_correlation),
        ("opposite-spin", opposite_spin_correlation),
        ("total", whole),
    ];
    let mut worst = 0.0_f64;
    for (density, kinetic) in sample() {
        for (label, part) in parts {
            let analytic = part(&density, &kinetic);
            let magnitude = short_range_exchange(&density, &kinetic).value.e.abs()
                + same_spin_correlation(&density, &kinetic).value.e.abs()
                + opposite_spin_correlation(&density, &kinetic).value.e.abs();
            let wanted = [
                analytic.value.v_rho_alpha,
                analytic.value.v_rho_beta,
                analytic.value.v_sigma_aa,
                analytic.value.v_sigma_ab,
                analytic.value.v_sigma_bb,
                analytic.v_tau_alpha,
                analytic.v_tau_beta,
            ];
            let current = [
                density.rho_alpha,
                density.rho_beta,
                density.sigma_aa,
                density.sigma_ab,
                density.sigma_bb,
                kinetic.tau_alpha,
                kinetic.tau_beta,
            ];
            for variable in 0..7 {
                // A spin channel that is empty, or a variable that is zero,
                // has no two-sided difference.
                let owner = [0, 1, 0, 2, 1, 0, 1][variable];
                let empty = (owner == 0 && density.rho_alpha == 0.0)
                    || (owner == 1 && density.rho_beta == 0.0)
                    || (owner == 2 && (density.rho_alpha == 0.0 || density.rho_beta == 0.0));
                if empty || current[variable] == 0.0 {
                    assert!(
                        wanted[variable].is_finite(),
                        "{label}: derivative {variable} is not finite at an empty variable"
                    );
                    continue;
                }
                let step = 2e-4 * current[variable].abs();
                let displaced = |factor: f64| {
                    let (mut d, mut k) = (density, kinetic);
                    let slot: &mut f64 = match variable {
                        0 => &mut d.rho_alpha,
                        1 => &mut d.rho_beta,
                        2 => &mut d.sigma_aa,
                        3 => &mut d.sigma_ab,
                        4 => &mut d.sigma_bb,
                        5 => &mut k.tau_alpha,
                        _ => &mut k.tau_beta,
                    };
                    *slot += factor * step;
                    part(&d, &k).value.e
                };
                let numeric = (8.0 * (displaced(1.0) - displaced(-1.0))
                    - (displaced(2.0) - displaced(-2.0)))
                    / (12.0 * step);
                let want = wanted[variable];
                // The floor is the rounding of the energy over the step. The
                // energy is a sum of three terms of either sign, each good to
                // a few parts in 10¹⁴, where PW92's logarithm
                // of a number near one is the least accurate thing in it.
                let floor = 2e-14 * magnitude / step;
                let defect = (numeric - want).abs();
                if want.abs() * current[variable].abs() > 1e-2 * magnitude {
                    worst = worst.max(defect / want.abs());
                }
                assert!(
                    defect < 2e-8 * want.abs() + floor + 1e-300,
                    "{label}: derivative {variable} is {want:.12e}, finite difference \
                     {numeric:.12e}, at ρ = ({:.3e}, {:.3e}), σ = ({:.3e}, {:.3e}), τ = ({:.3e}, \
                     {:.3e})",
                    density.rho_alpha,
                    density.rho_beta,
                    density.sigma_aa,
                    density.sigma_bb,
                    kinetic.tau_alpha,
                    kinetic.tau_beta
                );
            }
            // The functional reads no cross gradient invariant.
            assert_eq!(analytic.value.v_sigma_ab.to_bits(), 0.0_f64.to_bits());
        }
    }
    println!("worst relative defect among the derivatives of ordinary size: {worst:.1e}");
}

/// Exchange obeys the spin-scaling relation by construction: each spin's
/// energy depends on that spin alone and is half the exchange of the
/// unpolarised density built from it. Same-spin correlation is likewise a sum
/// over spins. Exchanging the spins exchanges every derivative.
#[test]
fn the_spin_relations_hold() {
    for (density, kinetic) in sample() {
        if density.rho_alpha == 0.0 || density.rho_beta == 0.0 {
            continue;
        }
        let alpha_only = (
            Density {
                rho_beta: 0.0,
                sigma_ab: 0.0,
                sigma_bb: 0.0,
                ..density
            },
            Kinetic {
                tau_beta: 0.0,
                ..kinetic
            },
        );
        let doubled = (
            Density {
                rho_beta: density.rho_alpha,
                sigma_bb: density.sigma_aa,
                sigma_ab: density.sigma_aa,
                ..density
            },
            Kinetic {
                tau_beta: kinetic.tau_alpha,
                ..kinetic
            },
        );
        for part in [short_range_exchange as Part, same_spin_correlation] {
            let one = part(&alpha_only.0, &alpha_only.1);
            let two = part(&doubled.0, &doubled.1);
            assert!((one.value.e - 0.5 * two.value.e).abs() <= 1e-15 * two.value.e.abs());
            assert_eq!(
                two.value.v_rho_alpha.to_bits(),
                two.value.v_rho_beta.to_bits()
            );
            assert_eq!(
                one.value.v_rho_alpha.to_bits(),
                two.value.v_rho_alpha.to_bits()
            );
            assert_eq!(one.v_tau_alpha.to_bits(), two.v_tau_alpha.to_bits());
        }
        // A fully polarised density has no opposite-spin correlation.
        let polarised = opposite_spin_correlation(&alpha_only.0, &alpha_only.1);
        assert_eq!(polarised.value.e.to_bits(), 0.0_f64.to_bits());

        let swapped = (
            Density {
                rho_alpha: density.rho_beta,
                rho_beta: density.rho_alpha,
                sigma_aa: density.sigma_bb,
                sigma_bb: density.sigma_aa,
                ..density
            },
            Kinetic {
                tau_alpha: kinetic.tau_beta,
                tau_beta: kinetic.tau_alpha,
            },
        );
        let (a, b) = (whole(&density, &kinetic), whole(&swapped.0, &swapped.1));
        let close = |x: f64, y: f64| (x - y).abs() <= 2e-12 * x.abs().max(y.abs()) + 1e-300;
        assert!(
            close(a.value.e, b.value.e),
            "{:e} vs {:e}",
            a.value.e,
            b.value.e
        );
        assert!(close(a.value.v_rho_alpha, b.value.v_rho_beta));
        assert!(close(a.value.v_sigma_aa, b.value.v_sigma_bb));
        assert!(close(a.v_tau_alpha, b.v_tau_beta));
    }
    // A closed shell has equal spin potentials, bit for bit.
    let (density, kinetic) = (Density::restricted(0.37, 0.11), Kinetic::restricted(0.21));
    let value = whole(&density, &kinetic);
    assert_eq!(
        value.value.v_rho_alpha.to_bits(),
        value.value.v_rho_beta.to_bits()
    );
    assert_eq!(
        value.value.v_sigma_aa.to_bits(),
        value.value.v_sigma_bb.to_bits()
    );
    assert_eq!(value.v_tau_alpha.to_bits(), value.v_tau_beta.to_bits());
}

/// The exact hydrogen density, integrated radially: `ρ_α = e^{−2r}/π`,
/// `σ_αα = 4ρ_α²`, `τ_α = ρ_α/2`.
///
/// There is no self-correlation correction in Eq. (21): the same-spin
/// correlation energy of a one-electron density is not zero, and no
/// opposite-spin term exists. The semilocal exchange is 0.85 of an
/// attenuated, gradient-corrected LSDA and is nowhere near the exact
/// `−5/16`; the rest is the exact exchange this file does not evaluate.
#[test]
fn the_hydrogen_atom_keeps_its_same_spin_correlation() {
    let mut nodes = Vec::new();
    for (lo, hi) in [
        (0.0, 0.3),
        (0.3, 1.0),
        (1.0, 3.0),
        (3.0, 7.0),
        (7.0, 14.0),
        (14.0, 24.0),
    ] {
        nodes.extend(gauss_legendre(48, lo, hi));
    }
    let (mut exchange, mut same, mut opposite, mut electrons) = (0.0, 0.0, 0.0, 0.0);
    for &(r, w) in &nodes {
        let rho = (-2.0 * r).exp() / PI;
        let density = Density {
            rho_alpha: rho,
            sigma_aa: 4.0 * rho * rho,
            ..Density::default()
        };
        let kinetic = Kinetic {
            tau_alpha: 0.5 * rho,
            tau_beta: 0.0,
        };
        let shell = w * 4.0 * PI * r * r;
        electrons += shell * rho;
        exchange += shell * short_range_exchange(&density, &kinetic).value.e;
        same += shell * same_spin_correlation(&density, &kinetic).value.e;
        opposite += shell * opposite_spin_correlation(&density, &kinetic).value.e;
    }
    println!(
        "H (exact density): E_x,sr^mGGA = {exchange:.6}, E_c,ss = {same:.6}, E_c,os = {opposite:.6}"
    );
    assert!((electrons - 1.0).abs() < 1e-10);
    assert_eq!(opposite.to_bits(), 0.0_f64.to_bits());
    assert!(same.abs() > 1e-4, "same-spin correlation of H is {same:e}");
    assert!(exchange < -0.1 && exchange > -0.3125);
}

/// What the functional declares, and what it answers when asked the wrong
/// question.
#[test]
fn the_functional_declares_its_other_terms_and_refuses_to_be_a_global_hybrid() {
    let functional = Wb97mV;
    assert_eq!(functional.name(), "wB97M-V");
    assert!(functional.needs_gradient() && functional.needs_kinetic());
    assert!(functional.exact_exchange().is_nan());
    let split = functional.range_separation().expect("range separation");
    // Section 5 and Table 3: ω = 0.3, c_x = 0.15, and Eq. (4)'s unit
    // coefficient on the long-range exact exchange.
    assert!((split.omega - 0.3).abs() < 1e-16);
    assert!((split.short_range - 0.15).abs() < 1e-16);
    assert!((split.long_range - 1.0).abs() < 1e-16);
    let nonlocal = functional.nonlocal_correlation().expect("nonlocal");
    assert!((nonlocal.b - 6.0).abs() < 1e-16 && (nonlocal.c - 0.01).abs() < 1e-16);
    assert_eq!(
        functional.minimum_grid(),
        Some(GridFloor {
            radial: MINIMUM_RADIAL,
            angular_degree: MINIMUM_ANGULAR_DEGREE
        })
    );
    // Without τ there is no value.
    let value = functional.evaluate(&Density::restricted(0.3, 0.1));
    assert!(value.e.is_nan() && value.v_rho_alpha.is_nan() && value.v_sigma_bb.is_nan());
    // No response kernel.
    assert!(
        functional
            .linearize(
                &Density::restricted(0.3, 0.1),
                &Density::restricted(0.01, 0.0)
            )
            .is_err()
    );

    assert!(composite::is_composite(&functional));
    let refusal = composite::refuse(&functional, "a test consumer").expect_err("refused");
    let text = refusal.to_string();
    assert!(
        text.contains("wB97M-V") && text.contains("a test consumer"),
        "{text}"
    );
    // Every functional that existed before the declarations is not composite.
    assert!(!composite::is_composite(&Slater));
    assert!(composite::refuse(&super::super::scan::Scan, "a test consumer").is_ok());
    assert!(composite::refuse(&super::super::pbe::Pbe0, "a test consumer").is_ok());
    assert!(super::super::b3lyp::B3lyp.range_separation().is_none());
    assert!(super::super::b3lyp::B3lyp.nonlocal_correlation().is_none());
}

/// A slightly negative spin channel, a negative gradient invariant and a
/// vanishing `τ` never produce a non-finite value.
#[test]
fn noise_in_the_inputs_never_produces_a_non_finite_value() {
    let probes = [
        (
            Density {
                rho_alpha: -1e-9,
                rho_beta: 1e-3,
                sigma_aa: 1e-8,
                sigma_ab: -1e-8,
                sigma_bb: 1e-6,
            },
            Kinetic {
                tau_alpha: 1e-12,
                tau_beta: 1e-4,
            },
        ),
        (
            Density {
                rho_alpha: 1e-3,
                rho_beta: 2e-3,
                sigma_aa: -1e-20,
                sigma_ab: 0.0,
                sigma_bb: 1e-6,
            },
            Kinetic {
                tau_alpha: 0.0,
                tau_beta: 0.0,
            },
        ),
        (
            Density {
                rho_alpha: 0.2,
                rho_beta: 0.1,
                sigma_aa: 0.0,
                sigma_ab: 0.0,
                sigma_bb: 0.0,
            },
            Kinetic {
                tau_alpha: 0.0,
                tau_beta: 0.3,
            },
        ),
        (
            Density {
                rho_alpha: -1e-14,
                rho_beta: -1e-14,
                ..Density::default()
            },
            Kinetic::default(),
        ),
    ];
    for (index, (density, kinetic)) in probes.iter().enumerate() {
        let value = whole(density, kinetic);
        for (label, x) in [
            ("e", value.value.e),
            ("v_rho_alpha", value.value.v_rho_alpha),
            ("v_rho_beta", value.value.v_rho_beta),
            ("v_sigma_aa", value.value.v_sigma_aa),
            ("v_sigma_bb", value.value.v_sigma_bb),
            ("v_tau_alpha", value.v_tau_alpha),
            ("v_tau_beta", value.v_tau_beta),
        ] {
            assert!(x.is_finite(), "probe {index}: {label} is {x}");
        }
    }
}
