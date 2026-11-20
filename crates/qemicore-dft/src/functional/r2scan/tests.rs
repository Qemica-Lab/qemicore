//! r²SCAN against what it must reduce to, and against itself.
//!
//! The pointwise comparison with libxc lives in `tests/libxc_points.rs`. What
//! is here shares no code with another implementation of r²SCAN: the limits
//! in which it is SCAN or the LSDA, the constants the paper derives, its
//! restored gradient expansion, the consistency of every derivative with the
//! energy, and — the reason the functional exists — that nothing in it is
//! stiff or singular where the density is small and the gradient large.

use super::super::lda::{Pw92Correlation, Slater, pw92_energy};
use super::super::scan::tests::{
    LABELS, Point, STEPS, from_inputs, outputs, polarised, unpolarised, worst_derivative_error,
};
use super::super::scan::{ScanCorrelation, ScanExchange};
use super::*;

fn value(functional: &dyn Functional, point: &Point) -> MetaValue {
    functional.evaluate_kinetic(&point.density, &point.kinetic)
}

fn exchange_enhancement(s: f64, alpha: f64) -> f64 {
    let n = 0.7;
    value(&R2scanExchange, &unpolarised(n, s, alpha)).value.e / (-DIRAC * n.powf(4.0 / 3.0))
}

/// The interpolation function as a plain number.
fn f(alpha: f64, c: &[f64; 8], c1: f64, c2: f64, d: f64) -> f64 {
    switching(Dual::constant(alpha), c, c1, c2, d).value
}

/// The derived constants are the values the paper prints, and the two
/// interpolation polynomials have the properties the construction needs.
#[test]
fn the_derived_constants_reproduce_the_published_values() {
    // Eq. (S12) and the text after Eq. (S27), six figures each.
    assert!((c2() - (-0.162_742)).abs() < 5e-7, "C_2 = {}", c2());
    assert!(
        (delta_fc2() - (-0.711_402)).abs() < 5e-7,
        "Δf_c2 = {}",
        delta_fc2()
    );
    assert!((c_eta() - (20.0 / 27.0 + 0.001 * 5.0 / 3.0)).abs() < 1e-16);

    for (label, c, c1, c2, d) in [("x", &CX, C1X, C2X, DX), ("c", &CC, C1C, C2C, DC)] {
        // f(0) = 1 with slope −c_1: the polynomial continues SCAN's
        // exponential through zero in value and slope.
        assert!((f(0.0, c, c1, c2, d) - 1.0).abs() < 1e-16);
        assert!((c[1] + c1).abs() < 1e-16);
        let below = f(-1e-7, c, c1, c2, d);
        let above = f(1e-7, c, c1, c2, d);
        assert!(((above - below) / 2e-7 + c1).abs() < 1e-6);
        // f(1) = 0, to the twelve decimals the coefficients are printed to.
        let at_one = f(1.0, c, c1, c2, d);
        println!("f_{label}(1) = {at_one:.3e}");
        assert!(at_one.abs() < 5e-12, "f_{label}(1) = {at_one:e}");
        // At 2.5 the polynomial meets SCAN's extrapolation.
        let inside = f(POLYNOMIAL_EDGE, c, c1, c2, d);
        let outside = f(POLYNOMIAL_EDGE * (1.0 + 1e-15), c, c1, c2, d);
        println!(
            "f_{label}(2.5): polynomial {inside:.12}, extrapolation {outside:.12}, step {:.2e}",
            outside - inside
        );
        assert!((outside - inside).abs() < 5e-10);
    }
}

/// The dual-arithmetic PW92 written here is the crate's PW92, with its `r_s`
/// slope, and the slope's own derivatives are right.
#[test]
fn the_local_correlation_is_the_shared_pw92() {
    let mut worst = 0.0_f64;
    for rs in [0.01_f64, 0.3, 1.0, 4.0, 30.0, 800.0] {
        for zeta in [-0.95_f64, -0.2, 0.0, 0.5, 1.0] {
            let (want, want_slope, _) = pw92_energy(rs, zeta);
            let at = |r: f64| {
                pw92_with_slope(
                    Dual::variable(r, 0),
                    Dual::constant(1.0 + zeta),
                    Dual::constant(1.0 - zeta),
                )
            };
            let (energy, slope) = at(rs);
            worst = worst
                .max(((energy.value - want) / want).abs())
                .max(((slope.value - want_slope) / want_slope).abs());
            // dε/dr_s carried by the energy's dual is the slope returned.
            assert!(((energy.partials[0] - slope.value) / slope.value).abs() < 1e-13);
            // And the slope's own derivative is the second derivative.
            let h = 1e-4 * rs;
            let numeric = (8.0 * (at(rs + h).1.value - at(rs - h).1.value)
                - (at(rs + 2.0 * h).1.value - at(rs - 2.0 * h).1.value))
                / (12.0 * h);
            assert!(
                ((slope.partials[0] - numeric) / numeric).abs() < 1e-6,
                "d²ε/dr_s² at r_s = {rs}, ζ = {zeta}: {} against {numeric}",
                slope.partials[0]
            );
        }
    }
    println!("PW92 in dual arithmetic against the shared routine: {worst:.2e}");
    assert!(worst < 1e-14);
}

/// At zero gradient and `α = 1` r²SCAN is the LSDA: Slater exchange and PW92
/// correlation. The agreement is `f(1)`, not rounding, because the fitted
/// polynomial vanishes at one only to the digits it is printed with.
#[test]
fn the_uniform_electron_gas_is_the_lsda() {
    let mut worst = 0.0_f64;
    for n in [1e-3_f64, 0.05, 0.4, 3.0, 60.0] {
        for zeta in [0.0_f64, 0.3, 0.7, 0.95, 1.0] {
            let point = polarised(n, zeta, 0.0, 1.0, 1.0);
            let exchange = value(&R2scanExchange, &point).value.e;
            let slater = Slater.evaluate(&point.density).e;
            worst = worst.max(((exchange - slater) / slater).abs());

            // Correlation reads α of the total density; `polarised` sets it
            // per spin, which is the same thing at zero gradient only when
            // each spin's τ is its own uniform-gas value — as here.
            let correlation = value(&R2scanCorrelation, &point).value.e;
            let pw92 = Pw92Correlation.evaluate(&point.density).e;
            worst = worst.max(((correlation - pw92) / pw92).abs());
        }
    }
    println!("uniform gas: worst relative difference from the LSDA {worst:.2e}");
    assert!(worst < 1e-11);
}

/// Where one orbital carries the density (`α = 0`) r²SCAN is SCAN: the same
/// `h_x^0 g_x(p)` and the same `ε_c^0`. That carries SCAN's one-electron
/// norms over — the hydrogen atom's exchange energy and the absence of
/// one-electron correlation — without integrating anything again.
#[test]
fn the_single_orbital_limit_is_scans() {
    let mut worst = 0.0_f64;
    for n in [1e-5_f64, 1e-2, 0.3, 5.0] {
        for s in [0.05_f64, 0.4, 1.0, 3.0, 20.0] {
            for zeta in [0.0_f64, 0.5, 1.0] {
                let point = polarised(n, zeta, s, 0.0, 1.0);
                let ours = value(&R2scanExchange, &point).value.e;
                let scan = value(&ScanExchange, &point).value.e;
                worst = worst.max(((ours - scan) / scan).abs());
            }
            // Correlation's α is that of the total density, which vanishes
            // with each spin's only for an unpolarised or a fully polarised
            // point.
            for (zeta, one_electron) in [(0.0_f64, false), (1.0, true)] {
                let point = polarised(n, zeta, s, 0.0, 1.0);
                let ours = value(&R2scanCorrelation, &point).value.e;
                let scan = value(&ScanCorrelation, &point).value.e;
                if one_electron {
                    // A one-electron density has no correlation energy.
                    assert!(ours.abs() < 1e-15 * n, "E_c = {ours:e} at n = {n}, s = {s}");
                } else {
                    worst = worst.max(((ours - scan) / scan).abs());
                }
            }
        }
    }
    println!("α = 0: worst relative difference from SCAN {worst:.2e}");
    assert!(worst < 1e-13);
}

/// `F_x ≤ 1.174` everywhere, the tight bound, and correlation is never
/// positive.
#[test]
fn the_bounds_hold() {
    let mut largest = 0.0_f64;
    for s in [0.0_f64, 0.01, 0.1, 0.3, 0.6, 1.0, 2.0, 5.0, 20.0, 200.0] {
        for alpha in [0.0_f64, 0.01, 0.3, 0.9, 1.0, 1.1, 2.4, 2.6, 8.0, 100.0] {
            let enhancement = exchange_enhancement(s, alpha);
            assert!(enhancement > 0.0, "F_x({s}, {alpha}) = {enhancement}");
            largest = largest.max(enhancement);
        }
    }
    println!("largest F_x {largest:.6}");
    assert!(largest <= H0X + 1e-12);

    for n in [1e-8_f64, 1e-4, 1e-2, 0.3, 3.0, 50.0] {
        for zeta in [0.0_f64, 0.4, 0.9, 1.0] {
            for s in [0.0_f64, 0.2, 1.0, 4.0, 40.0] {
                for alpha in [0.0_f64, 0.5, 1.0, 2.0, 2.6, 30.0] {
                    let point = polarised(n, zeta, s, alpha, 1.0);
                    let energy = value(&R2scanCorrelation, &point).value.e;
                    assert!(
                        energy <= 1e-18,
                        "E_c = {energy:e} at n = {n}, ζ = {zeta}, s = {s}, α = {alpha}"
                    );
                }
            }
        }
    }
}

/// The second-order gradient expansion of exchange that the polynomial
/// switch would break is restored.
///
/// At fixed `α = 1`, `ᾱ = 1/(1 + (5/3)η p)` falls below one as `p` grows, so
/// `f_x(ᾱ) ≈ −Δf_x (5η/3) p` with `Δf_x = Σ i c_xi`, and with
/// `x(p) ≈ (C_η C_2 + μ) p` and `C_2 = Δf_x (h_x^0 − 1)` the enhancement is
/// `1 + [μ + (20/27) C_2] p` to first order in `p`: the `η` terms cancel
/// between the indicator and `C_η`, which is what `C_η = 20/27 + 5η/3` is
/// for. The `(20/27) C_2` that remains is cancelled, for a slowly varying
/// density, by `α`'s own departure from one: `α ≈ 1 − (40/27)p + (20/9)q`,
/// and under the integral the reduced Laplacian `q` is `p/3`, so
/// `α ≈ 1 − (20/27)p` and what is left is `μ = 10/81`. Worked out by hand,
/// sharing nothing with the dual arithmetic.
#[test]
fn the_exchange_gradient_expansion_is_restored() {
    let want = MU_AK + 20.0 / 27.0 * c2();
    for s in [1e-2_f64, 3e-3, 1e-3] {
        let p = s * s;
        let slope = (exchange_enhancement(s, 1.0) - 1.0) / p;
        println!("s = {s:e}: (F_x − 1)/p = {slope:.8}, expansion {want:.8}");
        // g_x differs from one by exp(−a_1/√s), nothing at these s; the next
        // order is O(p).
        assert!((slope - want).abs() < 40.0 * p + 1e-6, "s = {s}: {slope}");
    }

    // And along the slowly varying path itself, α = 1 − (20/27) p (the
    // Laplacian term integrated by parts), the slope is μ_AK.
    for s in [1e-2_f64, 3e-3] {
        let p = s * s;
        let slope = (exchange_enhancement(s, 1.0 - 20.0 / 27.0 * p) - 1.0) / p;
        println!("s = {s:e}: along the expansion path (F_x − 1)/p = {slope:.8}");
        assert!((slope - MU_AK).abs() < 40.0 * p + 1e-6, "s = {s}: {slope}");
    }
}

/// A spread of points: densities over ten decades, every polarisation
/// including full, gradients from uniform to far in the tail, and `α` from
/// the single-orbital limit across both edges of the polynomial.
fn sample() -> Vec<Point> {
    let mut out = Vec::new();
    for n in [1e-8_f64, 1e-4, 1e-2, 0.3, 3.0, 50.0] {
        for zeta in [0.0_f64, 0.3, 0.9, 1.0] {
            for s in [0.0_f64, 0.1, 0.5, 1.5, 5.0, 30.0] {
                for alpha in [0.0_f64, 0.05, 0.4, 0.8, 1.0, 1.3, 2.4, 2.7, 12.0] {
                    for cosine in [1.0_f64, 0.6] {
                        out.push(polarised(n, zeta, s, alpha, cosine));
                    }
                }
            }
        }
    }
    out
}

/// Every returned derivative is the derivative of the returned energy, for
/// each piece and for the sums, at every point of the sample — the tail
/// corners included.
///
/// Exchange and correlation are held to `1e-7` apart, at every point. Their
/// sums — which add nothing but a scaled addition — are checked on every
/// fifth point and held to `1e-5`: at `n = 1e-8` the two pieces' derivatives
/// with respect to the minority density nearly cancel, and the difference
/// quotient of the sum (`8.7e-7` for r²SCAN and `4.3e-6` for r²SCAN0 on the
/// whole sample) is rounding in the differenced energy, not a derivative
/// that either piece gets wrong.
#[test]
fn derivatives_match_finite_differences() {
    let functionals: [(&dyn Functional, f64, usize); 4] = [
        (&R2scanExchange, 1e-7, 1),
        (&R2scanCorrelation, 1e-7, 1),
        (&R2scan, 1e-5, 5),
        (&R2scan0, 1e-5, 5),
    ];
    for (functional, tolerance, stride) in functionals {
        let mut worst = (0.0, 0, None);
        for point in sample().into_iter().step_by(stride) {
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
            worst.0 < tolerance,
            "{}: {} disagrees by {:.2e} at {:?}",
            functional.name(),
            LABELS[worst.1],
            worst.0,
            worst.2
        );
    }
}

/// The regularisation does what it is for: `∂e/∂τ` is a slowly changing
/// function of `α` through one, where SCAN's swings.
///
/// Measured on a sweep of `α` from 0.5 to 1.5 at `n = 0.3`, `s = 0.5`: the
/// largest change of `∂e_x/∂τ` between neighbouring points a hundredth
/// apart, relative to its largest magnitude on the sweep, is `8.0e-3` for
/// r²SCAN and `7.0e-2` for SCAN, and the smallest `|∂e_x/∂τ|` on the sweep
/// is `0.46` of the largest for r²SCAN and `0.013` for SCAN.
#[test]
fn the_tau_derivative_is_smooth_through_one() {
    let sweep = |functional: &dyn Functional| {
        let values: Vec<f64> = (0..=100)
            .map(|k| {
                let alpha = 0.5 + 0.01 * f64::from(k);
                value(functional, &unpolarised(0.3, 0.5, alpha)).v_tau_alpha
            })
            .collect();
        let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let jump = values
            .windows(2)
            .fold(0.0_f64, |m, w| m.max((w[1] - w[0]).abs()));
        let smallest = values.iter().fold(f64::INFINITY, |m, v| m.min(v.abs()));
        (jump / scale, smallest / scale)
    };
    let (ours, our_smallest) = sweep(&R2scanExchange);
    let (scan, scan_smallest) = sweep(&ScanExchange);
    println!(
        "largest step of ∂e_x/∂τ over Δα = 0.01: r2SCAN {ours:.3e}, SCAN {scan:.3e}; \
         smallest |∂e_x/∂τ| on the sweep: r2SCAN {our_smallest:.3e}, SCAN {scan_smallest:.3e}"
    );
    // r²SCAN's potential neither swings nor all but switches off across
    // α = 1; SCAN's does both.
    assert!(our_smallest > 0.3, "{our_smallest}");
    assert!(scan_smallest < 0.05, "{scan_smallest}");
    assert!(ours < 0.02 && ours < scan / 5.0, "{ours} against {scan}");
}

/// The energy and every derivative are continuous across the two edges of
/// the polynomial, to the digits of the fitted coefficients.
#[test]
fn the_edges_of_the_polynomial_are_continuous() {
    let functionals: [&dyn Functional; 2] = [&R2scanExchange, &R2scanCorrelation];
    for functional in functionals {
        for (n, s) in [(0.3_f64, 0.5_f64), (1e-4, 3.0), (4.0, 0.0)] {
            // ᾱ = α/(1 + (5/3)η p) for an unpolarised point.
            let stretch = 1.0 + 5.0 / 3.0 * ETA * s * s;
            let at = |alpha_bar: f64| value(functional, &unpolarised(n, s, alpha_bar * stretch));
            let below = at(POLYNOMIAL_EDGE - 1e-9);
            let above = at(POLYNOMIAL_EDGE + 1e-9);
            let scale = below.value.e.abs();
            let energy = (above.value.e - below.value.e).abs() / scale;
            let potential = outputs(&above)
                .iter()
                .zip(outputs(&below))
                .map(|(a, b)| (a - b).abs() / b.abs().max(1e-6 * scale))
                .fold(0.0_f64, f64::max);
            println!(
                "{} at n = {n}, s = {s}: across ᾱ = 2.5 the energy steps by {energy:.2e} of \
                 itself and the worst derivative by {potential:.2e}",
                functional.name()
            );
            assert!(energy < 1e-8, "{}: {energy:e}", functional.name());
            assert!(potential < 1e-6, "{}: {potential:e}", functional.name());
        }
    }
}

/// The hybrids are their stated fraction of r²SCAN exchange plus all of
/// r²SCAN correlation, declare that fraction of exact exchange, and r²SCAN is
/// the sum of its parts.
#[test]
fn the_family_is_built_from_its_two_parts() {
    let family: [(&dyn Functional, &str, f64); 4] = [
        (&R2scan, "r2SCAN", 0.0),
        (&R2scanh, "r2SCANh", 0.10),
        (&R2scan0, "r2SCAN0", 0.25),
        (&R2scan50, "r2SCAN50", 0.50),
    ];
    for (functional, name, exact) in family {
        assert_eq!(functional.name(), name);
        assert_eq!(functional.exact_exchange().to_bits(), exact.to_bits());
        assert!(functional.range_separation().is_none());
        assert!(functional.nonlocal_correlation().is_none());
        for point in sample().into_iter().step_by(23) {
            let whole = value(functional, &point);
            let x = value(&R2scanExchange, &point);
            let c = value(&R2scanCorrelation, &point);
            let keep = 1.0 - exact;
            let close = |got: f64, want: f64| (got - want).abs() <= 1e-15 * want.abs();
            assert!(close(whole.value.e, keep * x.value.e + c.value.e));
            assert!(close(
                whole.value.v_rho_alpha,
                keep * x.value.v_rho_alpha + c.value.v_rho_alpha
            ));
            assert!(close(
                whole.value.v_sigma_bb,
                keep * x.value.v_sigma_bb + c.value.v_sigma_bb
            ));
            assert!(close(whole.v_tau_beta, keep * x.v_tau_beta + c.v_tau_beta));
        }
    }
    assert!(R2scanExchange.exact_exchange() == 0.0 && R2scanCorrelation.exact_exchange() == 0.0);
}

/// Without `τ` there is no value, and there is no response kernel: both by
/// name, for every member of the family.
#[test]
fn asking_without_the_kinetic_energy_density_gives_no_number() {
    let functionals: [&dyn Functional; 6] = [
        &R2scanExchange,
        &R2scanCorrelation,
        &R2scan,
        &R2scanh,
        &R2scan0,
        &R2scan50,
    ];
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
        let kernel = functional
            .linearize(&Density::restricted(0.3, 0.1), &Density::default())
            .expect_err("no kernel");
        assert_eq!(kernel.code(), "UNSUPPORTED");
        assert!(kernel.to_string().contains(functional.name()));
    }
}

/// The known hazard of this family is the density tail: a small density with
/// a large gradient, a `τ` at or below its von Weizsäcker bound, a spin
/// channel that quadrature noise has made empty or negative. Nothing there is
/// non-finite, and nothing is large: the energy density stays within the
/// Lieb–Oxford-like envelope `|e_xc| ≤ 2.3 |e_x^{LDA}|` (`1.96` at worst) and
/// the logarithmic derivatives `x ∂e/∂x` stay bounded (`32 |e_x^{LDA}|` at
/// worst). They are not of order one because `τ ∂ᾱ/∂τ` and `σ ∂ᾱ/∂σ` each
/// grow like `τ_W/(τ_unif + η τ_W)` at a large gradient and cancel in `ᾱ`;
/// the regularisation caps that ratio at `1/η`, where SCAN's
/// `τ_W/τ_unif = (5/3)s²` has no cap, and the same sweep of SCAN is printed
/// beside this one.
#[test]
fn the_density_tail_is_finite_and_tame() {
    let noise = [
        from_inputs([-1e-9, 1e-3, 1e-8, -1e-8, 1e-6, 1e-9, 1e-4]),
        from_inputs([1e-3, -1e-9, 1e-6, -1e-8, 1e-8, 1e-4, 1e-9]),
        from_inputs([-1e-14, -1e-14, 0.0, 0.0, 0.0, 0.0, 0.0]),
        from_inputs([0.2, 0.1, 0.5, 0.3, 0.4, 0.0, 0.0]),
        from_inputs([0.2, 0.1, 0.5, 0.3, 0.4, -1e-6, 1e-3]),
        from_inputs([1e-11, 1e-11, 1e-9, 1e-9, 1e-9, 1e-12, 1e-12]),
        from_inputs([3e-12, 0.0, 1e-30, 0.0, 0.0, 1e-20, 0.0]),
        // A gradient far beyond anything a density can have, and none at all
        // with no τ either.
        from_inputs([1e-10, 1e-10, 1e-4, 1e-4, 1e-4, 0.0, 0.0]),
        from_inputs([2e-12, 2e-12, 1e10, 1e10, 1e10, 1e-30, 1e-30]),
        from_inputs([1e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 0.0]),
        // A negative gradient invariant, which only noise produces.
        from_inputs([1e-5, 1e-5, -1e-20, 1e-20, -1e-20, 1e-9, 1e-9]),
    ];
    let functionals: [&dyn Functional; 4] =
        [&R2scanExchange, &R2scanCorrelation, &R2scan, &R2scan50];
    for functional in functionals {
        for (index, probe) in noise.iter().enumerate() {
            let value = value(functional, probe);
            assert!(
                value.value.e.is_finite() && outputs(&value).iter().all(|v| v.is_finite()),
                "{} probe {index}: {value:?}",
                functional.name()
            );
        }
    }

    // A sweep of the physical tail: n down to the cutoff, s up to 10⁴, α from
    // the bound to far above it, every polarisation.
    let mut worst_energy = 0.0_f64;
    let mut worst_derivative = 0.0_f64;
    let mut worst_scan = 0.0_f64;
    for exponent in 0..=11 {
        let n = 10.0_f64.powi(-exponent);
        for zeta in [0.0_f64, 0.5, 0.999, 1.0] {
            for s in [0.0_f64, 1.0, 10.0, 100.0, 1e3, 1e4] {
                for alpha in [0.0_f64, 1e-6, 0.5, 1.0, 2.5, 50.0, 1e4] {
                    let point = polarised(n, zeta, s, alpha, 1.0);
                    let lda = Slater.evaluate(&point.density).e.abs();
                    let result = value(&R2scan, &point);
                    assert!(
                        result.value.e.is_finite()
                            && outputs(&result).iter().all(|v| v.is_finite()),
                        "n = {n:e}, ζ = {zeta}, s = {s:e}, α = {alpha:e}: {result:?}"
                    );
                    worst_energy = worst_energy.max(result.value.e.abs() / lda);
                    let x = [
                        point.density.rho_alpha,
                        point.density.rho_beta,
                        point.density.sigma_aa,
                        point.density.sigma_ab,
                        point.density.sigma_bb,
                        point.kinetic.tau_alpha,
                        point.kinetic.tau_beta,
                    ];
                    for (variable, derivative) in x.iter().zip(outputs(&result)) {
                        worst_derivative =
                            worst_derivative.max((variable * derivative).abs() / lda);
                    }
                    let scan = value(&super::super::scan::Scan, &point);
                    for (variable, derivative) in x.iter().zip(outputs(&scan)) {
                        let size = (variable * derivative).abs() / lda;
                        if size.is_finite() {
                            worst_scan = worst_scan.max(size);
                        }
                    }
                }
            }
        }
    }
    println!(
        "tail sweep: largest |e_xc|/|e_x^LDA| {worst_energy:.4}, largest |x ∂e/∂x|/|e_x^LDA| \
         {worst_derivative:.4} (SCAN on the same sweep: {worst_scan:.4e})"
    );
    assert!(worst_energy < 2.3, "{worst_energy}");
    assert!(worst_derivative < 100.0, "{worst_derivative}");
}
