//! ωB97X-V's semilocal part against what the paper states about it, and the
//! two functionals' declarations.
//!
//! The functional is a fit: the independent checks are the uniform-gas
//! limits the paper states and the ones it does not have, every derivative
//! against finite differences of the energy, and the spin relations. The
//! attenuation function is ωB97M-V's and is tested there; the point values
//! are compared with libxc in `tests/libxc_points.rs`.

use super::super::composite;
use super::super::kinetic;
use super::super::lda::{Slater, pw92_paper_energy, wigner_seitz};
use super::super::wb97m_v::attenuation;
use super::*;

const PI: f64 = std::f64::consts::PI;

/// A point with each spin at reduced gradient `s_σ = |∇ρ_σ|/ρ_σ^{4/3}`.
fn point(rho: [f64; 2], s: [f64; 2]) -> Density {
    let sigma = |k: usize| s[k] * s[k] * rho[k].powf(8.0 / 3.0);
    Density {
        rho_alpha: rho[0],
        rho_beta: rho[1],
        sigma_aa: sigma(0),
        sigma_ab: 0.3 * (sigma(0) * sigma(1)).sqrt(),
        sigma_bb: sigma(1),
    }
}

/// The uniform electron gas (`s = 0`, so `u = 0`).
///
/// Exchange is `c_x,0 F(a)` times the LSDA, which with `c_x` of short-range
/// and all of long-range exact exchange is the exact uniform-gas exchange:
/// the one constraint the paper enforces. Neither correlation series starts
/// at one, so the correlation energy is not PW92's, and the test says by how
/// much: `0.556` of the same-spin part and `1.219` of the opposite-spin part.
#[test]
fn the_uniform_gas_limits_are_the_ones_the_paper_states() {
    assert!((CX_0 + SHORT_RANGE_EXACT_EXCHANGE - 1.0).abs() < 1e-15);
    for total in [1e-5, 1e-3, 0.03, 0.4, 5.0, 80.0] {
        for zeta in [0.0_f64, 0.3, -0.75, 0.999] {
            let rho = [0.5 * total * (1.0 + zeta), 0.5 * total * (1.0 - zeta)];
            let density = point(rho, [0.0, 0.0]);

            let exchange = short_range_exchange(&density).e;
            let mut want = 0.0;
            for &r in &rho {
                let one_spin = Density {
                    rho_alpha: r,
                    ..Density::default()
                };
                let a = OMEGA / (6.0 * PI * PI * r).cbrt();
                want += CX_0 * attenuation(a).0 * Slater.evaluate(&one_spin).e;
            }
            assert!(
                (exchange - want).abs() < 1e-13 * want.abs(),
                "n = {total}, ζ = {zeta}: e_x = {exchange:e}, 0.833 F e_x^LSDA = {want:e}"
            );

            // ρ ε_c of the paper's constant set, the one this functional
            // is built on.
            let polarised = |r: f64| r * pw92_paper_energy(wigner_seitz(r), 1.0).0;
            let pw92 = total * pw92_paper_energy(wigner_seitz(total), zeta).0;
            let same_want = polarised(rho[0]) + polarised(rho[1]);
            let same = same_spin_correlation(&density).e;
            let opposite = opposite_spin_correlation(&density).e;
            assert!(
                (same - CSS_0 * same_want).abs() < 1e-12 * same_want.abs(),
                "n = {total}, ζ = {zeta}: same-spin {same:e} vs 0.556 × {same_want:e}"
            );
            assert!(
                (opposite - COS_0 * (pw92 - same_want)).abs() < 1e-11 * pw92.abs(),
                "n = {total}, ζ = {zeta}: opposite-spin {opposite:e} vs 1.219 × {:e}",
                pw92 - same_want
            );
        }
    }
    // High density: a → 0, F → 1, and exchange is 0.833 of the unattenuated
    // LSDA; at low density it is attenuated away.
    let dense = point([4e8, 4e8], [0.0, 0.0]);
    let ratio = short_range_exchange(&dense).e / Slater.evaluate(&dense).e;
    assert!((ratio - CX_0).abs() < 5e-4, "{ratio}");
    let thin = point([1e-9, 1e-9], [0.0, 0.0]);
    let ratio = short_range_exchange(&thin).e / Slater.evaluate(&thin).e;
    assert!(ratio > 0.0 && ratio < 2e-5, "{ratio}");
}

/// The three series at `u = 1`, the large-gradient end of their domain, are
/// the sums of the coefficients of Table 3: the inhomogeneity factors there.
#[test]
fn the_series_reach_the_sums_of_their_coefficients() {
    // u = γ s²/(1 + γ s²) → 1 as s → ∞; at s = 1e7 it is one to 1e-11.
    let density = point([0.2, 0.2], [1e7, 1e7]);
    let flat = point([0.2, 0.2], [0.0, 0.0]);
    for (label, part, want) in [
        (
            "exchange",
            short_range_exchange as fn(&Density) -> Value,
            (CX_0 + CX_1 + CX_2) / CX_0,
        ),
        ("same-spin", same_spin_correlation, (CSS_0 + CSS_1) / CSS_0),
        (
            "opposite-spin",
            opposite_spin_correlation,
            (COS_0 + COS_1) / COS_0,
        ),
    ] {
        let ratio = part(&density).e / part(&flat).e;
        assert!((ratio - want).abs() < 1e-9, "{label}: {ratio} vs {want}");
    }
}

/// A wide deterministic sample: densities over eight decades, every
/// polarisation, reduced gradients from zero to the tail.
fn sample() -> Vec<Density> {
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
                let rho = [0.5 * total * (1.0 + zeta), 0.5 * total * (1.0 - zeta)];
                out.push(point(rho, [sa, sb]));
            }
        }
    }
    // Fully polarised, either way.
    for &r in &[1e-4, 0.05, 2.0] {
        out.push(point([r, 0.0], [1.1, 0.0]));
        out.push(point([0.0, r], [0.0, 2.3]));
    }
    out
}

type Part = fn(&Density) -> Value;

fn whole(density: &Density) -> Value {
    Wb97xV.evaluate(density)
}

/// Every returned derivative of every part against a fourth-order central
/// difference of that part's energy, in all five variables.
#[test]
fn derivatives_match_finite_differences() {
    let parts: [(&str, Part); 4] = [
        ("exchange", short_range_exchange),
        ("same-spin", same_spin_correlation),
        ("opposite-spin", opposite_spin_correlation),
        ("total", whole),
    ];
    let mut worst = 0.0_f64;
    for density in sample() {
        for (label, part) in parts {
            let analytic = part(&density);
            let magnitude = short_range_exchange(&density).e.abs()
                + same_spin_correlation(&density).e.abs()
                + opposite_spin_correlation(&density).e.abs();
            let wanted = [
                analytic.v_rho_alpha,
                analytic.v_rho_beta,
                analytic.v_sigma_aa,
                analytic.v_sigma_ab,
                analytic.v_sigma_bb,
            ];
            let current = [
                density.rho_alpha,
                density.rho_beta,
                density.sigma_aa,
                density.sigma_ab,
                density.sigma_bb,
            ];
            for variable in 0..5 {
                // A spin channel that is empty, or a variable that is zero,
                // has no two-sided difference.
                let owner = [0, 1, 0, 2, 1][variable];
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
                    let mut d = density;
                    let slot: &mut f64 = match variable {
                        0 => &mut d.rho_alpha,
                        1 => &mut d.rho_beta,
                        2 => &mut d.sigma_aa,
                        3 => &mut d.sigma_ab,
                        _ => &mut d.sigma_bb,
                    };
                    *slot += factor * step;
                    part(&d).e
                };
                let numeric = (8.0 * (displaced(1.0) - displaced(-1.0))
                    - (displaced(2.0) - displaced(-2.0)))
                    / (12.0 * step);
                let want = wanted[variable];
                // The rounding of the energy over the step, as for ωB97M-V.
                let floor = 2e-14 * magnitude / step;
                let defect = (numeric - want).abs();
                if want.abs() * current[variable].abs() > 1e-2 * magnitude {
                    worst = worst.max(defect / want.abs());
                }
                assert!(
                    defect < 2e-8 * want.abs() + floor + 1e-300,
                    "{label}: derivative {variable} is {want:.12e}, finite difference \
                     {numeric:.12e}, at ρ = ({:.3e}, {:.3e}), σ = ({:.3e}, {:.3e})",
                    density.rho_alpha,
                    density.rho_beta,
                    density.sigma_aa,
                    density.sigma_bb,
                );
            }
            // The functional reads no cross gradient invariant.
            assert_eq!(analytic.v_sigma_ab.to_bits(), 0.0_f64.to_bits());
        }
    }
    println!("worst relative defect among the derivatives of ordinary size: {worst:.1e}");
    assert!(worst < 1e-8, "{worst:e}");
}

/// Exchanging the spins exchanges every derivative and leaves the energy, to
/// the rounding of a sum taken in the other order: nothing in the functional
/// distinguishes alpha from beta.
#[test]
fn exchanging_the_spins_exchanges_the_derivatives() {
    for density in sample() {
        let swapped = Density {
            rho_alpha: density.rho_beta,
            rho_beta: density.rho_alpha,
            sigma_aa: density.sigma_bb,
            sigma_ab: density.sigma_ab,
            sigma_bb: density.sigma_aa,
        };
        let (a, b) = (whole(&density), whole(&swapped));
        let scale = short_range_exchange(&density).e.abs();
        assert!(
            (a.e - b.e).abs() <= 1e-13 * scale + 1e-12 * a.e.abs(),
            "{:e} {:e}",
            a.e,
            b.e
        );
        for (x, y) in [
            (a.v_rho_alpha, b.v_rho_beta),
            (a.v_rho_beta, b.v_rho_alpha),
            (a.v_sigma_aa, b.v_sigma_bb),
            (a.v_sigma_bb, b.v_sigma_aa),
        ] {
            assert!((x - y).abs() <= 1e-13 * x.abs().max(1e-300), "{x:e} {y:e}");
        }
    }
}

/// What the two functionals declare: the same split, VV10 on one and not on
/// the other, the same semilocal part to the bit, and no single fraction of
/// exact exchange.
#[test]
fn the_functionals_declare_their_other_terms() {
    for functional in [&Wb97xV as &dyn Functional, &Wb97xD4] {
        let split = functional.range_separation().expect("split");
        assert_eq!(
            (split.omega, split.short_range, split.long_range),
            (0.3, 0.167, 1.0)
        );
        assert!(functional.exact_exchange().is_nan());
        assert!(functional.needs_gradient() && !functional.needs_kinetic());
        assert!(functional.minimum_grid().is_none());
        assert!(composite::is_composite(functional));
        let refusal = composite::refuse(functional, "a test consumer").expect_err("refused");
        assert!(refusal.to_string().contains(functional.name()), "{refusal}");
        // A GGA: nothing about the kinetic-energy density to refuse.
        assert!(kinetic::refuse(functional, "a test consumer").is_ok());
        // No kernel, as ωB97M-V has none.
        let probe = Density::restricted(0.3, 0.1);
        assert!(functional.linearize(&probe, &probe).is_err());
    }
    let nonlocal = Wb97xV.nonlocal_correlation().expect("nonlocal");
    assert_eq!((nonlocal.b, nonlocal.c), (6.0, 0.01));
    assert!(Wb97xD4.nonlocal_correlation().is_none());
    assert_eq!(Wb97xV.name(), "wB97X-V");
    assert_eq!(Wb97xD4.name(), "wB97X-D4");
    for density in sample() {
        let (v, d4) = (Wb97xV.evaluate(&density), Wb97xD4.evaluate(&density));
        for (x, y) in [
            (v.e, d4.e),
            (v.v_rho_alpha, d4.v_rho_alpha),
            (v.v_rho_beta, d4.v_rho_beta),
            (v.v_sigma_aa, d4.v_sigma_aa),
            (v.v_sigma_bb, d4.v_sigma_bb),
        ] {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

/// A slightly negative spin density, a negative gradient invariant and an
/// empty point never produce a non-finite value.
#[test]
fn noise_in_the_inputs_never_produces_a_non_finite_value() {
    let probes = [
        Density {
            rho_alpha: -1e-9,
            rho_beta: 1e-3,
            sigma_aa: 1e-8,
            sigma_ab: -1e-8,
            sigma_bb: 1e-6,
        },
        Density {
            rho_alpha: 1e-3,
            rho_beta: -1e-9,
            sigma_aa: 1e-6,
            sigma_ab: -1e-8,
            sigma_bb: 1e-8,
        },
        Density {
            rho_alpha: 0.2,
            rho_beta: 0.1,
            sigma_aa: -1e-12,
            sigma_ab: 0.0,
            sigma_bb: -1e-12,
        },
        Density {
            rho_alpha: -1e-14,
            rho_beta: -1e-14,
            ..Density::default()
        },
        Density::default(),
    ];
    for (index, density) in probes.iter().enumerate() {
        let value = whole(density);
        for (label, x) in [
            ("e", value.e),
            ("v_rho_alpha", value.v_rho_alpha),
            ("v_rho_beta", value.v_rho_beta),
            ("v_sigma_aa", value.v_sigma_aa),
            ("v_sigma_ab", value.v_sigma_ab),
            ("v_sigma_bb", value.v_sigma_bb),
        ] {
            assert!(x.is_finite(), "probe {index}: {label} is {x}");
        }
    }
}
