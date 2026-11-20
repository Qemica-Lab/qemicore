//! B97M-V's semilocal part against what the paper states about it, and the
//! two functionals' declarations.
//!
//! The functional is a fit: the independent checks are the uniform-gas
//! limit, the three series against Eqs. (28)–(30) as printed, every
//! derivative against finite differences of the energy, and the spin
//! relations. The point values are compared with libxc in
//! `tests/libxc_points.rs`.

use super::super::composite;
use super::super::kinetic;
use super::super::lda::{Pw92Correlation, Slater};
use super::*;

const PI: f64 = std::f64::consts::PI;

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

/// The uniform electron gas (`s = 0`, `t = 1`, so `w = u = 0`): all three
/// series are one there, so the functional is LSDA exchange plus PW92
/// correlation, at every density and polarisation.
#[test]
fn the_uniform_gas_is_lsda_exchange_and_pw92_correlation() {
    for total in [1e-5, 1e-3, 0.03, 0.4, 5.0, 80.0] {
        for zeta in [0.0_f64, 0.3, -0.75, 0.999] {
            let rho = [0.5 * total * (1.0 + zeta), 0.5 * total * (1.0 - zeta)];
            let (density, kinetic) = point(rho, [0.0, 0.0], [1.0, 1.0]);
            let got = exchange(&density, &kinetic).value.e;
            let want = Slater.evaluate(&density).e;
            assert!(
                (got - want).abs() < 1e-13 * want.abs(),
                "n = {total}, ζ = {zeta}: e_x = {got:e}, LSDA {want:e}"
            );
            let got = same_spin_correlation(&density, &kinetic).value.e
                + opposite_spin_correlation(&density, &kinetic).value.e;
            let want = Pw92Correlation.evaluate(&density).e;
            assert!(
                (got - want).abs() < 1e-11 * want.abs(),
                "n = {total}, ζ = {zeta}: e_c = {got:e}, PW92 {want:e}"
            );
        }
    }
}

/// The three series are Eqs. (28)–(30) as printed, at hand-evaluated points:
/// the corner `w = u = 1` (the sum of the coefficients), and a point that
/// separates every power.
#[test]
fn the_series_are_the_printed_equations() {
    let at = |w: f64, u: f64| {
        let (w, u) = (Dual::constant(w), Dual::constant(u));
        [
            exchange_series(w, u).value,
            same_spin_series(w, u).value,
            opposite_spin_series(w, u).value,
        ]
    };
    let corner = at(1.0, 1.0);
    for (got, want) in corner.iter().zip([
        1.0 + 0.416 + 1.308 + 3.07 + 1.901,
        1.0 - 5.668 - 1.855 - 20.497 - 20.364,
        1.0 + 2.535 + 1.573 - 6.427 - 6.298,
    ]) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
    let (w, u) = (-0.5_f64, 0.25_f64);
    let inside = at(w, u);
    for (got, want) in inside.iter().zip([
        1.0 + 0.416 * w + 1.308 * u + 3.07 * w * u + 1.901 * u * u,
        1.0 - 5.668 * w - 1.855 * u * u - 20.497 * w.powi(3) * u * u - 20.364 * w.powi(4) * u * u,
        1.0 + 2.535 * w + 1.573 * u - 6.427 * w.powi(3) * u * u - 6.298 * u.powi(3),
    ]) {
        assert!((got - want).abs() < 1e-13, "{got} vs {want}");
    }
    // All three are one at the uniform gas.
    assert_eq!(at(0.0, 0.0).map(f64::to_bits), [1.0_f64.to_bits(); 3]);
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
    B97mV.evaluate_kinetic(density, kinetic)
}

fn fields(value: &MetaValue) -> [f64; 8] {
    [
        value.value.e,
        value.value.v_rho_alpha,
        value.value.v_rho_beta,
        value.value.v_sigma_aa,
        value.value.v_sigma_ab,
        value.value.v_sigma_bb,
        value.v_tau_alpha,
        value.v_tau_beta,
    ]
}

/// Every returned derivative of every part against a fourth-order central
/// difference of that part's energy, in all seven variables.
#[test]
fn derivatives_match_finite_differences() {
    let parts: [(&str, Part); 4] = [
        ("exchange", exchange),
        ("same-spin", same_spin_correlation),
        ("opposite-spin", opposite_spin_correlation),
        ("total", whole),
    ];
    let mut worst = 0.0_f64;
    for (density, kinetic) in sample() {
        for (label, part) in parts {
            let analytic = fields(&part(&density, &kinetic));
            let magnitude = exchange(&density, &kinetic).value.e.abs()
                + same_spin_correlation(&density, &kinetic).value.e.abs()
                + opposite_spin_correlation(&density, &kinetic).value.e.abs();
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
                let want = analytic[variable + 1];
                if empty || current[variable] == 0.0 {
                    assert!(
                        want.is_finite(),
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
                // The rounding of the energy over the step. The series reach
                // forty in magnitude where ωB97M-V's stay below ten, and the
                // terms that cancel are that much larger than their sum.
                let floor = 2e-13 * magnitude / step;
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
            assert_eq!(analytic[4].to_bits(), 0.0_f64.to_bits());
        }
    }
    println!("worst relative defect among the derivatives of ordinary size: {worst:.1e}");
    assert!(worst < 1e-7, "{worst:e}");
}

/// Exchanging the spins exchanges every derivative and leaves the energy.
#[test]
fn exchanging_the_spins_exchanges_the_derivatives() {
    for (density, kinetic) in sample() {
        let swapped = (
            Density {
                rho_alpha: density.rho_beta,
                rho_beta: density.rho_alpha,
                sigma_aa: density.sigma_bb,
                sigma_ab: density.sigma_ab,
                sigma_bb: density.sigma_aa,
            },
            Kinetic {
                tau_alpha: kinetic.tau_beta,
                tau_beta: kinetic.tau_alpha,
            },
        );
        let a = fields(&whole(&density, &kinetic));
        let b = fields(&whole(&swapped.0, &swapped.1));
        let scale = exchange(&density, &kinetic).value.e.abs();
        assert!(
            (a[0] - b[0]).abs() <= 1e-13 * scale,
            "{:e} {:e}",
            a[0],
            b[0]
        );
        for (i, j) in [(1, 2), (2, 1), (3, 5), (5, 3), (6, 7), (7, 6)] {
            let size = a[i].abs().max(1e-300);
            assert!(
                (a[i] - b[j]).abs() <= 1e-9 * size + 1e-12,
                "{} {}",
                a[i],
                b[j]
            );
        }
    }
}

/// What the two functionals declare: VV10 on one and not on the other, no
/// exact exchange at all, the same semilocal part to the bit, the same grid
/// floor, and no value without `τ`.
#[test]
fn the_functionals_declare_their_other_terms() {
    for functional in [&B97mV as &dyn Functional, &B97mD4] {
        assert!(functional.range_separation().is_none());
        assert_eq!(functional.exact_exchange().to_bits(), 0.0_f64.to_bits());
        assert!(functional.needs_gradient() && functional.needs_kinetic());
        assert_eq!(
            functional.minimum_grid(),
            Some(GridFloor {
                radial: MINIMUM_RADIAL,
                angular_degree: MINIMUM_ANGULAR_DEGREE,
            })
        );
        // No value without τ, and a τ-free consumer is refused by name.
        let probe = Density::restricted(0.3, 0.1);
        assert!(functional.evaluate(&probe).e.is_nan());
        let refusal = kinetic::refuse(functional, "a test consumer").expect_err("refused");
        assert!(refusal.to_string().contains(functional.name()), "{refusal}");
        // No kernel, as ωB97M-V has none.
        assert!(functional.linearize(&probe, &probe).is_err());
    }
    let nonlocal = B97mV.nonlocal_correlation().expect("nonlocal");
    assert_eq!((nonlocal.b, nonlocal.c), (6.0, 0.01));
    assert!(composite::is_composite(&B97mV));
    let refusal = composite::refuse(&B97mV, "a test consumer").expect_err("refused");
    assert!(refusal.to_string().contains("B97M-V"), "{refusal}");
    // Without VV10 it is an ordinary meta-GGA.
    assert!(B97mD4.nonlocal_correlation().is_none());
    assert!(!composite::is_composite(&B97mD4));
    assert!(composite::refuse(&B97mD4, "a test consumer").is_ok());
    assert_eq!(B97mV.name(), "B97M-V");
    assert_eq!(B97mD4.name(), "B97M-D4");
    for (density, kinetic) in sample() {
        let v = fields(&B97mV.evaluate_kinetic(&density, &kinetic));
        let d4 = fields(&B97mD4.evaluate_kinetic(&density, &kinetic));
        for (x, y) in v.iter().zip(d4) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

/// A slightly negative spin density, a negative gradient invariant, a
/// vanishing `τ` and an empty point never produce a non-finite value.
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
                rho_alpha: 0.2,
                rho_beta: 0.1,
                sigma_aa: -1e-12,
                sigma_ab: 0.0,
                sigma_bb: -1e-12,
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
                sigma_aa: 0.3,
                sigma_ab: 0.1,
                sigma_bb: 0.2,
            },
            Kinetic {
                tau_alpha: 0.0,
                tau_beta: 0.4,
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
        (Density::default(), Kinetic::default()),
    ];
    for (index, (density, kinetic)) in probes.iter().enumerate() {
        for (slot, x) in fields(&whole(density, kinetic)).iter().enumerate() {
            assert!(x.is_finite(), "probe {index}: field {slot} is {x}");
        }
    }
}
