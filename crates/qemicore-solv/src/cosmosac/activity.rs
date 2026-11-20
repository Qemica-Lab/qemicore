//! Activity coefficients: the segment equations, the residual and the
//! Staverman–Guggenheim combinatorial term (Bell *et al.* 2020, eqs 14–35
//! and 42–43).
//!
//! # The segment equations
//!
//! For a liquid `S` with normalised profile `p_S(σ_n^s)` over the states
//! `(class s, grid point n)`, the segment activity coefficients solve
//!
//! ```text
//! Γ_S(σ_m^t) = 1 / Σ_{s,n} p_S(σ_n^s) Γ_S(σ_n^s) exp(−ΔW(σ_m^t, σ_n^s)/RT)
//! ```
//!
//! by successive substitution from `Γ = 1`, each new iterate averaged with
//! the previous one (Bell *et al.* section 2.6: the matrix
//! `A⁺_mn = exp(−ΔW/RT) p_S(σ_n)` is built once and only states with
//! `p > 0` take part). The paper stops at an absolute change below `10⁻⁸`;
//! here the change is measured relative to `Γ` ([`TOLERANCE`]) because the
//! `Γ` of a strongly polar segment in a non-polar liquid can be `10⁶`, where
//! an absolute criterion is unreachable in double precision. Once
//! converged, `Γ_S` at any grid state, including states only an infinitely
//! dilute solute has, follows from one more application of the right-hand
//! side, which is the definition of `Γ_S` there.
//!
//! # Infinite dilution
//!
//! A solute at `x_i = 0` contributes nothing to `p_S` and its combinatorial
//! term is evaluated in the division-free form of eqs 21–23, so `γ∞` is
//! [`activity`] with a zero mole fraction, exactly, not a limit.

use qemicore_common::{QError, Result};

use super::parameters::{Class, Parameters};
use super::profile::{Component, grid};
use crate::conductor::PROFILE_POINTS;

/// Relative change in every `Γ` below which the segment equations count as
/// solved.
pub const TOLERANCE: f64 = 1e-10;

/// Iteration cap of the segment equations.
pub const MAX_ITERATIONS: usize = 100_000;

/// Activity coefficients of every component of a mixture.
#[derive(Debug, Clone, PartialEq)]
pub struct Activity {
    /// `ln γ_i`, total.
    pub ln_gamma: Vec<f64>,
    /// The Staverman–Guggenheim part.
    pub combinatorial: Vec<f64>,
    /// The residual part.
    pub residual: Vec<f64>,
    /// Iterations the mixture's segment equations took.
    pub iterations: usize,
}

/// `ln Γ` on the full grid of each class, in [`Class::ALL`] order.
pub type SegmentGammas = [Vec<f64>; 3];

/// The activity coefficients of `components` at mole fractions `x` and
/// temperature `t` (K). A zero mole fraction gives that component's
/// infinite-dilution value.
///
/// # Errors
/// [`QError::InvalidInput`] for mismatched lengths, mole fractions that are
/// negative or do not sum to one, a non-positive temperature, or bad
/// parameters; [`QError::Numeric`] if the segment equations do not converge.
pub fn activity(
    parameters: &Parameters,
    components: &[Component],
    x: &[f64],
    t: f64,
) -> Result<Activity> {
    parameters.validate()?;
    check_mixture(components, x, t)?;
    // Eq 27: the mixture profile is the mole-fraction-weighted area profile.
    let total: f64 = components
        .iter()
        .zip(x)
        .map(|(c, xi)| xi * c.binned_area())
        .sum();
    let mut mixture: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; PROFILE_POINTS]);
    for (c, xi) in components.iter().zip(x) {
        for (class, profile) in c.profiles.iter().enumerate() {
            for (m, a) in profile.iter().enumerate() {
                mixture[class][m] += xi * a / total;
            }
        }
    }
    let (ln_mixture, iterations) = segment_gammas(parameters, &mixture, t)?;
    let mut residual = Vec::with_capacity(components.len());
    for c in components {
        let area = c.binned_area();
        let pure: [Vec<f64>; 3] =
            std::array::from_fn(|class| c.profiles[class].iter().map(|a| a / area).collect());
        let (ln_pure, _) = segment_gammas(parameters, &pure, t)?;
        // Eqs 24/34 with n_i p_i(σ) = p(σ)A / a_eff.
        let mut sum = 0.0;
        for class in 0..3 {
            for m in 0..PROFILE_POINTS {
                let a = c.profiles[class][m];
                if a > 0.0 {
                    sum += a * (ln_mixture[class][m] - ln_pure[class][m]);
                }
            }
        }
        residual.push(sum / parameters.a_eff);
    }
    let combinatorial = combinatorial(parameters, components, x);
    let ln_gamma = combinatorial
        .iter()
        .zip(&residual)
        .map(|(c, r)| c + r)
        .collect();
    Ok(Activity {
        ln_gamma,
        combinatorial,
        residual,
        iterations,
    })
}

/// The Staverman–Guggenheim term (eqs 15–23) in its division-free form.
#[must_use]
pub fn combinatorial(parameters: &Parameters, components: &[Component], x: &[f64]) -> Vec<f64> {
    let z = parameters.z;
    let q: Vec<f64> = components.iter().map(|c| c.area / parameters.q0).collect();
    let r: Vec<f64> = components
        .iter()
        .map(|c| c.volume / parameters.r0)
        .collect();
    let l: Vec<f64> = q
        .iter()
        .zip(&r)
        .map(|(qi, ri)| 0.5 * z * (ri - qi) - (ri - 1.0))
        .collect();
    let xq: f64 = x.iter().zip(&q).map(|(a, b)| a * b).sum();
    let xr: f64 = x.iter().zip(&r).map(|(a, b)| a * b).sum();
    let xl: f64 = x.iter().zip(&l).map(|(a, b)| a * b).sum();
    (0..components.len())
        .map(|i| {
            let phi_over_x = r[i] / xr;
            let theta_over_x = q[i] / xq;
            phi_over_x.ln() + 0.5 * z * q[i] * (theta_over_x / phi_over_x).ln() + l[i]
                - phi_over_x * xl
        })
        .collect()
}

/// Solve the segment equations of a liquid with normalised class profiles
/// `profile` at `t` K; returns `ln Γ` on the full grid of every class and the
/// iteration count.
///
/// # Errors
/// [`QError::Numeric`] if the iteration does not converge within
/// [`MAX_ITERATIONS`]; [`QError::InvalidInput`] for an empty profile.
pub fn segment_gammas(
    parameters: &Parameters,
    profile: &[Vec<f64>; 3],
    t: f64,
) -> Result<(SegmentGammas, usize)> {
    let sigma = grid();
    // The states that take part: (class, grid point) with p > 0.
    let states: Vec<(Class, usize, f64)> = Class::ALL
        .iter()
        .flat_map(|&class| {
            profile[class.index()]
                .iter()
                .enumerate()
                .filter(|(_, p)| **p > 0.0)
                .map(move |(m, p)| (class, m, *p))
        })
        .collect();
    if states.is_empty() {
        return Err(QError::InvalidInput {
            field: "cosmosac.profile".into(),
            message: "the liquid's σ-profile is empty".into(),
        });
    }
    let n = states.len();
    // Eq 43: A⁺_kl = exp(−ΔW_kl/RT) p_l, built once.
    let mut a_plus = vec![0.0; n * n];
    for (k, &(tk, mk, _)) in states.iter().enumerate() {
        for (l, &(tl, ml, pl)) in states.iter().enumerate() {
            a_plus[k * n + l] = (-parameters.exchange(sigma[mk], tk, sigma[ml], tl, t)).exp() * pl;
        }
    }
    let mut gamma = vec![1.0; n];
    let mut next = vec![0.0; n];
    let mut iterations = 0;
    loop {
        iterations += 1;
        for k in 0..n {
            let row = &a_plus[k * n..(k + 1) * n];
            let s: f64 = row.iter().zip(&gamma).map(|(a, g)| a * g).sum();
            next[k] = 0.5 * (1.0 / s + gamma[k]);
        }
        let change = next
            .iter()
            .zip(&gamma)
            .map(|(a, b)| ((a - b) / b).abs())
            .fold(0.0, f64::max);
        std::mem::swap(&mut gamma, &mut next);
        if !change.is_finite() {
            return Err(QError::Numeric {
                operation: "cosmosac::segment_gammas".into(),
                message: format!("diverged at {t} K after {iterations} iterations"),
            });
        }
        if change < TOLERANCE {
            break;
        }
        if iterations >= MAX_ITERATIONS {
            return Err(QError::Numeric {
                operation: "cosmosac::segment_gammas".into(),
                message: format!(
                    "no convergence in {MAX_ITERATIONS} iterations at {t} K (last relative \
                     change {change:.2e})"
                ),
            });
        }
    }
    // Γ at every grid state from the converged liquid (the definition).
    let ln: SegmentGammas = std::array::from_fn(|class_index| {
        let class = Class::ALL[class_index];
        (0..PROFILE_POINTS)
            .map(|m| {
                let s: f64 = states
                    .iter()
                    .zip(&gamma)
                    .map(|(&(tl, ml, pl), g)| {
                        (-parameters.exchange(sigma[m], class, sigma[ml], tl, t)).exp() * pl * g
                    })
                    .sum();
                -s.ln()
            })
            .collect()
    });
    Ok((ln, iterations))
}

fn check_mixture(components: &[Component], x: &[f64], t: f64) -> Result<()> {
    if components.is_empty() || components.len() != x.len() {
        return Err(QError::InvalidInput {
            field: "cosmosac.x".into(),
            message: format!(
                "{} mole fractions for {} components",
                x.len(),
                components.len()
            ),
        });
    }
    if x.iter().any(|v| !(v.is_finite() && *v >= 0.0)) || (x.iter().sum::<f64>() - 1.0).abs() > 1e-9
    {
        return Err(QError::InvalidInput {
            field: "cosmosac.x".into(),
            message: format!("mole fractions must be non-negative and sum to one, got {x:?}"),
        });
    }
    if !(t.is_finite() && t > 0.0) {
        return Err(QError::InvalidInput {
            field: "cosmosac.temperature".into(),
            message: format!("must be positive, got {t} K"),
        });
    }
    if let Some(c) = components.iter().find(|c| c.binned_area() <= 0.0) {
        return Err(QError::InvalidInput {
            field: "cosmosac.component".into(),
            message: format!("{}: no σ-profile area on the grid", c.name),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cosmosac::parameters::Variant;

    /// A synthetic component whose nhb profile is a Gaussian of centre `c`
    /// and width `w` (e/Å²), with optional hydroxyl area at `±0.015`.
    fn synthetic(name: &str, area: f64, volume: f64, c: f64, w: f64, oh: f64) -> Component {
        let sigma = grid();
        let raw: Vec<f64> = sigma
            .iter()
            .map(|s| (-(s - c).powi(2) / (2.0 * w * w)).exp())
            .collect();
        let norm: f64 = raw.iter().sum();
        let mut nhb: Vec<f64> = raw.iter().map(|v| v / norm * (area - 2.0 * oh)).collect();
        let mut hydroxyl = vec![0.0; PROFILE_POINTS];
        if oh > 0.0 {
            hydroxyl[10] = oh;
            hydroxyl[40] = oh;
        }
        for v in &mut nhb {
            *v = v.max(0.0);
        }
        Component::from_profiles(
            name,
            area,
            volume,
            [nhb, hydroxyl, vec![0.0; PROFILE_POINTS]],
        )
        .unwrap()
    }

    #[test]
    fn identical_components_are_ideal_at_every_composition() {
        let a = synthetic("a", 90.0, 70.0, 0.002, 0.006, 6.0);
        let b = Component {
            name: "b".into(),
            ..a.clone()
        };
        for variant in [Variant::Sac2002, Variant::Sac2010] {
            let p = Parameters::published(variant);
            for x1 in [0.0, 0.3, 0.5, 1.0] {
                let act = activity(&p, &[a.clone(), b.clone()], &[x1, 1.0 - x1], 298.15).unwrap();
                for g in &act.ln_gamma {
                    assert!(g.abs() < 1e-8, "{variant:?} x1={x1}: ln γ = {g}");
                }
            }
        }
    }

    #[test]
    fn a_pure_component_has_unit_activity_coefficient() {
        let a = synthetic("a", 90.0, 70.0, 0.002, 0.006, 6.0);
        let b = synthetic("b", 120.0, 110.0, -0.001, 0.004, 0.0);
        for variant in [Variant::Sac2002, Variant::Sac2010] {
            let p = Parameters::published(variant);
            let act = activity(&p, &[a.clone(), b.clone()], &[1.0, 0.0], 298.15).unwrap();
            assert!(act.ln_gamma[0].abs() < 1e-8);
            // The dilute solute is non-ideal and its combinatorial part is
            // the size-mismatch term alone.
            assert!(act.ln_gamma[1].abs() > 1e-3);
        }
    }

    #[test]
    fn symmetric_mixtures_are_symmetric_and_obey_gibbs_duhem() {
        // Mirror-image profiles of equal size: γ1(x) = γ2(1 − x).
        let a = synthetic("a", 100.0, 80.0, 0.004, 0.005, 0.0);
        let b = synthetic("b", 100.0, 80.0, -0.004, 0.005, 0.0);
        let p = Parameters::published(Variant::Sac2010);
        let at = |x1: f64| activity(&p, &[a.clone(), b.clone()], &[x1, 1.0 - x1], 298.15).unwrap();
        let left = at(0.3);
        let right = at(0.7);
        assert!((left.ln_gamma[0] - right.ln_gamma[1]).abs() < 1e-9);
        // Complementary profiles pair off their misfit: a negative deviation.
        assert!(left.ln_gamma[0] < 0.0);
        // Gibbs–Duhem: x1 d ln γ1 + x2 d ln γ2 = 0, by central differences.
        let c = synthetic("c", 140.0, 130.0, 0.001, 0.004, 5.0);
        for variant in [Variant::Sac2002, Variant::Sac2010] {
            let p = Parameters::published(variant);
            let f =
                |x1: f64| activity(&p, &[a.clone(), c.clone()], &[x1, 1.0 - x1], 320.0).unwrap();
            let (x1, h) = (0.4, 1e-4);
            let (up, down) = (f(x1 + h), f(x1 - h));
            let d1 = (up.ln_gamma[0] - down.ln_gamma[0]) / (2.0 * h);
            let d2 = (up.ln_gamma[1] - down.ln_gamma[1]) / (2.0 * h);
            let gd = x1 * d1 + (1.0 - x1) * d2;
            assert!(gd.abs() < 1e-6, "{variant:?}: Gibbs–Duhem residual {gd}");
        }
    }

    #[test]
    fn a_neutral_profile_has_unit_segment_gammas() {
        // All area at σ = 0 in the nhb class: ΔW = 0, so Γ = 1 at σ = 0.
        let mut profile: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; PROFILE_POINTS]);
        profile[0][25] = 1.0;
        let p = Parameters::published(Variant::Sac2010);
        let (ln, iterations) = segment_gammas(&p, &profile, 298.15).unwrap();
        assert!(ln[0][25].abs() < 1e-12);
        assert!(iterations < 5);
    }
}
