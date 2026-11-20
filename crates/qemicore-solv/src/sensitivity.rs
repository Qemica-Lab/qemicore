//! Analytic sensitivities of a continuum solvation energy to its cavity radii
//! and dielectric constant, and the first-order uncertainty they imply.
//!
//! # Why the cavity radii
//!
//! A continuum solvation energy is as good as its cavity, and the cavity is
//! a set of empirical radii. Changing the van der Waals scale factor by
//! ±0.1 moves an electrostatic solvation energy by 3–9 kcal/mol (Herbert
//! 2021, the review this round of work is based on), while the better
//! electrostatic formulations differ from one another by about 0.1. The
//! radius is therefore the dominant parameter, and its effect on a result is
//! the first thing a certificate should state.
//!
//! # What is differentiated
//!
//! The smooth cavity of [`crate::cavity`] is analytic in every sphere radius
//! `ρ_I` in the same way it is analytic in the sphere centres, which
//! [`crate::cpcm::Cpcm::gradient`] already differentiates. An element `k` on
//! sphere `I` sits at `r_k = R_I + ρ_I n_k`, carries the Gaussian exponent
//! `ζ_k = ζ/(ρ_I √w_k)` and the area `a_k = w_k ρ_I² F_k`, and its switching
//! function `F_k` depends on its own position and exponent and on every other
//! sphere's radius. All four are differentiated here, and through them the
//! surface matrix `S` and, for IEF-PCM, the double-layer matrix `DA`.
//!
//! With the vectors of [`crate::surface`] (`s = S⁻¹V`, and for IEF-PCM
//! `g = Y⁻¹XV`, `q_ns = −S⁻¹g`, `t = Y⁻ᵀs`) the derivatives at fixed density
//! are
//!
//! ```text
//! C-PCM/COSMO:  dE/dρ_I = Σ_{k∈I} q_k ∂_n V_k + (f/2) sᵀ (∂S/∂ρ_I) s
//!               dE/dε   = −½ f'(ε) Vᵀs
//! IEF-PCM:      dE/dρ_I = Σ_{k∈I} q_k ∂_n V_k
//!                         + ½[−sᵀ (∂S/∂ρ_I) q_ns + tᵀ (∂(DA)/∂ρ_I)(V − g)]
//!               dE/dε   = ½ c'(ε) tᵀg,     c(ε) = 2π(ε+1)/(ε−1)
//! ```
//!
//! where `∂_n V_k = ∇V(r_k)·n_k` is the solute's field along the element's
//! normal, because an element moves outward with its sphere's radius. The
//! IEF-PCM line is the derivative of `½ Vᵀ Q V` with
//! `Q = −S⁻¹Y⁻¹X`, `dQ = −S⁻¹ dS Q + S⁻¹Y⁻¹ d(DA)(I − Y⁻¹X)`; the diagonal
//! of `DA` is defined by the row-sum identity, so its derivative is the
//! negative row sum of the off-diagonal ones, which the contraction
//! `Σ_{i≠j} d(DA)_ij t_i (w_j − w_i)` builds in.
//!
//! # Why the derivative at fixed density is the whole derivative
//!
//! The reaction field enters the SCF as a variational Fock contribution: the
//! converged energy `E_gas[P] + E_rf[P; ρ, ε]` is stationary in the density
//! for every radius and dielectric constant, so its total derivative with
//! respect to either is the explicit one at the converged density
//! (Hellmann–Feynman). The gas-phase energy does not depend on the cavity, so
//! the derivative of `ΔG_ENP = E_solv − E_gas` is the same number. The tests
//! check this against central differences of fully reconverged SCF energies,
//! not only at fixed density.
//!
//! # The CDS term
//!
//! SMD's `G_CDS = Σ_k (σ_k + σ^[M]) A_k` depends on its own (Bondi + 0.4 Å)
//! radii only through the solvent-accessible areas `A_k` of
//! [`crate::sasa`]. For hard spheres the derivatives are closed forms in the
//! exposed part `Θ_kj` (radians) of the circle where spheres `k` and `j`
//! intersect, `d_kj` apart, radii `a` and `b`:
//!
//! ```text
//! ∂A_k/∂b_j = −(a b / d) Θ_kj                                (j ≠ k)
//! ∂A_k/∂a   = 2A_k/a + Σ_j Θ_kj (a² + b_j² − d²)/(2d)
//! ```
//!
//! — the intersection circle moves across sphere `k` as either radius grows,
//! and only its exposed arcs bound the exposed area. The derivative is that of
//! the exact area; the area itself is the slicing quadrature's, so the two
//! agree to the quadrature's error, which the tests bound.
//!
//! # The certificate
//!
//! [`run`] turns the sensitivities into a first-order standard uncertainty
//! under a stated [`UncertaintyModel`]: each radius *parameter* (by default
//! one per element of each radius table, because that is what a table fits)
//! has a standard uncertainty proportional to its value, and
//!
//! ```text
//! σ²(ΔG_solv) = Σ_p (∂ΔG_solv/∂p · σ_p)²
//! ```
//!
//! **The default relative uncertainty is [`DEFAULT_RELATIVE_SIGMA`] = 5 %.**
//! The motivation: the van der Waals scalings in common use run from 1.1 to
//! 1.2 (Herbert 2021), half that spread about their middle is 4.3 %, and 5 %
//! rounds it up. It is a heuristic, not a calibration, and the result says
//! so ([`ConfidenceBasis::Heuristic`]). Atoms on [`crate::radii`]'s opt-in
//! fallback radii carry the wider [`crate::radii::FALLBACK_RELATIVE_SIGMA`]
//! and a surface-tension term of their own.
//!
//! The parameter effects are also returned as signed sources
//! ([`Certificate::sources`]) whose fields map one-to-one onto
//! `qemicore_uq::propagate::Source`: two species computed with the same model
//! share each element's id, so a pKa or redox potential through
//! `qemicore_opt::answers` adds their signed effects before squaring, and a
//! radius shared by acid and base cancels as far as their sensitivities are
//! alike. This crate sits below `qemicore-uq` and does not name it; the
//! conversion is the caller's one line.
//!
//! # What this is not
//!
//! It is the radius term only. Model-form error (no specific solvation, the
//! continuum itself) dominates for ions and thiols, and cavity rescaling
//! does not fix it (Thapa and Schlegel); the certificate is one term of a
//! budget, not the budget.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KCAL_MOL};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_tensor::special::erfc;
use rayon::prelude::*;
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

use crate::cavity::{self, Cavity, Sphere, smeared_coulomb_slope};
use crate::cpcm::{self, Screening};
use crate::radii::{self, ElementPolicy, RadiusSource};
use crate::sasa;
use crate::smd::{self, Electrostatics, Solvent};
use crate::surface::{Response, SurfacePotential, SurfaceSolver};

/// Default relative standard uncertainty of a tabulated cavity radius: half
/// the 1.1–1.2 spread of common van der Waals scalings about its middle,
/// rounded up (see the module documentation).
pub const DEFAULT_RELATIVE_SIGMA: f64 = 0.05;

/// `∂/∂κ` of `erf(κr)/r` as [`crate::cavity`] implements it: `(2/√π)e^{−κ²r²}`
/// below `κr = 6`, zero beyond, where the kernel is `1/r` to the bit.
fn kernel_exponent_slope(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 6.0 {
        FRAC_2_SQRT_PI * (-x * x).exp()
    } else {
        0.0
    }
}

/// `∂g/∂κ` for `g` = [`smeared_coulomb_slope`]: `−(4κ²/√π)e^{−κ²r²}`, zero
/// beyond `κr = 6`.
fn slope_exponent_slope(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 6.0 {
        -2.0 * FRAC_2_SQRT_PI * kappa * kappa * (-x * x).exp()
    } else {
        0.0
    }
}

/// `∂g/∂r` for `g` = [`smeared_coulomb_slope`], branch by branch as `g` is
/// implemented: the series differentiated term by term below `κr = ½`, the
/// closed form `−(4κ³/√π)e^{−x²}/r − (6κ/√π)e^{−x²}/r³ + 3 erf(x)/r⁴` up to
/// `κr = 6`, and `3/r⁴` beyond.
fn slope_radial_slope(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 0.5 {
        // g = κ³(2/√π) Σ_{n≥1} a_n x^{2n−2}, a_n = (−1)^n 2n/(n!(2n+1)), so
        // ∂g/∂r = κ⁴(2/√π) Σ_{n≥2} a_n (2n−2) x^{2n−3}.
        let square = x * x;
        let mut power = x;
        let mut factorial = 1.0;
        let mut sum = 0.0;
        for n in 2..16_u32 {
            factorial *= f64::from(n);
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            let a = sign * 2.0 * f64::from(n) / (factorial * f64::from(2 * n + 1));
            sum += a * f64::from(2 * n - 2) * power;
            power *= square;
        }
        kappa.powi(4) * FRAC_2_SQRT_PI * sum
    } else if x < 6.0 {
        let gaussian = (-x * x).exp() / PI.sqrt();
        let erf = 1.0 - erfc(x);
        -4.0 * kappa.powi(3) * gaussian / r - 6.0 * kappa * gaussian / r.powi(3)
            + 3.0 * erf / r.powi(4)
    } else {
        3.0 / r.powi(4)
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `∂ ln F_k / ∂ρ_I` for element `k`: the owner first, then every other
/// sphere in order.
///
/// `F_k = Π_J f_kJ`, `f_kJ = ½[erfc(ζ(ρ_J − d)) + erfc(ζ(ρ_J + d))]`. The
/// owner's radius moves the element outward (changing `d_kJ` by
/// `n_k·(r_k − R_J)/d` per unit) and shrinks its exponent (`∂ζ_k/∂ρ_I =
/// −ζ_k/ρ_I`); another sphere's radius enters its own factor directly. Every
/// factor of a kept element is at least [`cavity::SWITCH_THRESHOLD`], so the
/// quotients are safe.
fn log_switch_radius(cavity: &Cavity, k: usize) -> Vec<(usize, f64)> {
    let spheres = cavity.spheres();
    let position = cavity.positions()[k];
    let normal = cavity.normals()[k];
    let owner = cavity.owners()[k];
    let zeta = cavity.exponents()[k];
    let own_radius = spheres[owner].radius;
    let root_pi = PI.sqrt();
    let mut out = Vec::with_capacity(spheres.len());
    out.push((owner, 0.0));
    let mut own = 0.0;
    for (other, sphere) in spheres.iter().enumerate() {
        if other == owner {
            continue;
        }
        let delta = sub3(position, sphere.centre);
        let distance = dot3(delta, delta).sqrt();
        let u = zeta * (sphere.radius - distance);
        let v = zeta * (sphere.radius + distance);
        let factor = 0.5 * (erfc(u) + erfc(v));
        let (eu, ev) = ((-u * u).exp(), (-v * v).exp());
        let by_radius = -(zeta / root_pi) * (eu + ev);
        let by_distance = (zeta / root_pi) * (eu - ev);
        let by_exponent =
            -((sphere.radius - distance) * eu + (sphere.radius + distance) * ev) / root_pi;
        let outward = if distance > 0.0 {
            dot3(normal, delta) / distance
        } else {
            0.0
        };
        own += (by_exponent * (-zeta / own_radius) + by_distance * outward) / factor;
        out.push((other, by_radius / factor));
    }
    out[0].1 = own;
    out
}

/// `Σ_kl u_k v_l ∂S_kl/∂ρ_I` for every sphere `I`.
fn coulomb_bilinear(ctx: &Ctx, cavity: &Cavity, u: &[f64], v: &[f64]) -> Result<Vec<f64>> {
    let spheres = cavity.spheres();
    let (positions, normals, owners, exponents, switches) = (
        cavity.positions(),
        cavity.normals(),
        cavity.owners(),
        cavity.exponents(),
        cavity.switches(),
    );
    let rows: Vec<Vec<f64>> = (0..cavity.len())
        .into_par_iter()
        .map(|k| -> Result<Vec<f64>> {
            if k % 64 == 0 {
                ctx.check_cancelled()?;
            }
            let mut acc = vec![0.0; spheres.len()];
            let (ok, zk) = (owners[k], exponents[k]);
            let rk = spheres[ok].radius;
            for l in 0..k {
                let weight = u[k] * v[l] + u[l] * v[k];
                if weight == 0.0 {
                    continue;
                }
                let (ol, zl) = (owners[l], exponents[l]);
                let delta = sub3(positions[k], positions[l]);
                let distance = dot3(delta, delta).sqrt();
                let denominator = zk * zk + zl * zl;
                let kappa = zk * zl / denominator.sqrt();
                let slope = smeared_coulomb_slope(kappa, distance);
                let by_exponent = kernel_exponent_slope(kappa, distance);
                acc[ok] += weight
                    * (slope * dot3(normals[k], delta)
                        - by_exponent * kappa / rk * zl * zl / denominator);
                acc[ol] += weight
                    * (-slope * dot3(normals[l], delta)
                        - by_exponent * kappa / spheres[ol].radius * zk * zk / denominator);
            }
            // S_kk = ζ_k √(2/π) / F_k.
            let weight = u[k] * v[k];
            let diagonal = zk * (2.0 / PI).sqrt() / switches[k];
            acc[ok] -= weight * diagonal / rk;
            for (sphere, log) in log_switch_radius(cavity, k) {
                acc[sphere] -= weight * diagonal * log;
            }
            Ok(acc)
        })
        .collect::<Result<_>>()?;
    let mut out = vec![0.0; spheres.len()];
    for row in rows {
        for (o, r) in out.iter_mut().zip(row) {
            *o += r;
        }
    }
    Ok(out)
}

/// `Σ_ij t_i ∂(DA)_ij/∂ρ_I w_j` for every sphere `I`, with the diagonal of
/// `DA` defined by the row-sum identity.
fn layer_bilinear(ctx: &Ctx, cavity: &Cavity, t: &[f64], w: &[f64]) -> Result<Vec<f64>> {
    let spheres = cavity.spheres();
    let (positions, normals, owners, exponents, areas) = (
        cavity.positions(),
        cavity.normals(),
        cavity.owners(),
        cavity.exponents(),
        cavity.areas(),
    );
    let n = cavity.len();
    let columns: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|j| -> Result<Vec<f64>> {
            if j % 64 == 0 {
                ctx.check_cancelled()?;
            }
            let mut acc = vec![0.0; spheres.len()];
            let (oj, zj, aj) = (owners[j], exponents[j], areas[j]);
            let rj = spheres[oj].radius;
            let mut by_area = 0.0;
            for i in 0..n {
                if i == j {
                    continue;
                }
                let c = t[i] * (w[j] - w[i]);
                if c == 0.0 {
                    continue;
                }
                let (oi, zi) = (owners[i], exponents[i]);
                let delta = sub3(positions[i], positions[j]);
                let distance = dot3(delta, delta).sqrt();
                let denominator = zi * zi + zj * zj;
                let kappa = zi * zj / denominator.sqrt();
                let gamma = smeared_coulomb_slope(kappa, distance);
                let radial = slope_radial_slope(kappa, distance);
                let by_exponent = slope_exponent_slope(kappa, distance);
                let projection = dot3(normals[j], delta);
                // DA_ij = −γ p a_j. Element i's sphere:
                let dr = dot3(normals[i], delta) / distance;
                let dk = -kappa / spheres[oi].radius * zj * zj / denominator;
                let dp = dot3(normals[j], normals[i]);
                acc[oi] += c * (-(radial * dr + by_exponent * dk) * projection - gamma * dp) * aj;
                // Element j's sphere:
                let dr = -projection / distance;
                let dk = -kappa / rj * zi * zi / denominator;
                acc[oj] += c * (-(radial * dr + by_exponent * dk) * projection + gamma) * aj;
                by_area -= c * gamma * projection;
            }
            // a_j = w_j ρ² F_j.
            acc[oj] += by_area * aj * 2.0 / rj;
            for (sphere, log) in log_switch_radius(cavity, j) {
                acc[sphere] += by_area * aj * log;
            }
            Ok(acc)
        })
        .collect::<Result<_>>()?;
    let mut out = vec![0.0; spheres.len()];
    for column in columns {
        for (o, c) in out.iter_mut().zip(column) {
            *o += c;
        }
    }
    Ok(out)
}

/// The electrostatic sensitivities at one density.
#[derive(Debug, Clone, PartialEq)]
pub struct Electrostatic {
    /// The continuum.
    pub response: Response,
    /// Reaction-field energy `½ Vᵀ Q V`, Hartree.
    pub energy: f64,
    /// Sum of the surface charges.
    pub surface_charge: f64,
    /// `∂E/∂ρ_I` for every sphere, Hartree per Bohr, in sphere order.
    pub radius: Vec<f64>,
    /// `Σ_I ρ_I ∂E/∂ρ_I`, Hartree: the change per unit relative change of
    /// every radius together. For a cavity of `s × r_vdW` spheres it is
    /// `s ∂E/∂s`.
    pub log_scale: f64,
    /// `∂E/∂ε`, Hartree.
    pub epsilon: f64,
}

/// The radius and dielectric sensitivities of the reaction-field energy of
/// `potential` on `solver`'s cavity, at fixed potential.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if `potential` carries no gradient or
/// does not match the cavity; [`QError::Cancelled`] on cancellation.
pub fn electrostatic(
    ctx: &Ctx,
    solver: &SurfaceSolver,
    potential: &SurfacePotential,
) -> Result<Electrostatic> {
    ctx.check_cancelled()?;
    let cavity = solver.cavity();
    if potential.len() != cavity.len() || !potential.has_gradient() {
        return Err(QError::InvalidInput {
            field: "sensitivity.potential".into(),
            message: format!(
                "the potential must have a value and a gradient at each of the {} surface \
                 elements",
                cavity.len()
            ),
        });
    }
    let v = potential.total();
    let field = potential.total_gradient();
    let solution = solver.solve(&v)?;
    let spheres = cavity.spheres();
    let mut radius = vec![0.0; spheres.len()];
    for (k, (owner, normal)) in cavity.owners().iter().zip(cavity.normals()).enumerate() {
        radius[*owner] += solution.charges[k] * dot3(field[k], *normal);
    }
    let s = &solution.coulomb_solve;
    let epsilon = solver.response().epsilon();
    let d_epsilon = match (&solver.response(), &solution.ief) {
        (Response::Conductor { screening, .. }, _) => {
            let f = solver.monopole_factor();
            let surface = coulomb_bilinear(ctx, cavity, s, s)?;
            for (r, b) in radius.iter_mut().zip(surface) {
                *r += 0.5 * f * b;
            }
            let derivative = match screening {
                Screening::Cpcm => 1.0 / (epsilon * epsilon),
                Screening::Cosmo => 1.5 / ((epsilon + 0.5) * (epsilon + 0.5)),
            };
            -0.5 * derivative * v.iter().zip(s).map(|(a, b)| a * b).sum::<f64>()
        }
        (Response::Ief { .. }, Some(parts)) => {
            let surface = coulomb_bilinear(ctx, cavity, s, &parts.unsymmetric)?;
            let residual: Vec<f64> = v.iter().zip(&parts.forward).map(|(a, b)| a - b).collect();
            let layer = layer_bilinear(ctx, cavity, &parts.adjoint, &residual)?;
            for ((r, b), l) in radius.iter_mut().zip(surface).zip(layer) {
                *r += 0.5 * (l - b);
            }
            let derivative = -4.0 * PI / ((epsilon - 1.0) * (epsilon - 1.0));
            0.5 * derivative
                * parts
                    .adjoint
                    .iter()
                    .zip(&parts.forward)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        }
        (Response::Ief { .. }, None) => {
            return Err(QError::Internal {
                location: "solv::sensitivity".into(),
                message: "an IEF-PCM solve returned no IEF vectors".into(),
            });
        }
    };
    let log_scale = radius
        .iter()
        .zip(spheres)
        .map(|(d, sphere)| d * sphere.radius)
        .sum();
    Ok(Electrostatic {
        response: solver.response(),
        energy: solution.energy,
        surface_charge: solution.charges.iter().sum(),
        radius,
        log_scale,
        epsilon: d_epsilon,
    })
}

/// The exposed angle, in radians, of the circle where spheres `k` and `j`
/// intersect: the part of it inside no third sphere. Zero when they do not
/// intersect or one contains the other.
fn exposed_circle_angle(spheres: &[Sphere], k: usize, j: usize) -> f64 {
    let (a, b) = (spheres[k].radius, spheres[j].radius);
    let axis = sub3(spheres[j].centre, spheres[k].centre);
    let d = dot3(axis, axis).sqrt();
    if d >= a + b || d <= (a - b).abs() {
        return 0.0;
    }
    let u = [axis[0] / d, axis[1] / d, axis[2] / d];
    let height = (a * a + d * d - b * b) / (2.0 * d);
    let ring = (a * a - height * height).max(0.0).sqrt();
    if ring == 0.0 {
        return 0.0;
    }
    let centre = [
        spheres[k].centre[0] + height * u[0],
        spheres[k].centre[1] + height * u[1],
        spheres[k].centre[2] + height * u[2],
    ];
    // An orthonormal pair perpendicular to u.
    let helper = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let projection = dot3(helper, u);
    let mut e1 = [
        helper[0] - projection * u[0],
        helper[1] - projection * u[1],
        helper[2] - projection * u[2],
    ];
    let length = dot3(e1, e1).sqrt();
    for value in &mut e1 {
        *value /= length;
    }
    let e2 = [
        u[1] * e1[2] - u[2] * e1[1],
        u[2] * e1[0] - u[0] * e1[2],
        u[0] * e1[1] - u[1] * e1[0],
    ];
    let mut arcs: Vec<[f64; 2]> = Vec::new();
    for (l, sphere) in spheres.iter().enumerate() {
        if l == k || l == j {
            continue;
        }
        let w = sub3(sphere.centre, centre);
        let (wx, wy) = (dot3(w, e1), dot3(w, e2));
        let planar = wx.hypot(wy);
        let base = ring * ring + dot3(w, w) - sphere.radius * sphere.radius;
        if planar <= 1e-14 * a {
            if base < 0.0 {
                return 0.0;
            }
            continue;
        }
        let threshold = base / (2.0 * ring * planar);
        if threshold >= 1.0 {
            continue;
        }
        if threshold <= -1.0 {
            return 0.0;
        }
        let half = threshold.acos();
        let middle = wy.atan2(wx);
        let (mut start, mut end) = (middle - half, middle + half);
        if start < 0.0 {
            start += 2.0 * PI;
            end += 2.0 * PI;
        }
        if end > 2.0 * PI {
            arcs.push([start, 2.0 * PI]);
            arcs.push([0.0, end - 2.0 * PI]);
        } else {
            arcs.push([start, end]);
        }
    }
    if arcs.is_empty() {
        return 2.0 * PI;
    }
    arcs.sort_by(|x, y| x[0].total_cmp(&y[0]).then(x[1].total_cmp(&y[1])));
    let mut buried = 0.0;
    let mut current = arcs[0];
    for arc in &arcs[1..] {
        if arc[0] <= current[1] {
            current[1] = current[1].max(arc[1]);
        } else {
            buried += current[1] - current[0];
            current = *arc;
        }
    }
    buried += current[1] - current[0];
    (2.0 * PI - buried).max(0.0)
}

/// `∂A_k/∂b_j` for hard spheres, row-major (`k` rows, `j` columns), Bohr,
/// given the exposed areas `areas` of the same spheres.
#[must_use]
pub fn area_radius_derivatives(spheres: &[Sphere], areas: &[f64]) -> Vec<f64> {
    let n = spheres.len();
    let mut out = vec![0.0; n * n];
    for k in 0..n {
        let a = spheres[k].radius;
        let mut own = 2.0 * areas[k] / a;
        for j in 0..n {
            if j == k {
                continue;
            }
            let theta = exposed_circle_angle(spheres, k, j);
            if theta == 0.0 {
                continue;
            }
            let b = spheres[j].radius;
            let axis = sub3(spheres[j].centre, spheres[k].centre);
            let d = dot3(axis, axis).sqrt();
            out[k * n + j] = -a * b / d * theta;
            own += theta * (a * a + b * b - d * d) / (2.0 * d);
        }
        out[k * n + k] = own;
    }
    out
}

/// SMD's CDS term and its sensitivities, for explicit CDS radii.
#[derive(Debug, Clone, PartialEq)]
pub struct CdsSensitivity {
    /// `G_CDS`, Hartree.
    pub energy: f64,
    /// Solvent-accessible area of each atom, Bohr².
    pub areas: Vec<f64>,
    /// `σ_k + σ^[M]` of each atom, cal mol⁻¹ Å⁻².
    pub tensions: Vec<f64>,
    /// `∂G_CDS/∂R_k` for each atom's CDS radius, Hartree per Bohr.
    pub radius: Vec<f64>,
    /// `∂G_CDS/∂σ_k`, Hartree per cal mol⁻¹ Å⁻²: the atom's area in Å² times
    /// the unit conversion.
    pub tension: Vec<f64>,
}

/// The CDS term of `mol` in `solvent` with CDS sphere radii `radii` (Bohr,
/// atom order), and its derivatives with respect to every radius and every
/// atomic surface tension.
///
/// # Errors
/// As [`smd::cds_with_radii`].
pub fn cds(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    radii: &[f64],
    settings: sasa::Settings,
) -> Result<CdsSensitivity> {
    let term = smd::cds_with_radii(ctx, mol, solvent, settings, radii)?;
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .zip(radii)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect();
    let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
    let areas: Vec<f64> = term.atoms.iter().map(|a| a.area * per_angstrom2).collect();
    let tensions: Vec<f64> = term
        .atoms
        .iter()
        .map(|a| a.surface_tension + term.molecular_surface_tension)
        .collect();
    let jacobian = area_radius_derivatives(&spheres, &areas);
    let unit = 1e-3 * HARTREE_PER_KCAL_MOL / per_angstrom2;
    let n = mol.len();
    let radius = (0..n)
        .map(|j| {
            (0..n)
                .map(|k| tensions[k] * jacobian[k * n + j])
                .sum::<f64>()
                * unit
        })
        .collect();
    let tension = areas.iter().map(|a| a * unit).collect();
    Ok(CdsSensitivity {
        energy: term.energy,
        areas,
        tensions,
        radius,
        tension,
    })
}

/// How radius errors are grouped into parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Grouping {
    /// One parameter per element of each radius table: every atom of an
    /// element moves together, because the table fits one number for it.
    /// Ids carry no species label, so two species share them.
    #[default]
    PerElement,
    /// One independent parameter per atom, labelled with the species: the
    /// optimistic model in which radius errors do not correlate.
    PerAtom,
}

/// The stated uncertainty model behind a certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyModel {
    /// Relative standard uncertainty of a tabulated radius (electrostatic and
    /// CDS alike). Default [`DEFAULT_RELATIVE_SIGMA`].
    pub relative_sigma: f64,
    /// Relative standard uncertainty of a fallback Coulomb radius. Default
    /// [`radii::FALLBACK_RELATIVE_SIGMA`].
    pub fallback_relative_sigma: f64,
    /// How atoms are grouped into parameters.
    pub grouping: Grouping,
    /// Also evaluate each radius parameter's secant `[ΔG(p+σ) − ΔG(p−σ)]/2σ`
    /// at fixed density, and report how far it is from the derivative.
    /// Costs two surface solves (with the potential integrals) per
    /// electrostatic parameter. Off by default.
    pub secant_check: bool,
}

impl Default for UncertaintyModel {
    fn default() -> Self {
        Self {
            relative_sigma: DEFAULT_RELATIVE_SIGMA,
            fallback_relative_sigma: radii::FALLBACK_RELATIVE_SIGMA,
            grouping: Grouping::PerElement,
            secant_check: false,
        }
    }
}

impl UncertaintyModel {
    fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("uncertainty.relative_sigma", self.relative_sigma),
            (
                "uncertainty.fallback_relative_sigma",
                self.fallback_relative_sigma,
            ),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(QError::InvalidInput {
                    field: field.into(),
                    message: format!("must be finite and non-negative, got {value}"),
                });
            }
        }
        Ok(())
    }
}

/// Which model the certificate is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Model {
    /// C-PCM or COSMO on scaled van der Waals spheres ([`cpcm::run`]).
    Continuum(cpcm::Settings),
    /// SMD, with its element policy ([`smd::run`], or
    /// [`smd::run_with_radii`] with [`radii::smd_radii`] under the fallback).
    Smd {
        /// SMD's settings.
        settings: smd::Settings,
        /// What to do with elements outside SMD's tables.
        elements: ElementPolicy,
    },
    /// SMD with the Coulomb radii of a radius table
    /// ([`smd::run_with_table`]; [`radii::smd_radii_in`] under the
    /// fallback). [`smd::RadiusTable::Smd2009`] is [`Model::Smd`] to the
    /// bit; under [`smd::RadiusTable::Smd18`] bromine's and iodine's radius
    /// parameters are filed under the `smd18` table, every other element's
    /// under `smd`, so they are shared with SMD (2009) species by id.
    SmdTable {
        /// SMD's settings.
        settings: smd::Settings,
        /// What to do with elements outside the table.
        elements: ElementPolicy,
        /// The radius table.
        table: smd::RadiusTable,
    },
}

/// Everything [`run`] needs besides the molecule and its density.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// The model the density was converged in.
    pub model: Model,
    /// The uncertainty model.
    pub uncertainty: UncertaintyModel,
    /// A label for the species, used in per-atom parameter ids.
    pub species: String,
}

/// One atom's radii, sensitivities and uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomTerm {
    /// Atomic number.
    pub z: u32,
    /// Where its radii came from.
    pub source: RadiusSource,
    /// Electrostatic sphere radius, Bohr.
    pub radius: f64,
    /// `∂ΔG/∂ρ` of the electrostatic sphere, Hartree per Bohr.
    pub electrostatic: f64,
    /// CDS sphere radius, Bohr (SMD only).
    pub cds_radius: Option<f64>,
    /// `∂G_CDS/∂R` of the CDS sphere, Hartree per Bohr (SMD only).
    pub cds: Option<f64>,
    /// Relative standard uncertainty applied to its electrostatic radius.
    pub relative_sigma: f64,
}

/// What a parameter of the budget is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterKind {
    /// A radius of the electrostatic cavity.
    ElectrostaticRadius,
    /// A radius of SMD's CDS surface.
    CdsRadius,
    /// An atomic surface tension of SMD's CDS term (fallback atoms only).
    CdsTension,
}

/// One parameter of the budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    /// Identity: species computed with the same model and grouping share it.
    pub id: String,
    /// What it is.
    pub kind: ParameterKind,
    /// What it is, in words.
    pub description: String,
    /// The atoms it acts on.
    pub atoms: Vec<usize>,
    /// Its value: a radius in Bohr, or a surface tension in cal mol⁻¹ Å⁻².
    pub value: f64,
    /// Its standard uncertainty, in the same units.
    pub sigma: f64,
    /// `∂ΔG/∂p`, Hartree per unit of the parameter.
    pub sensitivity: f64,
    /// `sensitivity × sigma`, Hartree, signed: where `ΔG` moves when the
    /// parameter sits one standard uncertainty high.
    pub effect: f64,
    /// With [`UncertaintyModel::secant_check`]: the secant
    /// `[ΔG(p+σ) − ΔG(p−σ)]/2σ` at fixed density, Hartree per unit.
    pub secant: Option<f64>,
}

/// A signed error source, field for field `qemicore_uq::propagate::Source`.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedSource {
    /// Identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: TermKind,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// Coverage, where calibrated; `None` here.
    pub coverage: Option<f64>,
    /// Signed deviation at the parameter's upper extreme, Hartree.
    pub at_upper: f64,
    /// Signed deviation at its lower extreme, Hartree.
    pub at_lower: f64,
}

/// The solvation certificate of one species.
#[derive(Debug, Clone, PartialEq)]
pub struct Certificate {
    /// Model name: `cpcm`, `cosmo`, `smd/iefpcm` or `smd/cpcm`.
    pub model: String,
    /// The species label.
    pub species: String,
    /// The electrostatic sensitivities.
    pub electrostatic: Electrostatic,
    /// SMD's CDS term and its sensitivities.
    pub cds: Option<CdsSensitivity>,
    /// Per atom, in atom order.
    pub atoms: Vec<AtomTerm>,
    /// The budget's parameters, in order of first appearance.
    pub parameters: Vec<Parameter>,
    /// For a scaled van der Waals cavity, `∂ΔG/∂s` with respect to the
    /// scale factor, Hartree.
    pub scale_derivative: Option<f64>,
    /// First-order standard uncertainty of `ΔG_solv` from the parameters,
    /// combined in quadrature, Hartree.
    pub sigma: f64,
    /// With [`UncertaintyModel::secant_check`]: the same combination of the
    /// secant effects, Hartree. A value far from [`Certificate::sigma`] says
    /// the energy is not linear in the radii over one standard uncertainty,
    /// and the first-order number should not be trusted.
    pub secant_sigma: Option<f64>,
    /// The uncertainty model used.
    pub uncertainty: UncertaintyModel,
}

impl Certificate {
    /// The parameter with the largest effect.
    #[must_use]
    pub fn dominant(&self) -> Option<&Parameter> {
        self.parameters
            .iter()
            .max_by(|a, b| a.effect.abs().total_cmp(&b.effect.abs()))
    }

    /// The radius term as a typed error term: symmetric, `sigma` on both
    /// sides, heuristic. `TermKind::Method` is the nearest kind the schema
    /// has for a model parameter.
    #[must_use]
    pub fn error_term(&self) -> ErrorTerm {
        ErrorTerm {
            kind: TermKind::Method,
            minus: self.sigma,
            plus: self.sigma,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            source: Some(format!(
                "solvation cavity radii, first order ({} parameters, {:.0}% relative \
                 uncertainty per tabulated radius)",
                self.parameters.len(),
                100.0 * self.uncertainty.relative_sigma
            )),
            calibration: None,
        }
    }

    /// The parameters as signed sources for linear propagation. Distinct ids
    /// are independent by construction, so combine them in quadrature.
    #[must_use]
    pub fn sources(&self) -> Vec<SignedSource> {
        self.parameters
            .iter()
            .map(|p| SignedSource {
                id: p.id.clone(),
                kind: TermKind::Method,
                basis: ConfidenceBasis::Heuristic,
                coverage: None,
                at_upper: p.effect,
                at_lower: -p.effect,
            })
            .collect()
    }
}

fn symbol(z: u32) -> String {
    qemicore_mol::element::symbol(z).map_or_else(|_| format!("Z{z}"), str::to_string)
}

/// Accumulates parameters by id, in order of first appearance.
struct Ledger<'a> {
    grouping: Grouping,
    species: &'a str,
    parameters: Vec<Parameter>,
}

impl Ledger<'_> {
    #[allow(
        clippy::too_many_arguments,
        reason = "one parameter's every attribute, named at the call site"
    )]
    fn add(
        &mut self,
        kind: ParameterKind,
        table: &str,
        what: &str,
        atom: usize,
        z: u32,
        value: f64,
        sigma: f64,
        sensitivity: f64,
    ) {
        let element = symbol(z);
        let id = match self.grouping {
            Grouping::PerElement => format!("solvation/{table}/{what}/{element}"),
            Grouping::PerAtom => {
                format!(
                    "solvation/{table}/{what}/{element}/{}/atom{atom}",
                    self.species
                )
            }
        };
        if let Some(existing) = self.parameters.iter_mut().find(|p| p.id == id) {
            existing.atoms.push(atom);
            existing.sensitivity += sensitivity;
            existing.effect = existing.sensitivity * existing.sigma;
            return;
        }
        self.parameters.push(Parameter {
            description: format!("{what} of {element} in the {table} table"),
            id,
            kind,
            atoms: vec![atom],
            value,
            sigma,
            sensitivity,
            effect: sensitivity * sigma,
            secant: None,
        });
    }
}

/// The solvation certificate of `mol` for the density `density` converged
/// in `request.model`.
///
/// Rebuilds the model's cavity, evaluates the solute's potential and field
/// on it, and differentiates. The density must be the one the model's SCF
/// converged; at any other the numbers are derivatives of a reaction-field
/// energy, but not of a solvation free energy.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an invalid uncertainty model, solvent
/// or cavity; [`QError::Unsupported`] for an element the model refuses
/// (SMD's default) or a surface beyond the solver's ceiling; the integral
/// layer's refusals; [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    request: &Request,
) -> Result<Certificate> {
    let ctx = ctx.child("solvation-sensitivity");
    ctx.check_cancelled()?;
    let model = request.uncertainty;
    model.validate()?;
    let ledger = Ledger {
        grouping: model.grouping,
        species: &request.species,
        parameters: Vec::new(),
    };
    let inputs = Inputs {
        mol,
        basis,
        density,
        request,
    };
    match request.model {
        Model::Continuum(settings) => certify_continuum(&ctx, &inputs, settings, ledger),
        Model::Smd { settings, elements } => certify_smd(
            &ctx,
            &inputs,
            settings,
            (elements, smd::RadiusTable::Smd2009),
            ledger,
        ),
        Model::SmdTable {
            settings,
            elements,
            table,
        } => certify_smd(&ctx, &inputs, settings, (elements, table), ledger),
    }
}

/// The molecule, density and request a certificate is for.
struct Inputs<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    density: &'a Density<'a>,
    request: &'a Request,
}

fn certify_continuum(
    ctx: &Ctx,
    inputs: &Inputs<'_>,
    settings: cpcm::Settings,
    mut ledger: Ledger<'_>,
) -> Result<Certificate> {
    let Inputs {
        mol,
        basis,
        density,
        request,
    } = *inputs;
    let model = request.uncertainty;
    let scale = settings.cavity.radius_scale;
    let spheres = cavity::spheres_of(mol, scale)?;
    let surface = cavity::from_spheres(ctx, &spheres, settings.cavity.frequency)?;
    let response = Response::Conductor {
        screening: settings.screening,
        epsilon: settings.epsilon,
    };
    let frequency = settings.cavity.frequency;
    let electrostatic = differentiate(ctx, mol, basis, density, surface, response)?;
    let table = format!("vdw-x{scale}");
    let mut atoms = Vec::with_capacity(mol.len());
    for (index, ((atom, sphere), d)) in mol
        .atoms
        .iter()
        .zip(&spheres)
        .zip(&electrostatic.radius)
        .enumerate()
    {
        ledger.add(
            ParameterKind::ElectrostaticRadius,
            &table,
            "radius",
            index,
            atom.z,
            sphere.radius,
            model.relative_sigma * sphere.radius,
            *d,
        );
        atoms.push(AtomTerm {
            z: atom.z,
            source: RadiusSource::VanDerWaals,
            radius: sphere.radius,
            electrostatic: *d,
            cds_radius: None,
            cds: None,
            relative_sigma: model.relative_sigma,
        });
    }
    let scale_derivative = Some(electrostatic.log_scale / scale);
    if model.secant_check {
        let radii: Vec<f64> = spheres.iter().map(|s| s.radius).collect();
        let probe = Probe {
            mol,
            basis,
            density,
            frequency,
            response,
            electrostatic: &radii,
            cds: None,
        };
        probe.secants(ctx, &mut ledger.parameters)?;
    }
    Ok(finish(
        settings.screening.name().to_string(),
        request,
        electrostatic,
        None,
        atoms,
        ledger.parameters,
        scale_derivative,
    ))
}

fn certify_smd(
    ctx: &Ctx,
    inputs: &Inputs<'_>,
    settings: smd::Settings,
    (elements, radius_table): (ElementPolicy, smd::RadiusTable),
    mut ledger: Ledger<'_>,
) -> Result<Certificate> {
    let Inputs {
        mol,
        basis,
        density,
        request,
    } = *inputs;
    let model = request.uncertainty;
    let solvent = settings.solvent;
    let radii = radii::smd_radii_in(mol, &solvent, elements, radius_table)?;
    let coulomb: Vec<f64> = radii.iter().map(|r| r.coulomb).collect();
    let cds_radii: Vec<f64> = radii.iter().map(|r| r.cds).collect();
    let cds_terms = cds(ctx, mol, &solvent, &cds_radii, settings.areas)?;
    let surface = cavity::from_spheres(ctx, &spheres_at(mol, &coulomb), settings.frequency)?;
    let epsilon = solvent.epsilon();
    let response = match settings.electrostatics {
        Electrostatics::Iefpcm => Response::Ief { epsilon },
        Electrostatics::Cpcm => Response::Conductor {
            screening: Screening::Cpcm,
            epsilon,
        },
    };
    let electrostatic = differentiate(ctx, mol, basis, density, surface, response)?;
    let tension_sigma = radii::fallback_tension_sigma(&solvent);
    let mut atoms = Vec::with_capacity(mol.len());
    for (index, (atom, r)) in mol.atoms.iter().zip(&radii).enumerate() {
        let fallback = r.source == RadiusSource::Fallback;
        let relative = if fallback {
            model.fallback_relative_sigma
        } else {
            model.relative_sigma
        };
        let d = electrostatic.radius[index];
        let d_cds = cds_terms.radius[index];
        let table = table_of(r.source);
        ledger.add(
            ParameterKind::ElectrostaticRadius,
            table,
            "coulomb-radius",
            index,
            atom.z,
            r.coulomb,
            relative * r.coulomb,
            d,
        );
        ledger.add(
            ParameterKind::CdsRadius,
            table,
            "cds-radius",
            index,
            atom.z,
            r.cds,
            model.relative_sigma * r.cds,
            d_cds,
        );
        if fallback {
            ledger.add(
                ParameterKind::CdsTension,
                "smd-fallback",
                "cds-tension",
                index,
                atom.z,
                0.0,
                tension_sigma,
                cds_terms.tension[index],
            );
        }
        atoms.push(AtomTerm {
            z: atom.z,
            source: r.source,
            radius: r.coulomb,
            electrostatic: d,
            cds_radius: Some(r.cds),
            cds: Some(d_cds),
            relative_sigma: relative,
        });
    }
    if model.secant_check {
        let probe = Probe {
            mol,
            basis,
            density,
            frequency: settings.frequency,
            response,
            electrostatic: &coulomb,
            cds: Some((&solvent, &cds_radii, settings.areas)),
        };
        probe.secants(ctx, &mut ledger.parameters)?;
    }
    Ok(finish(
        format!("smd/{}", settings.electrostatics.name()),
        request,
        electrostatic,
        Some(cds_terms),
        atoms,
        ledger.parameters,
        None,
    ))
}

/// The table an SMD radius parameter is filed under: SMD18's bromine and
/// iodine under `smd18`, the fallback under `smd-fallback`, every other
/// atom under `smd` (shared with SMD (2009) species by id).
fn table_of(source: RadiusSource) -> &'static str {
    match source {
        RadiusSource::Fallback => "smd-fallback",
        RadiusSource::Smd18 => "smd18",
        _ => "smd",
    }
}

/// One sphere per atom, centred on it, of the given radii (Bohr).
fn spheres_at(mol: &Molecule, radii: &[f64]) -> Vec<Sphere> {
    mol.atoms
        .iter()
        .zip(radii)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect()
}

fn differentiate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    surface: Cavity,
    response: Response,
) -> Result<Electrostatic> {
    let potential = SurfacePotential::quantum(ctx, mol, basis, density, &surface, true)?;
    let solver = SurfaceSolver::new(ctx, surface, response)?;
    electrostatic(ctx, &solver, &potential)
}

fn finish(
    model: String,
    request: &Request,
    electrostatic: Electrostatic,
    cds: Option<CdsSensitivity>,
    atoms: Vec<AtomTerm>,
    parameters: Vec<Parameter>,
    scale_derivative: Option<f64>,
) -> Certificate {
    let sigma = parameters
        .iter()
        .map(|p| p.effect * p.effect)
        .sum::<f64>()
        .sqrt();
    let secant_sigma = parameters
        .iter()
        .map(|p| p.secant.map(|s| (s * p.sigma).powi(2)))
        .sum::<Option<f64>>()
        .map(f64::sqrt);
    Certificate {
        model,
        species: request.species.clone(),
        electrostatic,
        cds,
        atoms,
        parameters,
        scale_derivative,
        sigma,
        secant_sigma,
        uncertainty: request.uncertainty,
    }
}

/// What a fixed-density re-evaluation needs.
struct Probe<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    density: &'a Density<'a>,
    frequency: u32,
    response: Response,
    electrostatic: &'a [f64],
    cds: Option<(&'a Solvent, &'a [f64], sasa::Settings)>,
}

impl Probe<'_> {
    fn electrostatic_energy(&self, ctx: &Ctx, radii: &[f64]) -> Result<f64> {
        let surface = cavity::from_spheres(ctx, &spheres_at(self.mol, radii), self.frequency)?;
        let potential =
            SurfacePotential::quantum(ctx, self.mol, self.basis, self.density, &surface, false)?;
        let solver = SurfaceSolver::new(ctx, surface, self.response)?;
        Ok(solver.solve(&potential.total())?.energy)
    }

    /// Fill every parameter's secant at fixed density. Radii of one
    /// parameter's atoms move together by `±σ`; a surface tension enters
    /// linearly, so its secant is its derivative.
    fn secants(&self, ctx: &Ctx, parameters: &mut [Parameter]) -> Result<()> {
        for parameter in parameters.iter_mut() {
            if parameter.sigma == 0.0 {
                parameter.secant = Some(parameter.sensitivity);
                continue;
            }
            let shifted = |base: &[f64], sign: f64| -> Vec<f64> {
                let mut out = base.to_vec();
                for atom in &parameter.atoms {
                    out[*atom] += sign * parameter.sigma;
                }
                out
            };
            let (up, down) = match parameter.kind {
                ParameterKind::ElectrostaticRadius => (
                    self.electrostatic_energy(ctx, &shifted(self.electrostatic, 1.0))?,
                    self.electrostatic_energy(ctx, &shifted(self.electrostatic, -1.0))?,
                ),
                ParameterKind::CdsRadius => {
                    let Some((solvent, radii, areas)) = self.cds else {
                        continue;
                    };
                    (
                        smd::cds_with_radii(ctx, self.mol, solvent, areas, &shifted(radii, 1.0))?
                            .energy,
                        smd::cds_with_radii(ctx, self.mol, solvent, areas, &shifted(radii, -1.0))?
                            .energy,
                    )
                }
                ParameterKind::CdsTension => {
                    parameter.secant = Some(parameter.sensitivity);
                    continue;
                }
            };
            parameter.secant = Some((up - down) / (2.0 * parameter.sigma));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::smeared_coulomb;
    use crate::cpcm::SoluteCharge;

    fn spheres() -> Vec<Sphere> {
        vec![
            Sphere {
                centre: [0.0, 0.0, 0.0],
                radius: 2.6,
            },
            Sphere {
                centre: [0.0, 1.9, 1.5],
                radius: 2.1,
            },
            Sphere {
                centre: [0.3, -1.8, 1.2],
                radius: 1.9,
            },
        ]
    }

    fn solute() -> Vec<SoluteCharge> {
        vec![
            SoluteCharge {
                position: [0.0, 0.0, 0.1],
                charge: -0.8,
            },
            SoluteCharge {
                position: [0.0, 1.6, 1.3],
                charge: 0.45,
            },
            SoluteCharge {
                position: [0.2, -1.5, 1.0],
                charge: 0.65,
            },
        ]
    }

    fn classical_energy(spheres: &[Sphere], response: Response, frequency: u32) -> Electrostatic {
        let ctx = Ctx::new();
        let surface = cavity::from_spheres(&ctx, spheres, frequency).unwrap();
        let potential = SurfacePotential::classical(&surface, &solute()).unwrap();
        let solver = SurfaceSolver::new(&ctx, surface, response).unwrap();
        electrostatic(&ctx, &solver, &potential).unwrap()
    }

    #[test]
    fn the_kernel_derivatives_are_derivatives_of_the_implemented_kernels() {
        for kappa in [0.7, 1.3, 2.9] {
            for r in [0.05, 0.3, 0.38, 0.4, 1.0, 2.2, 4.0, 7.0] {
                let h = 1e-5 * r;
                let radial = (smeared_coulomb_slope(kappa, r + h)
                    - smeared_coulomb_slope(kappa, r - h))
                    / (2.0 * h);
                let analytic = slope_radial_slope(kappa, r);
                assert!(
                    (radial - analytic).abs() < 1e-6 * analytic.abs().max(1e-3),
                    "κ {kappa} r {r}: {radial:e} vs {analytic:e}"
                );
                let hk = 1e-4 * kappa;
                let g = |k: f64| smeared_coulomb_slope(k, r);
                let by_kappa = (8.0 * (g(kappa + hk) - g(kappa - hk))
                    - (g(kappa + 2.0 * hk) - g(kappa - 2.0 * hk)))
                    / (12.0 * hk);
                let analytic = slope_exponent_slope(kappa, r);
                assert!(
                    (by_kappa - analytic).abs() < 1e-6 * analytic.abs() + 1e-10,
                    "κ {kappa} r {r}: {by_kappa:e} vs {analytic:e}"
                );
                let e = |k: f64| smeared_coulomb(k, r);
                let kernel = (8.0 * (e(kappa + hk) - e(kappa - hk))
                    - (e(kappa + 2.0 * hk) - e(kappa - 2.0 * hk)))
                    / (12.0 * hk);
                let analytic = kernel_exponent_slope(kappa, r);
                assert!(
                    (kernel - analytic).abs() < 1e-7 * analytic.abs() + 1e-10,
                    "κ {kappa} r {r}: {kernel:e} vs {analytic:e}"
                );
            }
        }
    }

    /// A charge at the centre of one sphere: every length of the discretised
    /// problem scales with the radius, so the discretised energy is exactly
    /// `c/R` and its derivative exactly `−E/R`, for both solvers — and Born's
    /// closed form `∂E/∂R = (1 − 1/ε) q²/(2R²)` to the discretisation error.
    #[test]
    fn the_born_ion_has_its_exact_radius_derivative() {
        let ctx = Ctx::new();
        let (radius, charge, epsilon) = (2.7, -1.0, 78.39);
        for response in [
            Response::Conductor {
                screening: Screening::Cpcm,
                epsilon,
            },
            Response::Ief { epsilon },
        ] {
            let surface = cavity::from_spheres(
                &ctx,
                &[Sphere {
                    centre: [0.1, -0.2, 0.3],
                    radius,
                }],
                4,
            )
            .unwrap();
            let potential = SurfacePotential::classical(
                &surface,
                &[SoluteCharge {
                    position: [0.1, -0.2, 0.3],
                    charge,
                }],
            )
            .unwrap();
            let solver = SurfaceSolver::new(&ctx, surface, response).unwrap();
            let result = electrostatic(&ctx, &solver, &potential).unwrap();
            let exact_discrete = -result.energy / radius;
            assert!(
                (result.radius[0] - exact_discrete).abs() < 1e-11 * exact_discrete.abs(),
                "{}: {} vs {exact_discrete}",
                response.name(),
                result.radius[0]
            );
            let born = (1.0 - 1.0 / epsilon) * charge * charge / (2.0 * radius * radius);
            assert!(
                (result.radius[0] - born).abs() < 5e-4 * born,
                "{}: {} vs Born {born}",
                response.name(),
                result.radius[0]
            );
            assert!((result.log_scale + result.energy).abs() < 1e-11 * result.energy.abs());
        }
    }

    #[test]
    fn radius_and_dielectric_derivatives_match_central_differences() {
        let responses = [
            Response::Conductor {
                screening: Screening::Cpcm,
                epsilon: 36.6,
            },
            Response::Conductor {
                screening: Screening::Cosmo,
                epsilon: 4.7,
            },
            Response::Ief { epsilon: 4.7 },
        ];
        for response in responses {
            let base = classical_energy(&spheres(), response, 3);
            for sphere in 0..3 {
                let h = 1e-4;
                let mut plus = spheres();
                plus[sphere].radius += h;
                let mut minus = spheres();
                minus[sphere].radius -= h;
                let numerical = (classical_energy(&plus, response, 3).energy
                    - classical_energy(&minus, response, 3).energy)
                    / (2.0 * h);
                assert!(
                    (numerical - base.radius[sphere]).abs()
                        < 2e-7 * base.radius[sphere].abs().max(1e-3),
                    "{} sphere {sphere}: {numerical:e} by differences, {:e} analytically",
                    response.name(),
                    base.radius[sphere]
                );
            }
            let step = 1e-3 * response.epsilon();
            let shifted = |delta: f64| match response {
                Response::Conductor { screening, epsilon } => Response::Conductor {
                    screening,
                    epsilon: epsilon + delta,
                },
                Response::Ief { epsilon } => Response::Ief {
                    epsilon: epsilon + delta,
                },
            };
            let numerical = (classical_energy(&spheres(), shifted(step), 3).energy
                - classical_energy(&spheres(), shifted(-step), 3).energy)
                / (2.0 * step);
            assert!(
                (numerical - base.epsilon).abs() < 1e-6 * base.epsilon.abs(),
                "{} ε: {numerical:e} vs {:e}",
                response.name(),
                base.epsilon
            );
        }
    }

    #[test]
    fn area_derivatives_match_differences_of_the_slicing_quadrature() {
        let ctx = Ctx::new();
        let settings = sasa::Settings { slices: 200_000 };
        let base = spheres();
        let areas = sasa::exposed_areas(&ctx, &base, settings).unwrap();
        let jacobian = area_radius_derivatives(&base, &areas);
        for j in 0..3 {
            let h = 1e-3;
            let mut plus = base.clone();
            plus[j].radius += h;
            let mut minus = base.clone();
            minus[j].radius -= h;
            let up = sasa::exposed_areas(&ctx, &plus, settings).unwrap();
            let down = sasa::exposed_areas(&ctx, &minus, settings).unwrap();
            for k in 0..3 {
                let numerical = (up[k] - down[k]) / (2.0 * h);
                let analytic = jacobian[k * 3 + j];
                assert!(
                    (numerical - analytic).abs() < 1e-4 * analytic.abs().max(1.0),
                    "dA_{k}/db_{j}: {numerical} vs {analytic}"
                );
            }
        }
        // Two spheres: the closed-form zone, both derivatives by hand.
        let (a, b, d) = (2.0_f64, 1.5_f64, 2.5_f64);
        let pair = [
            Sphere {
                centre: [0.0; 3],
                radius: a,
            },
            Sphere {
                centre: [0.0, 0.0, d],
                radius: b,
            },
        ];
        let height = (a * a + d * d - b * b) / (2.0 * d);
        let area = 2.0 * PI * a * (a + height);
        let jacobian = area_radius_derivatives(&pair, &[area, 0.0]);
        // A = 2πa(a + z), z = (a² + d² − b²)/(2d): ∂A/∂a = 4πa + 2πz + 2πa²/d.
        let own = 4.0 * PI * a + 2.0 * PI * height + 2.0 * PI * a * a / d;
        assert!(
            (jacobian[0] - own).abs() < 1e-12,
            "{} vs {own}",
            jacobian[0]
        );
        assert!((jacobian[1] + 2.0 * PI * a * b / d).abs() < 1e-12);
    }
}
