//! Electronegativity-equilibration (EEQ) atomic charges, the 2019
//! parametrization D4 uses.
//!
//! ```text
//! E(q) = Σ_i q_i (−χ_i + κ_i CN′_i/√(CN′_i + 10⁻¹⁴)) ... minimised under Σ q = Q:
//! [ A  1 ] [q]   [x]      A_ij = erf(γ_ij r_ij)/r_ij,  γ_ij = 1/√(R_i² + R_j²)
//! [ 1ᵀ 0 ] [λ] = [Q],     A_ii = η_i + √(2/π)/R_i
//! x_i = −χ_i + κ_i CN′_i/√(CN′_i + 10⁻¹⁴)
//! CN_i = Σ_j ½ erfc(7.5 (r_ij − R^cov_ij)/R^cov_ij),   r_ij ≤ 25 Bohr
//! CN′_i = ln(1 + e⁸) − ln(1 + e^{8 − CN_i})
//! ```
//!
//! with the D3 covalent radii (4/3 of Pyykkö–Atsumi) in `R^cov_ij`. Every
//! constant (the 25 Bohr cutoff, the steepness 7.5, the cap 8, the
//! regulariser) was read from multicharge v0.5.0 (`param.f90`,
//! `model/eeq.f90`, `model/type.F90`) and mctc-lib v0.6.1
//! (`ncoord/erf.f90`, `ncoord/type.f90`); the per-element χ, η, κ and R come
//! from `data/dispersion/eeq2019.txt`.
//!
//! The bordered system is solved by LU with partial pivoting, serially. The
//! derivative of the charges is never formed: a consumer that needs
//! `Σ_i (∂E/∂q_i) ∂q_i/∂R` solves one more system for the adjoint
//! `λ = A⁻¹ ∂E/∂q` and contracts it with the explicit derivatives of `A`
//! and `x` (`add_charge_gradient`), which is exact and `O(N²)`.

use super::d3::{Species, difference, distance2};
use super::data::EeqElement;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Atom;
use qemicore_tensor::special::erfc;

/// Pair cutoff of the EEQ coordination number, Bohr (`new_eeq2019_model`).
const CN_CUTOFF: f64 = 25.0;
/// Steepness of the error-function counting (`cn_exp` of `new_eeq2019_model`).
const CN_STEEPNESS: f64 = 7.5;
/// Cap of the coordination number (`cn_max` of `new_eeq2019_model`).
const CN_MAX: f64 = 8.0;
/// Regulariser in `√(CN + reg)` (`get_xvec` in `model/eeq.f90`).
const REGULARISER: f64 = 1.0e-14;

/// EEQ charges and the quantities they were built from.
#[derive(Debug, Clone, PartialEq)]
pub struct Charges {
    /// Atomic partial charges; they sum to the total charge.
    pub charges: Vec<f64>,
    /// The capped coordination numbers `CN′`.
    pub coordination_numbers: Vec<f64>,
    /// The electrostatic EEQ energy `Σ_i q_i (½ (A q)_i − x_i)`, Hartree.
    pub energy: f64,
}

/// `erf(y)` through the Boys function, accurate in relative terms at small
/// arguments: `F₀(y²) = √π erf(y)/(2y)`.
pub(super) fn erf(y: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    2.0 * y / std::f64::consts::PI.sqrt() * qemicore_ints::boys::boys_f0(y * y)
}

/// `½ erfc(k (r − rc)/rc)` and its derivative with respect to `r`.
pub(super) fn erf_count(k: f64, rc: f64, r: f64) -> (f64, f64) {
    let y = k * (r - rc) / rc;
    (
        0.5 * erfc(y),
        -k / (std::f64::consts::PI.sqrt() * rc) * (-y * y).exp(),
    )
}

/// The solved system, kept for the adjoint.
pub(super) struct Solution {
    /// Charges.
    pub(super) q: Vec<f64>,
    /// Capped coordination numbers.
    pub(super) cn: Vec<f64>,
    /// `∂x_i/∂CN_i` through the cap.
    pub(super) dx_dcn: Vec<f64>,
    /// The right-hand side.
    x: Vec<f64>,
    /// The Coulomb block, row-major `n × n`, for the energy.
    coulomb: Vec<f64>,
    /// LU factors of the bordered matrix, row-major `(n+1)²`, and pivots.
    lu: Vec<f64>,
    pivots: Vec<usize>,
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "dispersion.eeq".into(),
        message: message.into(),
    }
}

fn lu_factor(ctx: &Ctx, a: &mut [f64], m: usize) -> Result<Vec<usize>> {
    let scale = a.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    let mut pivots = vec![0; m];
    for k in 0..m {
        ctx.check_cancelled()?;
        let (p, best) = (k..m)
            .map(|i| (i, a[i * m + k].abs()))
            .fold((k, -1.0), |acc, x| if x.1 > acc.1 { x } else { acc });
        if best <= 1e-14 * scale {
            return Err(numeric("the bordered EEQ matrix is singular"));
        }
        pivots[k] = p;
        if p != k {
            for j in 0..m {
                a.swap(k * m + j, p * m + j);
            }
        }
        let pivot = a[k * m + k];
        for i in k + 1..m {
            let f = a[i * m + k] / pivot;
            a[i * m + k] = f;
            for j in k + 1..m {
                a[i * m + j] -= f * a[k * m + j];
            }
        }
    }
    Ok(pivots)
}

fn lu_solve(lu: &[f64], pivots: &[usize], b: &mut [f64]) {
    let m = pivots.len();
    for (k, &p) in pivots.iter().enumerate() {
        b.swap(k, p);
    }
    for i in 0..m {
        for j in 0..i {
            b[i] -= lu[i * m + j] * b[j];
        }
    }
    for i in (0..m).rev() {
        for j in i + 1..m {
            b[i] -= lu[i * m + j] * b[j];
        }
        b[i] /= lu[i * m + i];
    }
}

fn gamma(p: &[EeqElement], i: usize, j: usize) -> f64 {
    1.0 / (p[i].rad * p[i].rad + p[j].rad * p[j].rad).sqrt()
}

/// Solve the EEQ system for atoms already validated by the caller.
pub(super) fn solve(
    ctx: &Ctx,
    atoms: &[Atom],
    total_charge: f64,
    species: &[Species],
    parameters: &[EeqElement],
) -> Result<Solution> {
    let n = atoms.len();
    let m = n + 1;
    let mut raw = vec![0.0; n];
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            if r2 > CN_CUTOFF * CN_CUTOFF {
                continue;
            }
            let (f, _) = erf_count(CN_STEEPNESS, species[i].rcov + species[j].rcov, r2.sqrt());
            raw[i] += f;
            raw[j] += f;
        }
    }
    let mut cn = vec![0.0; n];
    let mut dx_dcn = vec![0.0; n];
    let mut x = vec![0.0; m];
    for i in 0..n {
        let capped = (1.0 + CN_MAX.exp()).ln() - (1.0 + (CN_MAX - raw[i]).exp()).ln();
        let dcap = CN_MAX.exp() / (CN_MAX.exp() + raw[i].exp());
        let s = capped + REGULARISER;
        cn[i] = capped;
        x[i] = -parameters[i].chi + parameters[i].kcnchi * capped / s.sqrt();
        dx_dcn[i] =
            parameters[i].kcnchi * (capped + 2.0 * REGULARISER) / (2.0 * s * s.sqrt()) * dcap;
    }
    x[n] = total_charge;
    let mut a = vec![0.0; m * m];
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r = distance2(atoms, i, j).sqrt();
            let v = erf(gamma(parameters, i, j) * r) / r;
            a[i * m + j] = v;
            a[j * m + i] = v;
        }
        a[i * m + i] = parameters[i].eta + (2.0 / std::f64::consts::PI).sqrt() / parameters[i].rad;
        a[i * m + n] = 1.0;
        a[n * m + i] = 1.0;
    }
    let coulomb: Vec<f64> = (0..n).flat_map(|i| a[i * m..i * m + n].to_vec()).collect();
    let pivots = lu_factor(ctx, &mut a, m)?;
    let mut q = x.clone();
    lu_solve(&a, &pivots, &mut q);
    q.truncate(n);
    if q.iter().any(|v| !v.is_finite()) {
        return Err(numeric("non-finite EEQ charges"));
    }
    Ok(Solution {
        q,
        cn,
        dx_dcn,
        x,
        coulomb,
        lu: a,
        pivots,
    })
}

impl Solution {
    /// `Σ_i q_i (½ (A q)_i − x_i)`.
    pub(super) fn energy(&self) -> f64 {
        let n = self.q.len();
        let mut e = 0.0;
        for i in 0..n {
            let aq: f64 = (0..n).map(|j| self.coulomb[i * n + j] * self.q[j]).sum();
            e += self.q[i] * (0.5 * aq - self.x[i]);
        }
        e
    }
}

/// Add `Σ_i (∂E/∂q_i) (∂q_i/∂R)` to `gradient` through the adjoint system.
pub(super) fn add_charge_gradient(
    ctx: &Ctx,
    atoms: &[Atom],
    species: &[Species],
    parameters: &[EeqElement],
    solution: &Solution,
    de_dq: &[f64],
    gradient: &mut [[f64; 3]],
) -> Result<()> {
    let n = atoms.len();
    let mut lambda = de_dq.to_vec();
    lambda.push(0.0);
    lu_solve(&solution.lu, &solution.pivots, &mut lambda);
    let q = &solution.q;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            let r = r2.sqrt();
            let g = gamma(parameters, i, j);
            let da =
                2.0 * g / std::f64::consts::PI.sqrt() * (-g * g * r2).exp() / r - erf(g * r) / r2;
            let mut scale = -(lambda[i] * q[j] + lambda[j] * q[i]) * da;
            if r2 <= CN_CUTOFF * CN_CUTOFF {
                let (_, dcount) = erf_count(CN_STEEPNESS, species[i].rcov + species[j].rcov, r);
                scale += (lambda[i] * solution.dx_dcn[i] + lambda[j] * solution.dx_dcn[j]) * dcount;
            }
            let v = difference(atoms, i, j);
            for k in 0..3 {
                gradient[i][k] += scale * v[k] / r;
                gradient[j][k] -= scale * v[k] / r;
            }
        }
    }
    Ok(())
}
