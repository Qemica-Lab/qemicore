//! O1NumHess: a full seminumerical Hessian from a size-independent number of
//! gradients, following Wang, Luo, Wang and Liu (arXiv:2508.07544, 2025).
//!
//! # The idea
//!
//! Blocks of the Hessian that couple distant atom groups have low numerical
//! rank even when they are not small ("off-diagonal low rank", ODLR). So a
//! Hessian does not need `3N` independent probes: a displacement that moves
//! many well-separated local regions at once probes all of them together,
//! because the far-range couplings it would confuse are either negligible or
//! low-rank and recoverable afterwards. The method therefore
//!
//! 1. builds a **deterministic** displacement set — three translations and
//!    three rotations (free: their gradients follow from the reference
//!    gradient), a breathing mode (the only double-sided difference), then
//!    repeatedly a global direction assembled from every atom's stiffest
//!    *local* mode of a model Hessian, each projected off what is already
//!    probed, until no new direction remains;
//! 2. fits a **local Hessian** to those gradients by least squares, with
//!    far-range atom pairs fixed at zero and middle-range pairs damped by a
//!    distance penalty;
//! 3. adds a **low-rank correction** that restores agreement with the scaled
//!    gradients and re-symmetrizes, iterated to convergence;
//! 4. probes any **negative-curvature** directions closest to zero once more,
//!    to suppress spurious imaginary modes, and refits.
//!
//! The paper reports gradient counts saturating near 100 (maximum 124) for
//! host–guest complexes against `6N` for central differences, frequency
//! errors mostly under 5 cm⁻¹, and errors roughly twice those of
//! conventional differences.
//!
//! # Equations, as implemented
//!
//! With unit directions `Δ` (columns) and responses `G ≈ HΔ`:
//!
//! ```text
//! local:      min_{H = Hᵀ, H_far = 0}  ‖G − HΔ‖² + λ ‖W∘H‖²,
//!             W_ij = max(0, r_ij − R_i − R_j − Δr₁)^β
//!             ⇔ sym(H ΔΔᵀ) + λ W²∘H = sym(G Δᵀ)       (solved by CG)
//! correction: H ← sym(H + (G_s − H Δ_s) Δ_sᵀ),   column scale ε / max(ε, ‖g_j‖)
//! rotations:  H (n × (x − c)) = n × g₀
//! ```
//!
//! # Where this implementation departs from the preprint, and why
//!
//! - **Radii.** The paper uses UFF van der Waals radii for the near/far
//!   cutoffs; this crate vendors the Bondi/Mantina/Alvarez set
//!   ([`qemicore_mol::radii::van_der_waals`]) and uses it rather than adding a
//!   second table. Bondi radii are smaller (C 1.70 Å against UFF's 1.93 Å),
//!   so neighbourhoods are somewhat smaller at the same `Δr₁`. Covalent radii
//!   for the model Hessian are Cordero's.
//! - **Reference gradient.** Single-sided differences subtract the reference
//!   gradient, `(g(x₀ + Δ) − g₀)/‖Δ‖`. The paper's equations use `g(x₀ + Δ)`
//!   alone, which is the same at an exact stationary point and wrong away
//!   from it; `g₀` is needed for the rotational responses anyway.
//! - **Linear bends in the model Hessian.** The paper's second linear-angle
//!   coordinate is described as a rotation about an axis parallel to A–C;
//!   here both linear-bend coordinates are perpendicular bends. The model
//!   Hessian only orders candidate directions, so this changes which
//!   directions are probed, not the fit.
//! - **Iteration caps.** The paper states no maximum for the correction
//!   loop; [`Settings::max_correction_iterations`] caps it and the reached
//!   residual is reported. The number of negative-curvature probes, which
//!   the paper bounds without stating a number, is
//!   [`Settings::negative_probes`].

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::probe;
use crate::project::RigidModes;

/// Settings, with the preprint's defaults where it states them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest Cartesian component of each displacement, bohr (paper: 0.005).
    pub step: f64,
    /// `Δr₁`: margin above the van der Waals sum within which a pair is
    /// near-range, bohr (paper: 1.0).
    pub near_margin: f64,
    /// `Δr₂ − Δr₁`: further margin beyond which a pair is far-range and fixed
    /// at zero in the local fit, bohr (paper: 5.0).
    pub far_margin: f64,
    /// `λ`, weight of the distance penalty (paper: 0.01).
    pub lambda: f64,
    /// `β`, exponent of the distance penalty (paper: 1.5).
    pub beta: f64,
    /// `ε`, gradient-norm cap of the correction's column scaling (paper: 1e-3).
    pub epsilon: f64,
    /// Absolute and relative stopping threshold of the correction (paper: 1e-8).
    pub convergence: f64,
    /// Cap on correction iterations (not stated in the paper). On the
    /// alkane force-field fixtures the scaled residual plateaus within 20
    /// iterations and the frequencies are unchanged to 0.01 cm⁻¹ between 20
    /// and 1000; the paper's 1e-8 relative-change criterion alone would keep
    /// creeping along the stiff columns, whose scaled weight is `(ε/‖g‖)²`.
    pub max_correction_iterations: usize,
    /// Cap on conjugate-gradient iterations of the local fit.
    pub max_fit_iterations: usize,
    /// How many negative-curvature directions closest to zero are probed
    /// after the first reconstruction (the paper bounds this; zero disables).
    pub negative_probes: usize,
    /// Central instead of single-sided differences for the local directions:
    /// twice the gradients, `O(η²)` instead of `O(η)` error.
    pub double_sided: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step: 0.005,
            near_margin: 1.0,
            far_margin: 5.0,
            lambda: 0.01,
            beta: 1.5,
            epsilon: 1e-3,
            convergence: 1e-8,
            max_correction_iterations: 100,
            max_fit_iterations: 4000,
            negative_probes: 3,
            double_sided: false,
        }
    }
}

/// A seminumerical Hessian and its cost.
#[derive(Debug, Clone)]
pub struct Seminumerical {
    /// Symmetric Cartesian Hessian, Hartree/Bohr².
    pub matrix: Matrix<f64>,
    /// Gradient evaluations, the reference included unless it was supplied.
    pub gradients: usize,
    /// Directions probed in total (translations and rotations included).
    pub directions: usize,
    /// Local-mode directions generated by the model-Hessian loop.
    pub local_directions: usize,
    /// Negative-curvature probes added after the first reconstruction.
    pub negative_probes: usize,
    /// `‖G − HΔ‖_F` of the local fit.
    pub fit_residual: f64,
    /// `‖G_s − HΔ_s‖_F` after the correction (scaled columns).
    pub correction_residual: f64,
    /// Correction iterations of the final reconstruction.
    pub correction_iterations: usize,
    /// Largest `|Σ_b H[a][b]|` over rows: zero for a translation-invariant
    /// matrix; reported because the method imposes invariance only through
    /// the fit.
    pub translational_residual: f64,
    /// Near-range atom pairs (self pairs included).
    pub near_pairs: usize,
    /// Far-range atom pairs (fixed at zero in the local fit).
    pub far_pairs: usize,
}

/// One probed direction: unit vector and its response `H d`.
#[derive(Debug, Clone)]
struct Probe {
    direction: Vec<f64>,
    response: Vec<f64>,
}

/// The O1NumHess Hessian at `mol`.
///
/// `reference_gradient` is `g₀` if the caller already has it (it saves one
/// evaluation). The oracle carries [`super::build`]'s contract.
///
/// # Errors
/// Refuses invalid settings, an element without a tabulated radius, a
/// reference gradient of the wrong length, and propagates the oracle's
/// failures, cancellation and eigensolver errors.
#[allow(
    clippy::too_many_lines,
    reason = "the four stages of the method read in order: displacement set, local modes, reconstruction, negative probes"
)]
pub fn run<F>(
    ctx: &Ctx,
    mol: &Molecule,
    settings: Settings,
    reference_gradient: Option<&[[f64; 3]]>,
    energy_gradient: F,
) -> Result<Seminumerical>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    validate(mol, &settings)?;
    let stage = ctx.stage("hessian/o1numhess");
    let ctx = &*stage;
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    let x0 = probe::flatten(mol);
    let mut gradients = 0;
    let g0: Vec<f64> = if let Some(g) = reference_gradient {
        if g.len() != atoms {
            return Err(invalid("the reference gradient has the wrong length"));
        }
        g.iter().flatten().copied().collect()
    } else {
        gradients += 1;
        probe::gradient(ctx, mol, &energy_gradient)?
    };

    // Displaced gradients along a unit direction.
    let mut respond = |ctx: &Ctx, d: &[f64], double: bool| -> Result<Vec<f64>> {
        let largest = d.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let scale = settings.step / largest;
        let length = scale * probe::norm(d);
        let plus = probe::gradient(ctx, &probe::displace(mol, d, scale)?, &energy_gradient)?;
        gradients += 1;
        if double {
            let minus = probe::gradient(ctx, &probe::displace(mol, d, -scale)?, &energy_gradient)?;
            gradients += 1;
            Ok(plus
                .iter()
                .zip(&minus)
                .map(|(p, m)| (p - m) / (2.0 * length))
                .collect())
        } else {
            Ok(plus
                .iter()
                .zip(&g0)
                .map(|(p, m)| (p - m) / length)
                .collect())
        }
    };

    // 1. Translations, rotations (free), breathing (double-sided).
    let mut probes: Vec<Probe> = Vec::new();
    let centre: [f64; 3] =
        std::array::from_fn(|k| (0..atoms).map(|a| x0[3 * a + k]).sum::<f64>() / atoms as f64);
    for axis in 0..3 {
        let mut t = vec![0.0; n];
        for a in 0..atoms {
            t[3 * a + axis] = 1.0;
        }
        admit(&mut probes, t, vec![0.0; n]);
    }
    for axis in principal_axes(ctx, &x0, centre)? {
        let mut r = vec![0.0; n];
        let mut response = vec![0.0; n];
        for a in 0..atoms {
            let d = [
                x0[3 * a] - centre[0],
                x0[3 * a + 1] - centre[1],
                x0[3 * a + 2] - centre[2],
            ];
            let g = [g0[3 * a], g0[3 * a + 1], g0[3 * a + 2]];
            let (rd, rg) = (cross(axis, d), cross(axis, g));
            for k in 0..3 {
                r[3 * a + k] = rd[k];
                response[3 * a + k] = rg[k];
            }
        }
        admit(&mut probes, r, response);
    }
    let breathing: Vec<f64> = (0..n).map(|i| x0[i] - centre[i % 3]).collect();
    if let Some(unit) = orthonormal(&probes, &breathing) {
        let response = respond(ctx, &unit, true)?;
        probes.push(Probe {
            direction: unit,
            response,
        });
    }

    // 2. Neighbourhoods and the model Hessian.
    let geometry = Geometry::new(mol, &settings)?;
    let model = model_hessian(mol)?;
    let neighbourhoods: Vec<Vec<usize>> = (0..atoms)
        .map(|a| {
            (0..atoms)
                .filter(|&b| geometry.near[a * atoms + b])
                .flat_map(|b| [3 * b, 3 * b + 1, 3 * b + 2])
                .collect()
        })
        .collect();

    // 3. Local modes until none is new.
    let mut local_directions = 0;
    while probes.len() < n {
        ctx.check_cancelled()?;
        let Some(global) = global_local_mode(ctx, &probes, &model, &neighbourhoods, n)? else {
            break;
        };
        let Some(unit) = orthonormal(&probes, &global) else {
            break;
        };
        let response = respond(ctx, &unit, settings.double_sided)?;
        probes.push(Probe {
            direction: unit,
            response,
        });
        local_directions += 1;
    }

    // 4. Reconstruct; probe negative curvature once; reconstruct again.
    let (mut matrix, mut fit_residual, mut correction_residual, mut correction_iterations) =
        reconstruct(ctx, &probes, &geometry, &settings, n)?;
    let mut negative_probes = 0;
    if settings.negative_probes > 0 && probes.len() < n {
        let rigid = RigidModes::of(mol);
        let projected = probe::project(&matrix, &rigid)?;
        let (values, vectors) = probe::eigh_scaled(ctx, &projected)?;
        let mut negative: Vec<usize> = (0..n)
            .filter(|&k| values[k] < 0.0 && rigid.rigid_fraction(vectors.column(k)) <= 0.5)
            .collect();
        // Closest to zero first.
        negative.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
        for k in negative.into_iter().take(settings.negative_probes) {
            if probes.len() >= n {
                break;
            }
            if let Some(unit) = orthonormal(&probes, vectors.column(k)) {
                let response = respond(ctx, &unit, settings.double_sided)?;
                probes.push(Probe {
                    direction: unit,
                    response,
                });
                negative_probes += 1;
            }
        }
        if negative_probes > 0 {
            (
                matrix,
                fit_residual,
                correction_residual,
                correction_iterations,
            ) = reconstruct(ctx, &probes, &geometry, &settings, n)?;
        }
    }

    let mut translational_residual = 0.0_f64;
    for i in 0..n {
        for axis in 0..3 {
            let sum: f64 = (0..atoms).map(|b| matrix.get(i, 3 * b + axis)).sum();
            translational_residual = translational_residual.max(sum.abs());
        }
    }
    if !matrix.all_finite() {
        return Err(QError::Numeric {
            operation: "O1NumHess".into(),
            message: "nonfinite reconstructed Hessian".into(),
        });
    }
    Ok(Seminumerical {
        matrix,
        gradients,
        directions: probes.len(),
        local_directions,
        negative_probes,
        fit_residual,
        correction_residual,
        correction_iterations,
        translational_residual,
        near_pairs: geometry.near.iter().filter(|x| **x).count(),
        far_pairs: geometry.far.iter().filter(|x| **x).count(),
    })
}

fn validate(mol: &Molecule, s: &Settings) -> Result<()> {
    mol.validate()?;
    let positive = [s.step, s.lambda, s.beta, s.epsilon, s.convergence];
    if positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
        || !(s.near_margin.is_finite() && s.far_margin.is_finite() && s.far_margin >= 0.0)
    {
        return Err(invalid(
            "step, lambda, beta, epsilon and convergence must be positive; margins finite",
        ));
    }
    if mol.atoms.len() < 2 {
        return Err(invalid("O1NumHess needs at least two atoms"));
    }
    Ok(())
}

/// Push a direction (and its response) after orthonormalizing both by the
/// same linear operations; dropped if it lies in the span already.
fn admit(probes: &mut Vec<Probe>, mut d: Vec<f64>, mut r: Vec<f64>) {
    let before = probe::norm(&d);
    if before == 0.0 {
        return;
    }
    for _ in 0..2 {
        for p in probes.iter() {
            let c = probe::dot(&p.direction, &d);
            for i in 0..d.len() {
                d[i] -= c * p.direction[i];
                r[i] -= c * p.response[i];
            }
        }
    }
    let after = probe::norm(&d);
    if after <= 1e-6 * before {
        return;
    }
    for i in 0..d.len() {
        d[i] /= after;
        r[i] /= after;
    }
    probes.push(Probe {
        direction: d,
        response: r,
    });
}

/// `v` orthonormalized against every probed direction, or `None` if nothing
/// new is left (relative norm below `1e-6`).
fn orthonormal(probes: &[Probe], v: &[f64]) -> Option<Vec<f64>> {
    let before = probe::norm(v);
    if before == 0.0 {
        return None;
    }
    let mut d = v.to_vec();
    let basis: Vec<Vec<f64>> = probes.iter().map(|p| p.direction.clone()).collect();
    probe::orthogonalize(&mut d, &basis);
    let after = probe::norm(&d);
    (after > 1e-6 * before).then(|| d.iter().map(|x| x / after).collect())
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Principal axes of the unit-mass inertia tensor about the centroid, so the
/// three rotation generators are mutually orthogonal.
fn principal_axes(ctx: &Ctx, x0: &[f64], c: [f64; 3]) -> Result<Vec<[f64; 3]>> {
    let mut inertia = Matrix::zeros(3, 3);
    for p in x0.chunks(3) {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { r2 } else { 0.0 };
                inertia.set(i, j, inertia.get(i, j) + delta - d[i] * d[j]);
            }
        }
    }
    let (_, vectors) = probe::eigh_scaled(ctx, &inertia)?;
    Ok((0..3)
        .map(|k| [vectors.get(0, k), vectors.get(1, k), vectors.get(2, k)])
        .collect())
}

/// Pair classification and penalty weights.
struct Geometry {
    atoms: usize,
    near: Vec<bool>,
    far: Vec<bool>,
    weight: Vec<f64>,
}

impl Geometry {
    fn new(mol: &Molecule, s: &Settings) -> Result<Self> {
        let atoms = mol.atoms.len();
        let radii = mol
            .atoms
            .iter()
            .map(|a| {
                qemicore_mol::radii::van_der_waals(a.z)
                    .ok_or_else(|| invalid(&format!("no van der Waals radius for Z = {}", a.z)))
            })
            .collect::<Result<Vec<f64>>>()?;
        let mut near = vec![false; atoms * atoms];
        let mut far = vec![false; atoms * atoms];
        let mut weight = vec![0.0; atoms * atoms];
        for a in 0..atoms {
            for b in 0..atoms {
                let (p, q) = (mol.atoms[a].position, mol.atoms[b].position);
                let r = ((p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.z - q.z).powi(2)).sqrt();
                let excess = r - radii[a] - radii[b] - s.near_margin;
                near[a * atoms + b] = excess <= 0.0;
                far[a * atoms + b] = excess > s.far_margin;
                weight[a * atoms + b] = excess.max(0.0).powf(s.beta);
            }
        }
        Ok(Self {
            atoms,
            near,
            far,
            weight,
        })
    }

    fn unknown(&self, i: usize, j: usize) -> bool {
        !self.far[(i / 3) * self.atoms + j / 3]
    }

    fn penalty(&self, i: usize, j: usize) -> f64 {
        self.weight[(i / 3) * self.atoms + j / 3]
    }
}

/// One global direction: every atom's stiffest local model mode, projected
/// off the probed directions restricted to its neighbourhood, combined with
/// greedily chosen signs. `None` when no atom has anything left.
fn global_local_mode(
    ctx: &Ctx,
    probes: &[Probe],
    model: &Matrix<f64>,
    neighbourhoods: &[Vec<usize>],
    n: usize,
) -> Result<Option<Vec<f64>>> {
    let mut global = vec![0.0; n];
    let mut any = false;
    for idx in neighbourhoods {
        ctx.check_cancelled()?;
        let m = idx.len();
        if probes.len() >= m {
            continue;
        }
        // Orthonormal basis of the probed directions restricted to idx.
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for p in probes {
            let mut v: Vec<f64> = idx.iter().map(|&i| p.direction[i]).collect();
            let before = probe::norm(&v);
            if before == 0.0 {
                continue;
            }
            probe::orthogonalize(&mut v, &basis);
            let after = probe::norm(&v);
            if after > 1e-8 * before.max(1e-300) && after > 1e-10 {
                basis.push(v.iter().map(|x| x / after).collect());
            }
        }
        if basis.len() >= m {
            continue;
        }
        // (I − QQᵀ)(K + δI)(I − QQᵀ): the shift keeps directions the model
        // calls flat (torsions) above the probed span's zero eigenvalue.
        let mut block = Matrix::zeros(m, m);
        let mut largest = 0.0_f64;
        for (a, &i) in idx.iter().enumerate() {
            for (b, &j) in idx.iter().enumerate() {
                block.set(a, b, model.get(i, j));
                largest = largest.max(model.get(i, j).abs());
            }
        }
        let shift = 1e-6 * largest.max(1e-12);
        for a in 0..m {
            block.set(a, a, block.get(a, a) + shift);
        }
        let mut projector = Matrix::identity(m);
        for q in &basis {
            for a in 0..m {
                for b in 0..m {
                    projector.set(a, b, projector.get(a, b) - q[a] * q[b]);
                }
            }
        }
        let projected = probe::project_with(&block, &projector)?;
        let (values, vectors) = probe::eigh_scaled(ctx, &projected)?;
        let top = (0..m)
            .max_by(|a, b| values[*a].total_cmp(&values[*b]))
            .unwrap_or(0);
        if values[top] <= 0.5 * shift {
            continue;
        }
        let local = vectors.column(top);
        // Greedy sign: maximise the norm of the running sum.
        let overlap: f64 = idx.iter().zip(local).map(|(&i, x)| global[i] * x).sum();
        let sign = if overlap > 0.0 {
            1.0
        } else if overlap < 0.0 {
            -1.0
        } else {
            let big = local
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            big.signum()
        };
        for (&i, x) in idx.iter().zip(local) {
            global[i] += sign * x;
        }
        any = true;
    }
    Ok(any.then_some(global))
}

/// Local fit, then the low-rank correction. Returns the Hessian, the fit
/// residual, the correction residual and the correction iterations.
fn reconstruct(
    ctx: &Ctx,
    probes: &[Probe],
    geometry: &Geometry,
    s: &Settings,
    n: usize,
) -> Result<(Matrix<f64>, f64, f64, usize)> {
    let m = probes.len();
    let delta = Matrix::from_col_major(
        n,
        m,
        probes.iter().flat_map(|p| p.direction.clone()).collect(),
    )?;
    let g = Matrix::from_col_major(
        n,
        m,
        probes.iter().flat_map(|p| p.response.clone()).collect(),
    )?;
    let gram = delta.matmul(&delta.transpose())?;

    // CG on the masked symmetric unknowns. Inner product: Frobenius.
    let masked = |a: &mut Matrix<f64>| {
        for i in 0..n {
            for j in 0..n {
                if !geometry.unknown(i, j) {
                    a.set(i, j, 0.0);
                }
            }
        }
    };
    let operator = |h: &Matrix<f64>| -> Result<Matrix<f64>> {
        let mut out = h.matmul(&gram)?;
        probe::symmetrize(&mut out);
        for i in 0..n {
            for j in 0..n {
                let w = geometry.penalty(i, j);
                out.set(i, j, out.get(i, j) + s.lambda * w * w * h.get(i, j));
            }
        }
        masked(&mut out);
        Ok(out)
    };
    let frob = |a: &Matrix<f64>, b: &Matrix<f64>| -> f64 {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(x, y)| x * y)
            .sum()
    };
    let mut rhs = g.matmul(&delta.transpose())?;
    probe::symmetrize(&mut rhs);
    masked(&mut rhs);
    let mut h = Matrix::zeros(n, n);
    let mut r = rhs.clone();
    let mut p = r.clone();
    let mut rr = frob(&r, &r);
    let target = 1e-24 * rr.max(f64::MIN_POSITIVE);
    for _ in 0..s.max_fit_iterations {
        ctx.check_cancelled()?;
        if rr <= target {
            break;
        }
        let ap = operator(&p)?;
        let pap = frob(&p, &ap);
        if pap <= 0.0 {
            break;
        }
        let alpha = rr / pap;
        h = h.axpy(alpha, &p)?;
        r = r.axpy(-alpha, &ap)?;
        let next = frob(&r, &r);
        p = r.axpy(next / rr, &p)?;
        rr = next;
    }
    probe::symmetrize(&mut h);
    let fit_residual = g.axpy(-1.0, &h.matmul(&delta)?)?.norm();

    // Low-rank correction with column scaling ε / max(ε, ‖g_j‖).
    let mut ds = delta.clone();
    let mut gs = g.clone();
    for j in 0..m {
        let gnorm = probe::norm(g.column(j));
        let scale = s.epsilon / s.epsilon.max(gnorm);
        for i in 0..n {
            ds.set(i, j, delta.get(i, j) * scale);
            gs.set(i, j, g.get(i, j) * scale);
        }
    }
    let dst = ds.transpose();
    let mut residual = gs.axpy(-1.0, &h.matmul(&ds)?)?;
    let mut norm = residual.norm();
    let mut iterations = 0;
    while iterations < s.max_correction_iterations && norm >= s.convergence {
        ctx.check_cancelled()?;
        h = h.axpy(1.0, &residual.matmul(&dst)?)?;
        probe::symmetrize(&mut h);
        residual = gs.axpy(-1.0, &h.matmul(&ds)?)?;
        let next = residual.norm();
        iterations += 1;
        let change = (norm - next).abs() / norm.max(f64::MIN_POSITIVE);
        norm = next;
        if change <= s.convergence {
            break;
        }
    }
    Ok((h, fit_residual, norm, iterations))
}

/// The modified Swart model Hessian of the preprint's Appendix B: every pair
/// a stretch with `k = 0.35 ρ³`, `ρ_AB = exp(1 − r_AB/(R_A + R_B))` (Cordero
/// covalent radii), and every angle with `ρ_AB ρ_BC ≥ 0.09` a bend with
/// `k = 0.075 (ρ_AB ρ_BC (0.12 + 0.88 sin θ))²`, damped near 0° and split
/// into two perpendicular bends near 180°.
fn model_hessian(mol: &Molecule) -> Result<Matrix<f64>> {
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    let table = qemicore_mol::radii::cordero();
    let radii = mol
        .atoms
        .iter()
        .map(|a| {
            table
                .get(a.z)
                .ok_or_else(|| invalid(&format!("no covalent radius for Z = {}", a.z)))
        })
        .collect::<Result<Vec<f64>>>()?;
    let x = probe::flatten(mol);
    let vector =
        |a: usize, b: usize| -> [f64; 3] { std::array::from_fn(|k| x[3 * b + k] - x[3 * a + k]) };
    let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let rho = |a: usize, b: usize| (1.0 - length(vector(a, b)) / (radii[a] + radii[b])).exp();
    let mut h = Matrix::zeros(n, n);
    let mut add = |terms: &[(usize, [f64; 3])], k: f64| {
        for &(a, ba) in terms {
            for &(b, bb) in terms {
                for (i, x) in ba.iter().enumerate() {
                    for (j, y) in bb.iter().enumerate() {
                        let (r, c) = (3 * a + i, 3 * b + j);
                        h.set(r, c, h.get(r, c) + k * x * y);
                    }
                }
            }
        }
    };
    for a in 0..atoms {
        for b in (a + 1)..atoms {
            let v = vector(a, b);
            let r = length(v);
            let e = [v[0] / r, v[1] / r, v[2] / r];
            let k = 0.35 * rho(a, b).powi(3);
            add(&[(a, [-e[0], -e[1], -e[2]]), (b, e)], k);
        }
    }
    for centre in 0..atoms {
        for a in 0..atoms {
            for c in (a + 1)..atoms {
                if a == centre || c == centre {
                    continue;
                }
                let (pa, pc) = (rho(centre, a), rho(centre, c));
                if pa * pc < 0.09 {
                    continue;
                }
                let (u, v) = (vector(centre, a), vector(centre, c));
                let (ru, rv) = (length(u), length(v));
                let (eu, ev) = (u.map(|t| t / ru), v.map(|t| t / rv));
                let cos = (eu[0] * ev[0] + eu[1] * ev[1] + eu[2] * ev[2]).clamp(-1.0, 1.0);
                let sin = (1.0 - cos * cos).sqrt();
                if cos > 0.8 && sin < 1e-8 {
                    continue; // damped to zero at 0 degrees anyway
                }
                let mut k = 0.075 * (pa * pc * (0.12 + 0.88 * sin)).powi(2);
                let sigma = (1.0 - ((1.0 - cos.abs()) / 0.2).powi(2)).powi(2);
                if cos > 0.8 {
                    k *= (1.0 - sigma).powi(2);
                }
                let bend = |p: [f64; 3]| -> [(usize, [f64; 3]); 3] {
                    let pa_ = p.map(|t| -t / ru);
                    let pc_ = p.map(|t| -t / rv);
                    let pb: [f64; 3] = std::array::from_fn(|i| -(pa_[i] + pc_[i]));
                    [(a, pa_), (c, pc_), (centre, pb)]
                };
                if cos < -0.8 {
                    // Two perpendicular bends: in the plane (if defined) and
                    // out of it.
                    let axis = {
                        let d: [f64; 3] = std::array::from_fn(|i| ev[i] - eu[i]);
                        let l = length(d);
                        d.map(|t| t / l)
                    };
                    let mut normal = cross(eu, ev);
                    if length(normal) < 1e-6 {
                        let helper = if axis[0].abs() < 0.9 {
                            [1.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        normal = cross(axis, helper);
                    }
                    let ln = length(normal);
                    let normal = normal.map(|t| t / ln);
                    let in_plane = cross(axis, normal);
                    add(&bend(in_plane), k);
                    add(&bend(normal), sigma * sigma * k);
                } else {
                    // Wilson B row of the angle at `centre`.
                    let da: [f64; 3] = std::array::from_fn(|i| (cos * eu[i] - ev[i]) / (ru * sin));
                    let dc: [f64; 3] = std::array::from_fn(|i| (cos * ev[i] - eu[i]) / (rv * sin));
                    let db: [f64; 3] = std::array::from_fn(|i| -(da[i] + dc[i]));
                    add(&[(a, da), (c, dc), (centre, db)], k);
                }
            }
        }
    }
    Ok(h)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "hessian.o1numhess".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
