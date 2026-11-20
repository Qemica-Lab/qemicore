//! The Sternheimer equation of one occupied state, by preconditioned
//! conjugate gradients.
//!
//! `(H − ε_v + α P_v) |x⟩ = |b⟩`, with `|b⟩ = −P_c ΔV|ψ_v⟩` on the conduction
//! manifold, `P_v = Σ_v′ |ψ_v′⟩⟨ψ_v′|` over the occupied states of the k point
//! the solution lives at and `α` large enough that the operator is positive
//! definite on the whole plane-wave space: the occupied eigenvalues
//! `ε_v′ − ε_v + α` are positive when `α` exceeds the occupied band width, and
//! the conduction ones `ε_c − ε_v` are positive for an insulator. At a finite
//! phonon wave vector the solution lives at `k+q` while `ψ_v` and `ε_v` belong
//! to `k` (`dfpt::phonon`): `H`, `P_v` and `P_c` are those of `k+q`, `ε_v` is
//! passed on its own, and `α` must exceed the occupied width of both points. The solution has no occupied
//! component when the right-hand side has none; the projection is applied
//! once more at the end so that the rounding of the iteration leaves none
//! either. The operator is Hermitian and positive definite, so plain
//! conjugate gradients with a positive diagonal preconditioner converge; a
//! direction of non-positive curvature means a closed gap and is refused.
//!
//! The preconditioner is the diagonal `1/max(1, (|k+G|²/2)/E_v)`,
//! `E_v = 1.35 ⟨ψ_v|T|ψ_v⟩`: one below the kinetic energy of the state and
//! `E_v/T_G` above it.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;

use crate::{
    basis::DenseGrid,
    hamiltonian::{self, KBlock, inner},
};

/// The occupied states of the k point the solution lives at, as the solver
/// sees them.
pub(crate) struct Occupied<'a> {
    pub(crate) block: &'a KBlock,
    pub(crate) bands: &'a [Vec<Complex>],
    pub(crate) shift: f64,
}

/// `y − Σ_v ψ_v ⟨ψ_v|y⟩`.
pub(crate) fn conduction(bands: &[Vec<Complex>], y: &mut [Complex]) {
    for band in bands {
        let overlap = inner(band, y);
        for (o, b) in y.iter_mut().zip(band) {
            *o = *o - *b * overlap;
        }
    }
}

/// The diagonal preconditioner of state `v`.
pub(crate) fn preconditioner(block: &KBlock, band: &[Complex]) -> Vec<f64> {
    on_sphere(block.sphere().kinetic(), kinetic_expectation(block, band))
}

/// `⟨ψ|T|ψ⟩` of a band of the block.
pub(crate) fn kinetic_expectation(block: &KBlock, band: &[Complex]) -> f64 {
    let mut expectation = 0.0;
    for (c, &t) in band.iter().zip(block.sphere().kinetic()) {
        expectation += c.norm_sqr() * t;
    }
    expectation
}

/// The preconditioner of a state of kinetic energy `expectation` on a sphere
/// of plane-wave kinetic energies `kinetic`, which at a finite phonon wave
/// vector is the sphere of `k+q`.
pub(crate) fn on_sphere(kinetic: &[f64], expectation: f64) -> Vec<f64> {
    let scale = (1.35 * expectation).max(1e-3);
    kinetic
        .iter()
        .map(|&t| 1.0 / (t / scale).max(1.0))
        .collect()
}

fn apply(
    ctx: &Ctx,
    grid: &DenseGrid,
    potential: &[f64],
    states: &Occupied<'_>,
    energy: f64,
    x: &[Complex],
) -> Result<Vec<Complex>> {
    let mut out = hamiltonian::run(ctx, grid, states.block, potential, &[x.to_vec()])?.remove(0);
    for (o, c) in out.iter_mut().zip(x) {
        *o = *o - c.scale(energy);
    }
    for occupied in states.bands {
        let overlap = inner(occupied, x).scale(states.shift);
        for (o, b) in out.iter_mut().zip(occupied) {
            *o += *b * overlap;
        }
    }
    Ok(out)
}

fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt()
}

/// What one solve did.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Solved {
    pub(crate) iterations: u32,
    pub(crate) residual: f64,
}

/// Solve for the state of eigenvalue `energy` from the start `x`, until the residual norm is at
/// most `tolerance`, in at most `limit` iterations. The result is projected on
/// the conduction manifold.
///
/// # Errors
/// Refuses a direction of non-positive curvature (no gap), an iteration count
/// exhausted before the tolerance, and propagates the Hamiltonian's errors.
#[allow(clippy::too_many_arguments)] // The operator, the state, the right-hand side and the controls.
pub(crate) fn solve(
    ctx: &Ctx,
    grid: &DenseGrid,
    potential: &[f64],
    states: &Occupied<'_>,
    energy: f64,
    rhs: &[Complex],
    preconditioner: &[f64],
    mut x: Vec<Complex>,
    tolerance: f64,
    limit: u32,
) -> Result<(Vec<Complex>, Solved)> {
    let ax = apply(ctx, grid, potential, states, energy, &x)?;
    let mut r: Vec<Complex> = rhs.iter().zip(&ax).map(|(b, a)| *b - *a).collect();
    let mut z: Vec<Complex> = r
        .iter()
        .zip(preconditioner)
        .map(|(c, &d)| c.scale(d))
        .collect();
    let mut p = z.clone();
    let mut rz = inner(&r, &z).re;
    let mut iterations = 0;
    let mut residual = norm(&r);
    while residual > tolerance {
        if iterations == limit {
            return Err(QError::Numeric {
                operation: "qemicore_pw::dfpt::sternheimer".into(),
                message: format!(
                    "the Sternheimer equation of a state did not reach {tolerance:e} in {limit} iterations (residual {residual:e})"
                ),
            });
        }
        ctx.check_cancelled()?;
        let ap = apply(ctx, grid, potential, states, energy, &p)?;
        let curvature = inner(&p, &ap).re;
        if curvature <= 0.0 || !curvature.is_finite() {
            return Err(QError::Numeric {
                operation: "qemicore_pw::dfpt::sternheimer".into(),
                message: "the shifted Hamiltonian is not positive definite on the conduction manifold: an empty state lies at or below an occupied one at this k point, which is a metal or a closed gap".into(),
            });
        }
        let step = rz / curvature;
        for ((xi, ri), (pi, api)) in x.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(&ap)) {
            *xi += pi.scale(step);
            *ri = *ri - api.scale(step);
        }
        for ((zi, ri), &d) in z.iter_mut().zip(&r).zip(preconditioner) {
            *zi = ri.scale(d);
        }
        let next = inner(&r, &z).re;
        let beta = next / rz;
        rz = next;
        for (pi, zi) in p.iter_mut().zip(&z) {
            *pi = *zi + pi.scale(beta);
        }
        iterations += 1;
        residual = norm(&r);
    }
    conduction(states.bands, &mut x);
    Ok((
        x,
        Solved {
            iterations,
            residual,
        },
    ))
}
