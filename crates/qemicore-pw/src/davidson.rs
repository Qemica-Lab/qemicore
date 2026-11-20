//! Block Davidson diagonalisation for the lowest bands of a Hermitian operator
//! that is only available through its action.
//!
//! # Algorithm
//!
//! A search space `V` (orthonormal columns) starts as the trial bands. Each
//! cycle does a Rayleigh–Ritz step — the projected matrix `V† H V` is
//! diagonalised with the tensor layer's Hermitian eigensolver — forms the Ritz
//! vectors `x_b`, their residuals `r_b = H x_b − θ_b x_b`, and extends `V` by
//! the preconditioned residual of every band whose residual norm is still above
//! the tolerance (converged bands stop generating directions: soft locking).
//! New directions are orthogonalised against the whole space twice by
//! Gram–Schmidt; one that vanishes is dropped. When the space would exceed its
//! ceiling it is collapsed to its lowest Ritz vectors, keeping as many as leave
//! room for the new directions (a thick restart), so the bands just above the
//! wanted ones keep steering the highest wanted band.
//!
//! The preconditioner is the kinetic one of Teter, Payne and Allan:
//! `K(x) = (27 + 18x + 12x² + 8x³)/(27 + 18x + 12x² + 8x³ + 16x⁴)` with
//! `x = T_G / (1.5 T_b)`, `T_G` the plane wave's kinetic energy and `T_b` the
//! band's. It shapes the path, not the answer: convergence is declared on the
//! unpreconditioned residual norms only.
//!
//! # Determinism
//!
//! The operator is applied to a block and returns in input order; every inner
//! product and update is a serial loop in basis order. [`start_vectors`] draws
//! from a counter-based generator keyed by seed, band and plane-wave index, so
//! the start does not depend on thread count or evaluation order.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};

use crate::{
    basis::{invalid, unsupported},
    hamiltonian::inner,
};

/// Largest number of bands solved for at one k point.
pub const MAX_BANDS: usize = 256;

/// Iteration controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Largest number of Rayleigh–Ritz cycles.
    pub max_iterations: u32,
    /// Residual-norm tolerance `‖Hψ − εψ‖` in Hartree, per band.
    pub tolerance: f64,
    /// The search space is collapsed when it would exceed this many times the
    /// number of bands (at least 2).
    pub subspace_factor: usize,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tolerance: 1e-7,
            subspace_factor: 4,
        }
    }
}

/// Ritz pairs and how they were reached.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Ritz values in ascending order, in Hartree.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal Ritz vectors, one per eigenvalue.
    pub vectors: Vec<Vec<Complex>>,
    /// Final residual norms.
    pub residuals: Vec<f64>,
    /// Rayleigh–Ritz cycles performed.
    pub iterations: u32,
    /// Number of single-vector operator applications.
    pub applications: u64,
    /// Whether every residual norm is below the tolerance.
    pub converged: bool,
}

fn splitmix(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform(seed: u64, stream: u64, band: u64, index: u64) -> f64 {
    let mixed = splitmix(splitmix(splitmix(seed ^ stream.rotate_left(17)) ^ band) ^ index);
    // 53 uniform bits mapped to [−½, ½).
    (mixed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Deterministic trial bands: band `b` is the plane wave of `b`-th lowest
/// kinetic energy plus seeded noise damped by `1/(1 + T_G)`. `stream`
/// distinguishes k points and spins.
///
/// # Errors
/// Refuses more bands than plane waves, zero bands, and more than [`MAX_BANDS`].
pub fn start_vectors(
    seed: u64,
    stream: u64,
    kinetic: &[f64],
    bands: usize,
) -> Result<Vec<Vec<Complex>>> {
    check_counts(kinetic.len(), bands)?;
    let mut order: Vec<usize> = (0..kinetic.len()).collect();
    order.sort_by(|&a, &b| kinetic[a].total_cmp(&kinetic[b]).then(a.cmp(&b)));
    Ok((0..bands)
        .map(|band| {
            let mut vector: Vec<Complex> = kinetic
                .iter()
                .enumerate()
                .map(|(g, &t)| {
                    let damp = 0.1 / (1.0 + t);
                    Complex::new(
                        damp * uniform(seed, stream, band as u64, 2 * g as u64),
                        damp * uniform(seed, stream, band as u64, 2 * g as u64 + 1),
                    )
                })
                .collect();
            vector[order[band]] += Complex::ONE;
            vector
        })
        .collect())
}

fn check_counts(size: usize, bands: usize) -> Result<()> {
    if bands == 0 || bands > size {
        return Err(invalid(
            "pw.bands",
            format!("{bands} bands requested from {size} plane waves"),
        ));
    }
    if bands > MAX_BANDS {
        return Err(unsupported(
            format!("{bands} bands at one k point"),
            "the block Davidson solver diagonalises its search space densely and stops at 256 bands",
        ));
    }
    Ok(())
}

fn axpy(target: &mut [Complex], factor: Complex, source: &[Complex]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += *s * factor;
    }
}

fn norm(vector: &[Complex]) -> f64 {
    let mut total = 0.0;
    for z in vector {
        total += z.norm_sqr();
    }
    total.sqrt()
}

/// Orthogonalise `vector` against `space` twice and normalise it. Returns
/// `false` when what is left is below `1e-8` of what came in.
fn orthonormalise(space: &[Vec<Complex>], vector: &mut [Complex]) -> bool {
    let before = norm(vector);
    if before == 0.0 || !before.is_finite() {
        return false;
    }
    for _ in 0..2 {
        for basis in space {
            let overlap = inner(basis, vector);
            axpy(vector, -overlap, basis);
        }
    }
    let after = norm(vector);
    if after <= 1e-8 * before {
        return false;
    }
    let scale = 1.0 / after;
    for z in vector.iter_mut() {
        *z = z.scale(scale);
    }
    true
}

fn teter(x: f64) -> f64 {
    let numerator = 27.0 + x * (18.0 + x * (12.0 + 8.0 * x));
    numerator / (numerator + 16.0 * x * x * x * x)
}

fn combine(columns: &[Vec<Complex>], weights: &Matrix<Complex>, band: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; columns[0].len()];
    for (i, column) in columns.iter().enumerate() {
        axpy(&mut out, weights.get(i, band), column);
    }
    out
}

/// Find the lowest `start.len()` eigenpairs of the Hermitian operator `apply`.
///
/// `apply` maps a block of vectors to `H` times each, in order. `kinetic` is
/// the diagonal used by the preconditioner and fixes the dimension. A solution
/// that did not converge is returned with `converged == false` and its residual
/// norms; the caller decides whether that is an error.
///
/// # Errors
/// Refuses mismatched or linearly dependent trial vectors, more than
/// [`MAX_BANDS`] bands, invalid controls, a non-Hermitian projected matrix (via
/// the eigensolver), memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // One Rayleigh–Ritz cycle read in order: project, test, restart, extend.
pub fn run(
    ctx: &Ctx,
    apply: &(dyn Fn(&[Vec<Complex>]) -> Result<Vec<Vec<Complex>>> + Sync),
    kinetic: &[f64],
    start: Vec<Vec<Complex>>,
    controls: Controls,
) -> Result<Solution> {
    ctx.check_cancelled()?;
    let size = kinetic.len();
    let bands = start.len();
    check_counts(size, bands)?;
    if start.iter().any(|v| v.len() != size) {
        return Err(invalid(
            "pw.bands",
            "trial bands must have one coefficient per plane wave",
        ));
    }
    if controls.subspace_factor < 2
        || controls.max_iterations == 0
        || !(controls.tolerance > 0.0 && controls.tolerance.is_finite())
    {
        return Err(invalid(
            "pw.davidson",
            "need a subspace factor of at least 2, one iteration and a positive finite tolerance",
        ));
    }
    let ceiling = (controls.subspace_factor * bands).min(size);
    let mut space: Vec<Vec<Complex>> = Vec::with_capacity(ceiling);
    for mut vector in start {
        if !orthonormalise(&space, &mut vector) {
            return Err(invalid("pw.bands", "trial bands are linearly dependent"));
        }
        space.push(vector);
    }
    let mut images = apply(&space)?;
    let mut applications = bands as u64;
    let mut iterations = 0;
    loop {
        ctx.check_cancelled()?;
        iterations += 1;
        let dimension = space.len();
        let mut projected = Matrix::<Complex>::zeros(dimension, dimension);
        for (i, basis) in space.iter().enumerate() {
            for (j, image) in images.iter().enumerate().take(i + 1) {
                let value = inner(basis, image);
                if i == j {
                    projected.set(i, i, Complex::real(value.re));
                } else {
                    projected.set(i, j, value);
                    projected.set(j, i, value.conj());
                }
            }
        }
        let (theta, weights) = hermitian::eigh(ctx, &projected)?;
        let ritz: Vec<Vec<Complex>> = (0..bands).map(|b| combine(&space, &weights, b)).collect();
        let ritz_images: Vec<Vec<Complex>> =
            (0..bands).map(|b| combine(&images, &weights, b)).collect();
        let residual_vectors: Vec<Vec<Complex>> = (0..bands)
            .map(|b| {
                let mut r = ritz_images[b].clone();
                axpy(&mut r, Complex::real(-theta[b]), &ritz[b]);
                r
            })
            .collect();
        let residuals: Vec<f64> = residual_vectors.iter().map(|r| norm(r)).collect();
        if residuals.iter().any(|r| !r.is_finite()) {
            return Err(QError::Numeric {
                operation: "qemicore_pw::davidson::run".into(),
                message: "nonfinite residual".into(),
            });
        }
        let open: Vec<usize> = (0..bands)
            .filter(|&b| residuals[b] >= controls.tolerance)
            .collect();
        let finish = |converged: bool| Solution {
            eigenvalues: theta[..bands].to_vec(),
            vectors: ritz.clone(),
            residuals: residuals.clone(),
            iterations,
            applications,
            converged,
        };
        if open.is_empty() {
            return Ok(finish(true));
        }
        if iterations >= controls.max_iterations {
            return Ok(finish(false));
        }
        if dimension + open.len() > ceiling {
            // Thick restart: keep as many of the lowest Ritz vectors as leave
            // room for this cycle's new directions.
            let keep = (ceiling - open.len().min(ceiling - bands)).min(dimension);
            space = (0..keep).map(|b| combine(&space, &weights, b)).collect();
            images = (0..keep).map(|b| combine(&images, &weights, b)).collect();
        }
        let mut added = Vec::with_capacity(open.len());
        for &b in &open {
            if space.len() + added.len() >= size {
                break;
            }
            let mut band_kinetic = 0.0;
            for (z, &t) in ritz[b].iter().zip(kinetic) {
                band_kinetic += z.norm_sqr() * t;
            }
            let scale = 1.0 / (1.5 * band_kinetic.max(1e-2));
            let mut direction: Vec<Complex> = residual_vectors[b]
                .iter()
                .zip(kinetic)
                .map(|(r, &t)| r.scale(teter(t * scale)))
                .collect();
            if orthonormalise(&space, &mut direction) && orthonormalise(&added, &mut direction) {
                // The second pass can reintroduce a component along `space`
                // only at rounding level; one more sweep removes it.
                for basis in &space {
                    let overlap = inner(basis, &direction);
                    axpy(&mut direction, -overlap, basis);
                }
                added.push(direction);
            }
        }
        if added.is_empty() {
            // Nothing new can be added: the space is the whole basis or the
            // remaining residuals lie inside it to rounding.
            return Ok(finish(false));
        }
        let new_images = apply(&added)?;
        applications += added.len() as u64;
        space.extend(added);
        images.extend(new_images);
    }
}
