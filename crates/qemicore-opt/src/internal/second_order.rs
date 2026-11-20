//! Native coordinate curvature and second-order changes of representation.
//!
//! With Wilson matrix B, K(g) = sum_i g_i d²q_i/dx²,
//! H_x = Bᵀ H_q B + K(g_q), and H_q = B⁺ᵀ [H_x - K(g_q)] B⁺.
//! The gradient term is essential away from stationarity. Redundant inverse
//! transforms select minimum-norm gradients and projected Hessians, not a
//! unique redundant extension. No electronic callback or finite difference is
//! used. These operations do not choose reset times, frames or multipliers.

use super::{Coordinates, Linearization, invalid, numeric};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Curvature peak and retained output allowance.
pub const CURVATURE_BYTES: u64 = 1024 * 1024;
/// Peak for either Hessian transform, including its retained 3 MiB output.
pub const TRANSFORM_BYTES: u64 = 8 * 1024 * 1024;
/// Peak for transport, including the first transform's live output.
pub const TRANSPORT_BYTES: u64 = 11 * 1024 * 1024;
const OUTPUT_BYTES: u64 = 3 * 1024 * 1024;
const WORK_BYTES: u64 = 2 * 1024 * 1024;
/// Relative maximum-component allowance for unrepresented input gradient.
pub const GRADIENT_TOLERANCE: f64 = 1e-8;
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// Weighted analytic Cartesian curvature, with its memory lifetime tracked.
#[derive(Debug)]
pub struct Curvature<'a> {
    /// Sum of primitive second derivatives weighted by the supplied coefficients.
    pub matrix: Matrix<f64>,
    _storage: Reservation<'a>,
}

/// A gradient and Hessian of the same scalar in one coordinate representation.
/// An approximate input Hessian remains approximate; this is not a curvature
/// or constrained-minimum certificate.
#[derive(Debug)]
pub struct Transformed<'a> {
    /// Primitive entries for `to_internal`/`transport`, Cartesian for `to_cartesian`.
    pub gradient: Vec<f64>,
    /// Hessian in the same order and representation as `gradient`.
    pub hessian: Matrix<f64>,
    /// Retained raw Wilson rank, including any orientation gauge.
    pub rank: usize,
    /// Maximum Cartesian gradient reconstruction error; zero for forward mapping.
    pub gradient_defect: f64,
    _storage: Reservation<'a>,
}

/// Stream K(weights) without allocating a primitive-by-Cartesian Hessian tensor.
/// Incomplete graphs are allowed: this also evaluates held-coordinate curvature.
/// Primitive weights are held constant, not differentiated. Atom indices and
/// Bohr/radian/dimensionless conventions are those of [`Coordinates`].
///
/// # Errors
/// Invalid geometry/weights, singular primitives, nonfinite arithmetic,
/// cancellation or insufficient memory, including the caller's live outputs.
pub fn curvature<'a>(
    ctx: &'a Ctx,
    coordinates: &Coordinates,
    molecule: &Molecule,
    weights: &[f64],
) -> Result<Curvature<'a>> {
    ctx.check_cancelled()?;
    let storage = Reservation::new(ctx, CURVATURE_BYTES)?;
    let stage = ctx.stage("internal_curvature");
    let matrix = contracted(&stage, coordinates, molecule, weights)?;
    Ok(Curvature {
        matrix,
        _storage: storage,
    })
}

/// H_x = Bᵀ H_q B + K(g_q), including off-stationary coordinate curvature.
/// The input may describe a scalar Lagrangian with fixed supplied multipliers;
/// changing those multipliers is a separate operation. Raw primitive order is
/// retained, and redundant null-space coefficients are not silently removed.
///
/// # Errors
/// As [`curvature`], plus malformed/asymmetric Hessians or incomplete physical
/// coverage. The 8 MiB admission includes a retained 3 MiB output allowance.
pub fn to_cartesian<'a>(
    ctx: &'a Ctx,
    coordinates: &Coordinates,
    molecule: &Molecule,
    gradient: &[f64],
    hessian: &Matrix<f64>,
) -> Result<Transformed<'a>> {
    ctx.check_cancelled()?;
    check_hessian(hessian, coordinates.primitives().len())?;
    ctx.memory().check(TRANSFORM_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES)?;
    let stage = ctx.stage("internal_hessian_cartesian");
    let ctx = &*stage;
    let frame = complete(ctx, coordinates, molecule)?;
    let cartesian_gradient = frame.cartesian_gradient(gradient)?;
    let curvature = contracted(ctx, coordinates, molecule, gradient)?;
    let b = frame.wilson();
    let mut hessian = b.transpose().matmul(&hessian.matmul(b)?)?;
    add(&mut hessian, &curvature, 1.);
    finite(&hessian)?;
    Ok(Transformed {
        gradient: cartesian_gradient,
        hessian,
        rank: frame.rank(),
        gradient_defect: 0.,
        _storage: storage,
    })
}

/// H_q = B⁺ᵀ [H_x - K(g_q)] B⁺, with g_q = B⁺ᵀ g_x.
/// This chooses a minimum-norm redundant representation. A reverse transform
/// recovers the Hessian on the represented Cartesian tangent space, not an
/// arbitrary discarded rigid/gauge block. Rejects an unrepresented gradient
/// larger than [`GRADIENT_TOLERANCE`] times max(1, max_abs(g_x)).
///
/// # Errors
/// As [`to_cartesian`], plus a Cartesian gradient outside the represented space.
pub fn to_internal<'a>(
    ctx: &'a Ctx,
    coordinates: &Coordinates,
    molecule: &Molecule,
    gradient: &[f64],
    hessian: &Matrix<f64>,
) -> Result<Transformed<'a>> {
    ctx.check_cancelled()?;
    check_hessian(hessian, 3 * molecule.len())?;
    ctx.memory().check(TRANSFORM_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES)?;
    let stage = ctx.stage("internal_hessian_internal");
    let ctx = &*stage;
    let frame = complete(ctx, coordinates, molecule)?;
    let internal_gradient = frame.internal_gradient(gradient)?;
    let restored = frame.cartesian_gradient(&internal_gradient)?;
    let defect = restored
        .iter()
        .zip(gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let scale = gradient.iter().map(|v| v.abs()).fold(1., f64::max);
    if defect > GRADIENT_TOLERANCE * scale {
        return Err(invalid(
            "Cartesian gradient is outside the represented coordinate space",
        ));
    }
    let curvature = contracted(ctx, coordinates, molecule, &internal_gradient)?;
    let mut corrected = hessian.clone();
    add(&mut corrected, &curvature, -1.);
    let inverse = frame.pseudoinverse();
    let hessian = inverse.transpose().matmul(&corrected.matmul(inverse)?)?;
    finite(&hessian)?;
    Ok(Transformed {
        gradient: internal_gradient,
        hessian,
        rank: frame.rank(),
        gradient_defect: defect,
        _storage: storage,
    })
}

/// Change primitive representation at the same Cartesian geometry using both
/// curvature terms, via a Cartesian scalar model. Source and target may have
/// different row counts, redundancy or explicit frames. Both must span every
/// physical direction at this geometry; no frame is chosen or reset implicitly.
///
/// For constrained use, supply derivatives of one scalar with fixed multipliers.
/// This does not transport a projected BFGS history across changing multipliers,
/// establish a reset policy or claim that a singular source chart is invertible.
///
/// # Errors
/// As [`to_internal`] and [`to_cartesian`]. Peak admission is 11 MiB; only the
/// target's 3 MiB output reservation remains on return.
pub fn transport<'a>(
    ctx: &'a Ctx,
    molecule: &Molecule,
    source: &Coordinates,
    target: &Coordinates,
    gradient: &[f64],
    hessian: &Matrix<f64>,
) -> Result<Transformed<'a>> {
    ctx.check_cancelled()?;
    ctx.memory().check(TRANSPORT_BYTES)?;
    let cartesian = to_cartesian(ctx, source, molecule, gradient, hessian)?;
    to_internal(
        ctx,
        target,
        molecule,
        &cartesian.gradient,
        &cartesian.hessian,
    )
}

// Scratch belongs to the enclosing transform's reservation. Each primitive
// touches at most four atoms; never build all 512 Cartesian Hessians at once.
fn contracted(
    ctx: &Ctx,
    coordinates: &Coordinates,
    mol: &Molecule,
    weights: &[f64],
) -> Result<Matrix<f64>> {
    coordinates.values(ctx, mol)?;
    if weights.len() != coordinates.primitives().len() || weights.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "curvature weights must match the finite primitive coefficients",
        ));
    }
    let mut out = Matrix::zeros(3 * mol.len(), 3 * mol.len());
    for (p, &weight) in coordinates.primitives().iter().zip(weights) {
        ctx.check_cancelled()?;
        if weight == 0. {
            continue;
        }
        for &a in p.atoms() {
            for i in 3 * a..3 * a + 3 {
                ctx.check_cancelled()?;
                for &b in p.atoms() {
                    for j in 3 * b..3 * b + 3 {
                        let value = p.mixed(mol, i, j)?.derivative.derivative;
                        out.set(i, j, out.get(i, j) + weight * value);
                    }
                }
            }
        }
    }
    finite(&out)?;
    Ok(out)
}

fn complete<'a>(
    ctx: &'a Ctx,
    coordinates: &Coordinates,
    mol: &Molecule,
) -> Result<Linearization<'a>> {
    let frame = coordinates.linearize(ctx, mol)?;
    if frame.rank() == 0 || frame.missing_degrees() != 0 {
        return Err(invalid(
            "Hessian transforms require complete physical coordinate coverage",
        ));
    }
    Ok(frame)
}

fn check_hessian(matrix: &Matrix<f64>, size: usize) -> Result<()> {
    if matrix.rows() != size || matrix.cols() != size || !matrix.all_finite() {
        return Err(invalid(
            "Hessian must have the expected finite square shape",
        ));
    }
    let scale = matrix.as_slice().iter().map(|v| v.abs()).fold(1., f64::max);
    if !matrix.is_symmetric(SYMMETRY_TOLERANCE * scale) {
        return Err(invalid("Hessian must be symmetric"));
    }
    Ok(())
}

fn add(target: &mut Matrix<f64>, source: &Matrix<f64>, sign: f64) {
    for i in 0..target.rows() {
        for j in 0..target.cols() {
            target.set(i, j, target.get(i, j) + sign * source.get(i, j));
        }
    }
}

fn finite(matrix: &Matrix<f64>) -> Result<()> {
    if matrix.all_finite() {
        Ok(())
    } else {
        Err(numeric("nonfinite coordinate Hessian"))
    }
}

#[cfg(test)]
mod tests;
