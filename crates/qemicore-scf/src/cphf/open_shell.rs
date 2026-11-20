//! Static spin-independent one-electron response of UHF and ROHF references.
//!
//! Each UHF spin gradient is `2 V_ai`, and both channels are solved together:
//! Coulomb couples them while exchange remains spin diagonal. ROHF projects
//! that gradient onto closed→open, closed→virtual and open→virtual rotations,
//! with factors 2, 4 and 2. The response is the gradient/rotation contraction.
//! Effective ROHF orbital energies never enter this equation.
//! The returned tensor is `-d²E/dλ_k dλ_l` for `H = H₀ + Σ λ_k V_k`;
//! with electronic position operators, this is the electric polarizability.
//!
//! Inputs must describe a stationary, orthonormal reference in its AO metric.
//! The projected gradient is checked, but the unavailable overlap metric cannot
//! be checked here. Positive curvature is tested along CG search directions,
//! not certified over the entire stability space. No XC kernel, spin-flip,
//! picture change, moving-basis derivative or finite-frequency response is added.
//! ERIs must obey their provider's integral symmetry conventions; shape and
//! finiteness validation does not certify a physical two-electron Hamiltonian.

use super::{Response, conjugate_gradient_rotation, virtual_occupied};
use crate::soscf::{self, Rotation, SecondOrder};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, reduce, workspace::Reservation};

/// Relative projected-gradient ceiling for a supplied reference.
pub const REFERENCE_TOLERANCE: f64 = 1e-6;

/// Conservative matrix/rotation/response peak, in fixed MiB classes.
/// Caller-owned inputs, integral storage and integral-provider scratch are extra.
/// The shared Hessian constructor also requires `16 * functions^2 * 8` free
/// bytes for its admission-only check while this reservation is held.
/// The returned response is admission-only once the call returns.
///
/// # Errors
/// Refuses empty dimensions and arithmetic/allocation overflow.
pub fn workspace_bytes(functions: usize, perturbations: usize) -> Result<u64> {
    if functions == 0 || perturbations == 0 {
        return Err(invalid(
            "a nonempty AO space and perturbation set are required",
        ));
    }
    let bytes = functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(160usize.checked_add(perturbations.checked_mul(4)?)?))
        .and_then(|n| n.checked_add(perturbations.checked_mul(perturbations)?))
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(perturbations.checked_mul(512)?))
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("response workspace overflow"))?;
    u64::try_from((bytes >> 20) << 20).map_err(|_| invalid("response workspace overflow"))
}

/// Coupled UHF response to the same AO operator in both spin channels.
/// Occupations may differ, and one channel may be empty.
///
/// # Errors
/// Refuses malformed/nonfinite inputs, a nonstationary reference, numerical
/// breakdown/nonpositive search curvature, insufficient memory and cancellation.
pub fn solve_uhf(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    validate(ctx, fock, coefficients, occupation, eri, perturbations)?;
    uhf_response(ctx, fock, coefficients, occupation, eri, perturbations)
}

pub(super) fn uhf_response(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    eri: &dyn TwoElectron<Value = f64>,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    let _memory = Reservation::new(
        ctx,
        workspace_bytes(coefficients[0].rows(), perturbations.len())?,
    )?;
    let stage = ctx.stage("cphf/uhf");
    let ctx = stage.ctx();
    ctx.check_cancelled()?;
    let problem = soscf::Uhf::new(ctx, fock, coefficients, occupation, eri)?;
    stationary(&problem, fock)?;
    let mut gradients = Vec::with_capacity(perturbations.len());
    for v in perturbations {
        ctx.check_cancelled()?;
        gradients.push(vec![
            soscf::scaled(&virtual_occupied(v, coefficients[0], occupation[0])?, 2.),
            soscf::scaled(&virtual_occupied(v, coefficients[1], occupation[1])?, 2.),
        ]);
    }
    responses(ctx, &problem, &gradients)
}

/// ROHF response in the nonredundant shared-orbital rotation space.
/// `fock` must contain the physical alpha/beta matrices, not effective Fock.
///
/// # Errors
/// As [`solve_uhf`]; also refuses beta occupation above alpha occupation.
pub fn solve_rohf(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupation: [usize; 2],
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    validate(ctx, fock, [coefficients; 2], occupation, eri, perturbations)?;
    rohf_response(ctx, fock, coefficients, occupation, eri, perturbations)
}

pub(super) fn rohf_response(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupation: [usize; 2],
    eri: &dyn TwoElectron<Value = f64>,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    if occupation[1] > occupation[0] {
        return Err(invalid("ROHF requires alpha occupation >= beta"));
    }
    let _memory = Reservation::new(
        ctx,
        workspace_bytes(coefficients.rows(), perturbations.len())?,
    )?;
    let stage = ctx.stage("cphf/rohf");
    let ctx = stage.ctx();
    ctx.check_cancelled()?;
    let problem = soscf::Rohf::new(ctx, fock, coefficients, occupation, eri)?;
    stationary(&problem, fock)?;
    let mut gradients = Vec::with_capacity(perturbations.len());
    for v in perturbations {
        ctx.check_cancelled()?;
        let mo = coefficients.transpose().matmul(v)?.matmul(coefficients)?;
        let [alpha, beta] = occupation;
        gradients.push(vec![
            block(&mo, beta..alpha, 0..beta, 2.),
            block(&mo, alpha..mo.rows(), 0..beta, 4.),
            block(&mo, alpha..mo.rows(), beta..alpha, 2.),
        ]);
    }
    responses(ctx, &problem, &gradients)
}

fn block(
    m: &Matrix<f64>,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    factor: f64,
) -> Matrix<f64> {
    let mut out = Matrix::zeros(rows.len(), cols.len());
    for (j, c) in cols.enumerate() {
        for (i, r) in rows.clone().enumerate() {
            out.set(i, j, factor * m.get(r, c));
        }
    }
    out
}

fn responses(ctx: &Ctx, problem: &dyn SecondOrder, gradients: &[Rotation]) -> Result<Response> {
    let mut result = Response {
        tensor: vec![vec![0.; gradients.len()]; gradients.len()],
        iterations: Vec::with_capacity(gradients.len()),
        residual: 0.,
    };
    for (k, rhs) in gradients.iter().enumerate() {
        ctx.check_cancelled()?;
        let (rotation, iterations, residual) = conjugate_gradient_rotation(ctx, problem, rhs)?;
        result.iterations.push(iterations);
        result.residual = result.residual.max(residual);
        for (l, other) in gradients.iter().enumerate() {
            let value = soscf::dot(other, &rotation);
            if !value.is_finite() {
                return Err(invalid("nonfinite response contraction"));
            }
            result.tensor[k][l] = value;
        }
    }
    ctx.check_cancelled()?;
    Ok(result)
}

pub(crate) fn stationary(problem: &dyn SecondOrder, fock: [&Matrix<f64>; 2]) -> Result<()> {
    let scale = reduce::try_sum_in_order(
        0.,
        fock.iter()
            .flat_map(|f| f.as_slice())
            .map(|v| Ok::<_, QError>(v * v)),
    )?
    .sqrt()
    .max(1.);
    let residual = soscf::norm(&problem.gradient()?);
    if !scale.is_finite() || !residual.is_finite() || residual > REFERENCE_TOLERANCE * scale {
        return Err(invalid(
            "the supplied reference is not stationary in its orbital-rotation space",
        ));
    }
    Ok(())
}

pub(crate) fn validate(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    eri: &Repulsion,
    perturbations: &[Matrix<f64>],
) -> Result<()> {
    validate_reference(ctx, fock, coefficients, occupation, perturbations)?;
    let n = coefficients[0].rows();
    validate_integrals(ctx, eri, n)
}

pub(crate) fn validate_reference(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    perturbations: &[Matrix<f64>],
) -> Result<()> {
    ctx.check_cancelled()?;
    let n = coefficients[0].rows();
    workspace_bytes(n, perturbations.len())?;
    for s in 0..2 {
        if coefficients[s].rows() != n
            || coefficients[s].cols() == 0
            || coefficients[s].cols() > n
            || occupation[s] > coefficients[s].cols()
        {
            return Err(invalid("nonconforming coefficients or occupations"));
        }
        finite_slice(ctx, coefficients[s].as_slice())?;
    }
    for matrix in fock.into_iter().chain(perturbations) {
        if matrix.rows() != n || matrix.cols() != n {
            return Err(invalid("nonconforming Fock matrix or perturbation"));
        }
        finite_slice(ctx, matrix.as_slice())?;
        let scale = matrix
            .as_slice()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..i {
                if (matrix.get(i, j) - matrix.get(j, i)).abs() > 1e-12 * scale {
                    return Err(invalid("Fock matrices and perturbations must be symmetric"));
                }
            }
        }
    }
    Ok(())
}

fn validate_integrals(ctx: &Ctx, eri: &Repulsion, n: usize) -> Result<()> {
    match eri {
        Repulsion::Dense(values) => {
            if n.checked_pow(4) != Some(values.len()) {
                return Err(invalid("nonconforming dense integrals"));
            }
            finite_slice(ctx, values)?;
        }
        Repulsion::Packed(packed) => {
            if packed.n() != n {
                return Err(invalid("nonconforming packed integrals"));
            }
            finite_slice(ctx, packed.values())?;
        }
        Repulsion::Fitted(f) => {
            if f.nbf != n || f.naux.checked_mul(n).and_then(|v| v.checked_mul(n)) != Some(f.b.len())
            {
                return Err(invalid("nonconforming fitted integrals"));
            }
            finite_slice(ctx, &f.b)?;
        }
        Repulsion::FittedPacked(f) => {
            if f.nbf != n || qemicore_ints::df::pair_count(n).checked_mul(f.naux) != Some(f.b.len())
            {
                return Err(invalid("nonconforming fitted integrals"));
            }
            finite_slice(ctx, &f.b)?;
        }
        Repulsion::Direct(d) => {
            if d.nbf() != n {
                return Err(invalid("nonconforming direct integrals"));
            }
        }
    }
    Ok(())
}

fn finite_slice(ctx: &Ctx, values: &[f64]) -> Result<()> {
    for chunk in values.chunks(8192) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite reference, integral or perturbation"));
        }
    }
    Ok(())
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.open_shell".into(),
        message: message.into(),
    }
}
