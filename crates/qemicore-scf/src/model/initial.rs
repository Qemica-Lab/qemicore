//! Explicit full-rank guesses; no implicit repair, transport or root certificate.
use crate::driver::Prepared;
use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_tensor::dense::Matrix;

const METRIC_TOLERANCE: f64 = 1e-8;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.initial_orbitals".into(),
        message: message.into(),
    }
}

pub(super) fn validate_shape(initial: &Matrix<f64>) -> Result<()> {
    if !(1..=32).contains(&initial.rows())
        || initial.cols() != initial.rows()
        || !initial.all_finite()
    {
        return Err(invalid(
            "requires a finite square full orbital frame of dimension 1..=32",
        ));
    }
    Ok(())
}

// The caller holds the existing 16 MiB solver reservation. All extra matrices
// and bounded canonical hash buffers fit that class at n<=32; only a short
// fingerprint survives alongside the existing funded reference.
pub(super) fn prepare(
    ctx: &Ctx,
    prep: &Prepared,
    initial: &Matrix<f64>,
) -> Result<(Matrix<f64>, Option<String>)> {
    ctx.check_cancelled()?;
    if initial.rows() != prep.nbf || prep.x.cols() != prep.nbf {
        return Err(invalid(
            "requires the complete unprojected target AO space in its supplied order",
        ));
    }
    let metric = initial.transpose().matmul(&prep.overlap)?.matmul(initial)?;
    if !metric.all_finite()
        || (0..prep.nbf).any(|i| {
            (0..prep.nbf)
                .any(|j| (metric.get(i, j) - if i == j { 1. } else { 0. }).abs() > METRIC_TOLERANCE)
        })
    {
        return Err(invalid(
            "initial orbitals must satisfy C^T S C = I within 1e-8 in the target metric; no implicit orthogonalization",
        ));
    }
    let hash = content_hash(
        &(initial.rows(), initial.cols(), initial.as_slice()),
        "model-rohf-initial-orbitals/1",
    )?
    .to_string();
    ctx.check_cancelled()?;
    Ok((initial.clone(), Some(hash)))
}

/// A supplied spin-summed starting density: square over the target AOs,
/// finite and symmetric. It only starts the iteration; nothing is inferred.
pub(crate) fn validate_density(density: &Matrix<f64>, nbf: usize) -> Result<()> {
    let symmetric = (0..density.rows()).all(|i| {
        (0..i).all(|j| {
            let (a, b) = (density.get(i, j), density.get(j, i));
            (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.0)
        })
    });
    if density.rows() != nbf || density.cols() != nbf || !density.all_finite() || !symmetric {
        return Err(QError::InvalidInput {
            field: "scf.model.initial_density".into(),
            message: "requires a finite symmetric density over the complete target AO space".into(),
        });
    }
    Ok(())
}
