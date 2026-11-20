//! Final orbital labels must describe the density that actually converged.
//! This is post-SCF block canonicalization, not iterative root selection.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, operator::matrix_bytes, workspace::Reservation};

/// Conservative extra scratch for final occupied/virtual canonicalization.
/// Ordinary diagonalization storage and caller-owned inputs are additional.
///
/// # Errors
/// Refuses dimension/byte arithmetic overflow.
pub fn workspace_bytes(functions: usize) -> Result<u64> {
    matrix_bytes::<f64>(functions)?
        .checked_mul(16)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| invalid("workspace size overflow"))
}

#[derive(Clone, Copy)]
pub(crate) struct Occupied<'a> {
    pub overlap: &'a Matrix<f64>,
    pub density: &'a Matrix<f64>,
    pub count: usize,
    pub scale: f64,
    pub convergence: f64,
}

impl Occupied<'_> {
    fn tolerance(&self) -> f64 {
        self.convergence.sqrt().clamp(1e-7, 1e-3) * self.density.max_abs().max(1.)
    }

    fn matches(&self, coefficients: &Matrix<f64>) -> bool {
        let reconstructed = super::density_from_coefficients(
            coefficients,
            self.count,
            coefficients.rows(),
            self.scale,
        );
        if !reconstructed.all_finite() {
            return false;
        }
        // One fold over the density, not one per compared element.
        let tolerance = self.tolerance();
        reconstructed
            .as_slice()
            .iter()
            .zip(self.density.as_slice())
            .all(|(a, b)| (a - b).abs() <= tolerance)
    }
}

pub(crate) fn diagonalize(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    x: &Matrix<f64>,
    root: Occupied<'_>,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    let n = fock.rows();
    let rank = x.cols();
    if n == 0
        || rank == 0
        || fock.cols() != n
        || x.rows() != n
        || rank > n
        || root.count > rank
        || root.overlap.rows() != n
        || root.overlap.cols() != n
        || root.density.rows() != n
        || root.density.cols() != n
        || !root.density.all_finite()
        || !root.overlap.all_finite()
        || !x.all_finite()
        || !matches!(root.scale, 1. | 2.)
        || !root.convergence.is_finite()
        || root.convergence <= 0.
    {
        return Err(invalid(
            "invalid final occupation, metric, density or frame shape",
        ));
    }
    // New storage beyond ordinary diagonalization: one reconstructed density
    // on the matching path, or at most sixteen matrix-equivalents for fallback.
    let bytes = matrix_bytes::<f64>(n)?;
    ctx.memory().check(bytes)?;
    let density_memory = Reservation::new(ctx, bytes)?;
    let ordinary = super::diagonalize(ctx, fock, x)?;
    if root.matches(&ordinary.1) {
        return Ok(ordinary);
    }
    drop(ordinary);
    drop(density_memory);
    recover(ctx, fock, x, root)
}

fn recover(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    x: &Matrix<f64>,
    root: Occupied<'_>,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = fock.rows();
    let rank = x.cols();
    let extra = workspace_bytes(n)?;
    // Small buffers still need admission even below Reservation's accounting
    // threshold. The matching-path reservation has already been released.
    ctx.memory().check(extra)?;
    let _fallback_memory = Reservation::new(ctx, extra)?;
    let residual = super::commutator_error(fock, root.density, root.overlap)?.norm();
    if !residual.is_finite() || residual > root.convergence {
        return Err(invalid(
            "density is not stationary at the requested convergence",
        ));
    }
    // P/scale represents an idempotent projector, also when X is rectangular.
    let single = Matrix::from_col_major(
        n,
        n,
        root.density
            .as_slice()
            .iter()
            .map(|v| v / root.scale)
            .collect(),
    )?;
    let projector = symmetric(crate::levelshift::occupied_projector(
        x,
        root.overlap,
        &single,
    )?);
    drop(single);
    let (occupations, vectors) = linalg::eigh(ctx, &projector)?;
    let virtuals = rank - root.count;
    for (i, &value) in occupations.iter().enumerate() {
        let expected = f64::from(u8::from(i >= virtuals));
        if (value - expected).abs() > 1e-6 {
            return Err(invalid(
                "converged density is not the declared retained-space projector",
            ));
        }
    }
    let retained_fock = symmetric(x.transpose().matmul(fock)?.matmul(x)?);
    let mut frame = Matrix::zeros(rank, rank);
    let mut energies = Vec::with_capacity(rank);
    for (start, count, destination) in [(virtuals, root.count, 0), (0, virtuals, root.count)] {
        ctx.check_cancelled()?;
        if count == 0 {
            continue;
        }
        let mut block = Matrix::zeros(rank, count);
        for j in 0..count {
            for i in 0..rank {
                block.set(i, j, vectors.get(i, start + j));
            }
        }
        let projected = symmetric(block.transpose().matmul(&retained_fock)?.matmul(&block)?);
        let (values, rotation) = linalg::eigh(ctx, &projected)?;
        let canonical = block.matmul(&rotation)?;
        for j in 0..count {
            for i in 0..rank {
                frame.set(i, destination + j, canonical.get(i, j));
            }
        }
        energies.extend(values);
    }
    let mut coefficients = x.matmul(&frame)?;
    linalg::fix_phase(&mut coefficients);
    if !root.matches(&coefficients) {
        return Err(invalid(
            "occupied canonical frame does not reproduce the converged density",
        ));
    }
    ctx.check_cancelled()?;
    Ok((energies, coefficients))
}

fn symmetric(mut matrix: Matrix<f64>) -> Matrix<f64> {
    for i in 0..matrix.rows() {
        for j in 0..i {
            let value = 0.5 * matrix.get(i, j) + 0.5 * matrix.get(j, i);
            matrix.set(i, j, value);
            matrix.set(j, i, value);
        }
    }
    matrix
}

fn invalid(message: &str) -> QError {
    QError::Numeric {
        operation: "SCF occupied-frame canonicalization".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
