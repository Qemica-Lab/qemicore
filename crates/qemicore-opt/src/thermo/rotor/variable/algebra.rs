use super::{Algebra, Ctx, Fourier, Inertia, Matrix, Result, Settings, Spectrum, finite, invalid};
use qemicore_tensor::{complex::Complex, linalg::eigh};

pub(super) struct Grid {
    pub overlap: Matrix<f64>,
    pub hamiltonian: Matrix<f64>,
    pub spectrum: Spectrum,
    pub algebra: Algebra,
}

pub(super) fn compute(
    ctx: &Ctx,
    inertia: Inertia<'_>,
    potential: Fourier<'_>,
    settings: Settings,
    points: usize,
) -> Result<Grid> {
    let (overlap, hamiltonian) = assemble(ctx, inertia, potential, settings.cutoff, points)?;
    let (spectrum, algebra) = solve(ctx, &overlap, &hamiltonian, potential, settings)?;
    Ok(Grid {
        overlap,
        hamiltonian,
        spectrum,
        algebra,
    })
}

// Weighted Fourier moments: sqrt(I/I0), V*sqrt(I/I0), and 1/sqrt(I/I0).
// Accumulating these first avoids O(points * cutoff²) pairwise quadrature.
fn moments(
    ctx: &Ctx,
    inertia: Inertia<'_>,
    potential: Fourier<'_>,
    cutoff: u32,
    points: usize,
) -> Result<Vec<[Complex; 3]>> {
    let mut moments = vec![[Complex::ZERO; 3]; 2 * cutoff as usize + 1];
    for j in 0..points {
        ctx.check_cancelled()?;
        let theta = std::f64::consts::TAU * j as f64 / points as f64;
        let mut metric = 1.;
        for (n, &[a, b]) in inertia.coefficients.iter().enumerate() {
            let (s, c) = ((n + 1) as f64 * theta).sin_cos();
            metric += (a / inertia.mean) * c + (b / inertia.mean) * s;
        }
        if !metric.is_finite() || metric <= 0. {
            return Err(invalid(
                "nonpositive sampled inertia despite supplied envelope",
            ));
        }
        let weight = metric.sqrt();
        let mut value = 0.;
        for (n, pair) in potential.coefficients.iter().enumerate() {
            let (s, c) = ((n + 1) as f64 * theta).sin_cos();
            value += pair[0].as_hartree() * c + pair[1].as_hartree() * s;
        }
        let weights = [weight, finite(value * weight)?, 1. / weight];
        for (n, entry) in moments.iter_mut().enumerate() {
            let (s, c) = (n as f64 * theta).sin_cos();
            for (sum, w) in entry.iter_mut().zip(weights) {
                *sum += Complex::new(c, -s).scale(w / points as f64);
            }
        }
    }
    Ok(moments)
}

pub(super) fn assemble(
    ctx: &Ctx,
    inertia: Inertia<'_>,
    potential: Fourier<'_>,
    cutoff: u32,
    points: usize,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let moments = moments(ctx, inertia, potential, cutoff, points)?;
    let n = 2 * cutoff as usize + 1;
    let mut overlap = Matrix::square(n);
    let mut h = Matrix::square(n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let mut s = Complex::ZERO;
            let mut e = Complex::ZERO;
            for (k, a) in super::super::components(i) {
                for (l, b) in super::super::components(j) {
                    let delta = k - l;
                    let mut entry = moments[delta.unsigned_abs() as usize];
                    if delta < 0 {
                        entry = entry.map(Complex::conj);
                    }
                    s += a.conj() * entry[0] * b;
                    e += a.conj()
                        * (entry[1] + entry[2].scale(f64::from(k * l) * (0.5 / inertia.mean)))
                        * b;
                }
            }
            let sv = finite(s.re)?;
            let hv = finite(e.re)?;
            finite(s.im)?;
            finite(e.im)?;
            overlap.set(i, j, sv);
            overlap.set(j, i, sv);
            h.set(i, j, hv);
            h.set(j, i, hv);
        }
    }
    Ok((overlap, h))
}

fn solve(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    h: &Matrix<f64>,
    potential: Fourier<'_>,
    settings: Settings,
) -> Result<(Spectrum, Algebra)> {
    let (weights, mut x) = eigh(ctx, overlap)?;
    let condition = finite(weights[weights.len() - 1] / weights[0])?;
    if weights[0] <= 0. || condition > 1e8 {
        return Err(invalid("variable-inertia overlap is numerically singular"));
    }
    for (j, w) in weights.iter().enumerate() {
        for i in 0..x.rows() {
            x.set(i, j, finite(x.get(i, j) / w.sqrt())?);
        }
    }
    ctx.check_cancelled()?;
    let scale = h.as_slice().iter().fold(0_f64, |a, b| a.max(b.abs()));
    if !scale.is_finite() || scale <= 0. {
        return Err(super::super::numeric());
    }
    let mut normalized = h.clone();
    for i in 0..h.rows() {
        for j in 0..h.cols() {
            normalized.set(i, j, h.get(i, j) / scale);
        }
    }
    let mut transformed = x.transpose().matmul(&normalized.matmul(&x)?)?;
    for i in 0..transformed.rows() {
        for j in 0..i {
            let average = finite(0.5 * transformed.get(i, j) + 0.5 * transformed.get(j, i))?;
            transformed.set(i, j, average);
            transformed.set(j, i, average);
        }
    }
    let transformed_scale = normalize(&mut transformed)?;
    let (levels, vectors) = eigh(ctx, &transformed)?;
    let residual = super::super::residual(ctx, &transformed, &levels, &vectors)?;
    let levels = levels
        .into_iter()
        .map(|e| finite(e * transformed_scale))
        .collect::<Result<Vec<_>>>()?;
    let coefficients = x.matmul(&vectors)?;
    let algebra = audit(ctx, &normalized, overlap, &coefficients, &levels, condition)?;
    if residual > 1e-10 {
        return Err(super::super::numeric());
    }
    let levels = levels
        .into_iter()
        .map(|e| finite(e * scale))
        .collect::<Result<_>>()?;
    ctx.check_cancelled()?;
    Ok((
        Spectrum {
            offset: potential.offset.as_hartree(),
            levels,
            cutoff: settings.cutoff,
            symmetry: settings.symmetry,
            residual: finite((residual * transformed_scale) * scale)?,
        },
        algebra,
    ))
}

fn normalize(matrix: &mut Matrix<f64>) -> Result<f64> {
    let scale = matrix.as_slice().iter().fold(0_f64, |a, b| a.max(b.abs()));
    if !matrix.all_finite() || !scale.is_finite() || scale <= 0. {
        return Err(super::super::numeric());
    }
    for i in 0..matrix.rows() {
        for j in 0..matrix.cols() {
            matrix.set(i, j, matrix.get(i, j) / scale);
        }
    }
    Ok(scale)
}

fn audit(
    ctx: &Ctx,
    h: &Matrix<f64>,
    s: &Matrix<f64>,
    c: &Matrix<f64>,
    levels: &[f64],
    condition: f64,
) -> Result<Algebra> {
    let hc = h.matmul(c)?;
    let sc = s.matmul(c)?;
    let norm = c.transpose().matmul(&sc)?;
    let mut error = 0_f64;
    let mut normalization = 0_f64;
    for (j, &e) in levels.iter().enumerate() {
        ctx.check_cancelled()?;
        let scale = c.column(j).iter().fold(0_f64, |a, b| a.max(b.abs()));
        for i in 0..c.rows() {
            error = error.max(finite((hc.get(i, j) - e * sc.get(i, j)) / scale)?.abs());
            normalization =
                normalization.max(finite(norm.get(i, j) - if i == j { 1. } else { 0. })?.abs());
        }
    }
    if error > 1e-9 || normalization > 1e-9 {
        return Err(super::super::numeric());
    }
    Ok(Algebra {
        generalized_residual: error,
        normalization_error: normalization,
        overlap_condition: condition,
    })
}
