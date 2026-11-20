use super::{C, Ctx, Matrix, Reference, Result, Rotation, h, invalid};

pub(super) fn validate_inputs(ctx: &Ctx, r: Reference<'_>, fields: &[Matrix<C>]) -> Result<()> {
    ctx.check_cancelled()?;
    let n = r.overlap.rows();
    if n == 0 || fields.is_empty() {
        return Err(invalid("nonempty reference and perturbations required"));
    }
    h::validate(ctx, r.overlap)?;
    for s in 0..2 {
        let c = r.coefficients[s];
        if c.rows() != n || c.cols() == 0 || c.cols() > n || r.occupied[s] > c.cols() {
            return Err(invalid("invalid orbital dimensions or occupations"));
        }
        validate_output(ctx, r.fock[s], n, false)?;
        if c.as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(invalid("finite orbital coefficients required"));
        }
    }
    if r.restricted
        && (r.occupied[0] != r.occupied[1]
            || r.coefficients[0].cols() != r.coefficients[1].cols()
            || r.coefficients[0].as_slice() != r.coefficients[1].as_slice()
            || r.fock[0].as_slice() != r.fock[1].as_slice())
    {
        return Err(invalid(
            "restricted response requires identical spin references",
        ));
    }
    for v in fields {
        validate_output(ctx, v, n, false)?;
    }
    Ok(())
}

pub(super) fn validate_frame(ctx: &Ctx, r: Reference<'_>) -> Result<()> {
    let (values, _) = h::eigh(ctx, r.overlap)?;
    let scale = values.iter().fold(1_f64, |a, b| a.max(b.abs()));
    if values.iter().any(|&x| x < -1e-12 * scale) {
        return Err(invalid("positive semidefinite metric required"));
    }
    for s in 0..2 {
        let c = r.coefficients[s];
        let metric = h::congruence(ctx, r.overlap, c)?;
        for j in 0..metric.cols() {
            for i in 0..metric.rows() {
                let z = metric.get(i, j) - C::real(f64::from(i == j));
                if z.re.hypot(z.im) > 1e-8 {
                    return Err(invalid("metric-orthonormal frame required"));
                }
            }
        }
        let f = h::congruence(ctx, r.fock[s], c)?;
        let scale = f
            .as_slice()
            .iter()
            .fold(1_f64, |a, z| a.max(z.re.abs()).max(z.im.abs()));
        for i in 0..r.occupied[s] {
            for a in r.occupied[s]..f.rows() {
                let z = f.get(a, i);
                if (z.re / scale).hypot(z.im / scale) > 1e-8 {
                    return Err(invalid("stationary occupied/virtual reference required"));
                }
            }
        }
    }
    ctx.check_cancelled()
}

pub(super) fn validate_output(ctx: &Ctx, m: &Matrix<C>, n: usize, zero: bool) -> Result<()> {
    if m.rows() != n || m.cols() != n {
        return Err(invalid("operator returned wrong matrix shape"));
    }
    h::validate(ctx, m)?;
    if zero && m.as_slice().iter().any(|&z| z != C::ZERO) {
        return Err(invalid(
            "linear response must map zero to zero before projection",
        ));
    }
    Ok(())
}

pub(super) fn columns(c: &Matrix<C>, first: usize, end: usize) -> Matrix<C> {
    let mut out = Matrix::zeros(c.rows(), end - first);
    for j in first..end {
        for i in 0..c.rows() {
            out.set(i, j - first, c.get(i, j));
        }
    }
    out
}
pub(super) fn combine(a: &Matrix<C>, b: &Matrix<C>, factor: f64) -> Result<Matrix<C>> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(invalid("matrix shape mismatch"));
    }
    let out = Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(factor))
            .collect(),
    )?;
    if out
        .as_slice()
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(invalid("nonfinite response arithmetic"));
    }
    Ok(out)
}
pub(super) fn scaled(a: &Matrix<C>, factor: f64) -> Result<Matrix<C>> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|z| z.scale(factor)).collect(),
    )
}
pub(super) fn project(
    ctx: &Ctx,
    a: &Matrix<C>,
    left: &Matrix<C>,
    right: &Matrix<C>,
) -> Result<Matrix<C>> {
    h::matmul(ctx, &h::adjoint(ctx, left)?, &h::matmul(ctx, a, right)?)
}
pub(super) fn density(ctx: &Ctx, occupied: &Matrix<C>) -> Result<Matrix<C>> {
    let mut p = Matrix::square(occupied.rows());
    for j in 0..p.cols() {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let z = (0..occupied.cols()).fold(C::ZERO, |sum, o| {
                sum + occupied.get(i, o) * occupied.get(j, o).conj()
            });
            let z = if i == j { C::real(z.re) } else { z };
            p.set(i, j, z);
            p.set(j, i, z.conj());
        }
    }
    h::validate(ctx, &p)?;
    Ok(p)
}
pub(super) fn hermitian_sum(ctx: &Ctx, a: &Matrix<C>) -> Result<Matrix<C>> {
    let mut p = Matrix::square(a.rows());
    for j in 0..p.cols() {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let z = if i == j {
                C::real(2. * a.get(i, i).re)
            } else {
                a.get(i, j) + a.get(j, i).conj()
            };
            p.set(i, j, z);
            p.set(j, i, z.conj());
        }
    }
    h::validate(ctx, &p)?;
    Ok(p)
}
pub(super) fn trace(ctx: &Ctx, p: &Matrix<C>, v: &Matrix<C>) -> Result<f64> {
    let mut sum = 0.;
    for j in 0..p.cols() {
        ctx.check_cancelled()?;
        for i in 0..p.rows() {
            sum += (p.get(i, j) * v.get(j, i)).re;
        }
    }
    if !sum.is_finite() {
        return Err(invalid("nonfinite trace"));
    }
    Ok(sum)
}
pub(super) fn pack(blocks: &[Matrix<C>]) -> Rotation {
    blocks
        .iter()
        .flat_map(|m| {
            let mut real = Matrix::zeros(m.rows(), m.cols());
            let mut imaginary = real.clone();
            for j in 0..m.cols() {
                for i in 0..m.rows() {
                    real.set(i, j, m.get(i, j).re);
                    imaginary.set(i, j, m.get(i, j).im);
                }
            }
            [real, imaginary]
        })
        .collect()
}
pub(super) fn unpack(real: &Matrix<f64>, imaginary: &Matrix<f64>) -> Result<Matrix<C>> {
    Matrix::from_col_major(
        real.rows(),
        real.cols(),
        real.as_slice()
            .iter()
            .zip(imaginary.as_slice())
            .map(|(&r, &i)| C::new(r, i))
            .collect(),
    )
}
