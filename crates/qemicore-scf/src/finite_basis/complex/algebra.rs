use super::{C, Ctx, Hamiltonian, Matrix, Result, hermitian, invalid, numeric};
use qemicore_tensor::reduce;

pub(super) fn orthogonalizer(
    ctx: &Ctx,
    s: &Matrix<C>,
    occupied: usize,
    threshold: f64,
) -> Result<Matrix<C>> {
    let (values, v) = hermitian::eigh(ctx, s)?;
    let scale = values.iter().fold(1_f64, |a, b| a.max(b.abs()));
    if values.iter().any(|&x| x < -1e-12 * scale) {
        return Err(invalid("overlap must be positive semidefinite"));
    }
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > threshold)
        .map(|(i, _)| i)
        .collect();
    if keep.len() < occupied || keep.is_empty() {
        return Err(invalid("retained overlap space cannot hold occupations"));
    }
    let mut x = Matrix::zeros(s.rows(), keep.len());
    for (j, &old) in keep.iter().enumerate() {
        ctx.check_cancelled()?;
        let scale = 1. / values[old].sqrt();
        for i in 0..s.rows() {
            x.set(i, j, v.get(i, old).scale(scale));
        }
    }
    orthonormal(ctx, s, &x)?;
    Ok(x)
}

pub(super) fn orthonormal(ctx: &Ctx, s: &Matrix<C>, c: &Matrix<C>) -> Result<()> {
    let metric = hermitian::congruence(ctx, s, c)?;
    for j in 0..metric.cols() {
        for i in 0..metric.rows() {
            if mag(metric.get(i, j) - C::real(f64::from(i == j))) > 1e-8 {
                return Err(invalid("orbital frame must be metric-orthonormal"));
            }
        }
    }
    Ok(())
}

pub(super) fn guess(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    x: &Matrix<C>,
    guess: Option<&Matrix<C>>,
) -> Result<Matrix<C>> {
    let Some(c) = guess else {
        return diagonalize(ctx, h.core, x);
    };
    if c.rows() != x.rows() || c.cols() != x.cols() {
        return Err(invalid("guess must span the retained metric space"));
    }
    orthonormal(ctx, h.overlap, c)?;
    let sc = hermitian::matmul(ctx, h.overlap, c)?;
    let z = hermitian::matmul(ctx, &hermitian::adjoint(ctx, x)?, &sc)?;
    let projected = hermitian::matmul(ctx, x, &z)?;
    if difference(&projected, c) > 1e-8 * max(c).max(1.) {
        return Err(invalid("guess includes discarded overlap directions"));
    }
    Ok(c.clone())
}

pub(super) fn diagonalize(ctx: &Ctx, f: &Matrix<C>, x: &Matrix<C>) -> Result<Matrix<C>> {
    let transformed = hermitian::congruence(ctx, f, x)?;
    let (_, v) = hermitian::eigh(ctx, &transformed)?;
    hermitian::matmul(ctx, x, &v)
}

pub(super) fn density(ctx: &Ctx, c: &Matrix<C>, occupied: usize) -> Result<Matrix<C>> {
    let mut p = Matrix::zeros(c.rows(), c.rows());
    for j in 0..c.rows() {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let z = reduce::try_sum_in_order(
                C::ZERO,
                (0..occupied)
                    .map(|o| Ok::<_, qemicore_common::QError>(c.get(i, o) * c.get(j, o).conj())),
            )?;
            let z = if i == j { C::real(z.re) } else { z };
            p.set(i, j, z);
            p.set(j, i, z.conj());
        }
    }
    hermitian::validate(ctx, &p)?;
    Ok(p)
}

pub(super) fn combine(a: &Matrix<C>, b: &Matrix<C>, factor: f64) -> Result<Matrix<C>> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(invalid("matrix shape mismatch"));
    }
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(factor))
            .collect(),
    )
}
pub(super) fn scaled(a: &Matrix<C>, factor: f64) -> Result<Matrix<C>> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|z| z.scale(factor)).collect(),
    )
}

pub(super) fn error(
    ctx: &Ctx,
    s: &Matrix<C>,
    p: &Matrix<C>,
    f: &Matrix<C>,
    x: &Matrix<C>,
) -> Result<Matrix<C>> {
    let fp = hermitian::matmul(ctx, f, p)?;
    let fps = hermitian::matmul(ctx, &fp, s)?;
    let sp = hermitian::matmul(ctx, s, p)?;
    let spf = hermitian::matmul(ctx, &sp, f)?;
    let e = combine(&fps, &spf, -1.)?;
    let ex = hermitian::matmul(ctx, &e, x)?;
    hermitian::matmul(ctx, &hermitian::adjoint(ctx, x)?, &ex)
}

pub(super) fn norm(pair: &[Matrix<C>; 2]) -> Result<f64> {
    let scale = max(&pair[0]).max(max(&pair[1]));
    if scale == 0. {
        return Ok(0.);
    }
    let squared = reduce::try_sum_in_order(
        0.,
        pair.iter().flat_map(Matrix::as_slice).map(|z| {
            let r = z.re / scale;
            let i = z.im / scale;
            Ok::<_, qemicore_common::QError>(r * r + i * i)
        }),
    )?;
    let norm = scale * squared.sqrt();
    if norm.is_finite() {
        Ok(norm)
    } else {
        Err(numeric("nonfinite commutator norm"))
    }
}

pub(super) fn trace(ctx: &Ctx, p: &Matrix<C>, a: &Matrix<C>) -> Result<f64> {
    hermitian::validate(ctx, p)?;
    hermitian::validate(ctx, a)?;
    if p.rows() != a.rows() {
        return Err(invalid("trace shape mismatch"));
    }
    let value = reduce::try_sum_in_order(
        0.,
        (0..p.rows())
            .flat_map(|j| (0..=j).map(move |i| (i, j)))
            .map(|(i, j)| {
                let z = p.get(i, j) * a.get(j, i);
                Ok::<_, qemicore_common::QError>(if i == j { z.re } else { 2. * z.re })
            }),
    )?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("nonfinite energy contraction"))
    }
}

pub(super) fn canonicalize(
    ctx: &Ctx,
    f: &Matrix<C>,
    c: &Matrix<C>,
    occupied: usize,
) -> Result<(Vec<f64>, Matrix<C>)> {
    let m = hermitian::congruence(ctx, f, c)?;
    let r = c.cols();
    let mut rotation = Matrix::zeros(r, r);
    let mut energies = vec![0.; r];
    for (start, end) in [(0, occupied), (occupied, r)] {
        if start == end {
            continue;
        }
        let n = end - start;
        let mut block = Matrix::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                block.set(i, j, m.get(start + i, start + j));
            }
        }
        let (values, v) = hermitian::eigh(ctx, &block)?;
        for j in 0..n {
            energies[start + j] = values[j];
            for i in 0..n {
                rotation.set(start + i, start + j, v.get(i, j));
            }
        }
    }
    Ok((energies, hermitian::matmul(ctx, c, &rotation)?))
}

pub(super) fn pack(matrices: &[Matrix<C>; 2]) -> Matrix<f64> {
    let n = matrices[0].rows();
    let m = matrices[0].cols();
    let mut out = Matrix::zeros(4 * n, m);
    for j in 0..m {
        for (spin, a) in matrices.iter().enumerate() {
            for i in 0..n {
                let z = a.get(i, j);
                out.set(2 * spin * n + 2 * i, j, z.re);
                out.set(2 * spin * n + 2 * i + 1, j, z.im);
            }
        }
    }
    out
}
pub(super) fn unpack(m: &Matrix<f64>, n: usize) -> Result<[Matrix<C>; 2]> {
    if m.rows() != 4 * n || m.cols() != n {
        return Err(invalid("complex DIIS packing shape mismatch"));
    }
    let mut out = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    for j in 0..n {
        for (spin, a) in out.iter_mut().enumerate() {
            for i in 0..n {
                a.set(
                    i,
                    j,
                    C::new(
                        m.get(2 * spin * n + 2 * i, j),
                        m.get(2 * spin * n + 2 * i + 1, j),
                    ),
                );
            }
        }
    }
    Ok(out)
}
pub(super) fn difference(a: &Matrix<C>, b: &Matrix<C>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .fold(0_f64, |s, (&a, &b)| s.max(mag(a - b)))
}
fn max(a: &Matrix<C>) -> f64 {
    a.as_slice().iter().fold(0_f64, |s, &z| s.max(mag(z)))
}
fn mag(z: C) -> f64 {
    z.re.hypot(z.im)
}
