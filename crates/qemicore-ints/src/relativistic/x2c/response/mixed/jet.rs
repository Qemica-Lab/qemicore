//! Fixed-order matrix product rules and implicit positive-root derivatives.
use super::{Ctx, HyperDual, Matrix, Result, combine, numeric, root_pair, scale, symmetric};

pub(super) struct Jet(pub [Matrix<f64>; 4]);
impl Jet {
    pub(super) fn constant(v: Matrix<f64>) -> Self {
        let [a, b, ab] = std::array::from_fn(|_| Matrix::zeros(v.rows(), v.cols()));
        Self([v, a, b, ab])
    }
    pub(super) fn mul(&self, b: &Self) -> Result<Self> {
        let [v, a, c, ac] = &self.0;
        let [w, x, y, xy] = &b.0;
        Ok(Self([
            v.matmul(w)?,
            a.matmul(w)?.axpy(1., &v.matmul(x)?)?,
            c.matmul(w)?.axpy(1., &v.matmul(y)?)?,
            ac.matmul(w)?
                .axpy(1., &a.matmul(y)?)?
                .axpy(1., &c.matmul(x)?)?
                .axpy(1., &v.matmul(xy)?)?,
        ]))
    }
    pub(super) fn add(&self, b: &Self) -> Result<Self> {
        Ok(Self([
            self.0[0].axpy(1., &b.0[0])?,
            self.0[1].axpy(1., &b.0[1])?,
            self.0[2].axpy(1., &b.0[2])?,
            self.0[3].axpy(1., &b.0[3])?,
        ]))
    }
    pub(super) fn transpose(&self) -> Self {
        Self(self.0.each_ref().map(Matrix::transpose))
    }
    pub(super) fn scaled(&self, x: f64) -> Self {
        Self(self.0.each_ref().map(|m| scale(m, x)))
    }
    pub(super) fn output(
        &self,
        value: &Matrix<f64>,
        symmetrize: bool,
    ) -> Result<Matrix<HyperDual>> {
        if self.0.iter().any(|m| !m.all_finite()) || !value.all_finite() {
            return Err(numeric("nonfinite mixed X2C response"));
        }
        let derivatives: [_; 3] = std::array::from_fn(|k| {
            if symmetrize {
                symmetric(&self.0[k + 1])
            } else {
                self.0[k + 1].clone()
            }
        });
        let mut out = Matrix::zeros(value.rows(), value.cols());
        for i in 0..out.rows() {
            for j in 0..out.cols() {
                let x = combine(
                    value.get(i, j),
                    derivatives[0].get(i, j),
                    derivatives[1].get(i, j),
                    derivatives[2].get(i, j),
                );
                if !qemicore_tensor::basis::SampleScalar::is_finite(x) {
                    return Err(numeric("nonfinite symmetric mixed X2C output"));
                }
                out.set(i, j, x);
            }
        }
        Ok(out)
    }
}

pub(super) fn roots(
    ctx: &Ctx,
    root: &Matrix<f64>,
    inverse: &Matrix<f64>,
    a: &Jet,
) -> Result<(Jet, Jet)> {
    let (ra, ia) = root_pair(ctx, root, inverse, &a.0[1])?;
    let (rb, ib) = root_pair(ctx, root, inverse, &a.0[2])?;
    // B Bab+Bab B=Aab-Ba Bb-Bb Ba; no root eigenspace divisions.
    let rhs = a.0[3]
        .axpy(-1., &ra.d.matmul(&rb.d)?)?
        .axpy(-1., &rb.d.matmul(&ra.d)?)?;
    let (rab, _) = root_pair(ctx, root, inverse, &rhs)?;
    // Differentiate B B^-1=I in both directions.
    let inverse_ab = inverse.matmul(&rab.d)?.matmul(inverse)?;
    let cross_a = inverse
        .matmul(&ra.d)?
        .matmul(inverse)?
        .matmul(&rb.d)?
        .matmul(inverse)?;
    let cross_b = inverse
        .matmul(&rb.d)?
        .matmul(inverse)?
        .matmul(&ra.d)?
        .matmul(inverse)?;
    let inverse_ab = cross_a.axpy(1., &cross_b)?.axpy(-1., &inverse_ab)?;
    Ok((
        Jet([root.clone(), ra.d, rb.d, rab.d]),
        Jet([inverse.clone(), ia.d, ib.d, symmetric(&inverse_ab)]),
    ))
}
