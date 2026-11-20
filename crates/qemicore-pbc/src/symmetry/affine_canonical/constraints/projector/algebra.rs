use super::{Basis, MAX_INTEGER, MIN_PIVOT, RESIDUAL, admit, unresolved};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::reduce;

impl Basis {
    pub(super) fn build(ctx: &Ctx, rows: &[Vec<i128>], d: usize, t: [[f64; 3]; 3]) -> Result<Self> {
        check_frame(ctx, t)?;
        let mut out = Self {
            coordinates: d,
            equations: Vec::with_capacity(rows.len()),
            orthogonal: Vec::with_capacity(rows.len()),
        };
        for (index, row) in rows.iter().enumerate() {
            ctx.check_cancelled()?;
            let equation = transform(ctx, row, d, t)?;
            let mut vector = equation.clone();
            for _ in 0..2 {
                for q in &out.orthogonal {
                    let h = dot(ctx, &vector[..d], &q[..d])?;
                    for (v, &coefficient) in vector.iter_mut().zip(q) {
                        ctx.check_cancelled()?;
                        *v = finite(*v - h * coefficient)?;
                    }
                }
            }
            let length = dot(ctx, &vector[..d], &vector[..d])?.sqrt();
            if !length.is_finite() || length <= MIN_PIVOT {
                return Err(unresolved("exact constraint direction collapsed"));
            }
            for value in &mut vector {
                ctx.check_cancelled()?;
                *value = finite(*value / length)?;
            }
            out.equations.push(equation);
            out.orthogonal.push(vector);
            ctx.progress(Some(index as u64 + 1), None, None);
            ctx.check_cancelled()?;
        }
        out.validate(ctx)?;
        Ok(out)
    }

    fn validate(&self, ctx: &Ctx) -> Result<()> {
        let d = self.coordinates;
        for (i, a) in self.orthogonal.iter().enumerate() {
            for (j, b) in self.orthogonal.iter().enumerate() {
                let expected = if i == j { 1. } else { 0. };
                if (dot(ctx, &a[..d], &b[..d])? - expected).abs() > RESIDUAL {
                    return Err(unresolved("orthonormality residual"));
                }
            }
        }
        let mut coefficients = vec![0.; self.orthogonal.len()];
        for row in &self.equations {
            for (h, q) in coefficients.iter_mut().zip(&self.orthogonal) {
                *h = dot(ctx, &row[..d], &q[..d])?;
            }
            for (column, &expected) in row.iter().enumerate() {
                check_sum(
                    ctx,
                    expected,
                    coefficients
                        .iter()
                        .zip(&self.orthogonal)
                        .map(|(&h, q)| h * q[column]),
                )?;
            }
        }
        ctx.check_cancelled()
    }

    pub(super) fn project_into(&self, ctx: &Ctx, input: &[f64], output: &mut [f64]) -> Result<()> {
        let child = ctx.child("symmetry/site_projection");
        child.check_cancelled()?;
        let d = self.coordinates;
        if input.len() != d || output.len() != d {
            return Err(unresolved("projection buffer shape"));
        }
        for &value in input {
            child.check_cancelled()?;
            finite(value)?;
        }
        let units = d
            .checked_mul(2)
            .and_then(|v| v.checked_add(64))
            .ok_or_else(|| unresolved("projection storage overflow"))?;
        let _scratch = admit(ctx, units, 8)?;
        let mut corrections = Vec::with_capacity(self.orthogonal.len());
        for q in &self.orthogonal {
            corrections.push(finite(q[d] - dot(&child, &q[..d], input)?)?);
        }
        let mut candidate = Vec::with_capacity(d);
        for (column, &original) in input.iter().enumerate() {
            child.check_cancelled()?;
            let correction = sum(
                &child,
                corrections
                    .iter()
                    .zip(&self.orthogonal)
                    .map(|(&c, q)| c * q[column]),
            )?;
            candidate.push(finite(if corrections.is_empty() {
                original
            } else {
                original + correction
            })?);
        }
        for row in &self.equations {
            check_sum(
                &child,
                row[d],
                row[..d].iter().zip(&candidate).map(|(&a, &y)| a * y),
            )?;
        }
        child.progress(None, None, Some(1.));
        child.check_cancelled()?;
        output.copy_from_slice(&candidate);
        Ok(())
    }
}

fn transform(ctx: &Ctx, row: &[i128], d: usize, t: [[f64; 3]; 3]) -> Result<Vec<f64>> {
    if row.len() != d + 1 {
        return Err(unresolved("exact row shape"));
    }
    for &value in row {
        ctx.check_cancelled()?;
        if !(-MAX_INTEGER..=MAX_INTEGER).contains(&value) {
            return Err(unresolved("exact integer conversion domain"));
        }
    }
    let mut result = Vec::with_capacity(d + 1);
    for source in row[..d].chunks_exact(3) {
        for column in 0..3 {
            result.push(sum(
                ctx,
                source
                    .iter()
                    .zip(t)
                    .map(|(&a, axis)| a as f64 * axis[column]),
            )?);
        }
    }
    let mut scale = 0_f64;
    for &value in &result {
        ctx.check_cancelled()?;
        scale = scale.max(value.abs());
    }
    if scale == 0. {
        return Err(unresolved("constant-only or zero equation"));
    }
    for value in &mut result {
        ctx.check_cancelled()?;
        *value /= scale;
    }
    let length = dot(ctx, &result, &result)?.sqrt();
    for value in &mut result {
        ctx.check_cancelled()?;
        *value = finite(*value / length)?;
    }
    result.push(finite((-(row[d] as f64) / scale) / length)?);
    Ok(result)
}

fn check_frame(ctx: &Ctx, t: [[f64; 3]; 3]) -> Result<()> {
    let mut scale = 0_f64;
    for value in t.into_iter().flatten() {
        ctx.check_cancelled()?;
        scale = scale.max(finite(value)?.abs());
    }
    if scale == 0. {
        return Err(unresolved("zero working frame"));
    }
    let [a, b, c] = t.map(|row| row.map(|v| v / scale));
    let determinant = sum(
        ctx,
        [
            a[0] * (b[1] * c[2] - b[2] * c[1]),
            -a[1] * (b[0] * c[2] - b[2] * c[0]),
            a[2] * (b[0] * c[1] - b[1] * c[0]),
        ],
    )?;
    if determinant.abs() <= MIN_PIVOT {
        return Err(unresolved("singular or ill-conditioned working frame"));
    }
    Ok(())
}

fn dot(ctx: &Ctx, a: &[f64], b: &[f64]) -> Result<f64> {
    sum(ctx, a.iter().zip(b).map(|(&x, &y)| x * y))
}

fn sum(ctx: &Ctx, terms: impl IntoIterator<Item = f64>) -> Result<f64> {
    finite(reduce::try_sum_in_order(
        0.,
        terms.into_iter().map(|term| {
            ctx.check_cancelled()?;
            finite(term)
        }),
    )?)
}

fn check_sum(ctx: &Ctx, expected: f64, terms: impl Iterator<Item = f64> + Clone) -> Result<()> {
    let value = sum(ctx, terms.clone())?;
    let scale = finite(1. + expected.abs() + sum(ctx, terms.map(f64::abs))?)?;
    if (value - expected).abs() / scale > RESIDUAL {
        return Err(unresolved(
            "original equation reconstruction/projection residual",
        ));
    }
    Ok(())
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(unresolved("nonfinite arithmetic"))
    }
}
