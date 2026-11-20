//! Fixed-order scalar-generic contractions; shapes/indices checked by the wrapper.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Real};

use super::finite;

pub(super) fn fold<R: Real + SampleScalar>(
    ctx: &Ctx,
    h: &Matrix<R>,
    g: &[R],
    offset: R,
    core: &[usize],
) -> Result<(Matrix<R>, R)> {
    let n = h.rows();
    let eri = |p, q, r, s| g[((p * n + q) * n + r) * n + s];
    let mut energy = finite(offset)?;
    for &i in core {
        ctx.check_cancelled()?;
        energy = finite(energy + R::from_f64(2.0) * h.get(i, i))?;
        for &j in core {
            energy = finite(energy + R::from_f64(2.0) * eri(i, i, j, j) - eri(i, j, j, i))?;
        }
    }
    let mut effective = Matrix::<R>::square(n);
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            let mut value = finite(h.get(p, q))?;
            for &i in core {
                value = finite(value + (R::from_f64(2.0) * eri(p, q, i, i) - eri(p, i, i, q)))?;
            }
            effective.set(p, q, value);
        }
    }
    Ok((effective, energy))
}

pub(super) fn contract<R: Real + SampleScalar>(
    ctx: &Ctx,
    effective: &mut Matrix<R>,
    g: &[R],
    active: &[usize],
    gamma: &Matrix<R>,
) -> Result<()> {
    let n = effective.rows();
    let eri = |p, q, r, s| g[((p * n + q) * n + r) * n + s];
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            let mut value = finite(effective.get(p, q))?;
            for (t, &a) in active.iter().enumerate() {
                for (u, &b) in active.iter().enumerate() {
                    value = finite(
                        value
                            + gamma.get(t, u)
                                * (eri(p, q, a, b) - R::from_f64(0.5) * eri(p, a, b, q)),
                    )?;
                }
            }
            effective.set(p, q, value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn generic_core_and_density_contractions_keep_derivatives_and_refuse_bad_tangents() {
        let ctx = Ctx::new();
        let h = Matrix::<Dual>::square(2);
        let mut g = vec![Dual::variable(0.2); 16];
        let (mut f, e) = fold(&ctx, &h, &g, Dual::constant(0.3), &[0]).unwrap();
        assert!((e.value - 0.5).abs() < 1e-14);
        assert!((e.derivative - 1.0).abs() < 1e-14);
        let mut gamma = Matrix::<Dual>::square(1);
        gamma.set(0, 0, Dual::variable(0.7));
        contract(&ctx, &mut f, &g, &[1], &gamma).unwrap();
        for value in f.as_slice() {
            assert!((value.value - 0.27).abs() < 1e-14);
            assert!((value.derivative - 1.45).abs() < 1e-14);
        }
        g[0].derivative = f64::INFINITY;
        assert!(fold(&ctx, &h, &g, Dual::constant(0.0), &[0]).is_err());
        gamma.set(
            0,
            0,
            Dual {
                value: 0.7,
                derivative: f64::NAN,
            },
        );
        assert!(contract(&ctx, &mut f, &g, &[1], &gamma).is_err());
    }
}
