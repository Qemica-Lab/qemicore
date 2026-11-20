//! Scalar second moment and p.f.p, differentiating the original Gaussians.
use super::{components, e_table, scale_by_component_norms, to_pure_2, weighted_centre};
use qemicore_basis::Shell;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dual::Real};

/// Both diagonal RKB blocks of f=(r_k-O_k)(r_l-O_l), without 1/(4c²).
pub(crate) fn second_moment_rkb_at<R: Real + SampleScalar>(
    ctx: &Ctx,
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    origin: [R; 3],
    axes: (crate::Axis, crate::Axis),
) -> Result<(Vec<R>, Vec<R>)> {
    ctx.check_cancelled()?;
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut large = vec![R::ZERO; ci.len() * cj.len()];
    let mut small = large.clone();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            ctx.check_cancelled()?;
            let p = a + b;
            let weight = R::from_f64(si.coefficients[ip] * sj.coefficients[jp]);
            let e: [_; 3] = std::array::from_fn(|d| {
                e_table(si.l as usize + 1, sj.l as usize + 1, a, b, ai[d] - bj[d])
            });
            let centre = weighted_centre(a, ai, b, bj);
            let volume = R::from_f64((std::f64::consts::PI / p).powf(1.5));
            let moment = |i: [usize; 3], j: [usize; 3]| {
                let mut value = volume;
                for d in 0..3 {
                    let x = centre[d] - origin[d];
                    let zero = e[d].get(i[d], j[d], 0);
                    let power = usize::from(d == axes.0.index()) + usize::from(d == axes.1.index());
                    value *= match power {
                        0 => zero,
                        1 => e[d].get(i[d], j[d], 1) + x * zero,
                        _ => {
                            R::from_f64(2.) * e[d].get_or_zero(i[d], j[d], 2)
                                + R::from_f64(2.) * x * e[d].get(i[d], j[d], 1)
                                + (x * x + R::from_f64(0.5 / p)) * zero
                        }
                    };
                }
                value
            };
            for (mu, cm) in ci.iter().enumerate() {
                let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (nu, cn) in cj.iter().enumerate() {
                    let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                    let slot = mu * cj.len() + nu;
                    large[slot] += weight * moment(i, j);
                    small[slot] += weight * gradient_product(i, j, a, b, &moment);
                }
            }
        }
    }
    scale_by_component_norms(&mut large, si, sj, &ci, &cj);
    scale_by_component_norms(&mut small, si, sj, &ci, &cj);
    let blocks = (to_pure_2(&large, si, sj), to_pure_2(&small, si, sj));
    if blocks.0.iter().chain(&blocks.1).any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "RKB second moments".into(),
            message: "nonfinite value or derivative channel".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(blocks)
}

fn gradient_product<R: Real>(
    i: [usize; 3],
    j: [usize; 3],
    a: f64,
    b: f64,
    moment: &impl Fn([usize; 3], [usize; 3]) -> R,
) -> R {
    let mut value = R::ZERO;
    for d in 0..3 {
        let (mut ir, mut jr) = (i, j);
        ir[d] += 1;
        jr[d] += 1;
        value += R::from_f64(4. * a * b) * moment(ir, jr);
        if i[d] > 0 {
            let mut il = i;
            il[d] -= 1;
            value -= R::from_f64(2. * b * i[d] as f64) * moment(il, jr);
            if j[d] > 0 {
                let mut jl = j;
                jl[d] -= 1;
                value += R::from_f64((i[d] * j[d]) as f64) * moment(il, jl);
            }
        }
        if j[d] > 0 {
            let mut jl = j;
            jl[d] -= 1;
            value -= R::from_f64(2. * a * j[d] as f64) * moment(ir, jl);
        }
    }
    value
}
