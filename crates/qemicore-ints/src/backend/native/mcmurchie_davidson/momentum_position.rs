//! Scalar p.(r-O).p, with both gradients on the original normalized Gaussians.
use super::{components, e_table, scale_by_component_norms, to_pure_2, weighted_centre};
use qemicore_basis::Shell;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dual::Real;

pub(crate) fn momentum_position_at<R: Real>(
    ctx: &Ctx,
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    origin: [R; 3],
    axis: crate::Axis,
) -> Result<Vec<R>> {
    ctx.check_cancelled()?;
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut out = vec![R::ZERO; ci.len() * cj.len()];
    let k = axis.index();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            ctx.check_cancelled()?;
            let p = a + b;
            let weight = R::from_f64(si.coefficients[ip] * sj.coefficients[jp]);
            let e: [_; 3] = std::array::from_fn(|d| {
                e_table(si.l as usize + 1, sj.l as usize + 1, a, b, ai[d] - bj[d])
            });
            let centre = weighted_centre(a, ai, b, bj)[k] - origin[k];
            let volume = R::from_f64((std::f64::consts::PI / p).powf(1.5));
            let moment = |i: [usize; 3], j: [usize; 3]| {
                let mut value = volume;
                for d in 0..3 {
                    value *= if d == k {
                        e[d].get(i[d], j[d], 1) + centre * e[d].get(i[d], j[d], 0)
                    } else {
                        e[d].get(i[d], j[d], 0)
                    };
                }
                value
            };
            for (mu, cm) in ci.iter().enumerate() {
                let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (nu, cn) in cj.iter().enumerate() {
                    let j = [cn.idx.0, cn.idx.1, cn.idx.2];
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
                    out[mu * cj.len() + nu] += weight * value;
                }
            }
        }
    }
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    Ok(to_pure_2(&out, si, sj))
}
