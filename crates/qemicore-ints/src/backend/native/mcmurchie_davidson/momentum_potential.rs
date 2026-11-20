//! Spin-free p·V·p, with the derivative acting on each Gaussian, not on V.

use super::{
    ETable, RTable, components, e_table, r_table_into, scale_by_component_norms, to_pure_2,
    weighted_centre,
};
use qemicore_basis::Shell;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dual::Real;

/// Shell block in the ordinary normalized Cartesian/pure AO convention.
/// The caller bounds shells and reserves scratch before entering this kernel.
/// A scalar nested deeper than the Boys ladder is certified to is refused.
pub(crate) fn momentum_potential_at<R: Real>(
    ctx: &Ctx,
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    nuclei: &[(f64, [R; 3])],
) -> Result<Vec<R>> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    ctx.check_cancelled()?;
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut out = vec![R::ZERO; ci.len() * cj.len()];
    let (li, lj) = (si.l as usize + 1, sj.l as usize + 1);
    let tmax = li + lj;
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![R::ZERO; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            ctx.check_cancelled()?;
            let p = a + b;
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let e = std::array::from_fn(|axis| e_table(li, lj, a, b, ai[axis] - bj[axis]));
            let centre = weighted_centre(a, ai, b, bj);
            for &(z, position) in nuclei {
                ctx.check_cancelled()?;
                r_table_into(
                    &mut r,
                    &mut boys,
                    tmax,
                    p,
                    std::array::from_fn(|k| centre[k] - position[k]),
                );
                let prefactor = R::from_f64(-z * weight * 2.0 * std::f64::consts::PI / p);
                for (m, cm) in ci.iter().enumerate() {
                    let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                    for (n, cn) in cj.iter().enumerate() {
                        let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                        out[m * cj.len() + n] += prefactor * gradient_pair(i, j, a, b, &e, &r);
                    }
                }
            }
        }
    }
    // Derivative Gaussians retain the ORIGINAL AO normalization. Constructing
    // new normalized raised/lowered shells would silently change this operator.
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    Ok(to_pure_2(&out, si, sj))
}

pub(super) fn gradient_pair<R: Real>(
    i: [usize; 3],
    j: [usize; 3],
    a: f64,
    b: f64,
    e: &[ETable<R>; 3],
    r: &RTable<R>,
) -> R {
    let mut value = R::ZERO;
    for axis in 0..3 {
        let mut ir = i;
        let mut jr = j;
        ir[axis] += 1;
        jr[axis] += 1;
        value += R::from_f64(4.0 * a * b) * contract(ir, jr, e, r);
        if i[axis] > 0 {
            let mut il = i;
            il[axis] -= 1;
            value -= R::from_f64(2.0 * b * i[axis] as f64) * contract(il, jr, e, r);
            if j[axis] > 0 {
                let mut jl = j;
                jl[axis] -= 1;
                value += R::from_f64((i[axis] * j[axis]) as f64) * contract(il, jl, e, r);
            }
        }
        if j[axis] > 0 {
            let mut jl = j;
            jl[axis] -= 1;
            value -= R::from_f64(2.0 * a * j[axis] as f64) * contract(ir, jl, e, r);
        }
    }
    value
}

pub(super) fn contract<R: Real>(
    i: [usize; 3],
    j: [usize; 3],
    e: &[ETable<R>; 3],
    r: &RTable<R>,
) -> R {
    let mut value = R::ZERO;
    for t in 0..=i[0] + j[0] {
        for u in 0..=i[1] + j[1] {
            for v in 0..=i[2] + j[2] {
                value += e[0].get(i[0], j[0], t)
                    * e[1].get(i[1], j[1], u)
                    * e[2].get(i[2], j[2], v)
                    * r.get(0, t, u, v);
            }
        }
    }
    value
}
