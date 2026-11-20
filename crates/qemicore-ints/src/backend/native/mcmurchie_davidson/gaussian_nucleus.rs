//! Coulomb convolution with normalized finite Gaussian nuclear charges.
//! For p=a+b and nuclear exponent zeta, the Hermite Coulomb table uses
//! rho=p*zeta/(p+zeta), with prefactor sqrt(zeta/(p+zeta))*2*pi/p.
//! The original AO derivatives generate W from the SAME potential as V.

use super::{
    RTable, components, e_table,
    momentum_potential::{contract, gradient_pair},
    r_table_into, scale_by_component_norms, to_pure_2, weighted_centre,
};
use qemicore_basis::Shell;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dual::Real;

/// Returns normalized Cartesian/pure V and spin-free p.V.p shell blocks.
/// Callers validate the domain and reserve scratch; geometry is scalar-generic,
/// to the derivative order the Boys ladder is certified to and refused above.
pub(crate) fn gaussian_nuclear_at<R: Real>(
    ctx: &Ctx,
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    nuclei: &[(f64, [R; 3], f64)],
) -> Result<(Vec<R>, Vec<R>)> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    ctx.check_cancelled()?;
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut v = vec![R::ZERO; ci.len() * cj.len()];
    let mut w = v.clone();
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
            for &(z, position, zeta) in nuclei {
                ctx.check_cancelled()?;
                // Division-first avoids the unnecessary product p*zeta.
                let fraction = zeta / (p + zeta);
                r_table_into(
                    &mut r,
                    &mut boys,
                    tmax,
                    p * fraction,
                    std::array::from_fn(|k| centre[k] - position[k]),
                );
                let prefactor =
                    R::from_f64(-z * weight * (2.0 * std::f64::consts::PI / p) * fraction.sqrt());
                for (m, cm) in ci.iter().enumerate() {
                    let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                    for (n, cn) in cj.iter().enumerate() {
                        let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                        v[m * cj.len() + n] += prefactor * contract(i, j, &e, &r);
                        w[m * cj.len() + n] += prefactor * gradient_pair(i, j, a, b, &e, &r);
                    }
                }
            }
        }
    }
    // Raised/lowered derivative polynomials retain original AO normalization.
    scale_by_component_norms(&mut v, si, sj, &ci, &cj);
    scale_by_component_norms(&mut w, si, sj, &ci, &cj);
    Ok((to_pure_2(&v, si, sj), to_pure_2(&w, si, sj)))
}
