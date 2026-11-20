//! Shell-pair kernels for the potential of point and Gaussian charges at many
//! sites, and its first derivatives; the public layer is `crate::site_potential`.
//!
//! One routine per order, both looping primitive pairs outermost and sites
//! innermost, as [`super::potential_blocks`] does: the `E` tables depend only
//! on the primitive pair and the `R` table only on the site, through `P − C`.
//!
//! # The two kernels are one recurrence
//!
//! A unit point charge at `C` has the kernel `1/|r − C|`. A unit Gaussian
//! charge `(ζ/π)^{3/2} exp(−ζ|r − C|²)` has, by Gauss's law, the potential
//! `erf(√ζ |r − C|)/|r − C|`, and its integral over a Gaussian product of
//! exponent `p` is the point-charge integral with the Hermite table built at
//! the reduced exponent `ρ = pζ/(p + ζ)` and the result scaled by
//! `√(ζ/(p + ζ))` — the convolution `gaussian_nucleus.rs` already uses for
//! finite nuclei. As `ζ → ∞` both factors go to the point-charge ones.
//!
//! # The derivatives
//!
//! The bra-centre derivative is the value at shifted angular momentum,
//! `∂/∂A_x ⟨i|O|j⟩ = 2a⟨i+1|O|j⟩ − i⟨i−1|O|j⟩`, valid because neither kernel
//! depends on `A`. The site derivative is a shift in the Hermite table: the
//! table depends on the site only through `P − C`, and `∂/∂P_x R_tuv =
//! R_{t+1,u,v}` for either kernel, because the reduced-exponent table obeys
//! the same recurrence. So `∂/∂C_x = −R_{t+1,u,v}`. The ket-centre derivative
//! is not computed: translation of the bra, the ket and the site together
//! changes nothing, so it is `−(∂/∂A + ∂/∂C)`, and the caller credits it.

use super::{RTable, components, e_table, r_table_into, scale_by_component_norms, to_pure_2};
use qemicore_basis::Shell;

/// The Hermite exponent and the scale of one primitive pair against one
/// site: `(p, 1)` for a point charge, `(pζ/(p + ζ), √(ζ/(p + ζ)))` for a
/// Gaussian of exponent `ζ`.
fn reduced(p: f64, exponent: Option<f64>) -> (f64, f64) {
    match exponent {
        None => (p, 1.0),
        Some(zeta) => {
            // Division first: `p·ζ` can overflow for a very narrow Gaussian
            // where the fraction itself is just below one.
            let fraction = zeta / (p + zeta);
            (p * fraction, fraction.sqrt())
        }
    }
}

/// `⟨μ| O_k |ν⟩` for one shell pair at every site, blocks back to back in
/// site order, over the shells' own (pure or Cartesian) functions.
///
/// `exponents` is `None` for unit point charges and one Gaussian exponent per
/// site otherwise; the caller has checked its length.
pub(crate) fn site_blocks(
    si: &Shell,
    sj: &Shell,
    points: &[[f64; 3]],
    exponents: Option<&[f64]>,
) -> Vec<f64> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let stride = ni * nj;
    let (li, lj) = (si.l as usize, sj.l as usize);
    let tmax = li + lj;

    let mut cart = vec![0.0; points.len() * stride];
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let ex = e_table(li, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li, lj, a, b, si.center.z - sj.center.z);
            let centre = si.center.weighted_mean(a, &sj.center, b);

            for (q, point) in points.iter().enumerate() {
                let (rho, factor) = reduced(p, exponents.map(|e| e[q]));
                let pc = [
                    centre.x - point[0],
                    centre.y - point[1],
                    centre.z - point[2],
                ];
                r_table_into(&mut r, &mut boys, tmax, rho, pc);
                let scale = weight * factor * (2.0 * std::f64::consts::PI / p);
                let block = &mut cart[q * stride..(q + 1) * stride];
                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let mut acc = 0.0;
                        for t in 0..=(ix + jx) {
                            for u in 0..=(iy + jy) {
                                for v in 0..=(iz + jz) {
                                    acc += ex.get(ix, jx, t)
                                        * ey.get(iy, jy, u)
                                        * ez.get(iz, jz, v)
                                        * r.get(0, t, u, v);
                                }
                            }
                        }
                        block[m * nj + n] += scale * acc;
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(points.len() * si.size() * sj.size());
    for q in 0..points.len() {
        let mut block = cart[q * stride..(q + 1) * stride].to_vec();
        scale_by_component_norms(&mut block, si, sj, &ci, &cj);
        out.extend_from_slice(&to_pure_2(&block, si, sj));
    }
    out
}

/// First derivatives of [`site_blocks`]: `(bra, site)`, each laid out as
/// `[(q · 3 + axis) · size_i · size_j + slot]`, where `bra` is the derivative
/// with respect to the centre of `si` and `site` with respect to the site's
/// own position.
#[allow(clippy::too_many_lines)]
pub(crate) fn site_derivative_blocks(
    si: &Shell,
    sj: &Shell,
    points: &[[f64; 3]],
    exponents: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let stride = ni * nj;
    let (li, lj) = (si.l as usize, sj.l as usize);
    // One order taller than the value: the bra raise reaches `i + 1`, the
    // site shift `t + 1`.
    let tmax = li + lj + 1;

    let mut bra = vec![0.0; points.len() * 3 * stride];
    let mut site = vec![0.0; points.len() * 3 * stride];
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let ex = e_table(li + 1, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li + 1, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li + 1, lj, a, b, si.center.z - sj.center.z);
            let centre = si.center.weighted_mean(a, &sj.center, b);

            for (q, point) in points.iter().enumerate() {
                let (rho, factor) = reduced(p, exponents.map(|e| e[q]));
                let pc = [
                    centre.x - point[0],
                    centre.y - point[1],
                    centre.z - point[2],
                ];
                r_table_into(&mut r, &mut boys, tmax, rho, pc);
                let scale = weight * factor * (2.0 * std::f64::consts::PI / p);

                // `Σ_tuv E_t E_u E_v R⁰_{t+dt,u+du,v+dv}` at the given powers.
                let contract = |powers: [usize; 6], shift: [usize; 3]| -> f64 {
                    let [ix, jx, iy, jy, iz, jz] = powers;
                    let mut acc = 0.0;
                    for t in 0..=(ix + jx) {
                        for u in 0..=(iy + jy) {
                            for v in 0..=(iz + jz) {
                                acc += ex.get(ix, jx, t)
                                    * ey.get(iy, jy, u)
                                    * ez.get(iz, jz, v)
                                    * r.get(0, t + shift[0], u + shift[1], v + shift[2]);
                            }
                        }
                    }
                    acc
                };

                for (m, cm) in ci.iter().enumerate() {
                    let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                    for (n, cn) in cj.iter().enumerate() {
                        let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                        let slot = m * nj + n;
                        for axis in 0..3 {
                            let mut raised = i;
                            raised[axis] += 1;
                            let up = contract(
                                [raised[0], j[0], raised[1], j[1], raised[2], j[2]],
                                [0; 3],
                            );
                            let down = if i[axis] > 0 {
                                let mut lowered = i;
                                lowered[axis] -= 1;
                                i[axis] as f64
                                    * contract(
                                        [lowered[0], j[0], lowered[1], j[1], lowered[2], j[2]],
                                        [0; 3],
                                    )
                            } else {
                                0.0
                            };
                            let mut shift = [0; 3];
                            shift[axis] = 1;
                            let shifted = contract([i[0], j[0], i[1], j[1], i[2], j[2]], shift);
                            let at = (q * 3 + axis) * stride + slot;
                            bra[at] += scale * (2.0 * a * up - down);
                            site[at] -= scale * shifted;
                        }
                    }
                }
            }
        }
    }

    let finish = |cart: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(points.len() * 3 * si.size() * sj.size());
        for block in cart.chunks_exact(stride) {
            let mut block = block.to_vec();
            scale_by_component_norms(&mut block, si, sj, &ci, &cj);
            out.extend_from_slice(&to_pure_2(&block, si, sj));
        }
        out
    };
    (finish(&bra), finish(&site))
}
