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
//!
//! # Contracted in the Hermite basis
//!
//! A caller that wants a block per site pays, at every site, for the
//! expansion `Σ_tuv E_t E_u E_v R_tuv` of every component pair and for a
//! transform onto the shells' functions. Neither of the two things the
//! environment models ask for needs a block per site, and
//! [`site_density_into`] and [`site_weighted_into`] form none:
//!
//! * `Tr(P A_k)` at every site: the density block is taken to the raw
//!   Cartesian components once (`D = N ∘ T P Tᵀ`) and folded with the `E`
//!   tables into one Hermite coefficient per `tuv`, `g_tuv = Σ_mn D_mn E_t
//!   E_u E_v`, which does not depend on the site. A site then costs its `R`
//!   table and one dot product over the simplex `t + u + v ≤ l_i + l_j`.
//! * `Σ_k w_k A_k`: the sites' `R` tables are summed with their weights
//!   first, `S_tuv = Σ_k w_k R_tuv(k)`, and the component pairs are expanded
//!   against that one table.
//!
//! The site derivative rides on the same tables at one order more: the
//! gradient of `Tr(P A_k)` with respect to the site is `−Σ g_tuv R_{t+1,u,v}`
//! and its two companions, and `Σ_k v_k·∂A_k/∂C_k` adds
//! `−v_k·(R_{t+1,u,v}, R_{t,u+1,v}, R_{t,u,v+1})` to the site sum.
//!
//! # What is dropped
//!
//! A primitive pair is skipped when a bound on everything it could add is
//! below [`NEGLIGIBLE`]. The bound is Cramér's on the Hermite functions,
//! `|R_tuv| ≤ 1.3 (2p)^{n/2} √(n!)` with `n = t + u + v` (the table is an
//! average over `s ∈ [0, 1]` of derivatives of `exp(−p s² |P − C|²)`), times
//! the largest coefficient the pair multiplies it by. The primitive product's
//! own prefactor `exp(−μ|A − B|²)` is in the `E` tables, so the pairs dropped
//! are the ones whose two primitives do not overlap.

use super::{RTable, components, e_table, r_table_into, scale_by_component_norms, to_pure_2};
use qemicore_basis::Shell;

/// A bound, in Hartree per unit charge and unit weight, below which a
/// primitive pair's whole contribution to a contracted pass is not evaluated.
///
/// Twenty orders below the integrals themselves: a million such pairs move
/// a potential by `1e-14`.
pub(crate) const NEGLIGIBLE: f64 = 1e-20;

/// `1.3 · max_{n ≤ order} (2p)^{n/2} √(n!)`: Cramér's bound on `|R_tuv|` for
/// every `t + u + v ≤ order`, at Hermite exponent `p` or any below it.
fn hermite_bound(p: f64, order: usize) -> f64 {
    let mut term = 1.0_f64;
    let mut largest = 1.0_f64;
    for n in 1..=order {
        term *= (2.0 * p * n as f64).sqrt();
        largest = largest.max(term);
    }
    1.3 * largest
}

/// Buffers one thread reuses across the shell pairs of a contracted pass.
pub(crate) struct SiteScratch {
    r: RTable,
    boys: Vec<f64>,
    /// Hermite coefficients or site sums, on the `n = 0` layout of `r`.
    hermite: Vec<f64>,
    cart: Vec<f64>,
}

impl SiteScratch {
    pub(crate) fn new() -> Self {
        Self {
            r: RTable {
                dim: 1,
                data: vec![0.0],
            },
            boys: Vec::new(),
            hermite: Vec::new(),
            cart: Vec::new(),
        }
    }

    /// Size the tables for Hermite order `tmax`; returns the table's edge.
    fn fit(&mut self, tmax: usize) -> usize {
        let dim = tmax + 1;
        self.r.dim = dim;
        self.r.data.resize(dim.pow(4), 0.0);
        self.hermite.resize(dim.pow(3), 0.0);
        dim
    }
}

/// The weights of one shell pair's raw Cartesian integrals: `D = N ∘ (T_i W
/// T_jᵀ)` for weights `W` over the shells' own functions, so that
/// `Σ_pq W_pq B_pq = Σ_mn D_mn C_mn` with `C` the unnormalised Cartesian
/// block the kernels below expand.
pub(crate) fn cartesian_weights(si: &Shell, sj: &Shell, weights: &[f64]) -> Vec<f64> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (cart_i, cart_j) = (ci.len(), cj.len());
    let (out_i, out_j) = (si.size(), sj.size());
    debug_assert_eq!(weights.len(), out_i * out_j);
    let mut out = if si.pure || sj.pure {
        let (ti, tj) = (si.transform(), sj.transform());
        let mut half = vec![0.0; cart_i * out_j];
        for a in 0..cart_i {
            for q in 0..out_j {
                let mut acc = 0.0;
                for p in 0..out_i {
                    acc += ti[a * out_i + p] * weights[p * out_j + q];
                }
                half[a * out_j + q] = acc;
            }
        }
        let mut full = vec![0.0; cart_i * cart_j];
        for a in 0..cart_i {
            for b in 0..cart_j {
                let mut acc = 0.0;
                for q in 0..out_j {
                    acc += half[a * out_j + q] * tj[b * out_j + q];
                }
                full[a * cart_j + b] = acc;
            }
        }
        full
    } else {
        weights.to_vec()
    };
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    out
}

/// `Σ_μν W_μν ⟨μ| O_k |ν⟩` for one shell pair, added to `values[k]` at every
/// site, and — when `gradients` is given — its derivative with respect to the
/// site's position, added to `gradients[k]`.
///
/// `cartesian` is [`cartesian_weights`] of the pair's weights. No block is
/// formed: see the module documentation.
pub(crate) fn site_density_into(
    si: &Shell,
    sj: &Shell,
    cartesian: &[f64],
    points: &[[f64; 3]],
    exponents: Option<&[f64]>,
    values: &mut [f64],
    mut gradients: Option<&mut [[f64; 3]]>,
    scratch: &mut SiteScratch,
) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let nj = cj.len();
    let (li, lj) = (si.l as usize, sj.l as usize);
    let l = li + lj;
    let tmax = l + usize::from(gradients.is_some());
    let dim = scratch.fit(tmax);
    let SiteScratch {
        r, boys, hermite, ..
    } = scratch;

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let scale =
                si.coefficients[ip] * sj.coefficients[jp] * (2.0 * std::f64::consts::PI / p);
            let ex = e_table(li, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li, lj, a, b, si.center.z - sj.center.z);

            hermite.fill(0.0);
            let mut largest = 0.0_f64;
            for (m, cm) in ci.iter().enumerate() {
                let (ix, iy, iz) = cm.idx;
                for (n, cn) in cj.iter().enumerate() {
                    let d = cartesian[m * nj + n];
                    if d == 0.0 {
                        continue;
                    }
                    let (jx, jy, jz) = cn.idx;
                    for t in 0..=(ix + jx) {
                        let dx = d * ex.get(ix, jx, t);
                        for u in 0..=(iy + jy) {
                            let dxy = dx * ey.get(iy, jy, u);
                            for v in 0..=(iz + jz) {
                                hermite[(t * dim + u) * dim + v] += dxy * ez.get(iz, jz, v);
                            }
                        }
                    }
                }
            }
            for value in hermite.iter() {
                largest = largest.max(value.abs());
            }
            if scale.abs() * largest * hermite_bound(p, tmax) < NEGLIGIBLE {
                continue;
            }
            let centre = si.center.weighted_mean(a, &sj.center, b);

            for (q, point) in points.iter().enumerate() {
                let (rho, factor) = reduced(p, exponents.map(|e| e[q]));
                let pc = [
                    centre.x - point[0],
                    centre.y - point[1],
                    centre.z - point[2],
                ];
                r_table_into(r, boys, tmax, rho, pc);
                let table = &r.data;
                let mut value = 0.0;
                let mut shifted = [0.0; 3];
                for t in 0..=l {
                    for u in 0..=(l - t) {
                        let row = (t * dim + u) * dim;
                        for v in 0..=(l - t - u) {
                            let g = hermite[row + v];
                            value += g * table[row + v];
                            if gradients.is_some() {
                                shifted[0] += g * table[row + v + dim * dim];
                                shifted[1] += g * table[row + v + dim];
                                shifted[2] += g * table[row + v + 1];
                            }
                        }
                    }
                }
                values[q] += scale * factor * value;
                if let Some(out) = gradients.as_deref_mut() {
                    // ∂/∂C = −∂/∂P: the table depends on the site through P − C.
                    for axis in 0..3 {
                        out[q][axis] -= scale * factor * shifted[axis];
                    }
                }
            }
        }
    }
}

/// `Σ_k [w_k ⟨μ| O_k |ν⟩ + v_k·∂⟨μ| O_k |ν⟩/∂C_k]` for one shell pair, over
/// the shells' own functions, written to `block`.
///
/// `vectors` is `None` for the weighted sum alone. `magnitude` bounds what
/// the sites can multiply an integral by, `Σ_k |w_k| + Σ_k |v_k|₁`; it
/// decides which primitive pairs are not evaluated.
pub(crate) fn site_weighted_into(
    si: &Shell,
    sj: &Shell,
    points: &[[f64; 3]],
    exponents: Option<&[f64]>,
    weights: &[f64],
    vectors: Option<&[[f64; 3]]>,
    magnitude: f64,
    block: &mut [f64],
    scratch: &mut SiteScratch,
) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let (li, lj) = (si.l as usize, sj.l as usize);
    let l = li + lj;
    let tmax = l + usize::from(vectors.is_some());
    let dim = scratch.fit(tmax);
    let SiteScratch {
        r,
        boys,
        hermite: sums,
        cart,
    } = scratch;
    cart.clear();
    cart.resize(ni * nj, 0.0);

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let scale =
                si.coefficients[ip] * sj.coefficients[jp] * (2.0 * std::f64::consts::PI / p);
            let ex = e_table(li, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li, lj, a, b, si.center.z - sj.center.z);
            let peak = |table: &[f64]| table.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let largest = peak(&ex.data) * peak(&ey.data) * peak(&ez.data);
            if scale.abs() * largest * hermite_bound(p, tmax) * magnitude < NEGLIGIBLE {
                continue;
            }
            let centre = si.center.weighted_mean(a, &sj.center, b);

            sums.fill(0.0);
            for (q, point) in points.iter().enumerate() {
                let w = weights[q];
                let v = vectors.map(|v| v[q]);
                if w == 0.0 && v.is_none_or(|v| v.iter().all(|x| *x == 0.0)) {
                    continue;
                }
                let (rho, factor) = reduced(p, exponents.map(|e| e[q]));
                let pc = [
                    centre.x - point[0],
                    centre.y - point[1],
                    centre.z - point[2],
                ];
                r_table_into(r, boys, tmax, rho, pc);
                let table = &r.data;
                let w = w * factor;
                for t in 0..=l {
                    for u in 0..=(l - t) {
                        let row = (t * dim + u) * dim;
                        for index in row..=(row + l - t - u) {
                            let mut term = w * table[index];
                            if let Some(v) = v {
                                term -= factor
                                    * (v[0] * table[index + dim * dim]
                                        + v[1] * table[index + dim]
                                        + v[2] * table[index + 1]);
                            }
                            sums[index] += term;
                        }
                    }
                }
            }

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
                                    * sums[(t * dim + u) * dim + v];
                            }
                        }
                    }
                    cart[m * nj + n] += scale * acc;
                }
            }
        }
    }

    scale_by_component_norms(cart, si, sj, &ci, &cj);
    block.copy_from_slice(&to_pure_2(cart, si, sj));
}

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
///
/// The block-per-site route, kept as the oracle of the contracted passes.
#[cfg(test)]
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
