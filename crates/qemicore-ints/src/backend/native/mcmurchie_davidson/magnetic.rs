//! Shell-pair kernels for the magnetic and hyperfine one-electron operators
//! of [`crate::magnetic`].
//!
//! Every operator here is a chain of derivatives and position factors acting
//! on the **ket** Gaussian, followed by one of two base integrals: the plain
//! overlap, or a derivative of the point-charge potential `1/r_C` with
//! respect to the site `C`. Both relations used on the ket are exact for
//! unnormalised Cartesian Gaussians `G_j = x_B^{j_x} y_B^{j_y} z_B^{j_z}
//! e^{−b r_B²}`:
//!
//! ```text
//! ∂_m G_j        = j_m G_{j−1_m} − 2b G_{j+1_m}
//! (r − X)_m G_j  = G_{j+1_m} + (B − X)_m G_j
//! ```
//!
//! so a ket chain is a short list of `(coefficient, powers)` terms, kept in
//! [`Ket`]. The base integrals are
//!
//! ```text
//! ⟨G_i|G_j⟩                  = (π/p)^{3/2} E_0^{i_x j_x} E_0^{i_y j_y} E_0^{i_z j_z}
//! ⟨G_i|∂_C^n (1/r_C)|G_j⟩    = (2π/p) (−1)^{|n|} Σ_tuv E_t E_u E_v R_{t+n_x,u+n_y,v+n_z}(P − C)
//! ```
//!
//! the second because `R_tuv` depends on `C` only through `P − C`, so
//! `∂/∂C_k R_tuv = −R_{t+1_k,uv}`; and `∂_{C_k}(1/r_C) = r_{C,k}/r_C³` is the
//! field operator the PSO, diamagnetic and London terms need. The derivative
//! Gaussians keep the ORIGINAL component normalisation, applied once at the
//! end by `scale_by_component_norms`, then the pure transform — exactly as
//! the spin-free `p·V·p` kernel does, and for the same reason.
//!
//! Nothing here is generic over [`qemicore_tensor::dual::Real`]: these are
//! value integrals, and no caller differentiates them.

use super::{
    ETable, RTable, components, coordinates, e_table, r_table_into, scale_by_component_norms,
    to_pure_2, weighted_centre,
};
use qemicore_basis::Shell;

/// The tallest ket chain below: the London kinetic term applies `∇²` (two)
/// and then a position factor (one).
const RAISE: usize = 3;

/// The highest site-derivative order a kernel asks for (the spin-dipolar
/// second derivative), and the tallest raise that meets a site derivative
/// (the London diamagnetic term: a gradient and a position, then `n = 1`).
/// Together they bound the Hermite order at `l_i + l_j + 3`.
const FIELD_HEADROOM: usize = 3;

/// One term `c · G_j` of a ket chain.
#[derive(Debug, Clone, Copy)]
struct Term {
    c: f64,
    j: [usize; 3],
}

/// A linear combination of unnormalised Cartesian Gaussians on the ket
/// centre, all with the ket exponent `b`.
#[derive(Debug, Clone)]
pub(crate) struct Ket(Vec<Term>);

impl Ket {
    fn new(j: [usize; 3]) -> Self {
        Self(vec![Term { c: 1.0, j }])
    }

    /// `∂_axis` applied to every term.
    fn grad(&self, axis: usize, b: f64) -> Self {
        let mut out = Vec::with_capacity(2 * self.0.len());
        for t in &self.0 {
            let mut up = t.j;
            up[axis] += 1;
            out.push(Term {
                c: -2.0 * b * t.c,
                j: up,
            });
            if t.j[axis] > 0 {
                let mut down = t.j;
                down[axis] -= 1;
                out.push(Term {
                    c: t.j[axis] as f64 * t.c,
                    j: down,
                });
            }
        }
        Self(out)
    }

    /// Multiplication by `(r − X)_axis`, with `shift = B_axis − X_axis`.
    fn times(&self, axis: usize, shift: f64) -> Self {
        let mut out = Vec::with_capacity(2 * self.0.len());
        for t in &self.0 {
            let mut up = t.j;
            up[axis] += 1;
            out.push(Term { c: t.c, j: up });
            if shift != 0.0 {
                out.push(Term {
                    c: shift * t.c,
                    j: t.j,
                });
            }
        }
        Self(out)
    }

    /// `−½∇²` applied to every term.
    fn kinetic(&self, b: f64) -> Self {
        let mut out = Vec::new();
        for axis in 0..3 {
            for t in self.grad(axis, b).grad(axis, b).0 {
                out.push(Term {
                    c: -0.5 * t.c,
                    j: t.j,
                });
            }
        }
        Self(out)
    }
}

/// One primitive pair: its Hermite tables and exponents, and the potential
/// table of the current site when the operator has one.
pub(crate) struct Prim<'a> {
    e: [ETable; 3],
    p: f64,
    /// The ket exponent, which every ket derivative brings down.
    pub(crate) b: f64,
    r: Option<&'a RTable>,
}

impl Prim<'_> {
    fn overlap(&self, i: [usize; 3], j: [usize; 3]) -> f64 {
        (std::f64::consts::PI / self.p).powf(1.5)
            * self.e[0].get(i[0], j[0], 0)
            * self.e[1].get(i[1], j[1], 0)
            * self.e[2].get(i[2], j[2], 0)
    }

    fn field(&self, i: [usize; 3], j: [usize; 3], n: [usize; 3]) -> f64 {
        let r = self.r.expect("a site-derivative kernel always has a site");
        let mut acc = 0.0;
        for t in 0..=(i[0] + j[0]) {
            for u in 0..=(i[1] + j[1]) {
                for v in 0..=(i[2] + j[2]) {
                    acc += self.e[0].get(i[0], j[0], t)
                        * self.e[1].get(i[1], j[1], u)
                        * self.e[2].get(i[2], j[2], v)
                        * r.get(0, t + n[0], u + n[1], v + n[2]);
                }
            }
        }
        let sign = if (n[0] + n[1] + n[2]).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign * 2.0 * std::f64::consts::PI / self.p * acc
    }

    /// `⟨G_i|ket⟩`.
    pub(crate) fn ket_overlap(&self, i: [usize; 3], ket: &Ket) -> f64 {
        ket.0.iter().map(|t| t.c * self.overlap(i, t.j)).sum()
    }

    /// `⟨G_i|∂_C^n (1/r_C)|ket⟩` at the kernel's site.
    pub(crate) fn ket_field(&self, i: [usize; 3], ket: &Ket, n: [usize; 3]) -> f64 {
        ket.0.iter().map(|t| t.c * self.field(i, t.j, n)).sum()
    }
}

/// The unit vector along `axis`, as site-derivative orders.
fn unit(axis: usize) -> [usize; 3] {
    let mut n = [0; 3];
    n[axis] = 1;
    n
}

/// The two non-zero Levi-Civita terms of component `k`: `(l, m)` with
/// `ε_klm = +1` first, then `(m, l)` with `−1`.
const CROSS: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];

/// Evaluate an operator with `ncomp` components over one shell pair.
///
/// `op` receives a primitive pair and a bra and ket component and adds the
/// unweighted primitive values of every component into its last argument.
/// Each component block is then normalised and transformed onto the shells'
/// own functions, so the result is `ncomp` blocks of `size_i × size_j`.
fn block<F>(si: &Shell, sj: &Shell, ncomp: usize, site: Option<[f64; 3]>, op: F) -> Vec<Vec<f64>>
where
    F: Fn(&Prim<'_>, [usize; 3], [usize; 3], &mut [f64]),
{
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let (li, lj) = (si.l as usize, sj.l as usize);
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let tmax = li + lj + FIELD_HEADROOM;
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; if site.is_some() { (tmax + 1).pow(4) } else { 0 }],
    };
    let mut boys = Vec::new();
    let mut out = vec![vec![0.0; ni * nj]; ncomp];
    let mut values = vec![0.0; ncomp];

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let e = std::array::from_fn(|d| e_table(li, lj + RAISE, a, b, ai[d] - bj[d]));
            if let Some(c) = site {
                let centre = weighted_centre(a, ai, b, bj);
                let pc = std::array::from_fn(|d| centre[d] - c[d]);
                r_table_into(&mut r, &mut boys, tmax, p, pc);
            }
            let prim = Prim {
                e,
                p,
                b,
                r: site.map(|_| &r),
            };
            for (m, cm) in ci.iter().enumerate() {
                let i = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (n, cn) in cj.iter().enumerate() {
                    let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                    values.fill(0.0);
                    op(&prim, i, j, &mut values);
                    for (component, value) in out.iter_mut().zip(&values) {
                        component[m * nj + n] += weight * value;
                    }
                }
            }
        }
    }

    out.into_iter()
        .map(|mut component| {
            scale_by_component_norms(&mut component, si, sj, &ci, &cj);
            to_pure_2(&component, si, sj)
        })
        .collect()
}

/// `⟨μ|∂_k|ν⟩`, three components.
pub(crate) fn nabla_blocks(si: &Shell, sj: &Shell) -> Vec<Vec<f64>> {
    block(si, sj, 3, None, |prim, i, j, out| {
        for (k, value) in out.iter_mut().enumerate() {
            *value = prim.ket_overlap(i, &Ket::new(j).grad(k, prim.b));
        }
    })
}

/// `⟨μ|((r − O) × ∇)_k|ν⟩`, three components.
pub(crate) fn angular_momentum_blocks(si: &Shell, sj: &Shell, origin: [f64; 3]) -> Vec<Vec<f64>> {
    let bj = coordinates(sj.center);
    block(si, sj, 3, None, |prim, i, j, out| {
        for (k, &(l, m)) in CROSS.iter().enumerate() {
            let ket = Ket::new(j);
            let lm = ket.grad(m, prim.b).times(l, bj[l] - origin[l]);
            let ml = ket.grad(l, prim.b).times(m, bj[m] - origin[m]);
            out[k] = prim.ket_overlap(i, &lm) - prim.ket_overlap(i, &ml);
        }
    })
}

/// `⟨μ|(r_C × ∇)_k / r_C³|ν⟩`, three components.
pub(crate) fn pso_blocks(si: &Shell, sj: &Shell, site: [f64; 3]) -> Vec<Vec<f64>> {
    block(si, sj, 3, Some(site), |prim, i, j, out| {
        for (k, &(l, m)) in CROSS.iter().enumerate() {
            let ket = Ket::new(j);
            out[k] = prim.ket_field(i, &ket.grad(m, prim.b), unit(l))
                - prim.ket_field(i, &ket.grad(l, prim.b), unit(m));
        }
    })
}

/// `⟨μ|∂_{C_k}∂_{C_l}(1/r_C)|ν⟩` in [`crate::Axis::PAIRS`] order: the full
/// distributional second derivative, contact term included.
pub(crate) fn site_hessian_blocks(si: &Shell, sj: &Shell, site: [f64; 3]) -> Vec<Vec<f64>> {
    block(si, sj, 6, Some(site), |prim, i, j, out| {
        let ket = Ket::new(j);
        for (value, (k, l)) in out.iter_mut().zip(crate::Axis::PAIRS) {
            let mut n = unit(k.index());
            n[l.index()] += 1;
            *value = prim.ket_field(i, &ket, n);
        }
    })
}

/// `½ [(A − B) × ⟨μ|r|ν⟩]_k`, three components; `r` from the coordinate
/// origin, `A` and `B` the bra and ket centres.
pub(crate) fn london_overlap_blocks(si: &Shell, sj: &Shell) -> Vec<Vec<f64>> {
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let ab: [f64; 3] = std::array::from_fn(|d| ai[d] - bj[d]);
    block(si, sj, 3, None, |prim, i, j, out| {
        let ket = Ket::new(j);
        let r: [f64; 3] = std::array::from_fn(|d| prim.ket_overlap(i, &ket.times(d, bj[d])));
        for (k, &(l, m)) in CROSS.iter().enumerate() {
            out[k] = 0.5 * (ab[l] * r[m] - ab[m] * r[l]);
        }
    })
}

/// The one-electron London derivative without the nuclear attraction:
/// `½ [(A − B) × ⟨μ|r T|ν⟩]_k − ½ ⟨μ|((r − B) × ∇)_k|ν⟩`.
pub(crate) fn london_kinetic_blocks(si: &Shell, sj: &Shell) -> Vec<Vec<f64>> {
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let ab: [f64; 3] = std::array::from_fn(|d| ai[d] - bj[d]);
    block(si, sj, 3, None, |prim, i, j, out| {
        let ket = Ket::new(j);
        let kinetic = ket.kinetic(prim.b);
        let rt: [f64; 3] = std::array::from_fn(|d| prim.ket_overlap(i, &kinetic.times(d, bj[d])));
        for (k, &(l, m)) in CROSS.iter().enumerate() {
            let angular = prim.ket_overlap(i, &ket.grad(m, prim.b).times(l, 0.0))
                - prim.ket_overlap(i, &ket.grad(l, prim.b).times(m, 0.0));
            out[k] = 0.5 * (ab[l] * rt[m] - ab[m] * rt[l]) - 0.5 * angular;
        }
    })
}

/// The London phase term of one unit point charge's attraction:
/// `½ [(A − B) × ⟨μ|r / r_C|ν⟩]_k`. The caller weights it by `−Z_C`.
pub(crate) fn london_potential_blocks(si: &Shell, sj: &Shell, site: [f64; 3]) -> Vec<Vec<f64>> {
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let ab: [f64; 3] = std::array::from_fn(|d| ai[d] - bj[d]);
    block(si, sj, 3, Some(site), |prim, i, j, out| {
        let ket = Ket::new(j);
        let rv: [f64; 3] = std::array::from_fn(|d| prim.ket_field(i, &ket.times(d, bj[d]), [0; 3]));
        for (k, &(l, m)) in CROSS.iter().enumerate() {
            out[k] = 0.5 * (ab[l] * rv[m] - ab[m] * rv[l]);
        }
    })
}

/// Nine components `(k, l)`, row-major, of
/// `⟨μ|[δ_kl (r − O)·r_C − r_{C,k} (r − O)_l]/r_C³|ν⟩`. With `origin = None`
/// the gauge origin is the ket centre and the London phase term
/// `⟨μ|((A − B) × r)_k (r_C × ∇)_l / r_C³|ν⟩` is added.
pub(crate) fn diamagnetic_blocks(
    si: &Shell,
    sj: &Shell,
    site: [f64; 3],
    origin: Option<[f64; 3]>,
) -> Vec<Vec<f64>> {
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let ab: [f64; 3] = std::array::from_fn(|d| ai[d] - bj[d]);
    let shift: [f64; 3] = std::array::from_fn(|d| origin.map_or(0.0, |o| bj[d] - o[d]));
    block(si, sj, 9, Some(site), |prim, i, j, out| {
        let ket = Ket::new(j);
        // outer[k][l] = ⟨μ| r_{C,k} (r − O)_l / r_C³ |ν⟩
        let positioned: [Ket; 3] = std::array::from_fn(|l| ket.times(l, shift[l]));
        let outer: [[f64; 3]; 3] = std::array::from_fn(|k| {
            std::array::from_fn(|l| prim.ket_field(i, &positioned[l], unit(k)))
        });
        let trace = outer[0][0] + outer[1][1] + outer[2][2];
        for k in 0..3 {
            for l in 0..3 {
                let delta = if k == l { trace } else { 0.0 };
                out[3 * k + l] = delta - outer[k][l];
            }
        }
        if origin.is_none() {
            // pso_r[b][l] = ⟨μ| r_b (r_C × ∇)_l / r_C³ |ν⟩, r from the coordinate origin.
            let pso_r: [[f64; 3]; 3] = std::array::from_fn(|b| {
                std::array::from_fn(|l| {
                    let (c, d) = CROSS[l];
                    prim.ket_field(i, &ket.grad(d, prim.b).times(b, bj[b]), unit(c))
                        - prim.ket_field(i, &ket.grad(c, prim.b).times(b, bj[b]), unit(d))
                })
            });
            for (k, &(a, b)) in CROSS.iter().enumerate() {
                for l in 0..3 {
                    out[3 * k + l] += ab[a] * pso_r[b][l] - ab[b] * pso_r[a][l];
                }
            }
        }
    })
}

/// The values of one shell's functions at a point, in the shell's own
/// (Cartesian or pure) order and normalisation.
pub(crate) fn shell_values_at(shell: &Shell, point: [f64; 3]) -> Vec<f64> {
    let c = coordinates(shell.center);
    let d: [f64; 3] = std::array::from_fn(|k| point[k] - c[k]);
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let radial: f64 = shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(&a, &w)| w * (-a * r2).exp())
        .sum();
    let cart: Vec<f64> = components(shell.l)
        .iter()
        .map(|cm| {
            let (x, y, z) = cm.powers;
            let (i, j, k) = cm.idx;
            shell.component_norm(x, y, z)
                * radial
                * power(d[0], i)
                * power(d[1], j)
                * power(d[2], k)
        })
        .collect();
    if !shell.pure {
        return cart;
    }
    let (from, to) = (shell.cart_size(), shell.size());
    let t = shell.transform();
    (0..to)
        .map(|q| (0..from).map(|a| t[a * to + q] * cart[a]).sum())
        .collect()
}

/// `base^n` by repeated multiplication; `n` is a Cartesian power, at most the
/// engine's angular-momentum bound.
fn power(base: f64, n: usize) -> f64 {
    (0..n).fold(1.0, |acc, _| acc * base)
}
