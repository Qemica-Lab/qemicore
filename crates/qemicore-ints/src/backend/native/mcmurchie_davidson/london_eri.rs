//! The London (GIAO) phase of a four-centre Coulomb block, for
//! [`crate::magnetic::london_repulsion`] and [`crate::magnetic::london_fock`].
//!
//! Over London orbitals the field derivative of `(μν|λσ)` at `B = 0` is
//! `i [Q_k(μν|λσ) + Q_k(λσ|μν)]`, one term per electron, with
//!
//! ```text
//! Q_k(μν|λσ) = ½ [(A − B) × (μ r ν|λσ)]_k
//! ```
//!
//! `A`, `B` the centres of `μ` and `ν` and `r` measured from the coordinate
//! origin — the two-electron image of [`crate::magnetic::london_overlap`].
//! This kernel returns `Q` for one shell quartet. The position factor is put
//! on the ket of the first pair by the same exact relation the one-electron
//! kernels use, `r_d G_j = G_{j+1_d} + B_d G_j`, so the work is the value
//! contraction of [`super::coulomb_derivative_block`]'s shape: the bra pair's
//! Hermite tables one order taller in the partner index, the ket-summed
//! intermediate built once per bra primitive pair, and two bra contractions
//! per component and direction read from it. The raised Gaussian keeps the
//! original component normalisation, applied once at the end, then the pure
//! transform.

use super::{Distribution, RTable, components, coordinates, r_table_into, to_pure_4};
use qemicore_basis::Shell;

/// The two non-zero Levi-Civita terms of component `k`: `(l, m)` with
/// `ε_klm = +1`.
const CROSS: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];

/// `Q_k(μν|λσ)` for `k = x, y, z` over one shell quartet, each block laid out
/// like [`super::eri_block`]'s. Exactly zero when `si` and `sj` share a centre.
#[allow(clippy::too_many_lines)]
pub(crate) fn london_eri_blocks(si: &Shell, sj: &Shell, sk: &Shell, sl: &Shell) -> [Vec<f64>; 3] {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

    let (ci, cj) = (components(si.l), components(sj.l));
    let (ck, cl) = (components(sk.l), components(sl.l));
    let (ni, nj, nk, nl) = (ci.len(), cj.len(), ck.len(), cl.len());
    let size = ni * nj * nk * nl;
    let (ai, bj) = (coordinates(si.center), coordinates(sj.center));
    let ab: [f64; 3] = std::array::from_fn(|d| ai[d] - bj[d]);
    let shells = [Some(si), Some(sj), Some(sk), Some(sl)];
    if ab.iter().all(|&d| d == 0.0) {
        let zero = to_pure_4(&vec![0.0; size], shells);
        return [zero.clone(), zero.clone(), zero];
    }

    let bra = Distribution::pair(si, sj);
    let ket = Distribution::pair(sk, sl);
    let (li, lj) = (si.l as usize, sj.l as usize);
    let (lk, ll) = (sk.l as usize, sl.l as usize);
    // The raise reaches `j + 1` on the bra pair's partner, and `t` with it.
    let l_ab = li + lj + 1;
    let tmax = l_ab + lk + ll;
    let pairs_ab = bra.primitives(li, lj + 1);
    let pairs_cd = ket.primitives(lk, ll);

    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::with_capacity(tmax + 1);
    let (g_dim, n_ket) = (l_ab + 1, nk * nl);
    let g_index =
        |os: usize, t: usize, u: usize, v: usize| ((os * g_dim + t) * g_dim + u) * g_dim + v;
    let mut g = vec![0.0; n_ket * g_dim * g_dim * g_dim];
    let mut ket_factors: Vec<Vec<(usize, usize, usize, f64)>> = vec![Vec::new(); n_ket];
    // (μ r_d ν|λσ), unnormalised, before the cross product.
    let mut position = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];

    for pab in &pairs_ab {
        g.fill(0.0);
        for pcd in &pairs_cd {
            let alpha = pab.p * pcd.p / (pab.p + pcd.p);
            let pq = std::array::from_fn(|d| pab.centre[d] - pcd.centre[d]);
            r_table_into(&mut r, &mut boys, tmax, alpha, pq);
            let prefactor =
                TWO_PI_POW_2_5 / (pab.p * pcd.p * (pab.p + pcd.p).sqrt()) * pab.weight * pcd.weight;
            for (o, co) in ck.iter().enumerate() {
                let (kx, ky, kz) = co.idx;
                for (s, cs) in cl.iter().enumerate() {
                    let (lx, ly, lz) = cs.idx;
                    let list = &mut ket_factors[o * nl + s];
                    list.clear();
                    for tt in 0..=(kx + lx) {
                        let ex = pcd.x.get(kx, lx, tt);
                        if ex == 0.0 {
                            continue;
                        }
                        for uu in 0..=(ky + ly) {
                            let exy = ex * pcd.y.get(ky, ly, uu);
                            if exy == 0.0 {
                                continue;
                            }
                            for vv in 0..=(kz + lz) {
                                let e = exy * pcd.z.get(kz, lz, vv);
                                if e == 0.0 {
                                    continue;
                                }
                                // (−1)^(tt+uu+vv) from the second charge cloud.
                                let signed = if (tt + uu + vv) % 2 == 0 { e } else { -e };
                                list.push((tt, uu, vv, signed));
                            }
                        }
                    }
                }
            }
            for (os, list) in ket_factors.iter().enumerate() {
                for t in 0..=l_ab {
                    for u in 0..=(l_ab - t) {
                        for v in 0..=(l_ab - t - u) {
                            let mut acc = 0.0;
                            for &(tt, uu, vv, f) in list {
                                acc += f * r.get(0, t + tt, u + uu, v + vv);
                            }
                            g[g_index(os, t, u, v)] += prefactor * acc;
                        }
                    }
                }
            }
        }

        // The bra contraction at arbitrary partner powers `j` over `g`.
        let contract = |os: usize, i: (usize, usize, usize), j: [usize; 3]| -> f64 {
            let mut acc = 0.0;
            for t in 0..=(i.0 + j[0]) {
                let ex = pab.x.get(i.0, j[0], t);
                if ex == 0.0 {
                    continue;
                }
                for u in 0..=(i.1 + j[1]) {
                    let exy = ex * pab.y.get(i.1, j[1], u);
                    if exy == 0.0 {
                        continue;
                    }
                    for v in 0..=(i.2 + j[2]) {
                        let e = exy * pab.z.get(i.2, j[2], v);
                        if e == 0.0 {
                            continue;
                        }
                        acc += e * g[g_index(os, t, u, v)];
                    }
                }
            }
            acc
        };

        for (m, cm) in ci.iter().enumerate() {
            for (n, cn) in cj.iter().enumerate() {
                let j = [cn.idx.0, cn.idx.1, cn.idx.2];
                let row = (m * nj + n) * n_ket;
                for os in 0..n_ket {
                    let plain = contract(os, cm.idx, j);
                    for (d, axis) in position.iter_mut().enumerate() {
                        let mut raised = j;
                        raised[d] += 1;
                        axis[row + os] += contract(os, cm.idx, raised) + bj[d] * plain;
                    }
                }
            }
        }
    }

    let norm = |shell: &Shell, c: &super::Component| {
        shell.component_norm(c.powers.0, c.powers.1, c.powers.2)
    };
    let norm_k: Vec<f64> = ck.iter().map(|c| norm(sk, c)).collect();
    let norm_l: Vec<f64> = cl.iter().map(|c| norm(sl, c)).collect();
    for (m, cm) in ci.iter().enumerate() {
        let n_i = norm(si, cm);
        for (n, cn) in cj.iter().enumerate() {
            let n_j = norm(sj, cn);
            for (o, &n_k) in norm_k.iter().enumerate() {
                for (s, &n_l) in norm_l.iter().enumerate() {
                    let idx = ((m * nj + n) * nk + o) * nl + s;
                    let scale = n_i * n_j * n_k * n_l;
                    for axis in &mut position {
                        axis[idx] *= scale;
                    }
                }
            }
        }
    }

    std::array::from_fn(|k| {
        let (l, m) = CROSS[k];
        let cross: Vec<f64> = (0..size)
            .map(|idx| 0.5 * (ab[l] * position[m][idx] - ab[m] * position[l][idx]))
            .collect();
        to_pure_4(&cross, shells)
    })
}
