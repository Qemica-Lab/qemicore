//! Shell-quartet kernel of the two-electron spin–orbit integral of
//! [`crate::relativistic::soc::mean_field`].
//!
//! The integral, three Cartesian components `k`, is
//!
//! ```text
//! (μν|λσ)_k = ∫∫ μ(1) λ(2) [(r₁₂ × ∇₁)_k / r₁₂³] ν(1) σ(2)
//!           = −ε_kij ∫∫ μ(1) (∂_j ν)(1) ∂_{1i}(1/r₁₂) λ(2) σ(2)
//! ```
//!
//! because `r₁₂/r₁₂³ = −∇₁(1/r₁₂)`. Two exact relations turn it into ordinary
//! Coulomb Hermite contractions:
//!
//! - the ket derivative on unnormalised Cartesian Gaussians,
//!   `∂_j G_n = n_j G_{n−1_j} − 2b G_{n+1_j}`, raises the bra pair's second
//!   index by one;
//! - integrating `∂_{1i}` by parts onto the Hermite Gaussian
//!   `Λ_t(r − P) = ∂_P^t e^{−p(r−P)²}`, whose position derivative is
//!   `∂_r Λ_t = −Λ_{t+1}`, gives `∫ Λ_t ∂_i f = ∫ Λ_{t+1_i} f`: the bra
//!   Hermite index is raised by one in direction `i`, and the ket sign
//!   `(−1)^{τ}` is untouched.
//!
//! So the ket-summed intermediate `g` of the Coulomb kernel is built over a
//! bra simplex two orders taller, and each component is a short sum of bra
//! contractions read from `g` at a shifted index. Nothing is approximated.
//! This equals PySCF's (libcint) `int2e_p1vxp1`, which integrates both
//! derivatives the other way, `ε_kij ((∂_i μ)(∂_j ν)|λσ)`; the fixture test
//! holds the two to each other.
//!
//! Symmetry: antisymmetric under `μ ↔ ν` (as a whole, not term by term —
//! the kernel differentiates `ν` only, so the property is tested, not
//! assumed), symmetric under `λ ↔ σ`, and with no bra–ket symmetry.

use super::{Distribution, RTable, components, r_table_into, to_pure_4};
use qemicore_basis::Shell;

/// `[x, y, z]` components of `(ij|kl)_k` for one shell quartet, each
/// row-major over `i, j, k, l` in the shells' own (Cartesian or pure)
/// functions, normalised as the Coulomb kernel normalises.
#[allow(clippy::too_many_lines)]
pub(crate) fn spin_orbit_block(si: &Shell, sj: &Shell, sk: &Shell, sl: &Shell) -> [Vec<f64>; 3] {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

    let (bra, ket) = (Distribution::pair(si, sj), Distribution::pair(sk, sl));
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ck, cl) = (components(sk.l), components(sl.l));
    let (ni, nj, nk, nl) = (ci.len(), cj.len(), ck.len(), cl.len());
    let size = ni * nj * nk * nl;
    let mut out = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];

    let (li, lj) = (si.l as usize, sj.l as usize);
    let (lk, ll) = (sk.l as usize, sl.l as usize);
    // The ket derivative raises ν by one and the field raises the Hermite
    // index by one more.
    let l_ab = li + lj + 2;
    let tmax = l_ab + lk + ll;

    let ab = bra.primitives(li, lj + 1);
    let cd = ket.primitives(lk, ll);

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

    for pab in &ab {
        g.fill(0.0);
        for pcd in &cd {
            let alpha = pab.p * pcd.p / (pab.p + pcd.p);
            let pq = [
                pab.centre[0] - pcd.centre[0],
                pab.centre[1] - pcd.centre[1],
                pab.centre[2] - pcd.centre[2],
            ];
            r_table_into(&mut r, &mut boys, tmax, alpha, pq);
            let prefactor =
                TWO_PI_POW_2_5 / (pab.p * pcd.p * (pab.p + pcd.p).sqrt()) * pab.weight * pcd.weight;

            for (o, co) in ck.iter().enumerate() {
                let (kx, ky, kz) = co.idx;
                for (sidx, cs) in cl.iter().enumerate() {
                    let (lx, ly, lz) = cs.idx;
                    let list = &mut ket_factors[o * nl + sidx];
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
                                // (-1)^(tt+uu+vv) from the second charge cloud.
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

        // `Σ_tuv E^{μ ν'}_tuv g(t + 1_i)`: the bra contraction at ket powers
        // `nu` (already raised or lowered by the ket derivative), with the
        // Hermite index shifted by the field direction `field`.
        let contract = |os: usize, mu: [usize; 3], nu: [usize; 3], field: usize| -> f64 {
            let shift = |axis: usize| usize::from(axis == field);
            let mut acc = 0.0;
            for t in 0..=(mu[0] + nu[0]) {
                let ex = pab.x.get(mu[0], nu[0], t);
                if ex == 0.0 {
                    continue;
                }
                for u in 0..=(mu[1] + nu[1]) {
                    let exy = ex * pab.y.get(mu[1], nu[1], u);
                    if exy == 0.0 {
                        continue;
                    }
                    for v in 0..=(mu[2] + nu[2]) {
                        let e_ab = exy * pab.z.get(mu[2], nu[2], v);
                        if e_ab == 0.0 {
                            continue;
                        }
                        acc += e_ab * g[g_index(os, t + shift(0), u + shift(1), v + shift(2))];
                    }
                }
            }
            acc
        };

        // The ket exponent: the pair's sum less the bra's own.
        let b = pab.p - pab.bra_exponent;
        for (m, cm) in ci.iter().enumerate() {
            let mu = [cm.idx.0, cm.idx.1, cm.idx.2];
            for (n, cn) in cj.iter().enumerate() {
                let nu = [cn.idx.0, cn.idx.1, cn.idx.2];
                let row = (m * nj + n) * n_ket;
                for os in 0..n_ket {
                    // c[i][j] = ∫∫ μ (∂_j ν) ∂_{1i}(1/r12) λσ
                    let mut c = [[0.0; 3]; 3];
                    for j in 0..3 {
                        let mut up = nu;
                        up[j] += 1;
                        let down = (nu[j] > 0).then(|| {
                            let mut d = nu;
                            d[j] -= 1;
                            d
                        });
                        for (i, row_c) in c.iter_mut().enumerate() {
                            let mut value = -2.0 * b * contract(os, mu, up, i);
                            if let Some(d) = down {
                                value += nu[j] as f64 * contract(os, mu, d, i);
                            }
                            row_c[j] = value;
                        }
                    }
                    // (·)_k = −ε_kij c[i][j]
                    out[0][row + os] -= c[1][2] - c[2][1];
                    out[1][row + os] -= c[2][0] - c[0][2];
                    out[2][row + os] -= c[0][1] - c[1][0];
                }
            }
        }
    }

    // Per-component normalisation of the original components, as the
    // Coulomb kernel applies it: the derivative relation is between
    // unnormalised primitives.
    let norm_k: Vec<f64> = ck
        .iter()
        .map(|co| sk.component_norm(co.powers.0, co.powers.1, co.powers.2))
        .collect();
    let norm_l: Vec<f64> = cl
        .iter()
        .map(|cs| sl.component_norm(cs.powers.0, cs.powers.1, cs.powers.2))
        .collect();
    for (m, cm) in ci.iter().enumerate() {
        let n_i = si.component_norm(cm.powers.0, cm.powers.1, cm.powers.2);
        for (n, cn) in cj.iter().enumerate() {
            let n_j = sj.component_norm(cn.powers.0, cn.powers.1, cn.powers.2);
            for (o, &n_k) in norm_k.iter().enumerate() {
                for (s, &n_l) in norm_l.iter().enumerate() {
                    let idx = ((m * nj + n) * nk + o) * nl + s;
                    let scale = n_i * n_j * n_k * n_l;
                    for axis in &mut out {
                        axis[idx] *= scale;
                    }
                }
            }
        }
    }
    let shells = [Some(si), Some(sj), Some(sk), Some(sl)];
    [
        to_pure_4(&out[0], shells),
        to_pure_4(&out[1], shells),
        to_pure_4(&out[2], shells),
    ]
}
