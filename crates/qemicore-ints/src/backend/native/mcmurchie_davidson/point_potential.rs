//! The point-potential blocks of one shell pair in Hermite form: the same
//! integral as [`super::potential_blocks`], factored so that a batch of
//! points costs one matrix product per primitive pair.
//!
//! [`super::potential_blocks`] walks, for every point and every pair of
//! Cartesian components, the triple sum over Hermite indices with three table
//! look-ups per term, and then normalises and transforms every point's block
//! on its own. Nothing in that sum but the Hermite Coulomb integral depends
//! on the point:
//!
//! ```text
//! A_ab(r_g) = Σ_prim Σ_tuv H^prim_{ab,tuv} · R^0_tuv(p, P − r_g)
//! H^prim_{ab,tuv} = (2π/p) c_a c_b · N_a N_b · Σ_cart T_a T_b · E^x_t E^y_u E^z_v
//! ```
//!
//! `H` — coefficients, the primitive prefactor, the component norms and the
//! Cartesian-to-function transform, all folded in — is a property of the
//! shell pair alone and is built once ([`HermitePair::new`]). A batch of
//! points then needs the Hermite Coulomb table at each point, laid out as a
//! `hermite × points` matrix, and the block is `H · R`: a product whose
//! inner loop runs over the points of the batch.
//!
//! The Boys ladder and the Hermite recurrence are [`super::r_table_into`]'s,
//! unchanged. The values differ from [`super::potential_blocks`] in the order
//! of the sums only, which is rounding: a test holds the two together.

use qemicore_basis::Shell;

use super::{RTable, components, e_table, r_table_into};

/// One primitive pair: where its Hermite Coulomb table is evaluated.
#[derive(Debug, Clone, Copy)]
struct Primitive {
    /// Combined exponent `a + b`.
    p: f64,
    /// Gaussian product centre.
    centre: [f64; 3],
}

/// A shell pair's map from Hermite Coulomb integrals to its function block.
#[derive(Debug, Clone)]
pub(crate) struct HermitePair {
    /// Functions of the first shell.
    ni: usize,
    /// Functions of the second shell.
    nj: usize,
    /// `l_i + l_j`: the highest Hermite order.
    tmax: usize,
    /// Positions, in an [`RTable`] of dimension `tmax + 1`, of the `n = 0`
    /// entries with `t + u + v ≤ tmax`.
    slots: Vec<usize>,
    /// Primitive pairs with two non-zero coefficients.
    primitives: Vec<Primitive>,
    /// Per primitive pair, `(ni · nj) × slots.len()`, row-major.
    coefficients: Vec<f64>,
}

/// Per-task scratch of [`HermitePair::blocks_into`], reused across pairs.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    table: Vec<f64>,
    boys: Vec<f64>,
    r: Vec<f64>,
}

impl HermitePair {
    /// The Hermite form of the pair `(si, sj)`.
    pub(crate) fn new(si: &Shell, sj: &Shell) -> Self {
        let (ci, cj) = (components(si.l), components(sj.l));
        let (cart_i, cart_j) = (ci.len(), cj.len());
        let (ni, nj) = (si.size(), sj.size());
        let (li, lj) = (si.l as usize, sj.l as usize);
        let tmax = li + lj;
        let dim = tmax + 1;

        let mut hermite = Vec::new();
        for t in 0..=tmax {
            for u in 0..=(tmax - t) {
                for v in 0..=(tmax - t - u) {
                    hermite.push((t, u, v));
                }
            }
        }
        let slots: Vec<usize> = hermite
            .iter()
            .map(|&(t, u, v)| (t * dim + u) * dim + v)
            .collect();
        let nh = hermite.len();

        // Component norms and the Cartesian-to-function transforms, as
        // `scale_by_component_norms` and `to_pure_2` apply them.
        let norm_i: Vec<f64> = ci
            .iter()
            .map(|c| si.component_norm(c.powers.0, c.powers.1, c.powers.2))
            .collect();
        let norm_j: Vec<f64> = cj
            .iter()
            .map(|c| sj.component_norm(c.powers.0, c.powers.1, c.powers.2))
            .collect();
        let (ti, tj) = (si.transform(), sj.transform());

        let mut primitives = Vec::new();
        let mut coefficients = Vec::new();
        let mut cartesian = vec![0.0; cart_i * cart_j * nh];
        for (ip, &a) in si.exponents.iter().enumerate() {
            for (jp, &b) in sj.exponents.iter().enumerate() {
                if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                    continue;
                }
                let p = a + b;
                let weight = si.coefficients[ip] * sj.coefficients[jp];
                let scale = weight * (2.0 * std::f64::consts::PI / p);
                let ex = e_table(li, lj, a, b, si.center.x - sj.center.x);
                let ey = e_table(li, lj, a, b, si.center.y - sj.center.y);
                let ez = e_table(li, lj, a, b, si.center.z - sj.center.z);
                let centre = si.center.weighted_mean(a, &sj.center, b);

                cartesian.fill(0.0);
                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let norm = scale * norm_i[m] * norm_j[n];
                        let row = &mut cartesian[(m * cart_j + n) * nh..(m * cart_j + n + 1) * nh];
                        for (h, &(t, u, v)) in hermite.iter().enumerate() {
                            if t <= ix + jx && u <= iy + jy && v <= iz + jz {
                                row[h] = norm
                                    * (ex.get(ix, jx, t) * ey.get(iy, jy, u) * ez.get(iz, jz, v));
                            }
                        }
                    }
                }

                let start = coefficients.len();
                coefficients.resize(start + ni * nj * nh, 0.0);
                let block = &mut coefficients[start..];
                for m in 0..cart_i {
                    for f in 0..ni {
                        let left = ti[m * ni + f];
                        if left == 0.0 {
                            continue;
                        }
                        for n in 0..cart_j {
                            for g in 0..nj {
                                let both = left * tj[n * nj + g];
                                if both == 0.0 {
                                    continue;
                                }
                                let source = &cartesian[(m * cart_j + n) * nh..][..nh];
                                let target = &mut block[(f * nj + g) * nh..][..nh];
                                for (o, s) in target.iter_mut().zip(source) {
                                    *o += both * s;
                                }
                            }
                        }
                    }
                }
                primitives.push(Primitive {
                    p,
                    centre: [centre.x, centre.y, centre.z],
                });
            }
        }
        Self {
            ni,
            nj,
            tmax,
            slots,
            primitives,
            coefficients,
        }
    }

    /// Doubles this form holds.
    pub(crate) fn doubles(&self) -> usize {
        self.coefficients.len() + self.slots.len() + 4 * self.primitives.len()
    }

    /// `A_ab(r_g)` at every point, function-pair major: `out[(a·nj + b)·m + g]`
    /// for `m = points.len()`. `out` is resized and overwritten.
    pub(crate) fn blocks_into(
        &self,
        points: &[[f64; 3]],
        scratch: &mut Scratch,
        out: &mut Vec<f64>,
    ) {
        let m = points.len();
        let nh = self.slots.len();
        let stride = self.ni * self.nj;
        out.clear();
        out.resize(stride * m, 0.0);
        scratch.table.clear();
        scratch.table.resize(nh * m, 0.0);
        let dim = self.tmax + 1;
        let mut r = RTable {
            dim,
            data: std::mem::take(&mut scratch.r),
        };
        r.data.resize(dim.pow(4), 0.0);

        for (index, primitive) in self.primitives.iter().enumerate() {
            for (q, point) in points.iter().enumerate() {
                let pc = [
                    primitive.centre[0] - point[0],
                    primitive.centre[1] - point[1],
                    primitive.centre[2] - point[2],
                ];
                r_table_into(&mut r, &mut scratch.boys, self.tmax, primitive.p, pc);
                for (h, &slot) in self.slots.iter().enumerate() {
                    scratch.table[h * m + q] = r.data[slot];
                }
            }
            let coefficients = &self.coefficients[index * stride * nh..(index + 1) * stride * nh];
            for (ab, block) in out.chunks_exact_mut(m).enumerate() {
                for h in 0..nh {
                    let c = coefficients[ab * nh + h];
                    if c != 0.0 {
                        let row = &scratch.table[h * m..(h + 1) * m];
                        for (o, v) in block.iter_mut().zip(row) {
                            *o += c * v;
                        }
                    }
                }
            }
        }
        scratch.r = r.data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::native::potential_blocks;
    use qemicore_mol::Point;

    /// Every angular momentum and both conventions against the per-point
    /// kernel: the same integral, a different order of the sums.
    #[test]
    fn the_hermite_form_is_the_per_point_kernel_to_rounding() {
        let centres = [Point::bohr(0.0, 0.0, 0.0), Point::bohr(1.3, -0.4, 0.7)];
        let shells = [
            Shell::new(0, vec![9.0, 1.7, 0.4], &[0.2, 0.5, 0.4], centres[0], 0).expect("s"),
            Shell::new(1, vec![2.1, 0.5], &[0.6, 0.5], centres[1], 1).expect("p"),
            Shell::new(2, vec![1.2], &[1.0], centres[0], 0).expect("cartesian d"),
            Shell::new_pure(2, vec![1.6, 0.5], &[0.6, 0.5], centres[1], 1).expect("pure d"),
            Shell::new_pure(3, vec![0.9], &[1.0], centres[0], 0).expect("pure f"),
            Shell::new(3, vec![0.8], &[1.0], centres[1], 1).expect("cartesian f"),
        ];
        let points: Vec<[f64; 3]> = (0..37)
            .map(|k| {
                let x = f64::from(k);
                [
                    (0.37 * x).sin() * 3.0,
                    (0.91 * x).cos() * 2.5,
                    0.13 * x - 2.0,
                ]
            })
            .chain([[0.0, 0.0, 0.0], [1.3, -0.4, 0.7]])
            .collect();
        let m = points.len();
        let mut scratch = Scratch::default();
        let mut out = Vec::new();
        let mut worst = 0.0_f64;
        for si in &shells {
            for sj in &shells {
                let reference = potential_blocks(si, sj, &points);
                let pair = HermitePair::new(si, sj);
                pair.blocks_into(&points, &mut scratch, &mut out);
                let stride = si.size() * sj.size();
                for q in 0..m {
                    for ab in 0..stride {
                        let (a, b) = (reference[q * stride + ab], out[ab * m + q]);
                        worst = worst.max((a - b).abs() / a.abs().max(1.0));
                    }
                }
            }
        }
        assert!(worst < 5e-14, "largest difference {worst:e}");
    }
}
