//! McMurchie–Davidson kernels with every centre given explicitly.
//!
//! The lattice sums need integrals between a shell in the reference cell and
//! shells displaced by lattice vectors, three- and two-centre Coulomb
//! integrals against Gaussians and point charges, and analytic Fourier
//! transforms of shell-pair densities. `qemicore-ints` evaluates the first
//! three inside its native engine, but its block kernels are crate-private and
//! the Fourier transform does not exist there, so the Hermite machinery is
//! written out here on the public Boys function. Every kernel is checked
//! against the molecular engine through its public interface: overlap and
//! kinetic blocks against `MdEngine::one_electron`, point-charge attraction
//! against the nuclear-attraction matrix, and the two- and three-centre
//! Coulomb blocks against `df::fit`.
//!
//! # Conventions
//!
//! A Cartesian Gaussian product is expanded in Hermite Gaussians about the
//! product centre `P` with exponent `p = a + b` (Helgaker, Jørgensen and Olsen,
//! section 9.5):
//!
//! ```text
//! x_A^i x_B^j e^{-a x_A²} e^{-b x_B²} = Σ_t E_t^{ij} Λ_t(x),   Λ_t = (∂/∂P)^t e^{-p (x-P)²}
//! ```
//!
//! and the Gaussian prefactor `exp(-μ X_AB²)` lives in `E_0^{00}`. A single
//! shell is the same expansion with a partner of exponent zero. The Fourier
//! transform of `Λ_t` is `(-ik)^t sqrt(π/p) e^{-k²/4p} e^{-ikP}`, which is what
//! makes the reciprocal-space part of the density fit analytic.
//!
//! Blocks are produced over Cartesian components and then carried to the
//! shell's own functions by `ShellData::to_ao`, which folds in the
//! per-component normalisation and, for a spherical shell, the solid-harmonic
//! transformation: the same two steps, in the same order, as the molecular
//! kernels.

use std::f64::consts::PI;

use qemicore_basis::Shell;
use qemicore_basis::ordering::cartesian_components;
use qemicore_ints::boys::boys_ladder_into;

use crate::linalg::C;

/// A shell reduced to what the kernels read.
#[derive(Debug, Clone)]
pub(crate) struct ShellData {
    pub(crate) l: usize,
    pub(crate) centre: [f64; 3],
    /// `(exponent, coefficient)`; an infinite exponent is a point charge.
    pub(crate) prims: Vec<(f64, f64)>,
    pub(crate) comps: Vec<[usize; 3]>,
    /// `ncart × size`, row-major: component norm times harmonic transform.
    pub(crate) to_ao: Vec<f64>,
    pub(crate) size: usize,
    /// Whether [`ShellData::to_ao`] is the identity.
    pub(crate) trivial: bool,
}

impl ShellData {
    #[allow(clippy::float_cmp)] // An exact identity map is what `trivial` means.
    pub(crate) fn new(shell: &Shell) -> Self {
        let comps: Vec<[usize; 3]> = cartesian_components(shell.l)
            .into_iter()
            .map(|(i, j, k)| [i as usize, j as usize, k as usize])
            .collect();
        let size = shell.size();
        let mut to_ao = shell.transform();
        for (a, (i, j, k)) in cartesian_components(shell.l).into_iter().enumerate() {
            let norm = shell.component_norm(i, j, k);
            for value in &mut to_ao[a * size..(a + 1) * size] {
                *value *= norm;
            }
        }
        let trivial = comps.len() == size
            && to_ao
                .iter()
                .enumerate()
                .all(|(n, &v)| v == f64::from(u8::from(n / size == n % size)));
        Self {
            l: shell.l as usize,
            centre: [shell.center.x, shell.center.y, shell.center.z],
            prims: shell
                .exponents
                .iter()
                .copied()
                .zip(shell.coefficients.iter().copied())
                .collect(),
            comps,
            to_ao,
            size,
            trivial,
        }
    }

    /// A point charge at `centre`.
    pub(crate) fn point(centre: [f64; 3], charge: f64) -> Self {
        Self {
            l: 0,
            centre,
            prims: vec![(f64::INFINITY, charge)],
            comps: vec![[0, 0, 0]],
            to_ao: vec![1.0],
            size: 1,
            trivial: true,
        }
    }

    /// The same angular functions over a different radial expansion.
    pub(crate) fn with_prims(&self, prims: Vec<(f64, f64)>) -> Self {
        Self {
            prims,
            ..self.clone()
        }
    }

    pub(crate) fn ncart(&self) -> usize {
        self.comps.len()
    }

    /// Smallest finite exponent, or infinity for a bare point charge.
    pub(crate) fn min_exponent(&self) -> f64 {
        self.prims.iter().fold(f64::INFINITY, |m, p| m.min(p.0))
    }
}

/// One primitive of a Hermite-expanded distribution.
#[derive(Debug, Clone)]
pub(crate) struct Prim {
    p: f64,
    b: f64,
    centre: [f64; 3],
    coef: f64,
    e: [Vec<f64>; 3],
}

/// A shell pair, or a single shell, as a sum of Hermite Gaussians.
#[derive(Debug, Clone)]
pub(crate) struct Dist {
    lb: usize,
    nt: usize,
    prims: Vec<Prim>,
}

impl Dist {
    pub(crate) fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }

    /// The primitives of total exponent above `limit`, and the rest.
    pub(crate) fn split(self, limit: f64) -> (Self, Self) {
        let (lb, nt) = (self.lb, self.nt);
        let (above, below): (Vec<Prim>, Vec<Prim>) =
            self.prims.into_iter().partition(|prim| prim.p > limit);
        (
            Self {
                lb,
                nt,
                prims: above,
            },
            Self {
                lb,
                nt,
                prims: below,
            },
        )
    }

    fn e(&self, prim: &Prim, axis: usize, i: usize, j: usize, t: usize) -> f64 {
        prim.e[axis][(i * (self.lb + 1) + j) * self.nt + t]
    }
}

/// `E_t^{ij}` for `i ≤ la`, `j ≤ lb`, `t ≤ i + j`, at `(i·(lb+1) + j)·(la+lb+1) + t`.
fn e_table(la: usize, lb: usize, a: f64, b: f64, xa: f64, xb: f64) -> Vec<f64> {
    let p = a + b;
    let (mu, xp) = (a * b / p, (a * xa + b * xb) / p);
    let (pa, pb, half) = (xp - xa, xp - xb, 0.5 / p);
    let nt = la + lb + 1;
    let at = |i: usize, j: usize, t: usize| (i * (lb + 1) + j) * nt + t;
    let mut e = vec![0.0; (la + 1) * (lb + 1) * nt];
    e[0] = (-mu * (xa - xb) * (xa - xb)).exp();
    for j in 0..=lb {
        if j > 0 {
            for t in 0..=j {
                let mut value = pb * e[at(0, j - 1, t)];
                if t > 0 {
                    value += half * e[at(0, j - 1, t - 1)];
                }
                if t + 1 < j {
                    value += (t + 1) as f64 * e[at(0, j - 1, t + 1)];
                }
                e[at(0, j, t)] = value;
            }
        }
        for i in 1..=la {
            for t in 0..=i + j {
                let mut value = pa * e[at(i - 1, j, t)];
                if t > 0 {
                    value += half * e[at(i - 1, j, t - 1)];
                }
                if t + 1 < i + j {
                    value += (t + 1) as f64 * e[at(i - 1, j, t + 1)];
                }
                e[at(i, j, t)] = value;
            }
        }
    }
    e
}

/// The product of shell `a` at `ca` and shell `b` at `cb`.
///
/// `extra` widens the second index of the tables, which the kinetic energy
/// needs by two. A primitive pair whose overlap weight, with a polynomial
/// allowance for the angular factors, is below `floor` is left out.
pub(crate) fn pair(
    a: &ShellData,
    ca: [f64; 3],
    b: &ShellData,
    cb: [f64; 3],
    extra: usize,
    floor: f64,
) -> Dist {
    let r2: f64 = (0..3).map(|d| (ca[d] - cb[d]) * (ca[d] - cb[d])).sum();
    let (la, lb) = (a.l, b.l + extra);
    let reach = (1.0 + r2.sqrt()).powi(i32::try_from(a.l + b.l).unwrap_or(i32::MAX));
    let mut prims = Vec::with_capacity(a.prims.len() * b.prims.len());
    for &(ea, wa) in &a.prims {
        for &(eb, wb) in &b.prims {
            let p = ea + eb;
            let weight = (wa * wb).abs() * (-ea * eb / p * r2).exp() * (PI / p).powf(1.5) * reach;
            if weight < floor {
                continue;
            }
            let centre = [0, 1, 2].map(|d| (ea * ca[d] + eb * cb[d]) / p);
            let e = [0, 1, 2].map(|d| e_table(la, lb, ea, eb, ca[d], cb[d]));
            prims.push(Prim {
                p,
                b: eb,
                centre,
                coef: wa * wb,
                e,
            });
        }
    }
    Dist {
        lb,
        nt: la + lb + 1,
        prims,
    }
}

/// A single shell at `centre` as a Hermite expansion about its own centre.
pub(crate) fn single(a: &ShellData, centre: [f64; 3]) -> Dist {
    let prims = a
        .prims
        .iter()
        .map(|&(ea, wa)| {
            let e = if ea.is_finite() {
                [0, 1, 2].map(|d| e_table(a.l, 0, ea, 0.0, centre[d], centre[d]))
            } else {
                [vec![1.0], vec![1.0], vec![1.0]]
            };
            Prim {
                p: ea,
                b: 0.0,
                centre,
                coef: wa,
                e,
            }
        })
        .collect();
    Dist {
        lb: 0,
        nt: a.l + 1,
        prims,
    }
}

/// Overlap and kinetic blocks over Cartesian components, `ncart_a × ncart_b`.
///
/// `dist` must have been built with `extra = 2`.
pub(crate) fn overlap_kinetic(dist: &Dist, a: &ShellData, b: &ShellData) -> (Vec<f64>, Vec<f64>) {
    let (na, nb) = (a.ncart(), b.ncart());
    let mut overlap = vec![0.0; na * nb];
    let mut kinetic = vec![0.0; na * nb];
    let width = b.l + 1;
    let mut s = [vec![], vec![], vec![]];
    let mut t = [vec![], vec![], vec![]];
    for prim in &dist.prims {
        let root = (PI / prim.p).sqrt();
        for axis in 0..3 {
            s[axis].clear();
            t[axis].clear();
            for i in 0..=a.l {
                for j in 0..=b.l {
                    let at = |jj: usize| dist.e(prim, axis, i, jj, 0) * root;
                    let mut value = 4.0 * prim.b * prim.b * at(j + 2)
                        - 2.0 * prim.b * (2 * j + 1) as f64 * at(j);
                    if j >= 2 {
                        value += (j * (j - 1)) as f64 * at(j - 2);
                    }
                    s[axis].push(at(j));
                    t[axis].push(-0.5 * value);
                }
            }
        }
        for (ia, ca) in a.comps.iter().enumerate() {
            for (ib, cb) in b.comps.iter().enumerate() {
                let at = |axis: usize| ca[axis] * width + cb[axis];
                let (sx, sy, sz) = (s[0][at(0)], s[1][at(1)], s[2][at(2)]);
                let (tx, ty, tz) = (t[0][at(0)], t[1][at(1)], t[2][at(2)]);
                overlap[ia * nb + ib] += prim.coef * sx * sy * sz;
                kinetic[ia * nb + ib] += prim.coef * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
            }
        }
    }
    (overlap, kinetic)
}

/// Reusable buffers of the Coulomb kernel.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    boys: Vec<f64>,
    r: Vec<f64>,
    folded: Vec<f64>,
}

/// Hermite Coulomb integrals `R^n_{tuv}` for `t + u + v + n ≤ order`, stored at
/// `((n·m + t)·m + u)·m + v` with `m = order + 1`.
fn r_table(order: usize, theta: f64, d: [f64; 3], scratch: &mut Scratch) {
    let m = order + 1;
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * m + t) * m + u) * m + v;
    let r = &mut scratch.r;
    r.clear();
    r.resize(m * m * m * m, 0.0);
    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    boys_ladder_into(&mut scratch.boys, order, theta * d2);
    let mut factor = 1.0;
    for (n, f) in scratch.boys.iter().enumerate().take(m) {
        r[at(n, 0, 0, 0)] = factor * f;
        factor *= -2.0 * theta;
    }
    for sum in 1..=order {
        for n in 0..=order - sum {
            for t in 0..=sum {
                for u in 0..=sum - t {
                    let v = sum - t - u;
                    let value = if t > 0 {
                        let lower = if t > 1 {
                            (t - 1) as f64 * r[at(n + 1, t - 2, u, v)]
                        } else {
                            0.0
                        };
                        d[0] * r[at(n + 1, t - 1, u, v)] + lower
                    } else if u > 0 {
                        let lower = if u > 1 {
                            (u - 1) as f64 * r[at(n + 1, t, u - 2, v)]
                        } else {
                            0.0
                        };
                        d[1] * r[at(n + 1, t, u - 1, v)] + lower
                    } else {
                        let lower = if v > 1 {
                            (v - 1) as f64 * r[at(n + 1, t, u, v - 2)]
                        } else {
                            0.0
                        };
                        d[2] * r[at(n + 1, t, u, v - 1)] + lower
                    };
                    r[at(n, t, u, v)] = value;
                }
            }
        }
    }
}

/// Add the Coulomb interaction of `bra` (shells `a`, `b`) with the single-shell
/// distribution `ket` (shell `c`) to `out`, `ncart_a × ncart_b × ncart_c`.
///
/// `(ab|c) = Σ E^{ab}_{tuv} Σ (−1)^{τ+ν+φ} E^c_{τνφ} · 2π^{5/2}/(p q √(p+q)) ·
/// R_{t+τ,u+ν,v+φ}(pq/(p+q), P − C)`; a point charge is the limit `q → ∞`, in
/// which the prefactor is `2π/p` and the reduced exponent is `p`.
///
/// The ket is evaluated at `centre`, not where it was built: the Hermite
/// expansion of a single shell about its own centre does not depend on where
/// that centre is, so one expansion serves every lattice image.
#[allow(clippy::too_many_arguments)] // Two distributions, their shells, a centre and two buffers.
pub(crate) fn coulomb(
    bra: &Dist,
    a: &ShellData,
    b: &ShellData,
    ket: &Dist,
    c: &ShellData,
    centre: [f64; 3],
    out: &mut [f64],
    scratch: &mut Scratch,
) {
    let (lbra, lket) = (a.l + b.l, c.l);
    let order = lbra + lket;
    let (m, mb) = (order + 1, lbra + 1);
    let (nb, nc) = (b.ncart(), c.ncart());
    for bp in &bra.prims {
        for kp in &ket.prims {
            let (theta, prefactor) = if kp.p.is_finite() {
                let sum = bp.p + kp.p;
                (
                    bp.p * kp.p / sum,
                    2.0 * PI.powf(2.5) / (bp.p * kp.p * sum.sqrt()),
                )
            } else {
                (bp.p, 2.0 * PI / bp.p)
            };
            let d = [0, 1, 2].map(|x| bp.centre[x] - centre[x]);
            r_table(order, theta, d, scratch);
            let weight = prefactor * bp.coef * kp.coef;
            // Fold the ket's Hermite coefficients into the table first, so the
            // bra contraction below is over (t, u, v) alone.
            scratch.folded.clear();
            scratch.folded.resize(nc * mb * mb * mb, 0.0);
            for (ic, cc) in c.comps.iter().enumerate() {
                for t in 0..=lbra {
                    for u in 0..=lbra - t {
                        for v in 0..=lbra - t - u {
                            let mut acc = 0.0;
                            for tau in 0..=cc[0] {
                                let ex = ket.e(kp, 0, cc[0], 0, tau);
                                for nu in 0..=cc[1] {
                                    let ey = ket.e(kp, 1, cc[1], 0, nu);
                                    for phi in 0..=cc[2] {
                                        let ez = ket.e(kp, 2, cc[2], 0, phi);
                                        let sign =
                                            if (tau + nu + phi) % 2 == 0 { 1.0 } else { -1.0 };
                                        let index = ((t + tau) * m + u + nu) * m + v + phi;
                                        acc += sign * ex * ey * ez * scratch.r[index];
                                    }
                                }
                            }
                            scratch.folded[((ic * mb + t) * mb + u) * mb + v] = acc;
                        }
                    }
                }
            }
            for (ia, ca) in a.comps.iter().enumerate() {
                for (ib, cb) in b.comps.iter().enumerate() {
                    for ic in 0..nc {
                        let mut acc = 0.0;
                        for t in 0..=ca[0] + cb[0] {
                            let ex = bra.e(bp, 0, ca[0], cb[0], t);
                            for u in 0..=ca[1] + cb[1] {
                                let ey = bra.e(bp, 1, ca[1], cb[1], u);
                                for v in 0..=ca[2] + cb[2] {
                                    let ez = bra.e(bp, 2, ca[2], cb[2], v);
                                    acc += ex
                                        * ey
                                        * ez
                                        * scratch.folded[((ic * mb + t) * mb + u) * mb + v];
                                }
                            }
                        }
                        out[(ia * nb + ib) * nc + ic] += weight * acc;
                    }
                }
            }
        }
    }
}

/// Add `∫ a(r) b(r) e^{-ik·r} dr` at every wavevector in `points` to `out`,
/// `ncart_a × ncart_b × points.len()`.
pub(crate) fn fourier(
    dist: &Dist,
    a: &ShellData,
    b: &ShellData,
    points: &[[f64; 3]],
    out: &mut [C],
) {
    let (nb, np) = (b.ncart(), points.len());
    let width = b.l + 1;
    let mut poly = [vec![], vec![], vec![]];
    for prim in &dist.prims {
        let volume = prim.coef * (PI / prim.p).powf(1.5);
        for (n, k) in points.iter().enumerate() {
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let damping = -k2 / (4.0 * prim.p);
            if damping < -80.0 {
                continue;
            }
            let angle = -(k[0] * prim.centre[0] + k[1] * prim.centre[1] + k[2] * prim.centre[2]);
            let envelope = C::new(angle.cos(), angle.sin()).scale(volume * damping.exp());
            for axis in 0..3 {
                poly[axis].clear();
                for i in 0..=a.l {
                    for j in 0..=b.l {
                        // Σ_t E_t (−ik)^t, with the power carried as a complex number.
                        let (mut acc, mut power) = (C::ZERO, C::ONE);
                        for t in 0..=i + j {
                            acc += power.scale(dist.e(prim, axis, i, j, t));
                            power = C::new(power.im * k[axis], -power.re * k[axis]);
                        }
                        poly[axis].push(acc);
                    }
                }
            }
            for (ia, ca) in a.comps.iter().enumerate() {
                for (ib, cb) in b.comps.iter().enumerate() {
                    let at = |axis: usize| ca[axis] * width + cb[axis];
                    out[(ia * nb + ib) * np + n] +=
                        envelope * poly[0][at(0)] * poly[1][at(1)] * poly[2][at(2)];
                }
            }
        }
    }
}

/// Scalars a block may hold: real integrals or complex lattice sums.
pub(crate) trait Element: Copy {
    const ZERO: Self;
    fn add_scaled(self, other: Self, weight: f64) -> Self;
}

impl Element for f64 {
    const ZERO: Self = 0.0;
    fn add_scaled(self, other: Self, weight: f64) -> Self {
        self + other * weight
    }
}

impl Element for C {
    const ZERO: Self = C::ZERO;
    fn add_scaled(self, other: Self, weight: f64) -> Self {
        self + other.scale(weight)
    }
}

/// Carry one index of a row-major block from Cartesian components to the
/// shell's own functions. `dims` is updated in place.
pub(crate) fn to_ao<T: Element>(
    data: Vec<T>,
    dims: &mut [usize],
    axis: usize,
    shell: &ShellData,
) -> Vec<T> {
    if shell.trivial {
        return data;
    }
    let (ncart, size) = (shell.ncart(), shell.size);
    let inner: usize = dims[axis + 1..].iter().product();
    let outer: usize = dims[..axis].iter().product();
    let mut out = vec![T::ZERO; outer * size * inner];
    for o in 0..outer {
        for cart in 0..ncart {
            let source = &data[(o * ncart + cart) * inner..(o * ncart + cart + 1) * inner];
            for ao in 0..size {
                let weight = shell.to_ao[cart * size + ao];
                if weight == 0.0 {
                    continue;
                }
                let target = &mut out[(o * size + ao) * inner..(o * size + ao + 1) * inner];
                for (slot, &value) in target.iter_mut().zip(source) {
                    *slot = slot.add_scaled(value, weight);
                }
            }
        }
    }
    dims[axis] = size;
    out
}

#[cfg(test)]
mod tests;
