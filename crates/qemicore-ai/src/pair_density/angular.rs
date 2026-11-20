//! The angular algebra of the pair-density model, for any angular momentum.
//!
//! Everything here is derived from one definition, so that no table has to
//! agree with another: the real solid harmonic of degree `λ` and order `m` is
//! the polynomial
//!
//! ```text
//! C_λm = Π_λ^m(z, r²) · Re (x + iy)^m        (m ≥ 0, stored at index λ + m)
//! S_λm = Π_λ^m(z, r²) · Im (x + iy)^m        (m > 0, stored at index λ − m)
//! Π_λ^m = Σ_k (−1)^k C(λ,k) C(2λ−2k, λ) (λ−2k)!/(λ−2k−m)! · r^{2k} z^{λ−2k−m}
//! ```
//!
//! normalised on the sphere. Cosine and sine functions of one `m` share
//! `Π_λ^m`, so the pair turns as a two-vector about `z` whatever `λ` is; that
//! is what makes the cylindrical tensors of [`axial`] invariants for unequal
//! `λ`. For `λ = 1` the three functions are `y, z, x`.
//!
//! * [`Harmonics::rotation`] is the matrix of a rotation on these functions,
//!   from substituting the rotated coordinates into the polynomials.
//! * [`parts`] cuts a shell of the basis — Cartesian or pure, as
//!   `qemicore-basis` orders and normalises it — into its irreducible parts
//!   `λ = l, l − 2, …` (a pure shell has one; six Cartesian d functions are a
//!   `λ = 2` part and an s-like `r²` part), with the maps that take a density
//!   block to and from them.
//! * [`coupling`] gives, for two parts on one atom, the parts `L` of their
//!   block that a neighbour along `e` can induce, as combinations of the
//!   cylindrical tensors; the Clebsch–Gordan coefficients are Racah's sum.

use std::collections::BTreeMap;

use qemicore_basis::ordering::{cart_to_pure, cartesian_components, cartesian_overlap};
use qemicore_basis::shell::double_factorial_odd;

/// An angular momentum as a signed integer.
fn int(l: usize) -> i32 {
    i32::try_from(l).unwrap_or(i32::MAX)
}

fn factorial(n: u32) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * f64::from(k))
}

fn binomial(n: u32, k: u32) -> f64 {
    if k > n {
        return 0.0;
    }
    factorial(n) / (factorial(k) * factorial(n - k))
}

/// Position of `x^i y^j z^(l−i−j)` among the Cartesian components of degree
/// `l` (`qemicore_basis::ordering::cartesian_components`).
fn cart_index(l: u32, i: u32, j: u32) -> usize {
    let n = (l - i) as usize;
    n * (n + 1) / 2 + (n - j as usize)
}

/// Sphere overlap of two bare monomials of one degree, up to the factor
/// common to the degree: `(a−1)!!(b−1)!!(c−1)!!` for even sums of powers.
fn bare_overlap(p: (u32, u32, u32), q: (u32, u32, u32)) -> f64 {
    let (a, b, c) = (p.0 + q.0, p.1 + q.1, p.2 + q.2);
    if a % 2 != 0 || b % 2 != 0 || c % 2 != 0 {
        return 0.0;
    }
    double_factorial_odd(a / 2) * double_factorial_odd(b / 2) * double_factorial_odd(c / 2)
}

/// The harmonic `(λ, m)` as coefficients of the bare monomials of degree
/// `λ`, unnormalised.
fn harmonic(lam: u32, m: i32) -> Vec<f64> {
    let comps = cartesian_components(lam);
    let mut out = vec![0.0; comps.len()];
    let ma = m.unsigned_abs();
    // Re or Im of (x + iy)^|m|: powers of y and their coefficients.
    let mut planar: Vec<(u32, f64)> = Vec::new();
    for p in 0..=ma {
        let cosine = p % 2 == 0;
        if cosine != (m >= 0) {
            continue;
        }
        let sign = if (p / 2) % 2 == 0 { 1.0 } else { -1.0 };
        planar.push((p, sign * binomial(ma, p)));
    }
    for k in 0..=(lam - ma) / 2 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let radial =
            sign * binomial(lam, k) * binomial(2 * lam - 2 * k, lam) * factorial(lam - 2 * k)
                / factorial(lam - 2 * k - ma);
        // r^{2k} = Σ k!/(a! b! c!) x^{2a} y^{2b} z^{2c}.
        for a in 0..=k {
            for b in 0..=(k - a) {
                let c = k - a - b;
                let multinomial = factorial(k) / (factorial(a) * factorial(b) * factorial(c));
                for &(p, planar_coefficient) in &planar {
                    let i = 2 * a + ma - p;
                    let j = 2 * b + p;
                    out[cart_index(lam, i, j)] += radial * multinomial * planar_coefficient;
                }
            }
        }
    }
    out
}

/// Multiply a polynomial of degree `d` (dense, bare monomials) by the linear
/// form `f·(x, y, z)`.
fn times_linear(d: u32, poly: &[f64], form: [f64; 3]) -> Vec<f64> {
    let mut out = vec![0.0; cartesian_components(d + 1).len()];
    for (index, &(i, j, _)) in cartesian_components(d).iter().enumerate() {
        let c = poly[index];
        if c == 0.0 {
            continue;
        }
        out[cart_index(d + 1, i + 1, j)] += c * form[0];
        out[cart_index(d + 1, i, j + 1)] += c * form[1];
        out[cart_index(d + 1, i, j)] += c * form[2];
    }
    out
}

/// Multiply a polynomial of degree `d` by `x² + y² + z²`.
fn times_r2(d: u32, poly: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cartesian_components(d + 2).len()];
    for (index, &(i, j, _)) in cartesian_components(d).iter().enumerate() {
        let c = poly[index];
        out[cart_index(d + 2, i + 2, j)] += c;
        out[cart_index(d + 2, i, j + 2)] += c;
        out[cart_index(d + 2, i, j)] += c;
    }
    out
}

/// The `2λ + 1` real solid harmonics of one degree.
#[derive(Debug, Clone)]
pub(super) struct Harmonics {
    lam: u32,
    comps: Vec<(u32, u32, u32)>,
    /// `(2λ+1) × ncart`: each harmonic over the bare monomials, normalised.
    h: Vec<f64>,
    /// `h` times the monomials' sphere overlap.
    hs: Vec<f64>,
}

impl Harmonics {
    pub(super) fn new(lam: u32) -> Self {
        let comps = cartesian_components(lam);
        let (n, nc) = (2 * lam as usize + 1, comps.len());
        let mut h = vec![0.0; n * nc];
        let mut hs = vec![0.0; n * nc];
        let top = int(lam as usize);
        for (row, m) in (-top..=top).enumerate() {
            let bare = harmonic(lam, m);
            let mut projected = vec![0.0; nc];
            for a in 0..nc {
                for b in 0..nc {
                    projected[a] += bare_overlap(comps[a], comps[b]) * bare[b];
                }
            }
            let norm = bare
                .iter()
                .zip(&projected)
                .fold(0.0, |acc, (x, y)| acc + x * y)
                .sqrt();
            for a in 0..nc {
                h[row * nc + a] = bare[a] / norm;
                hs[row * nc + a] = projected[a] / norm;
            }
        }
        Self { lam, comps, h, hs }
    }

    /// Functions in the set.
    pub(super) fn size(&self) -> usize {
        2 * self.lam as usize + 1
    }

    /// `D[a][μ] = ⟨Y_a | Y_μ ∘ Rᵀ⟩`, row-major: the harmonics of the frame
    /// `R` (columns its axes) over the fixed ones.
    pub(super) fn rotation(&self, r: &[[f64; 3]; 3]) -> Vec<f64> {
        let (n, nc) = (self.size(), self.comps.len());
        if self.lam == 0 {
            return vec![1.0];
        }
        // Each monomial with the frame's coordinates substituted.
        let forms = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let mut turned = vec![0.0; nc * nc];
        for (t, &(i, j, k)) in self.comps.iter().enumerate() {
            let mut poly = vec![1.0];
            let mut degree = 0;
            for (power, form) in [(i, forms[0]), (j, forms[1]), (k, forms[2])] {
                for _ in 0..power {
                    poly = times_linear(degree, &poly, form);
                    degree += 1;
                }
            }
            turned[t * nc..(t + 1) * nc].copy_from_slice(&poly);
        }
        let mut d = vec![0.0; n * n];
        for mu in 0..n {
            // Y_μ ∘ Rᵀ over the monomials.
            let mut image = vec![0.0; nc];
            for t in 0..nc {
                let c = self.h[mu * nc + t];
                if c == 0.0 {
                    continue;
                }
                for a in 0..nc {
                    image[a] += c * turned[t * nc + a];
                }
            }
            for a in 0..n {
                let mut acc = 0.0;
                for (c, value) in image.iter().enumerate() {
                    acc += self.hs[a * nc + c] * value;
                }
                d[a * n + mu] = acc;
            }
        }
        d
    }
}

/// A rotation whose third axis is the unit vector `e`; rows by columns.
pub(super) fn frame(e: [f64; 3]) -> [[f64; 3]; 3] {
    if e[2] < 0.0 {
        // The frame of −e, turned by π about its first axis.
        let r = frame([-e[0], -e[1], -e[2]]);
        return [
            [r[0][0], -r[0][1], -r[0][2]],
            [r[1][0], -r[1][1], -r[1][2]],
            [r[2][0], -r[2][1], -r[2][2]],
        ];
    }
    let s = 1.0 / (1.0 + e[2]);
    [
        [1.0 - e[0] * e[0] * s, -e[0] * e[1] * s, e[0]],
        [-e[0] * e[1] * s, 1.0 - e[1] * e[1] * s, e[1]],
        [-e[0], -e[1], e[2]],
    ]
}

/// The cylindrical tensor of order `m` between parts `λ₁` and `λ₂` about the
/// axis whose rotations are `d1`, `d2`: `n₁ × n₂`, row-major. In the axis's
/// own frame it is one on the two diagonal places of `±m` and zero elsewhere
/// (squared norm 1 for `m = 0`, 2 otherwise).
pub(super) fn axial(d1: &[f64], lam1: usize, d2: &[f64], lam2: usize, m: usize) -> Vec<f64> {
    let (n1, n2) = (2 * lam1 + 1, 2 * lam2 + 1);
    let mut out = vec![0.0; n1 * n2];
    for a in 0..n1 {
        for b in 0..n2 {
            let mut v = d1[a * n1 + lam1 + m] * d2[b * n2 + lam2 + m];
            if m > 0 {
                v += d1[a * n1 + lam1 - m] * d2[b * n2 + lam2 - m];
            }
            out[a * n2 + b] = v;
        }
    }
    out
}

/// `⟨j₁ m₁ j₂ m₂ | J M⟩`, integer momenta, by Racah's sum.
pub(super) fn clebsch_gordan(j1: i32, m1: i32, j2: i32, m2: i32, j: i32, m: i32) -> f64 {
    if m1 + m2 != m || j < (j1 - j2).abs() || j > j1 + j2 {
        return 0.0;
    }
    if m1.abs() > j1 || m2.abs() > j2 || m.abs() > j {
        return 0.0;
    }
    let f = |n: i32| factorial(n.unsigned_abs());
    let prefactor = (f64::from(2 * j + 1) * f(j + j1 - j2) * f(j - j1 + j2) * f(j1 + j2 - j)
        / f(j1 + j2 + j + 1))
    .sqrt()
        * (f(j + m) * f(j - m) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2)).sqrt();
    let mut sum = 0.0;
    for k in 0..=(j1 + j2 - j) {
        let terms = [
            k,
            j1 + j2 - j - k,
            j1 - m1 - k,
            j2 + m2 - k,
            j - j2 + m1 + k,
            j - j1 - m2 + k,
        ];
        if terms.iter().any(|&t| t < 0) {
            continue;
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign / terms.iter().fold(1.0, |acc, &t| acc * f(t));
    }
    prefactor * sum
}

/// For a block of parts `λ₁`, `λ₂` on one atom: each `L` a neighbour can
/// induce (`|λ₁ − λ₂| ≤ L ≤ λ₁ + λ₂`, `λ₁ + λ₂ + L` even), with the
/// coefficients of the cylindrical tensors `m = 0 … min(λ₁, λ₂)` that make
/// its tensor about the neighbour's direction.
///
/// For `L > 0` the tensor is the `L` part of the `m = 0` tensor (for two p
/// shells, `e eᵀ − 1/3`); for `L = 0` it is the unit matrix.
pub(super) fn coupling(lam1: usize, lam2: usize) -> Vec<(usize, Vec<f64>)> {
    let (j1, j2) = (int(lam1), int(lam2));
    let least = lam1.min(lam2);
    let mut out = Vec::new();
    for big in lam1.abs_diff(lam2)..=lam1 + lam2 {
        if !(lam1 + lam2 + big).is_multiple_of(2) {
            continue;
        }
        if big == 0 {
            out.push((0, vec![1.0; least + 1]));
            continue;
        }
        let j = int(big);
        let c0 = clebsch_gordan(j1, 0, j2, 0, j, 0);
        let coefficients = (0..=least)
            .map(|m| {
                let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                c0 * sign * clebsch_gordan(j1, int(m), j2, -int(m), j, 0)
            })
            .collect();
        out.push((big, coefficients));
    }
    out
}

/// One irreducible part of a shell.
#[derive(Debug, Clone)]
pub(super) struct Part {
    /// Its angular momentum.
    pub(super) lam: usize,
    /// `(2λ+1) × n`: a density block's index over the shell's `n` functions
    /// to the part's harmonics (`B' = to · B · toᵀ`).
    pub(super) to: Vec<f64>,
    /// `(2λ+1) × n`: the harmonics over the shell's functions
    /// (`B = backᵀ · B' · back`).
    pub(super) back: Vec<f64>,
}

/// The irreducible parts of a shell of angular momentum `l`, Cartesian or
/// pure, leading part first.
pub(super) fn parts(l: u32, pure: bool, harmonics: &BTreeMap<u32, Harmonics>) -> Vec<Part> {
    let comps = cartesian_components(l);
    let nc = comps.len();
    let overlap = cartesian_overlap(l);
    // Each Cartesian function of the shell is its monomial times this.
    let norms: Vec<f64> = comps
        .iter()
        .map(|&(i, j, k)| {
            (double_factorial_odd(l)
                / (double_factorial_odd(i) * double_factorial_odd(j) * double_factorial_odd(k)))
            .sqrt()
        })
        .collect();
    let mut out = Vec::new();
    let mut lam = l;
    loop {
        let set = &harmonics[&lam];
        let n = set.size();
        let lc = set.comps.len();
        // r^{l−λ} Y_λm over the shell's normalised Cartesian functions.
        let mut u = vec![0.0; n * nc];
        let mut us = vec![0.0; n * nc];
        for row in 0..n {
            let mut poly = set.h[row * lc..(row + 1) * lc].to_vec();
            let mut degree = lam;
            while degree < l {
                poly = times_r2(degree, &poly);
                degree += 2;
            }
            let over: Vec<f64> = poly.iter().zip(&norms).map(|(c, n)| c / n).collect();
            let mut projected = vec![0.0; nc];
            for a in 0..nc {
                for b in 0..nc {
                    projected[a] += overlap[a * nc + b] * over[b];
                }
            }
            let norm = over
                .iter()
                .zip(&projected)
                .fold(0.0, |acc, (x, y)| acc + x * y)
                .sqrt();
            for a in 0..nc {
                u[row * nc + a] = over[a] / norm;
                us[row * nc + a] = projected[a] / norm;
            }
        }
        if pure {
            // The basis's own pure functions over the same Cartesians: the
            // harmonics here are a signed permutation of them.
            let t = cart_to_pure(l);
            let np = 2 * l as usize + 1;
            let mut o = vec![0.0; n * np];
            for row in 0..n {
                for col in 0..np {
                    let mut acc = 0.0;
                    for a in 0..nc {
                        acc += us[row * nc + a] * t[a * np + col];
                    }
                    o[row * np + col] = acc;
                }
            }
            out.push(Part {
                lam: lam as usize,
                to: o.clone(),
                back: o,
            });
            break;
        }
        out.push(Part {
            lam: lam as usize,
            to: us,
            back: u,
        });
        if lam < 2 {
            break;
        }
        lam -= 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(axis: usize, angle: f64) -> [[f64; 3]; 3] {
        let (c, s) = (angle.cos(), angle.sin());
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut r = [[0.0; 3]; 3];
        r[axis][axis] = 1.0;
        r[i][i] = c;
        r[j][j] = c;
        r[i][j] = -s;
        r[j][i] = s;
        r
    }

    fn product(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        out
    }

    fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
            }
        }
        out
    }

    #[test]
    fn rotations_are_orthogonal_and_compose() {
        let (r1, r2) = (turn(2, 0.7), product(&turn(0, -1.3), &turn(1, 0.4)));
        for lam in 0..=4 {
            let set = Harmonics::new(lam);
            let n = set.size();
            let (d1, d2) = (set.rotation(&r1), set.rotation(&r2));
            let d12 = set.rotation(&product(&r1, &r2));
            let composed = matmul(&d1, &d2, n);
            for i in 0..n {
                for j in 0..n {
                    let gram: f64 = (0..n).map(|k| d1[k * n + i] * d1[k * n + j]).sum();
                    let unit = if i == j { 1.0 } else { 0.0 };
                    assert!((gram - unit).abs() < 1e-12, "λ = {lam}");
                    assert!(
                        (composed[i * n + j] - d12[i * n + j]).abs() < 1e-12,
                        "λ = {lam}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_p_harmonics_are_y_z_x_and_the_frame_carries_its_axis() {
        let e = [0.36, -0.48, -0.8];
        let r = frame(e);
        for (row, axis) in r.iter().zip(e) {
            assert!((row[2] - axis).abs() < 1e-15);
        }
        let d = Harmonics::new(1).rotation(&r);
        // Column m = 0 is the axis, in the order y, z, x.
        for (a, component) in [e[1], e[2], e[0]].into_iter().enumerate() {
            assert!((d[a * 3 + 1] - component).abs() < 1e-14);
        }
    }

    #[test]
    fn a_turn_about_the_axis_leaves_the_cylindrical_tensors() {
        let e = [0.6, 0.0, 0.8];
        let about = {
            // Rotation by 0.9 about e: frame · turn(z) · frameᵀ.
            let f = frame(e);
            let mut ft = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    ft[i][j] = f[j][i];
                }
            }
            product(&product(&f, &turn(2, 0.9)), &ft)
        };
        let sets: Vec<Harmonics> = (0..=3).map(Harmonics::new).collect();
        for (l1, l2) in [(1, 1), (1, 2), (2, 2), (0, 2), (2, 3), (3, 3)] {
            let (n1, n2) = (2 * l1 + 1, 2 * l2 + 1);
            let (d1, d2) = (sets[l1].rotation(&frame(e)), sets[l2].rotation(&frame(e)));
            let (t1, t2) = (sets[l1].rotation(&about), sets[l2].rotation(&about));
            for m in 0..=l1.min(l2) {
                let a = axial(&d1, l1, &d2, l2, m);
                for i in 0..n1 {
                    for j in 0..n2 {
                        let mut turned = 0.0;
                        for p in 0..n1 {
                            for q in 0..n2 {
                                turned += t1[i * n1 + p] * a[p * n2 + q] * t2[j * n2 + q];
                            }
                        }
                        assert!((turned - a[i * n2 + j]).abs() < 1e-12, "{l1} {l2} m = {m}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_couplings_are_the_parts_of_the_sigma_tensor() {
        // Two p shells: L = 0 the unit matrix, L = 2 the traceless e eᵀ.
        let found = coupling(1, 1);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0], (0, vec![1.0, 1.0]));
        assert_eq!(found[1].0, 2);
        assert!((found[1].1[0] - 2.0 / 3.0).abs() < 1e-14);
        assert!((found[1].1[1] + 1.0 / 3.0).abs() < 1e-14);
        assert_eq!(coupling(0, 1), vec![(1, vec![1.0])]);
        // Any two parts: the L parts (L = 0 as 1/(2λ+1) of the unit matrix)
        // add up to the m = 0 tensor, and are orthogonal to each other.
        for (l1, l2) in [(1, 2), (2, 2), (1, 3), (2, 3), (3, 3)] {
            let found = coupling(l1, l2);
            let least = l1.min(l2);
            let weight = |m: usize| if m == 0 { 1.0 } else { 2.0 };
            let mut total = vec![0.0; least + 1];
            for (big, c) in &found {
                let scale = if *big == 0 {
                    1.0 / (2 * l1 + 1) as f64
                } else {
                    1.0
                };
                for m in 0..=least {
                    total[m] += scale * c[m];
                }
            }
            assert!((total[0] - 1.0).abs() < 1e-12, "{l1} {l2}: {total:?}");
            assert!(
                total[1..].iter().all(|v| v.abs() < 1e-12),
                "{l1} {l2}: {total:?}"
            );
            for (i, (_, a)) in found.iter().enumerate() {
                for (_, b) in &found[i + 1..] {
                    let dot: f64 = (0..=least).map(|m| weight(m) * a[m] * b[m]).sum();
                    assert!(dot.abs() < 1e-12, "{l1} {l2}");
                }
            }
        }
    }

    #[test]
    fn a_shell_s_parts_are_orthonormal_and_complete() {
        let harmonics: BTreeMap<u32, Harmonics> = (0..=4).map(|l| (l, Harmonics::new(l))).collect();
        for l in 0..=4_u32 {
            for pure in [false, true] {
                let found = parts(l, pure, &harmonics);
                let n = if pure {
                    2 * l as usize + 1
                } else {
                    cartesian_components(l).len()
                };
                let total: usize = found.iter().map(|p| 2 * p.lam + 1).sum();
                assert_eq!(total, n, "l = {l}, pure = {pure}");
                // to · backᵀ is the unit matrix over all the parts together.
                let rows: Vec<(&[f64], &[f64])> = found
                    .iter()
                    .flat_map(|p| {
                        (0..=2 * p.lam)
                            .map(move |r| (&p.to[r * n..(r + 1) * n], &p.back[r * n..(r + 1) * n]))
                    })
                    .collect();
                for (i, (to, _)) in rows.iter().enumerate() {
                    for (j, (_, back)) in rows.iter().enumerate() {
                        let dot: f64 = to.iter().zip(*back).map(|(a, b)| a * b).sum();
                        let unit = if i == j { 1.0 } else { 0.0 };
                        assert!((dot - unit).abs() < 1e-12, "l = {l}, pure = {pure}");
                    }
                }
            }
        }
        // A p shell's one part is its own functions in the order y, z, x.
        let p = &parts(1, false, &harmonics)[0];
        let expected = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        for (found, wanted) in p.to.iter().zip(expected) {
            assert!((found - wanted).abs() < 1e-14);
        }
    }
}
