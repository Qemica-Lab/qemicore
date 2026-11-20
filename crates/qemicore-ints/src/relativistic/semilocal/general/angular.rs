//! Real spherical harmonics as Cartesian polynomials on the unit sphere, and
//! the exact angular integrals the general semilocal evaluator contracts.
//!
//! `Y_λμ` for `λ ≤ LAMBDA_MAX` is built from the basis crate's real solid
//! harmonics ([`qemicore_basis::ordering::cart_to_pure`], Schlegel and Frisch
//! 1995) by undoing its per-component normalization and renormalizing on the
//! sphere with the closed-form monomial integral
//! `∫ x^a y^b z^c dΩ = 4π (a−1)!!(b−1)!!(c−1)!!/(a+b+c+1)!!` (even powers).
//! Only two properties are load-bearing, and both are tested here rather than
//! assumed: the `2λ+1` functions are orthonormal on the sphere, and they are
//! harmonic. Phase and order within one `λ` cannot change any result, because
//! every use sums over the complete set (`Σ_μ Y_λμ(a)Y_λμ(b)` is the addition
//! theorem; `Σ_m |lm⟩⟨lm|` is the projector).

use std::sync::OnceLock;

use qemicore_basis::{double_factorial_odd, ordering};

/// Highest projector angular momentum (f).
pub(super) const L_MAX: usize = 3;
/// Highest basis-shell angular momentum (g, as def2-QZVP uses).
pub(super) const SHELL_L_MAX: usize = 4;
/// Highest harmonic degree in the plane-wave expansion: `L_MAX + SHELL_L_MAX`.
pub(super) const LAMBDA_MAX: usize = L_MAX + SHELL_L_MAX;
/// Number of projector components `Σ_{l≤3}(2l+1)`.
pub(super) const LM_COUNT: usize = (L_MAX + 1) * (L_MAX + 1);

/// A small degree or power as `u32` (every degree here is below 16).
pub(super) fn deg(n: usize) -> u32 {
    u32::try_from(n).expect("degree below 16")
}

/// A small degree or power as `i32`, for `powi`.
pub(super) fn pow(n: usize) -> i32 {
    i32::try_from(n).expect("degree below 16")
}

/// `x^p y^q z^s` for a small exponent triple.
pub(super) fn monomial<R: qemicore_tensor::dual::Real>(v: [R; 3], p: [usize; 3]) -> R {
    v[0].powi(pow(p[0])) * v[1].powi(pow(p[1])) * v[2].powi(pow(p[2]))
}

/// `∫ Ω_x^a Ω_y^b Ω_z^c dΩ` over the unit sphere, exactly.
pub(super) fn sphere_monomial(a: usize, b: usize, c: usize) -> f64 {
    if a % 2 == 1 || b % 2 == 1 || c % 2 == 1 {
        return 0.0;
    }
    let half = |n: usize| u32::try_from(n / 2).expect("small degree");
    4.0 * std::f64::consts::PI
        * double_factorial_odd(half(a))
        * double_factorial_odd(half(b))
        * double_factorial_odd(half(c))
        / double_factorial_odd(half(a + b + c) + 1)
}

/// Cartesian exponent triples of total degree `n`, in canonical basis order.
pub(super) fn monomials(n: usize) -> Vec<[usize; 3]> {
    ordering::cartesian_components(u32::try_from(n).expect("small degree"))
        .into_iter()
        .map(|(i, j, k)| [i as usize, j as usize, k as usize])
        .collect()
}

/// Index of `[i,j,k]` in [`monomials`] of degree `i+j+k`.
pub(super) fn monomial_index([i, j, k]: [usize; 3]) -> usize {
    // Canonical order: decreasing x, then decreasing y.
    let n = i + j + k;
    let before_x = (n - i) * (n - i + 1) / 2;
    before_x + (n - i - j)
}

/// Sphere-normalized real harmonics of degree `λ`: `2λ+1` rows of bare
/// monomial coefficients over [`monomials`]`(λ)`.
pub(super) fn harmonics(lambda: usize) -> &'static [Vec<f64>] {
    static TABLES: [OnceLock<Vec<Vec<f64>>>; LAMBDA_MAX + 1] =
        [const { OnceLock::new() }; LAMBDA_MAX + 1];
    TABLES[lambda].get_or_init(|| derive_harmonics(lambda))
}

fn derive_harmonics(lambda: usize) -> Vec<Vec<f64>> {
    let l = u32::try_from(lambda).expect("small degree");
    let comps = monomials(lambda);
    let npure = 2 * lambda + 1;
    let t = ordering::cart_to_pure(l);
    let mut rows = Vec::with_capacity(npure);
    for m in 0..npure {
        let mut row: Vec<f64> = comps
            .iter()
            .enumerate()
            .map(|(c, &[i, j, k])| {
                let norm = (double_factorial_odd(l)
                    / (double_factorial_odd(deg(i))
                        * double_factorial_odd(deg(j))
                        * double_factorial_odd(deg(k))))
                .sqrt();
                t[c * npure + m] * norm
            })
            .collect();
        let mut norm_sq = 0.0;
        for (a, &ca) in comps.iter().enumerate() {
            for (b, &cb) in comps.iter().enumerate() {
                norm_sq +=
                    row[a] * row[b] * sphere_monomial(ca[0] + cb[0], ca[1] + cb[1], ca[2] + cb[2]);
            }
        }
        let scale = 1.0 / norm_sq.sqrt();
        for value in &mut row {
            *value *= scale;
        }
        rows.push(row);
    }
    rows
}

/// `∫ Y_lm Y_λμ Ω^{abc} dΩ`, as `[m][μ][abc]` with `abc` over
/// [`monomials`]`(n)`. Zero unless `l+λ+n` is even and `λ ≤ l+n`.
#[derive(Debug)]
pub(super) struct Triple {
    pub(super) lambda_mu: usize,
    pub(super) ncart: usize,
    pub(super) values: Vec<f64>,
}

impl Triple {
    pub(super) fn get(&self, m: usize, mu: usize, abc: usize) -> f64 {
        self.values[(m * self.lambda_mu + mu) * self.ncart + abc]
    }
}

/// The triple integral table for projector `l`, harmonic `λ`, degree `n`.
pub(super) fn triple(l: usize, lambda: usize, n: usize) -> &'static Triple {
    const COUNT: usize = (L_MAX + 1) * (LAMBDA_MAX + 1) * (SHELL_L_MAX + 1);
    static TABLES: [OnceLock<Triple>; COUNT] = [const { OnceLock::new() }; COUNT];
    let index = (l * (LAMBDA_MAX + 1) + lambda) * (SHELL_L_MAX + 1) + n;
    TABLES[index].get_or_init(|| derive_triple(l, lambda, n))
}

fn derive_triple(l: usize, lambda: usize, n: usize) -> Triple {
    let (yl, ylam) = (harmonics(l), harmonics(lambda));
    let (cl, clam, cn) = (monomials(l), monomials(lambda), monomials(n));
    let mut values = vec![0.0; yl.len() * ylam.len() * cn.len()];
    if (l + lambda + n).is_multiple_of(2) && lambda <= l + n {
        for (m, row_m) in yl.iter().enumerate() {
            for (mu, row_mu) in ylam.iter().enumerate() {
                for (abc, p) in cn.iter().enumerate() {
                    let mut acc = 0.0;
                    for (a, qa) in cl.iter().enumerate() {
                        if row_m[a] == 0.0 {
                            continue;
                        }
                        for (b, qb) in clam.iter().enumerate() {
                            if row_mu[b] == 0.0 {
                                continue;
                            }
                            acc += row_m[a]
                                * row_mu[b]
                                * sphere_monomial(
                                    qa[0] + qb[0] + p[0],
                                    qa[1] + qb[1] + p[1],
                                    qa[2] + qb[2] + p[2],
                                );
                        }
                    }
                    values[(m * ylam.len() + mu) * cn.len() + abc] = acc;
                }
            }
        }
    }
    Triple {
        lambda_mu: ylam.len(),
        ncart: cn.len(),
        values,
    }
}

/// `∫ Y_lm Ω^{abc} dΩ`, as `[m][abc]` over [`monomials`]`(n)`.
pub(super) fn single(l: usize, n: usize) -> &'static [f64] {
    const COUNT: usize = (L_MAX + 1) * (SHELL_L_MAX + 1);
    static TABLES: [OnceLock<Vec<f64>>; COUNT] = [const { OnceLock::new() }; COUNT];
    TABLES[l * (SHELL_L_MAX + 1) + n].get_or_init(|| {
        let (yl, cl, cn) = (harmonics(l), monomials(l), monomials(n));
        let mut values = vec![0.0; yl.len() * cn.len()];
        for (m, row) in yl.iter().enumerate() {
            for (abc, p) in cn.iter().enumerate() {
                let mut acc = 0.0;
                for (a, q) in cl.iter().enumerate() {
                    acc += row[a] * sphere_monomial(q[0] + p[0], q[1] + p[1], q[2] + p[2]);
                }
                values[m * cn.len() + abc] = acc;
            }
        }
        values
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere_inner(a: &[f64], ca: &[[usize; 3]], b: &[f64], cb: &[[usize; 3]]) -> f64 {
        let mut acc = 0.0;
        for (x, p) in a.iter().zip(ca) {
            for (y, q) in b.iter().zip(cb) {
                acc += x * y * sphere_monomial(p[0] + q[0], p[1] + q[1], p[2] + q[2]);
            }
        }
        acc
    }

    #[test]
    fn monomial_integrals_match_closed_forms() {
        let four_pi = 4.0 * std::f64::consts::PI;
        assert!((sphere_monomial(0, 0, 0) - four_pi).abs() < 1e-14);
        assert!((sphere_monomial(2, 0, 0) - four_pi / 3.0).abs() < 1e-14);
        assert!((sphere_monomial(2, 2, 0) - four_pi / 15.0).abs() < 1e-14);
        assert!((sphere_monomial(4, 0, 0) - four_pi / 5.0).abs() < 1e-14);
        assert!(sphere_monomial(1, 2, 0).abs() < f64::MIN_POSITIVE);
        for n in 0..=6 {
            for (index, &p) in monomials(n).iter().enumerate() {
                assert_eq!(monomial_index(p), index);
            }
        }
    }

    #[test]
    fn harmonics_through_degree_seven_are_orthonormal_and_harmonic() {
        for lambda in 0..=LAMBDA_MAX {
            let rows = harmonics(lambda);
            let comps = monomials(lambda);
            assert_eq!(rows.len(), 2 * lambda + 1);
            for (m, a) in rows.iter().enumerate() {
                for (mu, b) in rows.iter().enumerate() {
                    let want = f64::from(u8::from(m == mu));
                    let got = sphere_inner(a, &comps, b, &comps);
                    assert!((got - want).abs() < 1e-12, "λ={lambda} ({m},{mu}) {got}");
                }
                // Laplacian of the homogeneous polynomial vanishes.
                if lambda >= 2 {
                    let lower = monomials(lambda - 2);
                    let mut lap = vec![0.0; lower.len()];
                    for (c, &p) in comps.iter().enumerate() {
                        for axis in 0..3 {
                            if p[axis] >= 2 {
                                let mut q = p;
                                q[axis] -= 2;
                                lap[monomial_index(q)] += a[c] * (p[axis] * (p[axis] - 1)) as f64;
                            }
                        }
                    }
                    assert!(lap.iter().all(|v| v.abs() < 1e-9), "λ={lambda} m={m}");
                }
            }
            // Orthogonal to every lower harmonic of the same parity: on the
            // sphere a degree-λ polynomial could otherwise hide Y_{λ-2}.
            let mut lower = lambda;
            while lower >= 2 {
                lower -= 2;
                let (cl, rl) = (monomials(lower), harmonics(lower));
                for a in rows {
                    for b in rl {
                        assert!(sphere_inner(a, &comps, b, &cl).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn addition_theorem_holds_at_every_degree() {
        // Σ_μ Y_λμ(a) Y_λμ(b) = (2λ+1)/(4π) P_λ(a·b).
        let a = [0.36, -0.48, 0.8];
        let norm = (0.3_f64 * 0.3 + 0.5 * 0.5 + 0.81).sqrt();
        let b = [0.3 / norm, 0.5 / norm, -0.9 / norm];
        let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut legendre = [1.0, cos, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for n in 1..LAMBDA_MAX {
            let nf = n as f64;
            legendre[n + 1] =
                ((2.0 * nf + 1.0) * cos * legendre[n] - nf * legendre[n - 1]) / (nf + 1.0);
        }
        let eval = |row: &[f64], comps: &[[usize; 3]], v: [f64; 3]| -> f64 {
            row.iter()
                .zip(comps)
                .map(|(c, p)| c * monomial(v, *p))
                .sum()
        };
        for (lambda, &p) in legendre.iter().enumerate() {
            let comps = monomials(lambda);
            let sum: f64 = harmonics(lambda)
                .iter()
                .map(|row| eval(row, &comps, a) * eval(row, &comps, b))
                .sum();
            let want = (2 * lambda + 1) as f64 / (4.0 * std::f64::consts::PI) * p;
            assert!((sum - want).abs() < 1e-13, "λ={lambda}: {sum} vs {want}");
        }
    }

    #[test]
    fn triple_integrals_obey_selection_rules_and_reduce_to_singles() {
        for l in 0..=L_MAX {
            for n in 0..=SHELL_L_MAX {
                let t = triple(l, 0, n);
                let s = single(l, n);
                let y00 = 1.0 / (4.0 * std::f64::consts::PI).sqrt();
                for m in 0..=2 * l {
                    for abc in 0..monomials(n).len() {
                        assert!((t.get(m, 0, abc) - y00 * s[m * t.ncart + abc]).abs() < 1e-14);
                    }
                }
                for lambda in 0..=LAMBDA_MAX {
                    let t = triple(l, lambda, n);
                    if (l + lambda + n) % 2 == 1 || lambda > l + n {
                        assert!(t.values.iter().all(|&v| v == 0.0));
                    }
                }
            }
        }
    }
}
