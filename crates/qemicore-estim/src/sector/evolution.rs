//! `exp(−i t H)` on a sector vector by a Chebyshev expansion, with the
//! truncation bounded.
//!
//! With the spectrum of `H` inside `[c − R, c + R]` and `x = (H − c)/R`,
//!
//! ```text
//! exp(−i t H) = e^{−i c t} Σ_{k ≥ 0} (2 − δ_k0) (−i)^k J_k(R t) T_k(x),
//! ```
//!
//! the expansion of Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967 (1984).
//! `T_k(x) ψ` follows from the recurrence `T_{k+1} = 2x T_k − T_{k−1}`, one
//! product with the Hamiltonian per term (two for a complex vector, since
//! the Hamiltonian is real and is applied to the real and the imaginary
//! part), and the Bessel coefficients fall off faster than exponentially
//! once `k` passes `R |t|`.
//!
//! # The error statement
//!
//! `‖T_k(x)‖ ≤ 1` when the spectrum lies in the interval, so stopping
//! after term `K` leaves at most `Σ_{k > K} 2 |J_k(R t)|` in the Euclidean
//! norm of a unit state. `K` is the smallest for which that tail, summed
//! from the computed coefficients up to an index beyond which the bound
//! `|J_k(z)| ≤ (|z|/2)^k / k!` makes the rest negligible, is within the
//! tolerance asked for. The bound is on the truncation in exact arithmetic
//! and rests on the interval: [`spectral_enclosure`] is a proof, not an
//! estimate, that the spectrum is inside it. Rounding is not bounded; each
//! term adds a few units in the last place of the amplitudes, and the
//! change of the norm, which a unitary leaves at zero, is returned as the
//! measure of what the whole evolution lost.
//!
//! # The interval
//!
//! With `E_pq` the spin-summed excitation, `k_pq = h_pq − ½ Σ_r (pr|rq)`
//! and the two-electron integrals as a symmetric matrix over pairs
//! `p ≤ q`, diagonalised as `(pq|rs) = Σ_L λ_L v^L_pq v^L_rs`,
//!
//! ```text
//! H = Σ_pq k_pq E_pq + ½ Σ_L λ_L O_L²,      O_L = Σ_pq v^L_pq E_pq.
//! ```
//!
//! A one-body operator with a symmetric matrix has, in the sector, the
//! eigenvalues `Σ_occupied μ_i` over every choice of `N_α` and `N_β` of its
//! orbital eigenvalues `μ`, so its extremes are the sums of the lowest and
//! of the highest. That gives the range of the first term and of every
//! `O_L`, the range of `O_L²` from it, and by Weyl's inequality the sum of
//! the ranges holds the spectrum of the sum. The interval is usually a few
//! times wider than the spectrum; the width costs terms, not accuracy.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use rayon::prelude::*;

use super::{GRAIN, Hamiltonian, dot, invalid};

/// The truncation tolerance a caller with no better figure should ask for.
pub const DEFAULT_TOLERANCE: f64 = 1e-12;

/// Largest number of Chebyshev terms one evolution may take.
pub const MAX_TERMS: usize = 1 << 22;

/// What one [`super::Simulator::evolve`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evolution {
    /// The time evolved over, in the inverse of the Hamiltonian's unit.
    pub time: f64,
    /// The last Chebyshev index kept, `K`: the expansion has `K + 1` terms.
    pub terms: usize,
    /// Products of the Hamiltonian with a real vector that were made.
    pub products: usize,
    /// The interval the spectrum of the active Hamiltonian was enclosed in.
    pub lower: f64,
    /// See [`Self::lower`].
    pub upper: f64,
    /// The bound on the truncation error in the Euclidean norm, for a unit
    /// state and in exact arithmetic: at most the tolerance asked for.
    pub truncation_bound: f64,
    /// `‖ψ_out‖² − ‖ψ_in‖²`: zero for a unitary, and so the rounding and
    /// truncation the evolution accumulated in the norm.
    pub norm_drift: f64,
}

/// The lowest and the highest sum of `alpha` and of `beta` of the values,
/// which are ascending.
fn extremes(values: &[f64], sector: Sector) -> (f64, f64) {
    let n = values.len();
    let low = |k: usize| values[..k].iter().sum::<f64>();
    let high = |k: usize| values[n - k..].iter().sum::<f64>();
    (
        low(sector.alpha) + low(sector.beta),
        high(sector.alpha) + high(sector.beta),
    )
}

/// An interval `[lower, upper]` that holds every eigenvalue of the active
/// Hamiltonian `h` (core energy excluded) in `sector`
/// (module docs); padded by `1e-9` of its scale against the
/// rounding of the diagonalisations it is built from.
///
/// # Errors
/// [`QError::InvalidInput`] for a sector the orbitals cannot hold or
/// integrals of the wrong shape; [`QError::Numeric`] from the symmetric
/// eigensolver; cancellation.
pub fn spectral_enclosure(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Result<(f64, f64)> {
    let m = h.one_body.rows();
    if h.one_body.cols() != m || h.two_body.len() != m.pow(4) || sector.alpha > m || sector.beta > m
    {
        return Err(invalid(
            "hamiltonian",
            "the integrals and the sector do not describe one space".into(),
        ));
    }
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
    // The one-body term.
    let mut k = Matrix::square(m);
    for p in 0..m {
        for q in 0..=p {
            let entry = |p: usize, q: usize| {
                let mut value = h.one_body.get(p, q);
                for r in 0..m {
                    value -= 0.5 * g(p, r, r, q);
                }
                value
            };
            let value = 0.5 * (entry(p, q) + entry(q, p));
            k.set(p, q, value);
            k.set(q, p, value);
        }
    }
    let (mut lower, mut upper) = extremes(&linalg::eigvalsh(ctx, &k)?, sector);
    // The two-body term over pairs p ≤ q.
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|p| (p..m).map(move |q| (p, q))).collect();
    let count = pairs.len();
    let mut matrix = Matrix::square(count);
    for (a, &(p, q)) in pairs.iter().enumerate() {
        for (b, &(r, s)) in pairs.iter().enumerate().take(a + 1) {
            let value = 0.5 * (g(p, q, r, s) + g(r, s, p, q));
            matrix.set(a, b, value);
            matrix.set(b, a, value);
        }
    }
    let (weights, vectors) = linalg::eigh(ctx, &matrix)?;
    let mut factor = Matrix::square(m);
    for (index, &weight) in weights.iter().enumerate() {
        ctx.check_cancelled()?;
        if weight == 0.0 {
            continue;
        }
        for (a, &(p, q)) in pairs.iter().enumerate() {
            let value = vectors.get(a, index);
            factor.set(p, q, value);
            factor.set(q, p, value);
        }
        let (low, high) = extremes(&linalg::eigvalsh(ctx, &factor)?, sector);
        let largest = (low * low).max(high * high);
        let smallest = if low <= 0.0 && high >= 0.0 {
            0.0
        } else {
            (low * low).min(high * high)
        };
        if weight > 0.0 {
            lower += 0.5 * weight * smallest;
            upper += 0.5 * weight * largest;
        } else {
            lower += 0.5 * weight * largest;
            upper += 0.5 * weight * smallest;
        }
    }
    let pad = 1e-9 * (1.0 + lower.abs().max(upper.abs()));
    let (lower, upper) = (lower - pad, upper + pad);
    if lower.is_finite() && upper.is_finite() {
        Ok((lower, upper))
    } else {
        Err(QError::Numeric {
            operation: "sector::spectral_enclosure".into(),
            message: "the enclosure is not finite".into(),
        })
    }
}

/// The magnitude at which the downward recurrence is rescaled.
const BIG: f64 = 1e250;

/// `J_0(z) … J_top(z)` for `z ≥ 0`, by Miller's downward recurrence
/// normalised with `J_0 + 2 Σ_{k ≥ 1} J_{2k} = 1`.
fn bessel(z: f64, top: usize) -> Vec<f64> {
    let mut values = vec![0.0; top + 1];
    if z == 0.0 {
        values[0] = 1.0;
        return values;
    }
    // Start far enough above both the order wanted and the argument that
    // the arbitrary start has decayed to rounding by `top`.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "z is nonnegative and bounded by the term ceiling before this is called"
    )]
    let reach = top.max(z.ceil() as usize);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a square root of a count"
    )]
    let margin = 32 + (64.0 * (reach + 1) as f64).sqrt() as usize;
    let start = (reach + margin).next_multiple_of(2);
    let (mut above, mut here) = (0.0_f64, 1e-250_f64);
    // `sum` accumulates J_0 + 2 Σ J_even in the running scale.
    let mut sum = 0.0;
    for k in (1..=start).rev() {
        // `here` is j_k, `above` is j_{k+1}.
        if k <= top {
            values[k] = here;
        }
        if k % 2 == 0 {
            sum += 2.0 * here;
        }
        let below = 2.0 * k as f64 / z * here - above;
        above = here;
        here = below;
        if here.abs() > BIG {
            let scale = 1.0 / BIG;
            above *= scale;
            here *= scale;
            sum *= scale;
            for value in values.iter_mut().skip(k) {
                *value *= scale;
            }
        }
    }
    values[0] = here;
    sum += here;
    let scale = 1.0 / sum;
    for value in &mut values {
        *value *= scale;
    }
    values
}

/// The Chebyshev coefficients `J_0 … J_K` of an evolution with `z = R|t|`
/// to `tolerance`, and the bound on what was left out.
fn coefficients(z: f64, tolerance: f64) -> Result<(Vec<f64>, f64)> {
    // The index beyond which (z/2)^k / k! has a ratio below one half and a
    // tail a thousandth of the tolerance: nothing above it is looked at.
    let floor = 1e-3 * tolerance;
    let half = (0.5 * z).ln();
    let mut log_term = 0.0_f64;
    let mut top = 0_usize;
    let rest = loop {
        top += 1;
        log_term += half - (top as f64).ln();
        // Σ_{k ≥ top} 2 (z/2)^k/k! ≤ 4 (z/2)^top / top! once top > z.
        let tail = 4.0 * log_term.exp();
        if top as f64 > z && tail <= floor {
            break tail;
        }
        if top > MAX_TERMS {
            return Err(QError::Unsupported {
                what: format!(
                    "an evolution whose Chebyshev expansion needs more than {MAX_TERMS} terms \
                     (R·|t| = {z:e})"
                ),
                hint: Some("evolve over a shorter time".into()),
            });
        }
    };
    // J_top … are covered by `rest`; choose K below it from the values.
    let mut values = bessel(z, top - 1);
    let mut bound = rest;
    let mut keep = values.len();
    while keep > 1 && bound + 2.0 * values[keep - 1].abs() <= tolerance {
        bound += 2.0 * values[keep - 1].abs();
        keep -= 1;
    }
    values.truncate(keep);
    Ok((values, bound))
}

/// `target ← scale·(product − centre·current) − target·keep`, elementwise.
fn step(target: &mut [f64], product: &[f64], current: &[f64], scale: f64, centre: f64, keep: f64) {
    target
        .par_iter_mut()
        .zip(product.par_iter().zip(current.par_iter()))
        .with_min_len(GRAIN)
        .for_each(|(t, (&p, &c))| *t = scale * (p - centre * c) - keep * *t);
}

/// `acc ← acc + weight·source`, elementwise.
fn add(acc: &mut [f64], source: &[f64], weight: f64) {
    acc.par_iter_mut()
        .zip(source.par_iter())
        .with_min_len(GRAIN)
        .for_each(|(a, &s)| *a += weight * s);
}

/// `(re, im) ← exp(−i·time·(H + E_core)) (re, im)`.
pub(super) fn evolve(
    ctx: &Ctx,
    h: &Hamiltonian,
    re: &mut Vec<f64>,
    im: &mut Vec<f64>,
    time: f64,
    tolerance: f64,
) -> Result<Evolution> {
    ctx.check_cancelled()?;
    if !time.is_finite() {
        return Err(invalid("time", format!("{time} is not finite")));
    }
    if !(1e-14..=1.0).contains(&tolerance) {
        return Err(invalid(
            "tolerance",
            format!("{tolerance} is not between 1e-14 and 1"),
        ));
    }
    let (lower, upper) = h.bounds();
    let centre = 0.5 * (lower + upper);
    let radius = 0.5 * (upper - lower);
    let z = radius * time.abs();
    let (bessel, truncation_bound) = coefficients(z, tolerance)?;
    let terms = bessel.len() - 1;
    let d = re.len();
    let before = dot(re, re) + dot(im, im);
    let complex = im.iter().any(|&v| v != 0.0);
    let direction = if time < 0.0 { -1.0 } else { 1.0 };

    // φ_0 = ψ; the accumulator starts at J_0 φ_0.
    let mut acc_re: Vec<f64> = re.iter().map(|&v| bessel[0] * v).collect();
    let mut acc_im: Vec<f64> = im.iter().map(|&v| bessel[0] * v).collect();
    let mut cur_re = std::mem::take(re);
    let mut cur_im = std::mem::take(im);
    let mut prev_re = vec![0.0; d];
    let mut prev_im = vec![0.0; if complex { d } else { 0 }];
    let mut scratch = vec![0.0; d];
    let mut products = 0;
    for (k, &coefficient) in bessel.iter().enumerate().skip(1) {
        ctx.check_cancelled()?;
        // φ_k = x φ_0 for k = 1, 2x φ_{k−1} − φ_{k−2} after: into `prev`.
        let (scale, keep) = if k == 1 {
            (1.0 / radius, 0.0)
        } else {
            (2.0 / radius, 1.0)
        };
        h.tables().apply(ctx, &cur_re, &mut scratch)?;
        step(&mut prev_re, &scratch, &cur_re, scale, centre, keep);
        products += 1;
        if complex {
            h.tables().apply(ctx, &cur_im, &mut scratch)?;
            step(&mut prev_im, &scratch, &cur_im, scale, centre, keep);
            products += 1;
        }
        std::mem::swap(&mut prev_re, &mut cur_re);
        if complex {
            std::mem::swap(&mut prev_im, &mut cur_im);
        }
        // 2 J_k (−i·direction)^k φ_k.
        let weight = 2.0 * coefficient;
        match k % 4 {
            0 => {
                add(&mut acc_re, &cur_re, weight);
                if complex {
                    add(&mut acc_im, &cur_im, weight);
                }
            }
            1 => {
                add(&mut acc_im, &cur_re, -direction * weight);
                if complex {
                    add(&mut acc_re, &cur_im, direction * weight);
                }
            }
            2 => {
                add(&mut acc_re, &cur_re, -weight);
                if complex {
                    add(&mut acc_im, &cur_im, -weight);
                }
            }
            _ => {
                add(&mut acc_im, &cur_re, direction * weight);
                if complex {
                    add(&mut acc_re, &cur_im, -direction * weight);
                }
            }
        }
    }
    drop((cur_re, cur_im, prev_re, prev_im, scratch));
    // The phase of the centre and of the core energy.
    let (s, c) = ((centre + h.core_energy()) * time).sin_cos();
    acc_re
        .par_iter_mut()
        .zip(acc_im.par_iter_mut())
        .with_min_len(GRAIN)
        .for_each(|(x, y)| (*x, *y) = (*x * c + *y * s, *y * c - *x * s));
    let after = dot(&acc_re, &acc_re) + dot(&acc_im, &acc_im);
    *re = acc_re;
    *im = acc_im;
    if !after.is_finite() {
        return Err(QError::Numeric {
            operation: "sector::evolve".into(),
            message: "the evolved state is not finite".into(),
        });
    }
    Ok(Evolution {
        time,
        terms,
        products,
        lower,
        upper,
        truncation_bound,
        norm_drift: after - before,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the Bessel functions from Abramowitz and Stegun, Table
    /// 9.1 and 9.2 (ten decimals), and the sum rule the recurrence is
    /// normalised with at an argument where hundreds of orders matter.
    #[test]
    fn bessel_functions_match_tabulated_values() {
        let one = bessel(1.0, 6);
        for (k, expected) in [
            (0, 0.765_197_686_6),
            (1, 0.440_050_585_7),
            (2, 0.114_903_484_9),
        ] {
            assert!((one[k] - expected).abs() < 1e-10, "J_{k}(1) = {}", one[k]);
        }
        let ten = bessel(10.0, 12);
        for (k, expected) in [
            (0, -0.245_935_764_5),
            (1, 0.043_472_746_2),
            (5, -0.234_061_528_2),
        ] {
            assert!((ten[k] - expected).abs() < 1e-10, "J_{k}(10) = {}", ten[k]);
        }
        // Σ_k J_k² (2 − δ_k0) = 1 and the generating function at θ = 0.
        for (z, top) in [(0.3, 400), (7.5, 407), (240.0, 640), (3100.0, 3500)] {
            let values = bessel(z, top);
            let squares: f64 =
                values[0] * values[0] + 2.0 * values[1..].iter().map(|v| v * v).sum::<f64>();
            assert!((squares - 1.0).abs() < 1e-12, "{z}: {squares}");
            // cos z = J_0 − 2 J_2 + 2 J_4 − …
            let mut cosine = values[0];
            for (k, value) in values.iter().enumerate().skip(2).step_by(2) {
                cosine += if (k / 2) % 2 == 0 { 2.0 } else { -2.0 } * value;
            }
            assert!((cosine - z.cos()).abs() < 1e-12, "{z}: {cosine}");
        }
    }

    /// The scalar expansion: the kept terms reproduce `e^{−izx}` on
    /// `[−1, 1]` within the stated bound.
    #[test]
    fn the_truncated_series_is_within_its_bound() {
        for (z, tolerance) in [(0.0, 1e-12), (0.8, 1e-12), (25.0, 1e-9), (400.0, 1e-13)] {
            let (values, bound) = coefficients(z, tolerance).unwrap();
            assert!(bound <= tolerance);
            for x in [-1.0_f64, -0.37, 0.0, 0.5, 0.999, 1.0] {
                let theta = x.acos();
                let (mut re, mut im) = (values[0], 0.0);
                for (k, value) in values.iter().enumerate().skip(1) {
                    let t = 2.0 * value * (k as f64 * theta).cos();
                    match k % 4 {
                        0 => re += t,
                        1 => im -= t,
                        2 => re -= t,
                        _ => im += t,
                    }
                }
                let error = (re - (z * x).cos()).hypot(im + (z * x).sin());
                assert!(
                    error <= bound + 1e-13,
                    "z = {z}, x = {x}: {error:e} > {bound:e}"
                );
            }
        }
        assert!(coefficients(1e300, 1e-12).is_err());
    }
}
