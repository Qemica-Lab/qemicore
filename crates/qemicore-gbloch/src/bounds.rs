//! Rigorous Gaussian envelopes of shells, and what the lattice sums cut on.
//!
//! Every function of a shell is `Σ_a w_a · x^i y^j z^k · Σ_n c_n e^{-α_n r²}`.
//! With `|x^i y^j z^k| ≤ r^l` and, for any `0 < δ < 1`,
//!
//! ```text
//! r^n e^{-α r²} = (r^n e^{-αδ r²}) e^{-α(1-δ) r²} ≤ (n / 2eαδ)^{n/2} e^{-α(1-δ) r²}
//! ```
//!
//! the magnitude of every function of the shell lies under a sum of s-type
//! Gaussians, its *envelope*. The overlap of two envelopes is a closed form
//! that decreases with distance, and it bounds `∫|μ||ν|`, hence `|⟨μ|ν⟩|`. The
//! same construction applied to `½∇²ν`, whose polynomial has degree `l + 2`,
//! bounds the kinetic integral. For `l = 0` the overlap envelope uses `δ = 0`
//! and is the function itself.

use std::f64::consts::{E, PI};

use crate::hermite::ShellData;

/// Share of each exponent spent on bounding the polynomial factor.
pub(crate) const DELTA: f64 = 0.2;

/// `sup_r r^n e^{-αδ r²}`.
fn sup_power(n: usize, alpha: f64) -> f64 {
    if n == 0 {
        1.0
    } else {
        let n = n as f64;
        (n / (2.0 * E * alpha * DELTA)).powf(0.5 * n)
    }
}

/// A sum of s-type Gaussians `Σ C e^{-a r²}` lying above a shell's functions.
#[derive(Debug, Clone)]
pub(crate) struct Envelope {
    terms: Vec<(f64, f64)>,
}

/// Largest absolute row sum of the Cartesian-to-function map: the factor by
/// which a function of the shell can exceed its radial part times `r^l`.
fn angular_weight(shell: &ShellData) -> f64 {
    (0..shell.size)
        .map(|ao| {
            (0..shell.ncart())
                .map(|cart| shell.to_ao[cart * shell.size + ao].abs())
                .sum::<f64>()
        })
        .fold(0.0_f64, f64::max)
}

impl Envelope {
    /// Above `|φ(r)|` for every function of the shell.
    pub(crate) fn value(shell: &ShellData) -> Self {
        let weight = angular_weight(shell);
        let terms = shell
            .prims
            .iter()
            .map(|&(alpha, c)| {
                if shell.l == 0 {
                    (c.abs() * weight, alpha)
                } else {
                    (
                        c.abs() * weight * sup_power(shell.l, alpha),
                        alpha * (1.0 - DELTA),
                    )
                }
            })
            .collect();
        Self { terms }
    }

    /// Above `|½∇²φ(r)|` for every function of the shell.
    ///
    /// `∇²(x^i y^j z^k e^{-αr²})` has three groups of terms, of degree `l − 2`,
    /// `l` and `l + 2`, with coefficients at most `l(l−1)`, `2α(2l+3)` and `4α²`.
    pub(crate) fn laplacian(shell: &ShellData) -> Self {
        let weight = angular_weight(shell);
        let l = shell.l;
        let terms = shell
            .prims
            .iter()
            .map(|&(alpha, c)| {
                let low = if l >= 2 {
                    (l * (l - 1)) as f64 * sup_power(l - 2, alpha)
                } else {
                    0.0
                };
                let middle = 2.0 * alpha * (2 * l + 3) as f64 * sup_power(l, alpha);
                let high = 4.0 * alpha * alpha * sup_power(l + 2, alpha);
                (
                    0.5 * c.abs() * weight * (low + middle + high),
                    alpha * (1.0 - DELTA),
                )
            })
            .collect();
        Self { terms }
    }

    /// Above every Cartesian component of `|∇φ(r)|` for every function of the
    /// shell.
    ///
    /// `∂_x (x^i y^j z^k e^{-αr²})` has a term of degree `l − 1` with a
    /// coefficient at most `l` and one of degree `l + 1` with coefficient `2α`.
    pub(crate) fn gradient(shell: &ShellData) -> Self {
        let weight = angular_weight(shell);
        let l = shell.l;
        let terms = shell
            .prims
            .iter()
            .map(|&(alpha, c)| {
                let low = if l >= 1 {
                    l as f64 * sup_power(l - 1, alpha)
                } else {
                    0.0
                };
                let high = 2.0 * alpha * sup_power(l + 1, alpha);
                (c.abs() * weight * (low + high), alpha * (1.0 - DELTA))
            })
            .collect();
        Self { terms }
    }

    /// The envelope itself at squared distance `r2` from its centre.
    pub(crate) fn at(&self, r2: f64) -> f64 {
        self.terms.iter().map(|&(c, a)| c * (-a * r2).exp()).sum()
    }

    /// Above `Σ_T self(|x − T|)` over every lattice point `T` farther than
    /// `radius` from `x`, wherever `x` is: the single-envelope form of
    /// [`Envelope::remainder`], by the same comparison of the sum with an
    /// integral over the cells it runs over.
    pub(crate) fn lattice_remainder(&self, radius: f64, half: f64, volume: f64) -> f64 {
        let r = radius.max(1e-6);
        let shell = ((r + half).powi(3) - (r - half).max(0.0).powi(3)) / 3.0;
        let stretch = (1.0 + half / r).powi(2);
        let mut acc = 0.0;
        for &(c, a) in &self.terms {
            let integral = stretch * (r / (2.0 * a) + 1.0 / (4.0 * a * a * r));
            acc += c * (-a * r * r).exp() * (shell + integral);
        }
        4.0 * PI / volume * acc
    }

    /// `∫ self(r − A) · other(r − B) dr` at squared separation `r2`.
    pub(crate) fn overlap(&self, other: &Self, r2: f64) -> f64 {
        let mut acc = 0.0;
        for &(ca, a) in &self.terms {
            for &(cb, b) in &other.terms {
                let p = a + b;
                acc += ca * cb * (PI / p).powf(1.5) * (-a * b / p * r2).exp();
            }
        }
        acc
    }

    /// Above `Σ_T self ⊗ other` over every lattice translation whose pair
    /// separation exceeds `radius`, for a lattice of cell volume `volume` and
    /// largest half body diagonal `half`.
    ///
    /// For a decreasing radial `f` and a point `x` beyond `R`, `f(|x|) ≤
    /// f(max(|y| − h, R))` at every `y` of the cell centred on `x`; the cells
    /// are disjoint and lie outside the ball of radius `R − h`, so the sum is
    /// at most `(4π/V) [f(R) ((R+h)³ − max(R−h,0)³)/3 + ∫_R^∞ f(u)(u+h)² du]`,
    /// the comparison `qemicore_pbc::ewald` uses for its own bound. For a
    /// Gaussian `e^{-μu²}` the integral is below `(1 + h/R)² e^{-μR²}
    /// (R/2μ + 1/(4μ²R))`, from `erfc(x) ≤ e^{-x²}/(x√π)`.
    pub(crate) fn remainder(&self, other: &Self, radius: f64, half: f64, volume: f64) -> f64 {
        let r = radius.max(1e-6);
        let shell = ((r + half).powi(3) - (r - half).max(0.0).powi(3)) / 3.0;
        let stretch = (1.0 + half / r).powi(2);
        let mut acc = 0.0;
        for &(ca, a) in &self.terms {
            for &(cb, b) in &other.terms {
                let p = a + b;
                let mu = a * b / p;
                let value = ca * cb * (PI / p).powf(1.5) * (-mu * r * r).exp();
                let integral = stretch * (r / (2.0 * mu) + 1.0 / (4.0 * mu * mu * r));
                acc += value * (shell + integral);
            }
        }
        4.0 * PI / volume * acc
    }

    /// `∫ self(r) dr`: above the integrated magnitude of every function.
    pub(crate) fn mass(&self) -> f64 {
        self.terms
            .iter()
            .map(|&(c, a)| c * (PI / a).powf(1.5))
            .sum()
    }

    /// The most diffuse exponent of the envelope.
    pub(crate) fn min_exponent(&self) -> f64 {
        self.terms.iter().fold(f64::INFINITY, |m, t| m.min(t.1))
    }
}

/// The distance beyond which the decreasing function `f` of the squared
/// distance stays below `target`.
pub(crate) fn reach(f: impl Fn(f64) -> f64, target: f64) -> f64 {
    if f(0.0) < target {
        return 0.0;
    }
    let mut high = 1.0;
    while f(high * high) >= target && high < 1e6 {
        high *= 2.0;
    }
    let mut low = 0.0;
    for _ in 0..48 {
        let mid = 0.5 * (low + high);
        if f(mid * mid) >= target {
            low = mid;
        } else {
            high = mid;
        }
    }
    high
}

/// Distance from `point` to the segment between `a` and `b`.
pub(crate) fn segment_distance(point: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [point[0] - a[0], point[1] - a[1], point[2] - a[2]];
    let length2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let along = if length2 > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = [0, 1, 2].map(|c| ap[c] - along * ab[c]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}
