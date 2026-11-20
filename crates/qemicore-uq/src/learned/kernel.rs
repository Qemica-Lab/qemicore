//! Stationary kernels and their derivative blocks.
//!
//! # Conventions
//!
//! A kernel here is a **correlation**: a function `ρ(s)` of the squared
//! Euclidean distance `s = |x − x′|²` in descriptor space with `ρ(0) = 1`.
//! The signal variance multiplies it outside this module. One length scale
//! `ℓ` serves every feature; a length scale per feature is a model with as
//! many hyperparameters as features and is not offered without the validation
//! that would justify it.
//!
//! * squared exponential: `ρ = exp(−s / 2ℓ²)`;
//! * Matérn-5/2: `ρ = (1 + t + t²/3)·exp(−t)`, `t = √5·√s / ℓ`.
//!
//! # Derivative observations
//!
//! A derivative observation is the value of one linear functional of the
//! gradient, `u·∇f(x)`, `u` being a row of the caller's descriptor Jacobian.
//! With `Δ = x − x′`, `ρ′ = dρ/ds` and `ρ″ = d²ρ/ds²`:
//!
//! ```text
//! cov(f(x),     f(x′))     = ρ
//! cov(u·∇f(x),  f(x′))     =  2ρ′ (u·Δ)
//! cov(f(x),     w·∇f(x′))  = −2ρ′ (w·Δ)
//! cov(u·∇f(x),  w·∇f(x′))  = −4ρ″ (u·Δ)(w·Δ) − 2ρ′ (u·w)
//! ```
//!
//! which is the chain rule through `s`, whose only non-zero derivatives are
//! `∂s/∂x = 2Δ`, `∂s/∂x′ = −2Δ` and `∂²s/∂x∂x′ = −2·1`.
//!
//! # Why the radial derivatives are closed forms
//!
//! [`Kernel::radial`] is the correlation written once over the tensor core's
//! [`Real`], so a dual number differentiates it. The production derivatives
//! are nevertheless the closed forms of [`Kernel::jet`], and the dual-number
//! route is their test. For the Matérn kernel `dρ/ds` taken through `√s`
//! is a difference of terms of order `1/√s` and `d²ρ/ds²` of order `1/√s³`;
//! their exact cancellation leaves
//!
//! ```text
//! ρ′ = −(a²/6)(1 + t) e^(−t),      ρ″ = (a⁴/12) e^(−t),      a = √5/ℓ,
//! ```
//!
//! both finite at `s = 0`, while the floating-point cancellation does not
//! survive `s → 0`. Coincident and nearly coincident points are the diagonal
//! of a kernel matrix and its largest entries.

use qemicore_tensor::dual::Real;
use serde::{Deserialize, Serialize};

/// A stationary correlation function of the squared distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    /// `exp(−s / 2ℓ²)`: infinitely differentiable sample paths.
    SquaredExponential,
    /// Matérn with smoothness 5/2: twice differentiable sample paths, the
    /// least smooth kernel under which a gradient observation has a variance.
    Matern52,
}

/// A correlation and its first two derivatives with respect to the squared
/// distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet {
    /// `ρ(s)`.
    pub value: f64,
    /// `dρ/ds`.
    pub first: f64,
    /// `d²ρ/ds²`.
    pub second: f64,
}

impl Kernel {
    /// The name written in records and reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::SquaredExponential => "squared_exponential",
            Self::Matern52 => "matern_5_2",
        }
    }

    /// The correlation at squared distance `s`, generic over the scalar so a
    /// dual number carries its derivatives. The value channel is the
    /// definition; see the module documentation for why [`Kernel::jet`] and
    /// not this function supplies production derivatives.
    ///
    /// At `s` exactly zero the Matérn branch is its expansion
    /// `1 − a²s/6 + a⁴s²/24`, which has the kernel's value and first two
    /// derivatives there; the square root has none.
    #[must_use]
    pub fn radial<T: Real>(self, s: T, length_scale: f64) -> T {
        match self {
            Self::SquaredExponential => {
                (s * T::from_f64(-0.5 / (length_scale * length_scale))).exp()
            }
            Self::Matern52 => {
                let a2 = 5.0 / (length_scale * length_scale);
                if s.value() == 0.0 {
                    return T::from_f64(1.0) - s * T::from_f64(a2 / 6.0)
                        + s * s * T::from_f64(a2 * a2 / 24.0);
                }
                let t = (s * T::from_f64(a2)).sqrt();
                (T::from_f64(1.0) + t + t * t * T::from_f64(1.0 / 3.0)) * (-t).exp()
            }
        }
    }

    /// `ρ`, `dρ/ds` and `d²ρ/ds²` in closed form, finite for every `s ≥ 0`.
    #[must_use]
    pub fn jet(self, s: f64, length_scale: f64) -> Jet {
        let inverse = 1.0 / (length_scale * length_scale);
        match self {
            Self::SquaredExponential => {
                let value = (-0.5 * s * inverse).exp();
                Jet {
                    value,
                    first: -0.5 * inverse * value,
                    second: 0.25 * inverse * inverse * value,
                }
            }
            Self::Matern52 => {
                let a2 = 5.0 * inverse;
                let t = (a2 * s).sqrt();
                let decay = (-t).exp();
                Jet {
                    value: (1.0 + t + t * t / 3.0) * decay,
                    first: -(a2 / 6.0) * (1.0 + t) * decay,
                    second: (a2 * a2 / 12.0) * decay,
                }
            }
        }
    }

    /// The prior variance of `u·∇f` in units of the signal variance:
    /// `−2ρ′(0)·|u|²`.
    #[must_use]
    pub fn direction_variance(self, direction: &[f64], length_scale: f64) -> f64 {
        -2.0 * self.jet(0.0, length_scale).first * dot(direction, direction)
    }
}

/// `Σ aᵢbᵢ`, summed in index order.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The squared distance and the projections a derivative block needs:
/// `(s, u·Δ, w·Δ)` for `Δ = x − y`, with an absent direction projecting to
/// zero.
fn geometry(x: &[f64], y: &[f64], u: Option<&[f64]>, w: Option<&[f64]>) -> (f64, f64, f64) {
    let (mut s, mut along_u, mut along_w) = (0.0, 0.0, 0.0);
    for (index, (a, b)) in x.iter().zip(y).enumerate() {
        let delta = a - b;
        s += delta * delta;
        if let Some(u) = u {
            along_u += u[index] * delta;
        }
        if let Some(w) = w {
            along_w += w[index] * delta;
        }
    }
    (s, along_u, along_w)
}

/// One observation as the kernel sees it: a point, and for a derivative
/// observation the direction `u` of `u·∇f`.
#[derive(Debug, Clone, Copy)]
pub struct Site<'a> {
    /// The descriptor.
    pub point: &'a [f64],
    /// `None` for a value of `f`; the functional's direction otherwise.
    pub direction: Option<&'a [f64]>,
}

/// The correlation between two observations, value or derivative, in units of
/// the signal variance. See the module documentation for the four cases.
#[must_use]
pub fn covariance(kernel: Kernel, length_scale: f64, a: Site<'_>, b: Site<'_>) -> f64 {
    let (s, along_u, along_w) = geometry(a.point, b.point, a.direction, b.direction);
    let jet = kernel.jet(s, length_scale);
    match (a.direction, b.direction) {
        (None, None) => jet.value,
        (Some(_), None) => 2.0 * jet.first * along_u,
        (None, Some(_)) => -2.0 * jet.first * along_w,
        (Some(u), Some(w)) => -4.0 * jet.second * along_u * along_w - 2.0 * jet.first * dot(u, w),
    }
}

/// Add `scale·∇ₓ cov(f(x), b)` to `out`: the gradient, with respect to the
/// query point `x`, of its correlation with the observation `b`.
///
/// With `Δ = x − x_b`, the chain rule through `s` gives `2ρ′Δ` against a
/// value and `−4ρ″(w·Δ)Δ − 2ρ′w` against a derivative observation `w·∇f`.
/// Their projection on a direction `u` is the second argument's block of
/// [`covariance`] with `u` as the first site's direction, which is how they
/// are tested.
pub fn add_covariance_gradient(
    kernel: Kernel,
    length_scale: f64,
    x: &[f64],
    b: Site<'_>,
    scale: f64,
    out: &mut [f64],
) {
    let (s, _, along_w) = geometry(x, b.point, None, b.direction);
    let jet = kernel.jet(s, length_scale);
    match b.direction {
        None => {
            let factor = scale * 2.0 * jet.first;
            for ((slot, a), c) in out.iter_mut().zip(x).zip(b.point) {
                *slot += factor * (a - c);
            }
        }
        Some(w) => {
            let along = scale * -4.0 * jet.second * along_w;
            let across = scale * -2.0 * jet.first;
            for (((slot, a), c), w) in out.iter_mut().zip(x).zip(b.point).zip(w) {
                *slot += along * (a - c) + across * w;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::HyperDual;

    /// The query gradient projected on a direction is the derivative block of
    /// `covariance` with that direction on the query side.
    #[test]
    fn the_query_gradient_is_the_derivative_block() {
        let x = [0.3, -1.1, 0.8];
        let y = [-0.4, 0.2, 1.5];
        let w = [-0.3, 0.9, 0.4];
        for kernel in KERNELS {
            for direction in [None, Some(&w[..])] {
                let b = Site {
                    point: &y,
                    direction,
                };
                let mut gradient = [0.0; 3];
                add_covariance_gradient(kernel, 1.3, &x, b, 1.0, &mut gradient);
                for axis in 0..3 {
                    let mut unit = [0.0; 3];
                    unit[axis] = 1.0;
                    let block = covariance(
                        kernel,
                        1.3,
                        Site {
                            point: &x,
                            direction: Some(&unit),
                        },
                        b,
                    );
                    assert!((gradient[axis] - block).abs() < 1e-15, "{kernel:?}");
                }
            }
        }
    }

    const KERNELS: [Kernel; 2] = [Kernel::SquaredExponential, Kernel::Matern52];

    /// The closed-form radial derivatives are the dual-number derivatives of
    /// the generic definition, where the latter is accurate.
    #[test]
    fn the_closed_forms_are_the_automatic_derivatives() {
        for kernel in KERNELS {
            for length_scale in [0.3, 1.0, 4.0] {
                for s in [0.05, 0.4, 1.0, 7.5, 30.0] {
                    let dual = kernel.radial(HyperDual::directions(s, 1.0, 1.0), length_scale);
                    let jet = kernel.jet(s, length_scale);
                    let scale = 1.0 / (length_scale * length_scale);
                    assert!((dual.value.value - jet.value).abs() < 1e-14);
                    assert!((dual.value.derivative - jet.first).abs() < 1e-12 * scale);
                    assert!((dual.derivative.value - jet.first).abs() < 1e-12 * scale);
                    assert!(
                        (dual.derivative.derivative - jet.second).abs() < 1e-11 * scale * scale,
                        "{kernel:?} l={length_scale} s={s}: {} vs {}",
                        dual.derivative.derivative,
                        jet.second
                    );
                }
            }
        }
    }

    /// At a coincident point the closed form is the limit, and the generic
    /// definition's expansion branch carries the same value and derivatives.
    #[test]
    fn coincident_points_have_finite_derivatives() {
        for kernel in KERNELS {
            let length_scale = 0.7;
            let at_zero = kernel.jet(0.0, length_scale);
            let dual = kernel.radial(HyperDual::directions(0.0, 1.0, 1.0), length_scale);
            assert!((at_zero.value - 1.0).abs() < 1e-15);
            assert!((dual.value.derivative - at_zero.first).abs() < 1e-13);
            assert!((dual.derivative.derivative - at_zero.second).abs() < 1e-12);
            let near = kernel.jet(1e-14, length_scale);
            assert!((near.first - at_zero.first).abs() < 1e-6);
            assert!((near.second - at_zero.second).abs() < 1e-5);
        }
    }

    /// The reason the automatic route is the test and not the production
    /// path: for two nearly coincident points the Matérn second derivative
    /// taken through the square root has lost its digits.
    #[test]
    fn the_automatic_matern_second_derivative_fails_near_coincidence() {
        let (length_scale, s) = (1.0, 1e-12);
        let dual = Kernel::Matern52.radial(HyperDual::directions(s, 1.0, 1.0), length_scale);
        let exact = Kernel::Matern52.jet(s, length_scale).second;
        assert!((exact - 25.0 / 12.0).abs() < 1e-5);
        let relative = ((dual.derivative.derivative - exact) / exact).abs();
        assert!(
            relative > 1e-3,
            "the cancellation was expected to cost digits, relative error {relative:e}"
        );
    }

    /// Every derivative block against a central finite difference of the
    /// value kernel, in three dimensions and oblique directions.
    #[test]
    fn derivative_blocks_match_finite_differences() {
        let x = [0.3, -1.1, 0.8];
        let y = [-0.4, 0.2, 1.5];
        let u = [0.7, -0.2, 0.5];
        let w = [-0.3, 0.9, 0.4];
        let h = 1e-4;
        let shifted = |p: &[f64; 3], d: &[f64; 3], t: f64| {
            [p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]]
        };
        for kernel in KERNELS {
            let length_scale = 1.3;
            let value = |a: &[f64; 3], b: &[f64; 3]| {
                covariance(
                    kernel,
                    length_scale,
                    Site {
                        point: a,
                        direction: None,
                    },
                    Site {
                        point: b,
                        direction: None,
                    },
                )
            };
            let left =
                (value(&shifted(&x, &u, h), &y) - value(&shifted(&x, &u, -h), &y)) / (2.0 * h);
            let right =
                (value(&x, &shifted(&y, &w, h)) - value(&x, &shifted(&y, &w, -h))) / (2.0 * h);
            let mixed = (value(&shifted(&x, &u, h), &shifted(&y, &w, h))
                - value(&shifted(&x, &u, h), &shifted(&y, &w, -h))
                - value(&shifted(&x, &u, -h), &shifted(&y, &w, h))
                + value(&shifted(&x, &u, -h), &shifted(&y, &w, -h)))
                / (4.0 * h * h);
            let observed = |a: Option<&[f64]>, b: Option<&[f64]>| {
                covariance(
                    kernel,
                    length_scale,
                    Site {
                        point: &x,
                        direction: a,
                    },
                    Site {
                        point: &y,
                        direction: b,
                    },
                )
            };
            let got_left = observed(Some(&u), None);
            let got_right = observed(None, Some(&w));
            let got_mixed = observed(Some(&u), Some(&w));
            assert!((got_left - left).abs() < 1e-8, "{kernel:?} left");
            assert!((got_right - right).abs() < 1e-8, "{kernel:?} right");
            assert!((got_mixed - mixed).abs() < 1e-6, "{kernel:?} mixed");
        }
    }

    /// The derivative block at one point is the prior covariance of the
    /// gradient: symmetric, and `direction_variance` on its diagonal.
    #[test]
    fn the_coincident_derivative_block_is_the_gradient_prior() {
        let x = [0.2, 0.5];
        let u = [1.0, 2.0];
        let w = [-0.5, 0.25];
        for kernel in KERNELS {
            let length_scale = 0.9;
            let block = |a: &[f64], b: &[f64]| {
                covariance(
                    kernel,
                    length_scale,
                    Site {
                        point: &x,
                        direction: Some(a),
                    },
                    Site {
                        point: &x,
                        direction: Some(b),
                    },
                )
            };
            assert!((block(&u, &w) - block(&w, &u)).abs() < 1e-15);
            let variance = kernel.direction_variance(&u, length_scale);
            assert!((block(&u, &u) - variance).abs() < 1e-14);
            let expected = match kernel {
                Kernel::SquaredExponential => 5.0 / (length_scale * length_scale),
                Kernel::Matern52 => 5.0 * 5.0 / (3.0 * length_scale * length_scale),
            };
            assert!((variance - expected).abs() < 1e-13, "{kernel:?}");
        }
    }
}
