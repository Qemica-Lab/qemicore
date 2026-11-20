//! Gaussian-weighted Cartesian sphere moments, through total degree four.
//!
//! Original Cartesian differentiation of the sphere exponential integral.
//! Used by the explicit native analytic-angular ECP radial driver.
//! Mathematical references: <https://dlmf.nist.gov/10.47>,
//! <https://dlmf.nist.gov/10.49>, <https://dlmf.nist.gov/10.53>.
//! No reference text, table, software or external implementation is imported.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    basis::SampleScalar,
    dual::{Certificate, Real},
};

/// Derivative orders the small-argument factors of [`series`] are certified
/// to. The measure at order `k` is the error of the `k`-th derivative in `s`
/// against the Poisson integral for the factor `k` places up, relative to it.
/// The sixty-four updates are a fixed count, so no derivative channel is cut
/// short, and every term is positive. When the figure was set the largest
/// error seen was 2.8e-15 at both orders; the tests hold the certified
/// 1.5e-14, not that observation. The ceiling is the order the tests reach,
/// not a measured failure above it.
const SERIES_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::relativistic::semilocal::analytic_angular::series",
    &[1.5e-14, 1.5e-14],
);

/// Derivative orders the large-argument factors of [`scaled_spherical`] are
/// certified to. The measure at order `k` is the absolute error of the `k`-th
/// derivative in `z`, in units of `k!/(2 z^{k+1})`, the size of its leading
/// term. The upward recurrence subtracts, and each order of differentiation
/// repeats the subtraction: when the figures were set the largest error seen
/// was 1.2e-14 at first order and 4.3e-14 at second, and the tests hold the
/// certified 6e-14 and 2e-13, not those observations. The ceiling is the
/// order the tests reach.
const SCALED_SPHERICAL_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::relativistic::semilocal::analytic_angular::scaled_spherical",
    &[6e-14, 2e-13],
);

/// Integral of Omega^powers exp(-alpha |offset + radius Omega|^2) over S^2.
/// Fixed stack storage includes unused zero slots outside total degree four.
#[derive(Debug)]
pub(super) struct Moments<R> {
    values: [R; 125],
}

impl<R: Copy> Moments<R> {
    pub(super) fn moment(&self, powers: [usize; 3]) -> Result<R> {
        if powers.iter().any(|&p| p > 4) || powers.iter().sum::<usize>() > 4 {
            return Err(invalid("Cartesian moment degree must be at most four"));
        }
        Ok(self.values[index(powers)])
    }
}

fn index([x, y, z]: [usize; 3]) -> usize {
    x * 25 + y * 5 + z
}

/// All 35 supported moments, in fixed arithmetic order, with geometry duals.
/// Radius/offset are in Bohr and alpha in inverse Bohr squared. The measure is
/// solid angle only: no radial Jacobian or powers of radius are included.
/// No heap allocation, radial quadrature, AO normalization or ECP data is used.
/// Finite inputs whose intermediate geometry arithmetic overflows are refused.
/// So is a scalar nested deeper than the two factor kernels are certified to,
/// before the geometry decides which of them would have been used.
pub(super) fn gaussian_moments<R: Real + SampleScalar>(
    ctx: &Ctx,
    alpha: f64,
    radius: f64,
    offset: [R; 3],
) -> Result<Moments<R>> {
    SERIES_CERTIFICATE.admit::<R>()?;
    SCALED_SPHERICAL_CERTIFICATE.admit::<R>()?;
    ctx.check_cancelled()?;
    if !alpha.is_finite()
        || alpha <= 0.
        || !radius.is_finite()
        || radius < 0.
        || offset.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "require positive finite exponent, nonnegative finite radius and finite offset channels",
        ));
    }
    let a = R::from_f64(alpha);
    let r = R::from_f64(radius);
    let d2 = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
    let w = offset.map(|d| -R::from_f64(2.) * a * r * d);
    let s = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if !d2.is_finite() || !s.is_finite() || !(a * r * r).is_finite() {
        return Err(numeric("nonfinite Gaussian geometry arithmetic"));
    }
    let form = if s.value() <= 64. {
        Form {
            vector: w,
            factors: series(s),
            pair_scale: R::ONE,
            envelope: (-a * (r * r + d2)).exp(),
        }
    } else {
        let z = s.sqrt();
        let d = d2.sqrt();
        Form {
            vector: offset.map(|v| -v / d),
            factors: scaled_spherical(z),
            pair_scale: R::ONE / z,
            // Combine exp(z) with the Gaussian before evaluation.
            envelope: (-a * (r - d) * (r - d)).exp(),
        }
    };
    let mut values = [R::ZERO; 125];
    for x in 0..=4 {
        ctx.check_cancelled()?;
        for y in 0..=4 - x {
            for z in 0..=4 - x - y {
                let rank = x + y + z;
                let mut axes = [0; 4];
                axes[x..x + y].fill(1);
                axes[x + y..rank].fill(2);
                let value = R::from_f64(4. * std::f64::consts::PI)
                    * form.envelope
                    * partitions(&axes[..rank], &form, rank, 0);
                if !value.is_finite() {
                    return Err(numeric("nonfinite Gaussian sphere moment or derivative"));
                }
                values[index([x, y, z])] = value;
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(Moments { values })
}

struct Form<R> {
    vector: [R; 3],
    factors: [R; 5],
    pair_scale: R,
    envelope: R,
}

/// Moments in angular coordinates eta, with Omega=eta+origin and AO position
/// ao_offset+radius*eta. The large-z origin follows the Gaussian angular peak.
pub(super) struct ProjectionMoments<R> {
    pub(super) moments: Moments<R>,
    pub(super) origin: [R; 3],
    pub(super) ao_offset: [R; 3],
}

pub(super) fn projection_moments<R: Real + SampleScalar>(
    ctx: &Ctx,
    alpha: f64,
    radius: f64,
    offset: [R; 3],
) -> Result<ProjectionMoments<R>> {
    // Reuse the independently validated raw kernel's complete input and geometry
    // checks. This path intentionally retains the bounded extra work.
    let raw = gaussian_moments(ctx, alpha, radius, offset)?;
    let a = R::from_f64(alpha);
    let r = R::from_f64(radius);
    let w = offset.map(|v| R::from_f64(2.) * a * r * v);
    let s = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if s.value() <= 64. {
        return Ok(ProjectionMoments {
            moments: raw,
            origin: [R::ZERO; 3],
            ao_offset: offset,
        });
    }
    let z = s.sqrt();
    let distance = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
    let n = offset.map(|v| v / distance);
    let delta = distance - r;
    let scale = R::from_f64(2. * std::f64::consts::PI) * (-a * delta * delta).exp();
    let tail = (-R::from_f64(2.) * z).exp();
    // K_j = integral_0^2 u^j exp(-z*u) du. Upward integration by parts
    // is well conditioned here (z>8, j<=4), including the finite endpoint.
    let mut k = [R::ZERO; 5];
    k[0] = (R::ONE - tail) / z;
    for j in 1..=4 {
        let order = u32::try_from(j).expect("degree at most four");
        k[j] = (R::from_f64(f64::from(order)) * k[j - 1]
            - R::from_f64(f64::from(1_u32 << order)) * tail)
            / z;
    }
    let transverse: [[R; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                // Do not subtract n_i^2 from one near a Cartesian axis.
                n[(i + 1) % 3] * n[(i + 1) % 3] + n[(i + 2) % 3] * n[(i + 2) % 3]
            } else {
                -n[i] * n[j]
            }
        })
    });
    let mut factors = [[R::ZERO; 3]; 5];
    for rank in 0..=4 {
        factors[rank][0] = k[rank];
        if rank >= 2 {
            factors[rank][1] = k[rank - 1] - R::from_f64(0.5) * k[rank];
        }
    }
    factors[4][2] = R::from_f64(0.5) * (k[2] - k[3]) + R::from_f64(0.125) * k[4];
    let mut values = [R::ZERO; 125];
    for x in 0..=4 {
        ctx.check_cancelled()?;
        for y in 0..=4 - x {
            for z in 0..=4 - x - y {
                let rank = x + y + z;
                let mut axes = [0; 4];
                axes[x..x + y].fill(1);
                axes[x + y..rank].fill(2);
                let value =
                    scale * shifted_partitions(&axes[..rank], n, &transverse, &factors[rank], 0);
                if !value.is_finite() {
                    return Err(numeric("nonfinite shifted sphere moment or derivative"));
                }
                values[index([x, y, z])] = value;
            }
        }
    }
    let ao_offset = n.map(|v| delta * v);
    if ao_offset.iter().any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite shifted AO origin or derivative"));
    }
    ctx.check_cancelled()?;
    Ok(ProjectionMoments {
        moments: Moments { values },
        origin: n.map(|v| -v),
        ao_offset,
    })
}

// Longitudinal singletons and transverse circle-average pairs. All pairings
// enter, including unequal Cartesian indices: the transverse tensor is not I.
fn shifted_partitions<R: Real>(
    axes: &[usize],
    n: [R; 3],
    transverse: &[[R; 3]; 3],
    factors: &[R; 3],
    pairs: usize,
) -> R {
    let Some((&first, rest)) = axes.split_first() else {
        return factors[pairs];
    };
    let mut value = n[first] * shifted_partitions(rest, n, transverse, factors, pairs);
    for (j, &axis) in rest.iter().enumerate() {
        let mut remaining = [0; 4];
        remaining[..j].copy_from_slice(&rest[..j]);
        remaining[j..rest.len() - 1].copy_from_slice(&rest[j + 1..]);
        value += transverse[first][axis]
            * shifted_partitions(
                &remaining[..rest.len() - 1],
                n,
                transverse,
                factors,
                pairs + 1,
            );
    }
    value
}

// Sum singleton/pair partitions of Cartesian derivative indices. Equal-index
// pairs supply Kronecker deltas; each distinct pairing is counted exactly once.
fn partitions<R: Real>(axes: &[usize], form: &Form<R>, rank: usize, pairs: usize) -> R {
    let Some((&first, rest)) = axes.split_first() else {
        return form.factors[rank - pairs]
            * form
                .pair_scale
                .powi(i32::try_from(pairs).expect("at most two pairs"));
    };
    let mut value = form.vector[first] * partitions(rest, form, rank, pairs);
    for (j, &axis) in rest.iter().enumerate() {
        if axis == first {
            let mut remaining = [0; 4];
            remaining[..j].copy_from_slice(&rest[..j]);
            remaining[j..rest.len() - 1].copy_from_slice(&rest[j + 1..]);
            value += partitions(&remaining[..rest.len() - 1], form, rank, pairs + 1);
        }
    }
    value
}

// 2^n d^n/ds^n [sinh(sqrt(s))/sqrt(s)]. Positive series avoids subtraction
// and division by zero. The fixed 64 updates cover sqrt(s)<=8 for n<=4.
fn series<R: Real>(s: R) -> [R; 5] {
    let mut base = 1.;
    std::array::from_fn(|n| {
        let n = u32::try_from(n).expect("five orders");
        if n > 0 {
            base /= f64::from(2 * n + 1);
        }
        let mut term = R::from_f64(base);
        let mut total = term;
        for j in 1..=64 {
            term *= s / R::from_f64(f64::from(2 * j * (2 * j + 2 * n + 1)));
            total += term;
        }
        total
    })
}

// exp(-z) i_n(z), only on z>8. Low-order upward recurrence is used away
// from the small-argument cancellation region; no growing exponential appears.
fn scaled_spherical<R: Real>(z: R) -> [R; 5] {
    let inv = R::ONE / z;
    let tail = (-R::from_f64(2.) * z).exp();
    let mut values = [R::ZERO; 5];
    values[0] = R::from_f64(0.5) * inv * (R::ONE - tail);
    values[1] = R::from_f64(0.5) * inv * (R::ONE - inv + (R::ONE + inv) * tail);
    for n in 1..4 {
        values[n + 1] = values[n - 1]
            - R::from_f64(f64::from(u32::try_from(2 * n + 1).expect("low order")))
                * inv
                * values[n];
    }
    values
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp.angular_moments".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "Gaussian sphere moments".into(),
        message: message.into(),
    }
}

#[cfg(test)]
#[path = "analytic_angular/tests.rs"]
mod tests;
