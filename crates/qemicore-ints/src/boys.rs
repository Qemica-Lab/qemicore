//! The Boys function `F_n(x) = ∫₀¹ t^{2n} exp(-x t²) dt`.
//!
//! Every Coulomb-type Gaussian integral reduces to this, so its accuracy sets
//! the accuracy floor of the whole engine.
//!
//! # Why not the obvious series
//!
//! The textbook expansion `F₀(x) = Σ (-x)^k / (k! (2k+1))` alternates in sign
//! and loses catastrophic precision by `x ≈ 10` — the terms grow before they
//! decay, so the result is a small difference of large numbers. Using it would
//! produce integrals that are accurate for close-together atoms and quietly
//! wrong for separated ones, which is the worst possible failure shape.
//!
//! This uses the all-positive form instead:
//!
//! ```text
//! F_n(x) = e^{-x} Σ_{i≥0} (2n-1)!! (2x)^i / (2n+2i+1)!!
//! ```
//!
//! Every term is positive, so there is no cancellation at any `x`. For large `x`
//! the integrand is dominated by `t ≈ 0` and the closed form
//! `F₀(x) → ½√(π/x)` is exact to machine precision.

use qemicore_tensor::dual::{Certificate, Real};

/// Derivative orders the tabulated ladder is certified to: `nmax` up to
/// `TABLE_NMAX`, which is every ladder the engine's angular-momentum ceiling
/// can ask for.
///
/// The measure at order `k` is the error of `d^k F_n/dx^k` against
/// `(−1)^k F_{n+k}(x)`, relative to it up to the switchover at `x = 30`; above
/// that the bound is [`ASYMPTOTIC_TAIL`], absolute, or [`ASYMPTOTIC_RELATIVE`]
/// of the entry where that is smaller, at every certified order. When the
/// figure was set the largest error seen against independent quadrature was
/// 2.1e-15 at both orders on the table and the small-argument branch; the
/// tests hold the certified 1e-14, not that observation.
///
/// The third order is where the degree-eight Taylor step runs out. Its first
/// dropped term is `δ⁹/9!` of the value but `δ⁶/6!` of the third derivative:
/// at a half step that is 3.4e-13 where the second order has 1.2e-15, and the
/// measured third-order error is that remainder to within a few percent. So
/// the ladder is refused above two rather than returned three digits short.
pub const BOYS_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::boys::boys_ladder_real_into",
    &[1e-14, 1e-14],
);

/// Derivative orders the ladder is certified to beyond its table, where the
/// top entry comes from the all-positive series and the rest by downward
/// recursion. The measure is that of [`BOYS_CERTIFICATE`].
///
/// The series stops when its *value* term falls below `SERIES_TOL`, and a
/// derivative of the next term is larger than the term by its index over `x`.
/// The first order holds at 5.8e-14. The second is short by up to
/// 2.5e-11 in a window around `x ≈ 1e-7`, where the stop comes one term early
/// for it. The third never receives the cubic term for small `x` and is wrong
/// in its leading digits. No integral the engine admits reaches this path.
///
/// The figures are held through `nmax = 34`, the height the tests reach.
/// Above the switchover a taller ladder is not covered at any order, the
/// value included: see [`ASYMPTOTIC_RELATIVE`].
pub const BOYS_SERIES_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::boys::boys_ladder_real_into beyond its table",
    &[3e-13, 1e-10],
);

/// Absolute error of every ladder entry and certified derivative above the
/// switchover. The asymptotic form drops `∫₁^∞ t^{2n} exp(−x t²) dt`, whose
/// every `x`-derivative is about `exp(−x)/(2x)`: 1.6e-15 at `x = 30` and
/// falling from there. Against the entries themselves, which also fall, that
/// is 1e-14 of `F₀`, 6e-13 of `F₀′` and 1.2e-11 of `F₀″` at the switchover.
pub const ASYMPTOTIC_TAIL: f64 = 2e-15;

/// Relative error of every ladder entry and certified derivative above the
/// switchover, through the ladder heights the tests reach (`n ≤ 34`). It is
/// the binding figure for the small entries high on the ladder: `F₂₇(31)` is
/// about 8e-15, and [`ASYMPTOTIC_TAIL`] alone would let it be wrong by a
/// quarter.
///
/// The upward recurrence carries the dropped tail of `F₀` exactly, as
/// `T₀(x)(2n−1)!!/(2x)ⁿ`: the same fraction of the full-range integral at
/// every `n`, 1e-14 at the switchover. While `n` is below `x` the entry is
/// that integral to rounding, and the largest relative figure is the 1.2e-11
/// of `F₀″`. Above `n ≈ x` the entry falls away from the full-range integral
/// and the fraction grows with every step: just above the switchover it is
/// 4e-14 of `F₃₄`, passes this figure near `n = 50`, and passes the entry
/// itself near `n = 80`. No admitted integral asks for a ladder above
/// `TABLE_NMAX`, and nothing is certified above the tested height.
pub const ASYMPTOTIC_RELATIVE: f64 = 2e-11;

/// Relative accuracy target for the series.
const SERIES_TOL: f64 = 1e-17;
/// Above this the asymptotic form is accurate to full double precision:
/// `erf(√30) - 1` is below 1e-14.
const ASYMPTOTIC_X: f64 = 30.0;
/// Series term limit. Convergence at `x = 30` needs well under 200 terms.
const MAX_TERMS: usize = 400;

/// Grid spacing of the tabulated ladder, in `x`.
const TABLE_STEP: f64 = 0.05;
/// Grid points `0, Δ, …, ASYMPTOTIC_X` inclusive.
const TABLE_POINTS: usize = 601;
/// Taylor terms kept when stepping from the nearest grid point: with
/// `|δ| ≤ Δ/2 = 0.025` the first dropped term is below `δ⁹/9! ≈ 1e-20` of the
/// value, so the step is exact to double precision.
const TAYLOR_ORDER: usize = 8;
/// Highest `n` a ladder may take from the table: four shells at the engine's
/// `l = 6` give `24`, and a derivative raises one of them by one.
const TABLE_NMAX: usize = 25;
/// Rows tabulated, `n = 0 ..= TABLE_NMAX + TAYLOR_ORDER`.
const TABLE_ROWS: usize = TABLE_NMAX + TAYLOR_ORDER + 1;

/// The tabulated ladder, built once per process from the series.
///
/// `F_n(x_k)` at `x_k = kΔ`, point-major (`k * TABLE_ROWS + n`). Twenty thousand doubles, built
/// in a few milliseconds by [`series_fn`] — the same arithmetic the direct
/// path used, so the table is not a second definition of the function.
static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();

fn table() -> &'static [f64] {
    TABLE.get_or_init(|| {
        let mut t = vec![0.0; TABLE_ROWS * TABLE_POINTS];
        for k in 0..TABLE_POINTS {
            #[allow(clippy::cast_precision_loss, reason = "k is at most 600")]
            let x = k as f64 * TABLE_STEP;
            for n in 0..TABLE_ROWS {
                t[k * TABLE_ROWS + n] = series_fn(n, x);
            }
        }
        t
    })
}

/// The ladder from the table: a Taylor step from the nearest grid point.
///
/// `dF_n/dx = −F_{n+1}`, so `F_n(x_k + δ) = Σ_m (−δ)^m/m! · F_{n+m}(x_k)` — an
/// alternating series whose ratio is at most `0.025`, so nothing cancels and
/// the result is good to a few ulps. Every `n` is computed directly rather than
/// by recursion from one end, so no recursion error enters at all.
///
/// Nine multiply-adds per `F_n`, against a series of up to two hundred terms
/// for the top of the ladder: the Boys function was a fifth of the integral
/// kernel's samples on a cc-pVTZ job before this table.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "x is in [0, 30], so the rounded index is in 0..=600"
)]
fn taylor_ladder_into<R: Real>(f: &mut [R], nmax: usize, x: R) {
    let t = table();
    let k = (x.value() / TABLE_STEP).round() as usize;
    debug_assert!(k < TABLE_POINTS);
    #[allow(clippy::cast_precision_loss, reason = "k is at most 600")]
    let delta = x - R::from_f64(k as f64 * TABLE_STEP);
    // `(−δ)^m/m!` depends on `m` alone, so it is built once for the whole
    // ladder rather than once per `n` — the same products in the same order,
    // so every `F_n` keeps its bits, without `nmax·8` of the divisions.
    let mut factors = [R::ZERO; TAYLOR_ORDER + 1];
    factors[0] = R::ONE;
    for m in 0..TAYLOR_ORDER {
        #[allow(clippy::cast_precision_loss, reason = "m is at most 8")]
        {
            factors[m + 1] = factors[m] * (-delta / R::from_f64(m as f64 + 1.0));
        }
    }
    // Point-major: one grid point's whole ladder is contiguous, so a call reads
    // one short run instead of a cache line per order `n + m` (the layout was
    // order-major until 2026-10-31; the values are the same).
    let row = &t[k * TABLE_ROWS..(k + 1) * TABLE_ROWS];
    for (n, value) in f.iter_mut().enumerate().take(nmax + 1) {
        let mut acc = R::ZERO;
        for (m, &factor) in factors.iter().enumerate() {
            acc += factor * R::from_f64(row[n + m]);
        }
        *value = acc;
    }
}

/// `F₀(x)` for `x ≥ 0`.
///
/// # Panics
/// Panics in debug builds if `x` is negative or not finite — a negative argument
/// means an upstream sign error, and returning a plausible number would hide it.
#[must_use]
pub fn boys_f0(x: f64) -> f64 {
    debug_assert!(
        x >= 0.0 && x.is_finite(),
        "Boys argument must be finite and non-negative, got {x}"
    );

    if x < 1e-12 {
        // F₀(x) = 1 - x/3 + x²/10 - ...
        return 1.0 - x / 3.0;
    }
    if x > ASYMPTOTIC_X {
        asymptotic_f0(x)
    } else {
        series_f0(x)
    }
}

/// The all-positive series. Accurate to ~5e-16 relative over `0 < x <= 30`.
fn series_f0(x: f64) -> f64 {
    // e^{-x} Σ (2x)^i / (2i+1)!!  — all terms positive.
    let two_x = 2.0 * x;
    let mut term = 1.0; // i = 0: (2x)^0 / 1!!
    let mut sum = term;
    for i in 1..MAX_TERMS {
        // (2x)^i / (2i+1)!! from the previous term: multiply by 2x/(2i+1).
        term *= two_x / (2.0 * i as f64 + 1.0);
        sum += term;
        if term < sum * SERIES_TOL {
            break;
        }
    }
    (-x).exp() * sum
}

/// `F₀(x) → ½√(π/x)`, dropping `∫₁^∞`, whose size is `≈ e^{-x}/(2x)`.
/// At the switchover that omission is 9.6e-15 relative — below the series' own
/// noise floor, which is what makes the crossover seamless.
fn asymptotic_f0(x: f64) -> f64 {
    0.5 * (std::f64::consts::PI / x).sqrt()
}

/// `[F₀(x), F₁(x), …, F_nmax(x)]`.
///
/// McMurchie–Davidson needs the whole ladder up to `la+lb+lc+ld`, not just
/// `F₀`, so this is the entry point the general-angular-momentum engine uses.
///
/// # Which direction to recurse, and why it depends on `x`
///
/// The two recurrences are
///
/// ```text
/// upward:    F_{n+1} = [(2n+1) F_n - e^{-x}] / (2x)      error scales by (2n+1)/(2x)
/// downward:  F_{n-1} = [2x F_n + e^{-x}] / (2n-1)        error scales by  2x/(2n-1)
/// ```
///
/// Neither is universally stable — each contracts error exactly where the other
/// amplifies it, and the crossover is near `x ≈ n`:
///
/// - **Small `x`:** upward divides by a tiny `2x` and subtracts, amplifying
///   without bound. Measured at `x = 0.05`, it has lost *all* precision by
///   `n = 10` (see `upward_recursion_would_be_unusable`). Downward is used.
/// - **Large `x`:** downward multiplies by `2x/(2n-1)`, which at `x = 31, n = 6`
///   is ×5.6 *per step*. That is what an earlier version of this function did,
///   and it disagreed with the directly-computed `F₀` by far more than either
///   method's own error. Upward is used.
///
/// So the direction is chosen by regime, and each branch computes its starting
/// value directly rather than inheriting one from the other.
///
/// # Panics
/// Panics in debug builds if `x` is negative or not finite.
#[must_use]
pub fn boys_ladder(nmax: usize, x: f64) -> Vec<f64> {
    let mut f = Vec::new();
    boys_ladder_into(&mut f, nmax, x);
    f
}

/// [`boys_ladder`] writing into a caller-owned buffer.
///
/// The ERI loop evaluates this once per primitive quartet, so the `Vec` that
/// [`boys_ladder`] returns was one heap allocation per innermost iteration.
/// Same arithmetic, same results — only the allocation is gone.
pub fn boys_ladder_into(f: &mut Vec<f64>, nmax: usize, x: f64) {
    boys_ladder_real_into(f, nmax, x);
}

/// Scalar-generic Boys ladder; branch choices use the value channel only.
/// The table's Taylor polynomial, small-argument limit and asymptotic recurrence
/// are differentiated by the same arithmetic as their values.
///
/// # Panics
/// Panics if `R` carries a derivative order above the ladder's certificate.
/// The ladder has no error channel and sits in the innermost integral loop.
/// Every scalar-generic function of this crate that reaches it and returns a
/// `Result` admits the scalar first and returns the refusal instead: the
/// public `autodiff::stationary` Lagrangians, the first- and second-order
/// Lagrangian contraction, the finite-nucleus and `p·V·p` shell kernels, the
/// local-ECP attraction assembly, the molecular X2C assembly and the Gaussian
/// nuclear pair energy. The infallible shell kernels between those and the
/// ladder (`nuclear_at`, `coulomb_at`, `eri_at`, `local_gaussian_at`) cannot,
/// and this is what stops a new caller of theirs that nests deeper.
pub(crate) fn boys_ladder_real_into<R: Real>(f: &mut Vec<R>, nmax: usize, x: R) {
    certificate(nmax).require::<R>();
    ladder_into(f, nmax, x);
}

/// The certificate that covers a ladder of this height.
const fn certificate(nmax: usize) -> &'static Certificate {
    if nmax <= TABLE_NMAX {
        &BOYS_CERTIFICATE
    } else {
        &BOYS_SERIES_CERTIFICATE
    }
}

/// The ladder's arithmetic, at whatever depth the scalar is nested to. Only
/// [`boys_ladder_real_into`] and the tests that measure the uncertified orders
/// reach it.
fn ladder_into<R: Real>(f: &mut Vec<R>, nmax: usize, x: R) {
    debug_assert!(
        x.value() >= 0.0 && x.value().is_finite(),
        "Boys argument must be finite and non-negative, got {}",
        x.value()
    );

    f.clear();
    f.resize(nmax + 1, R::ZERO);

    if x.value() < 1e-12 {
        // The linear approximation has correct values but loses higher AD
        // coefficients at zero. Retain the same degree as the tabulated Taylor
        // path. Added value terms are below f64 resolution on this branch.
        for (n, value) in f.iter_mut().enumerate() {
            let n = n as f64;
            *value = R::from_f64(1.0 / (2.0 * n + 1.0)) - x / R::from_f64(2.0 * n + 3.0);
            let mut factor = -x;
            for k in 2..=TAYLOR_ORDER {
                factor *= -x / R::from_f64(k as f64);
                *value += factor / R::from_f64(2.0 * n + 2.0 * k as f64 + 1.0);
            }
        }
        return;
    }

    let two_x = R::from_f64(2.0) * x;
    // Only the two recurrences read `exp(−x)`; the tabulated branch, which
    // most primitive quartets take, does not, and paid one `exp` per call
    // for it until 2026-10-31.
    let exp_minus_x = || (-x).exp();

    if x.value() > ASYMPTOTIC_X {
        let exp_minus_x = exp_minus_x();
        // Upward from F₀, which is the branch's most accurate value. Every step
        // scales error by (2n+1)/(2x) < 1 here, so it contracts. This also makes
        // `boys_ladder(0, x)[0]` identical to `boys_f0(x)` by construction.
        f[0] = R::from_f64(0.5) * (R::from_f64(std::f64::consts::PI) / x).sqrt();
        for n in 0..nmax {
            f[n + 1] = (R::from_f64(2.0 * n as f64 + 1.0) * f[n] - exp_minus_x) / two_x;
        }
    } else if nmax <= TABLE_NMAX {
        // The tabulated ladder, exact to double precision; see `taylor_ladder_into`.
        taylor_ladder_into(f.as_mut_slice(), nmax, x);
    } else {
        // Beyond the table: downward from the top, computed by the all-positive
        // series. Unreachable at the engine's angular-momentum ceiling and kept
        // as the path the table is built from and checked against.
        let exp_minus_x = exp_minus_x();
        f[nmax] = series_real(nmax, x);
        for n in (1..=nmax).rev() {
            f[n - 1] = (two_x * f[n] + exp_minus_x) / R::from_f64(2.0 * n as f64 - 1.0);
        }
    }
}

/// `exp(−x_k)` at the grid points of [`table`], for the batched ladder.
static EXP_TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();

fn exp_table() -> &'static [f64] {
    EXP_TABLE.get_or_init(|| {
        (0..TABLE_POINTS)
            .map(|k| {
                #[allow(clippy::cast_precision_loss, reason = "k is at most 600")]
                let x = k as f64 * TABLE_STEP;
                (-x).exp()
            })
            .collect()
    })
}

/// `1/(m+1)` for the Taylor factors of the batched ladder.
const TAYLOR_RECIPROCALS: [f64; TAYLOR_ORDER] = [
    1.0,
    1.0 / 2.0,
    1.0 / 3.0,
    1.0 / 4.0,
    1.0 / 5.0,
    1.0 / 6.0,
    1.0 / 7.0,
    1.0 / 8.0,
];

/// The ladders `F_0 … F_nmax` of a batch of arguments, order-major:
/// `out[n · len + i] = F_n(x[i])` with `len = x.len()`. `exp` is scratch of
/// the batch's length. Nothing is allocated for `nmax ≤ TABLE_NMAX`, which is
/// every ladder the engine's angular-momentum ceiling asks for.
///
/// The opt-in matrix-form kernel's path: one Hermite table is built for a
/// run of primitive quartets at once, so the ladder is laid out for loops
/// over the batch. The values are those of [`boys_ladder_into`] to rounding,
/// not to the bit:
///
/// * up to the switchover the top entry `F_nmax` is the same Taylor step
///   from the same table, and the entries below it come by the downward
///   recurrence `F_{n−1} = (2x F_n + e^{−x})/(2n−1)`. Both terms are
///   positive, so no step amplifies a relative error: each adds a rounding
///   to what it was handed. `e^{−x}` is `e^{−x_k}` from a table times the
///   Taylor polynomial of `e^{−δ}`, whose terms are the step's own factors.
///   Where the scalar ladder costs nine multiply-adds per order, this costs
///   nine for the top, a sum for the exponential and two per order below;
/// * above the switchover it is the scalar ladder's arithmetic, operation
///   for operation.
///
/// The certified figure is [`BOYS_CERTIFICATE`]'s value order, 1e-14
/// relative up to the switchover (the tests hold the batch to the scalar
/// ladder at 4e-14, the two certified errors and the recurrence's roundings
/// together) and [`ASYMPTOTIC_TAIL`]/[`ASYMPTOTIC_RELATIVE`] above it.
///
/// # Panics
/// Panics in debug builds if an argument is negative or not finite, or the
/// buffers are shorter than the batch needs.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the clamped argument is in [0, 30], so the rounded index is in 0..=600"
)]
pub(crate) fn boys_batch_into(out: &mut [f64], exp: &mut [f64], nmax: usize, x: &[f64]) {
    let len = x.len();
    debug_assert!(out.len() >= (nmax + 1) * len && exp.len() >= len);
    debug_assert!(x.iter().all(|v| *v >= 0.0 && v.is_finite()));
    if len == 0 {
        return;
    }
    if nmax > TABLE_NMAX {
        // Beyond the table: the scalar ladder, one argument at a time.
        let mut ladder = Vec::new();
        for (i, &xi) in x.iter().enumerate() {
            ladder_into(&mut ladder, nmax, xi);
            for (n, &value) in ladder.iter().enumerate() {
                out[n * len + i] = value;
            }
        }
        return;
    }
    let (table, exp_table) = (table(), exp_table());
    let exp = &mut exp[..len];
    let mut far = false;
    {
        let top = &mut out[nmax * len..(nmax + 1) * len];
        for ((top, e), &xi) in top.iter_mut().zip(exp.iter_mut()).zip(x) {
            far |= xi > ASYMPTOTIC_X;
            // An argument above the switchover is evaluated at the last grid
            // point here and overwritten below.
            let clamped = xi.min(ASYMPTOTIC_X);
            let k = (clamped / TABLE_STEP).round() as usize;
            let delta = clamped - k as f64 * TABLE_STEP;
            let row = &table[k * TABLE_ROWS + nmax..][..=TAYLOR_ORDER];
            let (mut factor, mut value, mut decay) = (1.0, row[0], 1.0);
            for (m, &reciprocal) in TAYLOR_RECIPROCALS.iter().enumerate() {
                factor *= -delta * reciprocal;
                value += factor * row[m + 1];
                decay += factor;
            }
            *top = value;
            *e = exp_table[k] * decay;
        }
    }
    for n in (1..=nmax).rev() {
        let (below, above) = out.split_at_mut(n * len);
        let (lower, upper) = (&mut below[(n - 1) * len..], &above[..len]);
        let reciprocal = 1.0 / (2.0 * n as f64 - 1.0);
        for (((l, &u), &e), &xi) in lower.iter_mut().zip(upper).zip(exp.iter()).zip(x) {
            *l = (2.0 * xi * u + e) * reciprocal;
        }
    }
    if far {
        for (i, &xi) in x.iter().enumerate() {
            if xi <= ASYMPTOTIC_X {
                continue;
            }
            // The scalar ladder's asymptotic branch, to the bit.
            let (two_x, exp_minus_x) = (2.0 * xi, (-xi).exp());
            let mut f = 0.5 * (std::f64::consts::PI / xi).sqrt();
            out[i] = f;
            for n in 0..nmax {
                f = ((2.0 * n as f64 + 1.0) * f - exp_minus_x) / two_x;
                out[(n + 1) * len + i] = f;
            }
        }
    }
}

/// `F_n(x)` by the all-positive series, generalizing [`series_f0`]:
/// `F_n(x) = e^{-x} Σ_i (2n-1)!! (2x)^i / (2n+2i+1)!!`, whose leading term is
/// `1/(2n+1)` — which is exactly `F_n(0)`.
fn series_fn(n: usize, x: f64) -> f64 {
    series_real(n, x)
}

fn series_real<R: Real>(n: usize, x: R) -> R {
    let two_x = R::from_f64(2.0) * x;
    let n = n as f64;
    let mut term = R::from_f64(1.0 / (2.0 * n + 1.0));
    let mut sum = term;
    for i in 1..MAX_TERMS {
        term *= two_x / R::from_f64(2.0 * n + 2.0 * i as f64 + 1.0);
        sum += term;
        if term.value() < sum.value() * SERIES_TOL {
            break;
        }
    }
    (-x).exp() * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar one level above the certificate: a third derivative.
    type Third = qemicore_tensor::dual::Dual<qemicore_tensor::dual::HyperDual>;

    fn third(x: f64) -> Third {
        use qemicore_tensor::dual::{Dual, HyperDual};
        Dual {
            value: HyperDual::directions(x, 1., 1.),
            derivative: HyperDual::from_f64(1.),
        }
    }

    /// Independent reference for the whole ladder: `F_m(x)` for `m = 0..=top`
    /// by sixty-four Gauss–Legendre panels of sixteen nodes on `[0, 1]`, summed
    /// with compensation. A different algorithm from the table, the series and
    /// the asymptotic form alike, and good to a few ulps for `x ≤ 200`.
    fn reference_ladder(top: usize, x: f64) -> Vec<f64> {
        let (nodes, weights) = qemicore_tensor::quadrature::gauss_legendre(16);
        let mut sums = vec![0.0_f64; top + 1];
        let mut carry = vec![0.0_f64; top + 1];
        for panel in 0..64 {
            let left = f64::from(panel) / 64.;
            for (node, weight) in nodes.iter().zip(&weights) {
                let t = left + (node + 1.) / 128.;
                let mut term = weight / 128. * (-x * t * t).exp();
                for m in 0..=top {
                    let addend = term - carry[m];
                    let total = sums[m] + addend;
                    carry[m] = (total - sums[m]) - addend;
                    sums[m] = total;
                    term *= t * t;
                }
            }
        }
        sums
    }

    /// The `order`-th derivative of every entry of a ladder of height `nmax`,
    /// at orders zero to three. Orders the certificate covers go through the
    /// gated entry point; the third goes around it, to be measured.
    fn ladder_derivative(nmax: usize, order: u32, x: f64) -> Vec<f64> {
        use qemicore_tensor::dual::{Dual, HyperDual};
        match order {
            0 => boys_ladder(nmax, x),
            1 => {
                let mut f = Vec::new();
                boys_ladder_real_into(&mut f, nmax, Dual::variable(x));
                f.iter().map(|v| v.derivative).collect()
            }
            2 => {
                let mut f = Vec::new();
                boys_ladder_real_into(&mut f, nmax, HyperDual::directions(x, 1., 1.));
                f.iter().map(|v| v.derivative.derivative).collect()
            }
            _ => {
                let mut f = Vec::new();
                ladder_into(&mut f, nmax, third(x));
                f.iter()
                    .map(|v| v.derivative.derivative.derivative)
                    .collect()
            }
        }
    }

    /// Value accuracy the difference test leans on, relative, up to the
    /// switchover; held against the quadrature in the certificate test.
    const VALUE_TOLERANCE: f64 = 1e-14;

    /// Both sides of the small-argument branch, of table cells, of half steps
    /// and of the switchover, then grids across each regime.
    fn certificate_points() -> Vec<f64> {
        let mut xs = vec![
            0., 5e-13, 1e-12, 0.025, 0.074_99, 0.075_01, 2.3, 12.325, 29.975, 29.999, 30.,
            30.000_001, 30.001, 45., 80., 200.,
        ];
        xs.extend((0..300).map(|i| 0.1003 * f64::from(i) + 0.0003));
        xs.extend((0..240).map(|i| 1e-12 * 10_f64.powf(f64::from(i) / 20.)));
        xs.extend((0..60).map(|i| 30. + 1.37 * f64::from(i)));
        xs
    }

    #[test]
    fn ladder_derivatives_match_independent_quadrature_at_every_certified_order() {
        assert_eq!(BOYS_CERTIFICATE.order(), 2);
        assert_eq!(BOYS_SERIES_CERTIFICATE.order(), 2);
        for nmax in [0, 3, 8, TABLE_NMAX, TABLE_NMAX + 1, TABLE_NMAX + 9] {
            let certificate = certificate(nmax);
            for x in certificate_points() {
                let reference = reference_ladder(nmax + 2, x);
                for order in 0..=2_u32 {
                    let got = ladder_derivative(nmax, order, x);
                    for (n, &got) in got.iter().enumerate() {
                        let m = n + order as usize;
                        let want = if order.is_multiple_of(2) {
                            reference[m]
                        } else {
                            -reference[m]
                        };
                        // Above the switchover the absolute tail says nothing
                        // about an entry that is itself smaller than the tail,
                        // so the relative figure binds there.
                        let allowed = if x > ASYMPTOTIC_X {
                            ASYMPTOTIC_TAIL.min(ASYMPTOTIC_RELATIVE * want.abs())
                        } else if order == 0 {
                            VALUE_TOLERANCE * want.abs()
                        } else {
                            certificate.tolerance(order) * want.abs()
                        };
                        assert!(
                            (got - want).abs() <= allowed,
                            "order {order} of F_{n}({x}), nmax {nmax}: {got} != {want}"
                        );
                    }
                }
            }
        }
    }

    /// Each certified order against a central difference of the order below
    /// it. `F_m` decreases in `x`, so on the stencil every derivative is
    /// bounded by the independent reference at its left end: the truncation is
    /// at most `h²/6 · F_{n+k+2}(x − h)`, and the two lower-order samples each
    /// carry at most the error the order below is certified to, divided by
    /// `h`. Above the switchover the order below is certified to the absolute
    /// tail or the relative figure, whichever is smaller. On both sides that
    /// leaves five digits or more at every `n`.
    #[test]
    fn ladder_derivatives_match_a_finite_difference_of_the_next_lower_order() {
        let h = 1e-4;
        for nmax in [0, 8, TABLE_NMAX, TABLE_NMAX + 1] {
            let certificate = certificate(nmax);
            for order in 1..=certificate.order() {
                for x in [
                    1e-3, 0.025, 0.3, 2.3, 7.41, 12.325, 29.975, 30., 30.001, 45., 80.,
                ] {
                    let left = reference_ladder(nmax + 4, x - h);
                    let got = ladder_derivative(nmax, order, x);
                    let plus = ladder_derivative(nmax, order - 1, x + h);
                    let minus = ladder_derivative(nmax, order - 1, x - h);
                    for n in 0..=nmax {
                        let m = n + order as usize;
                        let lower_relative = if order == 1 {
                            VALUE_TOLERANCE
                        } else {
                            certificate.tolerance(order - 1)
                        };
                        let lower = if x + h > ASYMPTOTIC_X {
                            (lower_relative * left[m - 1])
                                .max(ASYMPTOTIC_TAIL.min(ASYMPTOTIC_RELATIVE * left[m - 1]))
                        } else {
                            lower_relative * left[m - 1]
                        };
                        let allowed = h * h * left[m + 2] / 6. + lower / h;
                        assert!(
                            allowed < 1e-5 * left[m],
                            "the step leaves a vacuous test: {allowed:e} of {:e}",
                            left[m]
                        );
                        let want = (plus[n] - minus[n]) / (2. * h);
                        assert!(
                            (got[n] - want).abs() <= allowed,
                            "order {order} of F_{n}({x}), nmax {nmax}: {} != {want} ({allowed:e})",
                            got[n]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(
        expected = "qemicore_ints::boys::boys_ladder_real_into is certified through derivative order 2"
    )]
    fn the_ladder_refuses_a_third_derivative() {
        let mut f = Vec::new();
        boys_ladder_real_into(&mut f, 4, third(0.3));
    }

    #[test]
    #[should_panic(expected = "beyond its table is certified through derivative order 2")]
    fn the_ladder_refuses_a_third_derivative_beyond_its_table_too() {
        let mut f = Vec::new();
        boys_ladder_real_into(&mut f, TABLE_NMAX + 1, third(0.3));
    }

    /// Why the ceiling is two, measured rather than asserted. Half a step from
    /// a grid point the third derivative is short by the first Taylor term the
    /// table drops, `δ⁶/6! · F_{n+9}(x_k)`, and by nothing else: the error is
    /// that remainder to five percent, and it is more than ten times what the
    /// second order is certified to.
    #[test]
    fn the_third_order_error_is_the_dropped_taylor_term() {
        let grid = 0.05;
        let x = 0.074_99;
        let delta: f64 = x - grid;
        let at_grid = reference_ladder(8 + 9, grid);
        let exact = reference_ladder(8 + 3, x);
        let got = ladder_derivative(8, 3, x);
        let second = ladder_derivative(8, 2, x);
        for n in 0..=8 {
            let error = (got[n] + exact[n + 3]).abs();
            let remainder = delta.powi(6) / 720. * at_grid[n + 9];
            assert!(
                (error / remainder - 1.).abs() < 0.05,
                "third derivative of F_{n}: error {error:e}, dropped term {remainder:e}"
            );
            assert!(error > 10. * BOYS_CERTIFICATE.tolerance(2) * exact[n + 3]);
            // The second order at the same point is inside its certificate.
            assert!(
                (second[n] - exact[n + 2]).abs() <= BOYS_CERTIFICATE.tolerance(2) * exact[n + 2]
            );
        }
    }

    /// Beyond the table the reason is different and worse. At small `x` the
    /// series has stopped on its value before the cubic term is ever added, so
    /// the top entry's third derivative is missing
    /// `48/((2n+1)(2n+3)(2n+5)(2n+7))` outright; the entries below it are
    /// protected by the factor `2x` the downward recursion multiplies that
    /// error by.
    #[test]
    fn beyond_the_table_the_third_order_never_receives_its_cubic_term() {
        let nmax = TABLE_NMAX + 1;
        let x = 1e-9;
        let exact = reference_ladder(nmax + 3, x);
        let got = ladder_derivative(nmax, 3, x);
        let n = nmax as f64;
        let missing = 48. / ((2. * n + 1.) * (2. * n + 3.) * (2. * n + 5.) * (2. * n + 7.));
        let error = (got[nmax] + exact[nmax + 3]).abs();
        assert!(
            (error / missing - 1.).abs() < 1e-6,
            "error {error:e}, missing term {missing:e}"
        );
        assert!(error > 1e-4 * exact[nmax + 3]);
        assert!((got[nmax - 1] + exact[nmax + 2]).abs() < 1e-12 * exact[nmax + 2]);
    }

    /// The height the asymptotic branch is good to, recorded. The upward
    /// recurrence multiplies the tail `F₀` dropped by `(2n+1)/(2x)` a step,
    /// which contracts below `n ≈ x` and grows above it, while the entries
    /// themselves level off. Just above the switchover the tested heights are
    /// far inside the relative figure, a ladder of 55 is outside it, and at
    /// 80 the entry is lost. A recurrence that turned downward above `n ≈ x`
    /// would close this, and should then extend what is certified.
    #[test]
    fn far_above_the_argument_the_upward_recurrence_loses_the_asymptotic_ladder() {
        let x = 30.000_001;
        let got = boys_ladder(80, x);
        let exact = reference_ladder(80, x);
        let relative = |n: usize| (got[n] - exact[n]).abs() / exact[n];
        for n in 0..=TABLE_NMAX + 9 {
            assert!(relative(n) < 1e-13, "F_{n}: {:e}", relative(n));
        }
        assert!(
            relative(55) > 5. * ASYMPTOTIC_RELATIVE,
            "F_55: {:e}",
            relative(55)
        );
        assert!(relative(80) > 0.1, "F_80: {:e}", relative(80));
    }

    #[test]
    fn hyperdual_ladder_retains_second_derivatives_including_at_zero() {
        use qemicore_tensor::dual::HyperDual;
        // F_n' = -F_(n+1), F_n'' = F_(n+2). Fixed before evaluating the
        // implementation: 2e-11 absolute covers all native approximation paths.
        for nmax in [0, 8, 24, 26] {
            for x in [0., 5e-13, 1e-12, 0.025, 0.05, 2.3, 29.999, 30., 30.001, 80.] {
                let values = boys_ladder(nmax + 2, x);
                let base = boys_ladder(nmax, x);
                let mut nested = Vec::new();
                boys_ladder_real_into(&mut nested, nmax, HyperDual::directions(x, 1., 1.));
                for n in 0..=nmax {
                    assert_eq!(nested[n].value.value.to_bits(), base[n].to_bits());
                    assert!((nested[n].value.derivative + values[n + 1]).abs() < 2e-11);
                    assert!((nested[n].derivative.value + values[n + 1]).abs() < 2e-11);
                    assert!(
                        (nested[n].derivative.derivative - values[n + 2]).abs() < 2e-11,
                        "n={n}, x={x}, second={} vs {}",
                        nested[n].derivative.derivative,
                        values[n + 2]
                    );
                }
            }
        }
    }

    #[test]
    fn dual_ladder_matches_values_and_the_derivative_identity_in_every_regime() {
        use qemicore_tensor::dual::Dual;
        for nmax in [0, 8, 24, 26] {
            for x in [
                0.0, 5e-13, 1e-12, 0.025, 0.05, 2.3, 29.999, 30.0, 30.001, 80.0,
            ] {
                let values = boys_ladder(nmax, x);
                let next = boys_ladder(nmax + 1, x);
                let mut dual = Vec::new();
                boys_ladder_real_into(&mut dual, nmax, Dual::variable(x));
                for n in 0..=nmax {
                    assert_eq!(dual[n].value.to_bits(), values[n].to_bits());
                    assert!(
                        (dual[n].derivative + next[n + 1]).abs() < 2e-12,
                        "n={n}, x={x}, derivative={}",
                        dual[n].derivative
                    );
                }
            }
        }
    }

    /// Independent reference: Simpson's rule on `∫₀¹ exp(-x t²) dt` with enough
    /// panels to be accurate to ~1e-13. Deliberately a different algorithm from
    /// the implementation, so agreement means something.
    fn quadrature_f0(x: f64) -> f64 {
        const N: usize = 20_000; // even
        let h = 1.0 / N as f64;
        let f = |t: f64| (-x * t * t).exp();
        let mut acc = f(0.0) + f(1.0);
        for i in 1..N {
            let t = i as f64 * h;
            acc += f(t) * if i % 2 == 0 { 2.0 } else { 4.0 };
        }
        acc * h / 3.0
    }

    #[test]
    fn matches_independent_quadrature() {
        for &x in &[0.0, 1e-8, 0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 29.9] {
            let got = boys_f0(x);
            let want = quadrature_f0(x);
            assert!(
                (got - want).abs() < 1e-11 * want.max(1e-3),
                "F0({x}): series {got:.15e} vs quadrature {want:.15e}"
            );
        }
    }

    #[test]
    fn zero_is_exactly_one() {
        assert!((boys_f0(0.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn small_x_follows_the_taylor_expansion() {
        // Four terms: with three, the comparison is limited by the *expansion's*
        // truncation error (x^3/42 = 2.4e-14 at x = 1e-4), not by the series.
        let x = 1e-4;
        let taylor = 1.0 - x / 3.0 + x * x / 10.0 - x * x * x / 42.0;
        // The fifth term is x^4/216 = 5e-19, far below one ulp at magnitude 1
        // (1.1e-16), so the residual here is rounding alone. Asking for better
        // than a few ulp would be asking for more precision than f64 has.
        assert!(
            (boys_f0(x) - taylor).abs() < 3.0 * f64::EPSILON,
            "series {:.18e} vs Taylor {taylor:.18e}",
            boys_f0(x)
        );
    }

    /// Continuity at the switchover, measured correctly.
    ///
    /// Evaluating `boys_f0` either side of `ASYMPTOTIC_X` does **not** test this:
    /// `F₀` has slope `≈ -F₀/(2x)`, so across a 2e-9 interval it genuinely moves
    /// 5.4e-12, and comparing the two points measures that slope rather than any
    /// discontinuity. Both branch functions must instead be evaluated at the
    /// *same* `x`.
    #[test]
    fn branches_agree_at_the_switchover() {
        let s = series_f0(ASYMPTOTIC_X);
        let a = asymptotic_f0(ASYMPTOTIC_X);
        let relative = (s - a).abs() / a;
        assert!(
            relative < 1e-13,
            "branch mismatch at x = {ASYMPTOTIC_X}: series {s:.18e} vs asymptotic {a:.18e} \
             (relative {relative:.3e})"
        );
    }

    /// The switchover is placed where the asymptotic form's dropped tail,
    /// `≈ e^{-x}/(2x)`, is already negligible. If someone lowers
    /// `ASYMPTOTIC_X` for speed, this fails rather than silently degrading every
    /// Coulomb integral between well-separated atoms.
    #[test]
    fn asymptotic_switchover_is_placed_conservatively() {
        let dropped_tail = (-ASYMPTOTIC_X).exp() / (2.0 * ASYMPTOTIC_X);
        let relative = dropped_tail / asymptotic_f0(ASYMPTOTIC_X);
        assert!(
            relative < 1e-13,
            "asymptotic branch drops {relative:.3e} of the value at x = {ASYMPTOTIC_X}"
        );
    }

    #[test]
    fn decreases_monotonically() {
        let mut previous = boys_f0(0.0);
        for i in 1..500 {
            let x = f64::from(i) * 0.1;
            let current = boys_f0(x);
            assert!(current < previous, "F0 must decrease; failed at x = {x}");
            assert!(current > 0.0, "F0 must stay positive; failed at x = {x}");
            previous = current;
        }
    }

    /// Independent reference for `F_n`, again by a different algorithm.
    fn quadrature_fn(n: usize, x: f64) -> f64 {
        const N: usize = 40_000; // even
        let h = 1.0 / N as f64;
        let f = |t: f64| t.powi(2 * i32::try_from(n).expect("small n")) * (-x * t * t).exp();
        let mut acc = f(0.0) + f(1.0);
        for i in 1..N {
            let t = i as f64 * h;
            acc += f(t) * if i % 2 == 0 { 2.0 } else { 4.0 };
        }
        acc * h / 3.0
    }

    #[test]
    fn ladder_matches_independent_quadrature() {
        for &x in &[0.0, 1e-9, 0.1, 1.0, 5.0, 12.0, 25.0, 29.9, 45.0, 120.0] {
            let ladder = boys_ladder(8, x);
            for (n, &got) in ladder.iter().enumerate() {
                let want = quadrature_fn(n, x);
                assert!(
                    (got - want).abs() < 1e-10 * want.max(1e-4),
                    "F{n}({x}): ladder {got:.15e} vs quadrature {want:.15e}"
                );
            }
        }
    }

    #[test]
    fn ladder_agrees_with_the_scalar_f0() {
        for &x in &[0.0, 0.5, 7.0, 29.0, 31.0, 200.0] {
            let ladder = boys_ladder(6, x);
            assert!(
                (ladder[0] - boys_f0(x)).abs() < 1e-14,
                "F0 disagrees between the ladder and the scalar path at x = {x}"
            );
        }
    }

    /// The table path against the series it was built from, at points that
    /// are NOT on the grid, over the whole range and every `n` the engine can
    /// ask for. The series is accurate to ~5e-16 relative; the Taylor step adds
    /// a few ulps.
    #[test]
    fn the_table_matches_the_series_off_grid() {
        let mut worst: f64 = 0.0;
        for n in [0usize, 1, 3, 7, 12, 18, 25] {
            let mut x = 0.0137;
            while x < ASYMPTOTIC_X {
                let ladder = boys_ladder(n, x);
                let direct = series_fn(n, x);
                let relative = (ladder[n] - direct).abs() / direct;
                worst = worst.max(relative);
                assert!(
                    relative < 1e-14,
                    "F_{n}({x}): table {:.17e} vs series {direct:.17e} ({relative:.2e})",
                    ladder[n]
                );
                x += 0.3179;
            }
        }
        assert!(
            worst > 0.0,
            "the two paths are supposed to differ by rounding"
        );
    }

    /// On a grid point the Taylor step has `δ = 0` and returns the table entry.
    #[test]
    #[allow(clippy::float_cmp, reason = "bitwise equality is the claim")]
    fn the_table_is_exact_on_its_grid() {
        let x = 7.0 * TABLE_STEP;
        for (n, value) in boys_ladder(4, x).iter().enumerate() {
            assert_eq!(*value, series_fn(n, x));
        }
    }

    /// Past the table's reach the series path still answers, and agrees.
    #[test]
    fn above_the_table_the_series_path_takes_over() {
        let ladder = boys_ladder(TABLE_NMAX + 3, 4.2);
        for (n, value) in ladder.iter().enumerate() {
            let direct = series_fn(n, 4.2);
            assert!((value - direct).abs() / direct < 1e-12, "F_{n}");
        }
    }

    #[test]
    fn ladder_at_zero_is_the_closed_form() {
        // F_n(0) = 1/(2n+1) exactly.
        for (n, &value) in boys_ladder(10, 0.0).iter().enumerate() {
            let want = 1.0 / (2.0 * n as f64 + 1.0);
            assert!(
                (value - want).abs() < 1e-15,
                "F{n}(0) = {value}, expected {want}"
            );
        }
    }

    #[test]
    fn ladder_decreases_with_n() {
        // F_n is strictly decreasing in n, since t^{2n} <= 1 on [0,1].
        for &x in &[0.0, 1.0, 10.0, 50.0] {
            let ladder = boys_ladder(10, x);
            for pair in ladder.windows(2) {
                assert!(pair[1] < pair[0], "F_n must decrease with n at x = {x}");
            }
        }
    }

    /// The reason the ladder is walked downward. Upward recursion divides by
    /// `2x` and subtracts, so at small `x` it amplifies error catastrophically.
    /// Measuring that here justifies the choice rather than asserting it.
    #[test]
    fn upward_recursion_would_be_unusable() {
        let x = 0.05;
        let reference = boys_ladder(10, x);

        let mut upward = [0.0; 11];
        upward[0] = boys_f0(x);
        let exp_minus_x = (-x).exp();
        for n in 0..10 {
            upward[n + 1] = ((2.0 * n as f64 + 1.0) * upward[n] - exp_minus_x) / (2.0 * x);
        }

        let error = (upward[10] - reference[10]).abs() / reference[10];
        assert!(
            error > 1.0,
            "expected upward recursion to have lost all precision by n = 10 at x = {x}; \
             relative error was only {error:e}"
        );
    }

    /// The batched ladder is the scalar ladder to rounding at every height
    /// the table serves, on both sides of the switchover, at grid points,
    /// half steps and the origin; above the switchover it is the scalar
    /// ladder to the bit; and a batch's entries do not depend on what else
    /// is in the batch.
    #[test]
    fn batched_ladder_agrees_with_the_scalar_ladder() {
        let mut x: Vec<f64> = vec![
            0.0, 1e-14, 1e-9, 0.025, 0.05, 0.074_999, 1.0, 7.3, 12.5, 29.974, 30.0,
        ];
        x.extend((0..400).map(|i| f64::from(i) * 0.0761 + 3e-4));
        x.extend([30.000_001, 31.0, 47.5, 120.0, 900.0, 4.0e4]);
        let len = x.len();
        let mut worst = 0.0_f64;
        for nmax in 0..=TABLE_NMAX {
            let mut out = vec![f64::NAN; (nmax + 1) * len];
            let mut exp = vec![0.0; len];
            boys_batch_into(&mut out, &mut exp, nmax, &x);
            for (i, &xi) in x.iter().enumerate() {
                let reference = boys_ladder(nmax, xi);
                for (n, &r) in reference.iter().enumerate() {
                    let value = out[n * len + i];
                    if xi > ASYMPTOTIC_X {
                        assert_eq!(value.to_bits(), r.to_bits(), "n = {n}, x = {xi}");
                    } else {
                        worst = worst.max((value - r).abs() / r);
                    }
                }
                // Alone in its batch, the same bits.
                let mut single = vec![0.0; nmax + 1];
                boys_batch_into(&mut single, &mut [0.0], nmax, &[xi]);
                for (n, &value) in single.iter().enumerate() {
                    assert_eq!(value.to_bits(), out[n * len + i].to_bits());
                }
            }
        }
        assert!(worst < 4e-14, "worst relative difference {worst:e}");
    }

    /// The failure the all-positive form exists to avoid: confirm the naive
    /// alternating series really does break down, so the choice is justified by
    /// measurement rather than folklore.
    #[test]
    fn naive_alternating_series_is_unusable_at_moderate_x() {
        fn naive(x: f64) -> f64 {
            let mut sum = 0.0;
            let mut factorial = 1.0;
            for k in 0..60 {
                if k > 0 {
                    factorial *= f64::from(k);
                }
                sum += (-x).powi(k) / (factorial * (2.0 * f64::from(k) + 1.0));
            }
            sum
        }
        let x = 25.0;
        let error = (naive(x) - boys_f0(x)).abs();
        assert!(
            error > 1e-3,
            "expected the naive series to have lost precision by x = {x}, error was {error:e}"
        );
    }
}
