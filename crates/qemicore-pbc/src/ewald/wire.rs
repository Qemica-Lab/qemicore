//! One-dimensional (wire) Ewald sum for explicit point charges: periodic along
//! exactly one lattice vector, vacuum in every direction across it.
//!
//! With alpha = 1/screening_length, period L, x the signed separation of a pair
//! along the axis and rho its distance across it, the energy is the real erfc
//! sum over images along the axis, minus the Gaussian self energy, plus
//!
//! ```text
//! E_k = (1/L) sum_ij q_i q_j sum_{k > 0} cos(k x_ij) K(k^2/(4 alpha^2), alpha^2 rho_ij^2)
//! E_0 = -(1/(2L)) sum_ij q_i q_j Ein(alpha^2 rho_ij^2)
//! K(x, y) = int_1^inf exp(-x t - y/t) dt/t,    Ein(u) = int_0^u (1 - e^-t) dt/t
//! ```
//!
//! with both sums over all ordered pairs including i = j and k = 2 pi m / L,
//! m = 1, 2, ... This is the Poisson resummation along the axis of the
//! Gaussian-screened part erf(alpha r)/r = (2/sqrt(pi)) int_0^alpha exp(-t^2 r^2) dt
//! of every image, the one-dimensional Ewald sum of Porto,
//! J. Phys. A 33, 6211 (2000). The k = 0 integral diverges logarithmically; its
//! divergent part is the same constant for every pair and cancels for a neutral
//! cell, leaving -Ein/L, which tends to the potential -(2/L) ln(rho) of a line
//! charge far beyond the screening length. No background convention exists
//! here. For i = j the pair lies on the axis of its own images: K(x, 0) = E1(x)
//! and Ein(0) = 0.
//!
//! K is the incomplete Bessel (leaky aquifer) function; see Harris,
//! J. Comput. Appl. Math. 215, 260 (2008). It has no closed form, and its two
//! arguments range over many decades: x = (pi m s/L)^2 is far below one when
//! the screening length s is well below the period, and y = (rho/s)^2 is far
//! above one for sites more than a few screening lengths off the axis of each
//! other. The evaluation is described on `integrate` below.
//!
//! The dependence on rho does not factor into one structure factor per k, so
//! the reciprocal part is an explicit pair-by-k sum.
use super::{
    Boundary, Calculation, ChargePolicy, Components, Settings, Work, bound, dot, norm,
    screened_radial, unsupported,
};
use crate::{Crystal, Lattice, crystal::admit, lattice::invalid};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{Charge, Energy},
};
use qemicore_tensor::{
    dual::Real,
    reduce::{self, SlotAccumulator},
};
use std::f64::consts::{PI, TAU};

// The refusal text is also the reason a completed wire sum reports for carrying
// no bound (`Calculation::truncation_bound_refusal`).
pub(super) const BOUND_REFUSAL: &str = "no energy truncation bound is derived for the 1d_vacuum (wire) boundary; the bound covers the 3d_tin_foil sum only";

/// Smallest reciprocal-kernel argument `(k s/2)²` the wire sum admits, for a
/// wavevector `k` inside the reciprocal cutoff and screening length `s`. Below
/// it the plateau of the kernel's integrand is longer than the validated one.
pub const KERNEL_ARGUMENT_MIN: f64 = 1e-12;
/// Largest reciprocal-kernel argument `(k s/2)²` the wire sum admits. Every
/// term beyond it is below `e^-700/700`.
pub const KERNEL_ARGUMENT_MAX: f64 = 700.0;
const X_MIN: f64 = KERNEL_ARGUMENT_MIN;
const X_MAX: f64 = KERNEL_ARGUMENT_MAX;
// Largest image or wavevector index the parent's `bound` admits.
const IMAGE_LIMIT: f64 = 1_000_000.0;
// Smallest exponent on the integration path above which the kernel and its
// derivative are returned as exact zeros: both are then below 1e-304.
const FLOOR_MAX: f64 = 700.0;
// The integration stops where the exponent exceeds its smallest value on the
// path by this much: e^-42 is 6e-19 of the retained integrand.
const TAIL: f64 = 42.0;
// Panel limits: in w = ln t, in the Gaussian coordinate v, and in the exponent.
const W_STEP: f64 = 1.0;
const V_STEP: f64 = 1.0;
const EXPONENT_STEP: f64 = 6.0;
// Gauss-Legendre points per panel.
const POINTS: usize = 16;
const NEWTON_STEPS: usize = 6;
// No argument of the test sweep needs more than 40 panels; the ceiling only
// guards the loop.
const MAX_PANELS: u32 = 256;
// Ein switches from its power series to gamma + ln + E1 here.
const EIN_SERIES_MAX: f64 = 1.0;
const EIN_TERMS: u32 = 24;
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Frame of the one periodic lattice vector. The two open lattice vectors only
/// locate sites: `tilt` is their part along the axis in units of the period,
/// `across` their part perpendicular to it.
struct Line {
    periodic: [bool; 3],
    axis: usize,
    open: [usize; 2],
    length: f64,
    direction: [f64; 3],
    tilt: [f64; 2],
    across: [[f64; 3]; 2],
}

fn line(c: &Crystal) -> Result<Line> {
    let periodic = c.periodic();
    let (axis, open) = match periodic {
        [true, false, false] => (0, [1, 2]),
        [false, true, false] => (1, [0, 2]),
        [false, false, true] => (2, [0, 1]),
        _ => return Err(unsupported("wire sums require exactly one periodic axis")),
    };
    let v = c.lattice().vectors_bohr();
    let length = norm(v[axis]);
    if !length.is_finite() || length <= 0.0 {
        return Err(invalid(
            "ewald.cell",
            "periodic lattice vector has no resolved length",
        ));
    }
    let direction = v[axis].map(|x| x / length);
    let tilt = open.map(|k| dot(v[k], direction) / length);
    let across = open.map(|k| {
        let along = dot(v[k], direction);
        std::array::from_fn(|i| v[k][i] - along * direction[i])
    });
    if !direction.iter().all(|x| x.is_finite())
        || !tilt.iter().all(|x| x.is_finite())
        || !across.iter().flatten().all(|x| x.is_finite())
    {
        return Err(invalid("ewald.cell", "unrepresentable axial frame"));
    }
    Ok(Line {
        periodic,
        axis,
        open,
        length,
        direction,
        tilt,
        across,
    })
}

/// Axial coordinate in units of the period, wrapped into `[0, 1)`, followed by
/// the Cartesian position across the axis in Bohr. The two open coordinates are
/// never wrapped: sites one open lattice vector apart are distinct.
fn locate(line: &Line, fractional: [f64; 3]) -> Result<[f64; 4]> {
    let f = Lattice::wrap(fractional, line.periodic)?;
    let lift = line.open.map(|k| f[k]);
    let unwrapped = f[line.axis] + (lift[0] * line.tilt[0] + lift[1] * line.tilt[1]);
    if !unwrapped.is_finite() || unwrapped.abs() >= 4_503_599_627_370_496.0 {
        return Err(invalid(
            "cell.fractional",
            "axial wire coordinate requires magnitude below 2^52",
        ));
    }
    let wrapped = unwrapped.rem_euclid(1.0);
    let mut site = [0.0; 4];
    site[0] = if wrapped >= 1.0 || wrapped == 0.0 {
        0.0
    } else {
        wrapped
    };
    for k in 0..3 {
        site[k + 1] = lift[0] * line.across[0][k] + lift[1] * line.across[1][k];
    }
    if !site.iter().all(|x| x.is_finite()) {
        return Err(invalid(
            "cell.fractional",
            "unrepresentable position across the periodic axis",
        ));
    }
    Ok(site)
}

/// Validate the wire-only conditions and bound candidate work, after the shared
/// input checks of the parent module.
pub(super) fn work_plan(ctx: &Ctx, c: &Crystal, charges: &[Charge], s: Settings) -> Result<Work> {
    // A net-charged line has an energy per cell that diverges logarithmically,
    // and no compensating background convention is implemented, so the policy
    // itself is refused.
    if s.charge_policy != ChargePolicy::RequireNeutral {
        return Err(invalid(
            "ewald.charge_policy",
            "the 1d_vacuum boundary supports require_neutral only; no background convention exists for a wire",
        ));
    }
    let _memory = admit(ctx, charges.len(), 64)?;
    let line = line(c)?;
    let mut q = Vec::with_capacity(charges.len());
    for (site, charge) in c.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        locate(&line, site.fractional)?;
        q.push(charge.as_elementary());
    }
    if reduce::sum(&q) != 0. {
        return Err(invalid(
            "ewald.charges",
            "net charge must be exactly zero for the 1d_vacuum boundary",
        ));
    }
    Ok(search(c, &line, s)?.2)
}

// Wavevector k = 2 pi m / L of mode m and the kernel argument x = (k s/2)^2.
fn mode(line: &Line, width: f64, m: i32) -> (f64, f64) {
    let k = TAU * f64::from(m) / line.length;
    let half = 0.5 * k * width;
    (k, half * half)
}

fn included(k: f64, s: Settings) -> bool {
    k * k <= 2.0 * s.reciprocal_cutoff.as_hartree()
}

// Every wavevector inside the cutoff must lie in the validated range of the
// kernel. The kernel argument grows with the mode number and a mode inside the
// cutoff has every lower mode inside it, so two modes decide: the first, and
// the first whose argument exceeds the range. Neither needs the wavevector
// box, so this runs before the image bounds and names the setting at fault
// even where that box would also exceed the image limit. With no mode inside
// the cutoff the kernel is never evaluated.
fn kernel_domain(line: &Line, s: Settings) -> Result<()> {
    let width = s.screening_length.as_bohr();
    let (first, lowest) = mode(line, width, 1);
    if !included(first, s) {
        return Ok(());
    }
    if lowest < X_MIN {
        return Err(invalid(
            "ewald.lengths",
            "the 1d_vacuum boundary requires (pi * screening length / period)^2 >= 1e-12: a screening length below about 3.2e-7 of the period is outside the validated range of the reciprocal kernel",
        ));
    }
    // Estimate of the last mode inside the range, right to within one. Beyond
    // the image limit the wavevector box of any cutoff that reaches past the
    // range is refused by that limit, so the limit decides.
    let estimate = (X_MAX.sqrt() * line.length / (PI * width)).floor();
    if !estimate.is_finite() || estimate > IMAGE_LIMIT + 1.0 {
        return Ok(());
    }
    #[allow(clippy::cast_possible_truncation)] // Checked finite, at most the limit plus one.
    let mut beyond = (estimate as i32).max(1);
    while beyond > 1 && mode(line, width, beyond).1 > X_MAX {
        beyond -= 1;
    }
    while mode(line, width, beyond).1 <= X_MAX {
        beyond += 1;
    }
    if included(mode(line, width, beyond).0, s) {
        return Err(invalid(
            "ewald.controls",
            "the 1d_vacuum boundary requires (k * screening length / 2)^2 <= 700 for every wavevector k inside the reciprocal cutoff: terms beyond are below 1e-304 and outside the validated range of the reciprocal kernel; lower the reciprocal cutoff",
        ));
    }
    Ok(())
}

fn search(c: &Crystal, line: &Line, s: Settings) -> Result<(i32, i32, Work)> {
    kernel_domain(line, s)?;
    // Wrapped axial differences lie in (-1,1), so one image beyond the cutoff
    // in units of the period bounds every image inside the distance sphere.
    let real = bound(s.real_cutoff.as_bohr() / line.length + 1.0)?;
    let reciprocal = bound(line.length / TAU * (2.0 * s.reciprocal_cutoff.as_hartree()).sqrt())?;
    let n = c.sites().len() as u64;
    let pairs = n
        .checked_add(1)
        .and_then(|p| p.checked_mul(n))
        .map(|p| p / 2)
        .ok_or_else(|| unsupported("site pair count overflow"))?;
    let real_trials = images(real)
        .checked_mul(pairs)
        .ok_or_else(|| unsupported("real work overflow"))?;
    // Every reciprocal-box mode visits every unordered site pair, including
    // self. The box counts both signs and zero, as for the other boundaries,
    // although the two signs of a mode are evaluated together.
    let reciprocal_trials = images(reciprocal)
        .checked_mul(pairs)
        .ok_or_else(|| unsupported("reciprocal work overflow"))?;
    if real_trials > s.max_real_trials || reciprocal_trials > s.max_reciprocal_trials {
        return Err(unsupported(
            "candidate work exceeds explicit real or reciprocal trial ceiling",
        ));
    }
    Ok((
        real,
        reciprocal,
        Work {
            real_trials,
            reciprocal_trials,
            real_terms: 0,
            reciprocal_vectors: 0,
        },
    ))
}

/// Finite wire sum. The caller has already run the parent `work_plan`, which
/// includes [`work_plan`] above.
pub(super) fn compute(
    ctx: &Ctx,
    crystal: &Crystal,
    charges: &[Charge],
    settings: Settings,
) -> Result<Calculation> {
    let line = line(crystal)?;
    let (real_bound, reciprocal_bound, mut work) = search(crystal, &line, settings)?;
    let _memory = admit(ctx, charges.len(), 512)?;
    let crystal_hash = crystal.content_hash(ctx)?.to_string();
    let mut positions = Vec::with_capacity(charges.len());
    let mut q = Vec::with_capacity(charges.len());
    let mut q2 = Vec::with_capacity(charges.len());
    for (site, charge) in crystal.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        positions.push(locate(&line, site.fractional)?);
        q.push(charge.as_elementary());
        q2.push(charge.as_elementary() * charge.as_elementary());
    }
    let squares = reduce::sum(&q2);
    // Fixed-size quadrature rule: part of the shared small-allocation allowance.
    let rule = Rule::new();
    let mut force = SlotAccumulator::new(3 * charges.len());
    let real = real_sum(
        ctx, &line, &positions, &q, settings, real_bound, &mut force, &mut work,
    )?;
    let modes = reciprocal_sum(
        ctx,
        &line,
        &rule,
        &positions,
        &q,
        squares,
        settings,
        reciprocal_bound,
        &mut force,
        &mut work,
    )?;
    let s = settings.screening_length.as_bohr();
    let axial = line_sum(ctx, &line, &rule, &positions, &q, s, &mut force)?;
    // The reported reciprocal component is the whole Fourier part: nonzero
    // wavevectors plus the k = 0 line term.
    let reciprocal = reduce::sum(&[modes, axial]);
    let self_energy = -squares / (s * PI.sqrt());
    let total = reduce::sum(&[real, reciprocal, self_energy]);
    if ![real, reciprocal, self_energy, total]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(invalid("ewald.arithmetic", "nonfinite energy"));
    }
    let mut forces = Vec::with_capacity(charges.len());
    for f in force.as_slice().chunks_exact(3) {
        ctx.check_cancelled()?;
        if !f.iter().all(|x| x.is_finite()) {
            return Err(invalid("ewald.arithmetic", "nonfinite force"));
        }
        forces.push([f[0], f[1], f[2]]);
    }
    Ok(Calculation {
        boundary: Boundary::Wire,
        crystal_hash,
        charges: charges.to_vec(),
        settings,
        components: Components {
            real: Energy::hartree(real),
            reciprocal: Energy::hartree(reciprocal),
            self_correction: Energy::hartree(self_energy),
            background: Energy::hartree(0.0),
            total: Energy::hartree(total),
        },
        forces,
        // No cell derivative is implemented for this boundary; none is reported.
        stress: None,
        work,
        // No truncation bound is derived for this boundary; none is reported.
        truncation_bound: Err(BOUND_REFUSAL),
    })
}

// Separation of a pair across the axis and its square in screening lengths.
fn offset(a: &[f64; 4], b: &[f64; 4], width: f64) -> ([f64; 3], f64) {
    let across: [f64; 3] = std::array::from_fn(|k| a[k + 1] - b[k + 1]);
    let reduced = norm(across) / width;
    (across, reduced * reduced)
}

#[allow(clippy::too_many_arguments)] // Shared admitted workspaces and explicit finite-sum controls.
fn real_sum(
    ctx: &Ctx,
    line: &Line,
    p: &[[f64; 4]],
    q: &[f64],
    s: Settings,
    b: i32,
    force: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut trial = 0_usize;
    for i in 0..q.len() {
        for j in i..q.len() {
            let delta = p[i][0] - p[j][0];
            let across: [f64; 3] = std::array::from_fn(|k| p[i][k + 1] - p[j][k + 1]);
            for x in -b..=b {
                ctx.check_cancelled()?;
                let slot = trial % 256;
                trial = (trial + 1) % 256;
                if i == j && x == 0 {
                    continue;
                }
                let along = (delta + f64::from(x)) * line.length;
                let r: [f64; 3] = std::array::from_fn(|k| along * line.direction[k] + across[k]);
                let distance = norm(r);
                if !distance.is_finite() {
                    return Err(invalid("cell.cartesian", "unrepresentable image distance"));
                }
                if distance > s.real_cutoff.as_bohr() {
                    continue;
                }
                if distance < 1e-12 {
                    return Err(invalid(
                        "ewald.sites",
                        "coincident or unresolved periodic sites (distance below 1e-12 Bohr)",
                    ));
                }
                let (potential, radial_force) =
                    screened_radial(distance, s.screening_length.as_bohr());
                let pair = q[i] * q[j];
                energy.add(
                    slot,
                    if i == j {
                        0.5 * pair * potential
                    } else {
                        pair * potential
                    },
                );
                work.real_terms += 1;
                if i != j {
                    let scale = pair * radial_force;
                    for (axis, rv) in r.into_iter().enumerate() {
                        force.add(3 * i + axis, scale * rv);
                        force.add(3 * j + axis, -scale * rv);
                    }
                }
            }
        }
    }
    Ok(energy.total())
}

#[allow(clippy::too_many_arguments)] // Reuse admitted storage; no per-mode field allocations.
fn reciprocal_sum(
    ctx: &Ctx,
    line: &Line,
    rule: &Rule,
    p: &[[f64; 4]],
    q: &[f64],
    squares: f64,
    s: Settings,
    b: i32,
    force: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut term = 0_usize;
    let width = s.screening_length.as_bohr();
    // Both signs of a mode: (1/L) sum over ordered pairs is (2/L) per unordered pair.
    let scale = 2.0 / line.length;
    for m in 1..=b {
        ctx.check_cancelled()?;
        let (k, x) = mode(line, width, m);
        if !included(k, s) {
            continue;
        }
        // Self pairs lie on the axis of their own images and have unit cosine:
        // K(x, 0) = E1(x), with half the weight of an unordered pair.
        let (own, _) = kernel(rule, x, 0.0)?;
        energy.add(term, 0.5 * scale * own * squares);
        term = (term + 1) % 256;
        work.reciprocal_vectors += 2;
        for i in 0..q.len() {
            for j in i + 1..q.len() {
                ctx.check_cancelled()?;
                let turns = f64::from(m) * (p[i][0] - p[j][0]);
                let (sin, cos) = (TAU * turns.rem_euclid(1.0)).sin_cos();
                let (across, y) = offset(&p[i], &p[j], width);
                let (value, slope) = kernel(rule, x, y)?;
                let pair = scale * q[i] * q[j];
                energy.add(term, pair * cos * value);
                term = (term + 1) % 256;
                // dK/dy = -slope and dy/d(rho vector) = 2 rho / s^2.
                let axial = pair * k * sin * value;
                let radial = pair * cos * slope * 2.0 / (width * width);
                for (axis, (along, rho)) in line.direction.into_iter().zip(across).enumerate() {
                    let value = axial * along + radial * rho;
                    force.add(3 * i + axis, value);
                    force.add(3 * j + axis, -value);
                }
            }
        }
    }
    Ok(energy.total())
}

// The k = 0 term: the interaction of the axially averaged (line) charges. Self
// pairs have rho = 0 and Ein(0) = 0.
fn line_sum(
    ctx: &Ctx,
    line: &Line,
    rule: &Rule,
    p: &[[f64; 4]],
    q: &[f64],
    width: f64,
    force: &mut SlotAccumulator,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut term = 0_usize;
    for i in 0..q.len() {
        for j in i + 1..q.len() {
            ctx.check_cancelled()?;
            let (across, y) = offset(&p[i], &p[j], width);
            let pair = q[i] * q[j] / line.length;
            energy.add(term, -pair * ein(rule, y)?);
            term = (term + 1) % 256;
            let radial = pair * ein_slope(y) * 2.0 / (width * width);
            for (axis, rho) in across.into_iter().enumerate() {
                force.add(3 * i + axis, radial * rho);
                force.add(3 * j + axis, -radial * rho);
            }
        }
    }
    Ok(energy.total())
}

fn images(b: i32) -> u64 {
    (2 * i64::from(b) + 1).unsigned_abs()
}

fn outside() -> QError {
    unsupported("1d_vacuum reciprocal kernel argument outside its validated range")
}

/// Gauss-Legendre rule on `[-1, 1]`, generated natively: Newton iteration on
/// the Legendre polynomial from the Chebyshev-like first guess, a fixed number
/// of steps for the positive roots, which are then mirrored.
struct Rule {
    nodes: [f64; POINTS],
    weights: [f64; POINTS],
}

impl Rule {
    fn new() -> Self {
        let mut nodes = [0.0; POINTS];
        let mut weights = [0.0; POINTS];
        for i in 0..POINTS / 2 {
            let mut x = (PI * (i as f64 + 0.75) / (POINTS as f64 + 0.5)).cos();
            for _ in 0..NEWTON_STEPS {
                let (value, derivative) = legendre(x);
                x -= value / derivative;
            }
            let (_, derivative) = legendre(x);
            let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
            (nodes[i], nodes[POINTS - 1 - i]) = (-x, x);
            (weights[i], weights[POINTS - 1 - i]) = (weight, weight);
        }
        Self { nodes, weights }
    }
}

// Legendre polynomial of degree `POINTS` and its derivative by the three-term
// recurrence, for |x| < 1.
fn legendre(x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    for k in 2..=POINTS {
        let k = k as f64;
        let next = ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k;
        previous = current;
        current = next;
    }
    let n = POINTS as f64;
    (current, n * (x * current - previous) / (x * x - 1.0))
}

/// `K(x, y) = int_1^inf exp(-x t - y/t) dt/t` and
/// `-dK/dy = int_1^inf exp(-x t - y/t) dt/t^2`, for `1e-12 <= x <= 700` and
/// `y >= 0`, with the number of panels used.
///
/// In `w = ln t` the integrand is `exp(-phi(w))` on `[0, inf)` with
/// `phi = x e^w + y e^-w`: entire, and bounded by one in the strip
/// `|Im w| < pi/2`. It has three regimes that a single fixed rule cannot
/// resolve together. Where `phi` is small it is a plateau whose length grows
/// like `ln(1/x)`: the ordinary case of a screening length well below the
/// period. Around the stationary point `w* = ln(y/x)/2`, present when `y > x`,
/// it is a Gaussian of width `1/sqrt(z)`, `z = 2 sqrt(xy)`. Beyond, it falls
/// like `exp(-x e^w)`. In the coordinate `v = sqrt(x) e^{w/2} - sqrt(y) e^{-w/2}`
/// the exponent is exactly `z + v^2` and `dw/dv = 2/sqrt(v^2 + 2z)`, so
///
/// ```text
/// K(x, y) = 2 e^-z int_{sqrt(x) - sqrt(y)}^inf e^{-v^2} dv / sqrt(v^2 + 2z)
/// ```
///
/// and the three regimes are told apart by `v` alone. The path is cut into
/// panels, each integrated in `w` with one 16-point Gauss-Legendre rule, and a
/// panel ends where the first of three limits is reached: one unit of `w`
/// (the plateau and the distance pi/2 to where the integrand stops being
/// bounded), one unit of `v` (the Gaussian), six units of the exponent (the
/// tails). The path starts at `t = 1`, or 42 units of exponent before the
/// stationary point if that is later, and ends 42 units of exponent beyond the
/// smallest exponent on it, where the integrand is e^-42 of its largest value.
/// All terms are positive, so nothing cancels. If the smallest exponent on the
/// path exceeds 700, both integrals are below 1e-304 and are returned as zero.
///
/// With the stationary point on the path the second integral is the first over
/// about `sqrt(y/x)`. For sites far across the axis it therefore falls below
/// the smallest normal number, 2.2e-308, while the first has neither done so
/// nor been replaced by zero. It is then a subnormal number: right to some
/// tens of the subnormal spacing 4.9e-324, with no relative precision.
///
/// The derivative with respect to either argument is carried by the scalar:
/// the panels depend on the values only, which is exact because the limits of
/// the integral do not depend on `x` or `y`.
///
/// # Errors
/// Refuses `x` outside `1e-12..=700` and negative or undefined `y`.
fn integrate<R: Real>(rule: &Rule, x: R, y: R) -> Result<(R, R, u32)> {
    let (xv, yv) = (x.value(), y.value());
    if !(X_MIN..=X_MAX).contains(&xv) || yv.is_nan() || yv < 0.0 {
        return Err(outside());
    }
    let (root_x, root_y) = (xv.sqrt(), yv.sqrt());
    // Exponent at the stationary point, formed without the product x y.
    let saddle = 2.0 * root_x * root_y;
    // v at t = 1; negative exactly when the stationary point is on the path.
    let start = root_x - root_y;
    let floor = if start < 0.0 { saddle } else { xv + yv };
    if floor > FLOOR_MAX {
        return Ok((R::ZERO, R::ZERO, 0));
    }
    // The two expressions of w(v) agree; each avoids the difference that
    // cancels on its side of the stationary point.
    let to_w = |v: f64| {
        let r = (v * v + 2.0 * saddle).sqrt();
        if v >= 0.0 {
            2.0 * ((v + r) / (2.0 * root_x)).ln()
        } else {
            2.0 * (2.0 * root_y / (r - v)).ln()
        }
    };
    let to_v = |w: f64| {
        let p = (0.5 * w).exp();
        root_x * p - root_y / p
    };
    let reach = TAIL.sqrt();
    let (mut v, mut w) = if start < -reach {
        (-reach, to_w(-reach))
    } else {
        (start, 0.0)
    };
    let end = (start.max(0.0).powi(2) + TAIL).sqrt();
    let (mut value, mut slope) = (R::ZERO, R::ZERO);
    let mut panels = 0;
    while v < end {
        if panels == MAX_PANELS {
            return Err(outside());
        }
        panels += 1;
        let exponent = if v >= 0.0 {
            (v * v + EXPONENT_STEP).sqrt()
        } else {
            -(v * v - EXPONENT_STEP).max(0.0).sqrt()
        };
        let mut next = (v + V_STEP).min(exponent).min(end);
        let mut upper = to_w(next);
        if upper > w + W_STEP {
            upper = w + W_STEP;
            next = to_v(upper);
        }
        if upper > w {
            let (half, centre) = (0.5 * (upper - w), 0.5 * (upper + w));
            for (node, weight) in rule.nodes.iter().zip(rule.weights) {
                let p = R::from_f64((centre + half * node).exp());
                let term = (-(x * p + y / p)).exp() * R::from_f64(half * weight);
                value += term;
                slope += term / p;
            }
        }
        w = upper;
        v = next;
    }
    Ok((value, slope, panels))
}

/// [`integrate`] without the panel count.
fn kernel<R: Real>(rule: &Rule, x: R, y: R) -> Result<(R, R)> {
    let (value, slope, _) = integrate(rule, x, y)?;
    Ok((value, slope))
}

/// `Ein(t) = int_0^t (1 - e^-u) du/u = gamma + ln t + E1(t)` for `t >= 0`: the
/// power series up to one, where the three terms of the closed form cancel,
/// and the closed form beyond, where all three are positive. `E1(t) = K(t, 0)`
/// comes from [`integrate`]; beyond 700 it is below 1e-306 and is dropped.
///
/// # Errors
/// Refuses a negative or undefined argument.
fn ein<R: Real>(rule: &Rule, t: R) -> Result<R> {
    let tv = t.value();
    if tv.is_nan() || tv < 0.0 {
        return Err(outside());
    }
    if tv <= EIN_SERIES_MAX {
        // sum_{n >= 1} (-1)^{n+1} t^n / (n n!), a fixed number of terms.
        let mut power = t;
        let mut sum = t;
        for n in 2..=EIN_TERMS {
            let n = f64::from(n);
            power *= -t / R::from_f64(n);
            sum += power / R::from_f64(n);
        }
        return Ok(sum);
    }
    let tail = if tv <= X_MAX {
        kernel(rule, t, R::ZERO)?.0
    } else {
        R::ZERO
    };
    Ok(R::from_f64(EULER_GAMMA) + t.ln() + tail)
}

// dEin/dt = (1 - e^-t)/t, with its limit one at zero.
fn ein_slope(t: f64) -> f64 {
    if t == 0.0 { 1.0 } else { -(-t).exp_m1() / t }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    /// Compensated accumulator for the reference sums.
    #[derive(Default, Clone, Copy)]
    struct Neumaier {
        sum: f64,
        carry: f64,
    }
    impl Neumaier {
        fn add(&mut self, x: f64) {
            let t = self.sum + x;
            self.carry += if self.sum.abs() >= x.abs() {
                (self.sum - t) + x
            } else {
                (x - t) + self.sum
            };
            self.sum = t;
        }
        fn value(self) -> f64 {
            self.sum + self.carry
        }
    }

    // Independent reference quadrature: the trapezoid rule after a change of
    // variable that clusters points at the ends of the interval, where the
    // rule converges exponentially for an analytic integrand. Nothing is
    // shared with the panels, the Gauss-Legendre rule or the coordinate v.

    // int_lower^inf f(w) dw with w = lower + ln(1 + e^u): exponential
    // clustering at the lower end and unit spacing far out. `f` returns `None`
    // once it has underflowed for good.
    fn half_line(f: &dyn Fn(f64) -> Option<f64>, lower: f64, h: f64) -> f64 {
        let mut total = Neumaier::default();
        #[allow(clippy::cast_possible_truncation)] // Small test index.
        let mut index = (-40.0 / h).round() as i64;
        loop {
            let u = index as f64 * h;
            let offset = if u < 30.0 { u.exp().ln_1p() } else { u };
            let Some(value) = f(lower + offset) else {
                break;
            };
            total.add(value / (1.0 + (-u).exp()));
            index += 1;
        }
        total.value() * h
    }

    // int_0^upper f(w) dw by the tanh-sinh rule, w = upper/(1 + e^{-pi sinh u}).
    fn tanh_sinh(f: &dyn Fn(f64) -> Option<f64>, upper: f64, h: f64) -> f64 {
        let mut total = Neumaier::default();
        #[allow(clippy::cast_possible_truncation)] // Small test index.
        let steps = (3.5 / h).round() as i64;
        for index in -steps..=steps {
            let u = index as f64 * h;
            let q = (-PI * u.sinh()).exp();
            let w = upper / (1.0 + q);
            let jacobian = upper * PI * u.cosh() * q / ((1.0 + q) * (1.0 + q));
            total.add(f(w).unwrap_or(0.0) * jacobian);
        }
        total.value() * h
    }

    // Halve the step until three successive values agree: the convergence
    // check of the reference. Two agreeing values are not enough, because a
    // feature the points do not yet resolve leaves both wrong by the same amount.
    fn converged(rule: &dyn Fn(f64) -> f64) -> f64 {
        let mut h = 0.5;
        let mut values = Vec::new();
        for _ in 0..14 {
            values.push(rule(h));
            if let [.., a, b, c] = values[..]
                && (c - b).abs() <= 5e-15 * c.abs()
                && (b - a).abs() <= 5e-15 * c.abs()
            {
                return c;
            }
            h *= 0.5;
        }
        panic!("reference quadrature did not converge: {values:?}");
    }

    // The defining integral int_1^inf exp(-x t - y/t) t^{-1-power} dt, written
    // in w = ln t and split at the stationary point of the exponent.
    fn reference(x: f64, y: f64, power: f64) -> f64 {
        scaled_reference(x, y, power, 0.0)
    }

    // The same integral times e^shift, with the shift taken inside the
    // exponent: for values so small that the unscaled terms would be subnormal.
    fn scaled_reference(x: f64, y: f64, power: f64, shift: f64) -> f64 {
        let f = move |w: f64| {
            let p = w.exp();
            let exponent = x * p + y / p - shift;
            (x * p - shift <= 745.0).then(|| (-exponent - power * w).exp())
        };
        let split = if y > x { 0.5 * (y / x).ln() } else { 0.0 };
        converged(&|h| {
            let below = if split > 0.0 {
                tanh_sinh(&f, split, h)
            } else {
                0.0
            };
            below + half_line(&f, split, h)
        })
    }

    // E_n(x) by the continued fraction of Abramowitz and Stegun 5.1.22 in its
    // even form, evaluated bottom-up; for x >= 1.
    fn exponential_integral_fraction(n: u32, x: f64) -> f64 {
        let n = f64::from(n);
        let mut tail = 0.0;
        for level in (1..=400).rev() {
            let level = f64::from(level);
            tail = -level * (n - 1.0 + level) / (x + n + 2.0 * level + tail);
        }
        (-x).exp() / (x + n + tail)
    }

    // E1(x) = -gamma - ln x - sum_{k>=1} (-x)^k/(k k!), for x <= 2.
    fn exponential_integral_series(x: f64) -> f64 {
        let mut power = 1.0;
        let mut sum = Neumaier::default();
        for k in 1..=60 {
            let k = f64::from(k);
            power *= -x / k;
            sum.add(-power / k);
        }
        -EULER_GAMMA - x.ln() + sum.value()
    }

    // Modified Bessel function K0 by its ascending series, for z <= 2.
    fn bessel_k0_series(z: f64) -> f64 {
        let quarter = 0.25 * z * z;
        let (mut term, mut harmonic) = (1.0, 0.0);
        let (mut i0, mut rest) = (1.0, 0.0);
        for k in 1..=40 {
            let k = f64::from(k);
            term *= quarter / (k * k);
            harmonic += 1.0 / k;
            i0 += term;
            rest += term * harmonic;
        }
        -((0.5 * z).ln() + EULER_GAMMA) * i0 + rest
    }

    // K0 by its asymptotic expansion, for z >= 30, where the terms fall below
    // 1e-17 long before they start to grow at k = 2z.
    fn bessel_k0_asymptotic(z: f64) -> f64 {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..=30 {
            let k = f64::from(k);
            term *= -(2.0 * k - 1.0) * (2.0 * k - 1.0) / (8.0 * k * z);
            sum += term;
        }
        (PI / (2.0 * z)).sqrt() * (-z).exp() * sum
    }

    fn bessel_k0(z: f64) -> f64 {
        assert!(z <= 2.0 || z >= 30.0, "no closed reference for z = {z}");
        if z <= 2.0 {
            bessel_k0_series(z)
        } else {
            bessel_k0_asymptotic(z)
        }
    }

    // Smallest exponent on the integration path: the result is of order e^-floor.
    fn floor(x: f64, y: f64) -> f64 {
        if y > x {
            2.0 * x.sqrt() * y.sqrt()
        } else {
            x + y
        }
    }

    #[test]
    fn native_gauss_legendre_rule_is_exact_through_degree_thirty_one() {
        let rule = Rule::new();
        for (i, (node, weight)) in rule.nodes.iter().zip(rule.weights).enumerate() {
            assert!(*node > -1.0 && *node < 1.0 && weight > 0.0);
            assert_eq!(node.to_bits(), (-rule.nodes[POINTS - 1 - i]).to_bits());
            assert_eq!(weight.to_bits(), rule.weights[POINTS - 1 - i].to_bits());
            if i > 0 {
                assert!(*node > rule.nodes[i - 1]);
            }
            // Each node is a root of the Legendre polynomial to rounding.
            assert!(legendre(*node).0.abs() < 1e-13, "{node}");
        }
        // Published 16-point values of the outermost and innermost positive
        // nodes and weights (Abramowitz and Stegun table 25.4).
        assert!((rule.nodes[15] - 0.989_400_934_991_649_9).abs() < 4e-16);
        assert!((rule.weights[15] - 0.027_152_459_411_754_1).abs() < 4e-16);
        assert!((rule.nodes[8] - 0.095_012_509_837_637_4).abs() < 4e-16);
        assert!((rule.weights[8] - 0.189_450_610_455_068_5).abs() < 4e-16);
        // Exactness: int_-1^1 x^n dx = 2/(n+1) for even n and zero for odd n,
        // for every degree a 16-point rule integrates exactly.
        for degree in 0..=31_i32 {
            let mut sum = Neumaier::default();
            for (node, weight) in rule.nodes.iter().zip(rule.weights) {
                sum.add(weight * node.powi(degree));
            }
            let exact = if degree % 2 == 0 {
                2.0 / f64::from(degree + 1)
            } else {
                0.0
            };
            assert!((sum.value() - exact).abs() < 1e-15, "degree {degree}");
        }
        // Degree 32 is not exact: the rule has the order it claims and no more.
        let mut sum = 0.0;
        for (node, weight) in rule.nodes.iter().zip(rule.weights) {
            sum += weight * node.powi(32);
        }
        assert!((sum - 2.0 / 33.0).abs() > 1e-12);
    }

    #[test]
    fn kernel_matches_direct_quadrature_of_the_defining_integral_over_twenty_decades() {
        // x from 1e-12 to 700 and y from 0 and 1e-12 to 1e8 in half decades:
        // every regime of the integrand, including a screening length 3.2e-7
        // of the period (x = 1e-12), sites on a common axis (y = 0),
        // sites ten thousand screening lengths apart (y = 1e8), the stationary
        // point at the start of the path (x = y) and far inside it.
        let rule = Rule::new();
        let mut first: Vec<f64> = (-24..=5)
            .map(|k| 10.0_f64.powf(0.5 * f64::from(k)).max(X_MIN))
            .collect();
        first.push(X_MAX);
        let mut second = vec![0.0];
        second.extend((-24..=16).map(|k| 10.0_f64.powf(0.5 * f64::from(k))));
        let (mut worst, mut at) = (0.0_f64, (0.0, 0.0, 0.0));
        let (mut most, mut compared) = (0, 0);
        for &x in &first {
            for &y in &second {
                let (value, slope, panels) = integrate(&rule, x, y).unwrap();
                most = most.max(panels);
                let floor = floor(x, y);
                if floor > FLOOR_MAX {
                    // Below 1e-304: exact zeros, checked against bounds below.
                    assert_eq!((value, slope, panels), (0.0, 0.0, 0));
                    continue;
                }
                assert!(value > 0.0 && slope > 0.0 && slope <= value, "{x} {y}");
                if floor > 650.0 {
                    // The reference itself underflows here.
                    continue;
                }
                compared += 1;
                for (power, ours) in [(0.0, value), (1.0, slope)] {
                    let exact = reference(x, y, power);
                    // The result is of order e^-floor, and an exponent carries
                    // a rounding of relative size epsilon, so the attainable
                    // relative accuracy falls in proportion to the floor.
                    let error = (ours - exact).abs() / (exact * (1.0 + floor));
                    if error > worst {
                        (worst, at) = (error, (x, y, power));
                    }
                }
            }
        }
        // The number of pairs the documentation quotes.
        assert_eq!(compared, 1194);
        // Measured 2.6e-15 with this reference, whose own noise is of that size.
        assert!(worst <= 1e-14, "{worst:e} at {at:?}");
        // The cost is bounded: the longest path, a plateau of ln(1/x) units
        // before the Gaussian and the tail, takes 40 panels of 16 points. The
        // documentation and the capability listing quote this figure.
        assert_eq!(most, 40);
    }

    #[test]
    fn kernel_matches_direct_quadrature_off_the_grid_and_across_each_change_of_rule() {
        // The half-decade grid above meets the branches of the evaluation only
        // at x = y. Here each branch is straddled, and the rest of the range is
        // sampled away from round arguments.
        let rule = Rule::new();
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        // The stationary point enters the path at y = x.
        for x in [1e-12, 1e-9, 1e-3, 0.5, 30.0, 300.0] {
            for shift in [-1e-3, -1e-9, 1e-9, 1e-3] {
                pairs.push((x, x * (1.0 + shift)));
            }
        }
        // The path starts 42 units of exponent before the stationary point
        // from sqrt(y) - sqrt(x) = sqrt(42) upward.
        for x in [1e-12, 1e-5, 0.3, 4.0, 30.0] {
            for shift in [-1e-2, -1e-6, 1e-6, 1e-2] {
                let root = x.sqrt() + TAIL.sqrt() * (1.0 + shift);
                pairs.push((x, root * root));
            }
        }
        // Both ends of the admitted range. At the lower end, on and off the
        // axis; at the upper end only the value on the axis has not vanished.
        for y in [0.0, 3e-7, 0.02, 1.7, 44.0, 6e4, 2.3e9] {
            pairs.push((X_MIN, y));
        }
        pairs.extend([(X_MAX, 0.0), (X_MAX, 3e-7)]);
        // Values of order e^-600 to e^-700, the smallest that are not replaced
        // by zero, with the stationary point on the path and off it.
        pairs.extend([(310.0, 305.0), (640.0, 3.0), (2.7e-3, 3.4e7), (17.0, 5.9e3)]);
        pairs.extend([(345.0, 352.0), (662.0, 37.0), (1e-2, 1.2e7), (41.0, 2.9e3)]);
        // A fixed scatter, uniform in ln x over the whole admitted range and in
        // ln y from 1e-13 to 1e9 (the SplitMix64 sequence from a fixed seed).
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            // The top 53 bits, exact in a double, as a number in [0, 1).
            ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0
        };
        for _ in 0..400 {
            let x = (X_MIN.ln() + uniform() * (X_MAX.ln() - X_MIN.ln())).exp();
            let y = (1e-13_f64.ln() + uniform() * (1e9_f64.ln() - 1e-13_f64.ln())).exp();
            pairs.push((x.clamp(X_MIN, X_MAX), y));
        }
        let (mut worst, mut at) = (0.0_f64, (0.0, 0.0, 0.0));
        let (mut compared, mut inside, mut cut, mut most) = (0, 0, 0, 0);
        let (mut tiny, mut vanished) = (0, 0);
        for &(x, y) in &pairs {
            let (value, slope, panels) = integrate(&rule, x, y).unwrap();
            most = most.max(panels);
            let floor = floor(x, y);
            if floor > FLOOR_MAX {
                // Below 1e-304: exact zeros, whose bounds the refusal test checks.
                assert_eq!((value, slope, panels), (0.0, 0.0, 0));
                vanished += 1;
                continue;
            }
            compared += 1;
            inside += u32::from(y > x);
            cut += u32::from(y.sqrt() - x.sqrt() > TAIL.sqrt());
            // Beyond e^-600 the terms of the reference would be subnormal, so
            // both sides are compared times e^floor: one more rounding on our
            // side, and a shift of the exponent inside the reference.
            let shift = if floor > 600.0 { floor } else { 0.0 };
            tiny += u32::from(shift > 0.0);
            for (power, ours) in [(0.0, value), (1.0, slope)] {
                let exact = scaled_reference(x, y, power, shift);
                let error = (ours * shift.exp() - exact).abs() / (exact * (1.0 + floor));
                if error > worst {
                    (worst, at) = (error, (x, y, power));
                }
            }
        }
        // The numbers of pairs the documentation quotes.
        assert_eq!((compared, vanished), (434, 27));
        // Every branch is populated.
        assert!(inside > 100 && compared - inside > 100, "{inside}");
        assert!(cut > 40, "{cut}");
        assert!(tiny >= 8 && vanished > 10, "{tiny} {vanished}");
        // Measured 2.9e-15 over 434 pairs, the size of the rounding of a plain
        // sum of five hundred positive terms.
        assert!(worst <= 1e-14, "{worst:e} at {at:?}");
        // No longer a path than on the grid: 40 panels here too.
        assert_eq!(most, 40);
    }

    #[test]
    fn kernel_matches_direct_quadrature_for_sites_far_across_the_axis() {
        // The two sweeps above stop at y = 1e8 and 2.3e9. A screening length
        // one ten-thousandth of the period with sites five periods apart across
        // the axis already gives y = 2.5e9, and the kernel has not vanished
        // there: at the lower end of x it survives up to y = 1.2e17. Here y
        // runs from 3e8 to 1e18, over every x at which a value is left. The
        // stationary point is far inside every such path, which starts 42
        // units of exponent before it.
        let rule = Rule::new();
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        // Half decades of both arguments: x up to 1e-3, beyond which nothing
        // is left at such y, and y from 3e8.
        for i in -24..=-6 {
            for j in 17..=36 {
                let x = 10.0_f64.powf(0.5 * f64::from(i)).max(X_MIN);
                pairs.push((x, 10.0_f64.powf(0.5 * f64::from(j))));
            }
        }
        // Ordinary settings: (pi m s/L)^2 against (rho/s)^2 for a screening
        // length 1e-4 and 1e-5 of the period and sites a few periods apart.
        pairs.extend([(1e-7, 2.5e9), (4e-7, 2.5e9), (1e-9, 1e11), (4.9e-8, 1e11)]);
        pairs.extend([(1e-12, 1e15), (1e-7, 1e12), (1e-4, 3e9)]);
        // The last values that are not replaced by zero, and the first that are.
        pairs.extend([
            (X_MIN, 1.2e17),
            (X_MIN, 1.3e17),
            (3e-10, 4e14),
            (3e-10, 4.2e14),
        ]);
        // Smallest exponents of 660, 680 and 693 along the range of x: the
        // derivative integral is subnormal in most of these, as told below.
        for x in [1e-12, 1e-11, 1e-9, 1e-6, 1e-4] {
            pairs.extend([(x, 1.089e5 / x), (x, 1.156e5 / x), (x, 1.2e5 / x)]);
        }
        // A fixed scatter (the SplitMix64 sequence from a second fixed seed):
        // y uniform in ln y from 1e9 to 1e18 and x uniform in ln x from the
        // lower end of its range to where the smallest exponent is 1400.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            // The top 53 bits, exact in a double, as a number in [0, 1).
            ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0
        };
        for _ in 0..300 {
            let y = (1e9_f64.ln() + uniform() * (1e18_f64.ln() - 1e9_f64.ln())).exp();
            let upper = (4.9e5 / y).clamp(X_MIN, X_MAX);
            let x = (X_MIN.ln() + uniform() * (upper.ln() - X_MIN.ln())).exp();
            pairs.push((x.clamp(X_MIN, X_MAX), y));
        }
        let (mut worst, mut at) = (0.0_f64, (0.0, 0.0, 0.0));
        let (mut compared, mut tiny, mut vanished, mut most) = (0, 0, 0, 0);
        let (mut subnormal, mut coarsest) = (0, 0.0_f64);
        let mut largest = 0.0_f64;
        // Spacing of the subnormal numbers, 4.9e-324.
        let spacing = f64::from_bits(1);
        for &(x, y) in &pairs {
            let (value, slope, panels) = integrate(&rule, x, y).unwrap();
            most = most.max(panels);
            let floor = floor(x, y);
            if floor > FLOOR_MAX {
                assert_eq!((value, slope, panels), (0.0, 0.0, 0));
                vanished += 1;
                continue;
            }
            // Every path here starts short of t = 1.
            assert!(y.sqrt() - x.sqrt() > TAIL.sqrt());
            assert!(value > 0.0 && slope > 0.0 && slope <= value, "{x} {y}");
            // The kernel itself is never subnormal: it is at least of order
            // e^-700/sqrt(700) where it is not replaced by zero.
            assert!(value.is_normal(), "{x} {y}: {value:e}");
            compared += 1;
            largest = largest.max(y);
            // As in the sweep above: beyond e^-600 both sides are compared
            // times e^floor, with the shift inside the reference's exponent.
            let shift = if floor > 600.0 { floor } else { 0.0 };
            tiny += u32::from(shift > 0.0);
            for (power, ours) in [(0.0, value), (1.0, slope)] {
                let exact = scaled_reference(x, y, power, shift);
                let difference = (ours * shift.exp() - exact).abs();
                if ours.is_normal() {
                    let error = difference / (exact * (1.0 + floor));
                    if error > worst {
                        (worst, at) = (error, (x, y, power));
                    }
                } else {
                    // The derivative integral is the kernel over about
                    // sqrt(y/x), up to 3.5e14 here, and falls below the
                    // smallest normal number 2.2e-308 before the kernel
                    // vanishes. A subnormal number has no relative precision:
                    // it is held to a count of subnormal spacings instead.
                    assert!(shift > 0.0 && power > 0.5, "{x} {y}");
                    subnormal += 1;
                    coarsest = coarsest.max(difference / (spacing * shift.exp()));
                }
            }
        }
        // The numbers of pairs the documentation quotes: 405 compared up to
        // y = 1.2e17, the largest at which any value is left, and 301 exact
        // zeros beyond.
        assert_eq!((compared, vanished), (405, 301));
        assert!(largest >= 1.2e17, "{largest:e}");
        assert!(tiny >= 40, "{tiny}");
        // Measured 1.9e-15 over the normal values.
        assert!(worst <= 1e-14, "{worst:e} at {at:?}");
        // Twelve derivative integrals are subnormal. Measured 31 spacings; a
        // rounding of one spacing at each of the 16 points of 24 panels would
        // be 384.
        assert_eq!(subnormal, 12);
        assert!(coarsest <= 384.0, "{coarsest}");
        // The plateau is cut off by the start of the path: 24 panels at most.
        assert_eq!(most, 24);
    }

    #[test]
    fn kernel_on_the_axis_is_the_exponential_integral() {
        let rule = Rule::new();
        // E1 by its series up to 2 and its continued fraction from 1: two
        // further algorithms, agreeing with each other where they overlap.
        for x in [1.0, 1.3, 2.0] {
            let (series, fraction) = (
                exponential_integral_series(x),
                exponential_integral_fraction(1, x),
            );
            assert!((series - fraction).abs() <= 4e-15 * fraction, "{x}");
        }
        assert!((exponential_integral_fraction(1, 1.0) - 0.219_383_934_395_520_3).abs() < 4e-16);
        // Half decades from the lower end of the range, then the upper end,
        // where both values are of order e^-700.
        let mut arguments: Vec<f64> = (-24..=5)
            .map(|k| 10.0_f64.powf(0.5 * f64::from(k)).max(X_MIN))
            .collect();
        arguments.extend([500.0, X_MAX]);
        for x in arguments {
            let (value, slope) = kernel(&rule, x, 0.0).unwrap();
            let (e1, e2) = if x <= 1.0 {
                let e1 = exponential_integral_series(x);
                (e1, (-x).exp() - x * e1)
            } else {
                (
                    exponential_integral_fraction(1, x),
                    exponential_integral_fraction(2, x),
                )
            };
            assert!(
                (value - e1).abs() <= 4e-15 * (1.0 + x) * e1,
                "{x}: {value} {e1}"
            );
            assert!(
                (slope - e2).abs() <= 4e-15 * (1.0 + x) * e2,
                "{x}: {slope} {e2}"
            );
        }
    }

    #[test]
    fn kernel_on_the_diagonal_is_the_bessel_function_and_the_two_halves_add_up() {
        let rule = Rule::new();
        // The two references meet published values.
        assert!((bessel_k0_series(1.0) - 0.421_024_438_240_708_3).abs() < 4e-16);
        assert!((bessel_k0_asymptotic(30.0) - 2.132_477_496_463_056e-14).abs() < 2e-28);
        // K(x, x) = K0(2x): the path starts on the stationary point.
        for x in [1e-9, 1e-6, 1e-3, 0.03, 0.4, 1.0, 15.0, 40.0, 100.0, 300.0] {
            let (value, _) = kernel(&rule, x, x).unwrap();
            let exact = bessel_k0(2.0 * x);
            assert!(
                (value - exact).abs() <= 4e-15 * (1.0 + 2.0 * x) * exact,
                "{x}: {value} {exact}"
            );
        }
        // K(x, y) + K(y, x) = 2 K0(2 sqrt(xy)): t -> 1/t maps one integral onto
        // the part of the other below t = 1. The first member has the
        // stationary point inside its path, the second does not.
        for (x, y) in [
            (1e-6, 3.0),
            (1e-3, 50.0),
            (0.3, 2.0),
            (1e-4, 1.5e-4),
            (1e-12, 650.0),
            (2.0, 200.0),
            (40.0, 45.0),
            (5.0, 300.0),
            (150.0, 690.0),
        ] {
            let z = 2.0 * (x * y).sqrt();
            let (inside, _) = kernel(&rule, x, y).unwrap();
            let (outside, _) = kernel(&rule, y, x).unwrap();
            let exact = 2.0 * bessel_k0(z);
            assert!(inside >= outside, "{x} {y}");
            assert!(
                (inside + outside - exact).abs() <= 4e-15 * (1.0 + z) * exact,
                "{x} {y}: {} {exact}",
                inside + outside
            );
        }
    }

    #[test]
    fn slope_is_the_derivative_carried_by_the_scalar() {
        let rule = Rule::new();
        for (x, y) in [
            (1e-9, 0.0),
            (1e-6, 2.0),
            (3e-3, 400.0),
            (0.2, 0.2),
            (0.7, 30.0),
            (4.0, 1e-3),
            (25.0, 60.0),
            (300.0, 1.0),
        ] {
            let (value, slope) = kernel(&rule, x, y).unwrap();
            // With respect to y: -dK/dy is the second integral.
            let (dual, _) = kernel(&rule, Dual::constant(x), Dual::variable(y)).unwrap();
            assert_eq!(dual.value.to_bits(), value.to_bits());
            assert!(
                (dual.derivative + slope).abs() <= 1e-14 * slope,
                "{x} {y}: {} {slope}",
                dual.derivative
            );
            // With respect to x, through an identity that involves the second
            // integral: integrating d/dt exp(-x t - y/t) over the path gives
            // x dK/dx + y (-dK/dy) = -exp(-(x + y)).
            let (dual, _) = kernel(&rule, Dual::variable(x), Dual::constant(y)).unwrap();
            let edge = (-(x + y)).exp();
            let residual = x * dual.derivative + y * slope + edge;
            let scale = (x * dual.derivative).abs() + y * slope + edge;
            assert!(
                residual.abs() <= 2e-14 * (1.0 + floor(x, y)) * scale,
                "{x} {y}: {residual}"
            );
        }
    }

    #[test]
    fn arguments_outside_the_validated_range_are_refused_and_vanished_values_are_zero() {
        let rule = Rule::new();
        for (x, y) in [
            (0.999e-12, 1.0),
            (0.0, 1.0),
            (700.001, 0.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1.0, -1e-300),
            (1.0, f64::NAN),
        ] {
            let error = kernel(&rule, x, y).unwrap_err();
            assert_eq!(error.code(), "UNSUPPORTED", "{x} {y}");
            assert!(error.to_string().contains("validated range"));
        }
        // Both ends of the range are admitted.
        assert!(kernel(&rule, 1e-12, 1.0).unwrap().0 > 0.0);
        assert!(kernel(&rule, 700.0, 0.0).unwrap().0 > 0.0);
        // Exact zeros stand for values below 1e-304. Without a stationary
        // point on the path K <= e^-(x+y) sqrt(pi/(x+y)); with one,
        // K <= 2 K0(z) <= e^-z sqrt(2 pi/z). The second integral is never
        // larger than the first, because 1/t^2 <= 1/t on the path.
        for (x, y) in [(600.0, 200.0), (700.0, 0.5), (1e-3, 1e9), (5.0, 3e4)] {
            let floor = floor(x, y);
            assert!(floor > FLOOR_MAX);
            assert_eq!(kernel(&rule, x, y).unwrap(), (0.0, 0.0));
            let bound = (-floor).exp() * (TAU / floor).sqrt();
            assert!(bound < 1e-304, "{x} {y}: {bound:e}");
        }
        assert_eq!(kernel(&rule, 3.0, f64::INFINITY).unwrap(), (0.0, 0.0));
        // Just inside, the values are positive, tiny and under the same bounds.
        for (x, y) in [(350.0, 349.0), (1e-2, 1.2e7), (699.0, 0.0)] {
            let floor = floor(x, y);
            assert!(floor <= FLOOR_MAX && floor > 690.0);
            let (value, slope) = kernel(&rule, x, y).unwrap();
            let bound = (-floor).exp() * (TAU / floor).sqrt();
            assert!(value > 0.0 && value <= bound && slope <= value, "{x} {y}");
        }
    }

    #[test]
    fn kernel_range_refusals_agree_with_a_scan_of_every_included_wavevector() {
        use crate::Site;
        use qemicore_common::units::Length;
        // The image limit named in this module is the parent's.
        assert!(bound(IMAGE_LIMIT).is_ok() && bound(IMAGE_LIMIT + 0.5).is_err());
        let ctx = Ctx::new();
        let controls = |width: f64, cutoff: f64| Settings {
            screening_length: Length::bohr(width),
            real_cutoff: Length::bohr(1.),
            reciprocal_cutoff: Energy::hartree(cutoff),
            charge_policy: ChargePolicy::RequireNeutral,
            max_real_trials: 1,
            max_reciprocal_trials: 1,
        };
        // Outcomes met: admitted, below the range, above it.
        let mut met = [0_u32; 3];
        for length in [0.37, 3.0, 100.0, 2.9e4] {
            let lattice = Lattice::new(
                [[length, 0., 0.], [0., 5., 0.], [0., 0., 5.]].map(|v| v.map(Length::bohr)),
            )
            .unwrap();
            let site = Site {
                z: 1,
                fractional: [0.; 3],
            };
            let crystal = Crystal::new(&ctx, lattice, [true, false, false], vec![site]).unwrap();
            let l = line(&crystal).unwrap();
            // Screening length over period: both sides of the lower limit
            // 3.2e-7, the ordinary regime, and both sides of 8.4, from where
            // the first wavevector is already above the range.
            for ratio in [
                2.9e-7, 3.1e-7, 3.3e-7, 1e-3, 0.011, 0.11, 1.0, 8.3, 8.5, 40.0,
            ] {
                let width = ratio * length;
                // The wavevector at the upper end of the range, to choose
                // cutoffs on either side of it; the scan below decides.
                let edge = 700.0_f64.sqrt() / (PI * ratio);
                let mut last = vec![0, 1, 2, 9, 300];
                if edge < 1e5 {
                    #[allow(clippy::cast_possible_truncation)] // Small test index.
                    let edge = edge as i32;
                    last.extend([edge - 1, edge, edge + 1, edge + 2, 2 * edge + 3]);
                }
                for m in last.into_iter().filter(|m| *m >= 0) {
                    // A cutoff between two wavevectors, and one exactly on a
                    // wavevector, which is then inside it.
                    let between = TAU * (f64::from(m) + 0.5) / l.length;
                    let on = mode(&l, width, m.max(1)).0;
                    for k in [between, on] {
                        let s = controls(width, 0.5 * k * k);
                        // Reference: every wavevector inside the cutoff.
                        let (mut below, mut above) = (false, false);
                        for n in 1..=m + 2 {
                            let (wavevector, x) = mode(&l, width, n);
                            if included(wavevector, s) {
                                below |= x < X_MIN;
                                above |= x > X_MAX;
                            }
                        }
                        let outcome = kernel_domain(&l, s);
                        if below {
                            let text = outcome.unwrap_err().to_string();
                            assert!(text.contains("ewald.lengths"), "{length} {ratio} {m}");
                            met[1] += 1;
                        } else if above {
                            let text = outcome.unwrap_err().to_string();
                            assert!(text.contains("ewald.controls"), "{length} {ratio} {m}");
                            met[2] += 1;
                        } else {
                            assert!(outcome.is_ok(), "{length} {ratio} {m}");
                            met[0] += 1;
                        }
                    }
                }
            }
        }
        assert!(met.iter().all(|count| *count >= 40), "{met:?}");
    }

    #[test]
    fn line_term_function_matches_quadrature_and_its_closed_derivative() {
        let rule = Rule::new();
        assert_eq!(ein(&rule, 0.0).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(ein_slope(0.0).to_bits(), 1.0_f64.to_bits());
        for t in [-1e-300, f64::NAN] {
            assert_eq!(ein(&rule, t).unwrap_err().code(), "UNSUPPORTED");
        }
        // Ein(t) = int_0^t (1 - e^-u) du/u by the tanh-sinh rule, on both
        // sides of the switch from the series to the closed form.
        for t in [
            1e-9, 1e-4, 0.03, 0.5, 0.999, 1.0, 1.001, 2.0, 9.0, 40.0, 300.0, 700.0, 4e3,
        ] {
            let f = |u: f64| Some(if u == 0.0 { 1.0 } else { -(-u).exp_m1() / u });
            let exact = converged(&|h| tanh_sinh(&f, t, h));
            let value = ein(&rule, t).unwrap();
            assert!(
                (value - exact).abs() <= 6e-15 * exact,
                "{t}: {value} {exact}"
            );
            let dual = ein(&rule, Dual::variable(t)).unwrap();
            assert_eq!(dual.value.to_bits(), value.to_bits());
            let slope = ein_slope(t);
            assert!((dual.derivative - slope).abs() <= 4e-15 * slope, "{t}");
        }
        // Small argument: Ein(t) = t - t^2/4 + ..., and its slope tends to one.
        assert!((ein(&rule, 1e-8).unwrap() - (1e-8 - 0.25e-16)).abs() < 4e-24);
        assert!((ein_slope(1e-8) - (1.0 - 0.5e-8)).abs() < 1e-16);
        // Far beyond the screening length it is the logarithm of a line charge.
        let far = ein(&rule, 1e12).unwrap();
        assert_eq!(far.to_bits(), (EULER_GAMMA + 1e12_f64.ln()).to_bits());
    }

    #[test]
    fn axial_frame_separates_the_period_from_the_open_vectors() {
        use crate::Site;
        use qemicore_common::units::Length;
        let ctx = Ctx::new();
        let lattice = Lattice::new(
            [[4., 0.3, -0.2], [1.1, 3.7, 0.4], [-1.2, 1.4, 5.3]].map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        for periodic in [
            [true, false, false],
            [false, true, false],
            [false, false, true],
        ] {
            let site = Site {
                z: 1,
                fractional: [0.2, 0.3, 0.4],
            };
            let crystal = Crystal::new(&ctx, lattice, periodic, vec![site]).unwrap();
            let l = line(&crystal).unwrap();
            let v = lattice.vectors_bohr();
            assert!((norm(l.direction) - 1.0).abs() < 1e-15);
            assert!((l.length - norm(v[l.axis])).abs() < 1e-15);
            for k in 0..2 {
                // Each open vector is its tilt along the axis plus its part
                // across it, and that part is perpendicular to the axis.
                assert!(dot(l.across[k], l.direction).abs() < 1e-14);
                assert!(l.tilt[k].abs() > 0.05);
                let rebuilt: [f64; 3] = std::array::from_fn(|i| {
                    l.tilt[k] * l.length * l.direction[i] + l.across[k][i] - v[l.open[k]][i]
                });
                assert!(norm(rebuilt) < 1e-14);
            }
            // The located frame reproduces the Cartesian site up to a whole
            // number of periods along the axis.
            let located = locate(&l, site.fractional).unwrap();
            assert!((0.0..1.0).contains(&located[0]));
            let cartesian = lattice.cartesian(site.fractional).unwrap();
            let cartesian = [cartesian.x, cartesian.y, cartesian.z];
            let offset: [f64; 3] = std::array::from_fn(|i| {
                cartesian[i] - (located[0] * l.length * l.direction[i] + located[i + 1])
            });
            let periods = dot(offset, l.direction) / l.length;
            assert!((periods - periods.round()).abs() < 1e-13);
            let residual: [f64; 3] =
                std::array::from_fn(|i| offset[i] - periods * l.length * l.direction[i]);
            assert!(norm(residual) < 1e-13);
        }
        // Slab and bulk flags are not a wire.
        for periodic in [[true, true, false], [true; 3], [false; 3]] {
            let site = Site {
                z: 1,
                fractional: [0.; 3],
            };
            let crystal = Crystal::new(&ctx, lattice, periodic, vec![site]).unwrap();
            assert!(line(&crystal).is_err());
        }
    }
}
