//! Rigorous bound on the energy that the two spherical cutoffs of the bulk
//! (3D tin-foil) sum leave out. It bounds truncation in exact arithmetic only:
//! not the rounding of the retained terms, and not forces or stress. No bound
//! is derived for the slab boundary.
//!
//! Cell comparison. Let L be a lattice of cell volume V, d any offset, f >= 0 a
//! decreasing radial function, and P = {sum_k t_k a_k, -1/2 <= t_k < 1/2} the
//! cell centred on the origin, all of whose points lie within h of the origin
//! (h is the largest half body diagonal). The cells x + P of the points x of
//! L + d are disjoint. For y in x + P, |x| >= |y| - h, so an omitted point
//! (|x| > R) has f(|x|) <= f(max(|y| - h, R)) at every y of its own cell, and
//! all such cells lie outside the ball of radius R - h. Integrating:
//!
//! ```text
//! sum_{x in L+d, |x| > R} f(|x|)
//!   <= (4 pi / V) [ f(R) ((R+h)^3 - max(R-h, 0)^3) / 3 + int_R^inf f(u) (u+h)^2 du ]
//! ```
//!
//! Real space, f(r) = erfc(r/s)/r, one shifted lattice per ordered site pair,
//! weight |q_i q_j|/2, so the pairs contribute (sum_i |q_i|)^2 / 2 in total.
//! Since (u+h)^2/u <= u (1+h/R)^2 beyond R and t erfc(t) <= e^{-t^2}/sqrt(pi),
//! the integral is at most (1+h/R)^2 (s^2/2) erfc(R/s).
//!
//! Reciprocal space, f(k) = e^{-s^2 k^2/4}/k^2 on the reciprocal lattice (cell
//! volume (2 pi)^3/V, half diagonal h*), prefactor 2 pi/V and structure factor
//! |S(G)|^2 <= (sum_i |q_i|)^2. The integral is at most
//! (1+h*/K)^2 (sqrt(pi)/s) erfc(s K/2).
//!
//! Every erfc is replaced by the closed upper bound of Abramowitz and Stegun
//! 7.1.13, erfc(x) <= (2/sqrt(pi)) e^{-x^2} / (x + sqrt(x^2 + 4/pi)) for
//! x >= 0, which is exact at zero and never more than 1.2534 times too large.
//! All terms are positive, so nothing cancels.
//!
//! The bound is loose. It counts every omitted term at its largest magnitude
//! (no cancellation between charges of opposite sign, no vanishing structure
//! factors), and it places a whole shell of thickness 2h at the cutoff value of
//! the kernel. It is a certificate, not an estimate of the actual error.
use super::{Settings, norm, unsupported};
use crate::Lattice;
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_tensor::reduce::SlotAccumulator;
use serde::Serialize;
use std::f64::consts::PI;

/// Version of the cell-comparison truncation bound.
pub const BOUND_METHOD: &str = "native-ewald-cell-comparison-bound-v1";

// Both cutoff radii are reduced by this relative amount before the bound is
// formed, so that a lattice point the finite sum classified as outside a sphere
// by rounding alone is still covered.
const RADIUS_MARGIN: f64 = 1e-6;
// Allowed rounding of that classification, in units of f64 epsilon times the
// conditioning measure formed in `evaluate`. Above the margin no bound is given.
const CLASSIFICATION_ULPS: f64 = 256.0;
// Final outward factor covering the rounding of the bound's own arithmetic:
// the volume, the half diagonals, the charge sum and a few dozen positive
// operations, each far below this.
const ROUNDING_INFLATION: f64 = 1.000_001;

// The refusal texts are also the reasons a completed sum reports for carrying
// no bound (`Calculation::truncation_bound_refusal`).
pub(super) const SLAB_REFUSAL: &str = "no energy truncation bound is derived for the 2d_vacuum (slab) boundary; the bound covers the 3d_tin_foil sum only";
const UNRESOLVED_REFUSAL: &str = "energy truncation bound refused: cell conditioning or a real cutoff far below the cell size leaves the cutoff classification of lattice points unresolved to the stated 1e-6 radius margin";
const UNREPRESENTABLE_REFUSAL: &str =
    "energy truncation bound refused: the bound is not representable in f64";

/// Upper bound on the magnitude of the energy omitted by the real and
/// reciprocal cutoffs of one bulk sum, in exact arithmetic. It depends on the
/// lattice, the charge magnitudes and the three finite-sum controls only, never
/// on the computed sums or the site positions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TruncationBound {
    /// Versioned derivation identity.
    pub method: &'static str,
    /// Bound on the omitted real-space pair energy.
    #[serde(rename = "real_hartree")]
    pub real: Energy,
    /// Bound on the omitted reciprocal structure-factor energy.
    #[serde(rename = "reciprocal_hartree")]
    pub reciprocal: Energy,
    /// Sum of the two parts: the bound on the total energy error of truncation.
    #[serde(rename = "total_hartree")]
    pub total: Energy,
}

pub(super) fn slab_refusal() -> qemicore_common::QError {
    unsupported(SLAB_REFUSAL)
}

// Fixed-order sum of charge magnitudes without per-site storage.
pub(super) fn magnitude(ctx: &Ctx, charges: impl Iterator<Item = f64>) -> Result<f64> {
    let mut total = SlotAccumulator::new(256);
    for (index, charge) in charges.enumerate() {
        ctx.check_cancelled()?;
        total.add(index % 256, charge.abs());
    }
    Ok(total.total())
}

/// Bound for validated bulk inputs; `magnitude` is the sum of |q_i|. The error
/// is the text of the refusal, which the completed sum keeps as its reason.
pub(super) fn evaluate(
    cell: &Lattice,
    magnitude: f64,
    s: Settings,
) -> Result<TruncationBound, &'static str> {
    let a = cell.vectors_bohr();
    let lengths = a.map(norm);
    let volume = cell.volume_bohr3();
    let cutoff = s.real_cutoff.as_bohr();
    // Hadamard ratio, at least one. A real image is located to a relative
    // distance error of about six epsilon times (3 shape + sum|a_k|/cutoff).
    // The reciprocal basis is itself computed to about seventeen epsilon times
    // shape, and a vector on the cutoff sphere combines it with indices up to
    // shape, which gives the square: about sixty epsilon times shape squared.
    // The allowance below leaves a factor of twelve over that.
    let shape = lengths[0] * lengths[1] * lengths[2] / volume;
    let unresolved = CLASSIFICATION_ULPS
        * f64::EPSILON
        * (3.0 * shape * shape + (lengths[0] + lengths[1] + lengths[2]) / cutoff);
    if unresolved.is_nan() || unresolved > RADIUS_MARGIN {
        return Err(UNRESOLVED_REFUSAL);
    }
    let width = s.screening_length.as_bohr();
    let real_radius = cutoff * (1.0 - RADIUS_MARGIN);
    let reciprocal_radius = (2.0 * s.reciprocal_cutoff.as_hartree()).sqrt() * (1.0 - RADIUS_MARGIN);
    // Half the squared charge sum times 4 pi / V, and the squared sum over pi.
    let real = real_tail(real_radius, half_diagonal(a), width).energy(2.0 * PI / volume, magnitude);
    let reciprocal = reciprocal_tail(
        reciprocal_radius,
        half_diagonal(cell.reciprocal_vectors()),
        width,
    )
    .energy(1.0 / PI, magnitude);
    // The parts carry far more slack than the half ulp this sum can lose.
    let total = real + reciprocal;
    if !total.is_finite() {
        return Err(UNREPRESENTABLE_REFUSAL);
    }
    Ok(TruncationBound {
        method: BOUND_METHOD,
        real: Energy::hartree(real),
        reciprocal: Energy::hartree(reciprocal),
        total: Energy::hartree(total),
    })
}

// A positive lattice-sum bound `factor * exp(-decay)`, kept as the two pieces.
struct Tail {
    factor: f64,
    decay: f64,
}

impl Tail {
    // `prefactor * magnitude^2 * factor * exp(-decay)`, rounded outward. The
    // product is formed in the exponent, so a Gaussian or a squared charge sum
    // that would underflow on its own never meets a large factor as an exact
    // zero. A positive result below the smallest normal number is reported as
    // that number, never as zero; charges that are all zero omit exactly nothing.
    fn energy(&self, prefactor: f64, magnitude: f64) -> f64 {
        if magnitude == 0.0 {
            return 0.0;
        }
        let value = (2.0 * magnitude.ln() + (prefactor * self.factor).ln() - self.decay).exp();
        (value * ROUNDING_INFLATION).max(f64::MIN_POSITIVE)
    }
}

// (V/4 pi) times the lattice-sum bound for f(r) = erfc(r/width)/r beyond `radius`.
fn real_tail(radius: f64, half: f64, width: f64) -> Tail {
    let x = radius / width;
    let lift = 1.0 + half / radius;
    Tail {
        factor: erfc_factor(x)
            * (shell_third(radius, half) / radius + 0.5 * width * width * lift * lift),
        decay: x * x,
    }
}

// (V*/4 pi) times the lattice-sum bound for f(k) = exp(-width^2 k^2/4)/k^2.
fn reciprocal_tail(radius: f64, half: f64, width: f64) -> Tail {
    let y = 0.5 * width * radius;
    let lift = 1.0 + half / radius;
    Tail {
        factor: shell_third(radius, half) / (radius * radius)
            + lift * lift * (PI.sqrt() / width) * erfc_factor(y),
        decay: y * y,
    }
}

// ((r+h)^3 - max(r-h, 0)^3)/3, written without a difference.
fn shell_third(radius: f64, half: f64) -> f64 {
    if radius >= half {
        2.0 * radius * radius * half + 2.0 / 3.0 * half * half * half
    } else {
        (radius + half).powi(3) / 3.0
    }
}

// Abramowitz and Stegun 7.1.13 for x >= 0: erfc(x) <= erfc_factor(x) e^{-x^2},
// exact at zero and above erfc elsewhere.
fn erfc_factor(x: f64) -> f64 {
    2.0 / PI.sqrt() / (x + (x * x + 4.0 / PI).sqrt())
}

// Largest distance from the centre of the cell spanned by `v` to a corner. The
// norm is convex, so its maximum over the cell is attained at a corner, and the
// four sign choices below cover the eight corners in opposite pairs.
fn half_diagonal(v: [[f64; 3]; 3]) -> f64 {
    let mut longest = 0.0_f64;
    for (second, third) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let corner: [f64; 3] =
            std::array::from_fn(|axis| v[0][axis] + second * v[1][axis] + third * v[2][axis]);
        longest = longest.max(norm(corner));
    }
    0.5 * longest
}

#[cfg(test)]
mod tests {
    use super::super::ChargePolicy;
    use super::*;
    use qemicore_common::units::Length;
    use qemicore_tensor::special::erfc;

    fn erfc_upper(x: f64) -> f64 {
        erfc_factor(x) * (-(x * x)).exp()
    }
    fn direct(tail: &Tail) -> f64 {
        tail.factor * (-tail.decay).exp()
    }

    #[test]
    fn closed_erfc_bound_lies_above_the_native_function_and_within_its_stated_factor() {
        assert_eq!(erfc_upper(0.0).to_bits(), 1.0_f64.to_bits());
        // The native erfc holds 2e-14 relative on the positive tail through 20.
        for step in 0..=2000 {
            let x = 0.01 * f64::from(step);
            let (upper, native) = (erfc_upper(x), erfc(x));
            assert!(upper >= native * (1.0 - 1e-13), "x={x}: {upper} < {native}");
            assert!(upper <= 1.2534 * native, "x={x}: {upper} vs {native}");
        }
    }

    #[test]
    fn parts_are_rounded_outward_and_survive_factors_that_underflow_alone() {
        let unit = Tail {
            factor: 1.0,
            decay: 0.0,
        };
        assert!(unit.energy(1.0, 1.0) > 1.0 && unit.energy(1.0, 1.0) < 1.000_002);
        assert!((unit.energy(3.0, 2.0) - 12.0 * ROUNDING_INFLATION).abs() < 1e-12);
        // No charge: exactly nothing is omitted.
        assert_eq!(unit.energy(1.0, 0.0).to_bits(), 0.0_f64.to_bits());
        // A Gaussian that is zero in f64 against a factor that is not: the
        // direct product is zero, the bound is the true e^{-800} * 1e300.
        let far = Tail {
            factor: 1e300,
            decay: 800.0,
        };
        assert_eq!(direct(&far).to_bits(), 0.0_f64.to_bits());
        let expected = (300.0 * std::f64::consts::LN_10 - 800.0).exp();
        assert!((far.energy(1.0, 1.0) / expected - 1.0).abs() < 2e-6);
        assert!(far.energy(1.0, 1.0) >= expected);
        // A squared charge sum that underflows against a large factor.
        let small = 1e-170_f64;
        assert_eq!((small * small).to_bits(), 0.0_f64.to_bits());
        let big = Tail {
            factor: 1e300,
            decay: 0.0,
        };
        assert!((big.energy(1.0, small) / 1e-40 - 1.0).abs() < 2e-6);
        // Truly below f64: the smallest positive normal number, never zero.
        let gone = Tail {
            factor: 1.0,
            decay: 2000.0,
        };
        assert_eq!(gone.energy(1.0, 1.0).to_bits(), f64::MIN_POSITIVE.to_bits());
        // An unrepresentably large factor stays infinite and is refused upstream.
        let huge = Tail {
            factor: f64::INFINITY,
            decay: 10.0,
        };
        assert!(huge.energy(1.0, 1.0).is_infinite());
    }

    #[test]
    fn shell_volume_matches_the_difference_of_cubes_on_both_branches() {
        for (r, h) in [
            (3.0_f64, 1.0_f64),
            (1.0, 1.0),
            (0.4, 1.7),
            (9.0, 0.01),
            (1e-3, 5.0),
        ] {
            let direct = ((r + h).powi(3) - (r - h).max(0.0).powi(3)) / 3.0;
            let value = shell_third(r, h);
            assert!((value - direct).abs() <= 1e-13 * direct, "{r} {h}");
        }
    }

    #[test]
    fn half_diagonal_bounds_every_point_of_the_centred_cell() {
        let v = [[4.0, 0.3, -0.2], [1.1, 3.7, 0.4], [-1.2, 1.4, 5.3]];
        let h = half_diagonal(v);
        // Independent scan of the closed cell, corners included.
        let mut farthest = 0.0_f64;
        for i in 0..=20 {
            for j in 0..=20 {
                for k in 0..=20 {
                    let t = [i, j, k].map(|n| f64::from(n) / 20.0 - 0.5);
                    let point: [f64; 3] = std::array::from_fn(|axis| {
                        t[0] * v[0][axis] + t[1] * v[1][axis] + t[2] * v[2][axis]
                    });
                    farthest = farthest.max(norm(point));
                }
            }
        }
        assert!((h - farthest).abs() <= 1e-13 * h, "{h} {farthest}");
        // A cube of edge 2: half the body diagonal.
        let cube = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        assert!((half_diagonal(cube) - 3.0_f64.sqrt()).abs() < 1e-15);
    }

    // Brute-force sum of f over the points of a shifted lattice beyond `radius`,
    // out to where the remainder is negligible: the left side of the lemma.
    fn shifted_tail(
        v: [[f64; 3]; 3],
        offset: [f64; 3],
        radius: f64,
        reach: i32,
        f: impl Fn(f64) -> f64,
    ) -> f64 {
        let mut total = 0.0;
        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in -reach..=reach {
                    let n = [i, j, k].map(f64::from);
                    let x: [f64; 3] = std::array::from_fn(|axis| {
                        offset[axis] + n[0] * v[0][axis] + n[1] * v[1][axis] + n[2] * v[2][axis]
                    });
                    let distance = norm(x);
                    if distance > radius {
                        total += f(distance);
                    }
                }
            }
        }
        total
    }

    #[test]
    fn tail_formulas_bound_brute_force_shifted_lattice_sums() {
        let v = [[2.3, 0.0, 0.0], [0.7, 2.1, 0.0], [-0.4, 0.5, 2.6]];
        let volume = 2.3 * 2.1 * 2.6;
        let h = half_diagonal(v);
        for width in [0.7, 1.2] {
            for radius in [0.3, 1.0, 2.5, 4.0, 6.0] {
                for offset in [[0.0; 3], [0.4, -0.9, 1.1], [1.15, 1.05, 1.3]] {
                    // Real kernel; reach 12 cells leaves erfc(>20/1.2) behind.
                    let exact = shifted_tail(v, offset, radius, 12, |r| erfc(r / width) / r);
                    let bound = 4.0 * PI / volume * direct(&real_tail(radius, h, width));
                    assert!(exact <= bound, "real {width} {radius}: {exact} > {bound}");
                    // Reciprocal kernel on the same lattice (the lemma does not
                    // care which lattice it is given).
                    let exact = shifted_tail(v, offset, radius, 12, |k| {
                        (-0.25 * width * width * k * k).exp() / (k * k)
                    });
                    let bound = 4.0 * PI / volume * direct(&reciprocal_tail(radius, h, width));
                    assert!(exact <= bound, "recip {width} {radius}: {exact} > {bound}");
                }
            }
        }
    }

    // Composite Simpson rule with an even number of panels.
    fn simpson(lower: f64, upper: f64, panels: u32, g: impl Fn(f64) -> f64) -> f64 {
        let step = (upper - lower) / f64::from(panels);
        let mut total = g(lower) + g(upper);
        for index in 1..panels {
            let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
            total += weight * g(lower + f64::from(index) * step);
        }
        total * step / 3.0
    }

    // The right side of the lemma without its 4 pi / V, by quadrature and with
    // the native erfc: f(R) ((R+h)^3 - max(R-h, 0)^3)/3 + int_R^reach f(u) (u+h)^2 du.
    // Nothing here is shared with the closed forms: the shell is the plain
    // difference of cubes and no inequality is applied to the integrand.
    fn lemma_right_side(radius: f64, half: f64, reach: f64, f: impl Fn(f64) -> f64) -> f64 {
        let shell = ((radius + half).powi(3) - (radius - half).max(0.0).powi(3)) / 3.0;
        f(radius) * shell + simpson(radius, reach, 20_000, |u| f(u) * (u + half) * (u + half))
    }
    // Twelve Gaussian widths beyond the radius either kernel is below e^{-144}
    // of its value there, which no factor (u+h)^2 used below brings back.
    fn real_right_side(radius: f64, half: f64, width: f64) -> f64 {
        lemma_right_side(radius, half, radius + 12.0 * width, |r| erfc(r / width) / r)
    }
    fn reciprocal_right_side(radius: f64, half: f64, width: f64) -> f64 {
        lemma_right_side(radius, half, radius + 24.0 / width, |k| {
            (-0.25 * width * width * k * k).exp() / (k * k)
        })
    }

    #[test]
    fn quadrature_reference_reproduces_the_closed_integrals_at_zero_half_diagonal() {
        // With h = 0 the shell is empty and both integrals are closed:
        // int_R^inf erfc(u/s) u du = s^2 [erfc(x) (1 - 2x^2)/4 + x e^{-x^2}/(2 sqrt(pi))]
        // with x = R/s, and int_K^inf e^{-s^2 k^2/4} dk = (sqrt(pi)/s) erfc(s K/2).
        for (x, width) in [(0.05_f64, 1.3_f64), (1.0, 0.7), (2.0, 1.0), (4.0, 2.5)] {
            let exact = width
                * width
                * (erfc(x) * (1.0 - 2.0 * x * x) / 4.0 + x * (-x * x).exp() / (2.0 * PI.sqrt()));
            let value = real_right_side(x * width, 0.0, width);
            assert!(
                (value - exact).abs() <= 1e-9 * exact,
                "{x}: {value} {exact}"
            );
            let exact = PI.sqrt() / width * erfc(x);
            let value = reciprocal_right_side(2.0 * x / width, 0.0, width);
            assert!(
                (value - exact).abs() <= 1e-9 * exact,
                "{x}: {value} {exact}"
            );
        }
    }

    #[test]
    fn closed_tails_lie_above_the_quadrature_of_the_lemma_and_close_to_it_where_sharp() {
        // Everywhere: the closed forms only ever enlarge the right side of the
        // lemma (the erfc bound, (u+h)^2/u <= u (1+h/R)^2 and
        // t erfc(t) <= e^{-t^2}/sqrt(pi)), whatever the regime.
        for width in [0.7, 1.3] {
            for x in [0.05, 0.3, 1.0, 2.0, 4.0, 7.0] {
                for ratio in [1e-4, 0.03, 0.5, 1.0, 3.0, 30.0] {
                    let radius = x * width;
                    let closed = direct(&real_tail(radius, ratio * radius, width));
                    let exact = real_right_side(radius, ratio * radius, width);
                    assert!(
                        closed >= exact * (1.0 - 1e-9),
                        "real {width} {x} {ratio}: {closed} < {exact}"
                    );
                    let radius = 2.0 * x / width;
                    let closed = direct(&reciprocal_tail(radius, ratio * radius, width));
                    let exact = reciprocal_right_side(radius, ratio * radius, width);
                    assert!(
                        closed >= exact * (1.0 - 1e-9),
                        "recip {width} {x} {ratio}: {closed} < {exact}"
                    );
                }
            }
        }
        // Each term from both sides. Five widths out the erfc bound is 0.7 per
        // cent above erfc, so a regime that one term dominates pins that term:
        // h/R = 1e-5 leaves the integral alone, h = R and h = 3R (the two
        // branches of the shell volume) leave the shell. The ratios are 1.025,
        // 1.008 and 1.007 for the real kernel and 1.007, 1.0007 and 1.0005 for
        // the reciprocal one; halving either term of either tail gives a ratio
        // near one half in the regime that term dominates.
        let width = 1.3;
        for ratio in [1e-5, 1.0, 3.0] {
            let radius = 5.0 * width;
            let closed = direct(&real_tail(radius, ratio * radius, width));
            let exact = real_right_side(radius, ratio * radius, width);
            assert!(
                closed >= exact && closed <= 1.03 * exact,
                "real {ratio}: {}",
                closed / exact
            );
            let radius = 10.0 / width;
            let closed = direct(&reciprocal_tail(radius, ratio * radius, width));
            let exact = reciprocal_right_side(radius, ratio * radius, width);
            assert!(
                closed >= exact && closed <= 1.01 * exact,
                "recip {ratio}: {}",
                closed / exact
            );
        }
        // An ordinary reciprocal cutoff (s K/2 = 1) with a half diagonal equal
        // to the radius, where neither term is negligible: 1.097.
        let radius = 2.0 / width;
        let closed = direct(&reciprocal_tail(radius, radius, width));
        let exact = reciprocal_right_side(radius, radius, width);
        assert!(
            closed >= exact && closed <= 1.15 * exact,
            "{}",
            closed / exact
        );
    }

    #[test]
    fn each_part_carries_the_prefactor_of_its_energy_term_within_three_per_cent() {
        // The whole of each part against the lemma's right side by quadrature,
        // with the prefactors written from the energy itself: the real term is
        // (1/2) sum_ij q_i q_j erfc(r/s)/r, so (Q^2/2) (4 pi/V); the reciprocal
        // term is (2 pi/V) sum_G e^{-s^2 G^2/4}/G^2 |S(G)|^2 on a lattice of
        // cell volume (2 pi)^3/V, so (2 pi/V) Q^2 (4 pi V/(2 pi)^3). Orthorhombic
        // cells, whose volume and half diagonals are closed. Cutoffs at five
        // widths (s K/2 = 5), where the closed erfc bound costs 0.7 per cent.
        // The small cell makes the real part integral-dominated and the
        // reciprocal part shell-dominated; the large cell the reverse. The
        // ratios are 1.025 and 1.0001, then 1.007 and 1.006; the 1e-6 radius
        // margin and the outward rounding account for 5e-5 of each.
        let (width, cutoff, kinetic, charge) = (1.0, 5.0, 50.0, 2.5);
        let settings = Settings {
            screening_length: Length::bohr(width),
            real_cutoff: Length::bohr(cutoff),
            reciprocal_cutoff: Energy::hartree(kinetic),
            charge_policy: ChargePolicy::UniformBackground,
            max_real_trials: 1,
            max_reciprocal_trials: 1,
        };
        for edges in [[0.002, 0.0025, 0.003], [400.0, 500.0, 600.0_f64]] {
            let cell = Lattice::new([
                [edges[0], 0.0, 0.0].map(Length::bohr),
                [0.0, edges[1], 0.0].map(Length::bohr),
                [0.0, 0.0, edges[2]].map(Length::bohr),
            ])
            .unwrap();
            let volume = edges[0] * edges[1] * edges[2];
            let half = 0.5 * norm(edges);
            let dual = PI * norm(edges.map(f64::recip));
            let real =
                0.5 * charge * charge * 4.0 * PI / volume * real_right_side(cutoff, half, width);
            let reciprocal = 2.0 * PI / volume
                * charge
                * charge
                * (4.0 * PI * volume / (2.0 * PI).powi(3))
                * reciprocal_right_side((2.0 * kinetic).sqrt(), dual, width);
            let bound = evaluate(&cell, charge, settings).unwrap();
            let (r, k) = (
                bound.real.as_hartree() / real,
                bound.reciprocal.as_hartree() / reciprocal,
            );
            assert!((1.0..=1.03).contains(&r), "{edges:?}: real {r}");
            assert!((1.0..=1.03).contains(&k), "{edges:?}: reciprocal {k}");
        }
    }
}
