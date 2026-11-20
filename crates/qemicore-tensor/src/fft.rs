//! Native complex 3D FFTs with fixed 2/3/5 radix and axis ordering.
//!
//! Samples are `[real, imaginary]`, with the third axis fastest. Forward uses
//! `exp(-2π i sum(j_a k_a/N_a))` without normalization; inverse uses the positive
//! sign and divides by each axis length, so inverse(forward(x)) recovers x.
//! These are the conventional separable DFT definitions described at
//! <https://www.fftw.org/fftw3_doc/Multi_002ddimensional-Transforms.html>, except
//! that our inverse is normalized. No FFTW code or runtime is used.
//!
//! The scalar-generic butterflies carry derivatives in the same arithmetic
//! order. The public scalar field interface accepts real/imaginary pairs of
//! `f64`, dual and nested-dual values, without discarding derivative channels.
//! No adaptive planning, parallel reduction, volume factor, cutoff filtering,
//! real-field packing or physical convergence estimate is implicit.

use qemicore_common::{QError, Result, ctx::Ctx};

use crate::{basis::SampleScalar, dual::Real, workspace::Reservation};

/// Algorithm/convention identity. Changing arithmetic ordering changes this id.
pub const ALGORITHM: &str = "native-fft-235/1";
const MAX_AXIS: usize = 1_000_000;
const MAX_POINTS: usize = 1 << 24;
const MEMORY_CLASS: u64 = 1 << 20;

/// Direction and normalization of a complex transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Negative exponent, no normalization.
    Forward,
    /// Positive exponent, normalized by the full point count.
    Inverse,
}

/// Immutable structural plan; creating it allocates no field or twiddle table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    dimensions: [usize; 3],
    points: usize,
    longest: usize,
}

/// Memory classes for a transform, excluding caller-owned input storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Output storage, held until the returned field is dropped.
    pub retained_bytes: u64,
    /// Three longest-axis buffers and bounded recursion overhead.
    pub scratch_bytes: u64,
    /// Additional peak reservation: retained plus scratch.
    pub peak_bytes: u64,
}

/// Completed transform with its output allocation charged for its lifetime.
/// Borrowed access cannot detach the data from its accounting guard.
#[derive(Debug)]
pub struct Output<'a, R: Real = f64> {
    plan: Plan,
    direction: Direction,
    values: Vec<[R; 2]>,
    _memory: Reservation<'a>,
}

impl<R: Real> Output<'_, R> {
    /// Complex pairs in third-axis-fastest order.
    #[must_use]
    pub fn values(&self) -> &[[R; 2]] {
        &self.values
    }

    /// Geometry of the discrete transform (not a physical lattice).
    #[must_use]
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// Direction used to compute these values.
    #[must_use]
    pub fn direction(&self) -> Direction {
        self.direction
    }
}

impl Plan {
    /// Validate positive 2/3/5-smooth dimensions, including singleton axes.
    /// Supports at most 1,000,000 points per axis and 2^24 total points.
    ///
    /// # Errors
    /// Refuses zero/nonsmooth dimensions and sizes outside the bounded domain.
    pub fn new(dimensions: [usize; 3]) -> Result<Self> {
        let mut points = 1_usize;
        let mut longest = 1;
        for n in dimensions {
            if n == 0 {
                return Err(invalid("dimensions must be positive"));
            }
            if n > MAX_AXIS {
                return Err(unsupported("axis exceeds 1000000 points"));
            }
            let mut remainder = n;
            for radix in [2, 3, 5] {
                while remainder.is_multiple_of(radix) {
                    remainder /= radix;
                }
            }
            if remainder != 1 {
                return Err(invalid("dimensions must contain only factors 2, 3 and 5"));
            }
            points = points
                .checked_mul(n)
                .filter(|&p| p <= MAX_POINTS)
                .ok_or_else(|| unsupported("transform exceeds 2^24 points"))?;
            longest = longest.max(n);
        }
        Ok(Self {
            dimensions,
            points,
            longest,
        })
    }

    /// Ordered axis lengths; the third axis is contiguous.
    #[must_use]
    pub fn dimensions(&self) -> [usize; 3] {
        self.dimensions
    }

    /// Complex sample count, including every box mode.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points
    }

    /// Conservative, shape-only MiB classes; independent of available resources.
    /// The caller's input is not included. Keeping an earlier output alive
    /// charges its retained class in addition to this plan's peak.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        // Constructor bounds make all byte arithmetic safe on supported targets.
        let retained_bytes = class(self.points as u64 * 16);
        let scratch_bytes = class(self.longest as u64 * 48 + 65536);
        WorkPlan {
            retained_bytes,
            scratch_bytes,
            peak_bytes: retained_bytes + scratch_bytes,
        }
    }

    /// Scalar-sized retained/scratch classes for [`Self::transform_scalar`].
    /// Includes two scalar channels per point, three longest-axis buffers and
    /// recursion overhead scaled from 65536 bytes for f64. Input is additional.
    /// For f64 this exactly matches [`Self::work_plan`].
    ///
    /// # Errors
    /// Refuses byte/address-space overflow before allocating storage.
    pub fn work_plan_for<R: Real>(&self) -> Result<WorkPlan> {
        self.scalar_work_plan(size_of::<R>() as u64)
    }

    fn scalar_work_plan(&self, bytes: u64) -> Result<WorkPlan> {
        let retained_bytes = checked_class(
            (self.points as u64)
                .checked_mul(2)
                .and_then(|n| n.checked_mul(bytes)),
        )?;
        let scratch_bytes = checked_class(
            (self.longest as u64)
                .checked_mul(6)
                .and_then(|n| n.checked_add(8192))
                .and_then(|n| n.checked_mul(bytes)),
        )?;
        let peak_bytes = retained_bytes
            .checked_add(scratch_bytes)
            .filter(|&n| isize::try_from(n).is_ok())
            .ok_or_else(|| invalid("scalar FFT workspace overflow"))?;
        Ok(WorkPlan {
            retained_bytes,
            scratch_bytes,
            peak_bytes,
        })
    }

    /// Execute without modifying caller input. Axis order is always 2, 1, 0;
    /// every butterfly uses the smallest available radix and fixed reductions.
    /// Bitwise within (backend, architecture class, precision tier, memory class);
    /// cross-backend agreement within tolerance only.
    ///
    /// # Errors
    /// Refuses wrong lengths or nonfinite inputs, insufficient memory and
    /// nonfinite arithmetic. Checks cancellation during validation and execution.
    /// Every failure releases all reservations and leaves input unchanged.
    pub fn transform<'a>(
        &self,
        ctx: &'a Ctx,
        input: &[[f64; 2]],
        direction: Direction,
    ) -> Result<Output<'a>> {
        self.transform_scalar(ctx, input, direction)
    }

    /// Execute the same fixed FFT on scalar real/imaginary pairs. First and mixed
    /// derivative channels propagate through the public, lifetime-funded output.
    /// Every scalar component is checked through SampleScalar, including nested
    /// tangents. Differentiates supplied samples at fixed discrete dimensions;
    /// no changing-grid/cutoff derivative or physical error bound is inferred.
    ///
    /// # Errors
    /// As [`Self::transform`], also refusing scalar storage overflow. Input and
    /// provider-owned storage are caller-accounted; failures return no partial output.
    pub fn transform_scalar<'a, R: Real + SampleScalar>(
        &self,
        ctx: &'a Ctx,
        input: &[[R; 2]],
        direction: Direction,
    ) -> Result<Output<'a, R>> {
        ctx.check_cancelled()?;
        if input.len() != self.points {
            return Err(invalid("input length does not match the FFT box"));
        }
        for chunk in input.chunks(1024) {
            ctx.check_cancelled()?;
            if chunk.iter().flatten().any(|x| !x.is_finite()) {
                return Err(invalid("input must contain finite complex values"));
            }
        }
        let work = self.work_plan_for::<R>()?;
        let memory = Reservation::new(ctx, work.retained_bytes)?;
        let _scratch = Reservation::new(ctx, work.scratch_bytes)?;
        let mut values = input.to_vec();
        let mut line = vec![[R::ZERO; 2]; self.longest];
        let mut transformed = vec![[R::ZERO; 2]; self.longest];
        let mut scratch = vec![[R::ZERO; 2]; self.longest];
        transform_box(
            ctx,
            self,
            &mut values,
            &mut line,
            &mut transformed,
            &mut scratch,
            direction,
        )?;
        for chunk in values.chunks(1024) {
            ctx.check_cancelled()?;
            if chunk.iter().flatten().any(|x| !x.is_finite()) {
                return Err(QError::Numeric {
                    operation: ALGORITHM.into(),
                    message: "nonfinite Fourier transform arithmetic".into(),
                });
            }
        }
        Ok(Output {
            plan: *self,
            direction,
            values,
            _memory: memory,
        })
    }
}

fn checked_class(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|n| n.max(1).checked_add(MEMORY_CLASS - 1))
        .map(|n| (n / MEMORY_CLASS) * MEMORY_CLASS)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("scalar FFT storage overflow"))
}

fn class(bytes: u64) -> u64 {
    bytes.div_ceil(MEMORY_CLASS).max(1) * MEMORY_CLASS
}

fn transform_box<R: Real>(
    ctx: &Ctx,
    plan: &Plan,
    values: &mut [[R; 2]],
    line: &mut [[R; 2]],
    transformed: &mut [[R; 2]],
    scratch: &mut [[R; 2]],
    direction: Direction,
) -> Result<()> {
    let sign = if direction == Direction::Forward {
        -1.
    } else {
        1.
    };
    let mut stride = 1;
    for axis in (0..3).rev() {
        let n = plan.dimensions[axis];
        let block = stride * n;
        let scale = R::from_f64(if direction == Direction::Inverse {
            1. / n as f64
        } else {
            1.
        });
        let tables = twiddles(n, sign);
        for outer in (0..plan.points).step_by(block) {
            for offset in 0..stride {
                ctx.check_cancelled()?;
                for j in 0..n {
                    line[j] = values[outer + offset + j * stride];
                }
                // A line of zeros transforms to zeros: every output is
                // accumulated from +0 and zero terms leave it +0, so writing
                // +0 changes no bit. Plain values only: a dual number's zero
                // value can carry a nonzero derivative.
                if R::ORDER == 0
                    && line[..n]
                        .iter()
                        .all(|z| z[0].value() == 0.0 && z[1].value() == 0.0)
                {
                    for j in 0..n {
                        values[outer + offset + j * stride] = [R::ZERO; 2];
                    }
                    continue;
                }
                butterfly(
                    &line[..n],
                    1,
                    &mut transformed[..n],
                    &mut scratch[..n],
                    &tables,
                );
                for j in 0..n {
                    values[outer + offset + j * stride] = transformed[j].map(|x| x * scale);
                }
            }
        }
        stride = block;
    }
    Ok(())
}

/// Radix of the first decimation of a length-`n` transform.
fn radix_of(n: usize) -> usize {
    if n.is_multiple_of(2) {
        2
    } else if n.is_multiple_of(3) {
        3
    } else {
        5
    }
}

/// `(sin, cos)` of `sign·2π·p/len` for `p < len`, one table per recursion
/// level of a length-`n` transform (lengths `n`, `n/r₁`, `n/(r₁r₂)`, … above
/// one). Each entry is evaluated by the same expression the butterfly once
/// evaluated inline, so the tables change no bit of any result; they only
/// stop the same angles from being recomputed for every line and level.
fn twiddles(n: usize, sign: f64) -> Vec<Vec<(f64, f64)>> {
    let mut tables = Vec::new();
    let mut len = n;
    while len > 1 {
        tables.push(
            (0..len)
                .map(|phase| (sign * std::f64::consts::TAU * phase as f64 / len as f64).sin_cos())
                .collect(),
        );
        len /= radix_of(len);
    }
    tables
}

// Decimation in time: x[r*j+s] gives r transforms of length m=n/r.
// X[k] = sum_s FFT_m(x_s)[k % m] exp(sign*2π i*s*k/n).
// Child output/scratch roles alternate; no recursive allocation is performed.
// `tables[0]` holds this level's twiddles (see [`twiddles`]); the terms of
// each output are accumulated left to right from zero, the order of the
// deterministic serial sum.
fn butterfly<R: Real>(
    input: &[[R; 2]],
    stride: usize,
    output: &mut [[R; 2]],
    scratch: &mut [[R; 2]],
    tables: &[Vec<(f64, f64)>],
) {
    let n = output.len();
    if n == 1 {
        output[0] = input[0];
        return;
    }
    let radix = radix_of(n);
    let m = n / radix;
    for s in 0..radix {
        butterfly(
            &input[s * stride..],
            stride * radix,
            &mut scratch[s * m..(s + 1) * m],
            &mut output[s * m..(s + 1) * m],
            &tables[1..],
        );
    }
    let table = &tables[0];
    // `phases[s]` is `(s·k) mod n`, advanced by `s` per output: the integer
    // phase reduced before its angle was ever taken.
    let mut phases = [0_usize; 5];
    for (k, out) in output.iter_mut().enumerate() {
        let column = k % m;
        let mut re = R::ZERO;
        let mut im = R::ZERO;
        for s in 0..radix {
            let (sin, cos) = table[phases[s]];
            let (sin, cos) = (R::from_f64(sin), R::from_f64(cos));
            let [a, b] = scratch[s * m + column];
            re += a * cos - b * sin;
            im += a * sin + b * cos;
            phases[s] += s;
            if phases[s] >= n {
                phases[s] -= n;
            }
        }
        *out = [re, im];
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "fft".into(),
        message: message.into(),
    }
}

fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native FFT: {message}"),
        hint: Some("use a smaller 2/3/5-smooth box".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dual::Dual, scalar::Scalar};

    #[test]
    fn scalar_workspace_byte_and_address_overflow_are_checked() {
        let plan = Plan::new([1; 3]).unwrap();
        assert!(plan.scalar_work_plan(u64::MAX).is_err());
        assert!(checked_class(Some(u64::MAX)).is_err());
        assert!(checked_class(Some(isize::MAX as u64)).is_err());
        assert!(checked_class(None).is_err());
    }

    #[test]
    fn dual_box_values_preserve_bits_and_tangents_match_linearity_and_finite_differences() {
        let ctx = Ctx::new();
        let p = Plan::new([2, 3, 5]).unwrap();
        let x: Vec<_> = (0..p.points)
            .map(|j| [j as f64 / 31., -(j as f64) / 23.])
            .collect();
        let tangent: Vec<_> = (0..p.points)
            .map(|j| [(j % 7) as f64 / 8., (j % 3) as f64 / 4.])
            .collect();
        for direction in [Direction::Forward, Direction::Inverse] {
            let plain = p.transform(&ctx, &x, direction).unwrap();
            let expected = p.transform(&ctx, &tangent, direction).unwrap();
            let mut dual: Vec<_> = x
                .iter()
                .zip(&tangent)
                .map(|(x, d)| {
                    std::array::from_fn(|i| Dual {
                        value: x[i],
                        derivative: d[i],
                    })
                })
                .collect();
            let mut line = vec![[Dual::ZERO; 2]; p.longest];
            let mut out = line.clone();
            let mut scratch = line.clone();
            transform_box(
                &ctx,
                &p,
                &mut dual,
                &mut line,
                &mut out,
                &mut scratch,
                direction,
            )
            .unwrap();
            let h = 1e-5;
            let displaced = |sign: f64| {
                x.iter()
                    .zip(&tangent)
                    .map(|(x, d)| std::array::from_fn(|i| x[i] + sign * h * d[i]))
                    .collect::<Vec<_>>()
            };
            let plus = p.transform(&ctx, &displaced(1.), direction).unwrap();
            let minus = p.transform(&ctx, &displaced(-1.), direction).unwrap();
            for (j, pair) in dual.iter().enumerate() {
                for (i, z) in pair.iter().enumerate() {
                    assert_eq!(z.value.to_bits(), plain.values()[j][i].to_bits());
                    assert!((z.derivative - expected.values()[j][i]).abs() < 1e-12);
                    let fd = (plus.values()[j][i] - minus.values()[j][i]) / (2. * h);
                    assert!((z.derivative - fd).abs() < 1e-8);
                }
            }
        }
    }
}
