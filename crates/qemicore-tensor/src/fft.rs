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
//!
//! Lines along one axis are transformed a few at a time ([`BATCH_LINES`]), so
//! the inner loops run over neighbouring lines and vectorise. A batch only
//! groups lines: every line goes through the arithmetic of a transform of that
//! line alone, in the same order, so the batch width changes no bit.
//! [`Plan::transform_kept`] completes only the lines a caller reads
//! ([`Keep`]); the values it does complete are those of the full transform to
//! the bit.

use qemicore_common::{QError, Result, ctx::Ctx};

use crate::{basis::SampleScalar, dual::Real, workspace::Reservation};

/// Algorithm/convention identity. Changing arithmetic ordering changes this id.
pub const ALGORITHM: &str = "native-fft-235/1";
const MAX_AXIS: usize = 1_000_000;
const MAX_POINTS: usize = 1 << 24;
const MEMORY_CLASS: u64 = 1 << 20;
/// Most lines of one axis transformed together.
pub const BATCH_LINES: usize = 8;
/// Points of one batch above which it holds fewer lines, down to one: the
/// three work buffers of a batch stay near a first-level cache, and a long
/// one-dimensional transform is charged no more scratch than it was.
const BATCH_POINTS: usize = 4096;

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
    /// Three buffers of one batch of longest-axis lines and bounded recursion
    /// overhead.
    pub scratch_bytes: u64,
    /// Additional peak reservation: retained plus scratch.
    pub peak_bytes: u64,
}

/// The lines of a transform a caller reads: every point of `wanted` and
/// nothing a point of `wanted` does not depend on.
///
/// The axes are transformed in the order 2, 1, 0. An output at `(i0, i1, i2)`
/// needs the last pass along the line `(·, i1, i2)`, which reads the second
/// pass of every line `(i0, ·, i2)`, which reads every line of the first.
/// So the first pass is complete, the second runs only for the third indices
/// some wanted point has, and the last only for the `(i1, i2)` pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Keep {
    dimensions: [usize; 3],
    /// `[i2]`: a wanted point has this third index.
    second: Vec<bool>,
    /// `[i1 * n2 + i2]`: a wanted point has these second and third indices.
    first: Vec<bool>,
}

impl Keep {
    /// The lines the points `wanted` (flat indices, third axis fastest) need.
    ///
    /// # Errors
    /// Refuses an index outside the box of `plan`.
    pub fn new(plan: &Plan, wanted: &[usize]) -> Result<Self> {
        let [_, n1, n2] = plan.dimensions;
        let mut second = vec![false; n2];
        let mut first = vec![false; n1 * n2];
        for &index in wanted {
            if index >= plan.points {
                return Err(invalid("a kept point lies outside the FFT box"));
            }
            let plane = index % (n1 * n2);
            first[plane] = true;
            second[plane % n2] = true;
        }
        Ok(Self {
            dimensions: plan.dimensions,
            second,
            first,
        })
    }

    /// Whether the pass along `axis` runs for the line at `offset` within
    /// its block.
    fn wants(&self, axis: usize, offset: usize) -> bool {
        match axis {
            0 => self.first[offset],
            1 => self.second[offset],
            _ => true,
        }
    }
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

    /// The values without their accounting guard: the caller owns the storage
    /// and its accounting from here, as it would a copy of [`Self::values`].
    #[must_use]
    pub fn into_values(self) -> Vec<[R; 2]> {
        self.values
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
        let scratch_bytes = class((self.longest * batch_width(self.longest)) as u64 * 48 + 65536);
        WorkPlan {
            retained_bytes,
            scratch_bytes,
            peak_bytes: retained_bytes + scratch_bytes,
        }
    }

    /// Scalar-sized retained/scratch classes for [`Self::transform_scalar`].
    /// Includes two scalar channels per point, three buffers of one batch of
    /// longest-axis lines and recursion overhead scaled from 65536 bytes for
    /// f64. Input is additional.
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
            ((self.longest * batch_width(self.longest)) as u64)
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
        self.run(ctx, input, direction, None)
    }

    /// As [`Self::transform`], completing only the lines `keep` names. A
    /// value at a point `keep` was built from is the value [`Self::transform`]
    /// returns there, to the bit; every other value is an intermediate of the
    /// transform (finite, and otherwise unspecified).
    ///
    /// # Errors
    /// As [`Self::transform`]; also refuses a `keep` built for another box.
    pub fn transform_kept<'a>(
        &self,
        ctx: &'a Ctx,
        input: &[[f64; 2]],
        direction: Direction,
        keep: &Keep,
    ) -> Result<Output<'a>> {
        if keep.dimensions != self.dimensions {
            return Err(invalid("the kept lines belong to another FFT box"));
        }
        self.run(ctx, input, direction, Some(keep))
    }

    fn run<'a, R: Real + SampleScalar>(
        &self,
        ctx: &'a Ctx,
        input: &[[R; 2]],
        direction: Direction,
        keep: Option<&Keep>,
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
        transform_box(ctx, self, &mut values, direction, keep)?;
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

/// Lines of a longest axis of `longest` points transformed together: a full
/// batch, or one line when a batch of them would pass [`BATCH_POINTS`].
fn batch_width(longest: usize) -> usize {
    if longest * BATCH_LINES <= BATCH_POINTS {
        BATCH_LINES
    } else {
        1
    }
}

/// Real and imaginary parts of a batch of `W` lines: `re[j][l]` is point `j`
/// of line `l`.
struct Lines<R, const W: usize> {
    re: Vec<[R; W]>,
    im: Vec<[R; W]>,
}

impl<R: Real, const W: usize> Lines<R, W> {
    fn new(len: usize) -> Self {
        Self {
            re: vec![[R::ZERO; W]; len],
            im: vec![[R::ZERO; W]; len],
        }
    }
}

fn transform_box<R: Real>(
    ctx: &Ctx,
    plan: &Plan,
    values: &mut [[R; 2]],
    direction: Direction,
    keep: Option<&Keep>,
) -> Result<()> {
    if batch_width(plan.longest) == BATCH_LINES {
        transform_batched::<R, BATCH_LINES>(ctx, plan, values, direction, keep)
    } else {
        transform_batched::<R, 1>(ctx, plan, values, direction, keep)
    }
}

/// The three passes, `W` lines at a time.
fn transform_batched<R: Real, const W: usize>(
    ctx: &Ctx,
    plan: &Plan,
    values: &mut [[R; 2]],
    direction: Direction,
    keep: Option<&Keep>,
) -> Result<()> {
    let sign = if direction == Direction::Forward {
        -1.
    } else {
        1.
    };
    let mut line = Lines::<R, W>::new(plan.longest);
    let mut transformed = Lines::<R, W>::new(plan.longest);
    let mut scratch = Lines::<R, W>::new(plan.longest);
    let mut starts = [0_usize; W];
    let mut stride = 1;
    for axis in (0..3).rev() {
        let n = plan.dimensions[axis];
        let block = stride * n;
        let scale = R::from_f64(if direction == Direction::Inverse {
            1. / n as f64
        } else {
            1.
        });
        let tables = levels(n, sign);
        let mut held = 0;
        // Transform the lines gathered so far and write them back.
        let mut flush =
            |held: usize, starts: &[usize; W], line: &Lines<R, W>, values: &mut [[R; 2]]| {
                butterfly(
                    (&line.re[..n], &line.im[..n]),
                    1,
                    (&mut transformed.re[..n], &mut transformed.im[..n]),
                    (&mut scratch.re[..n], &mut scratch.im[..n]),
                    &tables,
                );
                for (slot, &start) in starts[..held].iter().enumerate() {
                    for j in 0..n {
                        values[start + j * stride] = [
                            transformed.re[j][slot] * scale,
                            transformed.im[j][slot] * scale,
                        ];
                    }
                }
            };
        for outer in (0..plan.points).step_by(block) {
            for offset in 0..stride {
                ctx.check_cancelled()?;
                if keep.is_some_and(|keep| !keep.wants(axis, offset)) {
                    continue;
                }
                let start = outer + offset;
                // A line of zeros transforms to zeros: every output is
                // accumulated from +0 and zero terms leave it +0, so writing
                // +0 changes no bit. Plain values only: a dual number's zero
                // value can carry a nonzero derivative.
                let mut zero = R::ORDER == 0;
                for j in 0..n {
                    let [re, im] = values[start + j * stride];
                    zero = zero && re.value() == 0.0 && im.value() == 0.0;
                    line.re[j][held] = re;
                    line.im[j][held] = im;
                }
                if zero {
                    for j in 0..n {
                        values[start + j * stride] = [R::ZERO; 2];
                    }
                    continue;
                }
                starts[held] = start;
                held += 1;
                if held == W {
                    flush(held, &starts, &line, values);
                    held = 0;
                }
            }
        }
        if held > 0 {
            // The slots past `held` hold lines of an earlier batch: finite
            // values that are transformed again and not written back.
            flush(held, &starts, &line, values);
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

/// The twiddles of one recursion level of length `len`.
struct Level {
    radix: usize,
    /// `[s * len + k]`: the sine of `sign·2π·((s·k) mod len)/len`.
    sin: Vec<f64>,
    /// The cosines, in the same order.
    cos: Vec<f64>,
}

/// One [`Level`] per recursion level of a length-`n` transform (lengths `n`,
/// `n/r₁`, `n/(r₁r₂)`, … above one). The angle of phase `p` is evaluated once
/// per level by the expression the butterfly once evaluated inline,
/// `(sign·2π·p/len).sin_cos()`, and laid out in the order the outputs read
/// it — input `s` of output `k` reads phase `(s·k) mod len` — so the tables
/// change no bit of any result.
fn levels(n: usize, sign: f64) -> Vec<Level> {
    let mut tables = Vec::new();
    let mut len = n;
    while len > 1 {
        let radix = radix_of(len);
        let angles: Vec<(f64, f64)> = (0..len)
            .map(|phase| (sign * std::f64::consts::TAU * phase as f64 / len as f64).sin_cos())
            .collect();
        let mut sin = Vec::with_capacity(radix * len);
        let mut cos = Vec::with_capacity(radix * len);
        for s in 0..radix {
            for k in 0..len {
                let (a, b) = angles[(s * k) % len];
                sin.push(a);
                cos.push(b);
            }
        }
        tables.push(Level { radix, sin, cos });
        len /= radix;
    }
    tables
}

// Decimation in time: x[r*j+s] gives r transforms of length m=n/r.
// X[k] = sum_s FFT_m(x_s)[k % m] exp(sign*2π i*s*k/n).
// Child output/scratch roles alternate; no recursive allocation is performed.
// Every array holds `W` lines side by side (see [`Lines`]): the loops over a
// line's points are those of a single line, and the innermost loop repeats
// one step for each line of the batch. `levels[0]` holds this level's twiddles
// (see [`levels`]); the terms of each output are accumulated left to right
// from zero, the order of the deterministic serial sum.
type Batch<'a, R, const W: usize> = (&'a [[R; W]], &'a [[R; W]]);
type BatchMut<'a, R, const W: usize> = (&'a mut [[R; W]], &'a mut [[R; W]]);

#[allow(clippy::needless_pass_by_value)] // Pairs of slices, split again for each child transform.
fn butterfly<R: Real, const W: usize>(
    input: Batch<'_, R, W>,
    stride: usize,
    output: BatchMut<'_, R, W>,
    scratch: BatchMut<'_, R, W>,
    levels: &[Level],
) {
    let n = output.0.len();
    if n == 1 {
        output.0[0] = input.0[0];
        output.1[0] = input.1[0];
        return;
    }
    let level = &levels[0];
    let radix = level.radix;
    let m = n / radix;
    if m == 1 {
        // The children are single points: copies of the input.
        for s in 0..radix {
            scratch.0[s] = input.0[s * stride];
            scratch.1[s] = input.1[s * stride];
        }
    } else {
        for s in 0..radix {
            let from = s * stride;
            let part = s * m..(s + 1) * m;
            butterfly(
                (&input.0[from..], &input.1[from..]),
                stride * radix,
                (&mut scratch.0[part.clone()], &mut scratch.1[part.clone()]),
                (&mut output.0[part.clone()], &mut output.1[part]),
                &levels[1..],
            );
        }
    }
    // The first term of every output has the twiddle of phase zero, (sin, cos)
    // = (±0, 1): `a·1 − b·(±0)` and `a·(±0) + b·1` are `a` and `b` (a signed
    // zero at most in place of a zero), and adding either to the +0 the sum
    // starts from gives `a + 0` and `b + 0` exactly. Plain values take that
    // form; a dual number goes through the product, which carries its
    // derivative channels in the general order.
    let plain = R::ORDER == 0;
    for k in 0..n {
        let column = k % m;
        let (mut re, mut im) = ([R::ZERO; W], [R::ZERO; W]);
        if plain {
            let (a, b) = (&scratch.0[column], &scratch.1[column]);
            for l in 0..W {
                re[l] = a[l] + R::ZERO;
                im[l] = b[l] + R::ZERO;
            }
        }
        for s in usize::from(plain)..radix {
            let (a, b) = (&scratch.0[s * m + column], &scratch.1[s * m + column]);
            let sin = R::from_f64(level.sin[s * n + k]);
            let cos = R::from_f64(level.cos[s * n + k]);
            for l in 0..W {
                re[l] += a[l] * cos - b[l] * sin;
                im[l] += a[l] * sin + b[l] * cos;
            }
        }
        output.0[k] = re;
        output.1[k] = im;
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
    use crate::dual::Dual;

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
            transform_box(&ctx, &p, &mut dual, direction, None).unwrap();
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

    /// The transform as it was before lines were batched: one line at a time,
    /// every term through its twiddle product. Kept as the oracle the batched
    /// transform is held to, bit for bit.
    mod reference {
        use super::super::{Direction, Plan, radix_of};

        fn twiddles(n: usize, sign: f64) -> Vec<Vec<(f64, f64)>> {
            let mut tables = Vec::new();
            let mut len = n;
            while len > 1 {
                tables.push(
                    (0..len)
                        .map(|phase| {
                            (sign * std::f64::consts::TAU * phase as f64 / len as f64).sin_cos()
                        })
                        .collect(),
                );
                len /= radix_of(len);
            }
            tables
        }

        fn butterfly(
            input: &[[f64; 2]],
            stride: usize,
            output: &mut [[f64; 2]],
            scratch: &mut [[f64; 2]],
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
            let mut phases = [0_usize; 5];
            for (k, out) in output.iter_mut().enumerate() {
                let column = k % m;
                let mut re = 0.0;
                let mut im = 0.0;
                for s in 0..radix {
                    let (sin, cos) = table[phases[s]];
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

        pub(super) fn transform(
            plan: &Plan,
            input: &[[f64; 2]],
            direction: Direction,
        ) -> Vec<[f64; 2]> {
            let mut values = input.to_vec();
            let mut line = vec![[0.0; 2]; plan.longest];
            let mut transformed = line.clone();
            let mut scratch = line.clone();
            let sign = if direction == Direction::Forward {
                -1.
            } else {
                1.
            };
            let mut stride = 1;
            for axis in (0..3).rev() {
                let n = plan.dimensions[axis];
                let block = stride * n;
                let scale = if direction == Direction::Inverse {
                    1. / n as f64
                } else {
                    1.
                };
                let tables = twiddles(n, sign);
                for outer in (0..plan.points).step_by(block) {
                    for offset in 0..stride {
                        for j in 0..n {
                            line[j] = values[outer + offset + j * stride];
                        }
                        if line[..n].iter().all(|z| z[0] == 0.0 && z[1] == 0.0) {
                            for j in 0..n {
                                values[outer + offset + j * stride] = [0.0; 2];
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
            values
        }
    }

    /// A deterministic field with signed zeros, whole zero lines and zero
    /// planes among ordinary values.
    fn field(plan: &Plan, seed: u64) -> Vec<[f64; 2]> {
        let [_, n1, n2] = plan.dimensions;
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        (0..plan.points)
            .map(|index| {
                let (i0, i1, i2) = (index / (n1 * n2), index / n2 % n1, index % n2);
                let (re, im) = (next(), next());
                if i0 % 3 == 1 && n1 > 1 {
                    [0.0, -0.0]
                } else if i1 % 4 == 2 && i2 % 2 == 0 {
                    [-0.0, 0.0]
                } else if index % 11 == 5 {
                    [re, -0.0]
                } else {
                    [re, im]
                }
            })
            .collect()
    }

    #[test]
    fn the_batched_transform_is_the_line_by_line_transform_to_the_bit() {
        let ctx = Ctx::new();
        let boxes = [
            [1, 1, 1],
            [1, 1, 60],
            [2, 3, 5],
            [4, 6, 9],
            [5, 1, 8],
            [12, 10, 15],
            [16, 18, 20],
            [3, 25, 27],
            [1, 1, 6000],
            [2, 1, 1024],
        ];
        for (seed, dimensions) in boxes.into_iter().enumerate() {
            let plan = Plan::new(dimensions).unwrap();
            let input = field(&plan, seed as u64 + 1);
            for direction in [Direction::Forward, Direction::Inverse] {
                let expected = reference::transform(&plan, &input, direction);
                let got = plan.transform(&ctx, &input, direction).unwrap();
                for (j, (a, b)) in got.values().iter().zip(&expected).enumerate() {
                    assert_eq!(
                        [a[0].to_bits(), a[1].to_bits()],
                        [b[0].to_bits(), b[1].to_bits()],
                        "{dimensions:?} {direction:?} point {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_kept_transform_returns_the_full_transform_at_its_points() {
        let ctx = Ctx::new();
        for dimensions in [[4, 6, 9], [12, 10, 15], [1, 8, 5], [6, 1, 1]] {
            let plan = Plan::new(dimensions).unwrap();
            let input = field(&plan, 7);
            // A scattered subset, the whole box, one point and none.
            let subsets: [Vec<usize>; 4] = [
                (0..plan.points)
                    .filter(|i| i % 7 == 3 || i % 31 == 0)
                    .collect(),
                (0..plan.points).collect(),
                vec![plan.points - 1],
                Vec::new(),
            ];
            for wanted in subsets {
                let keep = Keep::new(&plan, &wanted).unwrap();
                for direction in [Direction::Forward, Direction::Inverse] {
                    let full = plan.transform(&ctx, &input, direction).unwrap();
                    let kept = plan.transform_kept(&ctx, &input, direction, &keep).unwrap();
                    for &index in &wanted {
                        assert_eq!(
                            kept.values()[index].map(f64::to_bits),
                            full.values()[index].map(f64::to_bits),
                            "{dimensions:?} {direction:?} point {index}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kept_lines_are_refused_for_another_box_or_a_point_outside_it() {
        let ctx = Ctx::new();
        let plan = Plan::new([2, 3, 5]).unwrap();
        assert!(Keep::new(&plan, &[30]).is_err());
        let other = Keep::new(&Plan::new([2, 5, 3]).unwrap(), &[0]).unwrap();
        let input = vec![[1.0, 0.0]; 30];
        assert!(
            plan.transform_kept(&ctx, &input, Direction::Forward, &other)
                .is_err()
        );
    }

    #[test]
    fn the_batch_narrows_for_a_long_axis_and_the_scratch_class_does_not_grow() {
        assert_eq!(batch_width(1), BATCH_LINES);
        assert_eq!(batch_width(512), BATCH_LINES);
        assert_eq!(batch_width(513), 1);
        assert_eq!(batch_width(1_000_000), 1);
        let long = Plan::new([1, 1, 1_000_000]).unwrap().work_plan();
        assert_eq!(long.scratch_bytes, class(1_000_000 * 48 + 65536));
        // A batch of short lines stays inside the allowance a single line had.
        let short = Plan::new([60, 60, 64]).unwrap().work_plan();
        assert_eq!(short.scratch_bytes, class(64 * 48 + 65536));
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn batched_against_line_by_line_timing() {
        let ctx = Ctx::new();
        for dimensions in [[60, 60, 60], [60, 60, 64]] {
            let plan = Plan::new(dimensions).unwrap();
            let input = field(&plan, 3);
            for direction in [Direction::Forward, Direction::Inverse] {
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    std::hint::black_box(reference::transform(&plan, &input, direction));
                }
                let old = t.elapsed().as_secs_f64() / 20.0;
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    std::hint::black_box(plan.transform(&ctx, &input, direction).unwrap());
                }
                let new = t.elapsed().as_secs_f64() / 20.0;
                eprintln!(
                    "{dimensions:?} {direction:?}: old {:.2} ms, new {:.2} ms, x{:.2}",
                    old * 1e3,
                    new * 1e3,
                    old / new
                );
            }
        }
    }
}
