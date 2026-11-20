//! Independent references for the differentiable invariant-subspace split.
//!
//! Only gauge-invariant quantities are held to a reference: block projectors,
//! the power sums of a block (its spectrum as a set) and the defining
//! identities. Three references, none of them the code under test:
//!
//! - closed forms. For `A(s,t) = Q(s,t) D(s,t) Q(s,t)ᵀ` with
//!   `Q = exp(sK₁ + tK₂) Q₀`, the projector onto a group of columns of `Q` is
//!   `Q E Qᵀ` whatever `D` does, so its derivatives are commutators with the
//!   generators, written out here on plain matrices. The 2×2 avoided crossing
//!   has its projector and eigenvalue in elementary functions;
//! - central differences of the `f64` eigensolver, at two steps;
//! - central differences of the next-lower order for the mixed derivative.
//!
//! The frames themselves are held only to what their contract says: the value
//! channel is the eigensolver's bits, the gauge condition holds at first
//! order, and their mixed derivative is shown to depend on the nesting order.
//!
//! The eigensolver underneath is not exact, and two groups of tests say what
//! follows from that. A coupling it leaves across the cut because it lay below
//! its absolute stop is reported, and the certificate is held in a unit that
//! carries it. A gap that does not stand clear of the solver's accuracy is
//! refused whatever floor the caller set; those tests name the wrong number
//! the split would otherwise have returned.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual, Real},
    linalg::{eigh, expm_skew},
    scalar::Scalar,
    spectral::{
        Gap, Gauge, INVARIANT_SPLIT_CERTIFICATE, InvariantSplit, RESOLUTION, gap_resolution,
        invariant_split, invariant_split_workspace_bytes,
    },
};

type Third = Dual<HyperDual>;

const FLOOR: Gap = Gap {
    relative: 0.,
    absolute: 1e-3,
};

// ---------------------------------------------------------------------------
// Plain-matrix helpers and fixtures.
// ---------------------------------------------------------------------------

fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}

fn seed(c: [f64; 4]) -> HyperDual {
    let mut v = HyperDual::directions(c[0], c[1], c[2]);
    v.derivative.derivative = c[3];
    v
}

/// One channel of a hyper-dual matrix, as a plain matrix.
fn channel(m: &Matrix<HyperDual>, c: usize) -> Matrix<f64> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|&v| channels(v)[c]).collect(),
    )
    .unwrap()
}

/// The hyper-dual matrix with the four given channels.
fn lift(c: [&Matrix<f64>; 4]) -> Matrix<HyperDual> {
    let data = (0..c[0].as_slice().len())
        .map(|i| seed(c.map(|m| m.as_slice()[i])))
        .collect();
    Matrix::from_col_major(c[0].rows(), c[0].cols(), data).unwrap()
}

/// A plain matrix as a hyper-dual constant.
fn constant(m: &Matrix<f64>) -> Matrix<HyperDual> {
    let zero = Matrix::zeros(m.rows(), m.cols());
    lift([m, &zero, &zero, &zero])
}

/// The first derivative direction and the value, as the scalar one level down.
fn first(m: &Matrix<HyperDual>) -> Matrix<Dual> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|v| v.value).collect(),
    )
    .unwrap()
}

/// The same path with its two directions exchanged between the nesting levels.
fn exchanged(m: &Matrix<HyperDual>) -> Matrix<HyperDual> {
    lift([
        &channel(m, 0),
        &channel(m, 2),
        &channel(m, 1),
        &channel(m, 3),
    ])
}

fn noise(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state % 10_000) as f64 / 10_000. - 0.5
}

fn symmetric(n: usize, mut state: u64, scale: f64) -> Matrix<f64> {
    let mut a = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = scale * noise(&mut state);
            a.set(i, j, v);
            a.set(j, i, v);
        }
    }
    a
}

fn skew(n: usize, mut state: u64, scale: f64) -> Matrix<f64> {
    let mut k = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..i {
            let v = scale * noise(&mut state);
            k.set(i, j, v);
            k.set(j, i, -v);
        }
    }
    k
}

fn diagonal<T: Real>(d: &[T]) -> Matrix<T> {
    let mut m = Matrix::zeros(d.len(), d.len());
    for (i, &v) in d.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}

fn sum(a: &Matrix<f64>, factor: f64, b: &Matrix<f64>) -> Matrix<f64> {
    a.axpy(factor, b).unwrap()
}

fn commutator(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    sum(&a.matmul(b).unwrap(), -1., &b.matmul(a).unwrap())
}

fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    sum(a, -1., b).max_abs()
}

/// `(m + mᵀ) / 2`, exactly symmetric in every channel.
fn symmetrized<T: Real>(m: &Matrix<T>) -> Matrix<T> {
    let sum = m.axpy(T::ONE, &m.transpose()).unwrap();
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        sum.as_slice()
            .iter()
            .map(|&v| v * T::from_f64(0.5))
            .collect(),
    )
    .unwrap()
}

fn trace<T: Real>(m: &Matrix<T>) -> T {
    let mut total = T::ZERO;
    for i in 0..m.rows() {
        total += m.get(i, i);
    }
    total
}

/// `Tr(M)`, `Tr(M²)`, `Tr(M³)`: the spectrum of a block as a set.
fn power_sums<T: Real>(m: &Matrix<T>) -> [T; 3] {
    let square = m.matmul(m).unwrap();
    let cube = square.matmul(m).unwrap();
    [trace(m), trace(&square), trace(&cube)]
}

/// A rotated family with a closed-form projector.
struct Family {
    /// `Q D Qᵀ`, exactly symmetric in every channel.
    a: Matrix<HyperDual>,
    /// The eigenvalues, with the derivatives they were given.
    d: Vec<HyperDual>,
    q0: Matrix<f64>,
    k1: Matrix<f64>,
    k2: Matrix<f64>,
}

impl Family {
    /// `Q = exp(sK₁ + tK₂) Q₀` at `s = t = 0`, written out to second order:
    /// `1 + sK₁ + tK₂ + st (K₁K₂ + K₂K₁)/2`, which is orthogonal as a
    /// truncated series because the generators are skew.
    fn new(d: Vec<HyperDual>, state: u64, generator: f64) -> Self {
        Self::rotated(d, state, generator, 0.8)
    }

    /// The same family with `Q₀ = exp(K₀)` for a generator of entries up to
    /// `rotation / 2`: a small one leaves `A` within that of diagonal.
    fn rotated(d: Vec<HyperDual>, state: u64, generator: f64, rotation: f64) -> Self {
        let n = d.len();
        let q0 = expm_skew(&skew(n, state, rotation)).unwrap();
        let k1 = skew(n, state + 1, generator);
        let k2 = skew(n, state + 2, generator);
        let mixed = sum(&k1.matmul(&k2).unwrap(), 1., &k2.matmul(&k1).unwrap());
        let half = Matrix::from_col_major(n, n, mixed.as_slice().iter().map(|v| 0.5 * v).collect())
            .unwrap();
        let q = lift([&Matrix::identity(n), &k1, &k2, &half])
            .matmul(&constant(&q0))
            .unwrap();
        let a = q
            .matmul(&diagonal(&d))
            .unwrap()
            .matmul(&q.transpose())
            .unwrap();
        Self {
            a: symmetrized(&a),
            d,
            q0,
            k1,
            k2,
        }
    }

    /// The four channels of the projector onto the first `k` columns of `Q`:
    /// `P`, `[K₁,P]`, `[K₂,P]` and `([K₁,[K₂,P]] + [K₂,[K₁,P]])/2`.
    fn projector(&self, k: usize) -> [Matrix<f64>; 4] {
        let n = self.d.len();
        let mut e = Matrix::zeros(n, n);
        for i in 0..k {
            e.set(i, i, 1.);
        }
        let p = self
            .q0
            .matmul(&e)
            .unwrap()
            .matmul(&self.q0.transpose())
            .unwrap();
        let p1 = commutator(&self.k1, &p);
        let p2 = commutator(&self.k2, &p);
        let both = sum(&commutator(&self.k1, &p2), 1., &commutator(&self.k2, &p1));
        let mixed = Matrix::from_col_major(n, n, both.as_slice().iter().map(|v| 0.5 * v).collect())
            .unwrap();
        [p, p1, p2, mixed]
    }

    fn norm(&self) -> f64 {
        self.d.iter().fold(0_f64, |m, v| m.max(v.value().abs()))
    }

    fn gap(&self, k: usize) -> f64 {
        self.d[k].value() - self.d[k - 1].value()
    }
}

/// The certificate's unit in each channel: `max(1, ‖A‖, residual/ε)/gap`,
/// times the direction norms over the gap.
///
/// `residual` is the coupling the eigensolver left across the cut. A fixture
/// the solver converges on to rounding is held with `residual = 0`, which is
/// the stricter claim; one whose coupling lies below the solver's stop passes
/// the coupling, computed from the fixture and not read from the result.
fn units(a: &Matrix<HyperDual>, norm: f64, gap: f64, residual: f64) -> [f64; 4] {
    let size = |c: usize| channel(a, c).norm();
    let lead = norm.max(1.).max(residual / f64::EPSILON) / gap;
    [
        lead,
        lead * size(1) / gap,
        lead * size(2) / gap,
        lead * (size(1) * size(2) / (gap * gap) + size(3) / gap),
    ]
}

/// What a projector channel may be off by: the certified tolerance of its
/// derivative order in the certificate's unit. The value channel is not a
/// certified order; it is the eigensolver's accuracy over the gap, and is held
/// to a figure of its own in the same unit.
fn allowed(c: usize, unit: [f64; 4]) -> f64 {
    let tolerance = match c {
        0 => 1e-13,
        3 => INVARIANT_SPLIT_CERTIFICATE.tolerance(2),
        _ => INVARIANT_SPLIT_CERTIFICATE.tolerance(1),
    };
    tolerance * unit[c]
}

fn degenerate_six() -> Family {
    // Degenerate inside both blocks at the expansion point, and split at
    // first order by the derivatives: no eigenvector of these has a
    // derivative, and the subspaces do.
    Family::new(
        vec![
            seed([1., 0.3, -0.2, 0.1]),
            seed([1., -0.4, 0.5, 0.2]),
            seed([1.5, 0.2, 0.1, -0.3]),
            seed([4., 0.6, -0.1, 0.4]),
            seed([4., -0.5, 0.3, 0.2]),
            seed([6., 0.1, 0.7, -0.6]),
        ],
        0x9E37_79B9,
        0.6,
    )
}

fn degenerate_forty() -> Family {
    // Above the eigensolver's Jacobi dimension, so the QL path is underneath;
    // eigenvalues repeat in groups of five on both sides of the cut.
    let mut state = 7_u64;
    let d = (0..40)
        .map(|i| {
            let level = f64::from(u8::try_from(i / 5).unwrap());
            let value = if i < 20 { level } else { level + 3. };
            seed([
                value,
                noise(&mut state),
                noise(&mut state),
                noise(&mut state),
            ])
        })
        .collect();
    Family::new(d, 0x51_7C_C1, 0.08)
}

/// Evenly spaced eigenvalues with the two at the cut `gap` apart, nothing
/// degenerate: the cut is the only narrow place in the spectrum.
fn narrow(n: usize, gap: f64) -> Family {
    let k = n / 2;
    let mut state = 5_u64;
    let d = (0..n)
        .map(|i| {
            let value = if i < k {
                0.5 * i as f64
            } else {
                0.5 * (i - 1) as f64 + gap
            };
            seed([
                value,
                noise(&mut state),
                noise(&mut state),
                noise(&mut state),
            ])
        })
        .collect();
    Family::new(d, 77, 0.3 / (n as f64).sqrt())
}

// ---------------------------------------------------------------------------
// Closed forms.
// ---------------------------------------------------------------------------

#[test]
fn block_projectors_match_the_commutator_closed_form_with_degenerate_blocks() {
    assert_eq!(INVARIANT_SPLIT_CERTIFICATE.order(), 2);
    let ctx = Ctx::new();
    for (family, k) in [(degenerate_six(), 3), (degenerate_forty(), 20)] {
        let n = family.d.len();
        let out = invariant_split(&ctx, &family.a, k, FLOOR).unwrap();
        assert_eq!(out.gauge, Gauge::Transported);
        let found = out.gap.unwrap();
        assert!(
            (found - family.gap(k)).abs() < 1e-12,
            "n = {n}: gap {found}"
        );
        assert_eq!(out.gap_floor.to_bits(), 1e-3_f64.to_bits());

        let unit = units(&family.a, family.norm(), family.gap(k), 0.);
        let expected = family.projector(k);
        let lower = out.lower_projector().unwrap();
        let upper = out.upper_projector().unwrap();
        let identity = Matrix::<f64>::identity(n);
        let zero = Matrix::<f64>::zeros(n, n);
        for c in 0..4 {
            let error = max_difference(&channel(&lower, c), &expected[c]);
            assert!(
                error <= allowed(c, unit),
                "n = {n}, channel {c}: projector error {error:e} against unit {:e}",
                unit[c]
            );
            // The two projectors resolve the identity in every channel.
            let complement = sum(if c == 0 { &identity } else { &zero }, -1., &expected[c]);
            let error = max_difference(&channel(&upper, c), &complement);
            assert!(
                error <= allowed(c, unit),
                "n = {n}, channel {c}: complement error {error:e}"
            );
        }
    }
}

/// The certificate's unit carries `max(1, ‖A‖)/gap` beside the direction
/// norms, because the eigensolver's residual is divided by the gap before the
/// perturbation is. This is the test that says so: across four decades of gap
/// the error stays inside the same tolerance in that unit. Without the factor
/// it would not: at a gap of `1e-6` the first-order error was some `1e-10` of
/// `‖A₁‖/gap` when the figure was set, an observation nothing here holds.
#[test]
fn the_certified_measure_holds_as_the_gap_at_the_cut_narrows() {
    let ctx = Ctx::new();
    for gap in [1e-2, 1e-4, 1e-6] {
        for n in [6, 40] {
            let family = narrow(n, gap);
            let k = n / 2;
            assert!((family.gap(k) - gap).abs() <= 1e-15);
            let floor = Gap {
                relative: 0.,
                absolute: 0.1 * gap,
            };
            let out = invariant_split(&ctx, &family.a, k, floor).unwrap();
            assert!((out.gap.unwrap() - gap).abs() <= 1e-3 * gap, "n = {n}");
            let unit = units(&family.a, family.norm(), gap, 0.);
            let expected = family.projector(k);
            let projector = out.lower_projector().unwrap();
            for c in 0..4 {
                let error = max_difference(&channel(&projector, c), &expected[c]);
                assert!(
                    error <= allowed(c, unit),
                    "gap {gap:e}, n = {n}, channel {c}: {error:e} against unit {:e}",
                    unit[c]
                );
            }
            // The same matrix is refused by a floor above its gap.
            let above = Gap {
                relative: 0.,
                absolute: 10. * gap,
            };
            assert_eq!(
                invariant_split(&ctx, &family.a, k, above)
                    .unwrap_err()
                    .code(),
                "UNSUPPORTED"
            );
        }
    }
}

#[test]
fn block_power_sums_follow_the_eigenvalues_given_to_each_block() {
    let ctx = Ctx::new();
    for (family, k) in [(degenerate_six(), 3), (degenerate_forty(), 20)] {
        let n = family.d.len();
        let out = invariant_split(&ctx, &family.a, k, FLOOR).unwrap();
        for (block, d) in [
            (&out.lower_block, &family.d[..k]),
            (&out.upper_block, &family.d[k..]),
        ] {
            let got = power_sums(block);
            for (p, got) in got.into_iter().enumerate() {
                let power = i32::try_from(p).unwrap() + 1;
                let mut want = HyperDual::ZERO;
                for &value in d {
                    want += value.powi(power);
                }
                for (c, (a, b)) in channels(got).into_iter().zip(channels(want)).enumerate() {
                    let scale = family.norm().powi(power) * d.len() as f64;
                    assert!(
                        (a - b).abs() <= 1e-13 * scale,
                        "n = {n}, power {power}, channel {c}: {a} != {b}"
                    );
                }
            }
        }
    }
}

/// A returned block is exactly symmetric in every channel, so it can be split
/// again; the composed frame spans a subspace of the original matrix, and its
/// projector has the same closed form. This holds the whole derivative content
/// of a block, not only its power sums.
#[test]
fn a_returned_block_splits_again_into_the_nested_subspace() {
    let ctx = Ctx::new();
    let family = degenerate_six();
    let outer = invariant_split(&ctx, &family.a, 3, FLOOR).unwrap();
    for block in [&outer.lower_block, &outer.upper_block] {
        assert_eq!(block, &block.transpose());
    }
    // Eigenvalues (1, 1 | 1.5) of the lower block.
    let inner = invariant_split(&ctx, &outer.lower_block, 2, FLOOR).unwrap();
    assert!((inner.gap.unwrap() - 0.5).abs() < 1e-12);
    let frame = outer.lower.matmul(&inner.lower).unwrap();
    let projector = frame.matmul(&frame.transpose()).unwrap();
    for (c, expected) in family.projector(2).iter().enumerate() {
        let error = max_difference(&channel(&projector, c), expected);
        assert!(
            error <= 1e-13,
            "channel {c}: nested projector error {error:e}"
        );
    }
}

/// `[[t, d], [d, −t]]`: eigenvalues `∓r`, `r = √(t² + d²)`, gap `2r`, lower
/// projector `(1 − A/r)/2`. The gap closes to `2d` at `t = 0`.
#[test]
fn an_avoided_crossing_is_refused_below_the_floor_and_exact_above_it() {
    let ctx = Ctx::new();
    let d = 1e-6;
    let wide = Gap {
        relative: 0.,
        absolute: 1e-5,
    };
    let narrow = Gap {
        relative: 0.,
        absolute: 1e-7,
    };
    for t0 in [0., 1e-6, -3e-6, 0.3] {
        // The same direction at both levels: the mixed channel is d²/dt².
        let t = HyperDual::directions(t0, 1., 1.);
        let off = HyperDual::from_f64(d);
        let a = Matrix::from_col_major(2, 2, vec![t, off, off, -t]).unwrap();
        let r = (t * t + off * off).sqrt();
        let half = HyperDual::from_f64(0.5);
        let expected = [
            half * (HyperDual::ONE - t / r),
            -half * off / r,
            -half * off / r,
            half * (HyperDual::ONE + t / r),
        ];
        let gap = 2. * r.value();

        // The guard reads values, so every scalar refuses the same matrices.
        let refused = gap <= wide.absolute;
        assert_eq!(refused, t0.abs() < 1e-5);
        let plain = channel(&a, 0);
        let codes = [
            invariant_split(&ctx, &plain, 1, wide).map(|_| ()),
            invariant_split(&ctx, &first(&a), 1, wide).map(|_| ()),
            invariant_split(&ctx, &a, 1, wide).map(|_| ()),
        ];
        for result in codes {
            if refused {
                let error = result.unwrap_err();
                assert_eq!(error.code(), "UNSUPPORTED");
                let text = error.to_string();
                assert!(text.contains("eigenvalue gap"), "{text}");
                assert!(text.contains("floor"), "{text}");
            } else {
                result.unwrap();
            }
        }

        let out = invariant_split(&ctx, &a, 1, narrow).unwrap();
        assert!((out.gap.unwrap() - gap).abs() <= 1e-15 * gap.max(1.));
        assert_eq!(out.gap_floor.to_bits(), 1e-7_f64.to_bits());
        let unit = units(&a, r.value(), gap, 0.);
        let projector = out.lower_projector().unwrap();
        for c in 0..4 {
            let scale = expected
                .iter()
                .fold(1_f64, |m, &v| m.max(channels(v)[c].abs()));
            for (got, want) in projector.as_slice().iter().zip(expected) {
                let error = (channels(*got)[c] - channels(want)[c]).abs();
                assert!(error <= allowed(c, unit), "t = {t0}, channel {c}");
                // One Jacobi rotation diagonalises a 2×2 exactly, so this
                // family is far inside its certificate.
                assert!(
                    error <= 1e-12 * scale,
                    "t = {t0}, channel {c}: {error:e} of {scale:e}"
                );
            }
            let lower = channels(out.lower_block.get(0, 0))[c];
            let upper = channels(out.upper_block.get(0, 0))[c];
            let want = channels(r)[c];
            let scale = want.abs().max(1.);
            assert!(
                (lower + want).abs() <= 1e-12 * scale,
                "t = {t0}, channel {c}"
            );
            assert!(
                (upper - want).abs() <= 1e-12 * scale,
                "t = {t0}, channel {c}"
            );
        }
    }
}

#[test]
fn a_relative_floor_scales_with_the_largest_eigenvalue() {
    let ctx = Ctx::new();
    let family = degenerate_six();
    // ‖A‖ = 6 and the gap at the cut is 2.5.
    let admitted = Gap {
        relative: 0.4,
        absolute: 1e-9,
    };
    let out = invariant_split(&ctx, &family.a, 3, admitted).unwrap();
    assert!((out.gap_floor - 2.4).abs() < 1e-12, "{}", out.gap_floor);
    let refused = Gap {
        relative: 0.42,
        absolute: 1e-9,
    };
    assert_eq!(
        invariant_split(&ctx, &family.a, 3, refused)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    // The absolute term wins where it is the larger one.
    let absolute = Gap {
        relative: 0.1,
        absolute: 2.6,
    };
    assert_eq!(
        invariant_split(&ctx, &family.a, 3, absolute)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    // A separation of exactly zero is refused by any floor: 1 | 1 here, on a
    // diagonal, where the eigensolver returns the two values bit-equal. A
    // degeneracy of a rotated matrix comes back split by rounding and passes
    // this floor; the resolution refuses it, in the tests further down.
    let tiny = Gap {
        relative: 0.,
        absolute: f64::MIN_POSITIVE,
    };
    let mut exact = Matrix::<Dual>::zeros(3, 3);
    for (i, value) in [1., 1., 2.].into_iter().enumerate() {
        exact.set(i, i, Dual::variable(value));
    }
    assert_eq!(
        invariant_split(&ctx, &exact, 1, tiny).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert!(invariant_split(&ctx, &exact, 2, tiny).is_ok());
}

// ---------------------------------------------------------------------------
// The eigensolver's accuracy: the residual it leaves, and the gaps it does not
// resolve.
// ---------------------------------------------------------------------------

/// `[[t, d], [d, −t]]` seeded along `t` at both levels, with its lower
/// projector `(1 − A/r)/2` in closed form and `r = √(t² + d²)`.
fn crossing(t0: f64, d: f64) -> (Matrix<HyperDual>, [HyperDual; 4], f64) {
    let t = HyperDual::directions(t0, 1., 1.);
    let off = HyperDual::from_f64(d);
    let a = Matrix::from_col_major(2, 2, vec![t, off, off, -t]).unwrap();
    let r = (t * t + off * off).sqrt();
    let half = HyperDual::from_f64(0.5);
    let expected = [
        half * (HyperDual::ONE - t / r),
        -half * off / r,
        -half * off / r,
        half * (HyperDual::ONE + t / r),
    ];
    (a, expected, r.value())
}

/// The largest error of a projector channel against its closed form.
fn projector_error(out: &InvariantSplit<HyperDual>, expected: &[HyperDual; 4], c: usize) -> f64 {
    let projector = out.lower_projector().unwrap();
    projector
        .as_slice()
        .iter()
        .zip(expected)
        .fold(0_f64, |m, (got, want)| {
            m.max((channels(*got)[c] - channels(*want)[c]).abs())
        })
}

/// The eigensolver for dimensions up to 32 stops on an absolute off-diagonal
/// of `1e-14` and leaves a smaller coupling where it is. With the coupling of
/// the avoided crossing at or below that, the frames come back as the
/// coordinate axes and the split differentiates those: the projector is off by
/// `d/gap` and its derivatives by `√2 d` and `4 d` in the certificate's unit.
/// The certificate is stated in a unit that carries the residual for this
/// reason, and held here; the same figure without that term fails, which the
/// test also shows, so that the term is not decoration.
#[test]
fn a_coupling_below_the_eigensolvers_stop_is_reported_and_carried_by_the_certificate() {
    let ctx = Ctx::new();
    for d in [5e-15, 9e-15, 1e-14] {
        for t0 in [5e-3, 5e-5, 5e-7] {
            let (a, expected, r) = crossing(t0, d);
            let gap = 2. * r;
            let floor = Gap {
                relative: 0.,
                absolute: 0.1 * gap,
            };
            let out = invariant_split(&ctx, &a, 1, floor).unwrap();
            // Left alone: the frames are the axes, and what they leave across
            // the cut is the coupling itself.
            assert_eq!(channel(&out.lower, 0).as_slice(), &[0., 1.]);
            assert_eq!(channel(&out.upper, 0).as_slice(), &[1., 0.]);
            let residual = out.residual.unwrap();
            assert!(
                (residual - d).abs() <= 1e-12 * d,
                "d = {d:e}: residual {residual:e}"
            );
            assert_eq!(
                out.gap_resolution.unwrap().to_bits(),
                gap_resolution(2, t0, residual).to_bits()
            );
            assert!(out.gap.unwrap() > out.gap_resolution.unwrap());

            // The subspace is off by the residual over the gap …
            let value = projector_error(&out, &expected, 0);
            assert!(
                value <= d / gap && value >= 0.4 * d / gap,
                "d = {d:e}, t = {t0:e}: projector off by {value:e}"
            );
            // … and the derivatives by that much of their size: inside the
            // certificate with the residual in its unit, outside it without.
            let with = units(&a, r, gap, d);
            let without = units(&a, r, gap, 0.);
            for c in 1..4 {
                let error = projector_error(&out, &expected, c);
                assert!(
                    error <= allowed(c, with),
                    "d = {d:e}, t = {t0:e}, channel {c}: {error:e} against unit {:e}",
                    with[c]
                );
                assert!(
                    error > 3. * allowed(c, without),
                    "d = {d:e}, t = {t0:e}, channel {c}: the residual term is not needed here"
                );
            }
        }
    }
    // Just above the stop the solver rotates, the residual is rounding, and
    // the stricter unit holds again.
    for t0 in [5e-3, 5e-5, 5e-7] {
        let (a, expected, r) = crossing(t0, 2e-14);
        let gap = 2. * r;
        let floor = Gap {
            relative: 0.,
            absolute: 0.1 * gap,
        };
        let out = invariant_split(&ctx, &a, 1, floor).unwrap();
        assert!(out.residual.unwrap() <= 4. * f64::EPSILON * r);
        let unit = units(&a, r, gap, 0.);
        for c in 0..4 {
            let error = projector_error(&out, &expected, c);
            assert!(error <= allowed(c, unit), "t = {t0:e}, channel {c}");
        }
    }
}

/// The same with nine couplings at once: both blocks exactly degenerate, `gap`
/// apart, and rotated by so little that every coupling across the cut is below
/// the solver's stop. The residual is their Frobenius norm, read off the input
/// here because the frames are the coordinate axes.
#[test]
fn several_couplings_below_the_stop_add_in_the_residual_and_stay_certified() {
    let ctx = Ctx::new();
    for gap in [1e-2, 1e-4, 1e-6] {
        let d = vec![
            seed([0., 0.3, -0.2, 0.1]),
            seed([0., -0.4, 0.5, 0.2]),
            seed([0., 0.2, 0.1, -0.3]),
            seed([gap, 0.6, -0.1, 0.4]),
            seed([gap, -0.5, 0.3, 0.2]),
            seed([gap, 0.1, 0.7, -0.6]),
        ];
        // Couplings are `gap · K₀`, so entries of `K₀` up to `9e-15/gap`.
        let family = Family::rotated(d, 0xA5A5, 0.3, 1.8e-14 / gap);
        let plain = channel(&family.a, 0);
        let mut squares = 0.;
        let mut largest = 0_f64;
        for j in 0..3 {
            for i in 3..6 {
                squares += plain.get(i, j) * plain.get(i, j);
                largest = largest.max(plain.get(i, j).abs());
            }
        }
        let coupling = squares.sqrt();
        assert!(
            largest <= 1e-14 && coupling > 1e-14,
            "gap {gap:e}: largest {largest:e}, norm {coupling:e}"
        );

        let floor = Gap {
            relative: 0.,
            absolute: 0.1 * gap,
        };
        let out = invariant_split(&ctx, &family.a, 3, floor).unwrap();
        // The solver left the matrix alone: the lower subspace is the first
        // three axes exactly.
        let mut axes = Matrix::<f64>::zeros(6, 6);
        for i in 0..3 {
            axes.set(i, i, 1.);
        }
        assert_eq!(channel(&out.lower_projector().unwrap(), 0), axes);
        let residual = out.residual.unwrap();
        assert!(
            (residual - coupling).abs() <= 1e-12 * coupling,
            "gap {gap:e}: residual {residual:e} against {coupling:e}"
        );

        let unit = units(&family.a, family.norm(), gap, coupling);
        let without = units(&family.a, family.norm(), gap, 0.);
        let expected = family.projector(3);
        let projector = out.lower_projector().unwrap();
        for c in 0..4 {
            let error = max_difference(&channel(&projector, c), &expected[c]);
            assert!(
                error <= allowed(c, unit),
                "gap {gap:e}, channel {c}: {error:e} against unit {:e}",
                unit[c]
            );
            // The derivative channels are outside the figure without the
            // residual term here as well, by a factor of two to three.
            if c > 0 {
                assert!(
                    error > allowed(c, without),
                    "gap {gap:e}, channel {c}: the residual term is not needed here"
                );
            }
        }
    }
}

/// On a fixture the solver converges on, the residual is rounding: of the
/// size of what a second evaluation of the same contraction differs by. It is
/// then noise, and this holds its size and not its digits; the two tests above
/// hold its digits where it is a coupling the solver left.
#[test]
fn the_residual_of_a_converged_solve_is_at_rounding_level() {
    let ctx = Ctx::new();
    for (a, k) in [
        (degenerate_six().a, 3),
        (dense_path(), 2),
        (degenerate_forty().a, 20),
        (narrow(40, 1e-6).a, 20),
    ] {
        let n = a.rows();
        let plain = channel(&a, 0);
        let (values, vectors) = eigh(&ctx, &plain).unwrap();
        let norm = values.iter().fold(0_f64, |m, v| m.max(v.abs()));
        // `uᵢᵀ A lⱼ` by plain loops over the eigensolver's columns.
        let mut squares = 0.;
        for j in 0..k {
            for i in k..n {
                let mut entry = 0.;
                for p in 0..n {
                    for q in 0..n {
                        entry += vectors.get(p, i) * plain.get(p, q) * vectors.get(q, j);
                    }
                }
                squares += entry * entry;
            }
        }
        let recomputed = squares.sqrt();
        let rounding = n as f64 * f64::EPSILON * norm;
        let out = invariant_split(&ctx, &a, k, FLOOR_NONE).unwrap();
        let residual = out.residual.unwrap();
        assert!(
            (residual - recomputed).abs() <= rounding,
            "n = {n}: residual {residual:e} against {recomputed:e}"
        );
        // Rounding level means a few `n ε ‖A‖`, not less than one: the Jacobi
        // path was seen a third above it on a dense matrix of dimension 16.
        assert!(
            residual <= 4. * rounding,
            "n = {n}: {residual:e} above {rounding:e}"
        );
        // The resolution is the published rule on those two numbers.
        assert_eq!(
            out.gap_resolution.unwrap().to_bits(),
            gap_resolution(n, norm, residual).to_bits()
        );
        assert!((out.gap_resolution.unwrap() - (residual + rounding) / 1e-6).abs() <= 1e-9);
    }
    assert_eq!(RESOLUTION.to_bits(), 1e-6_f64.to_bits());
    // (3e-15 + 4 ε · 2) / 1e-6, by hand.
    let by_hand = (3e-15 + 4. * 2.220_446_049_250_313e-16 * 2.) / 1e-6;
    assert!((gap_resolution(4, 2., 3e-15) - by_hand).abs() <= 1e-22);
}

/// A floor so small that it states nothing about this matrix.
const FLOOR_NONE: Gap = Gap {
    relative: 0.,
    absolute: f64::MIN_POSITIVE,
};

fn refused_as_unresolved<T: qemicore_tensor::spectral::Spectral>(
    a: &Matrix<T>,
    k: usize,
    floor: Gap,
    what: &str,
) {
    let error = invariant_split(&Ctx::new(), a, k, floor)
        .map(|out| (out.gap, out.gap_floor))
        .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{what}");
    let text = error.to_string();
    assert!(text.contains("does not resolve"), "{what}: {text}");
    assert!(text.contains("whatever floor"), "{what}: {text}");
}

/// A gap inside the eigensolver's own accuracy is refused whatever the floor.
/// Each case is one the caller's floor admits, and each names the number the
/// split returned before it measured what its frames leave across the cut.
#[test]
fn a_gap_the_eigensolver_does_not_resolve_is_refused_whatever_the_floor() {
    let ctx = Ctx::new();
    // Eigenvalues 1, 2 | 2, 4 of a rotated matrix: the cut runs through an
    // exact degeneracy, which the solver returns split by an ulp or so. The
    // projector does not exist; its "derivative" came back as 1.8e14.
    let d = [1., 2., 2., 4.].map(|value| seed([value, 0.3, -0.2, 0.1]));
    let family = Family::new(d.to_vec(), 0x9E37_79B9, 0.6);
    let (values, _) = eigh(&ctx, &channel(&family.a, 0)).unwrap();
    let split = values[2] - values[1];
    assert!(
        split > f64::MIN_POSITIVE && split < 1e-14,
        "the fixture must pass the floor to test the resolution: {split:e}"
    );
    refused_as_unresolved(&family.a, 2, FLOOR_NONE, "rotated degeneracy");
    refused_as_unresolved(&first(&family.a), 2, FLOOR_NONE, "rotated degeneracy");
    refused_as_unresolved(&channel(&family.a, 0), 2, FLOOR_NONE, "rotated degeneracy");
    // The cuts beside it are a gap of one wide, and fine.
    for k in [1, 3] {
        let out = invariant_split(&ctx, &family.a, k, FLOOR_NONE).unwrap();
        assert!(out.gap.unwrap() > 0.9);
    }

    // The same on a diagonal, where the residual is exactly zero and the two
    // eigenvalues are exactly two ulps apart: the rounding term refuses it.
    let mut diagonal_pair = Matrix::<Dual>::zeros(4, 4);
    for (i, value) in [1., 2., 2. + 2. * f64::EPSILON * 2., 4.]
        .into_iter()
        .enumerate()
    {
        diagonal_pair.set(i, i, Dual::variable(value));
    }
    refused_as_unresolved(&diagonal_pair, 2, FLOOR_NONE, "two ulps apart");

    // The avoided crossing with everything below the solver's stop: frames
    // come back as the axes. Under a relative floor of 1e-6 each of these was
    // accepted, with the off-diagonal of the projector 0 where it is the
    // figure given, and its derivative 0.
    let relative = Gap {
        relative: 1e-6,
        absolute: 0.,
    };
    for (s, t, lost) in [
        (5e-15, 1.5e-15, -0.479),
        // A gap four times the stop, which a rule on the gap alone admits.
        (1e-14, 2.01e-14, -0.223),
        (9e-15, 1e-12, -4.5e-3),
        // No digits at all in the squares of these.
        (1e-200, 3e-201, -0.479),
    ] {
        let (a, _, _) = crossing(t, s);
        // `−s/2r`, the closed form of the entry that came back as zero.
        assert!((-0.5 * s / s.hypot(t) - lost).abs() <= 2e-3 * lost.abs());
        let what = format!("s = {s:e}, t = {t:e}");
        refused_as_unresolved(&a, 1, relative, &what);
        refused_as_unresolved(&first(&a), 1, relative, &what);
        refused_as_unresolved(&channel(&a, 0), 1, relative, &what);
    }

    // One decade up the solver rotates, and the same matrix shape is exact.
    let (s, t) = (1e-13, 3e-14);
    let (a, expected, _) = crossing(t, s);
    let out = invariant_split(&ctx, &a, 1, relative).unwrap();
    assert!(out.gap.unwrap() > 1e6 * out.gap_resolution.unwrap());
    let projector = out.lower_projector().unwrap();
    for c in 0..4 {
        let scale = expected
            .iter()
            .fold(0_f64, |m, &v| m.max(channels(v)[c].abs()));
        let error = projector_error(&out, &expected, c);
        assert!(
            error <= 1e-12 * scale,
            "channel {c}: {error:e} of {scale:e}"
        );
    }
    assert!((channels(projector.get(0, 1))[0] + 0.479).abs() < 1e-3);
}

// ---------------------------------------------------------------------------
// Central differences.
// ---------------------------------------------------------------------------

/// The gauge-invariant content of a split, from the `f64` eigensolver alone:
/// the lower projector and the first two power sums of each block.
fn invariants(a: &Matrix<f64>, k: usize) -> (Matrix<f64>, [f64; 4]) {
    let n = a.rows();
    let (values, vectors) = eigh(&Ctx::new(), a).unwrap();
    let mut projector = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut total = 0.;
            for p in 0..k {
                total += vectors.get(i, p) * vectors.get(j, p);
            }
            projector.set(i, j, total);
        }
    }
    let fold = |range: std::ops::Range<usize>, power: i32| {
        range.fold(0., |total, i| total + values[i].powi(power))
    };
    (
        projector,
        [fold(0..k, 1), fold(0..k, 2), fold(k..n, 1), fold(k..n, 2)],
    )
}

/// The same content of a computed split, one channel at a time.
fn computed<T: Real>(out: &InvariantSplit<T>) -> (Matrix<T>, [T; 4]) {
    let [l1, l2, _] = power_sums(&out.lower_block);
    let [u1, u2, _] = power_sums(&out.upper_block);
    (out.lower_projector().unwrap(), [l1, l2, u1, u2])
}

/// A dense curved path: value, two directions and the path's mixed derivative.
fn dense_path() -> Matrix<HyperDual> {
    let n = 5;
    let a0 = sum(
        &symmetric(n, 11, 0.6),
        1.,
        &diagonal(&[-2., -1.6, 1., 1.4, 2.]),
    );
    lift([
        &a0,
        &symmetric(n, 12, 1.),
        &symmetric(n, 13, 1.),
        &symmetric(n, 14, 1.),
    ])
}

#[test]
fn first_derivatives_match_two_step_differences_of_the_f64_eigensolver() {
    let ctx = Ctx::new();
    let a = dense_path();
    let k = 2;
    let out = invariant_split(&ctx, &a, k, FLOOR).unwrap();
    assert!(out.gap.unwrap() > 1.5);
    let (projector, sums) = computed(&out);
    let a0 = channel(&a, 0);
    for direction in [1, 2] {
        let step = channel(&a, direction);
        // Richardson on two central differences removes the h² term, leaving
        // h⁴ of a fifth derivative and the eigensolver's rounding over h.
        let difference = |h: f64| {
            let (pp, sp) = invariants(&sum(&a0, h, &step), k);
            let (pm, sm) = invariants(&sum(&a0, -h, &step), k);
            let scale = 1. / (2. * h);
            (
                pp.as_slice()
                    .iter()
                    .zip(pm.as_slice())
                    .map(|(p, m)| (p - m) * scale)
                    .collect::<Vec<_>>(),
                [0, 1, 2, 3].map(|i| (sp[i] - sm[i]) * scale),
            )
        };
        let h = 2e-3;
        let (coarse_p, coarse_s) = difference(h);
        let (fine_p, fine_s) = difference(0.5 * h);
        for (i, got) in projector.as_slice().iter().enumerate() {
            let want = (4. * fine_p[i] - coarse_p[i]) / 3.;
            let got = channels(*got)[direction];
            assert!(
                (got - want).abs() <= 1e-9,
                "direction {direction}, entry {i}: {got} != {want}"
            );
        }
        for (i, got) in sums.iter().enumerate() {
            let want = (4. * fine_s[i] - coarse_s[i]) / 3.;
            let got = channels(*got)[direction];
            assert!(
                (got - want).abs() <= 1e-9,
                "direction {direction}, power sum {i}: {got} != {want}"
            );
        }
    }
}

#[test]
fn mixed_derivatives_match_two_step_differences_of_the_first_order_split() {
    let ctx = Ctx::new();
    let a = dense_path();
    let k = 2;
    let (projector, sums) = computed(&invariant_split(&ctx, &a, k, FLOOR).unwrap());
    // Displace along the second direction, carrying the first as a tangent
    // and the path's own mixed derivative into that tangent.
    let displaced = |t: f64| {
        let data = a
            .as_slice()
            .iter()
            .map(|&v| {
                let [base, x, y, xy] = channels(v);
                Dual {
                    value: base + t * y,
                    derivative: x + t * xy,
                }
            })
            .collect();
        let matrix = Matrix::from_col_major(a.rows(), a.cols(), data).unwrap();
        computed(&invariant_split(&ctx, &matrix, k, FLOOR).unwrap())
    };
    let difference = |h: f64| {
        let (pp, sp) = displaced(h);
        let (pm, sm) = displaced(-h);
        let scale = 1. / (2. * h);
        (
            pp.as_slice()
                .iter()
                .zip(pm.as_slice())
                .map(|(p, m)| (p.derivative - m.derivative) * scale)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3].map(|i| (sp[i].derivative - sm[i].derivative) * scale),
        )
    };
    let h = 2e-3;
    let (coarse_p, coarse_s) = difference(h);
    let (fine_p, fine_s) = difference(0.5 * h);
    for (i, got) in projector.as_slice().iter().enumerate() {
        let want = (4. * fine_p[i] - coarse_p[i]) / 3.;
        let got = channels(*got)[3];
        assert!((got - want).abs() <= 1e-9, "entry {i}: {got} != {want}");
    }
    for (i, got) in sums.iter().enumerate() {
        let want = (4. * fine_s[i] - coarse_s[i]) / 3.;
        let got = channels(*got)[3];
        assert!((got - want).abs() <= 1e-9, "power sum {i}: {got} != {want}");
    }
}

// ---------------------------------------------------------------------------
// The gauge.
// ---------------------------------------------------------------------------

#[test]
fn frames_satisfy_their_defining_identities_in_every_channel() {
    let ctx = Ctx::new();
    for (a, k) in [
        (degenerate_six().a, 3),
        (dense_path(), 2),
        (degenerate_forty().a, 20),
    ] {
        let n = a.rows();
        let out = invariant_split(&ctx, &a, k, FLOOR).unwrap();
        let frame_t = out.lower.transpose();
        let residuals = [
            // LᵀL − 1, UᵀU − 1, LᵀU, and the two invariance equations.
            frame_t
                .matmul(&out.lower)
                .unwrap()
                .axpy(-HyperDual::ONE, &Matrix::identity(k))
                .unwrap(),
            out.upper
                .transpose()
                .matmul(&out.upper)
                .unwrap()
                .axpy(-HyperDual::ONE, &Matrix::identity(n - k))
                .unwrap(),
            frame_t.matmul(&out.upper).unwrap(),
            a.matmul(&out.lower)
                .unwrap()
                .axpy(
                    -HyperDual::ONE,
                    &out.lower.matmul(&out.lower_block).unwrap(),
                )
                .unwrap(),
            a.matmul(&out.upper)
                .unwrap()
                .axpy(
                    -HyperDual::ONE,
                    &out.upper.matmul(&out.upper_block).unwrap(),
                )
                .unwrap(),
        ];
        for (which, residual) in residuals.iter().enumerate() {
            for c in 0..4 {
                let error = channel(residual, c).max_abs();
                assert!(
                    error <= 1e-13,
                    "n = {n}, identity {which}, channel {c}: {error:e}"
                );
            }
        }
        // Transported: a first derivative of a frame has no component in the
        // frame's own subspace.
        let l0 = channel(&out.lower, 0);
        let u0 = channel(&out.upper, 0);
        for c in [1, 2] {
            let inside = l0.transpose().matmul(&channel(&out.lower, c)).unwrap();
            assert!(inside.max_abs() <= 1e-13, "n = {n}: {:e}", inside.max_abs());
            let inside = u0.transpose().matmul(&channel(&out.upper, c)).unwrap();
            assert!(inside.max_abs() <= 1e-13, "n = {n}: {:e}", inside.max_abs());
        }
    }
}

/// Parallel transport has curvature: exchanging the two directions between
/// the nesting levels leaves every projector channel alone and rotates the
/// mixed derivative of the frame inside its subspace by `L₀ (X₂ᵀX₁ − X₁ᵀX₂)`,
/// with `Xᵢ = U₀ᵀ Lᵢ` the first-order motion out of the subspace.
#[test]
fn the_mixed_derivative_of_a_frame_depends_on_the_nesting_order() {
    let ctx = Ctx::new();
    let a = dense_path();
    let k = 2;
    let one = invariant_split(&ctx, &a, k, FLOOR).unwrap();
    let other = invariant_split(&ctx, &exchanged(&a), k, FLOOR).unwrap();

    // Value and first-order channels are the same frames, direction for
    // direction, and the projector agrees in its mixed channel too.
    assert_eq!(channel(&one.lower, 0), channel(&other.lower, 0));
    assert_eq!(channel(&one.lower, 1), channel(&other.lower, 2));
    assert_eq!(channel(&one.lower, 2), channel(&other.lower, 1));
    let p = one.lower_projector().unwrap();
    let q = other.lower_projector().unwrap();
    let error = max_difference(&channel(&p, 3), &channel(&q, 3));
    assert!(error <= 1e-12, "projector mixed channel moved by {error:e}");

    let l0 = channel(&one.lower, 0);
    let u0t = channel(&one.upper, 0).transpose();
    let x1 = u0t.matmul(&channel(&one.lower, 1)).unwrap();
    let x2 = u0t.matmul(&channel(&one.lower, 2)).unwrap();
    let rotation = sum(
        &x2.transpose().matmul(&x1).unwrap(),
        -1.,
        &x1.transpose().matmul(&x2).unwrap(),
    );
    let expected = l0.matmul(&rotation).unwrap();
    let moved = sum(&channel(&one.lower, 3), -1., &channel(&other.lower, 3));
    assert!(
        moved.max_abs() > 1e-2,
        "the fixture must have curvature to show: {:e}",
        moved.max_abs()
    );
    let error = max_difference(&moved, &expected);
    assert!(
        error <= 1e-12,
        "holonomy differs from L₀(X₂ᵀX₁ − X₁ᵀX₂) by {error:e}"
    );

    // The block matrices move with the frame; their power sums do not.
    let block_moved = max_difference(
        &channel(&one.lower_block, 3),
        &channel(&other.lower_block, 3),
    );
    assert!(block_moved > 1e-3, "{block_moved:e}");
    for (a, b) in power_sums(&one.lower_block)
        .into_iter()
        .zip(power_sums(&other.lower_block))
    {
        assert!((channels(a)[3] - channels(b)[3]).abs() <= 1e-11);
    }
}

// ---------------------------------------------------------------------------
// Values, determinism and the trivial shapes.
// ---------------------------------------------------------------------------

fn bits<T: Scalar>(m: &Matrix<T>, value: impl Fn(T) -> f64) -> Vec<u64> {
    m.as_slice().iter().map(|&v| value(v).to_bits()).collect()
}

#[test]
fn value_bits_are_the_eigensolver_and_every_channel_is_worker_independent() {
    for (family, k) in [(degenerate_six(), 3), (degenerate_forty(), 20)] {
        let n = family.d.len();
        let plain = channel(&family.a, 0);
        let (values, vectors) = eigh(&Ctx::new(), &plain).unwrap();
        // The eigensolver's columns and eigenvalues, cut at `k`.
        let column_bits = |range: std::ops::Range<usize>| {
            range
                .flat_map(|j| (0..n).map(move |i| (i, j)))
                .map(|(i, j)| vectors.get(i, j).to_bits())
                .collect::<Vec<_>>()
        };
        let diagonal_bits =
            |range: std::ops::Range<usize>| bits(&diagonal(&values[range]), |v: f64| v);
        let mut reference = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let (value, dual) = pool.install(|| {
                let ctx = Ctx::new();
                (
                    invariant_split(&ctx, &plain, k, FLOOR).unwrap(),
                    invariant_split(&ctx, &family.a, k, FLOOR).unwrap(),
                )
            });
            assert_eq!(bits(&value.lower, |v| v), column_bits(0..k));
            assert_eq!(bits(&value.upper, |v| v), column_bits(k..n));
            assert_eq!(bits(&value.lower_block, |v| v), diagonal_bits(0..k));
            assert_eq!(bits(&value.upper_block, |v| v), diagonal_bits(k..n));
            assert_eq!(bits(&dual.lower, Real::value), column_bits(0..k));
            assert_eq!(bits(&dual.upper, Real::value), column_bits(k..n));
            assert_eq!(bits(&dual.lower_block, Real::value), diagonal_bits(0..k));
            assert_eq!(bits(&dual.upper_block, Real::value), diagonal_bits(k..n));
            assert_eq!(value.gap, dual.gap);
            let all: Vec<u64> = [
                &dual.lower,
                &dual.upper,
                &dual.lower_block,
                &dual.upper_block,
            ]
            .into_iter()
            .flat_map(|m| {
                m.as_slice()
                    .iter()
                    .flat_map(|&v| channels(v).map(f64::to_bits))
            })
            .collect();
            if let Some(previous) = &reference {
                assert_eq!(&all, previous, "n = {n}, {workers} workers");
            } else {
                reference = Some(all);
            }
        }
    }
}

#[test]
fn empty_single_and_trivial_splits_have_no_gap_and_no_frame_motion() {
    let ctx = Ctx::new();
    let empty = invariant_split(&ctx, &Matrix::<HyperDual>::zeros(0, 0), 0, FLOOR).unwrap();
    assert_eq!(empty.lower, Matrix::zeros(0, 0));
    assert_eq!(empty.upper_block, Matrix::zeros(0, 0));
    assert_eq!(empty.gap, None);
    // Nothing was separated, so nothing was left across a cut either.
    assert_eq!((empty.residual, empty.gap_resolution), (None, None));

    let entry = seed([2., 0.3, -0.4, 0.5]);
    let single = Matrix::from_col_major(1, 1, vec![entry]).unwrap();
    for k in [0, 1] {
        let out = invariant_split(&ctx, &single, k, FLOOR).unwrap();
        assert_eq!(out.gap, None);
        let (frame, block, other) = if k == 1 {
            (&out.lower, &out.lower_block, &out.upper)
        } else {
            (&out.upper, &out.upper_block, &out.lower)
        };
        assert_eq!(frame, &Matrix::identity(1));
        assert_eq!(block.get(0, 0), entry);
        assert_eq!((other.rows(), other.cols()), (1, 0));
    }

    // With one block empty there is nothing for the frame to move into: it is
    // the constant eigenvector matrix, and the block is the whole matrix in
    // that basis, so its power sums are the traces of powers of the input.
    let a = dense_path();
    for k in [0, 5] {
        let out = invariant_split(&ctx, &a, k, FLOOR).unwrap();
        assert_eq!(out.gap, None);
        assert_eq!((out.residual, out.gap_resolution), (None, None));
        let (frame, block) = if k == 5 {
            (&out.lower, &out.lower_block)
        } else {
            (&out.upper, &out.upper_block)
        };
        for c in 1..4 {
            assert_eq!(channel(frame, c), Matrix::zeros(5, 5), "channel {c}");
        }
        for (got, want) in power_sums(block).into_iter().zip(power_sums(&a)) {
            for (a, b) in channels(got).into_iter().zip(channels(want)) {
                assert!((a - b).abs() <= 1e-12 * (1. + b.abs()), "{a} != {b}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------

fn field(error: &QError) -> &str {
    match error {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected INVALID_INPUT, got {other}"),
    }
}

#[test]
fn every_scalar_channel_of_the_input_must_be_finite_and_symmetric() {
    let ctx = Ctx::new();
    let a = dense_path();
    // An asymmetry far inside the f64 eigensolver's own 1e-9 tolerance, placed
    // in each channel in turn: the value, each tangent and the mixed tangent.
    for c in 0..4 {
        let mut bad = a.clone();
        let mut entry = channels(bad.get(1, 3));
        entry[c] += 1e-12;
        bad.set(1, 3, seed(entry));
        let error = invariant_split(&ctx, &bad, 2, FLOOR).unwrap_err();
        assert_eq!(field(&error), "tensor.spectral.a", "channel {c}");
        assert!(error.to_string().contains("exactly symmetric"), "{error}");

        // Symmetric, and not finite.
        for poison in [f64::NAN, f64::INFINITY] {
            let mut bad = a.clone();
            let mut entry = channels(bad.get(1, 3));
            entry[c] = poison;
            bad.set(1, 3, seed(entry));
            bad.set(3, 1, seed(entry));
            let error = invariant_split(&ctx, &bad, 2, FLOOR).unwrap_err();
            assert_eq!(field(&error), "tensor.spectral.a", "channel {c}");
            assert!(error.to_string().contains("not finite"), "{error}");
        }
    }
    // The diagonal is a channel-carrying entry like any other.
    let mut bad = first(&a);
    bad.set(
        4,
        4,
        Dual {
            value: 2.,
            derivative: f64::NAN,
        },
    );
    let error = invariant_split(&ctx, &bad, 2, FLOOR).unwrap_err();
    assert_eq!(field(&error), "tensor.spectral.a");
    // The same asymmetric tangent at first order, and an asymmetric value at
    // order zero, where the eigensolver alone would have accepted it.
    let mut bad = first(&a);
    let entry = bad.get(0, 2);
    bad.set(
        0,
        2,
        Dual {
            value: entry.value,
            derivative: entry.derivative + 1e-12,
        },
    );
    assert_eq!(
        field(&invariant_split(&ctx, &bad, 2, FLOOR).unwrap_err()),
        "tensor.spectral.a"
    );
    let mut bad = channel(&a, 0);
    bad.set(0, 2, bad.get(0, 2) + 1e-12);
    assert!(eigh(&ctx, &bad).is_ok());
    assert_eq!(
        field(&invariant_split(&ctx, &bad, 2, FLOOR).unwrap_err()),
        "tensor.spectral.a"
    );
}

#[test]
fn shape_cut_and_floor_are_refused_by_field() {
    let ctx = Ctx::new();
    let a = first(&dense_path());
    let error = invariant_split(&ctx, &Matrix::<Dual>::zeros(2, 3), 1, FLOOR).unwrap_err();
    assert_eq!(field(&error), "tensor.spectral.a");
    let error = invariant_split(&ctx, &a, 6, FLOOR).unwrap_err();
    assert_eq!(field(&error), "tensor.spectral.split");
    for (relative, absolute) in [
        (0., 0.),
        (-1e-3, 1e-3),
        (1e-3, -1e-3),
        (f64::NAN, 1e-3),
        (1e-3, f64::NAN),
        (f64::INFINITY, 0.),
        (0., f64::INFINITY),
    ] {
        let gap = Gap { relative, absolute };
        let error = invariant_split(&ctx, &a, 2, gap).unwrap_err();
        assert_eq!(field(&error), "tensor.spectral.gap", "{gap:?}");
    }
    assert_eq!(Gauge::Transported.as_str(), "transported");
}

#[test]
fn the_first_uncertified_order_is_refused_before_the_matrix_is_inspected() {
    assert_eq!(
        <Third as Real>::ORDER,
        INVARIANT_SPLIT_CERTIFICATE.order() + 1
    );
    let ctx = Ctx::new();
    // Neither square nor given a usable floor: the order is what is refused.
    let unusable = Gap {
        relative: f64::NAN,
        absolute: -1.,
    };
    let error = invariant_split(&ctx, &Matrix::<Third>::zeros(2, 3), 9, unusable).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(
        text.contains("qemicore_tensor::spectral::invariant_split"),
        "{text}"
    );
    assert!(text.contains("derivative order 3"), "{text}");
    assert!(invariant_split(&ctx, &Matrix::<HyperDual>::identity(2), 2, FLOOR).is_ok());
}

#[test]
fn the_workspace_quote_admits_exactly_and_cancellation_is_honoured() {
    let a = degenerate_six().a;
    let large = degenerate_sixty();
    for (a, k) in [(&a, 3), (&large, 30)] {
        let n = a.rows() as u64;
        let width = <HyperDual as Scalar>::SIZE as u64;
        assert_eq!(width, 32);
        let quote = invariant_split_workspace_bytes::<HyperDual>(a.rows()).unwrap();
        assert_eq!(
            quote,
            (12 * n * n * width + 8 * n * width + 4096).max(1 << 20),
            "n = {n}"
        );
        let exact = Ctx::new().with_memory_limit(quote);
        assert!(invariant_split(&exact, a, k, FLOOR).is_ok(), "n = {n}");
        assert_eq!(exact.memory().used(), 0, "n = {n}");
        // Memory the caller already holds counts against the quote.
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            invariant_split(&exact, a, k, FLOOR).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(
            invariant_split(&short, a, k, FLOOR).unwrap_err().code(),
            "MEM_EXCEEDED",
            "n = {n}"
        );
        assert_eq!(short.memory().used(), 0, "n = {n}");

        // Only the check at entry is exercised: the token is cancelled before
        // the call. The checks between a level's matrix products and inside
        // the two recursions have no test, because `Ctx` offers no way to
        // cancel after a counted number of checks and a second thread would
        // not be deterministic.
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            invariant_split(&cancelled, a, k, FLOOR).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
    }
    // The quote is at the scalar's width and above the accounting threshold
    // from the first dimension where the count exceeds it.
    assert_eq!(invariant_split_workspace_bytes::<f64>(0).unwrap(), 1 << 20);
    assert!(
        invariant_split_workspace_bytes::<HyperDual>(60).unwrap()
            > invariant_split_workspace_bytes::<f64>(60).unwrap()
    );
    assert!(invariant_split_workspace_bytes::<HyperDual>(60).unwrap() > 1 << 20);
    assert_eq!(
        invariant_split_workspace_bytes::<f64>(usize::MAX)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

/// A separated diagonal path, large enough that the quote is the count and
/// not the accounting threshold.
fn degenerate_sixty() -> Matrix<HyperDual> {
    let mut state = 21_u64;
    let d: Vec<_> = (0..60)
        .map(|i| {
            let value = f64::from(u8::try_from(i / 6).unwrap()) + if i < 30 { 0. } else { 4. };
            seed([value, noise(&mut state), noise(&mut state), 0.])
        })
        .collect();
    Family::new(d, 0x2545_F491, 0.05).a
}
