//! Finite-angle preparation of one real orbital, not a simultaneous basis change.
//!
//! Individual controlled orbital rotations need not remain mutually orthogonal:
//! see Lee et al., §II.4 and Appendix C,
//! <https://arxiv.org/html/2011.03494v3#S2.SS4>.
//! This native convention uses adjacent planes (0,1), (1,2), ... and rounds
//! each angle to the nearest dyadic turn, ties away from zero. It is an explicit
//! model, not a transcription of the paper's angle-rounding implementation.
//!
//! For ideal unit vectors u/v, projector distance is at most their Euclidean
//! distance and at most one. Telescoping the rotation product bounds the vector
//! distance by sum 2 sin(|delta_theta|/2). This is a real-arithmetic bound;
//! trigonometry, normalization and rounding arithmetic are NOT outward enclosed.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{reduce, workspace::Reservation};

/// Versioned adjacent-plane/nearest-dyadic-turn convention.
pub const METHOD: &str = "native-orbital-givens/1";

/// One rotation in the preparation order; its plane follows its array index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    /// Unquantized angle in radians, in [-pi, pi].
    pub ideal_angle: f64,
    /// Signed integer turns numerator; fits a bits-wide modular register.
    /// i128 preserves the positive half-turn endpoint at width 64.
    pub numerator: i128,
    /// Reconstructed angle, 2 pi numerator / 2^bits, in radians.
    pub encoded_angle: f64,
}

/// One normalized orbital and its finite-angle reconstruction.
#[derive(Debug)]
pub struct Prepared<'a> {
    bits: u32,
    rotations: Vec<Rotation>,
    ideal: Vec<f64>,
    encoded: Vec<f64>,
    vector_bound: f64,
    reconstruction_residual: f64,
    _storage: Reservation<'a>,
}

impl Prepared<'_> {
    /// Angle register width, 3..=64.
    pub fn bits(&self) -> u32 {
        self.bits
    }
    /// Adjacent-plane rotations, applied from first to last to e_0.
    pub fn rotations(&self) -> &[Rotation] {
        &self.rotations
    }
    /// Normalized input with first largest-magnitude component positive.
    pub fn ideal(&self) -> &[f64] {
        &self.ideal
    }
    /// Reconstruction with finite angles; no post hoc normalization/repair.
    pub fn encoded(&self) -> &[f64] {
        &self.encoded
    }
    /// Telescoping rotation-product bound on unit-vector replacement.
    pub fn vector_bound(&self) -> f64 {
        self.vector_bound
    }
    /// Bound on the rank-one projector difference, at most one.
    pub fn projector_bound(&self) -> f64 {
        self.vector_bound.min(1.0)
    }
    /// Measured ideal-angle reconstruction residual; not a roundoff certificate.
    pub fn reconstruction_residual(&self) -> f64 {
        self.reconstruction_residual
    }
}

/// Peak bytes including retained output, excluding caller-owned orbital.
///
/// # Errors
/// Refuses empty orbitals and byte-count overflow.
pub fn workspace_bytes(n: usize) -> Result<u64> {
    if n == 0 {
        return Err(invalid("a nonempty orbital is required"));
    }
    u64::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(160))
        .ok_or_else(|| invalid("orbital workspace overflow"))
}

/// Prepare a finite-angle orbital, normalizing arbitrary nonzero real input.
/// Overall sign and positive scale do not change the modeled projector.
/// Widths beyond f64's significand cannot recover lost angle precision.
///
/// # Errors
/// Refuses nonfinite/zero input, invalid width, memory exhaustion or cancellation.
pub fn prepare<'a>(ctx: &'a Ctx, orbital: &[f64], bits: u32) -> Result<Prepared<'a>> {
    ctx.check_cancelled()?;
    validate_bits(bits)?;
    let bytes = workspace_bytes(orbital.len())?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes / 2)?;
    let _scratch = Reservation::new(ctx, bytes / 2)?;
    let ideal = normalize(ctx, orbital)?;
    let n = ideal.len();
    let mut angles = vec![0.0; n - 1];
    let mut tail = ideal[n - 1];
    for i in (0..n - 1).rev() {
        ctx.check_cancelled()?;
        angles[i] = tail.atan2(ideal[i]);
        tail = ideal[i].hypot(tail);
    }
    let slots = (1_u128 << bits) as f64;
    let rotations: Vec<_> = angles
        .iter()
        .map(|&ideal_angle| {
            // round() is integral, and |angle| <= pi with bits <= 64 bounds
            // the numerator by 2^63, safely inside i128 without truncation.
            #[allow(clippy::cast_possible_truncation)]
            let numerator = (ideal_angle / std::f64::consts::TAU * slots).round() as i128;
            Rotation {
                ideal_angle,
                numerator,
                encoded_angle: numerator as f64 / slots * std::f64::consts::TAU,
            }
        })
        .collect();
    let errors: Vec<_> = rotations
        .iter()
        .map(|r| 2.0 * (0.5 * (r.encoded_angle - r.ideal_angle).abs()).sin())
        .collect();
    let vector_bound = reduce::sum(&errors).min(2.0);
    let encoded = reconstruct(ctx, n, rotations.iter().map(|r| r.encoded_angle))?;
    let original = reconstruct(ctx, n, angles.iter().copied())?;
    let reconstruction_residual = original
        .iter()
        .zip(&ideal)
        .fold(0.0_f64, |r, (x, y)| r.hypot(x - y));
    ctx.check_cancelled()?;
    Ok(Prepared {
        bits,
        rotations,
        ideal,
        encoded,
        vector_bound,
        reconstruction_residual,
        _storage: storage,
    })
}

pub(crate) fn validate_bits(bits: u32) -> Result<()> {
    if !(3..=64).contains(&bits) {
        return Err(invalid("angle register width must be 3..=64"));
    }
    Ok(())
}

fn normalize(ctx: &Ctx, orbital: &[f64]) -> Result<Vec<f64>> {
    let mut largest = 0;
    for (i, x) in orbital.iter().enumerate() {
        ctx.check_cancelled()?;
        if !x.is_finite() {
            return Err(invalid("orbital must be finite"));
        }
        if x.abs() > orbital[largest].abs() {
            largest = i;
        }
    }
    let scale = orbital[largest];
    if scale == 0.0 {
        return Err(invalid("orbital must be nonzero"));
    }
    let mut normalized: Vec<_> = orbital.iter().map(|x| x / scale).collect();
    let norm = normalized.iter().fold(0.0_f64, |r, x| r.hypot(*x));
    for x in &mut normalized {
        *x /= norm;
        if *x == 0.0 {
            *x = 0.0;
        }
    }
    Ok(normalized)
}

fn reconstruct(ctx: &Ctx, n: usize, angles: impl Iterator<Item = f64>) -> Result<Vec<f64>> {
    let mut vector = vec![0.0; n];
    vector[0] = 1.0;
    for (i, angle) in angles.enumerate() {
        ctx.check_cancelled()?;
        let (sin, cos) = angle.sin_cos();
        vector[i + 1] = vector[i] * sin;
        vector[i] *= cos;
    }
    Ok(vector)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.givens".into(),
        message: message.into(),
    }
}
