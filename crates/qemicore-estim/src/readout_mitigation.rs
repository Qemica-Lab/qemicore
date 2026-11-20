//! Readout-error mitigation of counted outcomes, and the combination of
//! several measured settings into one expectation value.
//!
//! A backend reports outcomes after a readout that flips bits. With the
//! assignment matrix `M[y, x] = P(read y | prepared x)`, the observed
//! distribution is `p_obs = M p_true`, and an observable diagonal in the
//! measured basis, `O(x) = c₀ + Σ_k c_k (−1)^{|x ∧ m_k|}`, has
//!
//! ```text
//! ⟨O⟩_true = oᵀ M⁻¹ p_obs = Σ_b p_obs(b) w(b),     w = M⁻ᵀ o.
//! ```
//!
//! So mitigation is a change of the **per-shot value**: shot `b` contributes
//! `w(b)` instead of `o(b)`. The estimate is the sample mean of `w` over the
//! shots, and its standard error `√(s_w²/N)` with `s_w²` the unbiased sample
//! variance of `w` — the same reading as
//! [`crate::pauli_estimation::read_counts`], so every covariance between the
//! strings read from the same shots stays included, and the amplification of
//! the noise by the inverse is measured, not assumed.
//!
//! # Tensored mitigation, in closed form
//!
//! Under a per-bit model each bit `q` is misread independently, with
//! `e0_q = P(1|0)` and `e1_q = P(0|1)`. For one bit,
//! `E[(−1)^y | x] = a_q (−1)^x + d_q` with
//!
//! ```text
//! a_q = 1 − e0_q − e1_q,       d_q = e1_q − e0_q.
//! ```
//!
//! The bits being misread independently, `E[Π_{q∈S} ((−1)^{y_q} − d_q)/a_q | x]
//! = Π_{q∈S} (−1)^{x_q}`, so the unbiased per-shot value of `Z_S` is
//!
//! ```text
//! f_S(b) = Π_{q∈S} ((−1)^{b_q} − d_q) / a_q,
//! ```
//!
//! which is exactly the contraction of the parity with the tensored inverse
//! `⊗_q M_q⁻¹` (each `M_q⁻¹` has unit column sums, so the bits outside `S`
//! drop out). Expanded, the general asymmetric relation is
//!
//! ```text
//! ⟨Z_S⟩_raw = Σ_{T⊆S} Π_{q∈T} a_q Π_{q∈S∖T} d_q ⟨Z_T⟩_true,
//! ⟨Z_S⟩_mit = Σ_{T⊆S} Π_{q∈T} a_q⁻¹ Π_{q∈S∖T} (−d_q/a_q) ⟨Z_T⟩_raw,
//! ```
//!
//! and for symmetric errors (`d_q = 0`) only `T = S` survives:
//! `⟨Z_S⟩_mit = ⟨Z_S⟩_raw / Π_{q∈S} (1 − e0_q − e1_q)`. A vendor that reports
//! only the averaged `readout_error = (e0 + e1)/2` fixes `a_q` exactly and
//! loses `d_q`.
//!
//! # Full mitigation
//!
//! [`AssignmentMatrix`] holds `M` over every outcome of a small register
//! (at most [`MAX_FULL_BITS`]), measured column by column by preparing each
//! basis state — so correlated misreads (crosstalk) are inverted too. `M` is
//! inverted once by Gauss–Jordan elimination with partial pivoting, and
//! `w = M⁻ᵀ o` is formed for each observable. This is the exact solve over
//! all `2ⁿ` outcomes; the reduced solve over the observed bitstrings only
//! (the M3 method, `nation2021`) is an approximation for large registers and
//! is not done here.
//!
//! # When the inverse is refused
//!
//! The 1-norm condition number of a column-stochastic `M` is `‖M⁻¹‖₁`, and
//! it bounds the per-shot value: `|w(b)| ≤ ‖M⁻¹‖₁ Σ_k |c_k|`. For one bit
//! `‖M_q⁻¹‖₁ = (1 + |d_q|)/a_q`; for a tensor product the norms multiply.
//! [`run`] refuses when the condition number over the bits an observable
//! reads exceeds [`MAX_CONDITION_NUMBER`], and a bit with `e0 + e1 ≥ 1` —
//! whose readout carries no information or is inverted — is refused by
//! itself. The threshold is this module's choice, not a published constant:
//! past it the standard error can grow by two orders of magnitude.
//!
//! # The calibration's own error
//!
//! When the assignment rates were themselves counted — calibration programs
//! of `n0`, `n1` shots — they carry sampling error, and the estimate depends
//! on them. To first order, `δE = Σ_θ (∂E/∂θ) δθ`; the derivatives are
//! returned as a [`Reading::sensitivity`] that adds across every setting
//! read with the same calibration, and [`Mitigator::calibration_variance`]
//! turns the sum into a variance: binomial `e(1 − e)/n` per tensored rate,
//! the multinomial covariance `(diag(m_x) − m_x m_xᵀ)/n_x` per column of a
//! full matrix. For a full matrix `∂E/∂M[y, x] = −w(y) v(x)` with
//! `v = M⁻¹ p_obs` the quasi-probabilities. A rate counted as zero has zero
//! binomial variance, which understates its uncertainty; rates a vendor
//! reported carry no shot count, and their error is not quantified here.
//!
//! # Combination across settings
//!
//! [`combine`] reads every group of a [`Plan`] from counts that came back
//! from outside, each optionally through a [`Mitigator`]. Groups are
//! measured on independent shots, so their variances add; strings of one
//! group are read from the same shots, and the per-shot value of the whole
//! group's part carries their covariance, as in
//! [`crate::pauli_estimation::estimate`]. A group given twice, a group out of
//! range and a group of the observable left out are refused by name.
//!
//! # What is not here
//!
//! - No reduced-subspace (M3) solve, and no correlated Markovian model
//!   between the tensored and the full matrix.
//! - No physical positivity: mitigated quasi-probabilities may be negative,
//!   and a mitigated parity may leave `[−1, 1]` by statistical error; it is
//!   reported as it is, not clipped.
//! - No time dependence of the readout: a calibration is taken as valid for
//!   the shots it is applied to; how old it was is the caller's to report.
//! - No mitigation of gate or state-preparation errors.

use qemicore_common::{QError, Result};

use crate::measure;
use crate::observable::Estimate;
use crate::pauli_estimation::{self, MIN_GROUP_SHOTS, Plan};

/// Largest 1-norm condition number of the assignment matrix, over the bits
/// an observable reads, that [`run`] inverts. A choice of this module: the
/// per-shot value, and with it the standard error, can grow by up to this
/// factor.
pub const MAX_CONDITION_NUMBER: f64 = 100.0;

/// Widest register a full [`AssignmentMatrix`] is held for: `2ⁿ` columns,
/// each a calibration program, and an `O(8ⁿ)` inversion.
pub const MAX_FULL_BITS: usize = 8;

/// How far a column of an assignment matrix may sum from one.
pub const STOCHASTIC_TOLERANCE: f64 = 1e-9;

/// Smallest pivot the inversion of a full matrix accepts, relative to one:
/// below it the matrix is taken as singular.
const SINGULAR_PIVOT: f64 = 1e-12;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("readout_mitigation.{field}"),
        message,
    }
}

fn ill_conditioned(condition: f64, what: &str) -> QError {
    QError::Unsupported {
        what: format!(
            "ill_conditioned: the assignment matrix {what} has 1-norm condition number \
             {condition:.4e}, above MAX_CONDITION_NUMBER = {MAX_CONDITION_NUMBER}"
        ),
        hint: Some(
            "the inverse would amplify the shot noise by up to that factor; recalibrate the \
             readout, read fewer bits per string, or report the unmitigated value"
                .into(),
        ),
    }
}

// ───────────────────────────── the models ─────────────────────────────

/// The readout of one bit: its two misassignment rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitError {
    /// `e0 = P(read 1 | prepared 0)`.
    pub p1_given_0: f64,
    /// `e1 = P(read 0 | prepared 1)`.
    pub p0_given_1: f64,
    /// Shots of the two calibration programs the rates were counted from
    /// (prepared 0, prepared 1); `None` for rates a vendor reported.
    pub shots: Option<(u64, u64)>,
}

impl BitError {
    /// A bit read perfectly.
    pub const PERFECT: Self = Self {
        p1_given_0: 0.0,
        p0_given_1: 0.0,
        shots: None,
    };

    /// `a = 1 − e0 − e1`: the factor a parity is shrunk by.
    #[must_use]
    pub fn scale(&self) -> f64 {
        1.0 - self.p1_given_0 - self.p0_given_1
    }

    /// `d = e1 − e0`: the offset an asymmetric readout adds.
    #[must_use]
    pub fn offset(&self) -> f64 {
        self.p0_given_1 - self.p1_given_0
    }

    /// `‖M_q⁻¹‖₁ = (1 + |d|)/a`.
    #[must_use]
    pub fn condition_number(&self) -> f64 {
        (1.0 + self.offset().abs()) / self.scale()
    }

    fn check(&self, bit: usize) -> Result<()> {
        for (name, p) in [
            ("p1_given_0", self.p1_given_0),
            ("p0_given_1", self.p0_given_1),
        ] {
            if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
                return Err(invalid(
                    "model",
                    format!("bit {bit}: {name} = {p} is not a probability"),
                ));
            }
        }
        if self.scale() <= 0.0 {
            return Err(QError::Unsupported {
                what: format!(
                    "uninformative_readout: bit {bit} has P(1|0) + P(0|1) = {} >= 1, so its \
                     reading carries no information or is inverted",
                    self.p1_given_0 + self.p0_given_1
                ),
                hint: Some("check the calibration's bit order and its qubit mapping".into()),
            });
        }
        if let Some((n0, n1)) = self.shots
            && (n0 < MIN_GROUP_SHOTS as u64 || n1 < MIN_GROUP_SHOTS as u64)
        {
            return Err(invalid(
                "model",
                format!(
                    "bit {bit}: calibration of {n0} and {n1} shots; at least {MIN_GROUP_SHOTS} each"
                ),
            ));
        }
        Ok(())
    }
}

/// The assignment matrix of a whole register, `M[y, x] = P(read y |
/// prepared x)`, column-stochastic.
#[derive(Debug, Clone, PartialEq)]
pub struct AssignmentMatrix {
    bits: usize,
    /// Row-major, `values[y · 2ⁿ + x]`.
    values: Vec<f64>,
    column_shots: Option<Vec<u64>>,
}

fn check_histogram(field: &str, histogram: &[(usize, u64)], bits: usize) -> Result<u64> {
    let mut seen: Vec<usize> = histogram.iter().map(|&(b, _)| b).collect();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(
            field,
            "an outcome appears twice; a histogram has one entry per outcome".into(),
        ));
    }
    if bits < usize::BITS as usize && seen.last().is_some_and(|&b| b >> bits != 0) {
        return Err(invalid(
            field,
            format!("an outcome has a bit at or past the register's {bits}"),
        ));
    }
    Ok(histogram
        .iter()
        .fold(0u64, |acc, &(_, c)| acc.saturating_add(c)))
}

impl AssignmentMatrix {
    /// A matrix from its entries, row-major `values[y · 2ⁿ + x]`, with the
    /// shots each column was counted from when it was counted.
    ///
    /// # Errors
    /// [`QError::Unsupported`] past [`MAX_FULL_BITS`];
    /// [`QError::InvalidInput`] for the wrong length, an entry that is not a
    /// probability, a column that does not sum to one within
    /// [`STOCHASTIC_TOLERANCE`], or column shots of the wrong length or
    /// fewer than [`MIN_GROUP_SHOTS`].
    pub fn new(bits: usize, values: Vec<f64>, column_shots: Option<Vec<u64>>) -> Result<Self> {
        if bits == 0 || bits > MAX_FULL_BITS {
            return Err(QError::Unsupported {
                what: format!("a full assignment matrix on {bits} bits"),
                hint: Some(format!(
                    "a full matrix is held for 1 to {MAX_FULL_BITS} bits; use the tensored model"
                )),
            });
        }
        let dim = 1usize << bits;
        if values.len() != dim * dim {
            return Err(invalid(
                "matrix",
                format!("{} entries for a {dim} × {dim} matrix", values.len()),
            ));
        }
        if values
            .iter()
            .any(|p| !(p.is_finite() && (0.0..=1.0).contains(p)))
        {
            return Err(invalid("matrix", "an entry is not a probability".into()));
        }
        for x in 0..dim {
            let sum = (0..dim).fold(0.0, |acc, y| acc + values[y * dim + x]);
            if (sum - 1.0).abs() > STOCHASTIC_TOLERANCE {
                return Err(invalid(
                    "matrix",
                    format!("column {x} sums to {sum}, not one"),
                ));
            }
        }
        if let Some(shots) = &column_shots
            && (shots.len() != dim || shots.iter().any(|&n| n < MIN_GROUP_SHOTS as u64))
        {
            return Err(invalid(
                "matrix",
                format!(
                    "one shot count of at least {MIN_GROUP_SHOTS} per column is needed, {dim} columns"
                ),
            ));
        }
        Ok(Self {
            bits,
            values,
            column_shots,
        })
    }

    /// The matrix counted from calibration programs: `histograms[x]` is the
    /// histogram read after preparing basis state `x`.
    ///
    /// # Errors
    /// As [`Self::new`], and [`QError::InvalidInput`] for other than `2ⁿ`
    /// histograms or a malformed one.
    #[allow(clippy::cast_precision_loss, reason = "shot counts are far below 2^52")]
    pub fn from_counts(bits: usize, histograms: &[Vec<(usize, u64)>]) -> Result<Self> {
        if bits == 0 || bits > MAX_FULL_BITS {
            return Self::new(bits, Vec::new(), None);
        }
        let dim = 1usize << bits;
        if histograms.len() != dim {
            return Err(invalid(
                "calibration",
                format!(
                    "{} calibration histograms for {dim} basis states",
                    histograms.len()
                ),
            ));
        }
        let mut values = vec![0.0; dim * dim];
        let mut shots = Vec::with_capacity(dim);
        for (x, histogram) in histograms.iter().enumerate() {
            let n = check_histogram("calibration", histogram, bits)?;
            if n == 0 {
                return Err(invalid(
                    "calibration",
                    format!("basis state {x} has no calibration shots"),
                ));
            }
            for &(y, count) in histogram {
                values[y * dim + x] = count as f64 / n as f64;
            }
            shots.push(n);
        }
        Self::new(bits, values, Some(shots))
    }

    /// The tensor product of per-bit matrices, bit `q` of an outcome read
    /// by `errors[q]`. It carries no shot counts.
    ///
    /// # Errors
    /// As [`BitError`]'s checks and [`Self::new`].
    pub fn tensored(errors: &[BitError]) -> Result<Self> {
        let bits = errors.len();
        if bits == 0 || bits > MAX_FULL_BITS {
            return Self::new(bits, Vec::new(), None);
        }
        for (q, e) in errors.iter().enumerate() {
            e.check(q)?;
        }
        let dim = 1usize << bits;
        let mut values = vec![0.0; dim * dim];
        for y in 0..dim {
            for x in 0..dim {
                values[y * dim + x] = errors.iter().enumerate().fold(1.0, |acc, (q, e)| {
                    let (xq, yq) = ((x >> q) & 1, (y >> q) & 1);
                    acc * match (xq, yq) {
                        (0, 0) => 1.0 - e.p1_given_0,
                        (0, _) => e.p1_given_0,
                        (_, 0) => e.p0_given_1,
                        _ => 1.0 - e.p0_given_1,
                    }
                });
            }
        }
        Self::new(bits, values, None)
    }

    /// Register width.
    #[must_use]
    pub const fn bits(&self) -> usize {
        self.bits
    }

    /// `M[observed, prepared]`.
    #[must_use]
    pub fn get(&self, observed: usize, prepared: usize) -> f64 {
        self.values[observed * (1 << self.bits) + prepared]
    }
}

/// How the readout is modelled.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    /// Independent misreads, one [`BitError`] per outcome bit.
    Tensored(Vec<BitError>),
    /// A full, possibly correlated, assignment matrix.
    Full(AssignmentMatrix),
}

impl Model {
    /// The tensored model counted from two calibration programs: `zeros`
    /// read after preparing every bit in 0, `ones` after preparing every
    /// bit in 1. `e0_q` is the fraction of `zeros` shots with bit `q` read
    /// 1, and `e1_q` that of `ones` shots with bit `q` read 0.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a malformed histogram or one with fewer
    /// than [`MIN_GROUP_SHOTS`] shots.
    #[allow(clippy::cast_precision_loss, reason = "shot counts are far below 2^52")]
    pub fn tensored_from_counts(
        bits: usize,
        zeros: &[(usize, u64)],
        ones: &[(usize, u64)],
    ) -> Result<Self> {
        if bits == 0 || bits > 64 {
            return Err(invalid("calibration", format!("a register of {bits} bits")));
        }
        let n0 = check_histogram("calibration", zeros, bits)?;
        let n1 = check_histogram("calibration", ones, bits)?;
        if n0 < MIN_GROUP_SHOTS as u64 || n1 < MIN_GROUP_SHOTS as u64 {
            return Err(invalid(
                "calibration",
                format!("calibration of {n0} and {n1} shots; at least {MIN_GROUP_SHOTS} each"),
            ));
        }
        let errors = (0..bits)
            .map(|q| {
                let read1_of_0 = zeros
                    .iter()
                    .filter(|(b, _)| (b >> q) & 1 == 1)
                    .fold(0u64, |acc, &(_, c)| acc + c);
                let read0_of_1 = ones
                    .iter()
                    .filter(|(b, _)| (b >> q) & 1 == 0)
                    .fold(0u64, |acc, &(_, c)| acc + c);
                BitError {
                    p1_given_0: read1_of_0 as f64 / n0 as f64,
                    p0_given_1: read0_of_1 as f64 / n1 as f64,
                    shots: Some((n0, n1)),
                }
            })
            .collect();
        Ok(Self::Tensored(errors))
    }

    /// Register width.
    #[must_use]
    pub fn bits(&self) -> usize {
        match self {
            Self::Tensored(errors) => errors.len(),
            Self::Full(matrix) => matrix.bits,
        }
    }

    /// Whether the model was counted, so its own sampling error is known.
    #[must_use]
    pub fn counted(&self) -> bool {
        match self {
            Self::Tensored(errors) => errors.iter().all(|e| e.shots.is_some()),
            Self::Full(matrix) => matrix.column_shots.is_some(),
        }
    }
}

/// A checked model, with the inverse of a full matrix formed once.
#[derive(Debug, Clone, PartialEq)]
pub struct Mitigator {
    model: Model,
    /// Row-major `M⁻¹[x · 2ⁿ + y]` of a full model.
    inverse: Vec<f64>,
    /// `‖M⁻¹‖₁` of a full model.
    full_condition: f64,
}

/// Gauss–Jordan inversion with partial pivoting of a row-major `dim × dim`
/// matrix; `None` when a pivot falls below [`SINGULAR_PIVOT`].
fn invert(values: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut a = values.to_vec();
    let mut inv = vec![0.0; dim * dim];
    for i in 0..dim {
        inv[i * dim + i] = 1.0;
    }
    for col in 0..dim {
        let pivot = (col..dim).max_by(|&r, &s| {
            a[r * dim + col]
                .abs()
                .total_cmp(&a[s * dim + col].abs())
                .then(s.cmp(&r))
        })?;
        let p = a[pivot * dim + col];
        if p.abs() < SINGULAR_PIVOT {
            return None;
        }
        if pivot != col {
            for k in 0..dim {
                a.swap(pivot * dim + k, col * dim + k);
                inv.swap(pivot * dim + k, col * dim + k);
            }
        }
        for k in 0..dim {
            a[col * dim + k] /= p;
            inv[col * dim + k] /= p;
        }
        for r in 0..dim {
            if r == col {
                continue;
            }
            let f = a[r * dim + col];
            if f == 0.0 {
                continue;
            }
            for k in 0..dim {
                a[r * dim + k] -= f * a[col * dim + k];
                inv[r * dim + k] -= f * inv[col * dim + k];
            }
        }
    }
    Some(inv)
}

impl Mitigator {
    /// Check `model` and prepare it: a full matrix is inverted here.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a rate that is not a probability or a
    /// calibration of too few shots; [`QError::Unsupported`] named
    /// `uninformative_readout` for a bit with `e0 + e1 ≥ 1`, and named
    /// `ill_conditioned` for a full matrix that is singular or whose
    /// condition number exceeds [`MAX_CONDITION_NUMBER`].
    pub fn new(model: Model) -> Result<Self> {
        match &model {
            Model::Tensored(errors) => {
                if errors.is_empty() || errors.len() > 64 {
                    return Err(invalid(
                        "model",
                        format!("a tensored model of {} bits", errors.len()),
                    ));
                }
                for (q, e) in errors.iter().enumerate() {
                    e.check(q)?;
                }
                Ok(Self {
                    model,
                    inverse: Vec::new(),
                    full_condition: 1.0,
                })
            }
            Model::Full(matrix) => {
                let dim = 1usize << matrix.bits;
                let inverse = invert(&matrix.values, dim)
                    .ok_or_else(|| ill_conditioned(f64::INFINITY, "(singular)"))?;
                let condition = (0..dim)
                    .map(|y| (0..dim).fold(0.0, |acc, x| acc + inverse[x * dim + y].abs()))
                    .fold(0.0, f64::max);
                if condition > MAX_CONDITION_NUMBER {
                    return Err(ill_conditioned(condition, "of the full register"));
                }
                Ok(Self {
                    model,
                    inverse,
                    full_condition: condition,
                })
            }
        }
    }

    /// The model.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// `‖M⁻¹‖₁` over the bits of `mask` for a tensored model (the product of
    /// the bits' own); over the whole register for a full one.
    #[must_use]
    pub fn condition_number(&self, mask: u64) -> f64 {
        match &self.model {
            Model::Tensored(errors) => errors
                .iter()
                .enumerate()
                .filter(|(q, _)| *q < 64 && (mask >> q) & 1 == 1)
                .fold(1.0, |acc, (_, e)| acc * e.condition_number()),
            Model::Full(_) => self.full_condition,
        }
    }

    /// Number of entries of a [`Reading::sensitivity`] for this model: two
    /// per bit (`∂/∂e0`, `∂/∂e1`) or one per matrix entry.
    #[must_use]
    pub fn sensitivity_len(&self) -> usize {
        match &self.model {
            Model::Tensored(errors) => 2 * errors.len(),
            Model::Full(matrix) => 1 << (2 * matrix.bits),
        }
    }

    /// The first-order variance of an estimate due to the calibration's own
    /// sampling, from the sum of the sensitivities of every reading made
    /// with this mitigator. `None` when the model was not counted.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a sensitivity of the wrong length.
    #[allow(clippy::cast_precision_loss, reason = "shot counts are far below 2^52")]
    pub fn calibration_variance(&self, sensitivity: &[f64]) -> Result<Option<f64>> {
        if sensitivity.len() != self.sensitivity_len() {
            return Err(invalid(
                "sensitivity",
                format!(
                    "{} entries for a model of {}",
                    sensitivity.len(),
                    self.sensitivity_len()
                ),
            ));
        }
        if !self.model.counted() {
            return Ok(None);
        }
        match &self.model {
            Model::Tensored(errors) => {
                let mut variance = 0.0;
                for (q, e) in errors.iter().enumerate() {
                    let (n0, n1) = e.shots.unwrap_or((1, 1));
                    let (g0, g1) = (sensitivity[2 * q], sensitivity[2 * q + 1]);
                    variance += g0 * g0 * e.p1_given_0 * (1.0 - e.p1_given_0) / n0 as f64;
                    variance += g1 * g1 * e.p0_given_1 * (1.0 - e.p0_given_1) / n1 as f64;
                }
                Ok(Some(variance))
            }
            Model::Full(matrix) => {
                let dim = 1usize << matrix.bits;
                let shots = matrix.column_shots.as_deref().unwrap_or(&[]);
                let mut variance = 0.0;
                for (x, &n) in shots.iter().enumerate() {
                    let (mut second, mut first) = (0.0, 0.0);
                    for y in 0..dim {
                        let m = matrix.values[y * dim + x];
                        let g = sensitivity[y * dim + x];
                        second += m * g * g;
                        first += m * g;
                    }
                    variance += first.mul_add(-first, second).max(0.0) / n as f64;
                }
                Ok(Some(variance))
            }
        }
    }

    /// The per-shot value of `Σ_k c_k Z_{m_k}` on outcome `b` under this
    /// model, for a tensored model.
    fn tensored_value(errors: &[BitError], terms: &[(u64, f64)], b: usize) -> f64 {
        terms.iter().fold(0.0, |acc, &(mask, c)| {
            acc + c * errors
                .iter()
                .enumerate()
                .filter(|(q, _)| (mask >> q) & 1 == 1)
                .fold(1.0, |p, (q, e)| {
                    (measure::character(b, 1 << q) - e.offset()) / e.scale() * p
                })
        })
    }
}

// ───────────────────────────── one reading ─────────────────────────────

/// One observable read from one histogram through a [`Mitigator`].
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// The mitigated estimate; its standard error is the shot noise only,
    /// amplified by the inverse as the per-shot values show it.
    pub estimate: Estimate,
    /// The same observable read without mitigation.
    pub raw: Estimate,
    /// `‖M⁻¹‖₁` over the bits read: the bound on the amplification.
    pub condition_number: f64,
    /// `SE(mitigated)/SE(raw)`, when the raw standard error is not zero.
    pub amplification: Option<f64>,
    /// `∂E/∂θ` for every calibration parameter θ of the model, laid out as
    /// [`Mitigator::sensitivity_len`] says. Readings made with the same
    /// mitigator add.
    pub sensitivity: Vec<f64>,
}

fn check_terms(constant: f64, terms: &[(u64, f64)], bits: usize) -> Result<u64> {
    if !constant.is_finite() || terms.iter().any(|&(_, c)| !c.is_finite()) {
        return Err(invalid(
            "terms",
            "the constant and every coefficient must be finite".into(),
        ));
    }
    let union = terms.iter().fold(0u64, |acc, &(m, _)| acc | m);
    if bits < 64 && union >> bits != 0 {
        return Err(invalid(
            "terms",
            format!("a string reads a bit at or past the model's {bits}"),
        ));
    }
    Ok(union)
}

/// Read `constant + Σ_k c_k (−1)^{|b ∧ m_k|}` from `histogram` through
/// `mitigator`: the sample mean of the mitigated per-shot value, its
/// standard error from the per-shot sample variance, the raw reading beside
/// it, and the sensitivity to the calibration.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite term, a mask past the model's
/// register, a histogram with a repeated outcome, an outcome past the
/// register, or fewer than [`MIN_GROUP_SHOTS`] shots;
/// [`QError::Unsupported`] named `ill_conditioned` when the condition number
/// over the bits read exceeds [`MAX_CONDITION_NUMBER`].
#[allow(clippy::cast_precision_loss, reason = "shot counts are far below 2^52")]
pub fn run(
    mitigator: &Mitigator,
    constant: f64,
    terms: &[(u64, f64)],
    histogram: &[(usize, u64)],
) -> Result<Reading> {
    let bits = mitigator.model.bits();
    let union = check_terms(constant, terms, bits)?;
    let shots = check_histogram("histogram", histogram, bits)?;
    if shots < MIN_GROUP_SHOTS as u64 {
        return Err(invalid(
            "histogram",
            format!("{shots} shots; at least {MIN_GROUP_SHOTS} are needed for a sample variance"),
        ));
    }
    let condition_number = mitigator.condition_number(union);
    if condition_number > MAX_CONDITION_NUMBER {
        return Err(ill_conditioned(condition_number, "over the bits read"));
    }
    let raw = pauli_estimation::read_counts(constant, terms, histogram)?;
    let n = shots as f64;
    let mut sensitivity = vec![0.0; mitigator.sensitivity_len()];
    let (mean, variance) = match &mitigator.model {
        Model::Tensored(errors) => {
            let moments = pauli_estimation::histogram_moments(histogram, n, |b| {
                Mitigator::tensored_value(errors, terms, b)
            });
            tensored_sensitivity(errors, terms, histogram, n, &mut sensitivity);
            moments
        }
        Model::Full(matrix) => {
            let dim = 1usize << matrix.bits;
            let inverse = &mitigator.inverse;
            // o(x) without the constant, then w = M⁻ᵀ o.
            let o: Vec<f64> = (0..dim)
                .map(|x| {
                    terms
                        .iter()
                        .fold(0.0, |acc, &(mask, c)| acc + c * measure::character(x, mask))
                })
                .collect();
            let w: Vec<f64> = (0..dim)
                .map(|y| (0..dim).fold(0.0, |acc, x| acc + o[x] * inverse[x * dim + y]))
                .collect();
            // v = M⁻¹ p̂, the quasi-probabilities.
            let mut v = vec![0.0; dim];
            for &(b, count) in histogram {
                let p = count as f64 / n;
                for (x, vx) in v.iter_mut().enumerate() {
                    *vx += inverse[x * dim + b] * p;
                }
            }
            for y in 0..dim {
                for x in 0..dim {
                    sensitivity[y * dim + x] = -w[y] * v[x];
                }
            }
            pauli_estimation::histogram_moments(histogram, n, |b| w[b])
        }
    };
    let estimate = Estimate {
        value: constant + mean,
        standard_error: (variance.max(0.0) / n).sqrt(),
    };
    let amplification =
        (raw.standard_error > 0.0).then(|| estimate.standard_error / raw.standard_error);
    Ok(Reading {
        estimate,
        raw,
        condition_number,
        amplification,
        sensitivity,
    })
}

/// `∂E/∂e0_q` and `∂E/∂e1_q` of the tensored estimate, from
/// `∂g/∂e0 = (1 − 2e1 + χ)/a²` and `∂g/∂e1 = (χ − 1 + 2e0)/a²` for the
/// per-bit factor `g = (χ − d)/a`.
#[allow(clippy::cast_precision_loss, reason = "shot counts are far below 2^52")]
fn tensored_sensitivity(
    errors: &[BitError],
    terms: &[(u64, f64)],
    histogram: &[(usize, u64)],
    n: f64,
    out: &mut [f64],
) {
    for &(b, count) in histogram {
        let weight = count as f64 / n;
        for &(mask, c) in terms {
            let read: Vec<usize> = (0..errors.len()).filter(|q| (mask >> q) & 1 == 1).collect();
            let factor = |q: usize| {
                let e = &errors[q];
                (measure::character(b, 1 << q) - e.offset()) / e.scale()
            };
            for &q in &read {
                let others = read
                    .iter()
                    .filter(|&&r| r != q)
                    .fold(1.0, |acc, &r| acc * factor(r));
                let e = &errors[q];
                let chi = measure::character(b, 1 << q);
                let a2 = e.scale() * e.scale();
                out[2 * q] += weight * c * others * (1.0 - 2.0 * e.p0_given_1 + chi) / a2;
                out[2 * q + 1] += weight * c * others * (chi - 1.0 + 2.0 * e.p1_given_0) / a2;
            }
        }
    }
}

// ───────────────────────────── combination ─────────────────────────────

/// The counts that came back for one group of a [`Plan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupCounts<'a> {
    /// The group's index in the plan.
    pub group: usize,
    /// `(outcome, count)` pairs, bit `j` of an outcome read on qubit `j`.
    pub histogram: &'a [(usize, u64)],
    /// The index of the mitigator in the slice given to [`combine`], or
    /// `None` to read the counts as they are.
    pub mitigator: Option<usize>,
}

/// One group's part of the combined estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupReading {
    /// The group's index in the plan.
    pub group: usize,
    /// Shots of its histogram.
    pub shots: u64,
    /// Its part of the observable, mitigated when a mitigator was named,
    /// with its standard error.
    pub part: Estimate,
    /// Its part read without mitigation.
    pub raw: Estimate,
    /// `‖M⁻¹‖₁` over the bits it reads; one when not mitigated.
    pub condition_number: f64,
    /// `SE(mitigated)/SE(raw)` when mitigated and the raw error is not zero.
    pub amplification: Option<f64>,
}

/// An observable combined across the groups of a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Combined {
    /// The estimate; its standard error is the shot noise of every group,
    /// mitigation amplification included, groups independent.
    pub estimate: Estimate,
    /// The same observable from the raw counts.
    pub raw: Estimate,
    /// First-order standard error from the calibrations' own sampling,
    /// correlated across the groups that share a calibration; `None` when
    /// some mitigator's rates were reported rather than counted, or none
    /// was used.
    pub calibration_error: Option<f64>,
    /// `√(statistical² + calibration²)`, the calibration term counted when
    /// it is known.
    pub standard_error: f64,
    /// Each group, in plan order.
    pub groups: Vec<GroupReading>,
}

/// Each group's counts by group index, refusing an index out of range, a
/// group given twice and a mitigator out of range.
fn index_counts<'a, 'b>(
    plan: &Plan,
    counts: &'b [GroupCounts<'a>],
    mitigators: usize,
) -> Result<Vec<Option<&'b GroupCounts<'a>>>> {
    let mut given: Vec<Option<&GroupCounts<'_>>> = vec![None; plan.groups()];
    for entry in counts {
        let slot = given.get_mut(entry.group).ok_or_else(|| {
            invalid(
                "counts",
                format!("group {} of a plan of {}", entry.group, plan.groups()),
            )
        })?;
        if slot.is_some() {
            return Err(invalid(
                "counts",
                format!(
                    "duplicate_group: group {} has counts twice; one setting is read from one \
                     histogram",
                    entry.group
                ),
            ));
        }
        if entry.mitigator.is_some_and(|m| m >= mitigators) {
            return Err(invalid(
                "counts",
                format!("group {} names a mitigator out of range", entry.group),
            ));
        }
        *slot = Some(entry);
    }
    Ok(given)
}

/// The calibration variance summed over the mitigators used; `None` when
/// none was used or one of them was not counted.
fn calibration_variance(
    sensitivities: &[Option<Vec<f64>>],
    mitigators: &[Mitigator],
) -> Result<Option<f64>> {
    let mut total = Some(0.0);
    let mut any = false;
    for (m, sum) in sensitivities.iter().enumerate() {
        let Some(sum) = sum else { continue };
        any = true;
        let v = mitigators[m].calibration_variance(sum)?;
        total = total.zip(v).map(|(a, b)| a + b);
    }
    Ok(total.filter(|_| any))
}

/// Read observable `observable` of `plan` from counts of every one of its
/// groups, each through its mitigator when it names one.
///
/// # Errors
/// [`QError::InvalidInput`] named `missing_group` when a group holding a
/// part of the observable has no counts, `duplicate_group` when a group has
/// counts twice, and for a group or mitigator index out of range or an
/// observable out of range; the refusals of [`run`] and
/// [`pauli_estimation::read_counts`] for each group.
pub fn combine(
    plan: &Plan,
    observable: usize,
    counts: &[GroupCounts<'_>],
    mitigators: &[Mitigator],
) -> Result<Combined> {
    if observable >= plan.observables() {
        return Err(invalid(
            "observable",
            format!("observable {observable} of {}", plan.observables()),
        ));
    }
    let given = index_counts(plan, counts, mitigators.len())?;
    let constant = plan.constants[observable];
    let mut value = constant;
    let mut raw_value = constant;
    let (mut variance, mut raw_variance) = (0.0, 0.0);
    let mut sensitivities: Vec<Option<Vec<f64>>> = vec![None; mitigators.len()];
    let mut groups = Vec::new();
    for (g, parts) in plan.parts.iter().enumerate() {
        let Some(part) = parts.iter().find(|p| p.observable == observable) else {
            continue;
        };
        let entry = given[g].ok_or_else(|| {
            invalid(
                "counts",
                format!(
                    "missing_group: group {g} measures part of the observable and no counts \
                     were given for it"
                ),
            )
        })?;
        let shots = entry
            .histogram
            .iter()
            .fold(0u64, |acc, &(_, c)| acc.saturating_add(c));
        let reading = match entry.mitigator {
            None => {
                let raw = pauli_estimation::read_counts(0.0, part.terms(), entry.histogram)?;
                GroupReading {
                    group: g,
                    shots,
                    part: raw,
                    raw,
                    condition_number: 1.0,
                    amplification: None,
                }
            }
            Some(m) => {
                let reading = run(&mitigators[m], 0.0, part.terms(), entry.histogram)?;
                let sum =
                    sensitivities[m].get_or_insert_with(|| vec![0.0; reading.sensitivity.len()]);
                for (s, r) in sum.iter_mut().zip(&reading.sensitivity) {
                    *s += r;
                }
                GroupReading {
                    group: g,
                    shots,
                    part: reading.estimate,
                    raw: reading.raw,
                    condition_number: reading.condition_number,
                    amplification: reading.amplification,
                }
            }
        };
        value += reading.part.value;
        raw_value += reading.raw.value;
        variance += reading.part.standard_error.powi(2);
        raw_variance += reading.raw.standard_error.powi(2);
        groups.push(reading);
    }
    let calibration_variance = calibration_variance(&sensitivities, mitigators)?;
    let calibration_error = calibration_variance.map(f64::sqrt);
    let total = variance + calibration_variance.unwrap_or(0.0);
    Ok(Combined {
        estimate: Estimate {
            value,
            standard_error: variance.sqrt(),
        },
        raw: Estimate {
            value: raw_value,
            standard_error: raw_variance.sqrt(),
        },
        calibration_error,
        standard_error: total.sqrt(),
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_bit_inverts_its_own_matrix() {
        let e = BitError {
            p1_given_0: 0.03,
            p0_given_1: 0.08,
            shots: None,
        };
        let m = AssignmentMatrix::tensored(&[e]).unwrap();
        let inverse = invert(&m.values, 2).unwrap();
        // Σ_x (−1)^x M⁻¹[x, b] = ((−1)^b − d)/a for each observed b.
        for b in 0..2 {
            let w = inverse[b] - inverse[2 + b];
            let expected = (measure::character(b, 1) - e.offset()) / e.scale();
            assert!((w - expected).abs() < 1e-14, "{w} {expected}");
            // Columns of the inverse sum to one.
            assert!((inverse[b] + inverse[2 + b] - 1.0).abs() < 1e-14);
        }
        assert!((e.condition_number() - (1.0 + 0.05) / 0.89).abs() < 1e-15);
    }

    #[test]
    fn a_singular_matrix_is_refused() {
        let m = AssignmentMatrix::new(1, vec![0.5, 0.5, 0.5, 0.5], None).unwrap();
        assert!(matches!(
            Mitigator::new(Model::Full(m)),
            Err(QError::Unsupported { .. })
        ));
        assert!(AssignmentMatrix::new(1, vec![0.5, 0.5, 0.6, 0.5], None).is_err());
    }
}
