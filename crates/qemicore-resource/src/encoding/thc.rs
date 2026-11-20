//! Native logical costs for the nonorthogonal THC encoding of Lee et al.
//!
//! Cost arithmetic follows Eqs. (32), (42), (43) and the ancilla accounting in
//! Section III of <https://arxiv.org/abs/2011.03494>, as implemented by
//! OpenFermion's Apache-2.0 `resource_estimates/thc/compute_cost_thc.py`:
//! <https://github.com/quantumlib/OpenFermion/blob/main/src/openfermion/resource_estimates/thc/compute_cost_thc.py>.
//! The two-pass rotation search and small-QROM domain extensions are shared
//! with the native SF/DF models. No external code is imported or executed.
//!
//! [`analyze`] normalizes the actual fitted Hamiltonian at fixed normal-ordered
//! h, using its own J/K corrections, not corrections from the original ERIs.
//! Finite registers, initial eigenstate preparation, physical layout and roundoff enclosure
//! remain outside this ideal logical model. The separate [`precision`] API
//! adds a coefficient-only replacement bound without changing this analysis.
//! [`rotation`] composes that bound with independently rounded orbital angles.
//! [`preparation`] additionally retains flagged padded-register preparation.
//! [`allocation`] searches finite widths at a fixed retained fit.

pub mod allocation;
pub mod precision;
pub mod preparation;
pub mod rotation;

use super::{BlockEncoding, Cost, EncodingLambda, Inputs, PrecisionSettings};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg::eigh, reduce, workspace::Reservation};

/// The THC circuit of Lee et al. (2021), Eqs. (32), (42) and (43).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorHypercontraction {
    /// THC leaf count M. The circuit's shared index register requires M >= N/2.
    pub rank: usize,
    /// Givens-angle width beta, 3 through 64 bits.
    pub rotation_bits: u32,
}

impl BlockEncoding for TensorHypercontraction {
    fn name(&self) -> &'static str {
        "tensor-hypercontraction"
    }

    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        super::check_inputs(inputs, self.rank, "tensor hypercontraction")?;
        PrecisionSettings {
            coefficient_bits: inputs.coefficient_bits,
            rotation_bits: self.rotation_bits,
        }
        .validate()?;
        if self.rank < inputs.spin_orbitals / 2 {
            return Err(invalid("the THC circuit requires rank >= spatial orbitals"));
        }
        let data = self
            .rank
            .checked_add(1)
            .and_then(|v| self.rank.checked_mul(v))
            .map(|v| v / 2)
            .and_then(|v| v.checked_add(inputs.spin_orbitals / 2))
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(numeric)?;
        // Integer-valued arithmetic is exact below 2^53; larger shapes are refused.
        exact(data)?;
        let steps = count(super::walk_steps(inputs))?;
        let first = pass(self, inputs, data, steps, super::INITIAL_STEPS, None)?;
        let second = pass(self, inputs, data, steps, exact(first.0)?, None)?;
        let toffolis = second.0.checked_mul(steps).ok_or_else(numeric)?;
        Ok(Cost {
            encoding: self.name(),
            toffolis_per_step: second.0,
            steps,
            toffolis,
            logical_qubits: second.1,
            rotation_bits: second.2,
            model: format!(
                "nonorthogonal THC (Lee et al. 2021, Eqs. (32), (42), (43), Section III; \
                 OpenFermion reference arithmetic): M = {}, coefficient bits = {}, beta = {}, \
                 b_r = {} by two-pass search from 20000; lambda = {:.6} Ha. \
                 Ideal logical model only; finite-register energy errors, initial-state \
                 preparation, factories, routing and floating-point enclosure excluded; \
                 total Toffolis use checked integer multiplication",
                self.rank, inputs.coefficient_bits, self.rotation_bits, second.2, inputs.lambda
            ),
        })
    }
}

// Returns step cost, total logical qubits and equal-superposition rotation width.
fn pass(
    encoding: &TensorHypercontraction,
    inputs: &Inputs,
    data: u64,
    steps: u64,
    guess: f64,
    preparation_bits: Option<u32>,
) -> Result<(u64, u64, u32)> {
    let m_rank = u64::try_from(encoding.rank).map_err(|_| numeric())?;
    let n = exact(u64::try_from(inputs.spin_orbitals).map_err(|_| numeric())?)?;
    let m = exact(m_rank)?;
    let d = exact(data)?;
    let nm = register_bits(m_rank.checked_add(1).ok_or_else(numeric)?);
    let nc = register_bits(data);
    let chi = f64::from(inputs.coefficient_bits);
    let beta = f64::from(encoding.rotation_bits);
    let width = 2.0 * nm + 2.0 + chi;
    let br = preparation_bits.unwrap_or_else(|| super::rotation_bits(d, nm, guess));
    let (qrom_split, qrom_cost) = super::qrom(d, width);
    let prepare = 2.0 * (10.0 * nm + 2.0 * f64::from(br) - 9.0)
        + 2.0 * (nm * nm + nm - 1.0)
        + qrom_cost
        + super::qrom_inverse(d).1
        + 2.0 * chi
        + 4.0 * nm
        + 2.0 * nm
        + 2.0;
    let k1 = 2f64.powf(super::qrom_inverse(m + n / 2.0).0);
    let select = 2.0 * n
        + (m + n / 2.0 - 2.0)
        + (m - 2.0)
        + 4.0 * n * (beta - 2.0)
        + 2.0
        + (m / k1).ceil()
        + (n / 2.0 / k1).ceil()
        + k1
        + super::qrom_inverse(m).1;
    let step_cost = count(prepare + select + 2.0 * nm + chi + 4.0)?;
    let common = 2.0 * register_bits(steps.checked_add(1).ok_or_else(numeric)?) - 1.0
        + n
        + 2.0 * nm
        + chi
        + 7.0
        + preparation_bits.map_or(beta, |bits| beta.max(f64::from(bits)))
        + nc;
    // ceil(log2(d/2^k)) = ceil(log2(d)) - k, without logarithm rounding.
    let qrom_ancillas = width * 2f64.powf(qrom_split) + nc - qrom_split;
    let rotation_ancillas = beta * n / 2.0 + beta - 2.0 + width;
    let preparation_ancillas = preparation_bits.map_or(0.0, |bits| f64::from(bits) - 2.0);
    Ok((
        step_cost,
        count(
            common
                + qrom_ancillas
                    .max(rotation_ancillas)
                    .max(preparation_ancillas),
        )?,
        br,
    ))
}

fn register_bits(entries: u64) -> f64 {
    f64::from(u64::BITS - (entries - 1).leading_zeros())
}

fn exact(value: u64) -> Result<f64> {
    if value >= 1_u64 << 53 {
        return Err(numeric());
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "checked below the exact f64 integer limit"
    )]
    Ok(value as f64)
}

fn count(value: f64) -> Result<u64> {
    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 || value >= 2f64.powi(53) {
        return Err(numeric());
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "positive finite integer below 2^53 checked above"
    )]
    Ok(value as u64)
}

/// Normalization and ideal electronic scalar restoration for actual THC factors.
/// One-body input, nuclear/core constants and prior factorization errors stay
/// caller-owned. This is not a finite-register quantum-energy certificate.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// T-prime = h - K(I)/2 + J(I), computed from the fitted tensor itself.
    pub corrected_one_body: Matrix<f64>,
    /// Schatten norm of T-prime plus half the normalized core entrywise one-norm.
    pub lambda: EncodingLambda,
    /// Ideal electronic energy = lambda * block eigenvalue + electronic_offset.
    /// Add nuclear and electronic frozen-core constants separately, once.
    pub electronic_offset: f64,
    /// Corrected one-body trace contribution to electronic_offset, in Hartree.
    pub one_body_trace: f64,
    /// Negative half signed normalized-core sum, in Hartree; no amplification shift.
    pub factor_centering: f64,
    /// Logical cost at the caller's specified QPE precision and register widths.
    pub cost: Cost,
    _storage: Reservation<'a>,
}

/// Analyze the actual retained THC Hamiltonian, with normal-ordered h fixed.
/// No full-ERI corrections, n^4 tensor or external cost engine is used.
/// # Errors
/// Refuses invalid/asymmetric h, an unsupported circuit rank, arithmetic/count
/// overflow, exhausted memory, cancellation or a nonpositive normalization.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::Factorization<'_>,
    precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    analyze_model(
        ctx,
        one_body,
        (factors.leaves(), factors.core()),
        |ctx, density| factors.contract(ctx, density),
        precision,
        settings,
    )
}

/// Analyze a retained THC interaction transported without refitting.
///
/// The caller supplies normal-ordered h in the target frame and establishes
/// target-orbital orthonormality in the source overlap metric. Source fit bounds
/// and residuals are not transferred. Source leaf count, including zero columns,
/// is retained in the cost; no optimal-compression or complete-accuracy claim is made.
/// The existing circuit requires at least two target spatial orbitals and a
/// source leaf count no smaller than that target dimension.
/// Nuclear and frozen-core constants remain separate, as in [`analyze`].
/// # Errors
/// Refuses malformed h, unsupported circuit rank, nonpositive normalization,
/// size/arithmetic overflow, memory exhaustion or cancellation.
pub fn analyze_transformed<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    analyze_model(
        ctx,
        one_body,
        (factors.leaves(), factors.core()),
        |ctx, density| factors.contract(ctx, density),
        precision,
        settings,
    )
}

fn analyze_model<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    matrices: (&Matrix<f64>, &Matrix<f64>),
    contract: impl FnOnce(&Ctx, &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)>,
    precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    settings.validate()?;
    let (x, z) = matrices;
    let n = x.rows();
    super::check_inputs(
        &Inputs {
            spin_orbitals: n.checked_mul(2).ok_or_else(numeric)?,
            lambda: 1.0,
            precision,
            coefficient_bits: settings.coefficient_bits,
        },
        x.cols(),
        "tensor hypercontraction",
    )?;
    if x.cols() < n {
        return Err(invalid("the THC circuit requires rank >= spatial orbitals"));
    }
    if one_body.rows() != n
        || one_body.cols() != n
        || !one_body.all_finite()
        || !symmetric(ctx, one_body)?
    {
        return Err(invalid(
            "one-body input must be finite, symmetric and match the spatial basis",
        ));
    }
    let bytes = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(numeric)?;
    let workspace = bytes.checked_mul(12).ok_or_else(numeric)?;
    ctx.memory().check(workspace)?;
    let storage = Reservation::new(ctx, bytes)?;
    let _scratch = Reservation::new(ctx, workspace - bytes)?;
    let (j, k) = contract(ctx, &Matrix::identity(n))?;
    let corrected = one_body.axpy(-0.5, &k)?.axpy(1.0, &j)?;
    let (eigenvalues, _) = eigh(ctx, &corrected)?;
    let one_body_norm = reduce::sum(&eigenvalues.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let mut absolute_rows = Vec::with_capacity(z.rows());
    let mut signed_rows = Vec::with_capacity(z.rows());
    let mut terms = vec![0.0; z.cols()];
    for mu in 0..z.rows() {
        ctx.check_cancelled()?;
        let norm_mu = reduce::dot(x.column(mu), x.column(mu));
        for (nu, value) in terms.iter_mut().enumerate() {
            *value = z.get(mu, nu) * norm_mu * reduce::dot(x.column(nu), x.column(nu));
        }
        signed_rows.push(reduce::sum(&terms));
        for value in &mut terms {
            *value = value.abs();
        }
        absolute_rows.push(reduce::sum(&terms));
    }
    let lambda = EncodingLambda {
        one_body: one_body_norm,
        two_body: 0.5 * reduce::sum(&absolute_rows),
    };
    let trace: Vec<_> = (0..n).map(|p| corrected.get(p, p)).collect();
    let one_body_trace = reduce::sum(&trace);
    let factor_centering = -0.5 * reduce::sum(&signed_rows);
    let electronic_offset = one_body_trace + factor_centering;
    if !lambda.total().is_finite() || !electronic_offset.is_finite() {
        return Err(numeric());
    }
    let cost = TensorHypercontraction {
        rank: x.cols(),
        rotation_bits: settings.rotation_bits,
    }
    .cost(&Inputs {
        spin_orbitals: n.checked_mul(2).ok_or_else(numeric)?,
        lambda: lambda.total(),
        precision,
        coefficient_bits: settings.coefficient_bits,
    })?;
    Ok(Analysis {
        corrected_one_body: corrected,
        lambda,
        electronic_offset,
        one_body_trace,
        factor_centering,
        cost,
        _storage: storage,
    })
}

fn symmetric(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<bool> {
    let scale = matrix
        .as_slice()
        .iter()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    if scale == 0.0 {
        return Ok(true);
    }
    for p in 0..matrix.rows() {
        ctx.check_cancelled()?;
        for q in 0..p {
            if (matrix.get(p, q) / scale - matrix.get(q, p) / scale).abs() > 1e-12 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.thc".into(),
        message: message.into(),
    }
}
fn numeric() -> QError {
    QError::Numeric {
        operation: "THC encoding".into(),
        message: "nonfinite arithmetic or count exceeds the exact-integer/checked-total domain"
            .into(),
    }
}
