//! Flag-preserving preparation of the THC triangular/sentinel label registers.
//!
//! At fixed original scalar restoration the real-arithmetic model is
//! `(1-p_fail) H_finite + p_fail lambda I`, where H_finite already contains the
//! finite coefficients and orbital angles. Failure selects identity, with no
//! coefficient sign or postselection. Add `2 lambda p_fail` to the existing
//! replacement bound. Spin and Hermitian pair-order compression use exact
//! Hadamards; synthesis, catalyst initialization and roundoff remain separate.
//! The padded layout follows Lee et al. section III.2:
//! <https://arxiv.org/html/2011.03494v3>. This original composition is not a
//! compiled-circuit certificate and does not change ordinary workflow behavior.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{Cost, Inputs, PrecisionSettings, TensorHypercontraction, precision, rotation};
use crate::encoding::uniform;

/// Version of the native padded-register, identity-on-failure composition.
pub const METHOD: &str = "native-thc-flagged-preparation/1";
/// Separately versioned operation-count variant, not published-table reproduction.
pub const COST_METHOD: &str = "native-thc-explicit-preparation-cost/1";

/// Immutable valid-label layout; no exponentially sized state is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    orbitals: usize,
    rank: usize,
    register_bits: u32,
    entries: usize,
}

impl Layout {
    /// Two equally padded registers, each containing M leaf labels and sentinel M.
    /// # Errors
    /// Refuses rank < n, n < 2, overflow and a combined register above 52 bits.
    pub fn new(orbitals: usize, rank: usize) -> Result<Self> {
        if orbitals < 2 || rank < orbitals {
            return Err(invalid("requires rank >= spatial orbitals >= 2"));
        }
        let successor = rank.checked_add(1).ok_or_else(numeric)?;
        let register_bits = usize::BITS - rank.leading_zeros();
        if 2 * register_bits > uniform::MAX_INDEX_BITS {
            return Err(invalid("combined padded index register exceeds 52 bits"));
        }
        let entries = rank
            .checked_mul(successor)
            .map(|v| v / 2)
            .and_then(|v| v.checked_add(orbitals))
            .ok_or_else(numeric)?;
        Ok(Self {
            orbitals,
            rank,
            register_bits,
            entries,
        })
    }

    /// Spatial orbital count.
    pub fn orbitals(self) -> usize {
        self.orbitals
    }
    /// Retained leaf count, including zero leaves.
    pub fn rank(self) -> usize {
        self.rank
    }
    /// Width of each of the two label registers.
    pub fn register_bits(self) -> u32 {
        self.register_bits
    }
    /// Combined padded label width.
    pub fn index_bits(self) -> u32 {
        2 * self.register_bits
    }
    /// Number of valid labels, not a power-of-two padded count.
    pub fn entries(self) -> usize {
        self.entries
    }

    /// Alias row and operator label for a valid register pair; None means failure.
    /// One-body rows precede lexicographically ordered mu <= nu pairs.
    pub fn row(self, mu: usize, nu: usize) -> Option<(usize, precision::Label)> {
        if nu == self.rank && mu < self.orbitals {
            return Some((mu, precision::Label::OneBody(mu)));
        }
        if mu > nu || nu >= self.rank {
            return None;
        }
        let remaining = self.rank - mu;
        let row = self.entries - remaining * (remaining + 1) / 2 + nu - mu;
        Some((row, precision::Label::Pair(mu, nu)))
    }
}

/// Logical count variant with explicit preparation width and unchanged ideal QPE.
/// Available catalytic states and ideal dyadic gates are assumed; creation,
/// synthesis accuracy, routing/depth and physical errors are not counted.
/// `Cost::rotation_bits` is preparation width, distinct from orbital beta.
/// # Errors
/// Refuses invalid dimensions/inputs, widths outside 3..=64 and count overflow.
pub fn cost(encoding: TensorHypercontraction, inputs: &Inputs, bits: u32) -> Result<Cost> {
    validate_bits(bits)?;
    crate::encoding::check_inputs(inputs, encoding.rank, "THC preparation")?;
    PrecisionSettings {
        coefficient_bits: inputs.coefficient_bits,
        rotation_bits: encoding.rotation_bits,
    }
    .validate()?;
    let layout = Layout::new(inputs.spin_orbitals / 2, encoding.rank)?;
    let data = u64::try_from(layout.entries()).map_err(|_| numeric())?;
    let steps = super::count(crate::encoding::walk_steps(inputs))?;
    let (step, qubits, _) = super::pass(&encoding, inputs, data, steps, 0.0, Some(bits))?;
    Ok(Cost {
        encoding: "tensor-hypercontraction",
        toffolis_per_step: step,
        steps,
        toffolis: step.checked_mul(steps).ok_or_else(numeric)?,
        logical_qubits: qubits,
        rotation_bits: bits,
        model: format!(
            "{COST_METHOD}: padded triangular/sentinel THC; M = {}, coefficient bits = {}, orbital beta = {}, preparation bits = {bits}; shared phase-gradient width covers both rotations and peak adder scratch is counted; ideal lambda/QPE steps, available catalytic states and ideal dyadic gates; catalyst creation, synthesis accuracy, routing/depth and physical errors excluded",
            encoding.rank, inputs.coefficient_bits, encoding.rotation_bits
        ),
    })
}

/// One signed finite coefficient before and after the success weight.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    /// Original alias label; zero labels remain present.
    pub label: precision::Label,
    /// Finite coefficient/rotation model's weight, before uniform preparation.
    pub finite_weight: Energy,
    /// Weight multiplied by 1-p_fail; never conditionally renormalized.
    pub success_weight: Energy,
}

/// Owned coefficient, orbital and uniform witnesses; no production Fock matrix.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Coefficient/rotation reference, including unchanged scalar restoration.
    /// Its nested cost remains the legacy two-pass reference, not this variant.
    pub reference: rotation::Analysis<'a>,
    /// Actual padded registers and row permutation.
    pub layout: Layout,
    /// Actual finite-angle amplitudes, failure and normalization diagnostic.
    pub preparation: uniform::Prepared,
    /// Real-arithmetic success factor 1-p_fail, not raw rounded amplitude norm.
    pub success_probability: f64,
    /// Every finite signed branch before and after applying the success factor.
    pub branches: Vec<Branch>,
    /// Identity coefficient on failure; not folded into the original scalar.
    pub failure_identity: Energy,
    /// Uniform-only 2*lambda*p_fail bound.
    pub preparation_bound: Energy,
    /// Coefficient + orbital rotation + uniform bound, each counted once.
    pub bound: Energy,
    /// Explicit-width logical variant matching this preparation width.
    pub cost: Cost,
    _storage: Reservation<'a>,
}

/// Full admitted and retained envelope beyond caller-owned fitted sources.
/// # Errors
/// Refuses unsupported layouts, size/address-space overflow and invalid shapes.
pub fn workspace_bytes(n: usize, rank: usize) -> Result<u64> {
    let layout = Layout::new(n, rank)?;
    rotation::workspace_bytes(n, rank)?
        .checked_add(extra_bytes(layout)?)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(numeric)
}

fn extra_bytes(layout: Layout) -> Result<u64> {
    layout
        .entries
        .checked_mul(256)
        .and_then(|v| v.checked_add(1 << 20))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(numeric)
}

/// Compose fitted coefficients, orbital angles and flagged uniform preparation.
/// The caller supplies a physically orthonormal spatial basis.
/// # Errors
/// Refuses malformed inputs/settings, exhausted memory, overflow or cancellation.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::Factorization<'_>,
    qpe_precision: f64,
    settings: PrecisionSettings,
    preparation_bits: u32,
) -> Result<Analysis<'a>> {
    admit(ctx, factors.leaves(), preparation_bits)?;
    let reference = rotation::analyze(ctx, one_body, factors, qpe_precision, settings)?;
    compose(ctx, reference, qpe_precision, preparation_bits)
}

/// Compose an explicitly transported fit without pruning or refitting leaves.
/// Target-basis physical orthonormality remains the caller's responsibility.
/// # Errors
/// As [`analyze`]; no partial output is returned after a refused operation.
pub fn analyze_transformed<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    qpe_precision: f64,
    settings: PrecisionSettings,
    preparation_bits: u32,
) -> Result<Analysis<'a>> {
    admit(ctx, factors.leaves(), preparation_bits)?;
    let reference = rotation::analyze_transformed(ctx, one_body, factors, qpe_precision, settings)?;
    compose(ctx, reference, qpe_precision, preparation_bits)
}

fn admit(ctx: &Ctx, leaves: &Matrix<f64>, bits: u32) -> Result<()> {
    ctx.check_cancelled()?;
    validate_bits(bits)?;
    ctx.memory()
        .check(workspace_bytes(leaves.rows(), leaves.cols())?)
}

fn compose<'a>(
    ctx: &'a Ctx,
    reference: rotation::Analysis<'a>,
    qpe_precision: f64,
    bits: u32,
) -> Result<Analysis<'a>> {
    let c = &reference.coefficients;
    let layout = Layout::new(c.one_body_orbitals.rows(), c.leaf_orbitals.cols())?;
    let storage = Reservation::new(ctx, extra_bytes(layout)?)?;
    let work = ctx.child("thc/preparation");
    work.progress(None, None, Some(0.0));
    let preparation = uniform::prepare(
        &work,
        u64::try_from(layout.entries()).map_err(|_| numeric())?,
        layout.index_bits(),
        bits,
    )?;
    let failure = preparation.failure_probability();
    if !(0.0..=1.0).contains(&failure) {
        return Err(numeric());
    }
    let success_probability = 1.0 - failure;
    let lambda = c.lambda.total();
    let preparation_bound = preparation.flag_preserving_lcu_error(Energy::hartree(lambda))?;
    let bound = reference.bound.as_hartree() + preparation_bound.as_hartree();
    if !bound.is_finite() {
        return Err(numeric());
    }
    let cost = cost(
        TensorHypercontraction {
            rank: layout.rank,
            rotation_bits: reference.rotation_bits,
        },
        &Inputs {
            spin_orbitals: 2 * layout.orbitals,
            lambda,
            precision: qpe_precision,
            coefficient_bits: c.coefficient_bits,
        },
        bits,
    )?;
    let mut branches = Vec::with_capacity(c.branches.len());
    for (i, branch) in c.branches.iter().enumerate() {
        work.check_cancelled()?;
        branches.push(Branch {
            label: branch.label,
            finite_weight: Energy::hartree(branch.encoded),
            success_weight: Energy::hartree(success_probability * branch.encoded),
        });
        work.progress(None, None, Some((i + 1) as f64 / c.branches.len() as f64));
    }
    work.check_cancelled()?;
    Ok(Analysis {
        reference,
        layout,
        preparation,
        success_probability,
        branches,
        failure_identity: Energy::hartree(failure * lambda),
        preparation_bound,
        bound: Energy::hartree(bound),
        cost,
        _storage: storage,
    })
}

fn validate_bits(bits: u32) -> Result<()> {
    if !(3..=64).contains(&bits) {
        return Err(invalid("costed preparation width must lie in 3..=64"));
    }
    Ok(())
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.thc.preparation".into(),
        message: message.into(),
    }
}
fn numeric() -> QError {
    QError::Numeric {
        operation: "THC flagged preparation".into(),
        message: "nonfinite arithmetic or exact-count overflow".into(),
    }
}
