//! Finite THC coefficients and independent orbital-angle replacement.
//!
//! Compose the triangular sampler with the existing nearest-dyadic-turn Givens
//! model. For A=N_up+N_down-I, a rank-one projector change bounded by d gives
//! ||A'-A|| <= 2d. A squared or symmetrized pair changes by at most the sum
//! of its two A bounds, capped at two. Multiply by the *finite* signed weight's
//! magnitude, then add the coefficient bound once. No mutual orthogonality of
//! independently rounded orbitals is required. Ideal lambda and all scalar
//! restoration parts remain fixed; do not rebuild J/K from rounded leaves.
//!
//! This original triangle/product-norm composition reuses native Givens code.
//! Individual controlled orbital rotations follow the setting of Lee et al.,
//! sections II.4/III.3, <https://arxiv.org/html/2011.03494v2>. Rounding convention,
//! scalar bookkeeping and error model are explicit here, not paper benchmarks.
//! Uniform preparation, synthesis, QPE, fitting/upstream error and floating-point
//! enclosure are separate. No ordinary workflow budget changes through this API.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

use super::{PrecisionSettings, precision};
use crate::encoding::givens;

/// Version of the triangular-coefficient/nearest-turn orbital model.
pub const METHOD: &str = "native-thc-coefficient-rotation/1";
/// Exclusions after the separate coefficient and rotation contributions.
pub const OMISSION: &str = "THC finite coefficients and independent nearest-dyadic-turn orbital replacement at fixed ideal lambda and scalar restoration; uniform/spin/pair-order preparation, SELECT/reflection synthesis, QPE, fitting and upstream errors are separate; eigensolver, trigonometric and floating-point roundoff are not enclosed";

/// Complete native witness for one independently controlled orbital.
#[derive(Debug, Clone, PartialEq)]
pub struct Orbital {
    /// Adjacent-plane angles in preparation order, including exact integer turns.
    pub rotations: Vec<givens::Rotation>,
    /// Normalized, canonical-phase input in the existing Givens convention.
    pub ideal: Vec<f64>,
    /// Finite-angle reconstruction; no post hoc normalization or repair.
    pub encoded: Vec<f64>,
    /// Rank-one projector replacement bound, between zero and one.
    pub projector_bound: f64,
    /// Bound on centered spin-summed occupation replacement, twice the above.
    pub occupation_bound: f64,
    /// Measured ideal-angle reconstruction residual, not a roundoff enclosure.
    pub reconstruction_residual: f64,
}

/// Rotation-only contribution for one retained sampler label.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    /// Same ordered label as the owned coefficient analysis.
    pub label: precision::Label,
    /// Signed finite coefficient in Hartree, not the original ideal coefficient.
    pub encoded_weight: Energy,
    /// Bound on this one-body/squared/symmetrized operator replacement.
    pub operator_bound: f64,
    /// Absolute finite weight times operator bound, in Hartree.
    pub bound: Energy,
}

/// Complete retained coefficient/rotation analysis at unchanged scalar offsets.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Owned coefficient analysis, including original cost and exact alias table.
    pub coefficients: precision::Analysis<'a>,
    /// Angle width shared with the logical cost's supplied precision settings.
    pub rotation_bits: u32,
    /// All corrected one-body eigenvectors, ascending eigenvalue order.
    pub one_body: Vec<Orbital>,
    /// Every retained leaf, including canonical zero-leaf dummies.
    pub leaves: Vec<Orbital>,
    /// One-body then lexicographic triangular pair contributions, zeros retained.
    pub branches: Vec<Branch>,
    /// Rotation-only contribution, without coefficient double counting.
    pub rotation_bound: Energy,
    /// Coefficient plus rotation bound, not total quantum-energy accuracy.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Complete peak and retained bytes beyond caller-owned one-body/fitted sources.
/// Both the coefficient and rotation envelopes stay charged until output drop.
/// No four-index tensor or Fock-space matrix is constructed by production code.
///
/// # Errors
/// Refuses rank < n, n < 2, checked arithmetic and address-space overflow.
pub fn workspace_bytes(n: usize, rank: usize) -> Result<u64> {
    precision::workspace_bytes(n, rank)?
        .checked_add(rotation_bytes(n, rank)?)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(numeric)
}

fn rotation_bytes(n: usize, rank: usize) -> Result<u64> {
    // Retained angles/vectors plus one prepared orbital and reduction scratch.
    n.checked_add(rank)
        .and_then(|columns| columns.checked_mul(n))
        .and_then(|v| v.checked_mul(512))
        .and_then(|v| {
            rank.checked_add(1)?
                .checked_mul(rank)?
                .checked_div(2)?
                .checked_add(n)?
                .checked_mul(128)?
                .checked_add(v)
        })
        .and_then(|v| v.checked_add(1 << 20))
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(numeric)
}

/// Analyze fitted THC coefficients and orbital angles without changing the fit.
/// The supplied spatial basis must be physically orthonormal, as in THC analysis.
///
/// # Errors
/// Refuses invalid shapes/settings, exhausted memory, cancellation and nonfinite
/// arithmetic. All reservations are released on failure; no partial result.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::Factorization<'_>,
    qpe_precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    admit(ctx, factors.leaves(), settings)?;
    let coefficients = precision::analyze(ctx, one_body, factors, qpe_precision, settings)?;
    compose(ctx, coefficients, settings.rotation_bits)
}

/// Analyze a transported retained fit without re-fitting or deleting zero leaves.
/// The caller must establish physical orthonormality of the target spatial basis.
///
/// # Errors
/// As [`analyze`]; unsupported/nonfinite transported operators are refused.
pub fn analyze_transformed<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    qpe_precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    admit(ctx, factors.leaves(), settings)?;
    let coefficients =
        precision::analyze_transformed(ctx, one_body, factors, qpe_precision, settings)?;
    compose(ctx, coefficients, settings.rotation_bits)
}

fn admit(ctx: &Ctx, leaves: &Matrix<f64>, settings: PrecisionSettings) -> Result<()> {
    ctx.check_cancelled()?;
    settings.validate()?;
    givens::validate_bits(settings.rotation_bits)?;
    ctx.memory()
        .check(workspace_bytes(leaves.rows(), leaves.cols())?)
}

fn compose<'a>(
    ctx: &'a Ctx,
    coefficients: precision::Analysis<'a>,
    rotation_bits: u32,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    let n = coefficients.one_body_orbitals.rows();
    let rank = coefficients.leaf_orbitals.cols();
    let bytes = rotation_bytes(n, rank)?;
    let storage = Reservation::new(ctx, bytes)?;
    // This independent nested quota is backed by the retained parent envelope.
    let work = ctx.child("thc/rotations").with_memory_limit(bytes);
    work.progress(None, None, Some(0.0));
    work.check_cancelled()?;
    let one_body = prepare(
        &work.child("one-body"),
        &coefficients.one_body_orbitals,
        rotation_bits,
    )?;
    let leaves = prepare(
        &work.child("leaves"),
        &coefficients.leaf_orbitals,
        rotation_bits,
    )?;
    let mut branches = Vec::with_capacity(coefficients.branches.len());
    let mut errors = Vec::with_capacity(branches.capacity());
    for (i, branch) in coefficients.branches.iter().enumerate() {
        work.check_cancelled()?;
        let operator_bound = match branch.label {
            precision::Label::OneBody(p) => one_body[p].occupation_bound,
            precision::Label::Pair(mu, nu) => {
                (leaves[mu].occupation_bound + leaves[nu].occupation_bound).min(2.0)
            }
        };
        let bound = branch.encoded.abs() * operator_bound;
        if !bound.is_finite() {
            return Err(numeric());
        }
        errors.push(bound);
        branches.push(Branch {
            label: branch.label,
            encoded_weight: Energy::hartree(branch.encoded),
            operator_bound,
            bound: Energy::hartree(bound),
        });
        work.progress(
            None,
            Some(bound),
            Some((i + 1) as f64 / coefficients.branches.len() as f64),
        );
    }
    let rotation_bound = reduce::sum(&errors);
    let bound = coefficients.bound.as_hartree() + rotation_bound;
    if !bound.is_finite() {
        return Err(numeric());
    }
    work.check_cancelled()?;
    Ok(Analysis {
        coefficients,
        rotation_bits,
        one_body,
        leaves,
        branches,
        rotation_bound: Energy::hartree(rotation_bound),
        bound: Energy::hartree(bound),
        _storage: storage,
    })
}

fn prepare(ctx: &Ctx, matrix: &Matrix<f64>, bits: u32) -> Result<Vec<Orbital>> {
    let mut out = Vec::with_capacity(matrix.cols());
    for column in 0..matrix.cols() {
        ctx.check_cancelled()?;
        let p = givens::prepare(ctx, matrix.column(column), bits)?;
        out.push(Orbital {
            rotations: p.rotations().to_vec(),
            ideal: p.ideal().to_vec(),
            encoded: p.encoded().to_vec(),
            projector_bound: p.projector_bound(),
            occupation_bound: 2.0 * p.projector_bound(),
            reconstruction_residual: p.reconstruction_residual(),
        });
        ctx.progress(None, None, Some((column + 1) as f64 / matrix.cols() as f64));
        ctx.check_cancelled()?;
    }
    Ok(out)
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "THC orbital-angle replacement".into(),
        message: "workspace size or coefficient/rotation bound overflow".into(),
    }
}
