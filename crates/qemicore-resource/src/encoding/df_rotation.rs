//! DF coefficient and orbital-angle replacement at fixed scalar restoration.
//!
//! This composes [`super::df_precision`] with [`super::givens`]. After finite
//! alias preparation each branch is C(B) = sum_i b_i (n_ui,up+n_ui,down-I).
//! Quantizing each orbital independently gives C(D); the rounded orbitals need
//! not be mutually orthogonal. For projector errors d_i, the two spin channels
//! give eta = 2 sum_i |b_i| d_i >= ||C(D)-C(B)||. Both operator norms are at
//! most t = sum_i |b_i|, including nonorthogonal rounded orbitals. Thus a squared
//! branch 2 C(B)^2-I changes by at most 4 t eta. Multiply by the *finite* root
//! weight, not the ideal root weight, then add the coefficient-only bound.
//!
//! These are triangle/product-norm bounds for the explicit idealized operator,
//! not paper-prescribed tolerances or compiled gate errors. Scalar restoration
//! stays fixed. Uniform preparation, synthesis, eigensolver/roundoff enclosures,
//! factor truncation and physical errors remain excluded. Ordinary workflow
//! budgets and the cost-only rotation_bits control are unchanged by this API.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, linalg::eigh, reduce, workspace::Reservation};

use super::{DoubleFactorized, DoubleFactors, df_precision, givens};

/// Version of the composed nested-alias/nearest-turn rotation model.
pub const METHOD: &str = "native-df-coefficient-rotation/1";
/// Errors still excluded after the separate coefficient and orbital-angle terms.
pub const OMISSION: &str = "DF finite precision: nested coefficient and nearest-dyadic-turn orbital replacement are bounded separately at fixed ideal scalar restoration; uniform-state preparation, SELECT/reflection gate synthesis and other circuit errors remain unbounded; eigensolver and floating-point roundoff are not enclosed";

/// Streamed rotation diagnostics for one branch, including empty factors.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchError {
    /// Finite root weight, in Hartree.
    pub encoded_weight: Energy,
    /// L1 norm of the finite conditional coefficients.
    pub encoded_norm: f64,
    /// Bound on the centered spin-summed conditional operator replacement.
    pub conditional_bound: f64,
    /// Contribution after the branch polynomial and finite root weight.
    pub bound: Energy,
    /// Largest measured ideal-angle reconstruction residual in this branch.
    pub reconstruction_residual: f64,
    /// Number of angles across all retained orbital columns.
    pub angles: usize,
}

/// Coefficient and rotation contributions, without double counting root errors.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Existing coefficient-only analysis with its unchanged ideal normalization.
    pub coefficients: df_precision::Analysis<'a>,
    /// One-body then factor-order rotation contributions.
    pub branches: Vec<BranchError>,
    /// Angle width in this explicit native convention.
    pub rotation_bits: u32,
    /// Sum of the rotation contributions, in Hartree.
    pub rotation_bound: Energy,
    /// Coefficient plus rotation bound, not a complete quantum-energy bound.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Conservative peak bytes beyond caller-owned corrected matrix/spectral factors.
/// Also admits [`analyze_vectors`], where at most one factor rotation is retained.
///
/// # Errors
/// Refuses zero spatial dimension and byte-count overflow.
pub fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    let coefficient = df_precision::workspace_bytes(n, factors)?;
    let n = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(128))
        .and_then(|v| n.checked_mul(640)?.checked_add(v))
        .and_then(|v| factors.checked_add(1)?.checked_mul(128)?.checked_add(v))
        .and_then(|v| v.checked_add(coefficient))
        .ok_or_else(|| invalid("rotation workspace overflow"))
}

/// Compose finite alias coefficients with finite-angle orbital projectors.
/// Spectral factors must share the corrected one-body operator's spatial basis.
/// Only one orbital preparation is live at a time; no Fock matrix or n^4 tensor
/// is built. Supplied retained rotations remain caller-owned and budgeted.
///
/// # Errors
/// Refuses incompatible shapes/widths, invalid coefficient input, nonfinite
/// arithmetic, exhausted memory or cancellation. No partial analysis returns.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactorized<'_>,
    coefficient_bits: u32,
    rotation_bits: u32,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    givens::validate_bits(rotation_bits)?;
    let n = corrected.rows();
    let summary = factors.summary();
    let bytes = workspace_bytes(n, summary.eigenvalues.len())?;
    ctx.memory().check(bytes)?;
    if factors.rotations().iter().any(|u| u.rows() != n) {
        return Err(invalid(
            "spectral factors and T-prime must share a spatial basis",
        ));
    }
    let coefficients = df_precision::analyze(ctx, corrected, summary, coefficient_bits)?;
    let storage = Reservation::new(ctx, 128 * (summary.eigenvalues.len() as u64 + 1))?;
    let _eigen_storage = Reservation::new(ctx, 128 * n as u64 * n as u64)?;
    let (one_body, one_rotation) = eigh(ctx, corrected)?;
    let mut branches = Vec::with_capacity(summary.eigenvalues.len() + 1);
    for (i, (values, rotation)) in std::iter::once((&one_body, &one_rotation))
        .chain(summary.eigenvalues.iter().zip(factors.rotations()))
        .enumerate()
    {
        let weight = coefficients.branches[i].encoded_weight;
        let branch = evaluate_branch(
            ctx,
            values,
            rotation,
            weight,
            (coefficient_bits, rotation_bits),
            i == 0,
        )?;
        ctx.progress(
            None,
            Some(branch.bound.as_hartree()),
            Some((i + 1) as f64 / (summary.eigenvalues.len() + 1) as f64),
        );
        branches.push(branch);
        ctx.check_cancelled()?;
    }
    finish(coefficients, branches, rotation_bits, storage)
}

/// Stream factor rotations from the actual input vectors and verify their spectra.
///
/// `summary` is the cost model's retained [`DoubleFactors`], not an independent
/// requested approximation. Each factor is decomposed at that summary's C41
/// threshold; retained eigenvalues must match its corresponding row bitwise.
/// This prevents stale retained eigenvalues from being paired with newly
/// reconstructed rotations; spectral equality alone does not identify a matrix.
/// Recomputed rotations have the same deterministic conventions as
/// [`DoubleFactorized::from_vectors`]. Only one factor rotation is retained,
/// using [`workspace_bytes`] independently of the total n^2 L rotation storage.
/// Inputs and summary remain caller-owned; no four-index tensor is allocated.
///
/// # Errors
/// Refuses invalid/mismatched matrices or spectra, invalid register widths,
/// nonfinite arithmetic, memory exhaustion or cancellation.
pub fn analyze_vectors<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    summary: &DoubleFactors,
    coefficient_bits: u32,
    rotation_bits: u32,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    givens::validate_bits(rotation_bits)?;
    let n = corrected.rows();
    ctx.memory().check(workspace_bytes(n, vectors.len())?)?;
    if summary.eigenvalues.len() != vectors.len()
        || vectors.iter().any(|v| v.rows() != n || v.cols() != n)
    {
        return Err(invalid(
            "factor shapes/count must match T-prime and the cost spectrum",
        ));
    }
    let coefficients = df_precision::analyze(ctx, corrected, summary, coefficient_bits)?;
    let storage = Reservation::new(ctx, 128 * (vectors.len() as u64 + 1))?;
    let mut branches = Vec::with_capacity(vectors.len() + 1);
    {
        let _eigen_storage = Reservation::new(ctx, 128 * n as u64 * n as u64)?;
        let (values, rotation) = eigh(ctx, corrected)?;
        branches.push(evaluate_branch(
            ctx,
            &values,
            &rotation,
            coefficients.branches[0].encoded_weight,
            (coefficient_bits, rotation_bits),
            true,
        )?);
    }
    for (i, vector) in vectors.iter().enumerate() {
        ctx.check_cancelled()?;
        let factor =
            DoubleFactorized::from_vectors(ctx, std::slice::from_ref(vector), summary.threshold)?;
        let values = &factor.summary().eigenvalues[0];
        if values.len() != summary.eigenvalues[i].len()
            || values
                .iter()
                .zip(&summary.eigenvalues[i])
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(invalid(
                "recomputed retained spectrum differs from the cost spectrum",
            ));
        }
        let branch = evaluate_branch(
            ctx,
            values,
            &factor.rotations()[0],
            coefficients.branches[i + 1].encoded_weight,
            (coefficient_bits, rotation_bits),
            false,
        )?;
        // A named stage makes live cancellation tests distinguish rotation
        // streaming from the earlier coefficient-analysis progress events.
        ctx.child("df-rotation-stream").progress(
            None,
            Some(branch.bound.as_hartree()),
            Some((i + 1) as f64 / vectors.len() as f64),
        );
        branches.push(branch);
        ctx.check_cancelled()?;
    }
    finish(coefficients, branches, rotation_bits, storage)
}

fn evaluate_branch(
    ctx: &Ctx,
    values: &[f64],
    rotation: &Matrix<f64>,
    weight: f64,
    bits: (u32, u32),
    one_body: bool,
) -> Result<BranchError> {
    let finite = df_precision::prepare_branch(ctx, values, bits.0)?;
    let (eta, residual) = branch_error(ctx, &finite.normalized, rotation, bits.1)?;
    let polynomial_bound = if one_body {
        eta
    } else {
        4.0 * finite.encoded_norm * eta
    };
    let bound = weight * polynomial_bound;
    if !bound.is_finite() {
        return Err(invalid("weighted rotation error overflow"));
    }
    Ok(BranchError {
        encoded_weight: Energy::hartree(weight),
        encoded_norm: finite.encoded_norm,
        conditional_bound: eta,
        bound: Energy::hartree(bound),
        reconstruction_residual: residual,
        angles: values
            .len()
            .checked_mul(rotation.rows() - 1)
            .ok_or_else(|| invalid("angle count overflow"))?,
    })
}

fn finish<'a>(
    coefficients: df_precision::Analysis<'a>,
    branches: Vec<BranchError>,
    rotation_bits: u32,
    storage: Reservation<'a>,
) -> Result<Analysis<'a>> {
    let rotation_bound = reduce::sum(
        &branches
            .iter()
            .map(|b| b.bound.as_hartree())
            .collect::<Vec<_>>(),
    );
    let bound = coefficients.bound.as_hartree() + rotation_bound;
    if !bound.is_finite() {
        return Err(invalid("composed rotation error overflow"));
    }
    Ok(Analysis {
        coefficients,
        branches,
        rotation_bits,
        rotation_bound: Energy::hartree(rotation_bound),
        bound: Energy::hartree(bound),
        _storage: storage,
    })
}

fn branch_error(ctx: &Ctx, values: &[f64], u: &Matrix<f64>, bits: u32) -> Result<(f64, f64)> {
    if u.cols() != values.len() {
        return Err(invalid("rotation columns must match retained eigenvalues"));
    }
    let _scratch = Reservation::new(ctx, 32 * u.rows() as u64)?;
    let mut column = vec![0.0; u.rows()];
    let mut terms = Vec::with_capacity(values.len());
    let mut residual = 0.0_f64;
    for (i, value) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        for (p, x) in column.iter_mut().enumerate() {
            *x = u.get(p, i);
        }
        let prepared = givens::prepare(ctx, &column, bits)?;
        terms.push(2.0 * value.abs() * prepared.projector_bound());
        residual = residual.max(prepared.reconstruction_residual());
    }
    Ok((reduce::sum(&terms), residual))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.df_rotation".into(),
        message: message.into(),
    }
}
