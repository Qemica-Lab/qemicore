//! Finite coefficient preparation for the amplified single-factorization LCU.
//!
//! Lee et al. (2021), Appendix B, Eqs. (B3)–(B6) and Fig. 15:
//! <https://arxiv.org/html/2011.03494v3#A2>. Write
//! `C(M) = sum_(pq,spin) M_pq a†_p a_q - tr(M) I`. For symmetric M,
//! `||C(M)|| <= sum_pq |M_pq|`. A root alias table selects weights
//! `S_T, S_1²/4, ...`, and conditional tables select symmetry-unique pairs.
//! Diagonal pair weight is `|M_pp|`, off-diagonal weight is `|M_pq + M_qp|`;
//! ideal spin and swap registers supply both spin blocks and pair orientations.
//!
//! With root probabilities q and normalized conditional matrices B, the actual
//! amplified operator is `lambda [q_0 C(B_0) + sum_l q_l (2 C(B_l)² - I)]`.
//! The original ideal scalar restoration is kept fixed: root quantization's
//! changed amplification identity is part of the replacement error, not silently
//! removed by recentering the finite operator.
//!
//! We bound root coefficient changes and conditional operator changes separately.
//! For a factor, `||2 C(B)² - 2 C(A)²|| <= 2 eta (r + t)`, where eta is
//! the entrywise L1 difference and r/t are the two entrywise norms. Hermiticity
//! bounds the ideal amplified branch norm by `max(1, 2 r² - 1)`.
//! This is a coefficient-only model with ideal uniform-state preparation,
//! SELECT, reflection and synthesis. Floating-point arithmetic is not enclosed.
//! Accepted tiny antisymmetric residues are explicitly projected to the Hermitian
//! part; this is not an eigenvalue bound for arbitrary non-Hermitian input.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

use super::alias;

/// Version of the native nested-coefficient model.
pub const METHOD: &str = "native-sf-nested-alias/1";
/// Remaining errors even after the coefficient-only bound is included.
pub const OMISSION: &str = "SF finite precision: coefficient alias-table replacement is bounded separately; uniform-state preparation, SELECT/reflection synthesis and other circuit errors remain unbounded; floating-point roundoff is not enclosed";

/// One symmetry-preserving conditional preparation, including its actual QROM rows.
#[derive(Debug)]
pub struct PreparedBranch<'a> {
    /// Original entrywise matrix norm (matrix units, not always Hartree).
    pub norm: f64,
    /// Pair sampler; absent for an identically zero matrix.
    pub table: Option<alias::Table<'a>>,
    /// Actual normalized Hermitian matrix after finite pair preparation.
    pub normalized: Matrix<f64>,
    /// Entrywise norm of the ideal normalized Hermitian matrix.
    pub ideal_norm: f64,
    /// Entrywise norm of the finite normalized matrix.
    pub encoded_norm: f64,
    /// Entrywise difference between those matrices, measured in ordinary f64.
    pub l1_error: f64,
    _storage: Reservation<'a>,
}

/// Error decomposition for one root label (zero is the one-body branch).
#[derive(Debug, Clone, PartialEq)]
pub struct BranchError {
    /// Original unnormalized root weight, Hartree.
    pub original_weight: f64,
    /// Actual unnormalized root weight, Hartree.
    pub encoded_weight: f64,
    /// Conditional normalized-matrix L1 replacement error.
    pub l1_error: f64,
    /// Ideal normalized conditional matrix's entrywise norm.
    pub ideal_norm: f64,
    /// Finite normalized conditional matrix's entrywise norm.
    pub encoded_norm: f64,
    /// Root coefficient-change contribution, Hartree.
    pub root_bound: f64,
    /// Conditional preparation contribution, Hartree.
    pub conditional_bound: f64,
}

/// Streamed analysis: retain the root table and O(L) diagnostics, not all factors.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Exact finite root sampler.
    pub root: alias::Table<'a>,
    /// Existing SF cost normalization, unchanged by register quantization.
    pub lambda: Energy,
    /// One-body branch followed by each supplied factor in input order.
    pub branches: Vec<BranchError>,
    /// Sum of root-weight replacement contributions.
    pub root_bound: Energy,
    /// Sum of weighted conditional replacement contributions.
    pub conditional_bound: Energy,
    /// Linear sum of both contributions; excludes other circuit/physical errors.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Conservative peak bytes for streamed analysis, excluding caller-owned matrices.
///
/// # Errors
/// Refuses zero dimensions and size arithmetic overflow.
pub fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    if n == 0 {
        return Err(invalid("a positive spatial dimension is required"));
    }
    let n = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(256))
        .and_then(|v| factors.checked_add(1)?.checked_mul(256)?.checked_add(v))
        .ok_or_else(|| invalid("coefficient workspace overflow"))
}

/// Build a finite conditional pair table and its actual normalized spatial matrix.
///
/// Unique pairs are column-major triangular: q ascending, then p=0..q. Both
/// orientations are populated identically, so quantization cannot break symmetry.
/// The ideal target is the Hermitian part of M divided by its original full
/// entrywise norm; norm and normalization discrepancies are included in eta.
///
/// # Errors
/// Refuses nonfinite/non-square/empty/asymmetric matrices, invalid widths,
/// nonfinite arithmetic, memory exhaustion and cancellation.
pub fn prepare_branch<'a>(
    ctx: &'a Ctx,
    matrix: &Matrix<f64>,
    bits: u32,
) -> Result<PreparedBranch<'a>> {
    ctx.check_cancelled()?;
    validate(ctx, matrix, matrix.rows(), bits)?;
    let n = matrix.rows();
    let bytes = workspace_bytes(n, 0)?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes / 4)?;
    let _scratch = Reservation::new(ctx, bytes / 4)?;
    let norm = norm(ctx, matrix)?;
    let mut normalized = Matrix::zeros(n, n);
    if norm == 0.0 {
        return Ok(PreparedBranch {
            norm,
            table: None,
            normalized,
            ideal_norm: 0.0,
            encoded_norm: 0.0,
            l1_error: 0.0,
            _storage: storage,
        });
    }
    let mut coefficients = Vec::with_capacity(n * (n + 1) / 2);
    for q in 0..n {
        ctx.check_cancelled()?;
        for p in 0..=q {
            coefficients.push(if p == q {
                matrix.get(p, q)
            } else {
                matrix.get(p, q) + matrix.get(q, p)
            });
        }
    }
    let weights: Vec<_> = coefficients.iter().map(|c| c.abs()).collect();
    let table = alias::build(ctx, &weights, bits)?;
    let mut differences = Vec::with_capacity(weights.len());
    let mut ideal = Vec::with_capacity(weights.len());
    let mut actual = Vec::with_capacity(weights.len());
    let mut index = 0;
    for q in 0..n {
        ctx.check_cancelled()?;
        for p in 0..=q {
            let c = coefficients[index];
            let encoded = c.signum() * table.counts()[index] as f64 / table.denominator() as f64;
            let target = c / norm;
            differences.push((encoded - target).abs());
            ideal.push(target.abs());
            actual.push(encoded.abs());
            let entry = if p == q { encoded } else { 0.5 * encoded };
            normalized.set(p, q, entry);
            normalized.set(q, p, entry);
            index += 1;
        }
    }
    let result = PreparedBranch {
        norm,
        table: Some(table),
        normalized,
        ideal_norm: reduce::sum(&ideal),
        encoded_norm: reduce::sum(&actual),
        l1_error: reduce::sum(&differences),
        _storage: storage,
    };
    ctx.check_cancelled()?;
    Ok(result)
}

/// Analyze both nested SF coefficient tables, streaming one conditional at a time.
///
/// Original costs, normalization, rank, QPE precision and scalar restoration are
/// not recomputed for the finite operator. The returned bound compares that
/// finite amplified operator with the ideal amplified operator at fixed offset.
///
/// # Errors
/// Refuses invalid inputs/widths, a zero or nonfinite normalization, arithmetic
/// overflow, memory exhaustion and cancellation. No partial analysis is returned.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    bits: u32,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    let n = corrected.rows();
    let bytes = workspace_bytes(n, vectors.len())?;
    ctx.memory().check(bytes)?;
    for matrix in std::iter::once(corrected).chain(vectors) {
        validate(ctx, matrix, n, bits)?;
    }
    let storage = Reservation::new(ctx, 128 * (vectors.len() as u64 + 1))?;
    let mut weights = Vec::with_capacity(vectors.len() + 1);
    weights.push(norm(ctx, corrected)?);
    for matrix in vectors {
        let s = norm(ctx, matrix)?;
        weights.push(0.25 * s * s);
    }
    let lambda = normalization(ctx, corrected, &weights)?;
    if !lambda.is_finite() || lambda <= 0.0 || weights.iter().any(|w| !w.is_finite()) {
        return Err(invalid("a positive finite SF normalization is required"));
    }
    let root = alias::build(ctx, &weights, bits)?;
    let mut branches = Vec::with_capacity(weights.len());
    for (i, matrix) in std::iter::once(corrected).chain(vectors).enumerate() {
        ctx.check_cancelled()?;
        let branch = prepare_branch(ctx, matrix, bits)?;
        let encoded_weight = lambda * (root.counts()[i] as f64 / root.denominator() as f64);
        if branch.norm == 0.0 && root.counts()[i] != 0 {
            return Err(invalid(
                "finite root preparation populated an undefined zero branch",
            ));
        }
        let (operator_norm, difference) = if i == 0 {
            (branch.ideal_norm, branch.l1_error)
        } else {
            (
                (2.0 * branch.ideal_norm * branch.ideal_norm - 1.0).max(1.0),
                2.0 * branch.l1_error * (branch.ideal_norm + branch.encoded_norm),
            )
        };
        branches.push(BranchError {
            original_weight: weights[i],
            encoded_weight,
            l1_error: branch.l1_error,
            ideal_norm: branch.ideal_norm,
            encoded_norm: branch.encoded_norm,
            root_bound: (encoded_weight - weights[i]).abs() * operator_norm,
            conditional_bound: encoded_weight * difference,
        });
        let contribution = branches[i].root_bound + branches[i].conditional_bound;
        if !contribution.is_finite() {
            return Err(invalid("nested coefficient error overflow"));
        }
        ctx.progress(
            None,
            Some(contribution),
            Some((i + 1) as f64 / weights.len() as f64),
        );
        ctx.check_cancelled()?;
    }
    let root_bound = reduce::sum(&branches.iter().map(|b| b.root_bound).collect::<Vec<_>>());
    let conditional_bound = reduce::sum(
        &branches
            .iter()
            .map(|b| b.conditional_bound)
            .collect::<Vec<_>>(),
    );
    let bound = root_bound + conditional_bound;
    if !bound.is_finite() {
        return Err(invalid("nested coefficient error overflow"));
    }
    ctx.check_cancelled()?;
    Ok(Analysis {
        root,
        branches,
        lambda: Energy::hartree(lambda),
        root_bound: Energy::hartree(root_bound),
        conditional_bound: Energy::hartree(conditional_bound),
        bound: Energy::hartree(bound),
        _storage: storage,
    })
}

fn normalization(ctx: &Ctx, corrected: &Matrix<f64>, weights: &[f64]) -> Result<f64> {
    // Match the legacy cost's row-major one-body and factor-order two-body
    // reductions exactly, while keeping cancellation live during the traversal.
    let n = corrected.rows();
    let one = reduce::try_sum_in_order(
        0.0,
        (0..n)
            .flat_map(|p| (0..n).map(move |q| (p, q)))
            .map(|(p, q)| {
                ctx.check_cancelled()?;
                Ok::<_, QError>(corrected.get(p, q).abs())
            }),
    )?;
    let two = reduce::try_sum_in_order(
        0.0,
        weights[1..].iter().map(|&w| {
            ctx.check_cancelled()?;
            Ok::<_, QError>(w)
        }),
    )?;
    Ok(one + two)
}

fn norm(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<f64> {
    let sum = reduce::try_sum_in_order(
        0.0,
        matrix.as_slice().iter().map(|v| {
            ctx.check_cancelled()?;
            Ok::<_, QError>(v.abs())
        }),
    )?;
    if !sum.is_finite() {
        return Err(invalid("matrix entrywise norm overflow"));
    }
    Ok(sum)
}

fn validate(ctx: &Ctx, matrix: &Matrix<f64>, n: usize, bits: u32) -> Result<()> {
    ctx.check_cancelled()?;
    if !(1..=64).contains(&bits)
        || n == 0
        || matrix.rows() != n
        || matrix.cols() != n
        || !matrix.all_finite()
        || !matrix.is_symmetric(1e-9)
    {
        return Err(invalid(
            "matching nonempty finite symmetric matrices and 1..=64 coefficient bits are required",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.sf_precision".into(),
        message: message.into(),
    }
}
