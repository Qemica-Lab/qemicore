//! Actual finite DF tables and exact integer-angle projectors versus source factors.
use super::finite::{Branch, ratio, stage};
use super::{Active, Ctx, I, MAX_FACTORS, Matrix, Result, endpoints, finite, invalid, orbital};
use crate::encoding::{DoubleFactorized, DoubleFactors, df_precision, givens};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_tensor::linalg::eigh;

pub mod allocation;

/// Exact-count/independent-integer-orbital DF operator comparison convention.
pub const METHOD: &str = "finite-table-angle-df-operator-enclosure/1";

/// Explicit native preparation controls, not cost-only rotation metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Root and conditional keep width, 1..64.
    pub coefficient_bits: u32,
    /// Exact signed dyadic-turn width, 3..64.
    pub rotation_bits: u32,
    /// Native C41 truncation threshold, finite and nonnegative.
    pub threshold: f64,
}

/// Immutable full-Fock norm evidence; authenticates no molecular job by itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    orbitals: usize,
    factors: usize,
    retained_factors: usize,
    eigenvectors: usize,
    settings: Settings,
    lambda: f64,
    scalar: f64,
    one_body: f64,
    two_body: f64,
    total: f64,
}

impl Evidence {
    /// Common spatial dimension.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Original reference factor count, including discarded and zero factors.
    pub fn factors(&self) -> usize {
        self.factors
    }
    /// Nonempty retained factor count, excluding the one-body branch.
    pub fn retained_factors(&self) -> usize {
        self.retained_factors
    }
    /// Retained factor orbital columns, excluding the one-body branch.
    pub fn eigenvectors(&self) -> usize {
        self.eigenvectors
    }
    /// Actual preparation widths and truncation threshold.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Actual native binary64 normalization, interpreted as an exact real.
    pub fn lambda_ha(&self) -> f64 {
        self.lambda
    }
    /// Absolute scalar discrepancy upper bound, including amplification identity.
    pub fn scalar_upper_ha(&self) -> f64 {
        self.scalar
    }
    /// Twice the one-body coefficient discrepancy one-norm upper bound.
    pub fn one_body_upper_ha(&self) -> f64 {
        self.one_body
    }
    /// Twice the chemists' ERI discrepancy one-norm upper bound.
    pub fn two_body_upper_ha(&self) -> f64 {
        self.two_body
    }
    /// Outward full-Fock bound and bound on each common fixed-sector eigenvalue shift.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.total
    }
    /// Combined representation Numeric Bound, not additional overlapping DF terms.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(TermKind::Numeric, self.total, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: exact supplied h/factor-product Hamiltonian versus native truncated DF, exact integer alias probabilities, independently prepared integer-turn orbital projectors, point lambda and supplied scalar restoration. Includes DF truncation, numerical eigensystem/control generation, coefficients, angles, normal ordering and restoration together; do not also add their separate legacy terms. Ideal uniform/spin/SELECT/reflection operations only; circuit synthesis, QPE, earlier AO/active errors, physical accuracy and job authentication excluded."
        ));
        term
    }
}

/// Complete peak: native eigensystems/tables, retained branches and one orbital.
/// Borrowed inputs are additional; no four-index tensor or Fock matrix is built.
/// # Errors
/// Refuses dimensions outside 1..8 or more than 1024 original factors.
pub fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    if !(1..=8).contains(&n) || factors > MAX_FACTORS {
        return Err(invalid(
            "DF enclosure requires 1..8 orbitals and at most 1024 factors",
        ));
    }
    Ok(4 * df_precision::workspace_bytes(n, factors)?
        + (factors as u64 + 1) * (64 * (n as u64).pow(2) + 512)
        + orbital::workspace_bytes(n)?
        + (1 << 16))
}

/// Enclose the actual finite DF operator against original supplied h/factors.
///
/// Reproduce native C41 retained eigenpairs, nested alias tables and adjacent-
/// plane integer-turn controls. Numerical eigensystems define the actual
/// controls, not an assumed exact decomposition. Compare the expansion of
/// lambda[q0 C(B0)+sum_l ql(2 C(Bl)^2-I)]+restored_total I directly with
/// the original reference, where C(B)=D(B)-tr(B)I and B is the signed rational
/// sum of independent exact-unit prepared orbital projectors. Their trace is
/// the signed coefficient sum; mutual orthogonality is unnecessary.
///
/// The reference scalar is the exact sum of `reference.scalar_ha` and
/// `common_scalar`. Subtract the latter outward from the actual restoration
/// before centering, preserving small discrepancies beside large constants.
/// Supplied T-prime is not recomputed or repaired. Truncation, coefficients,
/// angles, numerical control generation, normal ordering and scalar errors
/// enter one bound; do not add corresponding legacy terms again. Public DF
/// jobs and cost-only angle controls are unchanged by this supplied-input API.
/// # Errors
/// Refuses bad shapes/exact asymmetry/nonfinite values, invalid controls,
/// nonpositive normalization, overflow, insufficient memory or cancellation.
pub fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
) -> Result<Evidence> {
    stage(ctx, "df_enclosure_validate")?;
    let n = reference.one_body.rows();
    let work = ctx.reserve_memory(workspace_bytes(n, reference.factors.len())?)?;
    super::super::super::super::enclosure::check_environment()?;
    endpoints::validate(&work, reference.one_body, reference.factors, n)?;
    endpoints::validate(&work, corrected, &[], n)?;
    validate(
        settings,
        [reference.scalar_ha, restored_total, common_scalar],
    )?;
    let restoration = I::point(restored_total).minus(I::point(common_scalar))?;
    stage(&work, "df_enclosure_eigensystems")?;
    let factors = if reference.factors.is_empty() {
        None
    } else {
        Some(DoubleFactorized::from_vectors(
            &work,
            reference.factors,
            settings.threshold,
        )?)
    };
    let empty = DoubleFactors {
        rank: 0,
        eigenvectors: 0,
        eigenvalues: vec![],
        threshold: settings.threshold,
    };
    let summary = factors.as_ref().map_or(&empty, DoubleFactorized::summary);
    let rotations = factors
        .as_ref()
        .map_or(&[][..], DoubleFactorized::rotations);
    stage(&work, "df_enclosure_tables")?;
    let analysis = df_precision::analyze(&work, corrected, summary, settings.coefficient_bits)?;
    let (values, vectors) = eigh(&work, corrected)?;
    let mut branches = Vec::with_capacity(reference.factors.len() + 1);
    let mut row = 0;
    for (i, (values, vectors)) in std::iter::once((&values, &vectors))
        .chain(summary.eigenvalues.iter().zip(rotations))
        .enumerate()
    {
        stage(&work, "df_enclosure_conditionals")?;
        let count = if analysis.root_labels.get(row) == Some(&i) {
            row += 1;
            analysis.root.counts()[row - 1]
        } else {
            0
        };
        let weight = I::point(analysis.lambda.as_hartree())
            .times(ratio(count, analysis.root.denominator())?)?;
        branches.push(conditional(
            &work, values, vectors, count, weight, settings,
        )?);
    }
    let parts = finite::compare(
        &work,
        reference,
        &branches,
        restoration,
        ["df_enclosure_one_body", "df_enclosure_two_body"],
    )?;
    stage(&work, "df_enclosure_publish")?;
    Ok(Evidence {
        orbitals: n,
        factors: reference.factors.len(),
        retained_factors: summary.rank,
        eigenvectors: summary.eigenvectors,
        settings,
        lambda: analysis.lambda.as_hartree(),
        scalar: parts.scalar,
        one_body: parts.one_body,
        two_body: parts.two_body,
        total: parts.total,
    })
}

fn validate(settings: Settings, scalars: [f64; 3]) -> Result<()> {
    givens::validate_bits(settings.rotation_bits)?;
    if !(1..=64).contains(&settings.coefficient_bits)
        || !settings.threshold.is_finite()
        || settings.threshold < 0.
        || scalars.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "DF enclosure requires valid coefficient width, threshold and finite scalars",
        ));
    }
    Ok(())
}

fn conditional(
    ctx: &Ctx,
    values: &[f64],
    vectors: &Matrix<f64>,
    count: u128,
    weight: I,
    settings: Settings,
) -> Result<Branch> {
    let prepared = df_precision::prepare_branch(ctx, values, settings.coefficient_bits)?;
    let n = vectors.rows();
    let mut branch = Branch {
        entries: vec![I::ZERO; n * n],
        trace: I::ZERO,
        weight,
    };
    if let Some(table) = &prepared.table {
        for (i, &value) in values.iter().enumerate() {
            ctx.check_cancelled()?;
            let coefficient =
                ratio(table.counts()[i], table.denominator())?.times(I::point(value.signum()))?;
            branch.trace = branch.trace.plus(coefficient)?;
            let column: Vec<_> = (0..n).map(|p| vectors.get(p, i)).collect();
            let control = givens::prepare(ctx, &column, settings.rotation_bits)?;
            let nums: Vec<_> = control.rotations().iter().map(|r| r.numerator).collect();
            let orbital = orbital::run(ctx, &nums, settings.rotation_bits)?;
            for (entry, &[lo, hi]) in branch.entries.iter_mut().zip(orbital.projector()) {
                *entry = entry.plus(coefficient.times(I { lo, hi })?)?;
            }
        }
    } else if count != 0 {
        return Err(invalid("DF root populates an undefined zero conditional"));
    }
    Ok(branch)
}
