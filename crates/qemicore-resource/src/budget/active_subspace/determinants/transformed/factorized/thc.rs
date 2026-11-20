//! Exact triangular aliases and integer-orbital THC versus original pair factors.
use super::{Active, Ctx, I, MAX_FACTORS, Matrix, Result, endpoints, finite, invalid, orbital};
use crate::encoding::{PrecisionSettings, givens, thc::precision};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

pub mod allocation;
mod comparison;
pub mod preparation;

/// Native symmetrized-pair, exact-count and integer-turn comparison convention.
pub const METHOD: &str = "finite-table-angle-thc-operator-enclosure/1";
/// Explicit work limit, including transported leaves with zero coefficients.
pub const MAX_LEAVES: usize = 64;

/// Actual native coefficient/orbital controls and the associated cost input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Triangular alias keep width, 1..64.
    pub coefficient_bits: u32,
    /// Independently prepared orbital-angle width, 3..64.
    pub rotation_bits: u32,
    /// Positive finite precision passed to the existing native cost generator.
    /// This does not add a QPE error certificate to the operator comparison.
    pub qpe_precision_ha: f64,
}
impl Settings {
    fn precision(self) -> PrecisionSettings {
        PrecisionSettings {
            coefficient_bits: self.coefficient_bits,
            rotation_bits: self.rotation_bits,
        }
    }
}

/// Immutable comparison of the original source with the finite THC operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    orbitals: usize,
    factors: usize,
    leaves: usize,
    settings: Settings,
    lambda: f64,
    parts: comparison::Parts,
}
impl Evidence {
    /// Spatial dimension in the common canonical-fermion basis.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Original reference pair-factor count, not the THC leaf count.
    pub fn reference_factors(&self) -> usize {
        self.factors
    }
    /// Retained leaves, including transported zero columns.
    pub fn leaves(&self) -> usize {
        self.leaves
    }
    /// Native preparation controls and cost-generation input.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Fixed native point lambda, interpreted as an exact binary64 real.
    pub fn lambda_ha(&self) -> f64 {
        self.lambda
    }
    /// Absolute scalar discrepancy upper bound.
    pub fn scalar_upper_ha(&self) -> f64 {
        self.parts.scalar
    }
    /// Twice the one-body coefficient discrepancy one-norm upper bound.
    pub fn one_body_upper_ha(&self) -> f64 {
        self.parts.one_body
    }
    /// Twice the chemists' ERI discrepancy one-norm upper bound.
    pub fn two_body_upper_ha(&self) -> f64 {
        self.parts.two_body
    }
    /// Outward full-Fock norm bound, also valid in every common fixed sector.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.parts.total
    }
    /// One combined Numeric Bound, not an additional overlapping THC fit term.
    pub fn term(&self) -> ErrorTerm {
        let mut term =
            ErrorTerm::symmetric(TermKind::Numeric, self.parts.total, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: original exact supplied h/factor-product Hamiltonian versus native triangular THC aliases, exact integer probabilities, independent exact-unit integer-turn projectors, point lambda and actual supplied restoration. Includes fitting, numerical control generation, coefficients, orbital angles, normal ordering and restoration together; do not also add their legacy terms. Ideal uniform/spin/pair-order/SELECT operations only; synthesis, QPE, earlier AO/active errors, physical accuracy and job authentication excluded."
        ));
        term
    }
}

/// Complete peak beyond borrowed reference and retained fit/view storage.
/// No four-index tensor or Fock matrix is constructed by this implementation.
/// # Errors
/// Refuses n outside 2..8, rank outside n..64 or more than 1024 reference factors.
pub fn workspace_bytes(n: usize, rank: usize, reference_factors: usize) -> Result<u64> {
    if !(2..=8).contains(&n) || !(n..=MAX_LEAVES).contains(&rank) || reference_factors > MAX_FACTORS
    {
        return Err(invalid(
            "THC enclosure requires 2..8 orbitals, n..64 leaves and at most 1024 reference factors",
        ));
    }
    Ok(4 * precision::workspace_bytes(n, rank)?
        + 64 * (n as u64 + rank as u64) * (n as u64).pow(2)
        + orbital::workspace_bytes(n)?
        + (1 << 16))
}

/// Compare an actual native retained fit's finite operator to original h/factors.
///
/// Reproduce native triangular aliases and integer orbital controls at fixed
/// point normalization. Compare the operator
/// `sum_i t_i A_i + sum_mu<=nu c_mu,nu {A_mu,A_nu}/2 + restored_total I`,
/// where A is exact centered spin-summed occupation of an
/// independently prepared orbital. No mutual orthogonality or commutation is
/// assumed. The original source, not a rounded THC reconstruction, is compared.
/// Subtract the separately supplied common scalar outward before centering.
/// One bound includes fitting and all these representation errors; uniform
/// preparation, synthesis, QPE, earlier inputs and physical accuracy are separate.
/// This supplied-input API changes no public job and authenticates no provenance.
/// # Errors
/// Refuses shapes/exact asymmetry, invalid controls, nonfinite or overflowing
/// arithmetic, native fit-analysis/cost refusals, memory exhaustion or cancellation.
pub fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    factors: &crate::thc::Factorization<'_>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
) -> Result<Evidence> {
    compute(
        ctx,
        reference,
        factors.leaves(),
        restored_total,
        common_scalar,
        settings,
        |work| {
            precision::analyze(
                work,
                reference.one_body,
                factors,
                settings.qpe_precision_ha,
                settings.precision(),
            )
        },
    )
}

/// The same exact operator comparison for a retained transported THC view.
/// Zero columns retain their native dummy preparation and zero alias weights.
/// Physical orthonormality of the caller's target basis is not inferred.
/// # Errors
/// The same domain, arithmetic, native-generator and resource refusals as [`run`].
pub fn run_transformed(
    ctx: &Ctx,
    reference: Active<'_>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
) -> Result<Evidence> {
    compute(
        ctx,
        reference,
        factors.leaves(),
        restored_total,
        common_scalar,
        settings,
        |work| {
            precision::analyze_transformed(
                work,
                reference.one_body,
                factors,
                settings.qpe_precision_ha,
                settings.precision(),
            )
        },
    )
}

fn compute(
    ctx: &Ctx,
    reference: Active<'_>,
    leaves: &Matrix<f64>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
    analyze: impl for<'w> FnOnce(&'w Ctx) -> Result<precision::Analysis<'w>>,
) -> Result<Evidence> {
    finite::stage(ctx, "thc_enclosure_validate")?;
    let n = reference.one_body.rows();
    let rank = leaves.cols();
    let work = ctx.reserve_memory(workspace_bytes(n, rank, reference.factors.len())?)?;
    super::super::super::super::enclosure::check_environment()?;
    endpoints::validate(&work, reference.one_body, reference.factors, n)?;
    settings.precision().validate()?;
    givens::validate_bits(settings.rotation_bits)?;
    if leaves.rows() != n
        || !leaves.all_finite()
        || [reference.scalar_ha, restored_total, common_scalar]
            .iter()
            .any(|v| !v.is_finite())
        || !settings.qpe_precision_ha.is_finite()
        || settings.qpe_precision_ha <= 0.
    {
        return Err(invalid(
            "THC enclosure requires matching finite inputs and positive cost precision",
        ));
    }
    let restoration = I::point(restored_total).minus(I::point(common_scalar))?;
    finite::stage(&work, "thc_enclosure_tables")?;
    let analysis = analyze(&work)?;
    let one_body = projectors(&work, &analysis.one_body_orbitals, settings.rotation_bits)?;
    let leaves = projectors(&work, &analysis.leaf_orbitals, settings.rotation_bits)?;
    let lambda = analysis.lambda.total();
    let mut weights = Vec::with_capacity(analysis.branches.len());
    for (branch, &count) in analysis.branches.iter().zip(&analysis.counts) {
        finite::stage(&work, "thc_enclosure_probabilities")?;
        weights.push(
            I::point(lambda)
                .times(finite::ratio(count, analysis.denominator)?)?
                .times(I::point(branch.ideal.signum()))?,
        );
    }
    let parts = comparison::run(&work, reference, &one_body, &leaves, &weights, restoration)?;
    finite::stage(&work, "thc_enclosure_publish")?;
    Ok(Evidence {
        orbitals: n,
        factors: reference.factors.len(),
        leaves: rank,
        settings,
        lambda,
        parts,
    })
}

fn projectors(ctx: &Ctx, vectors: &Matrix<f64>, bits: u32) -> Result<Vec<Vec<I>>> {
    let mut out = Vec::with_capacity(vectors.cols());
    for column in 0..vectors.cols() {
        finite::stage(ctx, "thc_enclosure_orbitals")?;
        let control = givens::prepare(ctx, vectors.column(column), bits)?;
        let numerators: Vec<_> = control.rotations().iter().map(|r| r.numerator).collect();
        let prepared = orbital::run(ctx, &numerators, bits)?;
        out.push(
            prepared
                .projector()
                .iter()
                .map(|&[lo, hi]| I { lo, hi })
                .collect(),
        );
    }
    Ok(out)
}
