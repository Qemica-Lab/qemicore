//! Enclose the actual integer-count SF operator, including its restored scalar.
use super::finite::{Branch, ratio, stage};
use super::{Active, Ctx, I, MAX_FACTORS, Matrix, Result, endpoints, finite, invalid};
use crate::encoding::sf_precision;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

/// Exact finite-table, fixed-normalization, fixed-restoration convention.
pub const METHOD: &str = "finite-table-sf-operator-enclosure/1";

/// Immutable full-Fock operator-norm evidence; not an authenticated job record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evidence {
    orbitals: usize,
    factors: usize,
    encoded_factors: usize,
    bits: u32,
    lambda: f64,
    scalar: f64,
    one_body: f64,
    two_body: f64,
    total: f64,
}
impl Evidence {
    /// Spatial-orbital count.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Reference pair-factor count, including zero factors and their root labels.
    pub fn factors(&self) -> usize {
        self.factors
    }
    /// Actual retained prefix count; omitted factors remain in the reference.
    pub fn encoded_factors(&self) -> usize {
        self.encoded_factors
    }
    /// Actual keep-register width for root and conditional tables.
    pub fn coefficient_bits(&self) -> u32 {
        self.bits
    }
    /// Native point normalization used by the finite amplified operator.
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
    /// Outward total; bounds every eigenvalue shift in each common particle sector.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.total
    }
    /// Symmetric finite-operator Numeric Bound, not an additional coefficient term.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(TermKind::Numeric, self.total, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: exact supplied normal-ordered factor Hamiltonian versus actual integer-count nested SF tables, native point lambda and supplied restored scalar. Includes coefficient preparation, normal-ordering and scalar discrepancies together; do not also add those separate terms. Ideal uniform/spin/swap/SELECT/reflection operations only; synthesis, QPE, prior source/active errors, physical accuracy and job authentication excluded."
        ));
        term
    }
}

/// Complete scratch including all conditional endpoints and native table preparation.
/// Borrowed reference matrices are additional; no four-index or Fock matrix is held.
/// # Errors
/// Refuses dimensions outside 1..=8 or more than 1024 pair factors.
pub fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    if !(1..=8).contains(&n) || factors > MAX_FACTORS {
        return Err(invalid(
            "SF enclosure requires 1..8 orbitals and at most 1024 factors",
        ));
    }
    Ok(4 * sf_precision::workspace_bytes(n, factors)?
        + (factors as u64 + 1) * (16 * (n as u64).pow(2) + 256)
        + (1 << 16))
}

/// Enclose the actual native finite SF operator against a supplied factor model.
///
/// `reference` defines h, exact pair-factor products and an electronic scalar.
/// `corrected` is the actual supplied T-prime used to prepare SF, not a value
/// recomputed or repaired here. `restored_scalar` is the actual scalar added to
/// the amplified operator, interpreted as an exact binary64 real. Include common
/// constants consistently on both sides; no ideal recentering is substituted.
/// Native alias counts define exact rational probabilities even above 53 bits.
///
/// Expands lambda[q0 C(B0)+sum_l ql(2 C(Bl)^2-I)]+restored_scalar I,
/// C(B)=sum_(pq,spin) Bpq a†p aq-tr(B)I. The resulting discrepancy is bounded by
/// |delta scalar|+2 sum|delta h|+2 sum|delta g|, valid on the full Fock space and
/// all common fixed sectors. This includes finite coefficient, normal-ordering
/// and scalar errors together, not DF, uniform preparation or circuit synthesis.
/// Earlier AO/active errors and physical accuracy are additional. The workflow
/// binds enclosed factor jobs separately; this API alone authenticates no source.
/// # Errors
/// Refuses malformed/nonfinite/not-exactly-symmetric inputs, widths outside
/// 1..=64, zero/nonfinite native normalization, arithmetic overflow, memory or
/// cancellation. No tolerance repair, fallback or partial evidence is returned.
pub fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    restored_scalar: f64,
    bits: u32,
) -> Result<Evidence> {
    run_with_common_scalar(ctx, reference, corrected, restored_scalar, 0., bits)
}

/// Enclose SF restoration against separately supplied electronic/common scalars.
///
/// The reference scalar is the **exact real sum** of `reference.scalar_ha` and
/// `common_scalar`; neither their rounded sum nor a rounded removal of the
/// common constant from `restored_total` is substituted. The actual operator
/// adds the exact binary64 value `restored_total`. For a molecular job, callers
/// can supply core energy as the reference scalar, nuclear repulsion as the
/// common scalar, and the actual reported total energy offset as restoration.
///
/// Subtracts the common constant with outward arithmetic before the centering
/// terms. Thus identical large constants cancel without losing small electronic
/// terms. Zero common scalar reproduces [`run`] bit-for-bit. Matrix/table scope,
/// memory quote and cancellation stages are otherwise identical to [`run`].
/// This supplied-input API does not authenticate public job provenance.
/// # Errors
/// The same refusals as [`run`], plus nonfinite common constants or overflow in
/// their enclosed subtraction. No rounded common-constant cancellation assumed.
pub fn run_with_common_scalar(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    restored_total: f64,
    common_scalar: f64,
    bits: u32,
) -> Result<Evidence> {
    run_prefix(
        ctx,
        reference,
        corrected,
        reference.factors.len(),
        restored_total,
        common_scalar,
        bits,
    )
}

/// Enclose a retained ordered prefix against the **entire** supplied reference.
///
/// T-prime is held fixed. Native tables contain only the first `rank` factors,
/// including any zero factors within that prefix. Omitted reference factors
/// have exact zero operator branches, not root-table labels. Scalar restoration
/// is the actual supplied binary64 total, with separate common/reference scalars
/// as in [`run_with_common_scalar`]. The total already includes truncation,
/// normal ordering and coefficient errors; do not add them again.
/// Full rank reproduces [`run_with_common_scalar`] bit-for-bit.
/// # Errors
/// Same as [`run_with_common_scalar`], plus a rank exceeding the reference count.
/// Zero retained factors are allowed when the one-body normalization is positive.
pub fn run_prefix(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    rank: usize,
    restored_total: f64,
    common_scalar: f64,
    bits: u32,
) -> Result<Evidence> {
    stage(ctx, "sf_enclosure_validate")?;
    let encoded = reference
        .factors
        .get(..rank)
        .ok_or_else(|| invalid("SF prefix exceeds reference factor count"))?;
    let n = reference.one_body.rows();
    let work = ctx.reserve_memory(workspace_bytes(n, reference.factors.len())?)?;
    super::super::super::super::enclosure::check_environment()?;
    endpoints::validate(&work, reference.one_body, reference.factors, n)?;
    endpoints::validate(&work, corrected, &[], n)?;
    if !reference.scalar_ha.is_finite() || !restored_total.is_finite() || !common_scalar.is_finite()
    {
        return Err(invalid("SF enclosure requires finite scalar inputs"));
    }
    let restoration = I::point(restored_total).minus(I::point(common_scalar))?;
    stage(&work, "sf_enclosure_tables")?;
    let analysis = sf_precision::analyze(&work, corrected, encoded, bits)?;
    let mut branches = Vec::with_capacity(reference.factors.len() + 1);
    for (i, matrix) in std::iter::once(corrected).chain(encoded).enumerate() {
        stage(&work, "sf_enclosure_conditionals")?;
        let prepared = sf_precision::prepare_branch(&work, matrix, bits)?;
        let weight = I::point(analysis.lambda.as_hartree()).times(ratio(
            analysis.root.counts()[i],
            analysis.root.denominator(),
        )?)?;
        let mut entries = vec![I::ZERO; n * n];
        if let Some(table) = &prepared.table {
            let mut index = 0;
            for q in 0..n {
                for p in 0..=q {
                    let value = ratio(table.counts()[index], table.denominator())?
                        .times(I::point(matrix.get(p, q).signum()))?
                        .times(I::point(if p == q { 1. } else { 0.5 }))?;
                    entries[p * n + q] = value;
                    entries[q * n + p] = value;
                    index += 1;
                }
            }
        } else if analysis.root.counts()[i] != 0 {
            return Err(invalid("SF root populates an undefined zero conditional"));
        }
        let mut trace = I::ZERO;
        for p in 0..n {
            trace = trace.plus(entries[p * n + p])?;
        }
        branches.push(Branch {
            entries,
            weight,
            trace,
        });
    }
    for _ in rank..reference.factors.len() {
        stage(&work, "sf_enclosure_omitted")?;
        branches.push(Branch {
            entries: vec![I::ZERO; n * n],
            weight: I::ZERO,
            trace: I::ZERO,
        });
    }
    let parts = finite::compare(
        &work,
        reference,
        &branches,
        restoration,
        ["sf_enclosure_one_body", "sf_enclosure_two_body"],
    )?;
    stage(&work, "sf_enclosure_publish")?;
    Ok(Evidence {
        orbitals: n,
        factors: reference.factors.len(),
        encoded_factors: rank,
        bits,
        lambda: analysis.lambda.as_hartree(),
        scalar: parts.scalar,
        one_body: parts.one_body,
        two_body: parts.two_body,
        total: parts.total,
    })
}

#[cfg(test)]
mod tests {
    use super::super::finite::{integer, ratio};

    #[test]
    fn exact_integer_chunks_cover_unrepresentable_wide_inputs() {
        let power = 2_f64.powi(64);
        let e = integer((1_u128 << 64) + 1).unwrap();
        assert!(e.lo <= power && e.hi >= power.next_up());
        let power = 2_f64.powi(128);
        let e = integer(u128::MAX).unwrap();
        assert!(e.lo <= power.next_down() && e.hi >= power);
        for n in [0_u128, 1, 3, u128::from(u32::MAX)] {
            let e = integer(n).unwrap();
            assert!(e.lo <= n as f64 && e.hi >= n as f64);
        }
    }

    #[test]
    fn non_dyadic_and_wide_probabilities_keep_both_exact_sides() {
        let lower = 1_f64 / 3.; // The nearest binary64 value is below exact 1/3.
        for numerator in [1_u128 << 64, (1_u128 << 64) + 1] {
            let e = ratio(numerator, 3_u128 << 64).unwrap();
            assert!(e.lo <= lower && e.hi >= lower.next_up());
        }
        let zero = ratio(0, u128::MAX).unwrap();
        assert_eq!([zero.lo.to_bits(), zero.hi.to_bits()], [0, 0]);
        assert!(ratio(1, 0).is_err());
        assert!(ratio(2, 1).is_err());
    }
}
