//! SF/DF logical estimates with explicit finite-uniform preparation widths.
//!
//! This is a native variant of the step counts in Lee et al. Appendices B/C,
//! not the legacy OpenFermion transcription: <https://arxiv.org/pdf/2011.03494v3>.
//! SF uses exactly n(n+1)/2 pairs, rather than separately flooring N^2/8 and
//! N/4 (which loses one pair when n=N/2 is odd). Both angle widths are explicit;
//! no cost-only rotation search is used. An all-valid root uses Hadamards only.
//! The reusable phase-gradient register is enlarged to the greatest width in
//! use. DF's conditional-angle width also changes its preparation-data QROM.
//!
//! The underlying operation counts assume available phase-gradient/catalytic
//! states and ideal synthesis of the declared dyadic angles. Their initial
//! preparation, compiled routing/depth and synthesis accuracy are not costed.
//! DF retains worst-case branch-controlled preparation counts rather than
//! optimizing away branches with all-valid conditional registers. This API
//! does not certify a compiled circuit or automatically assign a QPE allowance.

use qemicore_common::{QError, Result};

use super::{Cost, DoubleFactorization, Inputs, SingleFactorization, uniform_encoding::AngleBits};

/// Versioned native variant, distinct from published-table reproduction.
pub const METHOD: &str = "native-explicit-uniform-cost/1";

/// Cost an SF walk with exactly the declared uniform-preparation widths.
///
/// Normalization and QPE precision belong to the caller. Add the separate
/// coefficient/uniform error bounds before claiming an algorithmic allowance.
/// Root powers of two can be factored into free Hadamards: this preserves the
/// success density and angle of `uniform_encoding`'s full-root description.
///
/// # Errors
/// Refuses invalid inputs, angle widths outside 3..=64, nonrepresentable register
/// counts, overflow or nonintegral/nonfinite final cost arithmetic.
pub fn single(encoding: SingleFactorization, inputs: &Inputs, angles: AngleBits) -> Result<Cost> {
    validate(inputs, encoding.rank, angles)?;
    let n = inputs.spin_orbitals / 2;
    if 2 * (usize::BITS - (n - 1).leading_zeros()) > super::uniform::MAX_INDEX_BITS {
        return Err(invalid("SF padded pair register exceeds 52 bits"));
    }
    let pairs = n
        .checked_add(1)
        .and_then(|m| n.checked_mul(m))
        .map(|m| m / 2)
        .ok_or_else(|| invalid("SF pair count overflow"))?;
    exact_count(pairs.checked_mul(encoding.rank + 1))?;
    let pass = super::single_factorization_pass(encoding.rank, inputs, 0.0, Some(angles));
    finish(
        pass,
        "single-factorization",
        inputs,
        format!(
            "{METHOD}: SF; {} spatial orbitals, {pairs} triangular pairs, rank {}; root/conditional angle bits {}/{}; exact power-of-two roots use Hadamards; phase-gradient width covers all active rotations; available catalytic states, ideal angle gates; excludes catalyst preparation, synthesis accuracy, routing/depth and physical errors",
            n, encoding.rank, angles.root, angles.conditional
        ),
    )
}

/// Cost a DF walk using explicit root and branch-conditional angle widths.
/// The DF `rotation_bits` field remains the separate orbital-rotation width.
///
/// # Errors
/// Refuses invalid inputs, widths outside 3..=64, zero or impossible retained
/// spectral counts, nonrepresentable registers, overflow or invalid final costs.
pub fn double(encoding: DoubleFactorization, inputs: &Inputs, angles: AngleBits) -> Result<Cost> {
    validate(inputs, encoding.rank, angles)?;
    if !(3..=64).contains(&encoding.rotation_bits) {
        return Err(invalid("DF orbital angle width must lie in 3..=64"));
    }
    let n = inputs.spin_orbitals / 2;
    let maximum = n
        .checked_mul(encoding.rank)
        .ok_or_else(|| invalid("DF spectrum count overflow"))?;
    if encoding.eigenvectors < encoding.rank || encoding.eigenvectors > maximum {
        return Err(invalid(
            "DF needs 1..=n retained eigenvectors per nonempty factor",
        ));
    }
    exact_count(encoding.eigenvectors.checked_add(n))?;
    exact_count(
        inputs
            .spin_orbitals
            .checked_mul(encoding.rotation_bits as usize),
    )?;
    let pass = super::double_factorization_pass(&encoding, inputs, 0.0, Some(angles));
    finish(
        pass,
        "double-factorization",
        inputs,
        format!(
            "{METHOD}: DF; {n} spatial orbitals, rank {}, {} retained eigenvectors; root/conditional/orbital angle bits {}/{}/{}; exact power-of-two roots use Hadamards; conditional width enters data QROM and phase-gradient register covers all active rotations; worst-case conditional preparation counts; available catalytic states, ideal angle gates; excludes catalyst preparation, synthesis accuracy, routing/depth and physical errors",
            encoding.rank,
            encoding.eigenvectors,
            angles.root,
            angles.conditional,
            encoding.rotation_bits
        ),
    )
}

fn validate(inputs: &Inputs, rank: usize, angles: AngleBits) -> Result<()> {
    super::check_inputs(inputs, rank, "explicit-uniform factorization")?;
    if !(3..=64).contains(&angles.root) || !(3..=64).contains(&angles.conditional) {
        return Err(invalid(
            "costed preparation angle widths must lie in 3..=64",
        ));
    }
    if inputs.coefficient_bits > 64 {
        return Err(invalid("coefficient width must lie in 1..=64"));
    }
    exact_count(rank.checked_add(1))?;
    exact_count(Some(inputs.spin_orbitals))?;
    Ok(())
}

fn finish(
    pass: super::Pass,
    encoding: &'static str,
    inputs: &Inputs,
    model: String,
) -> Result<Cost> {
    let mut cost = pass.into_cost(encoding, inputs, model)?;
    if cost.toffolis_per_step > (1 << 52) || cost.logical_qubits > (1 << 52) {
        return Err(invalid(
            "per-step and qubit counts exceed the exact-count domain",
        ));
    }
    // The legacy transcription multiplies two f64 integers. A large product
    // can lose low bits even when both input counts were exact. Keep its input
    // conversion/refusals, but form this variant's final product as an integer.
    cost.toffolis = cost
        .steps
        .checked_mul(cost.toffolis_per_step)
        .ok_or_else(|| invalid("total Toffoli count overflow"))?;
    Ok(cost)
}

fn exact_count(count: Option<usize>) -> Result<()> {
    if count.is_none_or(|n| n == 0 || n as u128 > (1_u128 << 52)) {
        return Err(invalid("register count must be positive and at most 2^52"));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.uniform_cost".into(),
        message: message.into(),
    }
}
