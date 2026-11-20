//! What a particle-number symmetry shift did to a resource estimate
//! (`task.symmetry_shift`).

use serde::{Deserialize, Serialize};

/// The particle-number shift of a resource estimate
/// (`ResourceInfo::symmetry_shift`): what was subtracted from the Hamiltonian
/// before it was costed, and the one-norms before and after.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SymmetryShiftInfo {
    /// `"particle_number"`: the operator subtracted vanishes on the sector
    /// of `electrons` electrons.
    pub kind: String,
    /// Electrons of the space the Hamiltonian spans: the active space's, or
    /// the molecule's.
    pub electrons: usize,
    /// The coefficient norm the shift of the integrals minimises:
    /// `"monomial"`, the norm `lambda` of the estimate is.
    pub norm: String,
    /// `a₁` of `H − a₁N̂ − a₂N̂²`, in Hartree.
    pub linear_ha: f64,
    /// `a₂`, in Hartree.
    pub quadratic_ha: f64,
    /// `a₁N + a₂N²`, in Hartree: add it to an eigenvalue of the shifted
    /// Hamiltonian in the sector to recover the unshifted one.
    pub energy_offset_ha: f64,
    /// The one-norm of the integrals as supplied, in Hartree.
    pub lambda_before: f64,
    /// The one-norm of the shifted integrals, in Hartree: the `lambda` the
    /// estimate was made with. Never above `lambda_before`.
    pub lambda_after: f64,
    /// The shift of each factorized encoding row, in the rows' order. Empty
    /// on a job without a factorization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encodings: Vec<SymmetryShiftEncoding>,
    /// What the shift is, what it does not cover, and where it is from.
    pub statement: String,
}

/// The factor shift one encoding row was costed under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SymmetryShiftEncoding {
    /// The row's encoding, as the row names it.
    pub encoding: String,
    /// The untruncated one-norm of the row's encoding before the shift, in
    /// Hartree.
    pub lambda_before: f64,
    /// The same norm after it; never above `lambda_before`. The row's own
    /// `lambda` is that of the truncated factors it costs.
    pub lambda_after: f64,
    /// Factors moved by a multiple of the identity.
    pub factors_shifted: usize,
    /// `μ`, the identity removed from the one-body operator, in Hartree.
    pub one_body_shift_ha: f64,
    /// `κ`, in Hartree: folded into the constant the row's `energy_offset`
    /// restores.
    pub energy_offset_ha: f64,
    /// Passes of the coordinate descent over the factors.
    pub sweeps: usize,
    /// Whether the last pass moved the objective by less than the tolerance:
    /// the descent stopped, not a certificate of the minimum.
    pub converged: bool,
}
