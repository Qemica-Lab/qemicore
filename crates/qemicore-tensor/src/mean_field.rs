//! Representation-independent two-electron density contractions.
//!
//! A provider owns the interaction and ordered basis; consumers supply density
//! matrices, not Gaussian shells or four-index arrays. With
//! `(pq|rs) = integral phi_p* phi_q v phi_r* phi_s`, the convention is
//! `J_pq = sum_rs (pq|rs) P_sr` and
//! `K_pq = sum_rs (pr|sq) P_rs`. Thus `P = occupation C C^dagger`;
//! complex coefficients must never be silently converted to real coefficients.
//! No inverse overlap is included. These are covariant Fock matrices.
//!
//! This interface does not certify a Hamiltonian, screening error, positivity,
//! physical convergence or an SCF root. Provider identity and simultaneous
//! provider/output storage remain the caller's responsibility. Returned matrices
//! follow the existing admission-only ownership policy, not retained accounting.

use crate::{basis::SampleScalar, dense::Matrix};
use qemicore_common::{Result, ctx::Ctx};

/// Validate a finite complex chemists' tensor `(pq|rs)` in row-major index order.
/// Requires pair exchange and simultaneous conjugate reversal, not separate
/// p/q or r/s interchange. Relative defects above `1e-10 * max(1, max |g|)`
/// refuse; entries are never repaired. This checks algebra, not a physical model.
/// Empty tensors are allowed for zero active orbitals.
///
/// # Errors
/// Refuses size overflow, wrong length, nonfinite values, symmetry defects or cancellation.
pub fn validate_complex_integrals(
    ctx: &Ctx,
    n: usize,
    values: &[crate::complex::Complex],
) -> Result<()> {
    use qemicore_common::QError;
    let invalid = |message: &str| QError::InvalidInput {
        field: "complex_integrals".into(),
        message: message.into(),
    };
    ctx.check_cancelled()?;
    let count = n
        .checked_pow(4)
        .ok_or_else(|| invalid("tensor size overflow"))?;
    if values.len() != count {
        return Err(invalid("complex tensor length must equal n^4"));
    }
    let mut scale = 1_f64;
    for chunk in values.chunks(256) {
        ctx.check_cancelled()?;
        for z in chunk {
            let magnitude = z.re.hypot(z.im);
            if !magnitude.is_finite() {
                return Err(invalid("finite complex tensor required"));
            }
            scale = scale.max(magnitude);
        }
    }
    let at = |p, q, r, s| values[((p * n + q) * n + r) * n + s];
    for p in 0..n {
        for q in 0..n {
            ctx.check_cancelled()?;
            for r in 0..n {
                for s in 0..n {
                    let z = at(p, q, r, s);
                    for other in [at(r, s, p, q), at(q, p, s, r).conj()] {
                        let d = z.scale(1. / scale) - other.scale(1. / scale);
                        if d.re.hypot(d.im) > 1e-10 {
                            return Err(invalid("complex chemists' symmetry defect"));
                        }
                    }
                }
            }
        }
    }
    ctx.check_cancelled()
}

/// Optional factorization of the accompanying density, in the same basis/order.
/// The caller asserts `P = scale C_occ C_occ^dagger`. This is a performance
/// hint, not an independently checked replacement for the density. Providers
/// that do not exploit it may ignore it. Signed density differences generally
/// have no such occupied-orbital factorization.
#[derive(Debug, Clone, Copy)]
pub struct Orbitals<'a, S: SampleScalar = f64> {
    /// Coefficients, functions by orbitals, in column-major order.
    pub coefficients: &'a Matrix<S>,
    /// Number of occupied columns.
    pub occupied: usize,
    /// Real occupation per column, usually two (restricted) or one (per spin).
    pub scale: f64,
}

/// The two-electron blocks of a closed-shell orbital-rotation Hessian, in the
/// molecular-orbital basis.
///
/// A rotation `κ` is a `nvir × nocc` matrix stored column-major, so its
/// element `κ_ai` sits at `ai = a + nvir · i`, and with `ov = nocc · nvir`
///
/// * `coulomb[bj · ov + ai] = (ai|bj)`,
/// * `exchange[bj · ov + ai] = (ab|ij)`.
///
/// Both are symmetric under `ai ↔ bj` to rounding. Every real and imaginary,
/// singlet and triplet Hessian of a real closed-shell determinant is the
/// Fock-block term plus a combination of these two and the index permutation
/// `(aj|ib)` of the first, so a consumer that holds them answers a
/// Hessian-vector product with `O(o²v²)` multiply-adds instead of a pass over
/// the four-index integrals.
#[derive(Debug, Clone)]
pub struct ResponseBlocks<S = f64> {
    /// Occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals.
    pub nvir: usize,
    /// `(ai|bj)`, `ov × ov`, row `bj`.
    pub coulomb: Vec<S>,
    /// `(ab|ij)`, `ov × ov`, row `bj`.
    pub exchange: Vec<S>,
}

/// Two spin-channel contractions, ordered `(J_alpha, K_alpha, J_beta, K_beta)`.
pub type SpinPair<S> = (Matrix<S>, Matrix<S>, Matrix<S>, Matrix<S>);

/// A fixed two-electron interaction in an ordered finite basis.
/// Object-safe for a specified scalar. Inputs for J/K/G must be Hermitian, but
/// need not be positive: incremental SCF passes signed density differences.
/// Implementations validate dimensions, finite inputs and supported symmetry,
/// check cancellation/resources, and overwrite rather than accumulate outputs.
/// Arithmetic order is a provider property; fused G and paired builds may
/// override the separate contractions to retain existing bitwise behavior.
pub trait TwoElectron: Sync {
    /// Density/operator scalar; imaginary and derivative channels are retained.
    type Value: SampleScalar;

    /// Explicit permission for a consumer to reuse density-difference history.
    /// False by default. True requires a fixed linear density map (up to the
    /// provider's declared screening approximation), including signed densities.
    /// The consumer must reset history when interaction or basis identity changes.
    fn supports_density_differences(&self) -> bool {
        false
    }

    /// Restricted `G(P) = J(P) - K(P)/2`, optionally fused by the provider.
    ///
    /// # Errors
    /// Propagates provider validation, arithmetic, resource and cancellation errors.
    fn build_g(&self, ctx: &Ctx, density: &Matrix<Self::Value>) -> Result<Matrix<Self::Value>>;

    /// Coulomb matrix, without constructing exchange when the provider permits.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    fn build_j(&self, ctx: &Ctx, density: &Matrix<Self::Value>) -> Result<Matrix<Self::Value>>;

    /// Coulomb and exchange matrices of one Hermitian density.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    fn build_jk(
        &self,
        ctx: &Ctx,
        density: &Matrix<Self::Value>,
    ) -> Result<(Matrix<Self::Value>, Matrix<Self::Value>)>;

    /// Paired spin build. Providers may share one interaction traversal.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<Self::Value>,
        beta: &Matrix<Self::Value>,
    ) -> Result<SpinPair<Self::Value>>;

    /// Restricted contraction with an optional occupied-orbital fast path.
    ///
    /// # Errors
    /// As [`Self::build_g`], including provider-specific orbital validation.
    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<Self::Value>,
        _orbitals: Orbitals<'_, Self::Value>,
    ) -> Result<Matrix<Self::Value>> {
        self.build_g(ctx, density)
    }

    /// J/K contraction with a caller-asserted density factorization.
    ///
    /// # Errors
    /// As [`Self::build_g_from_orbitals`].
    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<Self::Value>,
        _orbitals: Orbitals<'_, Self::Value>,
    ) -> Result<(Matrix<Self::Value>, Matrix<Self::Value>)> {
        self.build_jk(ctx, density)
    }

    /// Paired spin contraction retaining each channel's orbital hint.
    ///
    /// # Errors
    /// As [`Self::build_g_from_orbitals`].
    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<Self::Value>,
        beta: &Matrix<Self::Value>,
        _alpha_orbitals: Orbitals<'_, Self::Value>,
        _beta_orbitals: Orbitals<'_, Self::Value>,
    ) -> Result<SpinPair<Self::Value>> {
        self.build_jk_pair(ctx, alpha, beta)
    }

    /// Exchange map on an arbitrary (not necessarily Hermitian) density.
    /// Required for response/stability operators; no symmetrization is implied.
    ///
    /// # Errors
    /// Propagates provider validation, arithmetic, resource and cancellation errors.
    fn build_exchange_general(
        &self,
        ctx: &Ctx,
        density: &Matrix<Self::Value>,
    ) -> Result<Matrix<Self::Value>>;

    /// Optional specialized exchange for an anti-Hermitian response density
    /// (antisymmetric for real scalars). The default uses the general map;
    /// specialized providers may validate the stronger symmetry precondition.
    /// This hook lets a native stability path retain its exact arithmetic.
    ///
    /// # Errors
    /// As [`Self::build_exchange_general`], plus specialized symmetry refusals.
    fn build_exchange_antisymmetric(
        &self,
        ctx: &Ctx,
        density: &Matrix<Self::Value>,
    ) -> Result<Matrix<Self::Value>> {
        self.build_exchange_general(ctx, density)
    }
    /// `J(P)_pq = Σ_rs (pq|rs) P_rs` and `K(P)_pr = Σ_qs (pq|rs) P_qs` of
    /// each of several arbitrary densities — no symmetry assumed of any —
    /// from one traversal of the interaction, when the provider has a
    /// traversal to share. A matrix that is not asked for comes back zero.
    ///
    /// `None` by default, and whenever the provider declines: the consumer
    /// then calls [`Self::build_j`] on each density's Hermitian part and
    /// [`Self::build_exchange_general`] on each density, which are the same
    /// maps one density at a time. A provider that answers must return, for
    /// every density, what it would return for that density alone: the
    /// result may not depend on which densities share the call.
    ///
    /// # Errors
    /// Propagates provider validation, resource and cancellation errors.
    fn build_general_many(
        &self,
        _ctx: &Ctx,
        _densities: &[&Matrix<Self::Value>],
        _coulomb: bool,
        _exchange: bool,
    ) -> Result<Option<Vec<(Matrix<Self::Value>, Matrix<Self::Value>)>>> {
        Ok(None)
    }

    /// The molecular-orbital blocks `(ai|bj)` and `(ab|ij)` over the given
    /// occupied and virtual coefficients (functions by orbitals), when the
    /// provider can form them for no more memory than it already holds.
    ///
    /// `None` by default, and whenever the provider declines: the consumer
    /// then contracts response densities with the maps above, which is the
    /// same operator by a different summation. A provider that answers must
    /// return the exact blocks of the interaction its maps contract — a
    /// stability or response solve may take either route.
    ///
    /// # Errors
    /// Propagates provider validation, resource and cancellation errors.
    fn response_blocks(
        &self,
        _ctx: &Ctx,
        _occupied: &Matrix<Self::Value>,
        _virtual: &Matrix<Self::Value>,
    ) -> Result<Option<ResponseBlocks<Self::Value>>> {
        Ok(None)
    }
}
