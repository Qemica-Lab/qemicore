//! Explicit fixed-density AO perturbations for a complete supplied model.
use super::{ChannelTerms, assemble_channels, digest, unrestricted};
pub use super::{OUTPUT_BYTES, WORKSPACE_BYTES};
use crate::relativistic::ecp::LocalDirectionalTerms;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Supplied-model values and explicit nuclear tangents, with retained ownership.
/// One Fock channel uses total RHF density; two use unit-occupation spin densities.
/// Output memory stays charged until drop. Inputs are not retained or certified.
#[derive(Debug)]
pub struct Terms<'a, const SPINS: usize> {
    /// AO overlap.
    pub overlap: Matrix<f64>,
    /// AO overlap tangent, per Bohr along the supplied direction.
    pub overlap_derivative: Matrix<f64>,
    /// Complete model core, T + V_model, not an all-electron core.
    pub core: Matrix<f64>,
    /// Explicit core tangent including basis and model-centre motion.
    pub core_derivative: Matrix<f64>,
    /// Integral-only model Focks; excludes XC and any core-density correction.
    pub fock: [Matrix<f64>; SPINS],
    /// Explicit Fock tangents at fixed densities, excluding G(P').
    pub fock_derivative: [Matrix<f64>; SPINS],
    /// Complete supplied ion interaction and tangent, Ha and Ha/Bohr.
    pub nuclear: Dual,
    /// Fixed same-spin exact-exchange fraction (one for the RHF/UHF APIs).
    pub exact_exchange: f64,
    _memory: Reservation<'a>,
}

/// Assemble model RHF overlap/core/Fock values and explicit nuclear tangents.
///
/// Uses total density P and F=T+V_model+J(P)-K(P)/2. Complete supplied attraction
/// and ion values/tangents replace all-electron terms once, without subtraction.
/// Basis centres follow atoms with fixed exponents/contractions. Kernels are
/// native, unscreened and streamed without a derivative four-index tensor.
/// Densities stay fixed and need not be stationary/idempotent. The caller must
/// certify matching geometry, basis, direction, model and accepted quadrature
/// mesh; core/occupation metadata do not certify weights. This is an explicit
/// perturbation, not an SCF/response solve or a relaxed Hessian.
///
/// # Errors
/// Inherits the 32-atom/shell/AO s/p/d, 12-primitive AD domain. Supplied matrices
/// and densities must be finite symmetric nbf by nbf; ion channels finite;
/// direction components finite in `[-1,1]`, one triple per atom. Refuses numeric
/// failures, cancellation and insufficient memory. Retains [`OUTPUT_BYTES`]
/// plus temporary [`WORKSPACE_BYTES`] scratch, excluding caller-owned inputs.
pub fn assemble_rhf<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
) -> Result<Terms<'a, 1>> {
    let raw = assemble_channels(
        ctx,
        mol,
        basis,
        &[density],
        direction,
        Some(model),
        |g, eri, size, offset| digest(&mut g[0], density, eri, size, offset),
    )?;
    Ok(pack(raw, 1.))
}

/// Assemble model UHF explicit perturbations with separate unit-occupation spins.
/// Uses F_s=T+V_model+J(Pa+Pb)-K(P_s); no orbital or density response is included.
///
/// # Errors
/// As [`assemble_rhf`], validating both spin densities independently.
pub fn assemble_uhf<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
) -> Result<Terms<'a, 2>> {
    assemble_hybrid(ctx, mol, basis, densities, direction, model, 1.)
}

/// Assemble model hybrid J/K explicit perturbations, excluding XC.
///
/// Uses F_s=T+V_model+J(Pa+Pb)-a_x K(P_s). Full exchange preserves UHF
/// arithmetic; zero skips unused exchange products. Add the actual functional's
/// potential/explicit basis-grid derivative and density-response contribution
/// before interpreting these as complete KS Focks or their relaxed derivatives.
/// Neither a functional, reconstructed core density nor stationarity is inferred.
///
/// # Errors
/// As [`assemble_uhf`], with fixed finite `exact_exchange` in `[0,1]`.
pub fn assemble_hybrid<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
    exact_exchange: f64,
) -> Result<Terms<'a, 2>> {
    ctx.check_cancelled()?;
    if !(0.0..=1.0).contains(&exact_exchange) {
        return Err(super::invalid(
            "model exact exchange must be finite in [0,1]",
        ));
    }
    let raw = assemble_channels(
        ctx,
        mol,
        basis,
        &densities,
        direction,
        Some(model),
        |g, eri, size, offset| {
            unrestricted::digest(g, densities, eri, size, offset, exact_exchange);
        },
    )?;
    Ok(pack(raw, exact_exchange))
}

fn pack<const N: usize>(raw: ChannelTerms<'_, N>, exact_exchange: f64) -> Terms<'_, N> {
    Terms {
        overlap: raw.overlap,
        overlap_derivative: raw.overlap_derivative,
        core: raw.core,
        core_derivative: raw.core_derivative,
        fock: raw.fock,
        fock_derivative: raw.fock_derivative,
        nuclear: raw.nuclear,
        exact_exchange,
        _memory: raw.memory,
    }
}

pub(super) fn validate(basis: &BasisSet, model: &LocalDirectionalTerms) -> Result<()> {
    for m in [&model.hamiltonian.attraction, &model.attraction_derivative] {
        super::super::validate_weights(basis, m, m)?;
    }
    if !model.hamiltonian.nuclear_repulsion.is_finite()
        || !model.nuclear_repulsion_derivative.is_finite()
    {
        return Err(super::invalid("model ion value and tangent must be finite"));
    }
    Ok(())
}
