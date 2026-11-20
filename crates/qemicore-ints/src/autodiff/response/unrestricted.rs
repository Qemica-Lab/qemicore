//! Explicit molecular spin-resolved HF/hybrid derivatives in one traversal.

use super::assemble_channels;
pub use super::{OUTPUT_BYTES, WORKSPACE_BYTES};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, Real},
    workspace::Reservation,
};

/// Native values and nuclear-direction tangents at fixed alpha/beta AO densities.
#[derive(Debug)]
pub struct Terms<'a> {
    /// Common AO overlap.
    pub overlap: Matrix<f64>,
    /// Common overlap derivative per Bohr of the direction.
    pub overlap_derivative: Matrix<f64>,
    /// Complete core Hamiltonian (ordinary T + V or a supplied core).
    pub core: Matrix<f64>,
    /// Core derivative, including basis and nuclear motion.
    pub core_derivative: Matrix<f64>,
    /// Integral-only alpha/beta Focks, `h + J(Pa+Pb) - exact_exchange K(Ps)`.
    /// Semilocal XC is not included; these are full physical Focks only for HF.
    pub fock: [Matrix<f64>; 2],
    /// Explicit derivatives; excludes all density-response terms.
    pub fock_derivative: [Matrix<f64>; 2],
    /// Nuclear repulsion and its directional derivative (Ha and Ha/Bohr).
    pub nuclear: Dual,
    /// Fixed exact-exchange fraction used in both the values and tangents.
    pub exact_exchange: f64,
    _memory: Reservation<'a>,
}

/// Assemble explicit UHF perturbations with native dual kernels, without SCF.
///
/// Alpha/beta densities are constants with one electron per occupied orbital.
/// They need not be idempotent or positive: this is an integral contraction,
/// not a reference validator. Kernels are unscreened; exponents, contractions,
/// nuclear charges and topology are fixed. All centers follow their atoms.
/// The shared traversal retains [`OUTPUT_BYTES`] and temporarily reserves
/// [`WORKSPACE_BYTES`]; the same MiB classes cover the two additional matrices.
///
/// # Errors
/// Inherits [`super::assemble`] domain, finite/symmetry, resource and cancellation
/// checks. Both spin densities are validated. No partial result is returned.
pub fn assemble<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
) -> Result<Terms<'a>> {
    assemble_hybrid(ctx, mol, basis, densities, direction, 1.0)
}

/// Assemble explicit overlap, core and hybrid J/K nuclear derivatives.
///
/// This extends [`assemble`] with a finite, fixed exact-exchange fraction in
/// `[0, 1]`. Values and tangents use `h + J(Pa+Pb) - a_x K(Ps)`. Semilocal
/// energy/potential, their explicit basis/grid derivatives and relaxed density
/// response must be supplied separately. This is not a complete KS Fock or an
/// SCF solve. A fraction of one retains the original UHF contraction arithmetic.
///
/// The same unscreened native proof domain and retained/scratch memory classes
/// apply. The fraction is a dimensionless parameter, not differentiated here.
///
/// # Errors
/// As [`assemble`], additionally rejects nonfinite or out-of-range fractions.
pub fn assemble_hybrid<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
    exact_exchange: f64,
) -> Result<Terms<'a>> {
    ctx.check_cancelled()?;
    if !exact_exchange.is_finite() || !(0.0..=1.0).contains(&exact_exchange) {
        return Err(QError::InvalidInput {
            field: "autodiff.response.exact_exchange".into(),
            message: "a finite fixed exact-exchange fraction in [0, 1] is required".into(),
        });
    }
    let raw = assemble_channels::<2>(
        ctx,
        mol,
        basis,
        &densities,
        direction,
        None,
        |g, eri, size, offset| digest(g, densities, eri, size, offset, exact_exchange),
    )?;
    Ok(pack(raw, exact_exchange))
}

pub(super) fn pack(raw: super::ChannelTerms<'_, 2>, exact_exchange: f64) -> Terms<'_> {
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

pub(super) fn digest<R: Real>(
    g: &mut [Matrix<R>; 2],
    p: [&Matrix<f64>; 2],
    eri: &[R],
    size: [usize; 4],
    offset: [usize; 4],
    exact_exchange: f64,
) {
    for mu in 0..size[0] {
        for nu in 0..size[1] {
            for la in 0..size[2] {
                for sig in 0..size[3] {
                    let [a, b, c, d] = [
                        offset[0] + mu,
                        offset[1] + nu,
                        offset[2] + la,
                        offset[3] + sig,
                    ];
                    let value = eri[((mu * size[1] + nu) * size[2] + la) * size[3] + sig];
                    let coulomb = R::from_f64(p[0].get(c, d) + p[1].get(c, d)) * value;
                    for spin in 0..2 {
                        g[spin].set(a, b, g[spin].get(a, b) + coulomb);
                        if exact_exchange != 0.0 {
                            g[spin].set(
                                a,
                                c,
                                g[spin].get(a, c)
                                    - R::from_f64(exact_exchange * p[spin].get(b, d)) * value,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
