//! Spin-general stationary HF contraction for a supplied differentiable core.
//! The core may be relativistic; the two-electron interaction remains the
//! ordinary native Coulomb kernel. No nonrelativistic attraction is substituted.
use super::{invalid, md, validate_basis, validate_weights};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    basis::SampleScalar, dense::Matrix, dual::Real, reduce::sum_real, workspace::Reservation,
};

/// Constant AO weights in the stationary constrained energy functional.
pub struct Weights<'a> {
    /// Alpha density, one electron per occupied spin orbital.
    pub alpha: &'a Matrix<f64>,
    /// Beta density; RHF supplies half its total density in each channel.
    pub beta: &'a Matrix<f64>,
    /// Total energy-weighted AO density / orbital orthonormality multiplier.
    /// ROHF callers must supply the correct multiplier, not effective energies.
    pub weighted: &'a Matrix<f64>,
}

/// Structural admission for the supplied-core stationary derivative domain.
/// Unlike the ordinary point-nuclear path, permits coincident nuclear centres:
/// the caller supplies and validates the physical nuclear interaction.
///
/// # Errors
/// Refuses malformed molecules/bases or the documented bounded AD domain.
pub fn validate(mol: &Molecule, basis: &BasisSet) -> Result<()> {
    validate_basis(mol, basis)?;
    mol.validate()
}

/// Evaluate `L=E_nuc+P:h+Γ:ERI−W:S` with fixed spin densities and multipliers.
///
/// `Γ_abcd = P_ab P_cd/2 − (Pa_ac Pa_bd+Pb_ac Pb_bd)/2` and `P=Pa+Pb`.
/// `core`, `nuclear` and atom positions carry the caller's scalar directions;
/// AO centres follow their atoms, with fixed contractions. At a stationary HF
/// state the first tangent is the total energy derivative including Pulay.
/// The value is the Lagrangian, not energy: add `W:S` back. Higher tangents
/// retain fixed weights and are not relaxed SCF Hessians. No SCF is run here.
/// `R` may be nested as deep as the Boys ladder under every Coulomb integral
/// is certified, [`BOYS_CERTIFICATE`](crate::boys::BOYS_CERTIFICATE): `f64`,
/// `Dual` and `HyperDual`.
///
/// # Errors
/// Refuses a scalar nested deeper than that certificate with
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported), before any
/// input is inspected.
/// Requires the native AD basis domain (32 atoms/AOs, Cartesian/pure s/p/d,
/// at most 12 primitives), matching finite symmetric weights, an exactly
/// symmetric finite supplied core in every scalar channel, and finite seeded
/// positions whose values match the molecule. Admits 16 MiB kernel scratch;
/// refuses cancellation, nonfinite arithmetic or insufficient memory.
pub fn hf_lagrangian<R: Real + SampleScalar>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &Weights<'_>,
    core: &Matrix<R>,
    nuclear: R,
    positions: &[[R; 3]],
) -> Result<R> {
    hybrid_lagrangian(ctx, mol, basis, weights, core, nuclear, positions, 1.)
}

/// Stationary supplied-core Coulomb/scaled-exchange functional, excluding XC.
///
/// As [`hf_lagrangian`], but only the two spin-exchange products are multiplied
/// by `exact_exchange`. The density-functional energy and its explicit nuclear
/// derivative must be supplied separately; the Pulay weights must come from
/// the complete stationary KS operator, not an HF reference.
///
/// # Errors
/// Inherits [`hf_lagrangian`] guards, its derivative-order refusal included,
/// and requires finite exchange in `[0,1]`.
#[allow(clippy::too_many_lines)]
pub fn hybrid_lagrangian<R: Real + SampleScalar>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &Weights<'_>,
    core: &Matrix<R>,
    nuclear: R,
    positions: &[[R; 3]],
    exact_exchange: f64,
) -> Result<R> {
    // The overlap and kinetic blocks are exact at any depth; the repulsion
    // integrals are as good as the ladder that seeds them, and the ladder has
    // no way to return this refusal itself.
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    ctx.check_cancelled()?;
    if !(0. ..=1.).contains(&exact_exchange) {
        return Err(invalid("stationary exact exchange must be finite in [0,1]"));
    }
    validate(mol, basis)?;
    validate_weights(basis, weights.alpha, weights.weighted)?;
    validate_weights(basis, weights.beta, weights.weighted)?;
    let n = basis.n_functions();
    if core.rows() != n || core.cols() != n || !nuclear.is_finite() || positions.len() != mol.len()
    {
        return Err(invalid(
            "stationary core, nuclear scalar and positions must match the basis/molecule",
        ));
    }
    for i in 0..n {
        for j in 0..n {
            if !core.get(i, j).is_finite() || core.get(i, j) != core.get(j, i) {
                return Err(invalid(
                    "supplied core must be finite and symmetric in every scalar channel",
                ));
            }
        }
    }
    for (atom, position) in mol.atoms.iter().zip(positions) {
        for (expected, actual) in [atom.position.x, atom.position.y, atom.position.z]
            .into_iter()
            .zip(position)
        {
            // Exact reference-geometry identity, not a numerical tolerance test.
            #[allow(clippy::float_cmp)]
            let matches_reference = actual.value() == expected;
            if !actual.is_finite() || !matches_reference {
                return Err(invalid(
                    "seeded positions must be finite and match the molecule",
                ));
            }
        }
    }
    let _scratch = Reservation::new(ctx, 16 << 20)?;
    let offsets = basis.shell_offsets();
    let mut value = nuclear;
    let pa = weights.alpha;
    let pb = weights.beta;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            let (s, _) = md::overlap_kinetic_at(si, sj, positions[si.atom], positions[sj.atom]);
            let mut terms = Vec::with_capacity(s.len());
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                    terms.push(
                        R::from_f64(pa.get(a, b) + pb.get(a, b)) * core.get(a, b)
                            - R::from_f64(weights.weighted.get(a, b)) * s[mu * sj.size() + nu],
                    );
                }
            }
            value += sum_real(&terms);
            for (k, sk) in basis.shells.iter().enumerate() {
                for (l, sl) in basis.shells.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let shells = [si, sj, sk, sl];
                    let eri = md::eri_at(shells, shells.map(|s| positions[s.atom]));
                    terms.clear();
                    for mu in 0..si.size() {
                        for nu in 0..sj.size() {
                            for la in 0..sk.size() {
                                for sig in 0..sl.size() {
                                    let (a, b, c, d) = (
                                        offsets[i] + mu,
                                        offsets[j] + nu,
                                        offsets[k] + la,
                                        offsets[l] + sig,
                                    );
                                    let gamma = 0.5
                                        * (pa.get(a, b) + pb.get(a, b))
                                        * (pa.get(c, d) + pb.get(c, d))
                                        - 0.5
                                            * exact_exchange
                                            * (pa.get(a, c) * pa.get(b, d)
                                                + pb.get(a, c) * pb.get(b, d));
                                    let slot =
                                        ((mu * sj.size() + nu) * sk.size() + la) * sl.size() + sig;
                                    terms.push(R::from_f64(gamma) * eri[slot]);
                                }
                            }
                        }
                    }
                    value += sum_real(&terms);
                }
            }
        }
    }
    ctx.check_cancelled()?;
    if !value.is_finite() {
        return Err(invalid("nonfinite stationary HF contraction"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests;
