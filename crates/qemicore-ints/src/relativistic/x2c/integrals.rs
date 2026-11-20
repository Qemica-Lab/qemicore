//! Native point/Gaussian nuclear integral bundles for bounded X2C references.

use super::{GaussianNuclei, MAX_AOS, NuclearModel, invalid, reserve};
use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Four AO matrices, ready for [`super::decouple`]. No nuclear repulsion is added.
#[derive(Debug)]
pub struct Integrals<'ctx> {
    /// Nuclear charge model shared by V and W; no inferred isotope parameters.
    pub nuclear_model: NuclearModel,
    /// S, dimensionless.
    pub overlap: Matrix<f64>,
    /// T, Hartree.
    pub kinetic: Matrix<f64>,
    /// V, nuclear attraction in Hartree for the recorded charge model.
    pub potential: Matrix<f64>,
    /// W = Σ_k ∫ (∂_k χ_mu) V (∂_k χ_nu), in atomic units.
    pub momentum_potential: Matrix<f64>,
    _reservation: Reservation<'ctx>,
}

/// Assemble S, T, V and spin-free W with native Hermite Gaussian recurrences.
///
/// Uses the supplied contractions unchanged. No decontraction or specialized
/// relativistic basis selection is performed. Pure and Cartesian s/p/d shells
/// use the same normalization and AO ordering as ordinary native integrals.
///
/// # Errors
/// Requires 1..=128 atoms/shells/AOs, physical Z, finite atom-attached s/p/d
/// shells with 1..=12 primitives, exponents in [1e-6,1e6] Bohr^-2, coefficient
/// magnitudes ≤1e12, and coordinates within ±1e6 Bohr. Refuses nonfinite
/// integrals, cancellation, or insufficient memory before kernel allocation.
/// These are implementation limits, not certification of heavy-element accuracy.
pub fn point_nuclear_integrals<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<Integrals<'ctx>> {
    assemble(ctx, mol, basis, NuclearModel::Point)
}

/// Assemble S/T/V/W for explicit normalized Gaussian nuclear charges.
/// The same charge distribution enters V and p.V.p. No nuclear self or pair
/// interaction is included; use [`GaussianNuclei::repulsion`] for the latter.
///
/// # Errors
/// Inherits [`point_nuclear_integrals`] bounds and checks one radius per atom.
/// Retains the same memory classes and cancellation behavior. This is a native
/// one-electron API, not a finite-nucleus SCF job or physical accuracy certificate.
pub fn gaussian_nuclear_integrals<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &GaussianNuclei,
) -> Result<Integrals<'ctx>> {
    ctx.check_cancelled()?;
    nuclei.validate(mol)?;
    assemble(ctx, mol, basis, NuclearModel::Gaussian(nuclei.clone()))
}

fn assemble<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclear_model: NuclearModel,
) -> Result<Integrals<'ctx>> {
    ctx.check_cancelled()?;
    validate(mol, basis)?;
    let n = basis.n_functions();
    let retained = reserve(ctx, 4 * n * n * 8)?;
    let _scratch = reserve(ctx, 1 << 20)?;
    let mut matrices: [Matrix<f64>; 4] = std::array::from_fn(|_| Matrix::square(n));
    let offsets = basis.shell_offsets();
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .map(|a| (f64::from(a.z), coordinates(a.position)))
        .collect();
    let gaussian: Vec<_> = match &nuclear_model {
        NuclearModel::Point => Vec::new(),
        NuclearModel::Gaussian(model) => nuclei
            .iter()
            .zip(model.exponents())
            .map(|(&(z, position), &exponent)| (z, position, exponent))
            .collect(),
    };
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            let (s, t) = md::overlap_kinetic_block(si, sj);
            let (v, w) = match &nuclear_model {
                NuclearModel::Point => (
                    md::nuclear_block(si, sj, mol),
                    md::momentum_potential_at(
                        ctx,
                        si,
                        sj,
                        coordinates(si.center),
                        coordinates(sj.center),
                        &nuclei,
                    )?,
                ),
                NuclearModel::Gaussian(_) => md::gaussian_nuclear_at(
                    ctx,
                    si,
                    sj,
                    coordinates(si.center),
                    coordinates(sj.center),
                    &gaussian,
                )?,
            };
            for (matrix, block) in matrices.iter_mut().zip([s, t, v, w]) {
                if block.iter().any(|x| !x.is_finite()) {
                    return Err(super::numeric("nonfinite nuclear integral"));
                }
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let value = block[mu * sj.size() + nu];
                        matrix.set(offsets[i] + mu, offsets[j] + nu, value);
                        matrix.set(offsets[j] + nu, offsets[i] + mu, value);
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    let [overlap, kinetic, potential, momentum_potential] = matrices;
    Ok(Integrals {
        nuclear_model,
        overlap,
        kinetic,
        potential,
        momentum_potential,
        _reservation: retained,
    })
}

fn coordinates(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

pub(super) fn validate(mol: &Molecule, basis: &BasisSet) -> Result<()> {
    if mol.is_empty()
        || mol.len() > MAX_AOS
        || basis.shells.is_empty()
        || basis.shells.len() > MAX_AOS
    {
        return Err(invalid(
            "point-nuclear integrals require 1..=128 atoms and shells",
        ));
    }
    for atom in &mol.atoms {
        if !(1..=118).contains(&atom.z)
            || coordinates(atom.position)
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e6)
        {
            return Err(invalid(
                "require physical Z and finite coordinates within ±1e6 Bohr",
            ));
        }
    }
    mol.validate()?;
    for shell in &basis.shells {
        if shell.l > 2
            || shell.exponents.is_empty()
            || shell.exponents.len() > 12
            || shell.exponents.len() != shell.coefficients.len()
            || shell
                .exponents
                .iter()
                .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
            || shell
                .coefficients
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e12)
            || mol
                .atoms
                .get(shell.atom)
                .is_none_or(|a| a.position != shell.center)
        {
            return Err(invalid(
                "require finite atom-attached s/p/d shells with bounded exponents and coefficients",
            ));
        }
    }
    if basis.n_functions() > MAX_AOS {
        return Err(invalid("point-nuclear integrals require at most 128 AOs"));
    }
    Ok(())
}
