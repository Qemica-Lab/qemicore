//! Bare native AO arrays before orbital transforms, for finite-input comparisons.
use super::{
    BasisSet, Ctx, Derivative, IntegralEngine, Matrix, MdEngine, Molecule, NuclearModel,
    Occupation, Result, Screening, invalid, x2c,
};

/// Exact supplied-array convention, not an exact physical-integral oracle.
pub const CONVENTION: &str = "native-sf-x2c-1e-bare-ao-source/1";

/// Immutable bare AO source; retained storage stays charged until drop.
///
/// These finite binary64 arrays have exact real symmetry. Earlier integral
/// generation, decoupling and recontraction errors are not enclosed. Overlap
/// is metadata for a later frame, not an orthonormality/energy certificate.
#[derive(Debug)]
pub struct Source {
    one: Matrix<f64>,
    two: Vec<f64>,
    overlap: Matrix<f64>,
    nuclear: f64,
    nuclei: NuclearModel,
    occupation: Occupation,
    _storage: Ctx,
}

impl Source {
    /// Internally rebuilt bare recontracted SF-X2C-1e AO core (Ha), not Fock/XC.
    pub fn one_body(&self) -> &Matrix<f64> {
        &self.one
    }
    /// Ordinary unscreened Coulomb ERIs, flat chemists' `((p*n+q)*n+r)*n+s`.
    /// No two-electron picture change, active selection or core folding.
    pub fn two_body(&self) -> &[f64] {
        &self.two
    }
    /// Original contracted AO overlap; no orbital frame has been applied.
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }
    /// Separate point/Gaussian physical nuclear pair energy, excluding self terms.
    pub fn nuclear_repulsion(&self) -> f64 {
        self.nuclear
    }
    /// Explicit nuclear model used in the native core and pair scalar.
    pub fn nuclear_model(&self) -> &NuclearModel {
        &self.nuclei
    }
    /// Full all-electron alpha/beta counts, not active or ECP-valence counts.
    pub fn occupation(&self) -> Occupation {
        self.occupation
    }
}

fn regions(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, nuclei: &NuclearModel) -> Result<[u64; 2]> {
    let [output, scratch] = super::regions(ctx, mol, basis, nuclei)?;
    // Reuse the complete native assembler's conservative scratch allowance.
    // The source additionally retains overlap, not just h and the ERI tensor.
    Ok([output + 8 * (basis.n_functions() as u64).pow(2), scratch])
}

/// Conservative retained-output plus native assembly workspace, without SCF.
/// Includes the retained overlap. Caller-owned inputs and later transforms are
/// additional. Domain: 1..=4 atoms, 1..=32 original and <=128 primitive AOs.
///
/// # Errors
/// Refuses unsupported molecule/basis/occupation/nuclei or cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
) -> Result<u64> {
    let [output, scratch] = regions(ctx, mol, basis, nuclei)?;
    Ok(output + scratch)
}

/// Assemble the bare source internally, without SCF, frame or factorization.
/// No caller-supplied mutable core, Fock/XC operator or model can be substituted.
/// Exact real symmetry is checked, never repaired or averaged at this boundary.
/// Nuclear pair energy is separate from both electronic arrays.
///
/// # Errors
/// Refuses native domain/metric/branch failures, nonfinite/asymmetric arrays,
/// insufficient memory or cancellation; publishes no partial source.
pub fn assemble(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
) -> Result<Source> {
    let [output, scratch] = regions(ctx, mol, basis, nuclei)?;
    ctx.memory().check(output + scratch)?;
    let storage = ctx.reserve_memory(output)?;
    let work = ctx.reserve_memory(scratch)?;
    let stage = ctx.stage("ao2mo/x2c/source");
    ctx.check_cancelled()?;
    let core = match nuclei {
        NuclearModel::Point => x2c::point_nuclear_hamiltonian(&work, mol, basis)?,
        NuclearModel::Gaussian(g) => x2c::gaussian_nuclear_hamiltonian(&work, mol, basis, g)?,
    };
    let two = MdEngine.eri_dense(&work, basis, Screening { threshold: 0. }, Derivative::Value)?;
    let nuclear = match nuclei {
        NuclearModel::Point => mol.nuclear_repulsion()?,
        NuclearModel::Gaussian(g) => g.repulsion(&work, mol)?.as_hartree(),
    };
    validate(&work, &core.hcore, &two, &core.overlap, nuclear)?;
    let source = Source {
        one: core.hcore,
        two,
        overlap: core.overlap,
        nuclear,
        nuclei: nuclei.clone(),
        occupation: mol.occupation()?,
        _storage: storage,
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(source)
}

#[allow(clippy::float_cmp)] // Exact real symmetry; signed zeros represent the same real.
fn validate(
    ctx: &Ctx,
    one: &Matrix<f64>,
    two: &[f64],
    overlap: &Matrix<f64>,
    nuclear: f64,
) -> Result<()> {
    let n = one.rows();
    let at = |p, q, r, s| two[((p * n + q) * n + r) * n + s];
    if !nuclear.is_finite() {
        return Err(invalid("nonfinite source nuclear pair scalar"));
    }
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            if [one, overlap]
                .iter()
                .any(|m| !m.get(p, q).is_finite() || m.get(p, q) != m.get(q, p))
            {
                return Err(invalid(
                    "source core/overlap must be finite and exactly symmetric",
                ));
            }
            for r in 0..n {
                for s in 0..n {
                    let v = at(p, q, r, s);
                    if !v.is_finite()
                        || v != at(q, p, r, s)
                        || v != at(p, q, s, r)
                        || v != at(r, s, p, q)
                    {
                        return Err(invalid(
                            "source ERIs must be finite and exactly eightfold symmetric",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
