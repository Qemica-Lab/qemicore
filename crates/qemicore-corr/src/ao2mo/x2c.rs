//! Full-space interacting Hamiltonians for the native SF-X2C-1e model.
//!
//! Rebuild the native bare core, never a Fock or XC matrix. Ordinary Coulomb
//! integrals are intentionally NOT picture changed, matching native X2C SCF.
//! There is no spin-orbit term, frozen core or physical-accuracy certificate.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, Screening,
    relativistic::x2c::{self, NuclearModel},
};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

pub mod source;

#[cfg(test)]
mod tests;

/// Immutable complete spatial Hamiltonian; storage remains charged until drop.
#[derive(Debug)]
pub struct Hamiltonian {
    one_body: Matrix<f64>,
    two_body: Vec<f64>,
    nuclear_repulsion: f64,
    nuclear_model: NuclearModel,
    occupation: Occupation,
    metric_residual: f64,
    _storage: Ctx,
}

impl Hamiltonian {
    /// Bare recontracted SF-X2C-1e core in the supplied spatial frame (Ha).
    pub fn one_body(&self) -> &Matrix<f64> {
        &self.one_body
    }
    /// Ordinary unscreened Coulomb ERIs, chemists' `((p*n+q)*n+r)*n+s` order.
    pub fn two_body(&self) -> &[f64] {
        &self.two_body
    }
    /// Physical point/Gaussian nuclear pair energy (Ha), without self energies.
    pub fn nuclear_repulsion(&self) -> f64 {
        self.nuclear_repulsion
    }
    /// The explicit nuclear charge model used in both core and pair energy.
    pub fn nuclear_model(&self) -> &NuclearModel {
        &self.nuclear_model
    }
    /// Full all-electron spin occupations; no frozen-orbital projection.
    pub fn occupation(&self) -> Occupation {
        self.occupation
    }
    /// Maximum entry of `C^T S C - I`; diagnostic, not an energy error bound.
    pub fn metric_residual(&self) -> f64 {
        self.metric_residual
    }
}

/// Conservative output plus native assembly/transform workspace, excluding
/// caller-owned inputs. Counts the actual primitive expansion without solving
/// integrals or SCF. Supports 1..=4 atoms, 1..=32 original and <=128 primitive AOs.
///
/// # Errors
/// Refuses invalid occupation, native basis/nuclear domain, memory or cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
) -> Result<u64> {
    let [output, scratch] = regions(ctx, mol, basis, nuclei)?;
    Ok(output + scratch)
}

fn regions(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, nuclei: &NuclearModel) -> Result<[u64; 2]> {
    ctx.check_cancelled()?;
    let n = basis.n_functions();
    let occ = mol.occupation()?;
    if !(1..=4).contains(&mol.len())
        || !(1..=32).contains(&n)
        || occ.total() == 0
        || occ.alpha > n
        || occ.beta > n
    {
        return Err(invalid(
            "require 1..=4 atoms, 1..=32 AOs, positive electron count and spin occupations fitting the basis",
        ));
    }
    let plan = match nuclei {
        NuclearModel::Point => x2c::point_nuclear_work_plan(ctx, mol, basis)?,
        NuclearModel::Gaussian(g) => x2c::gaussian_nuclear_work_plan(ctx, mol, basis, g)?,
    };
    let n = n as u64; // Bounded above by 32 before all size arithmetic.
    let output = (8 * n.pow(4) + 8 * n.pow(2) + 4096).max(1 << 20);
    // Three transform/source n^4 arrays; eight n^2 matrices cover metric,
    // transposes and gathered coefficients. Native construction is priced in
    // full even though its scratch is released before the ERI transform.
    let arrays = 24 * n.pow(4) + 64 * n.pow(2) + (1 << 20);
    let scratch = plan.memory_bytes + arrays + MdEngine::eri_dense_workspace_bytes(ctx, basis)?;
    Ok([output, scratch])
}

/// Assemble in a complete S-orthonormal spatial frame, without solving SCF.
///
/// The supplied frame need not be canonical or converged. An alpha UHF/UKS
/// frame can span both spin species, but each density must be transformed
/// separately. KS supplies a basis only: the bare interacting expectation is
/// not the KS total energy. The native core is rebuilt from explicit inputs,
/// so mutable reference fields cannot inject a different operator.
///
/// # Errors
/// Refuses partial/nonfinite/nonorthonormal frames, native domain/metric/branch
/// failures, insufficient memory and cancellation, without partial output.
pub fn assemble(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
    coefficients: &Matrix<f64>,
) -> Result<Hamiltonian> {
    let [output, scratch] = regions(ctx, mol, basis, nuclei)?;
    let n = basis.n_functions();
    if coefficients.rows() != n || coefficients.cols() != n || !coefficients.all_finite() {
        return Err(invalid("require a finite square complete spatial frame"));
    }
    ctx.memory().check(output + scratch)?;
    let storage = ctx.reserve_memory(output)?;
    let work = ctx.reserve_memory(scratch)?;
    let stage = ctx.stage("ao2mo/x2c");
    ctx.check_cancelled()?;
    let core = match nuclei {
        NuclearModel::Point => x2c::point_nuclear_hamiltonian(&work, mol, basis)?,
        NuclearModel::Gaussian(g) => x2c::gaussian_nuclear_hamiltonian(&work, mol, basis, g)?,
    };
    let metric = super::one_electron(&core.overlap, coefficients)?;
    let mut metric_residual = 0.0_f64;
    for p in 0..n {
        for q in 0..n {
            let defect = (metric.get(p, q) - if p == q { 1. } else { 0. }).abs();
            if !defect.is_finite() || defect > 1e-8 {
                return Err(invalid("require a complete S-orthonormal spatial frame"));
            }
            metric_residual = metric_residual.max(defect);
        }
    }
    let one_body = super::one_electron(&core.hcore, coefficients)?;
    drop(core);
    let eri = MdEngine.eri_dense(&work, basis, Screening { threshold: 0. }, Derivative::Value)?;
    let two_body = super::full(&work, &eri, coefficients)?;
    let nuclear_repulsion = match nuclei {
        NuclearModel::Point => mol.nuclear_repulsion()?,
        NuclearModel::Gaussian(g) => g.repulsion(&work, mol)?.as_hartree(),
    };
    if !one_body.all_finite()
        || two_body.iter().any(|v| !v.is_finite())
        || !nuclear_repulsion.is_finite()
    {
        return Err(invalid("nonfinite transformed Hamiltonian"));
    }
    let h = Hamiltonian {
        one_body,
        two_body,
        nuclear_repulsion,
        nuclear_model: nuclei.clone(),
        occupation: mol.occupation()?,
        metric_residual,
        _storage: storage,
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(h)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ao2mo.x2c".into(),
        message: message.into(),
    }
}
