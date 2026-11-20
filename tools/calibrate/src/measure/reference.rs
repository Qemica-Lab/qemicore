//! Same finite basis, all electrons/orbitals, fixed spin-projection sector.
use super::invalid;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx, hash::content_hash};
use qemicore_corr::{
    active::ActiveHamiltonian,
    ao2mo,
    casci::{self, Sector},
};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{ScfSettings, prepare};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(super) struct Reference {
    pub total: f64,
    nuclear: f64,
    electronic: f64,
    orbitals: usize,
    alpha: usize,
    beta: usize,
    determinants: usize,
    eigen_residual_norm: f64,
    norm_error: f64,
    hamiltonian_hash: String,
}

pub(super) fn quote(mol: &Molecule, basis: &BasisSet) -> Result<u64> {
    let n = basis.n_functions();
    if n > 32 {
        return Err(invalid(
            "full-CI reference is limited to 32 spatial orbitals",
        ));
    }
    let occupation = mol.occupation()?;
    let ci = casci::workspace_bytes(
        n,
        Sector {
            alpha: occupation.alpha,
            beta: occupation.beta,
        },
    )?;
    // Caller-owned preparation and full-transform arrays, hash temporaries,
    // native integral/transform work and independently admitted CI workspace.
    Ok(128 * (n as u64).pow(4) + 256 * (n as u64).pow(2) + (64 << 20) + ci)
}

pub(super) fn admit(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<()> {
    ctx.check_cancelled()?;
    ctx.memory().check(quote(mol, basis)?)
}

pub(super) fn run(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Reference> {
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(quote(mol, basis)?)?;
    let occupation = mol.occupation()?;
    let prepared = prepare(
        &work,
        mol,
        basis,
        &qemicore_ints::MdEngine::new(),
        ScfSettings::default(),
        occupation.alpha,
    )?;
    if prepared.x.cols() != basis.n_functions() {
        return Err(invalid(
            "rank-reduced basis cannot define this full-space measurement",
        ));
    }
    let eri = prepared
        .eri
        .as_dense()
        .ok_or_else(|| invalid("reference requires dense native integrals"))?;
    let h = ActiveHamiltonian {
        one_body: ao2mo::one_electron(&prepared.h_core, &prepared.x)?,
        two_body: ao2mo::full(&work, eri, &prepared.x)?,
        core_energy: 0.0,
    };
    let hamiltonian_hash = content_hash(
        &(h.one_body.as_slice(), &h.two_body, prepared.e_nuclear),
        "native-full-ci-reference/1",
    )?
    .to_string();
    let ci = casci::run(
        &work,
        &h,
        Sector {
            alpha: occupation.alpha,
            beta: occupation.beta,
        },
    )?;
    if !ci.energy.is_finite()
        || !ci.residual_norm.is_finite()
        || ci.residual_norm > 1e-8
        || !ci.norm_error.is_finite()
        || ci.norm_error > 1e-10
    {
        return Err(invalid("native full-CI eigensolver diagnostics failed"));
    }
    let total = ci.energy + prepared.e_nuclear;
    if !total.is_finite() {
        return Err(invalid("nonfinite full-CI total energy"));
    }
    ctx.check_cancelled()?;
    Ok(Reference {
        total,
        nuclear: prepared.e_nuclear,
        electronic: ci.energy,
        orbitals: prepared.x.cols(),
        alpha: occupation.alpha,
        beta: occupation.beta,
        determinants: ci.determinants.len(),
        eigen_residual_norm: ci.residual_norm,
        norm_error: ci.norm_error,
        hamiltonian_hash,
    })
}
