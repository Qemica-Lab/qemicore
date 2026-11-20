//! Complete spatial valence Hamiltonians for an embedded ECP/basis pair.
//!
//! This composes native integral and change-of-basis kernels, not a new SCF
//! method. Supply the complete attraction from the actual model reference,
//! never its Fock or XC matrix. Shape, pair bookkeeping and orthonormality are
//! checked; provenance of the supplied attraction/frame remains the caller's
//! responsibility. No physical accuracy or reference-stability claim follows.
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    relativistic::ecp::LocalTerms,
};
use qemicore_mol::Occupation;
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod tests;

pub mod source;

/// Read-only full-valence operator; allocations stay charged until drop.
#[derive(Debug)]
pub struct Hamiltonian {
    one_body: Matrix<f64>,
    two_body: Vec<f64>,
    ion_repulsion: f64,
    occupation: Occupation,
    metric_residual: f64,
    _storage: Ctx,
}

impl Hamiltonian {
    /// Bare kinetic plus complete ECP attraction, in the supplied spatial frame.
    pub fn one_body(&self) -> &Matrix<f64> {
        &self.one_body
    }
    /// Unscreened Coulomb ERIs in chemists' order, `((p*n+q)*n+r)*n+s`.
    pub fn two_body(&self) -> &[f64] {
        &self.two_body
    }
    /// Effective-ion constant in Ha; not physical all-electron nuclear repulsion.
    pub fn ion_repulsion(&self) -> f64 {
        self.ion_repulsion
    }
    /// Valence occupations; no additional frozen-orbital projection is applied.
    pub fn occupation(&self) -> Occupation {
        self.occupation
    }
    /// Maximum absolute entry of `C^T S C - I`; diagnostic, not an error bound.
    pub fn metric_residual(&self) -> f64 {
        self.metric_residual
    }
}

/// Complete output plus transient assembly admission. Caller-owned pair,
/// attraction and orbital storage are additional. No integral values or SCF
/// are evaluated here. At most four atoms and 32 AOs are supported.
///
/// # Errors
/// Refuses unsupported shape, cancellation or native workspace-quote errors.
pub fn workspace_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    let [output, scratch] = regions(ctx, pair)?;
    Ok(output + scratch)
}

fn regions(ctx: &Ctx, pair: &PairedBasis) -> Result<[u64; 2]> {
    ctx.check_cancelled()?;
    let n = pair.basis().n_functions();
    if pair.molecule().len() > 4 || !(1..=32).contains(&n) {
        return Err(invalid("require at most four atoms and 1..=32 AOs"));
    }
    let n = u64::try_from(n).map_err(|_| invalid("basis size overflow"))?;
    let output = (8 * n.pow(4) + 8 * n.pow(2) + 4096).max(1 << 20);
    // Source plus two quarter arrays, or source + second quarter + all n^2
    // parallel half arrays: <=3 n^4 doubles. Output is separately retained.
    // Eight n^2 matrices cover overlap/core/metric/transposes and gathered C.
    let arrays = 24 * n.pow(4) + 64 * n.pow(2) + (1 << 20);
    let integral = MdEngine::eri_dense_workspace_bytes(ctx, pair.basis())?.max(
        MdEngine::core_one_electron_workspace_bytes(ctx, pair.basis(), pair.molecule().len())?,
    );
    let scratch = integral
        .checked_add(arrays)
        .ok_or_else(|| invalid("workspace overflow"))?;
    output
        .checked_add(scratch)
        .ok_or_else(|| invalid("workspace overflow"))?;
    Ok([output, scratch])
}

/// Assemble a spin-free interacting Hamiltonian in one full spatial frame.
/// For UHF/UKS, an alpha frame may be used for *both* spin species because it
/// spans the complete AO space. This does not equate the two SCF frames. KS
/// orbitals supply a basis only; this operator does not contain XC and need not
/// reproduce the KS total energy. No SCF, projection or factorization is done.
///
/// # Errors
/// Refuses partial/nonorthonormal/nonfinite frames, inconsistent paired model
/// metadata, invalid attraction, insufficient memory or cancellation. Returns
/// no partial Hamiltonian. Supplied model/frame provenance is not authenticated.
pub fn assemble(
    ctx: &Ctx,
    pair: &PairedBasis,
    model: &LocalTerms,
    coefficients: &Matrix<f64>,
) -> Result<Hamiltonian> {
    let [output, scratch] = regions(ctx, pair)?;
    validate(pair, model, coefficients)?;
    ctx.memory().check(output + scratch)?;
    let storage = ctx.reserve_memory(output)?;
    let work = ctx.reserve_memory(scratch)?;
    let stage = ctx.stage("ao2mo/ecp");
    ctx.check_cancelled()?;
    let (mol, basis) = (pair.molecule(), pair.basis());
    let overlap = MdEngine.one_electron(
        &work,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let metric = super::one_electron(&overlap, coefficients)?;
    let mut metric_residual = 0.0_f64;
    for p in 0..metric.rows() {
        for q in 0..metric.cols() {
            let x = (metric.get(p, q) - if p == q { 1. } else { 0. }).abs();
            if !x.is_finite() || x > 1e-8 {
                return Err(invalid("require a complete S-orthonormal spatial frame"));
            }
            metric_residual = metric_residual.max(x);
        }
    }
    let mut core = MdEngine.one_electron(
        &work,
        mol,
        basis,
        OneElectronOperator::Kinetic,
        Derivative::Value,
    )?;
    for p in 0..core.rows() {
        for q in 0..core.cols() {
            core.set(p, q, core.get(p, q) + model.attraction.get(p, q));
        }
    }
    let one_body = super::one_electron(&core, coefficients)?;
    let eri = MdEngine.eri_dense(&work, basis, Screening { threshold: 0. }, Derivative::Value)?;
    let two_body = super::full(&work, &eri, coefficients)?;
    if one_body
        .as_slice()
        .iter()
        .chain(&two_body)
        .any(|x| !x.is_finite())
    {
        return Err(invalid("nonfinite transformed Hamiltonian"));
    }
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Hamiltonian {
        one_body,
        two_body,
        ion_repulsion: model.nuclear_repulsion,
        occupation: model.occupation,
        metric_residual,
        _storage: storage,
    })
}

fn validate(pair: &PairedBasis, model: &LocalTerms, c: &Matrix<f64>) -> Result<()> {
    let n = pair.basis().n_functions();
    if c.rows() != n || c.cols() != n || c.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "require a finite square full-valence orbital frame",
        ));
    }
    validate_model(pair, model)
}

fn validate_model(pair: &PairedBasis, model: &LocalTerms) -> Result<()> {
    let n = pair.basis().n_functions();
    if model.attraction.rows() != n || model.attraction.cols() != n {
        return Err(invalid("wrong attraction shape"));
    }
    for p in 0..n {
        for q in 0..n {
            let x = model.attraction.get(p, q);
            if !x.is_finite() || (x - model.attraction.get(q, p)).abs() > 1e-10 {
                return Err(invalid("require finite symmetric complete ECP attraction"));
            }
        }
    }
    if model.removed_core_electrons != pair.removed_core_electrons()
        || model.occupation.alpha != pair.occupation().alpha
        || model.occupation.beta != pair.occupation().beta
        || model.occupation.alpha > n
        || model.occupation.beta > n
        || model.effective_charges.len() != pair.potentials().len()
        || model
            .effective_charges
            .iter()
            .zip(pair.potentials())
            .any(|(&z, p)| z != p.local().effective_charge())
    {
        return Err(invalid(
            "model charges/core/valence occupation do not match the pair",
        ));
    }
    let mut ion = 0.;
    for (a, atom) in pair.molecule().atoms.iter().enumerate() {
        for (b, other) in pair.molecule().atoms[..a].iter().enumerate() {
            let r = ((atom.position.x - other.position.x).powi(2)
                + (atom.position.y - other.position.y).powi(2)
                + (atom.position.z - other.position.z).powi(2))
            .sqrt();
            ion +=
                f64::from(model.effective_charges[a]) * f64::from(model.effective_charges[b]) / r;
        }
    }
    if !ion.is_finite()
        || !model.nuclear_repulsion.is_finite()
        || (ion - model.nuclear_repulsion).abs() > 1e-12 * ion.abs().max(1.)
    {
        return Err(invalid(
            "constant must be the paired effective-ion repulsion",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ao2mo.ecp".into(),
        message: message.into(),
    }
}
