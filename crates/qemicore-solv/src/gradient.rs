//! Analytic nuclear gradients of a Hartree–Fock energy in an environment:
//! the continuum of [`crate::cpcm`] or the charges of [`crate::embedding`].
//!
//! # Why the sum is the whole gradient
//!
//! Both environment terms enter the SCF as a Fock contribution and both are
//! variational: the converged energy is stationary with respect to the
//! orbitals with the environment present. Its gradient is therefore the
//! ordinary Hartree–Fock expression —
//!
//! ```text
//! dE/dR = Σ P ∂h/∂R + Σ Γ ∂(μν|λσ)/∂R − Σ W ∂S/∂R + ∂E_nuc/∂R
//! ```
//!
//! — evaluated on the density and energy-weighted density converged *in*
//! the environment, plus the environment term's own explicit derivative at
//! that fixed density. Nothing else: the orbital response is absent for the
//! same reason it is absent in vacuum, and the environment's effect on the
//! orbitals reaches the Pulay term through `W`, whose orbital energies are
//! the eigenvalues of the full Fock matrix. [`run`] adds the two, and
//! returns them separately as well.
//!
//! The explicit terms are [`crate::cpcm::Cpcm::gradient`] — the potential
//! integrals, the nuclei and the moving, switching cavity — and
//! [`crate::embedding::Embedding::forces_on_atoms`] with
//! [`crate::embedding::Embedding::sites`] for the forces on the charges.
//!
//! # Kohn–Sham references
//!
//! A Kohn–Sham energy in an environment is variational in the same way: the
//! exchange-correlation term and the reaction field are both Fock
//! contributions of the one SCF. Its gradient is therefore the gas-phase
//! Kohn–Sham expression — the Hartree–Fock-like terms with the functional's
//! fraction of exact exchange, plus the exchange-correlation term's explicit
//! derivative, grid response included — on the density converged *in* the
//! environment, plus the same environment term. `run_kohn_sham` assembles
//! that sum. The exchange-correlation derivative is a closure, because the
//! functional lives in `qemicore-dft`, above this crate, and the closure is
//! the one thing this crate needs from it.
//!
//! # What this does not cover
//!
//! Hartree–Fock and Kohn–Sham references, restricted and unrestricted, with a
//! global fraction of exact exchange. A range-separated hybrid has no single
//! fraction and is not assembled here. ROHF has no Fock contribution to
//! differentiate. The continuum and the charges together are
//! not a model this crate offers (see [`crate::cpcm`]), so one environment is
//! taken at a time.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_scf::grad::analytic;
use qemicore_scf::rhf::RhfResult;
use qemicore_scf::uhf::UhfResult;
use qemicore_tensor::dense::Matrix;

use crate::cpcm::Cpcm;
use crate::embedding::Embedding;
use crate::smd::Smd;

/// A converged reference, converged in the environment passed beside it.
#[derive(Debug, Clone, Copy)]
pub enum Reference<'a> {
    /// Closed-shell Hartree–Fock.
    Restricted(&'a RhfResult),
    /// Unrestricted Hartree–Fock.
    Unrestricted(&'a UhfResult),
}

/// The environment the reference was converged in.
#[derive(Debug, Clone, Copy)]
pub enum Environment<'a> {
    /// A conductor-like continuum, C-PCM or COSMO.
    Continuum(&'a Cpcm),
    /// External point or Gaussian charges.
    Charges(&'a Embedding),
    /// The SMD model: its bulk-electrostatic reaction field and its CDS term.
    /// The gradient is that of the solvated SCF energy plus `G_CDS`, the
    /// surface an SMD optimisation walks on ([`Smd::gradient`]).
    Smd(&'a Smd),
}

/// The gradient of the energy in the environment, and its parts.
///
/// Every vector is `dE/dR` — a gradient, not a force — in Hartree per Bohr.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentGradient {
    /// The total, `scf + environment`, per atom in atom order.
    pub total: Vec<[f64; 3]>,
    /// The Hartree–Fock gradient expression on the environment's density.
    pub scf: Vec<[f64; 3]>,
    /// The environment term's explicit derivative at that density.
    pub environment: Vec<[f64; 3]>,
    /// For external charges, the gradient with respect to each charge's
    /// position, in the order given; `None` for a continuum, whose surface
    /// has no degrees of freedom of its own.
    pub charges: Option<Vec<[f64; 3]>>,
}

/// The analytic nuclear gradient of an SCF energy converged in `environment`.
///
/// `reference` must have been converged with `environment` as its Fock
/// contribution, on `mol` and `basis`; the gradient of a gas-phase
/// reference with an environment term added is the derivative of no energy.
/// That pairing cannot be checked from the values alone and is the caller's.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the continuum was built for another
/// geometry, and propagates the integral layer's and the SCF gradient's
/// refusals and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    environment: Environment<'_>,
    reference: Reference<'_>,
) -> Result<EnvironmentGradient> {
    let ctx = ctx.child("environment-gradient");
    ctx.check_cancelled()?;
    let (scf, density) = match reference {
        Reference::Restricted(result) => (
            analytic::gradient(&ctx, mol, basis, result)?,
            Density::Restricted(&result.density),
        ),
        Reference::Unrestricted(result) => (
            analytic::gradient_unrestricted(&ctx, mol, basis, result)?,
            Density::Unrestricted {
                alpha: &result.alpha.density,
                beta: &result.beta.density,
            },
        ),
    };
    assemble(&ctx, mol, basis, environment, &density, scf)
}

/// The environment's explicit term at `density`, added to `scf`.
fn assemble(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    environment: Environment<'_>,
    density: &Density<'_>,
    scf: Vec<[f64; 3]>,
) -> Result<EnvironmentGradient> {
    let (environment, charges) = match environment {
        Environment::Continuum(field) => (field.gradient(ctx, mol, basis, density)?, None),
        Environment::Charges(embedding) => {
            let forces = embedding.forces_on_atoms(ctx, mol, basis, density)?;
            let sites = embedding.sites(ctx, mol, basis, density)?;
            (
                forces.iter().map(|f| [-f[0], -f[1], -f[2]]).collect(),
                Some(
                    sites
                        .forces_on_charges
                        .iter()
                        .map(|f| [-f[0], -f[1], -f[2]])
                        .collect(),
                ),
            )
        }
        Environment::Smd(model) => (model.gradient(ctx, mol, basis, density)?.total, None),
    };
    if scf.len() != mol.len() || environment.len() != mol.len() {
        return Err(QError::Internal {
            location: "solv::gradient".into(),
            message: format!(
                "{} SCF and {} environment gradient rows for {} atoms",
                scf.len(),
                environment.len(),
                mol.len()
            ),
        });
    }
    let total = scf
        .iter()
        .zip(&environment)
        .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .collect();
    Ok(EnvironmentGradient {
        total,
        scf,
        environment,
        charges,
    })
}

/// The exchange-correlation term's explicit nuclear gradient at a pair of
/// spin densities `(alpha, beta)`, one electron per occupied spin orbital,
/// in Hartree per Bohr and atom order: what
/// `qemicore_dft::contribution::XcContribution::gradient` returns, grid
/// response included.
pub type ExchangeCorrelationGradient<'a> =
    dyn Fn(&Ctx, &Matrix<f64>, &Matrix<f64>) -> Result<Vec<[f64; 3]>> + Sync + 'a;

/// What the Kohn–Sham gradient needs from the functional.
#[derive(Clone, Copy)]
pub struct KohnSham<'a> {
    /// The fraction of exact exchange the functional keeps, as its
    /// `FockContribution::exact_exchange` reports it: 0 for LDA and GGA,
    /// the mixing fraction for a global hybrid.
    pub exact_exchange: f64,
    /// The exchange-correlation term's explicit derivative. It is handed the
    /// converged spin densities — half the total each for a restricted
    /// reference — and must differentiate the same functional on the same
    /// grid the SCF used.
    pub exchange_correlation: &'a ExchangeCorrelationGradient<'a>,
}

impl std::fmt::Debug for KohnSham<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KohnSham")
            .field("exact_exchange", &self.exact_exchange)
            .finish_non_exhaustive()
    }
}

/// The analytic nuclear gradient of a Kohn–Sham energy converged in
/// `environment`.
///
/// The sum the module documentation derives: on the density and
/// energy-weighted density converged in the environment,
///
/// ```text
/// dE/dR = Σ P ∂h/∂R + Σ Γ(a_x) ∂(μν|λσ)/∂R − Σ W ∂S/∂R + ∂E_nuc/∂R
///       + ∂E_xc/∂R|_P + ∂E_env/∂R|_P
/// ```
///
/// with `Γ(a_x)` the Coulomb term and `a_x` times the exchange term, over the
/// integrals the reference converged on: for a density-fitted reference
/// (`fitting` on the result) the two-electron term is the derivative of the
/// fitted energy over the same auxiliary set
/// ([`analytic::two_electron_term`]), not the exact four-centre derivative,
/// which is the gradient of another energy. The
/// first line is what the gas-phase Kohn–Sham gradient evaluates; the
/// exchange-correlation term comes from `functional`, the environment term
/// from the environment, as in [`run`]. The `scf` field of the result is the
/// first line plus the exchange-correlation term.
///
/// `reference` must have been converged with the sum of the functional's
/// contribution and `environment` (`crate::sum::Sum`), on `mol` and
/// `basis`, so that its orbital energies are eigenvalues of the full Fock
/// matrix; that pairing is the caller's, as for [`run`].
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an exact-exchange fraction outside
/// `[0, 1]` and the refusals of [`run`]; propagates the closure's errors.
pub fn run_kohn_sham(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    environment: Environment<'_>,
    reference: Reference<'_>,
    functional: KohnSham<'_>,
) -> Result<EnvironmentGradient> {
    use qemicore_ints::gradient::{OneElectron, one_electron};
    let ctx = ctx.child("environment-gradient");
    ctx.check_cancelled()?;
    let fraction = functional.exact_exchange;
    if !(fraction.is_finite() && (0.0..=1.0).contains(&fraction)) {
        return Err(QError::InvalidInput {
            field: "functional.exact_exchange".into(),
            message: format!(
                "the fraction of exact exchange must be in [0, 1], got {fraction}; a \
                 range-separated hybrid has no single fraction and is not assembled here"
            ),
        });
    }
    let (total, weighted, alpha, beta, fitting, fit) = match reference {
        Reference::Restricted(result) => {
            let half = result.density.axpy(-0.5, &result.density)?;
            (
                result.density.clone(),
                analytic::energy_weighted_density(result),
                half.clone(),
                half,
                result.fitting.as_ref(),
                result.fit.as_deref(),
            )
        }
        Reference::Unrestricted(result) => (
            result.alpha.density.axpy(1.0, &result.beta.density)?,
            analytic::energy_weighted_density_unrestricted(result),
            result.alpha.density.clone(),
            result.beta.density.clone(),
            result.fitting.as_ref(),
            None,
        ),
    };
    let kinetic = one_electron(&ctx, mol, basis, OneElectron::Kinetic, &total)?;
    let nuclear = one_electron(&ctx, mol, basis, OneElectron::NuclearAttraction, &total)?;
    let overlap = one_electron(&ctx, mol, basis, OneElectron::Overlap, &weighted)?;
    // The integrals the reference converged on: the exact four-centre
    // derivatives, or the fitted energy's own derivative for a density-fitted
    // field — the gas-phase Kohn-Sham gradient's choice, and the one
    // [`run`] makes through `analytic::gradient` — on the fit the field
    // kept, when it kept one.
    let coulomb =
        analytic::two_electron_term_with(&ctx, mol, basis, &alpha, &beta, fraction, fitting, fit)?;
    let exchange_correlation = (functional.exchange_correlation)(&ctx, &alpha, &beta)?;
    let repulsion = mol.nuclear_repulsion_gradient()?;
    if exchange_correlation.len() != mol.len() {
        return Err(QError::Internal {
            location: "solv::gradient::run_kohn_sham".into(),
            message: format!(
                "{} exchange-correlation gradient rows for {} atoms",
                exchange_correlation.len(),
                mol.len()
            ),
        });
    }
    let scf = (0..mol.len())
        .map(|atom| {
            let mut out = [0.0; 3];
            for (axis, value) in out.iter_mut().enumerate() {
                *value = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    // A valid custom basis need not have functions on the last atom.
                    + coulomb.get(atom).map_or(0.0, |g| g[axis])
                    + exchange_correlation[atom][axis]
                    + repulsion[atom][axis];
            }
            out
        })
        .collect();
    let density = Density::Unrestricted {
        alpha: &alpha,
        beta: &beta,
    };
    match reference {
        Reference::Restricted(result) => assemble(
            &ctx,
            mol,
            basis,
            environment,
            &Density::Restricted(&result.density),
            scf,
        ),
        Reference::Unrestricted(_) => assemble(&ctx, mol, basis, environment, &density, scf),
    }
}
