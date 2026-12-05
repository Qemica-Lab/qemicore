//! Conductor-like continuum solvation: C-PCM and COSMO as a Fock contribution.
//!
//! # The model
//!
//! The solvent is a dielectric continuum outside the cavity of
//! [`crate::cavity`]. A conductor-like model first treats it as a perfect
//! conductor — the surface carries whatever charge makes the total potential
//! on it vanish — and then scales that charge down for a finite dielectric
//! constant:
//!
//! ```text
//! S q = −f(ε) V            f(ε) = (ε − 1)/ε        C-PCM  (Barone & Cossi 1998)
//!                          f(ε) = (ε − 1)/(ε + ½)   COSMO  (Klamt & Schüürmann 1993)
//! ```
//!
//! `V_k` is the solute's electrostatic potential at surface element `k`,
//! nuclei and electrons together, and `S` is the Coulomb matrix of the
//! surface charges. With the Gaussian surface charges of the smooth
//! discretisation (York & Karplus 1999; Lange & Herbert 2010),
//!
//! ```text
//! S_kl = erf(ζ_kl r_kl) / r_kl,   ζ_kl = ζ_k ζ_l / √(ζ_k² + ζ_l²)
//! S_kk = ζ_k √(2/π) / F_k
//! ```
//!
//! — the interaction of two Gaussians, and the self-energy of one divided by
//! its switching function, so an element being switched off is driven to zero
//! charge before it disappears. The reaction-field energy is
//!
//! ```text
//! E_rf = ½ Σ_k q_k V_k
//! ```
//!
//! the interaction `Σ q V` less the work `½ Σ q V` of polarising the
//! continuum. It is a free energy, and it is the *whole* of what these models
//! describe: there is no cavitation, dispersion or repulsion term in C-PCM or
//! COSMO, and [`Solvation::non_electrostatic`] says so on every result.
//!
//! # Signs, written once
//!
//! The density `P` counts electrons, which carry charge −1. With
//! `A_k,μν = ⟨μ| 1/|r − r_k| |ν⟩`:
//!
//! ```text
//! V_k    = Σ_A Z_A/|r_k − R_A| − Σ_μν P_μν A_k,μν
//! F_μν   = ∂E_rf/∂P_μν = Σ_k q_k ∂V_k/∂P_μν = −Σ_k q_k A_k,μν
//! ```
//!
//! `E_rf` is a quadratic form in `V` with the symmetric kernel `−f S⁻¹`, so
//! its derivative is `q` contracted with `∂V`, with no factor of ½ left over.
//! That is what makes the term variational: the SCF driver adds `E_rf` to the
//! energy and `F` to the Fock matrix, and the converged energy is stationary.
//! The tests check the pair by finite differences of the energy along
//! density perturbations, for restricted and unrestricted densities.
//!
//! The same matrix serves both spins, because the reaction field sees only
//! the total density.
//!
//! # What ε may be
//!
//! `ε` is a required number: this crate vendors no solvent table, because the
//! tabulated dielectric constant of even water differs between programs in
//! the third figure and a named solvent would hide which was used. `ε = 1` is
//! accepted as the vacuum identity — the scale factor is exactly zero and the
//! contribution returns no Fock term at all, so the SCF reproduces the
//! gas-phase energy to the bit. `ε < 1` and non-finite values are refused.
//!
//! # What is exact and what is not
//!
//! For a charge distribution wholly inside a spherical cavity the conductor
//! solution is the image-charge solution, and scaling it by `f(ε)` is the
//! model's definition; the classical path ([`classical`]) converges to those
//! closed forms as the surface is refined, at the rate the tests assert. For
//! a molecule the electron density has a tail outside the cavity. Gauss's law
//! then holds only approximately — the surface charge is not exactly
//! `−f(ε)` times the solute's charge — and no outlying-charge correction is
//! applied; [`Solvation`] reports both numbers so the deficit is visible.
//!
//! # Limits
//!
//! The solve is a dense Cholesky factorisation, done once per geometry and
//! bounded by [`crate::cavity::MAX_SURFACE_ELEMENTS`]; [`run_with_solver`]
//! offers preconditioned conjugate gradients on the matrix-free surface
//! matrix instead ([`crate::krylov`]), beyond that bound. The potential
//! integrals are stored for every surface element (`K · n(n+1)/2` numbers,
//! admitted against the memory budget). SMD is refused by
//! [`model_from_name`] because it is not a screening function; it lives in
//! [`crate::smd`], which reuses this solver through [`on_cavity`] when asked
//! for C-PCM electrostatics.
//!
//! # Gradients
//!
//! [`Cpcm::gradient`] is the analytic derivative of `E_rf` at fixed density,
//! cavity motion included; [`crate::gradient::run`] adds it to the
//! Hartree–Fock gradient of the solvated reference. It costs one batched
//! derivative sweep of the potential integrals over the surface and an
//! `O(K²)` pass over element pairs, and is checked against finite
//! differences of the solvated SCF energy.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use rayon::prelude::*;

use crate::cavity::{self, Cavity, CavitySettings, smeared_coulomb, smeared_coulomb_slope};
use crate::krylov::{self, KrylovSettings, SolveStats, Solver, SurfaceOperators};
use crate::linear::Cholesky;
use crate::potential::{Held, PotentialStorage, Potentials, bytes_of};

/// Which conductor-like scaling relates the conductor charges to a dielectric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screening {
    /// `f(ε) = (ε − 1)/ε`: C-PCM.
    Cpcm,
    /// `f(ε) = (ε − 1)/(ε + ½)`: COSMO.
    Cosmo,
}

impl Screening {
    /// The scale factor `f(ε)`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] unless `ε` is finite and at least 1.
    pub fn factor(self, epsilon: f64) -> Result<f64> {
        if !(epsilon.is_finite() && epsilon >= 1.0) {
            return Err(QError::InvalidInput {
                field: "solvent.epsilon".into(),
                message: format!(
                    "the dielectric constant must be finite and at least 1 (1 is vacuum), \
                     got {epsilon}"
                ),
            });
        }
        Ok(match self {
            Self::Cpcm => (epsilon - 1.0) / epsilon,
            Self::Cosmo => (epsilon - 1.0) / (epsilon + 0.5),
        })
    }

    /// Name recorded in provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpcm => "cpcm",
            Self::Cosmo => "cosmo",
        }
    }
}

/// Resolve a solvation-model name, as a job specification spells it.
///
/// `cpcm` and `c-pcm` select [`Screening::Cpcm`]; `cosmo` selects
/// [`Screening::Cosmo`]. Case and surrounding blanks are ignored.
///
/// # Errors
/// Returns [`QError::Unsupported`] for `smd`, which is not a scaling of the
/// conductor charges and has its own entry point, [`crate::smd::run`], and
/// [`QError::InvalidInput`] for any other name.
pub fn model_from_name(name: &str) -> Result<Screening> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cpcm" | "c-pcm" => Ok(Screening::Cpcm),
        "cosmo" => Ok(Screening::Cosmo),
        "smd" => Err(QError::Unsupported {
            what: "the SMD solvation model".into(),
            hint: Some(
                "SMD is not a screening function: it has its own radii, an IEF-PCM \
                 electrostatic part and a non-electrostatic term over solvent descriptors; \
                 build it with qemicore_solv::smd::run"
                    .into(),
            ),
        }),
        other => Err(QError::InvalidInput {
            field: "method.solvent".into(),
            message: format!("unknown solvation model {other:?}; expected cpcm or cosmo"),
        }),
    }
}

/// Everything a continuum calculation needs to be told.
///
/// There is deliberately no `Default`: the dielectric constant is the model's
/// one physical input and has no neutral value to default to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Static dielectric constant of the solvent, dimensionless.
    pub epsilon: f64,
    /// Which scaling function to apply.
    pub screening: Screening,
    /// How the cavity is built.
    pub cavity: CavitySettings,
}

impl Settings {
    /// C-PCM at dielectric constant `epsilon`, with the default cavity.
    #[must_use]
    pub fn new(epsilon: f64) -> Self {
        Self {
            epsilon,
            screening: Screening::Cpcm,
            cavity: CavitySettings::default(),
        }
    }
}

/// The surface Coulomb matrix `S` of a cavity, row-major and symmetric.
///
/// Rows are evaluated in parallel, each writing only itself, so the matrix is
/// the same bits at any thread count.
///
/// # Errors
/// Returns [`QError::Cancelled`] on cancellation.
pub fn coulomb_matrix(ctx: &Ctx, cavity: &Cavity) -> Result<Vec<f64>> {
    let n = cavity.len();
    let (positions, exponents, switches) =
        (cavity.positions(), cavity.exponents(), cavity.switches());
    let mut matrix = vec![0.0; n * n];
    matrix
        .par_chunks_mut(n)
        .enumerate()
        .try_for_each(|(i, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for j in 0..i {
                let distance = ((positions[i][0] - positions[j][0]).powi(2)
                    + (positions[i][1] - positions[j][1]).powi(2)
                    + (positions[i][2] - positions[j][2]).powi(2))
                .sqrt();
                let combined = exponents[i] * exponents[j]
                    / (exponents[i] * exponents[i] + exponents[j] * exponents[j]).sqrt();
                row[j] = smeared_coulomb(combined, distance);
            }
            row[i] = exponents[i] * (2.0 / std::f64::consts::PI).sqrt() / switches[i];
            Ok(())
        })?;
    for i in 0..n {
        for j in 0..i {
            matrix[j * n + i] = matrix[i * n + j];
        }
    }
    Ok(matrix)
}

/// A cavity with its factorised Coulomb matrix and scale factor: everything
/// about the continuum that does not depend on the solute's charges.
#[derive(Debug)]
pub struct ReactionField {
    cavity: Cavity,
    inverse: Inverse,
    scale: f64,
    epsilon: f64,
    screening: Screening,
    _held: Held,
}

/// How `S x = b` is solved.
#[derive(Debug)]
enum Inverse {
    /// The dense Cholesky factor: the original path.
    Dense(Cholesky),
    /// Preconditioned conjugate gradients on the matrix-free operator.
    Krylov {
        operators: Box<SurfaceOperators>,
        inverse_diagonal: Vec<f64>,
        settings: KrylovSettings,
    },
}

impl ReactionField {
    /// Factorise the surface matrix of `cavity` for dielectric constant
    /// `epsilon`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an inadmissible `epsilon`,
    /// [`QError::MemoryExceeded`] if the `K²` matrix does not fit the budget,
    /// [`QError::Numeric`] if the matrix is not positive definite, and
    /// [`QError::Cancelled`] on cancellation.
    pub fn new(ctx: &Ctx, cavity: Cavity, epsilon: f64, screening: Screening) -> Result<Self> {
        let scale = screening.factor(epsilon)?;
        let n = cavity.len();
        let held = Held::new(ctx, bytes_of(n, n)?)?;
        let matrix = coulomb_matrix(ctx, &cavity)?;
        let factor = Cholesky::factor(ctx, matrix, n)?;
        Ok(Self {
            cavity,
            inverse: Inverse::Dense(factor),
            scale,
            epsilon,
            screening,
            _held: held,
        })
    }

    /// The cavity.
    #[must_use]
    pub fn cavity(&self) -> &Cavity {
        &self.cavity
    }

    /// The scale factor `f(ε)`.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The dielectric constant.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// The scaling function in use.
    #[must_use]
    pub fn screening(&self) -> Screening {
        self.screening
    }

    /// Surface charges `q = −f(ε) S⁻¹ V` for a solute potential `V`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `potential` has the wrong length or a
    /// non-finite entry.
    pub fn charges(&self, potential: &[f64]) -> Result<Vec<f64>> {
        if potential.len() != self.cavity.len() || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "cpcm::charges".into(),
                message: format!(
                    "the solute potential must be {} finite values, one per surface element",
                    self.cavity.len()
                ),
            });
        }
        match &self.inverse {
            Inverse::Dense(factor) => {
                let mut charges = potential.to_vec();
                factor.solve(&mut charges);
                for charge in &mut charges {
                    *charge *= -self.scale;
                }
                Ok(charges)
            }
            Inverse::Krylov { .. } => Ok(self.solve(potential)?.0),
        }
    }

    /// Prepare the reaction field of `cavity` with the surface solver
    /// `solver`: the dense factorisation of [`ReactionField::new`], or
    /// conjugate gradients on the matrix-free surface matrix
    /// ([`crate::krylov`]), which store no `K × K` matrix and accept up to
    /// [`krylov::MAX_ELEMENTS`] elements. [`Solver::Automatic`] is dense up to
    /// [`crate::cavity::MAX_SURFACE_ELEMENTS`] and iterative above.
    ///
    /// The iterative path reserves `(restart + 6) K` values against the
    /// memory budget instead of `K²` ([`KrylovSettings::workspace_bytes`]).
    ///
    /// # Errors
    /// As [`ReactionField::new`]; [`QError::InvalidInput`] for invalid solver
    /// settings; [`QError::Unsupported`] above the chosen solver's ceiling.
    pub fn with_solver(
        ctx: &Ctx,
        cavity: Cavity,
        epsilon: f64,
        screening: Screening,
        solver: Solver,
    ) -> Result<Self> {
        let n = cavity.len();
        let settings = match solver {
            Solver::Dense => return Self::new(ctx, cavity, epsilon, screening),
            Solver::Automatic(_) if n <= cavity::MAX_SURFACE_ELEMENTS => {
                return Self::new(ctx, cavity, epsilon, screening);
            }
            Solver::Krylov(settings) | Solver::Automatic(settings) => settings,
        };
        settings.validate()?;
        let scale = screening.factor(epsilon)?;
        if n > krylov::MAX_ELEMENTS {
            return Err(QError::Unsupported {
                what: format!(
                    "an iterative surface solve for {n} elements (at most {})",
                    krylov::MAX_ELEMENTS
                ),
                hint: Some("lower the cavity frequency".into()),
            });
        }
        let held = Held::new(ctx, settings.workspace_bytes(n)?)?;
        let operators = Box::new(SurfaceOperators::new(
            ctx,
            cavity.clone(),
            krylov::Layer::None,
        )?);
        let inverse_diagonal = operators
            .coulomb_diagonal()
            .iter()
            .map(|d| 1.0 / d)
            .collect();
        Ok(Self {
            cavity,
            inverse: Inverse::Krylov {
                operators,
                inverse_diagonal,
                settings,
            },
            scale,
            epsilon,
            screening,
            _held: held,
        })
    }

    /// Whether the surface equation is solved iteratively.
    #[must_use]
    pub fn is_iterative(&self) -> bool {
        matches!(self.inverse, Inverse::Krylov { .. })
    }

    /// Surface charges for `potential`, as [`ReactionField::charges`], with
    /// what the iterative solve did: `None` for the dense factorisation,
    /// which is exact to rounding.
    ///
    /// # Errors
    /// As [`ReactionField::charges`], and [`QError::Numeric`] if the
    /// iterative solve does not converge.
    pub fn solve(&self, potential: &[f64]) -> Result<(Vec<f64>, Option<SolveStats>)> {
        let Inverse::Krylov {
            operators,
            inverse_diagonal,
            settings,
        } = &self.inverse
        else {
            return Ok((self.charges(potential)?, None));
        };
        if potential.len() != self.cavity.len() || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "cpcm::charges".into(),
                message: format!(
                    "the solute potential must be {} finite values, one per surface element",
                    self.cavity.len()
                ),
            });
        }
        // The context only carries cancellation here; the solve's storage
        // was reserved when the field was built.
        let ctx = Ctx::new();
        let apply = |x: &[f64], y: &mut [f64]| {
            operators.coulomb(x, y);
            Ok(())
        };
        let (mut x, iterations, residual) =
            krylov::conjugate_gradient(&ctx, &apply, inverse_diagonal, potential, *settings)?;
        let size = x.iter().map(|v| v * v).sum::<f64>().sqrt()
            * potential.iter().map(|v| v * v).sum::<f64>().sqrt();
        for value in &mut x {
            *value *= -self.scale;
        }
        Ok((
            x,
            Some(SolveStats {
                iterations,
                relative_residual: residual,
                // (f/2)‖x‖‖r‖ with ‖r‖ = residual · ‖V‖.
                energy_error: 0.5 * self.scale * size * residual,
            }),
        ))
    }
}

/// A classical point charge of the solute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoluteCharge {
    /// Position, in Bohr.
    pub position: [f64; 3],
    /// Charge, in elementary charges.
    pub charge: f64,
}

/// The continuum's response to a classical solute.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassicalSolvation {
    /// Reaction-field energy `½ Σ q_k V_k`, in Hartree.
    pub energy: f64,
    /// Surface charges, one per element.
    pub charges: Vec<f64>,
    /// Their sum.
    pub surface_charge: f64,
    /// Sum of the solute's charges.
    pub solute_charge: f64,
}

/// Refuse an empty, non-finite solute: the shared front door of the
/// classical solvers here and in [`crate::ief`].
pub(crate) fn validate_solute(solute: &[SoluteCharge]) -> Result<()> {
    if solute.is_empty() {
        return Err(QError::InvalidInput {
            field: "solute".into(),
            message: "a classical solute needs at least one charge".into(),
        });
    }
    for (index, charge) in solute.iter().enumerate() {
        if !(charge.charge.is_finite() && charge.position.iter().all(|c| c.is_finite())) {
            return Err(QError::InvalidInput {
                field: "solute".into(),
                message: format!("charge {index} has a non-finite position or value"),
            });
        }
    }
    Ok(())
}

/// The potential of point charges at each surface position.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if a charge sits on a surface position.
pub(crate) fn solute_potential(
    positions: &[[f64; 3]],
    solute: &[SoluteCharge],
) -> Result<Vec<f64>> {
    let mut potential = Vec::with_capacity(positions.len());
    for position in positions {
        let mut value = 0.0;
        for charge in solute {
            let distance = ((position[0] - charge.position[0]).powi(2)
                + (position[1] - charge.position[1]).powi(2)
                + (position[2] - charge.position[2]).powi(2))
            .sqrt();
            if distance == 0.0 {
                return Err(QError::InvalidInput {
                    field: "solute".into(),
                    message: "a solute charge coincides with a surface element".into(),
                });
            }
            value += charge.charge / distance;
        }
        potential.push(value);
    }
    Ok(potential)
}

/// Solve the continuum for point charges, with no quantum mechanics involved.
///
/// The path the closed-form validation runs through — Born's ion, an
/// off-centre charge and a dipole in a sphere — and a classical solute model
/// in its own right. The charges are meant to lie inside the cavity; that is
/// not checked, because a charge outside is a well-posed (if unusual)
/// electrostatics problem.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an empty solute, a non-finite
/// position or charge, or a charge sitting on a surface element.
pub fn classical(
    ctx: &Ctx,
    field: &ReactionField,
    solute: &[SoluteCharge],
) -> Result<ClassicalSolvation> {
    ctx.check_cancelled()?;
    validate_solute(solute)?;
    let potential = solute_potential(field.cavity.positions(), solute)?;
    let charges = field.charges(&potential)?;
    let energy = 0.5
        * charges
            .iter()
            .zip(&potential)
            .map(|(q, v)| q * v)
            .sum::<f64>();
    Ok(ClassicalSolvation {
        energy,
        surface_charge: charges.iter().sum(),
        solute_charge: solute.iter().map(|c| c.charge).sum(),
        charges,
    })
}

/// What a continuum result does *not* contain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonElectrostatic {
    /// Cavitation, dispersion and repulsion are absent: C-PCM and COSMO are
    /// electrostatic models and define no such terms. A solvation free energy
    /// comparable with experiment needs them from elsewhere.
    Excluded,
}

/// The state of the reaction field for one density.
#[derive(Debug, Clone, PartialEq)]
pub struct Solvation {
    /// Model name, `cpcm` or `cosmo`.
    pub model: &'static str,
    /// Dielectric constant used.
    pub epsilon: f64,
    /// Scale factor `f(ε)` applied.
    pub scale: f64,
    /// Reaction-field energy `½ Σ q_k V_k`, in Hartree: the term the SCF
    /// energy contains. The electrostatic solvation free energy is the
    /// difference of the solvated and gas-phase *total* energies, which also
    /// carries the cost of distorting the solute; this is not that number.
    pub reaction_field_energy: f64,
    /// Sum of the surface charges.
    pub surface_charge: f64,
    /// The solute's net charge.
    pub solute_charge: f64,
    /// `−f(ε)` times the solute charge: what Gauss's law would give if no
    /// density lay outside the cavity.
    pub ideal_surface_charge: f64,
    /// Cavity surface area, in Bohr².
    pub cavity_area: f64,
    /// Cavity volume, in Bohr³.
    pub cavity_volume: f64,
    /// Number of surface elements.
    pub elements: usize,
    /// Surface charges, one per element.
    pub charges: Vec<f64>,
    /// The non-electrostatic terms, which are not part of this model.
    pub non_electrostatic: NonElectrostatic,
}

/// The conductor-like reaction field of one molecule in one basis.
///
/// Built by [`run`]; passed to the SCF drivers as their Fock contribution.
#[derive(Debug)]
pub struct Cpcm {
    field: ReactionField,
    potentials: Potentials,
    nuclear: Vec<f64>,
    solute_charge: f64,
}

/// Prepare the reaction field of `mol` in `basis`.
///
/// Builds the cavity, factorises its Coulomb matrix and evaluates the
/// potential integrals at every surface element. Nothing here depends on the
/// density; the result is evaluated once per SCF iteration.
///
/// # Errors
/// As [`cavity::run`] and [`ReactionField::new`]; additionally
/// [`QError::MemoryExceeded`] if the potential table does not fit the budget,
/// [`QError::Cancelled`] on cancellation, and whatever the integral engine
/// refuses.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
) -> Result<Cpcm> {
    let ctx = ctx.child(settings.screening.name());
    // The dielectric constant is validated before any work is paid for.
    settings.screening.factor(settings.epsilon)?;
    let cavity = cavity::run(&ctx, mol, settings.cavity)?;
    assemble(
        &ctx,
        mol,
        basis,
        engine,
        cavity,
        (settings.epsilon, settings.screening),
        PotentialStorage::Stored,
    )
}

/// Prepare the reaction field of `mol` in `basis` on a cavity the caller
/// built: the path for a model with its own radii, such as
/// [`crate::smd`] with its intrinsic Coulomb radii.
///
/// `cavity` must have one sphere per atom of `mol`, centred on it, in atom
/// order, for [`Cpcm::gradient`] to accept the molecule; the energy and Fock
/// term do not need that.
///
/// # Errors
/// As [`run`], less the cavity's own refusals.
pub fn on_cavity(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    cavity: Cavity,
    epsilon: f64,
    screening: Screening,
) -> Result<Cpcm> {
    let ctx = ctx.child(screening.name());
    screening.factor(epsilon)?;
    assemble(
        &ctx,
        mol,
        basis,
        engine,
        cavity,
        (epsilon, screening),
        PotentialStorage::Stored,
    )
}

/// Prepare the reaction field of `mol` in `basis` with the surface solver
/// `solver` ([`ReactionField::with_solver`]).
///
/// With [`Solver::Dense`] this is [`run`]. With [`Solver::Krylov`] or
/// [`Solver::Automatic`] the cavity may exceed
/// [`crate::cavity::MAX_SURFACE_ELEMENTS`], up to [`krylov::MAX_ELEMENTS`];
/// [`Solver::Automatic`] at or below the dense ceiling is [`run`] to the bit.
/// The potential-integral table, `K · n(n+1)/2` values, is stored either way
/// and is then the dominant memory: it is quoted against the budget with the
/// solver's own `(restart + 6) K` before either is built.
///
/// # Errors
/// As [`run`] and [`ReactionField::with_solver`].
pub fn run_with_solver(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    solver: Solver,
) -> Result<Cpcm> {
    run_with_storage(
        ctx,
        mol,
        basis,
        engine,
        settings,
        solver,
        PotentialStorage::Stored,
    )
}

/// [`run_with_solver`] with the potential integrals stored or not
/// ([`PotentialStorage`]).
///
/// With the dense solver and a stored table this is [`run`], call for call.
///
/// # Errors
/// As [`run_with_solver`].
pub fn run_with_storage(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    solver: Solver,
    storage: PotentialStorage,
) -> Result<Cpcm> {
    if solver == Solver::Dense {
        if storage == PotentialStorage::Stored {
            return run(ctx, mol, basis, engine, settings);
        }
        let ctx = ctx.child(settings.screening.name());
        settings.screening.factor(settings.epsilon)?;
        let cavity = cavity::run(&ctx, mol, settings.cavity)?;
        return assemble(
            &ctx,
            mol,
            basis,
            engine,
            cavity,
            (settings.epsilon, settings.screening),
            storage,
        );
    }
    let ctx = ctx.child(settings.screening.name());
    settings.screening.factor(settings.epsilon)?;
    let spheres = cavity::spheres_of(mol, settings.cavity.radius_scale)?;
    let cavity = cavity::from_spheres_up_to(
        &ctx.child("cavity"),
        &spheres,
        settings.cavity.frequency,
        krylov::MAX_ELEMENTS,
    )?;
    assemble_with(
        &ctx,
        mol,
        basis,
        engine,
        cavity,
        (settings.epsilon, settings.screening),
        solver,
        storage,
    )
}

/// As [`on_cavity`], with the surface solver `solver`.
///
/// # Errors
/// As [`on_cavity`] and [`ReactionField::with_solver`].
#[allow(
    clippy::too_many_arguments,
    reason = "on_cavity's arguments plus the solver; grouping them would hide which is which"
)]
pub fn on_cavity_with_solver(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    cavity: Cavity,
    epsilon: f64,
    screening: Screening,
    solver: Solver,
) -> Result<Cpcm> {
    on_cavity_with_storage(
        ctx,
        mol,
        basis,
        engine,
        cavity,
        (epsilon, screening),
        solver,
        PotentialStorage::Stored,
    )
}

/// [`on_cavity_with_solver`] with the potential integrals stored or not.
///
/// # Errors
/// As [`on_cavity_with_solver`].
#[allow(
    clippy::too_many_arguments,
    reason = "on_cavity_with_solver's arguments plus the storage"
)]
pub fn on_cavity_with_storage(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    cavity: Cavity,
    (epsilon, screening): (f64, Screening),
    solver: Solver,
    storage: PotentialStorage,
) -> Result<Cpcm> {
    let ctx = ctx.child(screening.name());
    screening.factor(epsilon)?;
    assemble_with(
        &ctx,
        mol,
        basis,
        engine,
        cavity,
        (epsilon, screening),
        solver,
        storage,
    )
}

fn assemble_with(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    cavity: Cavity,
    (epsilon, screening): (f64, Screening),
    solver: Solver,
    storage: PotentialStorage,
) -> Result<Cpcm> {
    let n = cavity.len();
    let dense = match solver {
        Solver::Dense => true,
        Solver::Automatic(_) => n <= cavity::MAX_SURFACE_ELEMENTS,
        Solver::Krylov(_) => false,
    };
    if dense {
        return assemble(
            ctx,
            mol,
            basis,
            engine,
            cavity,
            (epsilon, screening),
            storage,
        );
    }
    let surface = match solver {
        Solver::Krylov(settings) | Solver::Automatic(settings) => settings.workspace_bytes(n)?,
        Solver::Dense => 0,
    };
    let table = Potentials::bytes(storage, basis, n)?;
    ctx.memory().check(surface.saturating_add(table))?;
    let field = ReactionField::with_solver(ctx, cavity, epsilon, screening, solver)?;
    let potentials = Potentials::build(ctx, basis, engine, field.cavity.positions(), storage)?;
    let nuclear = nuclear_potential(mol, field.cavity.positions());
    Ok(Cpcm {
        field,
        potentials,
        nuclear,
        solute_charge: f64::from(mol.charge),
    })
}

/// The nuclei's potential at each surface position, as [`assemble`] forms it.
fn nuclear_potential(mol: &Molecule, positions: &[[f64; 3]]) -> Vec<f64> {
    positions
        .iter()
        .map(|position| {
            mol.atoms
                .iter()
                .map(|atom| {
                    let distance = ((position[0] - atom.position.x).powi(2)
                        + (position[1] - atom.position.y).powi(2)
                        + (position[2] - atom.position.z).powi(2))
                    .sqrt();
                    f64::from(atom.z) / distance
                })
                .sum()
        })
        .collect()
}

fn assemble(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    cavity: Cavity,
    (epsilon, screening): (f64, Screening),
    storage: PotentialStorage,
) -> Result<Cpcm> {
    // Both tables are quoted before either is built, so a job that cannot
    // hold the second is refused before it pays for the first.
    let surface = bytes_of(cavity.len(), cavity.len())?;
    let table = Potentials::bytes(storage, basis, cavity.len())?;
    ctx.memory().check(surface.saturating_add(table))?;
    let field = ReactionField::new(ctx, cavity, epsilon, screening)?;
    let potentials = Potentials::build(ctx, basis, engine, field.cavity.positions(), storage)?;

    let nuclear = field
        .cavity
        .positions()
        .iter()
        .map(|position| {
            mol.atoms
                .iter()
                .map(|atom| {
                    let distance = ((position[0] - atom.position.x).powi(2)
                        + (position[1] - atom.position.y).powi(2)
                        + (position[2] - atom.position.z).powi(2))
                    .sqrt();
                    f64::from(atom.z) / distance
                })
                .sum()
        })
        .collect();
    Ok(Cpcm {
        field,
        potentials,
        nuclear,
        solute_charge: f64::from(mol.charge),
    })
}

impl Cpcm {
    /// The reaction field: cavity, scale factor and dielectric constant.
    #[must_use]
    pub fn field(&self) -> &ReactionField {
        &self.field
    }

    /// Total solute potential at the surface elements and the charges it
    /// induces.
    fn polarise(&self, density: &Density<'_>) -> Result<(Vec<f64>, Vec<f64>)> {
        let electrons = match density {
            Density::Restricted(total) => self.potentials.contract_density(total)?,
            Density::Unrestricted { .. } => self.potentials.contract_density(&density.total()?)?,
        };
        let potential: Vec<f64> = self
            .nuclear
            .iter()
            .zip(&electrons)
            .map(|(nuclei, electrons)| nuclei - electrons)
            .collect();
        let charges = self.field.charges(&potential)?;
        Ok((potential, charges))
    }

    /// The reaction field's state for `density`: energy, surface charges and
    /// the cavity's measures.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the density does not match the basis the
    /// field was built for, and [`QError::Cancelled`] on cancellation.
    pub fn report(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Solvation> {
        ctx.check_cancelled()?;
        let (potential, charges) = self.polarise(density)?;
        let energy = 0.5
            * charges
                .iter()
                .zip(&potential)
                .map(|(q, v)| q * v)
                .sum::<f64>();
        Ok(Solvation {
            model: self.field.screening.name(),
            epsilon: self.field.epsilon,
            scale: self.field.scale,
            reaction_field_energy: energy,
            surface_charge: charges.iter().sum(),
            solute_charge: self.solute_charge,
            ideal_surface_charge: -self.field.scale * self.solute_charge,
            cavity_area: self.field.cavity.area(),
            cavity_volume: self.field.cavity.volume(),
            elements: self.field.cavity.len(),
            charges,
            non_electrostatic: NonElectrostatic::Excluded,
        })
    }

    /// What the iterative surface solve does for `density`: iterations,
    /// residual and the first-order bound on the energy error. `None` on the
    /// dense path, which is exact to rounding.
    ///
    /// # Errors
    /// As [`Cpcm::report`], and [`QError::Numeric`] without convergence.
    pub fn solver_stats(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Option<SolveStats>> {
        ctx.check_cancelled()?;
        let electrons = self.potentials.contract_density(&density.total()?)?;
        let potential: Vec<f64> = self
            .nuclear
            .iter()
            .zip(&electrons)
            .map(|(nuclei, electrons)| nuclei - electrons)
            .collect();
        Ok(self.field.solve(&potential)?.1)
    }

    /// Refuse a molecule other than the one the field was built on.
    fn check_geometry(&self, mol: &Molecule) -> Result<()> {
        let spheres = self.field.cavity.spheres();
        if spheres.len() != mol.len() {
            return Err(QError::InvalidInput {
                field: "molecule".into(),
                message: format!(
                    "the reaction field was built on {} spheres and the molecule has {} \
                     atoms; a gradient needs the molecule the field was built for",
                    spheres.len(),
                    mol.len()
                ),
            });
        }
        for (index, (atom, sphere)) in mol.atoms.iter().zip(spheres).enumerate() {
            let at = [atom.position.x, atom.position.y, atom.position.z];
            // Bitwise: the sphere's centre is a copy of the atom's position,
            // so anything else is a different geometry.
            if at
                .iter()
                .zip(&sphere.centre)
                .any(|(a, c)| a.to_bits() != c.to_bits())
            {
                return Err(QError::InvalidInput {
                    field: "molecule".into(),
                    message: format!(
                        "atom {index} is not at the centre of the sphere the field was built \
                         on; rebuild the field at this geometry"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Add `(1/2f) qᵀ ∂S q` to `out`.
    fn surface_gradient(&self, ctx: &Ctx, charges: &[f64], out: &mut [[f64; 3]]) -> Result<()> {
        let cavity = &self.field.cavity;
        let positions = cavity.positions();
        let owners = cavity.owners();
        // Off the diagonal from the elements' separations, on it from the
        // switching functions.
        let half_inverse = 0.5 / self.field.scale;
        let exponents = cavity.exponents();
        let switches = cavity.switches();
        for k in 0..positions.len() {
            if k % 64 == 0 {
                ctx.check_cancelled()?;
            }
            for l in 0..k {
                if owners[k] == owners[l] {
                    // A rigid pair: its separation does not change.
                    continue;
                }
                let delta = [
                    positions[k][0] - positions[l][0],
                    positions[k][1] - positions[l][1],
                    positions[k][2] - positions[l][2],
                ];
                let distance =
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                let combined = exponents[k] * exponents[l]
                    / (exponents[k] * exponents[k] + exponents[l] * exponents[l]).sqrt();
                // Both orderings of the pair, hence 2.
                let scale = half_inverse
                    * 2.0
                    * charges[k]
                    * charges[l]
                    * smeared_coulomb_slope(combined, distance);
                for axis in 0..3 {
                    out[owners[k]][axis] += scale * delta[axis];
                    out[owners[l]][axis] -= scale * delta[axis];
                }
            }
            // S_kk = ζ_k √(2/π) / F_k, so ∂S_kk = −S_kk ∂F_k / F_k.
            let diagonal = exponents[k] * (2.0 / std::f64::consts::PI).sqrt() / switches[k];
            let scale = -half_inverse * charges[k] * charges[k] * diagonal / switches[k];
            for (sphere, vector) in cavity.switch_gradient(k) {
                for axis in 0..3 {
                    out[owners[k]][axis] += scale * vector[axis];
                    out[sphere][axis] -= scale * vector[axis];
                }
            }
        }
        Ok(())
    }

    /// Analytic nuclear gradient of the reaction-field energy at fixed
    /// density, `∂E_rf/∂R_A`, in Hartree per Bohr, in atom order.
    ///
    /// With `q = −f S⁻¹ V`,
    ///
    /// ```text
    /// dE_rf/dR = Σ_k q_k ∂V_k/∂R + (1/2f) Σ_kl q_k q_l ∂S_kl/∂R
    /// ```
    ///
    /// where `∂V_k` carries the nuclei's own motion, the basis functions'
    /// motion and the element's — an element moves rigidly with the sphere it
    /// lies on — and `∂S` the elements' separations and, on the diagonal, the
    /// switching function's dependence on every other sphere. No term is held
    /// fixed: the cavity's derivative is the derivative of the surface this
    /// field was built on.
    ///
    /// This is the explicit derivative only. Because the reaction field is
    /// variational, the total gradient of a converged solvated SCF is this
    /// plus the ordinary gradient expression evaluated on the solvated
    /// density and energy-weighted density ([`crate::gradient::run`]). At
    /// `ε = 1` it is zero, exactly.
    ///
    /// The one approximation is the one the energy makes: an element whose
    /// switching function falls below [`crate::cavity::SWITCH_THRESHOLD`] is
    /// absent, so the energy has a step of that relative size where an
    /// element crosses it, and the gradient does not see the step.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if `mol` is not the molecule the field
    /// was built for (a different atom count, or an atom not at its sphere's
    /// centre), [`QError::Numeric`] if the density does not match the basis,
    /// and [`QError::Cancelled`] or the integral layer's refusals otherwise.
    pub fn gradient(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
    ) -> Result<Vec<[f64; 3]>> {
        let ctx = ctx.child("gradient");
        ctx.check_cancelled()?;
        self.check_geometry(mol)?;
        let cavity = &self.field.cavity;
        let mut out = vec![[0.0; 3]; mol.len()];
        // Vacuum: no charges, and nothing to differentiate.
        if self.field.scale == 0.0 {
            return Ok(out);
        }
        let total = density.total()?;
        let (_, charges) = self.polarise(density)?;
        potential_gradient(
            &ctx,
            mol,
            basis,
            &total,
            cavity.positions(),
            cavity.owners(),
            &charges,
            &mut out,
        )?;

        self.surface_gradient(&ctx, &charges, &mut out)?;
        Ok(out)
    }
}

/// Add `Σ_k q_k ∂V_k/∂R` to `out`: the derivative of the solute potential at
/// surface elements that move rigidly with their owning spheres, for fixed
/// charges `q` and a fixed total density.
///
/// Shared by every continuum whose energy is `½ qᵀ V` with charges that are
/// the derivative of that energy with respect to `V` — C-PCM, COSMO and the
/// symmetrised IEF-PCM response of [`crate::ief`] — because the term is the
/// same in all of them.
///
/// # Errors
/// Propagates the integral layer's refusals and [`QError::Cancelled`].
#[allow(
    clippy::too_many_arguments,
    reason = "the potential's inputs are independent and every caller has them apart"
)]
pub(crate) fn potential_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    total: &qemicore_tensor::dense::Matrix<f64>,
    positions: &[[f64; 3]],
    owners: &[usize],
    charges: &[f64],
    out: &mut [[f64; 3]],
) -> Result<()> {
    // Electrons: V_el,k = −Tr(P A_k), differentiated with respect to the
    // basis centres and, through the element's owner, the element.
    let electrons = qemicore_ints::site_potential::gradient(
        ctx,
        basis,
        mol.len(),
        total,
        positions,
        qemicore_ints::site_potential::Kernel::Point,
        charges,
    )?;
    for (atom, centre) in out.iter_mut().zip(&electrons.centres) {
        for axis in 0..3 {
            atom[axis] -= centre[axis];
        }
    }
    for (owner, site) in owners.iter().zip(&electrons.sites) {
        for axis in 0..3 {
            out[*owner][axis] -= site[axis];
        }
    }

    // Nuclei: q_k Z_A/|r_k − R_A|, which moves with both the nucleus and
    // the element's owner.
    for ((position, owner), charge) in positions.iter().zip(owners).zip(charges) {
        for (label, atom) in mol.atoms.iter().enumerate() {
            let delta = [
                position[0] - atom.position.x,
                position[1] - atom.position.y,
                position[2] - atom.position.z,
            ];
            let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            let scale = charge * f64::from(atom.z) / distance.powi(3);
            for axis in 0..3 {
                out[label][axis] += scale * delta[axis];
                out[*owner][axis] -= scale * delta[axis];
            }
        }
    }

    Ok(())
}

impl FockContribution for Cpcm {
    fn name(&self) -> &'static str {
        self.field.screening.name()
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        // Vacuum: the scale factor is exactly zero, and returning no Fock
        // term at all (rather than a matrix of zeros) leaves the driver's
        // arithmetic untouched, so ε = 1 is the gas phase to the bit.
        if self.field.scale == 0.0 {
            return Ok(Evaluated {
                energy: 0.0,
                fock: None,
            });
        }
        let (potential, charges) = self.polarise(density)?;
        let energy = 0.5
            * charges
                .iter()
                .zip(&potential)
                .map(|(q, v)| q * v)
                .sum::<f64>();
        // F = −Σ_k q_k A_k: the electron's charge turns the potential of the
        // surface charges into an energy.
        let weights: Vec<f64> = charges.iter().map(|q| -q).collect();
        let fock = self.potentials.contract_weights(&weights)?;
        Ok(Evaluated {
            energy,
            fock: Some(Contribution::Restricted(fock)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::Sphere;

    #[test]
    fn the_two_scalings_have_their_closed_forms_and_limits() {
        assert!((Screening::Cpcm.factor(78.39).unwrap() - 77.39 / 78.39).abs() < 1e-16);
        assert!((Screening::Cosmo.factor(78.39).unwrap() - 77.39 / 78.89).abs() < 1e-16);
        for screening in [Screening::Cpcm, Screening::Cosmo] {
            assert_eq!(screening.factor(1.0).unwrap().to_bits(), 0.0_f64.to_bits());
            assert!((screening.factor(1e15).unwrap() - 1.0).abs() < 1e-14);
            for bad in [0.999, 0.0, -3.0, f64::NAN, f64::INFINITY] {
                assert_eq!(screening.factor(bad).unwrap_err().code(), "INVALID_INPUT");
            }
        }
    }

    #[test]
    fn model_names_resolve_and_smd_is_refused_by_name() {
        assert_eq!(model_from_name(" C-PCM ").unwrap(), Screening::Cpcm);
        assert_eq!(model_from_name("cpcm").unwrap(), Screening::Cpcm);
        assert_eq!(model_from_name("COSMO").unwrap(), Screening::Cosmo);
        let smd = model_from_name("SMD").unwrap_err();
        assert_eq!(smd.code(), "UNSUPPORTED");
        assert!(smd.to_string().contains("SMD"));
        assert!(smd.to_string().contains("smd::run"));
        assert_eq!(
            model_from_name("water").unwrap_err().code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_wrong_length_or_non_finite_potential_is_refused() {
        let ctx = Ctx::new();
        let cavity = cavity::from_spheres(
            &ctx,
            &[Sphere {
                centre: [0.0; 3],
                radius: 2.0,
            }],
            1,
        )
        .unwrap();
        let field = ReactionField::new(&ctx, cavity, 80.0, Screening::Cpcm).unwrap();
        assert_eq!(field.charges(&[1.0; 3]).unwrap_err().code(), "NUMERIC");
        let mut potential = vec![1.0; field.cavity().len()];
        potential[4] = f64::NAN;
        assert_eq!(field.charges(&potential).unwrap_err().code(), "NUMERIC");
    }
}
